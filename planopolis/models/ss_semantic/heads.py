"""
P2 semantic heads (uwm/docs/experiments/P2_semantic_head.md, "Architecture"). A head maps the frozen features
(features.py) plus x0 and the layout to dense per-voxel class logits [B, n_classes, 64, 64, 64]; the trainer reads
them only at the target rows, inference only where the decoder occupancy gate is on.

    build_head({"name": "TokenConvHead", "args": {...}}, info, n_classes, latent_channels, layout_channels)

info is SemanticFeatures.info() (token maps, skip channels), so a head adapts to the configured extractors.
New heads: subclass nn.Module with the same forward signature (unused inputs arrive as None / are ignored) and
register in HEADS.
"""

from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..sparse_structure_vae import ResBlock3d, UpsampleBlock3d, norm_layer


class TokenConvHead(nn.Module):
    """
    6 token maps [4096, 1536] -- LayerNorm + Linear 1536 -> proj_dim per block (shared over t)
       stack -> 1x1x1 conv -> fuse_dim @ 16^3  || x0 (8) || layout (C_L)
    16^3: conv -> num_res_blocks ResBlock3d, channels[0]   + 1x1 lateral from skip 0
    32^3: pixel-shuffle x2 -> ResBlocks, channels[1]       + 1x1 lateral from skip 1
    64^3: pixel-shuffle x2 -> ResBlocks, channels[2]       + 1x1 lateral from skip 2 -> norm, SiLU, 1x1 conv -> logits

    Args:
        proj_dim / fuse_dim: token projection and fused width (no token branch when info has no tokens).
        channels: trunk widths per resolution (16^3 first); len(channels) - 1 upsamplings.
        num_res_blocks: ResBlock3d per resolution.
        use_x0 / use_layout / use_skips: input switches (ablations).
        token_norm: LayerNorm the tokens before projecting (one channel per block is 60-200x the median).
        grad_checkpoint: recompute the ResBlocks above 16^3 in backward (activation memory at 64^3).
    """

    def __init__(
        self,
        info: dict,
        n_classes: int,
        latent_channels: int = 8,
        layout_channels: int = 20,
        proj_dim: int = 256,
        fuse_dim: int = 256,
        channels: Sequence[int] = (128, 64, 32),
        num_res_blocks: int = 2,
        use_x0: bool = True,
        use_layout: bool = True,
        use_skips: bool = True,
        token_norm: bool = True,
        grad_checkpoint: bool = False,
    ):
        super().__init__()
        self.n_classes = n_classes
        self.use_x0, self.use_layout = use_x0, use_layout
        self.grad_checkpoint = grad_checkpoint
        tok = info.get("tokens")
        in_ch = 0
        self.token_proj = None
        if tok is not None:
            self.blocks = list(tok["blocks"])
            self.map_block = [self.blocks.index(b) for b, _ in tok["maps"]]
            self.token_proj = nn.ModuleList(
                [nn.Sequential(nn.LayerNorm(tok["dim"]) if token_norm else nn.Identity(), nn.Linear(tok["dim"], proj_dim)) for _ in self.blocks]
            )
            self.fuse = nn.Conv3d(len(tok["maps"]) * proj_dim, fuse_dim, 1)
            self.token_grid = tok["grid"]
            in_ch += fuse_dim
        in_ch += latent_channels * use_x0 + layout_channels * use_layout
        assert in_ch > 0, "the head has no input"
        self.conv_in = nn.Conv3d(in_ch, channels[0], 3, padding=1)

        skips = info.get("skips") if use_skips else None
        skip_ch = list(skips["channels"]) if skips else []
        assert not skip_ch or len(skip_ch) == len(channels), f"{len(skip_ch)} skips for {len(channels)} resolutions"
        self.laterals = nn.ModuleList([nn.Conv3d(c, ch, 1) for c, ch in zip(skip_ch, channels)]) if skip_ch else None
        self.stages = nn.ModuleList()
        self.ups = nn.ModuleList()
        for i, ch in enumerate(channels):
            if i > 0:
                self.ups.append(UpsampleBlock3d(channels[i - 1], ch))
            self.stages.append(nn.ModuleList([ResBlock3d(ch, ch) for _ in range(num_res_blocks)]))
        self.out = nn.Sequential(norm_layer("layer", channels[-1]), nn.SiLU(), nn.Conv3d(channels[-1], n_classes, 1))

    def embed_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """[B, n_maps, R^3, D] -> [B, fuse_dim, R, R, R]; fp32 into the LayerNorm."""
        B, n, T, _ = tokens.shape
        R = self.token_grid
        maps = [self.token_proj[self.map_block[j]](tokens[:, j].float()) for j in range(n)]  # [B, T, P] each
        h = torch.cat(maps, -1).transpose(1, 2).reshape(B, -1, R, R, R).contiguous()  # else DDP gets channels-last grads
        return self.fuse(h)

    def _run(self, blk, h):
        if self.grad_checkpoint and self.training and h.requires_grad:
            return checkpoint(blk, h, use_reentrant=False)
        return blk(h)

    def forward(
        self,
        x0: torch.Tensor,
        layout: torch.Tensor,
        tokens: Optional[torch.Tensor] = None,
        skips: Optional[List[torch.Tensor]] = None,
        **unused,
    ) -> torch.Tensor:
        parts = []
        if self.token_proj is not None:
            assert tokens is not None, "this head needs token features"
            parts.append(self.embed_tokens(tokens))
        if self.use_x0:
            parts.append(x0.to(parts[0].dtype if parts else x0.dtype))
        if self.use_layout:
            parts.append(layout.to(parts[0].dtype if parts else layout.dtype))
        h = self.conv_in(torch.cat(parts, 1))
        for i, stage in enumerate(self.stages):
            if i > 0:
                h = self.ups[i - 1](h)
            if self.laterals is not None:
                assert skips is not None and len(skips) == len(self.stages), "this head needs the decoder skips"
                h = h + self.laterals[i](skips[i].to(h.dtype))
            for blk in stage:
                h = self._run(blk, h) if i > 0 else blk(h)
        return self.out(h)


class SSDecInitHead(nn.Module):
    """
    P2-2 (uwm/docs/experiments/P2-2_ssdec_init_head.md): the TRELLIS SS VAE decoder (the one TRELLIS.2 uses too) as the
    trunk, initialised from its weights and fine-tuned, with the layout added by zero-initialised projections at every
    resolution, so that at step 0 the trunk is exactly the pretrained decoder.

        x0 [8, 16^3] -> input_layer (8->512)  + P16(E16) -> middle 2xRes512 -> 2xRes512 -> Up 512->128 (32^3)
                     + P32(E32) -> 2xRes128 -> Up 128->32 (64^3) + P64(E64) -> 2xRes32 -> out_layer LN, SiLU
                     -> conv 32->C (new): class logits [B, C, 64^3]
        layout [C_L, r^3] (r = 16 or 64) -> E = 1x1 conv, SiLU, 1x1 conv (embed_channels) at r
                     -> E_R: avg-pool (R < r) or nearest upsample (R > r) to each injection resolution R

    The embedding is pointwise, so upsampling E equals embedding the nearest-upsampled layout (plan "layout v1").
    The decoder's occupancy conv (out_layer[-1]) is kept frozen and unused: the occupancy gate stays the separate
    frozen decoder (SemanticFeatures), so DDP sees no unused trainable parameter.

    Args:
        ss_dec: decoder checkpoint path without extension (<path>.json / <path>.safetensors).
        embed_channels: width of the layout embedding E.
        class_prior_file: JSON with "freq" [C] (ss_semantic_tools.py class_freq); class conv bias = log prior.
        cls_init_std: std of the class conv weights (small, so the start is the prior).
        random_init: ablation C, keep the decoder architecture but not its weights.
        freeze_trunk: ablation D, train only the embedding, the projections and the class conv.
        use_layout: False = x0-only ablation: no layout embedding / projections are built and the layout input is
            ignored, so the head is the decoder trunk + the class conv.
        grad_checkpoint: recompute the 32^3 / 64^3 blocks in backward.
        cls_init: "prior" (default) = weights N(0, cls_init_std) + bias log prior, so step 0 predicts the prior;
            "default" = PyTorch's Conv3d init for weights and bias (normal scale; no class_prior_file). With "prior"
            the class conv grows from ~0 and EMA weights lag far behind the raw ones early on (2026-11-30).
    pretrained_param_names(): trunk parameters (the trainer's "old" lr group, optimizer.args.lr {"old", "new"}).
    """

    def __init__(
        self,
        info: dict,
        n_classes: int,
        latent_channels: int = 8,
        layout_channels: int = 12,
        ss_dec: str = "",
        embed_channels: int = 64,
        class_prior_file: Optional[str] = None,
        cls_init_std: float = 1e-3,
        random_init: bool = False,
        freeze_trunk: bool = False,
        grad_checkpoint: bool = True,
        use_layout: bool = True,
        cls_init: str = "prior",
    ):
        super().__init__()
        import json

        from safetensors.torch import load_file

        from ..sparse_structure_vae import SparseStructureDecoder

        assert ss_dec, "SSDecInitHead needs args.ss_dec"
        dec = SparseStructureDecoder(**json.load(open(f"{ss_dec}.json"))["args"])
        if not random_init:
            dec.load_state_dict(load_file(f"{ss_dec}.safetensors"), strict=True)
        dec.convert_to_fp32()  # fp16 torso by default; bf16 autocast in training
        assert dec.latent_channels == latent_channels, f"decoder latent {dec.latent_channels} vs {latent_channels}"
        self.dec = dec
        self.n_classes = n_classes
        self.grad_checkpoint = grad_checkpoint
        self.freeze_trunk = freeze_trunk
        self.use_layout = use_layout
        self.dec.out_layer[-1].requires_grad_(False)
        if freeze_trunk:
            self.dec.requires_grad_(False)

        # injection points: after input_layer (16^3) and after every UpsampleBlock3d
        chans = list(dec.channels)
        self.inject_res = [16]
        r = 16
        for blk in dec.blocks:
            if isinstance(blk, UpsampleBlock3d):
                r *= 2
                self.inject_res.append(r)
        assert len(self.inject_res) == len(chans), (self.inject_res, chans)
        if use_layout:
            self.embed = nn.Sequential(nn.Conv3d(layout_channels, embed_channels, 1), nn.SiLU(), nn.Conv3d(embed_channels, embed_channels, 1))
            self.proj = nn.ModuleDict({str(R): nn.Conv3d(embed_channels, c, 1) for R, c in zip(self.inject_res, chans)})
            for p in self.proj.values():
                nn.init.zeros_(p.weight)
                nn.init.zeros_(p.bias)
        assert cls_init in ("prior", "default"), cls_init
        self.cls = nn.Conv3d(chans[-1], n_classes, 1)  # cls_init "default": PyTorch's Conv3d init kept as is
        if cls_init == "prior":
            nn.init.normal_(self.cls.weight, std=cls_init_std)
            if class_prior_file:
                freq = torch.tensor(json.load(open(class_prior_file))["freq"], dtype=torch.float32)
                assert len(freq) == n_classes, f"{class_prior_file}: {len(freq)} classes vs head {n_classes}"
                with torch.no_grad():
                    self.cls.bias.copy_(torch.log(freq.clamp_min(1e-6)))
            else:
                nn.init.zeros_(self.cls.bias)

    def pretrained_param_names(self) -> List[str]:
        return [f"dec.{n}" for n, p in self.dec.named_parameters() if p.requires_grad]

    @staticmethod
    def _at(e: torch.Tensor, R: int) -> torch.Tensor:
        r = e.shape[-1]
        if R == r:
            return e
        if R < r:
            return F.avg_pool3d(e, r // R)
        return F.interpolate(e, scale_factor=R // r, mode="nearest")

    def _run(self, blk, h):
        if self.grad_checkpoint and self.training and h.requires_grad:
            return checkpoint(blk, h, use_reentrant=False)
        return blk(h)

    def trunk(self, x0: torch.Tensor, layout: Optional[torch.Tensor]) -> torch.Tensor:
        """The 64^3 feature after out_layer's LN and SiLU; layout None = the plain decoder (tests)."""
        dec = self.dec
        e = self.embed(layout.to(x0.dtype)) if (layout is not None and self.use_layout) else None
        h = dec.input_layer(x0)
        if e is not None:
            h = h + self.proj["16"](self._at(e, 16))
        h = dec.middle_block(h)
        r = 16
        for blk in dec.blocks:
            h = self._run(blk, h) if r > 16 else blk(h)
            if isinstance(blk, UpsampleBlock3d):
                r *= 2
                if e is not None:
                    h = h + self.proj[str(r)](self._at(e, r))
        return dec.out_layer[1](dec.out_layer[0](h))

    def occupancy(self, x0: torch.Tensor, layout: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Occupancy logits [B, 64^3] of the (fine-tuned) trunk; with layout None at init == the pretrained decoder."""
        return self.dec.out_layer[2](self.trunk(x0, layout))[:, 0]

    def forward(self, x0: torch.Tensor, layout: torch.Tensor, **unused) -> torch.Tensor:
        return self.cls(self.trunk(x0, layout))


HEADS = {"TokenConvHead": TokenConvHead, "SSDecInitHead": SSDecInitHead}


def build_head(cfg: dict, info: dict, n_classes: int, latent_channels: int, layout_channels: int) -> nn.Module:
    assert cfg["name"] in HEADS, f"unknown head {cfg['name']} ({list(HEADS)})"
    return HEADS[cfg["name"]](info, n_classes, latent_channels, layout_channels, **cfg.get("args", {}))
