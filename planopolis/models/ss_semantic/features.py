"""
P2 frozen feature extractors (uwm/docs/experiments/P2_semantic_head.md, "Feature policy" / "Implementation notes" 6).

An extractor maps a batch of clean SS latents x0 [B, 8, 16^3] and layouts [B, C_L, 16^3] to named feature tensors,
with no gradients and fixed numerics (its own autocast, independent of the trainer's mixed precision). It reports
what it produces through info(), which the head builder reads. SemanticFeatures runs the configured set:

    "features": {
        "tokens": {"name": "renoise_tokens", "args": {"blocks": [21, 23, 25], "ts": [0.5, 0.75]}},
        "skips":  {"name": "ss_decoder_skips", "args": {"taps": [1, 4, 7]}}
    }

Outputs (keys of the returned dict, passed to the head as keyword arguments):
    tokens      [B, n_maps, 4096, 1536] bf16, map j = (blocks[j // len(ts)], ts[j % len(ts)]); token = x*256 + y*16 + z
    skips       list of [B, C_i, R_i^3] fp32 SS-decoder activations (16^3 x 512, 32^3 x 128, 64^3 x 32 by default)
    occ_logits  [B, 64, 64, 64] fp32 decoder occupancy logit (> 0 = occupied, the inference gate)

New extractors: subclass FeatureExtractor, register in FEATURES; the head takes what it needs from the dict.
"""

import json
import os
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn

from ...modules.utils import manual_cast
from ..layout_sparse_structure_flow import build_layout_ss_flow_model


def parse_run_spec(spec: str):
    """'<run_dir>[:<step>]' -> (run_dir, step or None = best.json)."""
    if ":" in spec and spec.rsplit(":", 1)[1].isdigit():
        run_dir, step = spec.rsplit(":", 1)
        return run_dir, int(step)
    return spec, None


def load_e12(run_spec: str, device="cuda"):
    """
    Frozen E1-2 SS flow from '<run_dir>[:<step>]' (EMA checkpoint; step default = best.json), as eval_layout_ss.load_run
    + build_model. Returns (model in eval mode, its run config).
    """
    run_dir, step = parse_run_spec(run_spec)
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    if step is None:
        step = json.load(open(os.path.join(run_dir, "best.json")))["step"]
    ema = cfg["trainer"]["args"]["ema_rate"][0]
    ckpt = os.path.join(run_dir, "ckpts", f"denoiser_ema{ema}_step{int(step):07d}.pt")
    model = build_layout_ss_flow_model(cfg["models"]["denoiser"])
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
    model = model.to(device).eval().requires_grad_(False)
    model.ckpt_path = ckpt
    return model, cfg


class FeatureExtractor(nn.Module):
    """Frozen; forward(x0, layout, eps=None) -> {name: tensor}. Extractors own no trainable parameters."""

    outputs: Sequence[str] = ()

    def info(self) -> dict:
        raise NotImplementedError


class RenoiseTokens(FeatureExtractor):
    """
    Re-noise policy: x_t = (1 - t) x0 + (sigma_min + (1 - sigma_min) t) eps for every t in ts (one frozen E1-2 forward
    each, batched together), layout on, conditional branch only, no CFG, cond_2D zeros; the outputs of the listed
    blocks. The forward stops after the last listed block (the blocks after it do not affect these outputs).

    Args:
        blocks: block indices to read.
        ts: timesteps in [0, 1] (the model is called with t * 1000).
        share_eps: the same eps for all ts of a sample (as the layer probe); else one eps per t.
    """

    outputs = ("tokens",)

    def __init__(self, e12, e12_cfg, blocks: Sequence[int] = (21, 23, 25), ts: Sequence[float] = (0.5, 0.75), share_eps: bool = True):
        super().__init__()
        self.e12 = e12
        targs = e12_cfg["trainer"]["args"]
        self.sigma_min = float(targs.get("sigma_min", 1e-5))
        self.null_tokens = int(targs.get("null_cond_tokens", 1029))
        self.null_channels = int(targs.get("null_cond_channels", 1024))
        self.blocks = [int(b) for b in blocks]
        self.ts = [float(t) for t in ts]
        self.share_eps = share_eps
        assert self.blocks == sorted(set(self.blocks)) and self.blocks[-1] < len(e12.blocks), self.blocks

    def info(self):
        maps = [(b, t) for b in self.blocks for t in self.ts]
        return {"tokens": {"maps": maps, "blocks": self.blocks, "ts": self.ts, "dim": self.e12.model_channels,
                           "grid": self.e12.resolution}}

    def noised(self, x0: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        """[T * B, ...] t-major."""
        T = len(self.ts)
        if self.share_eps:
            eps = eps[None].expand(T, *eps.shape)
        else:
            eps = eps.view(T, *x0.shape)
        t = torch.tensor(self.ts, device=x0.device, dtype=x0.dtype).view(T, 1, 1, 1, 1, 1)
        x_t = (1 - t) * x0[None] + (self.sigma_min + (1 - self.sigma_min) * t) * eps
        return x_t.reshape(-1, *x0.shape[1:])

    def eps_shape(self, x0):
        return tuple(x0.shape) if self.share_eps else (len(self.ts) * x0.shape[0],) + tuple(x0.shape[1:])

    def run_blocks(self, x: torch.Tensor, t: torch.Tensor, cond: dict) -> Dict[int, torch.Tensor]:
        """LayoutSparseStructureFlowModel.forward up to the last listed block; {block: [N, R^3, C]}."""
        m = self.e12
        B = x.shape[0]
        h = x.view(*x.shape[:2], -1).permute(0, 2, 1).contiguous()
        h = m.input_layer(h)
        if m.pe_mode == "ape":
            h = h + m.pos_emb[None]
        t_emb = m.t_embedder(t)
        if m.share_mod:
            t_emb = m.adaLN_modulation(t_emb)
        t_emb = manual_cast(t_emb, m.dtype)
        h = manual_cast(h, m.dtype)
        cond_2D = manual_cast(cond["cond_2D"], m.dtype)
        L = cond["layout"].reshape(B, m.layout_channels, -1).permute(0, 2, 1)
        c3d = m.layout_embed(L.to(m.layout_embed[0].weight.dtype))
        mask = cond["layout_mask"].float().view(B, 1, 1)
        out = {}
        for i, block in enumerate(m.blocks[: self.blocks[-1] + 1]):
            h = h + manual_cast(mask * m.proj_linears[i](c3d), m.dtype)
            h = block(h, t_emb, cond_2D, m.rope_phases)
            if i in self.blocks:
                out[i] = h
        return out

    @torch.no_grad()
    def forward(self, x0: torch.Tensor, layout: torch.Tensor, eps: Optional[torch.Tensor] = None) -> dict:
        B, T = x0.shape[0], len(self.ts)
        x0 = x0.float()
        if eps is None:
            eps = torch.randn(self.eps_shape(x0), device=x0.device)
        x_t = self.noised(x0, eps.to(x0.device).float())
        t = torch.tensor(self.ts, device=x0.device).repeat_interleave(B) * 1000
        lay = layout.float()[None].expand(T, *layout.shape).reshape(-1, *layout.shape[1:])
        cond = {
            "cond_2D": torch.zeros(T * B, self.null_tokens, self.null_channels, device=x0.device),
            "layout": lay,
            "layout_mask": torch.ones(T * B, device=x0.device),
        }
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            hs = self.run_blocks(x_t, t, cond)
        # [T * B, R^3, C] per block -> [B, n_maps, R^3, C], map = (block, t) block-major
        tokens = torch.stack([hs[b].view(T, B, *hs[b].shape[1:]) for b in self.blocks], 0)  # [nb, T, B, R^3, C]
        tokens = tokens.permute(2, 0, 1, 3, 4).reshape(B, len(self.blocks) * T, *hs[self.blocks[0]].shape[1:])
        return {"tokens": tokens}


class ZeroTokens(RenoiseTokens):
    """The tokens-zeroed ablation (= H1-c): same shapes and info as RenoiseTokens, all zero, no E1-2 forward."""

    @torch.no_grad()
    def forward(self, x0, layout, eps=None):
        n = len(self.blocks) * len(self.ts)
        R3, C = self.e12.resolution**3, self.e12.model_channels
        return {"tokens": torch.zeros((), dtype=torch.bfloat16, device=x0.device).expand(x0.shape[0], n, R3, C)}


class SSDecoderSkips(FeatureExtractor):
    """
    Frozen SS-VAE decoder on x0: the activations after decoder.blocks[taps] (cast to fp32) and the occupancy logit.
    SparseStructureDecoder.blocks = [Res512, Res512, Up->128, Res128, Res128, Up->32, Res32, Res32], so taps
    (1, 4, 7) give 16^3 x 512, 32^3 x 128, 64^3 x 32. taps = [] gives only the occupancy (no skips).
    """

    outputs = ("skips", "occ_logits")

    def __init__(self, decoder, taps: Sequence[int] = (1, 4, 7)):
        super().__init__()
        self.decoder = decoder
        self.taps = [int(i) for i in taps]

    def _channels(self, i):
        blk = self.decoder.blocks[i]
        return getattr(blk, "out_channels")

    def info(self):
        res = self.decoder_res()
        return {"skips": {"channels": [self._channels(i) for i in self.taps], "res": [res[i] for i in self.taps]}}

    def decoder_res(self):
        r, out = 16, []
        for blk in self.decoder.blocks:
            if blk.__class__.__name__ == "UpsampleBlock3d":
                r *= 2
            out.append(r)
        return out

    @torch.no_grad()
    def forward(self, x0, layout=None, eps=None):
        dec = self.decoder
        with torch.autocast(device_type="cuda", enabled=False):
            x = x0.to(next(dec.input_layer.parameters()).dtype)
            h = dec.input_layer(x).type(dec.dtype)
            h = dec.middle_block(h)
            skips = []
            for i, block in enumerate(dec.blocks):
                h = block(h)
                if i in self.taps:
                    skips.append(h.float())
            occ = dec.out_layer(h.type(x.dtype)).float()[:, 0]
        return {"skips": skips, "occ_logits": occ}


FEATURES = {"renoise_tokens": RenoiseTokens, "zero_tokens": ZeroTokens, "ss_decoder_skips": SSDecoderSkips}
NEEDS_E12 = ("renoise_tokens", "zero_tokens")
NEEDS_DECODER = ("ss_decoder_skips",)


class SemanticFeatures(nn.Module):
    """
    The frozen part of the pipeline: E1-2 (if an extractor or the sampler needs it), the SS decoder, the extractors.

    Args:
        cfg: {"e12": "<run_dir>[:<step>]", "ss_dec": "<path without extension>", "extractors": {name: {"name", "args"}}}
        load_e12_always: also load E1-2 when no extractor needs it (sampling generated latents).
    """

    def __init__(self, cfg: dict, device="cuda", load_e12_always: bool = False):
        super().__init__()
        from ...utils.inference_ops import load_ss_decoder

        ex_cfg = cfg["extractors"]
        names = [c["name"] for c in ex_cfg.values()]
        for n in names:
            assert n in FEATURES, f"unknown feature extractor {n} ({list(FEATURES)})"
        self.e12, self.e12_cfg = None, None
        if load_e12_always or any(n in NEEDS_E12 for n in names):
            self.e12, self.e12_cfg = load_e12(cfg["e12"], device)
        self.decoder = load_ss_decoder(cfg["ss_dec"], device).requires_grad_(False)
        self.extractors = nn.ModuleDict()
        for key, c in ex_cfg.items():
            args = dict(c.get("args", {}))
            if c["name"] in NEEDS_E12:
                self.extractors[key] = FEATURES[c["name"]](self.e12, self.e12_cfg, **args)
            elif c["name"] in NEEDS_DECODER:
                self.extractors[key] = FEATURES[c["name"]](self.decoder, **args)
            else:
                self.extractors[key] = FEATURES[c["name"]](**args)
        self.eval()

    def train(self, mode: bool = True):  # always frozen
        return super().train(False)

    def info(self) -> dict:
        out = {}
        for ex in self.extractors.values():
            out.update(ex.info())
        return out

    def eps_shapes(self, x0) -> Dict[str, tuple]:
        """Noise shapes of the extractors that take eps (for fixed-noise evaluation)."""
        return {k: ex.eps_shape(x0) for k, ex in self.extractors.items() if hasattr(ex, "eps_shape")}

    @torch.no_grad()
    def forward(self, x0: torch.Tensor, layout: torch.Tensor, eps: Optional[Dict[str, torch.Tensor]] = None) -> dict:
        out = {}
        for k, ex in self.extractors.items():
            out.update(ex(x0, layout, None if eps is None else eps.get(k)))
        if "occ_logits" not in out:
            out["occ_logits"] = SSDecoderSkips(self.decoder, taps=())(x0)["occ_logits"]
        return out

    @torch.no_grad()
    def decode_occupancy(self, x0):
        return SSDecoderSkips(self.decoder, taps=())(x0)["occ_logits"] > 0
