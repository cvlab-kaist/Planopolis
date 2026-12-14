"""
E1-2 (docs/experiments/E1-2_extrusion_lift.md): SS flow with a dense layout added to every block.

    c3d   = Embed(L)                   # Linear(C_L, 1024) -> SiLU -> Linear(1024, 1024), shared
    h_i  += m * proj_linear_i(c3d)     # zero-init weight & bias, one per block (GenRecon's dense path)
    cross-attn cond = zeros            # unchanged pretrained path

L is the pooled one-hot extrusion [B, C_L, 16, 16, 16] (C_L = the dataset's labels + empty, or 2), flattened in the same order as x_t. The CFG null
is the mask m in {0, 1}: m = 0 skips the layout term entirely (including its biases), while L = 0 is a
real input meaning "all air".

S1v2 Arm 2 (docs/experiments/S1v2_layout_enc_cmp_and_poc_plan.md, layout "encoder": "ss_enc"): L is the unpooled
64^3 layout fraction [B, C_L, 64, 64, 64] (onehot: empty, classes, unknown), and Embed is
    feat = SS-encoder body(L)          # TRELLIS ss_enc_conv3d_16l8 without out_layer: [B, 512, 16, 16, 16]
    c3d  = Linear(512, 1024) -> SiLU -> Linear(1024, 1024) per latent cell
The body starts from the pretrained SS encoder with conv_in inflated 1 -> C_L: every surface-class channel gets the
pretrained kernel, empty and unknown get 0 (the class channels sum to the occupancy the encoder was trained on).
"""

from typing import *

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..modules.utils import manual_cast
from .sparse_structure_flow import SparseStructureFlowModel


DEFAULT_SS_ENC = None  # release: the config gives the TRELLIS SS encoder ("@ss_encoder", planopolis.weights)


class SSEncoderBody(nn.Module):
    """TRELLIS SparseStructureEncoder without out_layer, conv_in inflated 1 -> in_channels (S1v2 Arm 2).
    [B, C, 64, 64, 64] -> [B, channels[-1], 16, 16, 16] (fp32 weights; the trainer's autocast sets the compute dtype)."""

    def __init__(self, in_channels: int, inflate_channels: Sequence[int], ckpt: Optional[str] = DEFAULT_SS_ENC):
        super().__init__()
        import json

        from .sparse_structure_vae import SparseStructureEncoder

        args = dict(json.load(open(f"{ckpt or DEFAULT_SS_ENC}.json"))["args"])
        assert args["in_channels"] == 1, "inflation expects the 1-channel occupancy encoder"
        enc = SparseStructureEncoder(**{**args, "in_channels": in_channels, "use_fp16": False})
        if ckpt is not None:
            from safetensors.torch import load_file

            sd = load_file(f"{ckpt}.safetensors")
            w = sd["input_layer.weight"].float()  # [32, 1, 3, 3, 3]
            wi = torch.zeros(w.shape[0], in_channels, *w.shape[2:])
            wi[:, list(inflate_channels)] = w  # every class channel: the pretrained kernel; the others 0
            sd = {k: v.float() for k, v in sd.items() if not k.startswith("out_layer.")}
            sd["input_layer.weight"] = wi
            missing, unexpected = enc.load_state_dict(sd, strict=False)
            assert not unexpected and all(k.startswith("out_layer.") for k in missing), (missing, unexpected)
        self.input_layer, self.blocks, self.middle_block = enc.input_layer, enc.blocks, enc.middle_block
        self.out_channels = args["channels"][-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_layer(x)
        for block in self.blocks:
            h = block(h)
        return self.middle_block(h)


class LayoutSparseStructureFlowModel(SparseStructureFlowModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.layout_channels = None
        self.layout_embed = None
        self.layout_encoder = None
        self.layout_res = None

    def add_layout_injection(self, layout_channels: int, encoder: str = "mlp", ss_enc: Optional[str] = DEFAULT_SS_ENC,
                             layout_res: Optional[int] = None) -> None:
        """
        Add the new layers. Call after apply_lora so the freeze does not catch them
        (as GenRecon's build_single_model does with add_projections).
            encoder "mlp":    the E1-2 per-cell MLP on the 16^3 layout fraction
            encoder "ss_enc": S1v2 Arm 2, the pretrained-inflated SS-encoder body on the 64^3 layout fraction (onehot
                              layout: channel 0 = empty, 1 .. C-2 = classes, C-1 = unknown), then the MLP from 512
        ss_enc: pretrained SS encoder (path without .json / .safetensors); None = random init (tests only).
        """
        self.layout_channels = layout_channels
        if encoder == "mlp":
            self.layout_res = layout_res or self.resolution
            assert self.layout_res == self.resolution, "the MLP layout path works on the latent grid"
            in_feat = layout_channels
        elif encoder == "ss_enc":
            self.layout_res = layout_res or 4 * self.resolution
            assert self.layout_res == 4 * self.resolution, "the SS-encoder body downsamples by 4"
            assert layout_channels >= 3, "ss_enc needs the onehot layout (empty, classes, unknown)"
            self.layout_encoder = SSEncoderBody(layout_channels, range(1, layout_channels - 1), ss_enc)
            in_feat = self.layout_encoder.out_channels
        else:
            raise ValueError(f"unknown layout encoder {encoder!r} (mlp | ss_enc)")
        self.layout_embed = nn.Sequential(
            nn.Linear(in_feat, self.cond_channels),
            nn.SiLU(),
            nn.Linear(self.cond_channels, self.cond_channels),
        )
        self.proj_linears = nn.ModuleList(
            [nn.Linear(self.cond_channels, self.model_channels) for _ in range(self.num_blocks)]
        )
        for proj_linear in self.proj_linears:
            nn.init.zeros_(proj_linear.weight)
            nn.init.zeros_(proj_linear.bias)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: dict,  # {"cond_2D": [B, T, D], "layout": [B, C_L, R, R, R], "layout_mask": [B]}
    ) -> torch.Tensor:
        assert [*x.shape] == [
            x.shape[0],
            self.in_channels,
            *[self.resolution] * 3,
        ], f"Input shape mismatch, got {x.shape}, expected {[x.shape[0], self.in_channels, *[self.resolution] * 3]}"
        B = x.shape[0]

        h = x.view(*x.shape[:2], -1).permute(0, 2, 1).contiguous()

        h = self.input_layer(h)
        if self.pe_mode == "ape":
            h = h + self.pos_emb[None]
        t_emb = self.t_embedder(t)
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)
        t_emb = manual_cast(t_emb, self.dtype)
        h = manual_cast(h, self.dtype)
        cond_2D = manual_cast(cond["cond_2D"], self.dtype)  # [B, T, D]
        assert cond_2D.ndim == 3 and cond_2D.shape[0] == B, f"bad cond_2D shape {tuple(cond_2D.shape)}"

        c3d, m = None, None
        layout = cond.get("layout")
        if self.proj_linears is not None and layout is not None:
            lres = self.layout_res or self.resolution
            assert [*layout.shape] == [B, self.layout_channels, *[lres] * 3], (
                f"Layout shape mismatch, got {tuple(layout.shape)}, "
                f"expected {[B, self.layout_channels, *[lres] * 3]}"
            )
            if self.layout_encoder is not None:  # [B, C_L, 64^3] -> [B, 512, 16^3]
                layout = self.layout_encoder(layout.to(self.layout_embed[0].weight.dtype))
            L = layout.reshape(B, layout.shape[1], -1).permute(0, 2, 1)  # [B, R^3, C], same order as h
            c3d = self.layout_embed(L.to(self.layout_embed[0].weight.dtype))  # [B, R^3, cond_channels]
            mask = cond.get("layout_mask")
            m = torch.ones(B, device=x.device) if mask is None else mask.to(x.device)
            m = m.float().view(B, 1, 1)

        for i, block in enumerate(self.blocks):
            if c3d is not None:
                h = h + manual_cast(m * self.proj_linears[i](c3d), self.dtype)
            h = block(h, t_emb, cond_2D, self.rope_phases)

        h = manual_cast(h, x.dtype)
        h = F.layer_norm(h, h.shape[-1:])
        h = self.out_layer(h)

        h = h.permute(0, 2, 1).view(h.shape[0], h.shape[2], *[self.resolution] * 3).contiguous()

        return h


def resolve_layout_channels(model_cfg: dict, layout_channels: int) -> dict:
    """
    Fill model_cfg["layout"]["layout_channels"] from the data (the store's label set and the layout
    mode). A value already in the config must agree with the data.
    """
    layout = dict(model_cfg.get("layout") or {})
    given = layout.get("layout_channels")
    if given is not None and int(given) != int(layout_channels):
        raise ValueError(f"config layout_channels={given} but the data gives {layout_channels}")
    layout["layout_channels"] = int(layout_channels)
    return {**model_cfg, "layout": layout}


def build_layout_ss_flow_model(model_cfg, layout_channels: Optional[int] = None) -> LayoutSparseStructureFlowModel:
    """
    Model + LoRA (as GenRecon's build_single_model) + the new layout layers, added after the freeze.
    layout_channels comes from the data (see resolve_layout_channels) unless the config already has it.
    """
    from ..modules.lora import apply_lora

    if layout_channels is not None:
        model_cfg = resolve_layout_channels(model_cfg, layout_channels)
    assert (model_cfg.get("layout") or {}).get("layout_channels") is not None, "layout_channels is not set"
    model = LayoutSparseStructureFlowModel(**model_cfg["args"])
    if model_cfg.get("lora") is not None:
        model = apply_lora(model, model_cfg["lora"])
    model.add_layout_injection(**model_cfg["layout"])
    return model
