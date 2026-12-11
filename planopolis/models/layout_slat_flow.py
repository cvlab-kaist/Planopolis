"""
E2 (uwm docs/experiments/E2_shape_slat_dino_cond.md): shape SLAT flow conditioned on encoded layout maps.

    maps {name: [B, 3, S, S]} --encode_cond--> tokens {name: [B, T, D]}
    forward(x_t, t, {"tokens" | "maps", "keep": {name: [B]}}) -> v

The condition is split into swappable parts (planopolis/modules/layout_cond):
    sources    {name: {"render": <layout_maps renderer>, "encoder": <encoder name>}}
    encoders   {name: {"name": <ENCODERS key>, "args": {...}}}; sources may share one encoder, which then
               runs once on the images of all its sources
    injectors  [{"name": <INJECTORS key>, "args": {...}}]; their contexts are concatenated along tokens
               (all-zero [B, 1, D] if none gives one), their block terms are added before every block
The keep mask is read by the injectors only; a missing source in keep counts as kept.
No sources (condition.sources = {}, injectors = []) is the unconditional model: the context is always the
all-zero [B, 1, D] (TRELLIS.2's own null condition), no encoder is built and no maps are needed.

Token sources (condition.token_sources {name: {"channels": C}}, e.g. "seg" = the segmented-SS condition) are
per-token inputs that need no encoder: the caller passes them in the tokens dict as [N, C] rows aligned with
x.feats (encode_cond(maps, token_feats)); they have keep masks like map sources (source_names lists both) and
are read by the token_add injector.

Frozen encoders live outside the module tree (no parameters, state_dict, optimiser or DDP) and follow
the model's device on first use. With all sources dropped the injectors reproduce the pretrained model's
unconditional input (xattn_concat: all-zero context; sparse_column_add: no term), which
data_toolkit_city/check_slat_layout.py (C3) verifies.
"""

from collections import OrderedDict
from typing import *

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..modules import sparse as sp
from ..modules.layout_cond import CondEncoder, build_encoder, build_injector
from ..modules.utils import manual_cast
from .structured_latent_flow import SLatFlowModel


class LayoutSLatFlowModel(SLatFlowModel):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cond_sources: Optional[Dict[str, dict]] = None
        self.cond_encoders = None  # nn.ModuleDict of trainable encoders
        self.cond_injectors = None  # nn.ModuleList
        self.token_sources: Dict[str, dict] = OrderedDict()
        self.__dict__["_frozen_encoders"] = {}  # plain dict: not registered as submodules

    # ------------------------------------------------------------------------------------------
    # condition
    # ------------------------------------------------------------------------------------------

    def add_layout_condition(self, sources: dict, encoders: dict, injectors: list, token_sources: Optional[dict] = None, **_) -> None:
        """Add encoders and injectors. Call after apply_lora so the freeze does not catch the new layers."""
        assert bool(sources or token_sources) == bool(injectors), "sources and injectors go together (both empty = unconditional)"
        self.cond_sources = OrderedDict((name, dict(cfg)) for name, cfg in (sources or {}).items())
        self.token_sources = OrderedDict((name, dict(cfg)) for name, cfg in (token_sources or {}).items())
        clash = set(self.cond_sources) & set(self.token_sources)
        assert not clash, f"names used as both map and token sources: {sorted(clash)}"
        used = list(OrderedDict.fromkeys(cfg["encoder"] for cfg in self.cond_sources.values()))
        trainable = {}
        for name in used:
            if name not in encoders:
                raise KeyError(f"source encoder '{name}' is not defined in condition.encoders")
            enc = build_encoder(encoders[name])
            if enc.trainable:
                trainable[name] = enc
            else:
                self._frozen_encoders[name] = enc
        self.cond_encoders = nn.ModuleDict(trainable)
        info = {s: self.encoder(cfg["encoder"]).info for s, cfg in self.cond_sources.items()}
        self.cond_injectors = nn.ModuleList(
            [
                build_injector(
                    cfg,
                    sources=list(self.cond_sources),
                    enc_info=info,
                    model_channels=self.model_channels,
                    cond_channels=self.cond_channels,
                    num_blocks=self.num_blocks,
                    resolution=self.resolution,
                    token_sources=self.token_sources,
                )
                for cfg in injectors
            ]
        )

    @property
    def source_names(self) -> List[str]:
        """Every condition with a keep mask: map sources (config order), then token sources."""
        return list(self.cond_sources) + list(self.token_sources)

    @property
    def map_source_names(self) -> List[str]:
        """Sources rendered from layout maps (dataset items carry their images)."""
        return list(self.cond_sources)

    def encoder(self, name: str) -> CondEncoder:
        if self.cond_encoders is not None and name in self.cond_encoders:
            return self.cond_encoders[name]
        return self._frozen_encoders[name]

    def encode_cond(self, maps: Dict[str, torch.Tensor], token_feats: Optional[Dict[str, torch.Tensor]] = None) -> Dict[str, torch.Tensor]:
        """Rendered maps {source: [B, 3, S, S]} -> tokens {source: [B, T, D]}; one call per encoder.
        token_feats {token source: [N, C]} (rows aligned with the SLAT tokens) are passed through."""
        tokens = dict(token_feats or {})
        by_encoder = OrderedDict()
        for s, cfg in self.cond_sources.items():
            by_encoder.setdefault(cfg["encoder"], []).append(s)
        for name, srcs in by_encoder.items():
            enc = self.encoder(name)
            images = torch.cat([maps[s] for s in srcs], 0)
            if not enc.trainable:
                if next(enc.parameters()).device != images.device:
                    enc.to(images.device)
                with torch.no_grad(), torch.autocast(device_type=images.device.type, dtype=torch.bfloat16):
                    out = enc(images)
            else:
                out = enc(images)
            for s, t in zip(srcs, out.split([maps[s].shape[0] for s in srcs], 0)):
                tokens[s] = t
        return tokens

    def _condition(self, cond: dict, x: sp.SparseTensor):
        tokens = cond.get("tokens")
        if tokens is None:
            tokens = self.encode_cond(cond.get("maps") or {}, cond.get("token_feats"))
        B = x.shape[0]
        keep = dict(cond.get("keep") or {})
        for s in self.source_names:
            k = keep.get(s)
            keep[s] = torch.ones(B, device=x.device) if k is None else torch.as_tensor(k, device=x.device).float().view(B)
        outs = [inj(tokens, keep, x) for inj in self.cond_injectors]
        contexts = [o.context for o in outs if o.context is not None]
        context = torch.cat(contexts, 1) if contexts else torch.zeros(B, 1, self.cond_channels, device=x.device)
        adds = [o.block_add for o in outs if o.block_add is not None]
        return context, adds

    # ------------------------------------------------------------------------------------------

    def forward(self, x: sp.SparseTensor, t: torch.Tensor, cond: dict, **kwargs) -> sp.SparseTensor:
        context, adds = self._condition(cond, x)

        h = self.input_layer(x)
        h = manual_cast(h, self.dtype)
        t_emb = self.t_embedder(t)
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)
        t_emb = manual_cast(t_emb, self.dtype)
        context = manual_cast(context, self.dtype)
        assert context.ndim == 3 and context.shape[0] == x.shape[0], f"bad context shape {tuple(context.shape)}"

        if self.pe_mode == "ape":
            pe = self.pos_embedder(h.coords[:, 1:])
            h = h + manual_cast(pe, self.dtype)

        for i, block in enumerate(self.blocks):
            for add in adds:
                h = h.replace(h.feats + manual_cast(add(i), self.dtype))
            h = block(h, t_emb, context)

        h = manual_cast(h, x.dtype)
        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        h = self.out_layer(h)
        return h


def build_layout_slat_flow_model(model_cfg: dict, condition_cfg: dict) -> LayoutSLatFlowModel:
    """Model + LoRA (as GenRecon's build_single_model) + the condition layers, added after the freeze."""
    from ..modules.lora import apply_lora

    model = LayoutSLatFlowModel(**model_cfg["args"])
    if model_cfg.get("lora") is not None:
        model = apply_lora(model, model_cfg["lora"])
    model.add_layout_condition(**condition_cfg)
    return model
