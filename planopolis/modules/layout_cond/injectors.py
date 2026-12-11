"""
E2 condition injectors: encoder tokens + keep mask -> what the SLAT flow consumes.

An injector returns an InjectOut with
    context:   [B, T, D] cross-attention context (or None), concatenated over injectors along tokens;
    block_add: f(i) -> [N, model_channels] additive term for block i (or None), added before the block.
Each injector decides what a dropped source (keep = 0) means for its own mechanism; this is the only
place the CFG null is materialised. Images and tokens are never zeroed upstream.

    xattn_concat (M1)       context = concat_s keep_s * (tokens_s + e_s); e_s zero-init per source.
                            All sources dropped = all-zero context = TRELLIS.2's own null condition.
    sparse_column_add (M2)  patch over each token's (x, y) column -> Linear_s -> sum_s keep_s * (.) -> c;
                            h_i += proj_i(c), proj_i zero-init (GenRecon's cond_3D path with a top-down
                            orthographic projection). keep = 0 removes the source's term incl. its bias.
    token_add               per-token features of token sources (condition.token_sources, e.g. "seg": 19 class
                            fractions of the segmented SS) -> embed_s (Linear, SiLU, Linear) -> c = sum_s keep_s *
                            embed_s; h_i += m * proj_i(c), proj_i zero-init, m = 1 if any of its sources is kept.
                            The E1-2 lifted-layout injection per sparse token; m = 0 removes the whole term (bias
                            too), so keep = 0 and step 0 reproduce the unconditional model exactly.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn

from ..sparse import SparseTensor
from .encoders import EncoderInfo


@dataclass
class InjectOut:
    context: Optional[torch.Tensor] = None
    block_add: Optional[Callable[[int], torch.Tensor]] = None


class Injector(nn.Module):
    """
    Args (filled by the model):
        sources: source names in config order.
        enc_info: EncoderInfo per source.
        model_channels / cond_channels / num_blocks / resolution: of the flow model.
    """

    def __init__(
        self,
        sources: List[str],
        enc_info: Dict[str, EncoderInfo],
        model_channels: int,
        cond_channels: int,
        num_blocks: int,
        resolution: int,
        token_sources: Optional[Dict[str, dict]] = None,
    ):
        super().__init__()
        self.token_sources = dict(token_sources or {})
        self.sources = list(sources)
        self.enc_info = dict(enc_info)
        self.model_channels = model_channels
        self.cond_channels = cond_channels
        self.num_blocks = num_blocks
        self.resolution = resolution

    def forward(self, tokens: Dict[str, torch.Tensor], keep: Dict[str, torch.Tensor], x: SparseTensor) -> InjectOut:
        raise NotImplementedError


class XAttnConcat(Injector):
    def __init__(self, *args, source_embedding: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        for s in self.sources:
            assert self.enc_info[s].dim == self.cond_channels, (
                f"xattn_concat: source '{s}' gives {self.enc_info[s].dim}-d tokens, cross-attention takes {self.cond_channels}"
            )
        self.source_embedding = nn.ParameterDict(
            {s: nn.Parameter(torch.zeros(self.cond_channels)) for s in self.sources} if source_embedding else {}
        )

    def forward(self, tokens, keep, x):
        parts = []
        for s in self.sources:
            t = tokens[s].float()
            if s in self.source_embedding:
                t = t + self.source_embedding[s]
            parts.append(keep[s].float().view(-1, 1, 1) * t)
        return InjectOut(context=torch.cat(parts, 1))


class SparseColumnAdd(Injector):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.source_linear = nn.ModuleDict({s: nn.Linear(self.enc_info[s].dim, self.cond_channels) for s in self.sources})
        self.proj_linears = nn.ModuleList([nn.Linear(self.cond_channels, self.model_channels) for _ in range(self.num_blocks)])
        for p in self.proj_linears:
            nn.init.zeros_(p.weight)
            nn.init.zeros_(p.bias)

    def patch_index(self, coords: torch.Tensor, grid: int) -> torch.Tensor:
        """Token (x, y) -> row-major patch index; image row 0 is the +y edge (layout_maps)."""
        R = self.resolution
        col = (coords[:, 1].long() * grid) // R
        row = ((R - 1 - coords[:, 2].long()) * grid) // R
        return row * grid + col

    def forward(self, tokens, keep, x):
        b = x.coords[:, 0].long()
        c = 0
        for s in self.sources:
            info = self.enc_info[s]
            grid_tokens = tokens[s][:, info.n_prefix :]  # [B, G * G, D]
            assert grid_tokens.shape[1] == info.grid**2, f"source '{s}': {grid_tokens.shape[1]} patch tokens, expected {info.grid}^2"
            feats = grid_tokens[b, self.patch_index(x.coords, info.grid)].float()  # [N, D]
            c = c + keep[s].float()[b, None] * self.source_linear[s](feats)
        return InjectOut(block_add=lambda i: self.proj_linears[i](c))


class TokenAdd(Injector):
    """
    Args:
        inputs: token sources this injector reads (default: all of condition.token_sources); each needs
            "channels" in its token_sources config. tokens[name] is [N, channels], rows aligned with x.feats.
        hidden: width of the embedding MLP (default cond_channels).
    """

    def __init__(self, *args, inputs: Optional[List[str]] = None, hidden: Optional[int] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.inputs = list(inputs) if inputs is not None else list(self.token_sources)
        assert self.inputs, "token_add needs at least one token source (condition.token_sources)"
        missing = [n for n in self.inputs if n not in self.token_sources]
        assert not missing, f"token_add inputs {missing} are not in condition.token_sources"
        hidden = hidden or self.cond_channels
        self.embed = nn.ModuleDict(
            {
                n: nn.Sequential(nn.Linear(int(self.token_sources[n]["channels"]), hidden), nn.SiLU(), nn.Linear(hidden, self.cond_channels))
                for n in self.inputs
            }
        )
        self.proj_linears = nn.ModuleList([nn.Linear(self.cond_channels, self.model_channels) for _ in range(self.num_blocks)])
        for p in self.proj_linears:
            nn.init.zeros_(p.weight)
            nn.init.zeros_(p.bias)

    def forward(self, tokens, keep, x):
        if all(not bool((keep[n] > 0).any()) for n in self.inputs):
            # nothing kept (CFG null pass): no term at all, so the pass is bit-exact to the unconditional model
            # (adding a zero tensor before each block changes the bf16 rounding of the attention path)
            return InjectOut()
        b = x.coords[:, 0].long()
        c, m = 0, 0
        for n in self.inputs:
            f = tokens.get(n)
            assert f is not None, f"token source '{n}' missing from the condition tokens (pass its per-token features)"
            assert f.shape[0] == x.feats.shape[0], f"token source '{n}': {f.shape[0]} rows for {x.feats.shape[0]} tokens"
            k = keep[n].float()[b, None]
            c = c + k * self.embed[n](f.to(x.feats.device).float())
            m = torch.maximum(torch.as_tensor(m, device=k.device, dtype=k.dtype), k)
        return InjectOut(block_add=lambda i: m * self.proj_linears[i](c))


INJECTORS = {"xattn_concat": XAttnConcat, "sparse_column_add": SparseColumnAdd, "token_add": TokenAdd}


def build_injector(cfg: dict, **model_args) -> Injector:
    if cfg["name"] not in INJECTORS:
        raise KeyError(f"unknown injector '{cfg['name']}', available: {sorted(INJECTORS)}")
    return INJECTORS[cfg["name"]](**model_args, **cfg.get("args", {}))
