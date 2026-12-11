"""
Inference helpers that GenRecon_custom keeps in its trainer modules (copied verbatim so that the release does not
need the training code):
    load_ss_decoder   trainers/flow_matching/layout_flow_matching.py
    fixed_eps         trainers/ss_semantic_head.py
    predict_probs     trainers/ss_semantic_head.py
"""
import json
from typing import Dict, Sequence

import torch
import torch.nn.functional as F


def load_ss_decoder(path: str, device="cuda"):
    from safetensors.torch import load_file

    from ..models.sparse_structure_vae import SparseStructureDecoder

    cfg = json.load(open(f"{path}.json"))
    dec = SparseStructureDecoder(**cfg["args"])
    missing, unexpected = dec.load_state_dict(load_file(f"{path}.safetensors"), strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    return dec.to(device).eval()


def fixed_eps(frozen, x0: torch.Tensor, ids: Sequence[int], seed: int, draw: int = 0) -> Dict[str, torch.Tensor]:
    """Per-chunk fixed noise for every extractor that takes eps (independent of batching and sharding)."""
    out = {}
    for j, (key, shape) in enumerate(frozen.eps_shapes(x0).items()):
        per = (shape[0] // x0.shape[0],) + tuple(shape[1:])  # [T, ...] or [...] per chunk
        eps = []
        for i in ids:
            g = torch.Generator().manual_seed(seed * 1_000_003 + int(i) * 101 + draw * 7 + j)
            eps.append(torch.randn(per, generator=g))
        e = torch.stack(eps, 1 if shape[0] != x0.shape[0] else 0)  # share_eps: [B, ...]; else [T, B, ...]
        out[key] = e.reshape(shape).to(x0.device)
    return out


@torch.no_grad()
def predict_probs(frozen, head, x0, layout, ids, seed=0, n_draws=1, amp_dtype=torch.bfloat16):
    """Mean softmax over n_draws fixed-eps draws: [B, C, R, R, R] fp32 (dense, ungated), plus the decoder occupancy logit."""
    probs, occ = None, None
    for d in range(n_draws):
        feats = frozen(x0, layout, fixed_eps(frozen, x0, ids, seed, d))
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            logits = head(x0=x0, layout=layout, **feats)
        p = F.softmax(logits.float(), 1)
        probs = p if probs is None else probs + p
        occ = feats["occ_logits"]
    return probs / n_draws, occ
