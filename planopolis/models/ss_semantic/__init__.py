"""P2 semantic head on frozen E1-2 tokens: frozen feature extractors (features.py) and trainable heads (heads.py)."""

import torch

from .features import FEATURES, SemanticFeatures, load_e12, parse_run_spec
from .heads import HEADS, build_head


def gather_rows(logits: torch.Tensor, vox_b: torch.Tensor, vox_pos: torch.Tensor) -> torch.Tensor:
    """Dense logits [B, C, R, R, R] at the flat rows (batch index vox_b, linear position vox_pos) -> [M, C]."""
    B, C = logits.shape[:2]
    return logits.reshape(B, C, -1)[vox_b, :, vox_pos]  # advanced indices around a slice -> [M, C]
