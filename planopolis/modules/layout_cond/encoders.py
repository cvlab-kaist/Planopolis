"""
E2 condition encoders: images [B, 3, H, W] in [0, 1] -> tokens [B, T, D].

An encoder also reports how its tokens map to the image (EncoderInfo), so spatial injectors can find the
patch over a SLAT token: tokens[:, n_prefix:] is the row-major grid x grid patch grid (row 0 = top of
the image).

Frozen encoders (trainable = False) run under no_grad in eval mode. The model keeps them outside its
module tree, so they are not in its parameters, its state_dict / checkpoints, the optimiser or DDP.
"""

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class EncoderInfo:
    dim: int  # token channels
    n_prefix: int  # non-patch tokens before the patch grid (CLS, registers)
    grid: int  # patch grid side


class CondEncoder(nn.Module):
    trainable: bool = False

    @property
    def info(self) -> EncoderInfo:
        raise NotImplementedError

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """images [B, 3, H, W] in [0, 1] -> tokens [B, T, D]."""
        raise NotImplementedError


# facebook/dinov3-vitl16-pretrain-lvd1689m config.json (used only with random_init, for smoke tests
# while the gated weights are not available)
DINOV3_VITL16 = dict(
    hidden_size=1024,
    intermediate_size=4096,
    num_hidden_layers=24,
    num_attention_heads=16,
    patch_size=16,
    num_register_tokens=4,
    layerscale_value=1.0,
    layer_norm_eps=1e-5,
    rope_theta=100.0,
    pos_embed_rescale=2.0,
    query_bias=True,
    key_bias=False,
    value_bias=True,
    proj_bias=True,
    mlp_bias=True,
    use_gated_mlp=False,
    hidden_act="gelu",
)


class DinoV3Encoder(CondEncoder):
    """
    TRELLIS.2's DinoV3FeatureExtractor as a module: ImageNet normalisation, all transformer layers
    without the final norm, then a parameter-free layer norm. Output [B, 1 + registers + (S / 16)^2, D]
    (1029 x 1024 for ViT-L/16 at 512 px).

    Args:
        model: local directory or Hugging Face id of the DINOv3 checkpoint.
        image_size: input size (images are resized if they differ).
        trainable: fine-tune the encoder (not used in the PoC).
        random_init: build the ViT-L/16 architecture with random weights instead of loading `model`.
            For smoke tests only, while the gated weights are not downloaded.
        dtype: weight dtype of a frozen encoder.
    """

    def __init__(
        self,
        model: str,
        image_size: int = 512,
        trainable: bool = False,
        random_init: bool = False,
        dtype: str = "bfloat16",
    ):
        super().__init__()
        from transformers import DINOv3ViTConfig, DINOv3ViTModel

        if random_init:
            print(f"\033[93m[DinoV3Encoder] random_init: DINOv3 ViT-L/16 with RANDOM weights (smoke test only)\033[0m")
            self.model = DINOv3ViTModel(DINOv3ViTConfig(image_size=image_size, **DINOV3_VITL16))
        else:
            try:
                self.model = DINOv3ViTModel.from_pretrained(model)
            except OSError as e:
                raise OSError(
                    f"cannot load DINOv3 from '{model}'. The weights are gated on Hugging Face: accept the licence of "
                    "facebook/dinov3-vitl16-pretrain-lvd1689m with the account of the HF token, then download it to a "
                    "local directory and point the config there (or set random_init for a smoke test)."
                ) from e
        self.image_size = image_size
        self.trainable = trainable
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        if not trainable:
            self.model.to(getattr(torch, dtype))
            self.model.eval()
            self.model.requires_grad_(False)

    @property
    def info(self) -> EncoderInfo:
        c = self.model.config
        return EncoderInfo(dim=c.hidden_size, n_prefix=1 + c.num_register_tokens, grid=self.image_size // c.patch_size)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.shape[-1] != self.image_size or images.shape[-2] != self.image_size:
            images = F.interpolate(images, (self.image_size, self.image_size), mode="bilinear", align_corners=False)
        x = (images.float() - self.mean) / self.std
        x = x.to(self.model.embeddings.patch_embeddings.weight.dtype)
        h = self.model.embeddings(x, bool_masked_pos=None)
        pos = self.model.rope_embeddings(x)
        if hasattr(self.model, "layer"):  # transformers 4.x (the layout TRELLIS.2's extractor was written for)
            for layer in self.model.layer:
                h = layer(h, position_embeddings=pos)
        else:  # transformers 5.x: the layers sit in an encoder returning the pre-norm last hidden state
            h = self.model.model(h, position_embeddings=pos).last_hidden_state
        return F.layer_norm(h, h.shape[-1:])


ENCODERS = {"DinoV3Encoder": DinoV3Encoder}


def build_encoder(cfg: dict) -> CondEncoder:
    if cfg["name"] not in ENCODERS:
        raise KeyError(f"unknown encoder '{cfg['name']}', available: {sorted(ENCODERS)}")
    return ENCODERS[cfg["name"]](**cfg.get("args", {}))
