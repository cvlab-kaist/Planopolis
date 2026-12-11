"""Frozen encoders of the video model: Wan2.1 VAE (controls in, video out) and Cosmos-Reason1 text features."""
import numpy as np
import torch
import torch.nn.functional as F

from ..common import CLASS_COLORS, FRAMES, HEIGHT, SKY, UNKNOWN, WIDTH


def latent_mask(mask):
    """Pixel validity [B, 1, T, H, W] -> latent grid (the VAE's causal 1 + 4k frames, 16 x 16 pixels)."""
    return torch.cat([F.avg_pool3d(mask[:, :, :1].float(), kernel_size=(1, 16, 16), stride=(1, 16, 16)),
                      F.avg_pool3d(mask[:, :, 1:].float(), kernel_size=(4, 16, 16), stride=(4, 16, 16))], dim=2)


def load_controls(path, sky_depth_valid=True, empty_seg_to_unknown=True):
    """controls.npz -> model inputs: seg as Urban16 colours (unknown black), depth as grey, validity masks.

    empty (0) becomes unknown (255, black, not seg-valid), and sky (15) counts as valid depth, as in training."""
    with np.load(path, allow_pickle=False) as d:
        ids, gray, valid = d["seg_id"], d["depth_gray"], d["depth_valid"]
        if not np.array_equal(d["frame_indices"], np.arange(FRAMES)):
            raise ValueError(f"{path}: frames must be 0..{FRAMES - 1}")
    shape = (FRAMES, HEIGHT, WIDTH)
    if ids.shape != shape or gray.shape != shape or valid.shape != shape:
        raise ValueError(f"{path}: controls must be {shape}")
    if ids.dtype != np.uint8 or gray.dtype != np.uint8 or not np.isin(ids, list(range(16)) + [UNKNOWN]).all():
        raise ValueError(f"{path}: seg ids must be uint8 0..15 or 255, depth uint8")
    ids = ids.copy()
    if empty_seg_to_unknown:
        ids[ids == 0] = UNKNOWN
    valid = valid.astype(bool, copy=True)
    if sky_depth_valid:
        valid |= ids == SKY
    known = ids != UNKNOWN
    seg = np.asarray(CLASS_COLORS, np.uint8)[np.minimum(ids, 15)]
    seg[~known] = 0
    depth = np.repeat(gray[..., None], 3, axis=-1)
    return dict(seg=torch.from_numpy(seg).permute(3, 0, 1, 2).contiguous()[None],
                depth=torch.from_numpy(depth).permute(3, 0, 1, 2).contiguous()[None],
                seg_valid=torch.from_numpy(known)[None, None],
                depth_valid=torch.from_numpy(valid)[None, None])


class VAE:
    def __init__(self, tokenizer_path, device="cuda"):
        from cosmos_transfer2._src.predict2.tokenizers.wan2pt1 import Wan2pt1VAEInterface

        self.device = torch.device(device)
        self.vae = Wan2pt1VAEInterface(vae_pth=tokenizer_path, device=str(device), temporal_window=4)

    @torch.no_grad()
    def encode_controls(self, batch):
        out = {}
        for key in ("seg", "depth"):
            value = batch[key].to(self.device, dtype=torch.bfloat16) / 127.5 - 1
            out[f"z_{key}"] = self.vae.encode(value).to(dtype=torch.bfloat16).detach()
            if tuple(out[f"z_{key}"].shape[1:]) != (16, 21, 54, 96):
                raise ValueError(f"unexpected VAE latent {tuple(out[f'z_{key}'].shape)}")
            out[f"{key}_mask"] = latent_mask(batch[f"{key}_valid"].to(self.device))
        return out

    @torch.inference_mode()
    def decode(self, latent):
        video = self.vae.decode(latent.to(torch.bfloat16))
        if not torch.isfinite(video).all():
            raise ValueError("VAE decoder produced nonfinite output")
        return ((video[0].float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(1, 2, 3, 0).cpu().numpy()


class TextFeatures:
    """Cosmos-Reason1-7B full-concat embedding -> the frozen projection of the seg checkpoint ([1, 512, 1024])."""

    def __init__(self, text_encoder_path, seg_path, device="cuda"):
        from cosmos_transfer2._src.predict2.text_encoders.text_encoder import TextEncoder, TextEncoderConfig

        cfg = TextEncoderConfig(compute_online=True, embedding_concat_strategy="full_concat", ckpt_path=text_encoder_path)
        self.text = TextEncoder(cfg, device=str(device))
        self.text.model.to(dtype=torch.bfloat16).eval().requires_grad_(False)
        self.projector = torch.nn.Sequential(torch.nn.Linear(100352, 1024), torch.nn.GELU())
        state = torch.load(seg_path, map_location="cpu", weights_only=False, mmap=True)
        self.projector.load_state_dict({k.removeprefix("net.crossattn_proj."): v for k, v in state.items()
                                        if k.startswith("net.crossattn_proj.")})
        del state
        self.projector = self.projector.to(device=device, dtype=torch.bfloat16).eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, prompts):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            full = self.text.compute_text_embeddings_online({"ai_caption": prompts}, "ai_caption")
            out = self.projector(full.to(torch.bfloat16))
        if tuple(out.shape[1:]) != (512, 1024):
            raise ValueError(f"unexpected text embedding {tuple(out.shape)}")
        return out.detach()


def null_text(seg_path, device="cpu"):
    """Unconditional text for CFG: the stock text dropout zeroes the raw Reason1 context BEFORE the projection, so the
    projected null is GELU(projection bias), broadcast to [1, 512, 1024]."""
    state = torch.load(seg_path, map_location="cpu", mmap=True, weights_only=False)
    bias = state["net.crossattn_proj.0.bias"].detach().to(device=device, dtype=torch.bfloat16)
    return F.gelu(bias).view(1, 1, -1).expand(1, 512, -1).contiguous()
