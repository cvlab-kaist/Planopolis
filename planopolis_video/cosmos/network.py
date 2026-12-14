"""
The video model: Cosmos-Transfer2.5-2B DiT with two control branches (seg, depth), LoRA on the base DiT.

Inference parts of the training code of the Planopolis video model (local_training/model.py), unchanged in what they
compute: the network is the released 2B control DiT with two branches, filled from NVIDIA's seg checkpoint (base DiT,
branch 0) and depth checkpoint (branch 1); then the base DiT gets LoRA adapters and our trained tensors (LoRA, both
control branches, control embedders) are loaded from video/model.safetensors.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


class LoRALinear(nn.Module):
    """Keeps the original weight / bias keys, adds a low-rank residual."""

    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.weight = base.weight
        self.bias = base.bias
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=base.weight.dtype))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)

    def forward(self, x):
        return F.linear(x, self.weight, self.bias) + F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B) * self.scale


def native_network(cfg, device="meta"):
    from cosmos_transfer2._src.predict2.networks.minimal_v4_dit import CheckpointMode, SACConfig
    from cosmos_transfer2._src.transfer2.networks.minimal_v4_lvg_dit_control_vace import MinimalV4LVGControlVaceDiT

    with torch.device(device):
        return MinimalV4LVGControlVaceDiT(
            max_img_h=240, max_img_w=240, max_frames=128, in_channels=16, out_channels=16, patch_spatial=2,
            patch_temporal=1, model_channels=2048, num_blocks=28, num_heads=16, concat_padding_mask=True,
            pos_emb_cls="rope3d", pos_emb_learnable=True, pos_emb_interpolation="crop", use_adaln_lora=True,
            adaln_lora_dim=256, atten_backend=cfg["attention_backend"], extra_per_block_abs_pos_emb=False,
            rope_h_extrapolation_ratio=3.0, rope_w_extrapolation_ratio=3.0, rope_t_extrapolation_ratio=1.0,
            rope_enable_fps_modulation=False, use_crossattn_projection=True, crossattn_proj_in_channels=100352,
            crossattn_emb_channels=1024, extra_image_context_dim=1152, share_q_in_i2v_cross_attn=False,
            img_context_deep_proj=False, use_wan_fp32_strategy=True, vace_block_every_n=7, num_max_modalities=8,
            num_control_branches=2, use_after_proj_for_multi_branch=False, timestep_scale=0.001,
            sac_config=SACConfig(mode=CheckpointMode.NONE))


def base_state(seg_path, depth_path):
    """NVIDIA's seg checkpoint (base DiT + control branch 0) and the depth checkpoint's control branch (branch 1)."""
    seg = torch.load(seg_path, map_location="cpu", weights_only=False, mmap=True)
    depth = torch.load(depth_path, map_location="cpu", weights_only=False, mmap=True)
    state = {}
    for key, value in seg.items():
        if not key.startswith("net."):
            continue
        key = key.removeprefix("net.")
        if key.startswith("control_blocks."):
            key = key.replace("control_blocks.", "control_blocks_0.", 1)
        elif key.startswith("control_embedder."):
            key = key.replace("control_embedder.", "control_embedder.0.", 1)
        state[key] = value
    for key, value in depth.items():
        if key.startswith("net.control_blocks."):
            state[key.replace("net.control_blocks.", "control_blocks_1.", 1)] = value
        elif key.startswith("net.control_embedder."):
            state[key.replace("net.control_embedder.", "control_embedder.1.", 1)] = value
    return state


def add_lora(net, cfg):
    net.force_control_branch_execution = True  # the patched upstream network reads it (see patches/)
    net.requires_grad_(False)
    targets = list(cfg["lora_targets"])
    if cfg["reference_image"]:  # trained with an (unused at inference) reference-image branch: LoRA there too
        targets += ["q_img", "k_img", "v_img"]
    names = []
    for name, module in list(net.named_modules()):
        if name.startswith("blocks.") and isinstance(module, nn.Linear) and any(name.endswith("." + t) for t in targets):
            parent, leaf = name.rsplit(".", 1)
            net.get_submodule(parent)._modules[leaf] = LoRALinear(module, cfg["lora_rank"], cfg["lora_alpha"], cfg["lora_dropout"])
            names.append(name)
    if not names:
        raise ValueError("no LoRA targets matched")
    for name, param in net.named_parameters():
        if name.startswith(("control_blocks_0.", "control_blocks_1.", "control_embedder.")):
            param.requires_grad_(True)
    # Text features are projected outside the network (features.TextFeatures): the frozen projection is bypassed here.
    net.crossattn_proj = nn.Identity()
    net.use_crossattn_projection = False
    return names


def build(cfg, seg_path, depth_path, state_path, log=print):
    """-> the video network on the CPU (fp32 master weights; run it under bf16 autocast)."""
    from safetensors.torch import load_file

    net = native_network(cfg)
    net.to_empty(device="cpu")
    net.init_weights()
    state = base_state(seg_path, depth_path)
    params = dict(net.named_parameters())
    missing = [k for k in params if k not in state]
    shapes = [k for k, v in params.items() if k in state and v.shape != state[k].shape]
    if missing or shapes:
        raise ValueError(f"NVIDIA base checkpoints do not fit: missing {missing[:5]}, shapes {shapes[:5]}")
    missing, _ = net.load_state_dict(state, strict=False)
    bad = [k for k in missing if not k.endswith("_extra_state")]
    if bad:
        raise ValueError(f"missing base state: {bad[:5]}")
    del state
    add_lora(net, cfg)
    trained = {n for n, p in net.named_parameters() if p.requires_grad}
    ours = load_file(state_path)
    absent = sorted(trained - set(ours))
    if absent:
        raise ValueError(f"{state_path}: missing trained tensors {absent[:5]}")
    _, unexpected = net.load_state_dict(ours, strict=False)
    if unexpected:
        raise ValueError(f"{state_path}: unexpected tensors {unexpected[:5]}")
    log(f"[video] network: {sum(p.numel() for p in net.parameters()) / 1e9:.2f} B parameters, "
        f"{len(ours)} trained tensors from {state_path}")
    del ours
    return net
