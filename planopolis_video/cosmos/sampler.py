"""Rectified-flow sampling of the video latent (UniPC), with classifier-free guidance on the text."""
import numpy as np
import torch

CONTROL_MODES = {"both": (True, True), "depth-only": (False, True), "seg-only": (True, False)}


def initial_noise(shape, seed, device):
    """NumPy RandomState noise (as the stock Cosmos code); the seed is reduced to 32 bits."""
    array = np.random.RandomState(int(seed) % (2 ** 32)).standard_normal(tuple(shape)).astype(np.float32)
    return torch.from_numpy(array).to(device=device)


@torch.inference_mode()
def control_inputs(features, control_mode="both", seg_weight=1.0, depth_weight=1.0):
    """Control latents and per-patch branch weights; a dropped modality has its latent AND mask zeroed (as in
    training's condition dropout). Weights are normalised so that they sum to at most 1 per patch."""
    if control_mode not in CONTROL_MODES:
        raise ValueError(f"unknown control mode {control_mode}")
    z = features["z_seg"]
    batch = z.shape[0]
    b = (batch, 1, 1, 1, 1)
    seg_keep, depth_keep = [torch.full((batch,), keep, device=z.device, dtype=torch.bool) for keep in CONTROL_MODES[control_mode]]
    controls = torch.cat([features["z_seg"] * seg_keep.view(b), features["z_depth"] * depth_keep.view(b)], dim=1)
    scales = torch.stack([features["seg_mask"] * seg_keep.view(b) * seg_weight,
                          features["depth_mask"] * depth_keep.view(b) * depth_weight])
    scales = scales / scales.sum(dim=0, keepdim=True).clamp_min(1.0)
    return controls, scales.permute(0, 1, 3, 4, 5, 2).contiguous()  # [branch, B, T, patchH, patchW, 1]


@torch.inference_mode()
def sample(net, features, null_text, *, seed, steps=35, shift=5.0, guidance=3.0, fps=16.0, seg_weight=1.0,
           depth_weight=1.0, control_mode="both", on_step=None):
    """-> video latent [1, 16, 21, 54, 96]. features: z_seg, z_depth, seg_mask, depth_mask, prompt_embedding."""
    from cosmos_transfer2._src.predict2.conditioner import DataType
    from cosmos_transfer2._src.predict2.models.fm_solvers_unipc import FlowUniPCMultistepScheduler

    if guidance < 0 or min(seg_weight, depth_weight) < 0:
        raise ValueError("guidance and control weights must be >= 0")
    z = features["z_seg"]
    device, batch = z.device, z.shape[0]
    noise = initial_noise(z.shape, seed, device)
    controls, weights = control_inputs(features, control_mode, seg_weight, depth_weight)
    # The reference-image branch was trained with dropout; inference passes zero reference tokens.
    image = torch.zeros(batch, 256, 1152, device=device, dtype=torch.bfloat16)
    uncond_image = torch.zeros_like(image)

    def predict(x, t, prompt, image_context):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            return net(x_B_C_T_H_W=x.to(torch.bfloat16) if device.type == "cuda" else x,
                       timesteps_B_T=torch.full((batch, 1), t * 1000, device=device), crossattn_emb=prompt,
                       latent_control_input=controls, condition_video_input_mask_B_C_T_H_W=torch.zeros_like(x[:, :1]),
                       padding_mask=torch.zeros(batch, 1, 432, 768, device=device), fps=torch.full((batch,), fps, device=device),
                       img_context_emb=image_context, data_type=DataType.VIDEO, control_context_scale=weights).float()

    def velocity(x, t):
        cond = predict(x, t, features["prompt_embedding"], image)
        if guidance == 0:
            return cond
        uncond = predict(x, t, null_text, uncond_image)
        return cond + guidance * (cond - uncond)

    scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
    scheduler.set_timesteps(steps, device=noise.device, shift=shift, use_kerras_sigma=False)
    x = noise.float()
    for k, timestep in enumerate(scheduler.timesteps):
        v = velocity(x, float(timestep) / 1000.0).float()
        x = scheduler.step(v, timestep, x, return_dict=False)[0]
        if not torch.isfinite(x).all():
            raise ValueError("nonfinite diffusion sample")
        if on_step:
            on_step(k + 1, len(scheduler.timesteps))
    return x
