"""
Generate the appearance video of clips (render.npz from the control step, or controls.npz) with the video model.

Order of work (as in the paper's runs, so results match them bit for bit):
text features for every prompt (then the text encoder is freed) -> null text -> network (CPU build, our weights) -> GPU
-> per clip: VAE-encode the controls, sample (UniPC 35 steps, shift 5, CFG 3), VAE-decode, write.
"""
import gc
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from ..common import FPS, FRAMES, HEIGHT, WIDTH, stable_seed

DEFAULTS = dict(steps=35, shift=5.0, guidance=3.0, seg_weight=1.0, depth_weight=1.0, control_mode="both",
                sky_depth_valid=True, empty_seg_to_unknown=True, fps=float(FPS), seed=2026)


def write_mp4(path, frames, fps, crf=18):
    from imageio_ffmpeg import get_ffmpeg_exe

    path = Path(path)
    tmp = path.with_suffix(".tmp.mp4")
    h, w = frames.shape[1:3]
    cmd = [get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s:v", f"{w}x{h}", "-r", str(fps), "-i", "pipe:0", "-an", "-c:v", "libx264", "-crf", str(crf),
           "-preset", "fast", "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for f in frames:
            proc.stdin.write(np.ascontiguousarray(f).tobytes())
        proc.stdin.close()
        err = proc.stderr.read().decode()
        if proc.wait():
            raise RuntimeError(err)
        tmp.replace(path)
    except BaseException:
        proc.kill()
        proc.wait()
        tmp.unlink(missing_ok=True)
        raise


def write_pngs(directory, frames):
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda i: Image.fromarray(frames[i]).save(directory / f"{i:04d}.png", compress_level=4), range(len(frames))))


def control_preview(inputs):
    """seg colours | depth grey, [T, H, 2W, 3] uint8, from the model inputs (unknown black)."""
    seg = inputs["seg"][0].permute(1, 2, 3, 0).numpy()
    depth = inputs["depth"][0].permute(1, 2, 3, 0).numpy()
    return np.concatenate([seg, depth], 2)


def generate(clips, weights, prompt=None, *, seed=None, exact_seed=None, overwrite=False, save_png=False,
             comparison=True, device="cuda", log=print, **settings):
    """clips: clip folders with controls.npz (and clip.json from the control step). weights: VideoWeights.
    prompt: one text for every clip, else each clip.json's "prompt", else the release's default for its view.
    seed: per-clip noise seed = stable_seed(seed, clip id) % 2**32 (clip id = clip.json "id", else the folder name);
    exact_seed: use this noise seed as is (one clip)."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch

    from . import features as Fe
    from . import network as Ne
    from . import sampler as Sa

    cfg = weights.config
    s = {**DEFAULTS, **cfg.get("defaults", {}), **{k: v for k, v in settings.items() if v is not None}}
    if seed is not None:
        s["seed"] = seed
    unknown = set(s) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown video settings {sorted(unknown)}")
    tasks = []
    for c in clips:
        c = Path(c)
        meta = json.load(open(c / "clip.json")) if (c / "clip.json").exists() else {}
        cid = meta.get("id", c.name)
        text = prompt or meta.get("prompt") or cfg["default_prompts"].get(meta.get("view", "road"), cfg["default_prompts"]["road"])
        noise_seed = int(exact_seed) if exact_seed is not None else stable_seed(int(s["seed"]), cid) % 2 ** 32
        out = c / "video.mp4"
        if out.exists() and not overwrite:
            log(f"[video] {c}: video.mp4 exists, skipped (--overwrite to redo)")
            continue
        tasks.append(dict(dir=c, id=cid, prompt=text.strip(), seed=noise_seed, meta=meta))
    if not tasks:
        return []
    from ..controls import prepare

    for task in tasks:  # CPU: road repair + depth normalisation of each clip's render (step 2 of the controls)
        d = task["dir"]
        if not (d / "controls.npz").exists() or (
                (d / "render.npz").exists() and os.path.getmtime(d / "render.npz") > os.path.getmtime(d / "controls.npz")):
            prepare(str(d), log=log)
    dev = torch.device(device)
    torch.cuda.set_device(dev.index if dev.index is not None else 0)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    t0 = time.time()
    from cosmos_oss.checkpoints_transfer2 import register_checkpoints

    register_checkpoints()  # Cosmos resolves e.g. the Reason1 tokenizer through its checkpoint registry (Hugging Face)
    ext = weights.external()
    log(f"[video] weights {weights.source}; base models: " + ", ".join(f"{k}={v}" for k, v in ext.items()))

    # 1. text features, then free the 7B text encoder before the DiT is loaded
    enc = Fe.TextFeatures(ext["cosmos_text_encoder"], ext["cosmos_seg"], device=device)
    emb = {t: enc([t]).cpu() for t in sorted({task["prompt"] for task in tasks})}
    del enc
    gc.collect()
    torch.cuda.empty_cache()
    null = Fe.null_text(ext["cosmos_seg"], device=device).cpu() if s["guidance"] != 0 else None
    log(f"[video] text features for {len(emb)} prompt(s) ({time.time() - t0:.0f} s)")

    # 2. network
    net = Ne.build(cfg["network"], ext["cosmos_seg"], ext["cosmos_depth"], weights.state_path, log=log)
    net.eval().requires_grad_(False).to(device)
    vae = Fe.VAE(ext["cosmos_tokenizer"], device=device)
    done = []
    for k, task in enumerate(tasks):
        t1 = time.time()
        inputs = Fe.load_controls(task["dir"] / "controls.npz", s["sky_depth_valid"], s["empty_seg_to_unknown"])
        feats = {n: v.cpu() for n, v in vae.encode_controls(inputs).items()}
        feats = {n: v.to(device) for n, v in feats.items()}
        feats["prompt_embedding"] = emb[task["prompt"]].to(device)
        log(f"[video] clip {k + 1}/{len(tasks)} {task['id']}: seed {task['seed']}")
        step_log = lambda i, n: (i == 1 or i % 7 == 0 or i == n) and log(f"  [video] step {i}/{n}, {time.time() - t1:.0f} s")
        latent = Sa.sample(net, feats, null.to(device) if null is not None else None, seed=task["seed"], steps=s["steps"],
                           shift=s["shift"], guidance=s["guidance"], fps=s["fps"], seg_weight=s["seg_weight"],
                           depth_weight=s["depth_weight"], control_mode=s["control_mode"], on_step=step_log)
        frames = vae.decode(latent)
        if frames.shape != (FRAMES, HEIGHT, WIDTH, 3):
            raise ValueError(f"unexpected video {frames.shape}")
        d = task["dir"]
        if save_png:
            write_pngs(d / "frames", frames)
        write_mp4(d / "video.mp4", frames, s["fps"])
        if comparison:
            write_mp4(d / "controls_video.mp4", np.concatenate([control_preview(inputs), frames], 2), s["fps"], crf=20)
        info = dict(id=task["id"], prompt=task["prompt"], noise_seed=task["seed"], settings=s, weights=weights.describe(),
                    frames=FRAMES, resolution=[WIDTH, HEIGHT], seconds=round(time.time() - t1, 1),
                    peak_gpu_memory_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
        json.dump(info, open(d / "video.json", "w"), indent=1)
        log(f"[video] -> {d / 'video.mp4'} ({info['seconds']:.0f} s)")
        done.append(d / "video.mp4")
        del inputs, feats, latent, frames
    return done
