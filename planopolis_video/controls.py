"""
Video controls: camera path -> per-clip renders (step 1) -> model inputs controls.npz (step 2).

Step 1, render_clips(scene_dir, ...) (the TRELLIS.2 environment, nvdiffrast): plans the camera path (the road route by
default, or a camera file), cuts it into 81-frame clips and renders each clip. Writes scene_dir/video/<name>/:
    trajectory.png               top-down map with each clip's path
    clip_XX/render.npz           ids [81, 432, 768] uint8 (Urban16: 0 empty below the horizon, 15 sky), depth float32 (m)
    clip_XX/trajectory.json      the clip's cameras (intrinsics, per-frame c2w); a valid camera file
    clip_XX/clip.json            id, view, prompt (if given)
    clip_XX/render.mp4           preview: classes | depth
Step 2, prepare(clip_dir) (CPU; run by the generation step in the Cosmos environment, so the result matches the paper's
runs bit for bit): empty -> unknown, road / surface repair (road_grow), clip-wide inverse-depth normalisation ->
    clip_XX/controls.npz         seg_id uint8 (255 unknown), depth_gray uint8, depth_valid bool, frame_indices, metadata_json
"""
import json
import os
import time

import numpy as np

from . import trajectory as Tr
from .common import CLASS_COLORS, CLASS_NAMES, CLIP_DIR, EMPTY, FPS, FRAMES, UNKNOWN

PROFILE = "planopolis-controls-v1"


# ----------------------------------------------------------------------------------------------- step 1: render


def preview(path, ids, depth_img):
    import imageio.v2 as imageio

    pal = np.zeros((256, 3), np.uint8)
    pal[:16] = CLASS_COLORS
    w = imageio.get_writer(path, fps=FPS, codec="libx264", quality=8, pixelformat="yuv420p", macro_block_size=1)
    for s, d in zip(ids, depth_img):
        w.append_data(np.concatenate([pal[s], d if d.ndim == 3 else np.repeat(d[..., None], 3, -1)], 1))
    w.close()


def depth_preview(depth, max_m=80.0):
    import cv2

    x = np.where(depth > 0, 1 - np.clip(depth / max_m, 0, 1), 0)
    out = np.stack([cv2.applyColorMap((f * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1] for f in x])
    out[depth <= 0] = 0
    return out


def render_clips(scene, camera_file=None, name=None, clips=1, view=None, prompt=None, settings=None,
                 mesh="mesh_raw.ply", device="cuda", log=print):
    """-> list of clip folders. clips: 1 (default; the middle of the path), N (the middle N) or "all"."""
    from . import render as Rd

    a = settings or Tr.PathSettings()
    t0 = time.time()
    V, Fc, lab, names, colors, info = Rd.load_scene(scene, mesh)
    lo, hi = Rd.map_bounds(info, V)
    lab16, lut = Rd.urban16_labels(lab, names)
    sname = os.path.basename(os.path.normpath(scene))
    if camera_file:
        name = name or os.path.splitext(os.path.basename(camera_file))[0]
        eye, yaw, pitch, views, meta = Tr.file_cameras(camera_file, a)
        fov = float((meta.get("intrinsics") or {}).get("fov_x_deg") or meta.get("fov_x_deg") or 90.0)
        if abs(fov - 90.0) > 1e-6:
            raise ValueError(f"{camera_file}: the video model needs a 90 deg horizontal FOV (file: {fov})")
        sel = Tr.split(eye, yaw, pitch, views, clips)
        _, _, top, blo = Tr.bev_maps(V, Fc, lab, names, a.path_classes.split(","), a.bev_m, lo, hi)
        topinfo = dict(mask=None, top=top, lo=blo)
        full = eye
        src = dict(kind="file", file=os.path.abspath(camera_file), keyframes=a.keyframes, frames=len(eye))
        log(f"[video] camera file {camera_file}: {len(eye)} frames -> {len(sel)} clip(s) of {FRAMES}")
    else:
        name = name or "road"
        route, topinfo = Tr.road_route(V, Fc, lab, names, a, (lo, hi))
        sel, speed = Tr.route_cameras(route, a, clips)
        full = route
        src = dict(kind="road_route", classes=topinfo["used"], route_length_m=round(topinfo["length_m"], 2),
                   speed_mps=round(speed, 3), eye_m=a.eye_m, pitch_deg=a.pitch, waypoints=a.waypoints)
        log(f"[video] road route ({topinfo['used']}): {topinfo['length_m']:.0f} m -> {len(sel)} clip(s) of {FRAMES} frames "
            f"at {speed:.1f} m/s ({(FRAMES - 1) * speed / FPS:.0f} m each)")
    view = view or "road"
    out = os.path.join(scene, "video", name)
    os.makedirs(out, exist_ok=True)
    Tr.save_topdown(topinfo, sel, colors, os.path.join(out, "trajectory.png"), a.bev_m, full)
    renderer = Rd.ControlRenderer(V, Fc, lab16, (lo, hi), device=device, log=log)
    del V, Fc
    dirs = []
    for k, c in enumerate(sel):
        t1 = time.time()
        d = os.path.join(out, CLIP_DIR.format(k))
        os.makedirs(d, exist_ok=True)
        for stale in ("controls.npz", "video.mp4"):  # a new render invalidates what was made from the old one
            if os.path.exists(os.path.join(d, stale)):
                os.remove(os.path.join(d, stale))
        c2w = np.linalg.inv(c["views"]) @ Tr.GL_FROM_CV
        ids, depth = renderer.render(c["views"], c2w)
        cid = f"{sname}/{name}/{CLIP_DIR.format(k)}"
        tmp = os.path.join(d, "render.tmp.npz")
        np.savez_compressed(tmp, ids=ids, depth=depth)
        os.replace(tmp, os.path.join(d, "render.npz"))
        frames = [dict(index=i, eye=np.round(e, 4).tolist(), yaw_deg=round(float(np.rad2deg(y)), 4),
                       pitch_deg=round(float(np.rad2deg(p)), 4), c2w_opencv=np.round(m, 6).tolist())
                  for i, (e, y, p, m) in enumerate(zip(c["eye"], c["yaw"], c["pitch"], c2w))]
        traj = dict(scene=os.path.abspath(scene), mesh=mesh, frame="mesh metres, z up", fps=FPS, intrinsics=renderer.intrinsics(),
                    c2w_convention="opencv", first_frame_of_path=int(c["first_frame"]), source=src,
                    mesh_classes=names, mesh_class_to_urban16=lut.tolist(), map_bounds_mesh_m=[*lo.tolist(), *hi.tolist()],
                    render_rules="face class -> Urban16 by name (unlabelled -> 0 empty); no hit: above the horizon 15 sky, "
                                 "below 0 empty; depth = camera Z (m), 0 = no hit",
                    frames=frames)
        json.dump(traj, open(os.path.join(d, "trajectory.json"), "w"), indent=1)
        cj = dict(id=cid, view=view, scene=os.path.abspath(scene), path=name, clip=k)
        if prompt:
            cj["prompt"] = prompt
        json.dump(cj, open(os.path.join(d, "clip.json"), "w"), indent=1)
        preview(os.path.join(d, "render.mp4"), ids, depth_preview(depth))
        log(f"[video] {cid}: rendered ({time.time() - t1:.0f} s)")
        dirs.append(d)
    log(f"[video] {len(dirs)} clip(s) -> {out} ({time.time() - t0:.0f} s)")
    return dirs


# ----------------------------------------------------------------------------------------------- step 2: model inputs


def depth_to_rgb(depth, valid, percentiles=(0.5, 99.5)):
    """Camera-Z depth -> inverse depth, normalised by the clip-wide percentiles (every 4th pixel), near = 255."""
    valid = valid & np.isfinite(depth) & (depth > 0)
    inv = np.zeros_like(depth, dtype=np.float32)
    np.divide(1.0, depth, out=inv, where=valid)
    sample = inv[:, ::4, ::4]
    sample = sample[sample > 0]
    if not len(sample):
        raise ValueError("depth clip has no valid pixels")
    low, high = np.percentile(sample, percentiles)
    if high - low < 1e-8:
        high = low + 1e-8
    pixels = np.rint(np.clip((inv - low) / (high - low), 0, 1) * 255).astype(np.uint8)
    pixels[~valid] = 0
    return pixels, valid


def prepare_arrays(ids, depth, cameras, repair=True):
    """Rendered ids / depth of one clip -> (seg_id, depth_gray, depth_valid, stats)."""
    from . import road_grow as RG

    valid = np.isfinite(depth) & (depth > 0)
    ids = ids.copy()
    ids[ids == EMPTY] = UNKNOWN
    clip = RG.Clip(ids, depth.astype(np.float32), valid, cameras)
    stats = {}
    if repair:
        clip, stats = RG.repair(clip)
    valid = clip.valid & np.isfinite(clip.depth) & (clip.depth > 0)
    gray, valid = depth_to_rgb(clip.depth, valid)
    return clip.ids, gray, valid, stats


def prepare(clip_dir, repair=True, log=print):
    """clip_dir/render.npz + trajectory.json -> clip_dir/controls.npz. CPU, about a minute per clip.
    Bit-exact with the paper's runs needs OpenCV 4.11 (the Cosmos environment) and one BLAS thread."""
    import cv2

    cv2.setNumThreads(1)
    t0 = time.time()
    r = np.load(os.path.join(clip_dir, "render.npz"))
    traj = json.load(open(os.path.join(clip_dir, "trajectory.json")))
    cameras = dict(intrinsics=traj["intrinsics"], frames=[dict(index=f["index"], c2w_opencv=f["c2w_opencv"]) for f in traj["frames"]])
    ids, depth = r["ids"], r["depth"]
    if ids.shape[0] != FRAMES:
        raise ValueError(f"{clip_dir}: {ids.shape[0]} frames (a clip has {FRAMES})")
    seg, gray, valid, stats = prepare_arrays(ids, depth, cameras, repair)
    cj = json.load(open(os.path.join(clip_dir, "clip.json")))
    c = np.bincount(seg.ravel(), minlength=256)
    meta = dict(profile=PROFILE, sample_id=cj["id"], frames=FRAMES, resolution=[ids.shape[2], ids.shape[1]], fps=FPS,
                class_names=CLASS_NAMES, class_colors=CLASS_COLORS, road_repair=repair, repair_stats=stats,
                class_fractions={n: round(float(c[i]) / seg.size, 6) for i, n in enumerate(CLASS_NAMES) if c[i]},
                unknown_fraction=round(float(c[UNKNOWN]) / seg.size, 6), depth_valid_fraction=float(valid.mean()),
                depth="camera-Z -> inverse depth, clip-wide 0.5/99.5 percentiles; near white, invalid black",
                opencv=cv2.__version__)
    tmp = os.path.join(clip_dir, "controls.tmp.npz")
    np.savez_compressed(tmp, seg_id=seg, depth_gray=gray, depth_valid=valid, frame_indices=np.arange(FRAMES),
                        metadata_json=json.dumps(meta))
    os.replace(tmp, os.path.join(clip_dir, "controls.npz"))
    log(f"[video] {cj['id']}: controls (road relabelled {stats.get('seg_changed_fraction', 0):.1%}, "
        f"depth valid {valid.mean():.1%}, {time.time() - t0:.0f} s)")
    return os.path.join(clip_dir, "controls.npz")
