"""
Planopolis inference: a semantic + height map of any size -> a 3D city mesh with per-face semantics.

The map is cut into overlapping 50 m windows on the 3.125 m lattice of the SS latent cells (towers get windows
stacked in z), and every stage runs over all windows at once with MultiDiffusion (shared scene noise, overlaps
averaged at every step), so the scene comes out seamless:

    1. SS flow        layout of each window -> sparse-structure latent (16^3 cells per window), decoded jointly to the
                      scene occupancy (64^3 voxels per window, 0.78 m)
    2. voxel semantics the voxel semantic head on each window's latent, softmax averaged over the windows of a voxel,
                      then road / ground taken from the map for top-visible voxels
    3. SLAT flow      shape SLAT (32^3 tokens per window) conditioned on the voxel semantics
    4. shape decoder  SLAT -> mesh (TRELLIS.2 decoder), decoded in window groups, holes filled
    5. face semantics per-face classes of the mesh (face semantic decoder), windows blended with a boundary taper

This is generate_scene.py of the GenRecon_custom research code with the canvas input and the paper's settings only
(no dataset stitching, GT occupancy, --extend or --resume); with the same weights and settings it gives the same
voxels, labels, SLAT and meshes.
"""
import json
import os
import time
from copy import deepcopy
from typing import Callable, Optional, Sequence

import numpy as np
import torch

from .weights import Weights

OUTPUT_FILES = """
    inputs.png        semantic | height of the map with the generation windows
    voxels.npz        scene occupancy: coords [N, 3] (voxels from origin_m), voxel_m, origin_m
    labels.npz        voxel semantics: coords [M, 3], labels [M] (label id), probs [M, 18], voxel_m, origin_m
    slat.npz          shape SLAT: coords [N, 3] (SLAT voxels from origin_m), feats [N, 32], voxel_m, origin_m
    mesh_raw.<fmt>    the decoded mesh, holes filled, all faces
    mesh.<fmt>        the same, decimated to --mesh_faces
    voxels.<fmt>      surface of the occupancy
    mesh_seg.ply      mesh.<fmt> with face colours of the face semantics
    mesh_seg.npz      mesh_raw_face_labels, mesh_face_labels [F] (-1: unsupported), mesh_face_probs, class_names, class_colors
    mesh_seg.json     face semantics run info
    scene.json        settings, weights, windows, counts, timing
Meshes are in metres from origin_m (--world_coords: the map frame), z up (--mesh_y_up: y up).
"""


def parse_mode(mode: str, sources, w: float) -> dict:
    """SLAT guidance: joint | none | single:<source> | chain:<s1>><s2>[:<w1>,<w2>] (eval_layout_slat.parse_mode)."""
    from .utils.layout_slat_utils import guidance_spec

    name, _, arg = mode.partition(":")
    if name == "single":
        return guidance_spec("single", sources, w, source=arg)
    if name == "chain":
        order, _, ws = arg.partition(":")
        weights = [float(x) for x in ws.split(",")] if ws else None
        sp = guidance_spec("chain", sources, w, order=order.split(">"), weights=weights)
        if weights:
            sp["name"] += ":" + ",".join(ws.split(","))
        return sp
    return guidance_spec(name, sources, w)


def pad_to_lattice(canvas, spec, log: Callable = print):
    """
    Pad the map's right / top edges up to the lattice of SS latent cells (3.125 m) and to at least one window (50 m)
    per side, with ground at the map's median ground height (the paper's padded benchmark canvases: ground; their
    pads sat at 0 m, the ground level of those maps). The lattice runs through the map's lower-left corner, so the
    left / bottom edges need none. Windows then fit inside the map, and none is dropped for unknown pixels at an edge.
    -> (canvas, pad_px (right, top))
    """
    from .utils.scene_canvas import SceneCanvas

    n = int(round(spec.cell_m / canvas.px_m))  # pixels per cell (32)
    H, W = canvas.shape
    min_px = spec.latent_res * n  # one window
    W2 = max(-(-W // n) * n, min_px)
    H2 = max(-(-H // n) * n, min_px)
    if (W2, H2) == (W, H):
        return canvas, (0, 0)
    ground = spec.label_names.index("ground") if "ground" in spec.label_names else 0
    g = canvas.height[canvas.semantic == ground]
    g = g[np.isfinite(g)]
    z = float(np.median(g)) if len(g) else float(np.nanmin(canvas.height)) if np.isfinite(canvas.height).any() else 0.0
    sem = np.full((H2, W2), ground, np.int32)
    hgt = np.full((H2, W2), z, np.float32)
    sem[H2 - H :, :W] = canvas.semantic  # row 0 = the +y edge: the map keeps its lower-left corner
    hgt[H2 - H :, :W] = canvas.height
    log(f"map padded {W} x {H} -> {W2} x {H2} px (right / top, ground at {z:.2f} m) to fit the window lattice")
    return SceneCanvas(sem, hgt, canvas.px_m, canvas.origin, dict(canvas.meta)), (W2 - W, H2 - H)


def generate(
    canvas_dir: str,
    out_dir: str,
    weights: Weights,
    region: Optional[Sequence[float]] = None,
    batch_size: int = 4,
    seg_batch_size: Optional[int] = None,
    face_semantics: bool = True,
    mesh_seg_batch_size: Optional[int] = None,
    mesh_seg_query_chunk: Optional[int] = None,
    mesh_seg_raw_ply: bool = False,
    mesh_format: str = "ply",
    mesh_faces: int = 1_000_000,
    display_max_faces: int = 40_000_000,
    fill_holes: bool = True,
    world_coords: bool = False,
    mesh_y_up: bool = False,
    device: str = "cuda",
    log: Callable = print,
    **settings,
) -> dict:
    """
    canvas_dir: canvas.json + semantic.png + height.npy (see README "Input format"). region: (x0, y0, x1, y1) m in the
    map frame, default the whole map. settings: the manifest's defaults (weights.defaults) overridden by the given
    non-None values: seed, overlap, z_overlap, floor, ground_margin, min_coverage, ss_w, ss_aggregate,
    ss_boundary_width, occ_threshold, ss_decode, slat_mode, slat_w, slat_aggregate, slat_boundary_width, seg_seed,
    seg_draws, rg_pp, rg_pp_block, subdiv_thresh, intersect_thresh, decode_max_voxels, hole_perim, mesh_seg_taper,
    mesh_seg_cond.
    Returns the scene.json dict.
    """
    from PIL import Image, ImageDraw

    from .pipelines import samplers
    from .utils.layout_slat_utils import DEFAULT_SLAT_SAMPLER, save_mesh, slat_resolution
    from .utils.layout_ss_utils import check_same_spec, layout_counts_to_input, layout_from_maps, layout_input_from_maps, layout_res_of
    from .utils.mesh_views import voxel_surface_mesh
    from .utils.scene_canvas import SceneCanvas, preview
    from .utils.scene_gen import (
        Grid,
        coverage_mask,
        decode_scene_mesh,
        decode_ss_scene,
        decode_ss_windows,
        display_mesh,
        multidiffusion_slat,
        multidiffusion_ss,
        occupancy_to_slat_coords,
        one_hot_rows,
        plan_windows,
        seg_probs_p2,
        seg_token_features,
        snap_region,
        window_eps_id,
        window_maps,
    )
    from .utils.ss_semantic_pp import rg_ids, road_ground_rows, scene_targets

    unknown = set(settings) - set(weights.defaults) - {"ss_w", "hole_perim"}
    if unknown:
        raise TypeError(f"unknown settings {sorted(unknown)}")
    s = {**weights.defaults, **{k: v for k, v in settings.items() if v is not None}}
    t_start = time.time()
    dev = torch.device(device)
    os.makedirs(out_dir, exist_ok=True)
    timing = {}
    spec = weights.spec
    r, cm = spec.latent_res, spec.cell_m

    # ---- canvas, lattice, windows ---------------------------------------------------------------------
    t0 = time.time()
    canvas = SceneCanvas.load(canvas_dir)
    canvas.check(spec)
    map_bounds = list(canvas.bounds)
    region = [float(v) for v in region] if region is not None else map_bounds
    canvas, pad_px = pad_to_lattice(canvas, spec, log)
    # the lattice of SS latent cells through the map's lower-left corner (generate_scene.py --canvas_lattice)
    origin = (float(canvas.origin[0]) % cm, float(canvas.origin[1]) % cm, 0.0)
    cells = snap_region(region, spec, origin)
    log(f"map {canvas_dir}: {canvas.shape[1]} x {canvas.shape[0]} px ({canvas.px_m:g} m), region {[round(v, 3) for v in region]} m, "
        f"lattice origin {tuple(round(v, 4) for v in origin)}")
    windows = plan_windows(canvas, spec, cells, s["overlap"], s["floor"], s["ground_margin"], s["min_coverage"], log,
                           z_overlap=s["z_overlap"], stack=True, origin=origin)
    if not windows:
        raise ValueError("no generation window: the map has too little known area (see --min_coverage)")
    grid = Grid.around(windows, r, None)
    covered = coverage_mask(grid, windows, r)
    offsets = [grid.offset(w) for w in windows]
    origin_m = np.array(grid.lo, np.float64) * cm + np.array(origin)
    log(f"{len(windows)} windows ({sum(w.level > 0 for w in windows)} stacked), grid {grid.shape} cells "
        f"({grid.shape[0] * cm:g} x {grid.shape[1] * cm:g} x {grid.shape[2] * cm:g} m)")
    maps = [window_maps(canvas, w, spec, origin) for w in windows]
    timing["canvas_s"] = time.time() - t0

    # ---- stage 1: SS ----------------------------------------------------------------------------------------
    t0 = time.time()
    ss_cfg = weights.config("ss_flow")
    targs = ss_cfg["trainer"]["args"]
    ss_sampler = deepcopy(targs["eval"]["sampler"])
    if s.get("ss_w") is not None:
        ss_sampler["params"]["guidance_strength"] = s["ss_w"]
    margs = ss_cfg["models"]["denoiser"]["args"]
    assert margs["resolution"] == r, f"SS model resolution {margs['resolution']} != spec latent_res {r}"
    ss_mode = ss_cfg["dataset"]["args"].get("layout_mode") or "onehot"
    counts_ss = [torch.from_numpy(layout_from_maps(sm, h, spec)["layout_ss"]) for sm, h in maps]
    ss_lres = layout_res_of(ss_cfg["models"]["denoiser"])
    if ss_lres == r:
        layouts = torch.stack([layout_counts_to_input(c, spec, ss_mode) for c in counts_ss])
    else:
        layouts = torch.stack([layout_input_from_maps(sm, h, spec, ss_mode, res=ss_lres) for sm, h in maps])
    C_ss = margs["in_channels"]
    gen = torch.Generator().manual_seed(int(s["seed"]))
    noise_ss = torch.randn((C_ss,) + grid.shape, generator=gen).to(dev)
    log("SS flow ...")
    model = weights.ss_flow(dev)
    sampler = getattr(samplers, ss_sampler["name"])(**{"sigma_min": targs["sigma_min"], **ss_sampler.get("args", {})})
    z = multidiffusion_ss(
        model, sampler, layouts, offsets, noise_ss, ss_sampler["params"], batch_size,
        targs.get("null_cond_tokens", 1029), targs.get("null_cond_channels", 1024), s["ss_aggregate"], s["ss_boundary_width"], None, log=log,
    )
    del model
    torch.cuda.empty_cache()
    dec = weights.ss_decoder(dev)
    logits = decode_ss_scene(dec, z, covered) if s["ss_decode"] == "joint" else decode_ss_windows(dec, z, offsets, r)
    del dec
    torch.cuda.empty_cache()
    u = logits.shape[0] // grid.shape[0]
    up = lambda m: m.repeat_interleave(u, 0).repeat_interleave(u, 1).repeat_interleave(u, 2)
    occ = (logits.float() > s["occ_threshold"]) & up(covered)
    del logits
    log(f"  [SS] {int(occ.sum())} voxels ({u * grid.shape[0]} x {u * grid.shape[1]} x {u * grid.shape[2]})")
    timing["ss_s"] = time.time() - t0
    voxel_m = spec.extent_m / (u * r)
    occ_coords = torch.argwhere(occ).numpy().astype(np.int32)

    # ---- voxel semantics --------------------------------------------------------------------------------------
    t0 = time.time()
    slat_cfg = weights.config("slat_flow")
    token_sources = slat_cfg["condition"].get("token_sources") or {}
    assert set(token_sources) == {"seg"}, f"the SLAT flow must be conditioned on voxel semantics (token sources {sorted(token_sources)})"
    seg_mode = token_sources["seg"].get("labels", "hard")
    rows = torch.full(occ.shape, -1, dtype=torch.int32)
    rows[occ] = torch.arange(len(occ_coords), dtype=torch.int32)
    C_seg = spec.n_labels - 1
    seg_pred = weights.voxel_semantic(dev, seed=s["seg_seed"], n_draws=s["seg_draws"])
    check_same_spec(seg_pred.spec, spec, "voxel semantic head vs weights")
    log(f"voxel semantics ({seg_mode}, softmax averaged over overlapping windows) ...")
    acc, cnt, mismatch = seg_probs_p2(
        seg_pred, z, rows, len(occ_coords), offsets, [seg_pred.layout_input(c) for c in counts_ss],
        [window_eps_id(w) for w in windows], r, u, seg_batch_size or batch_size, log=log,
    )
    del seg_pred, rows
    seg_info = {"mode": seg_mode, "seed": s["seg_seed"], "draws": s["seg_draws"],
                "head_gate_mismatch": {"total": int(sum(mismatch)), "max_window": int(max(mismatch, default=0))}}
    mean = torch.where((cnt > 0)[:, None], acc / cnt.clamp(min=1)[:, None], torch.zeros_like(acc))
    del acc
    ids_rg = rg_ids(spec.label_names)
    tgt = None
    if not s["rg_pp"] or ids_rg is None:
        seg_info["rg_pp"] = {"applied": False, "reason": "disabled" if not s["rg_pp"] else "no road/ground in the label set"}
    else:
        hr, hg, mr, mg = ids_rg
        try:
            tgt = scene_targets(canvas, origin_m, voxel_m, occ.shape[0], occ.shape[1], hr, hg, mr, mg, s["rg_pp_block"])
        except ValueError as e:
            seg_info["rg_pp"] = {"applied": False, "reason": str(e)}
            log(f"WARNING: road/ground post-processing skipped: {e}")
    if tgt is not None:
        mean, chg = road_ground_rows(mean, occ_coords, tgt, hr, hg, valid_rows=(cnt > 0).cpu().numpy())
        lab_new = mean[torch.as_tensor(chg, device=mean.device)].argmax(1).cpu().numpy() if chg.any() else np.zeros(0, np.int64)
        seg_info["rg_pp"] = {"applied": True, "block": s["rg_pp_block"], "relabelled": int(chg.sum()),
                             "to_road": int((lab_new == hr).sum()), "to_ground": int((lab_new == hg).sum())}
        log(f"  [seg] road/ground from the map: {int(chg.sum())} top-visible voxels relabelled")
    assert mean.shape[1] == C_seg, f"{mean.shape[1]} seg classes, the spec has {C_seg}"
    seg_q = mean if seg_mode == "soft" else one_hot_rows(mean)
    seg_state = {"probs": mean.cpu().half(), "count": cnt.cpu().short()}
    del mean
    has = seg_q.sum(1) > 0
    hist = torch.bincount(seg_q[has].argmax(1).cpu() + 1, minlength=C_seg + 1)
    seg_info.update({"voxels": len(occ_coords), "labelled": int(has.sum()),
                     "argmax_hist": {spec.label_names[k]: int(v) for k, v in enumerate(hist.tolist()) if v}})
    log(f"  [seg] {seg_info['labelled']} of {len(occ_coords)} voxels labelled")
    del cnt
    torch.cuda.empty_cache()
    timing["seg_s"] = time.time() - t0

    # ---- stage 2: shape SLAT ---------------------------------------------------------------------------------
    t0 = time.time()
    log("SLAT flow ...")
    model = weights.slat_flow(dev)
    assert list(model.token_sources) == ["seg"], f"model token sources {list(model.token_sources)}"
    sources = model.source_names
    gspec = parse_mode(s["slat_mode"], sources, s["slat_w"])
    ev = slat_cfg["trainer"]["args"].get("eval", {})
    slat_sampler = {k: v for k, v in {**DEFAULT_SLAT_SAMPLER, **ev.get("sampler", {})}.items() if k != "guidance_strength"}
    norm = weights.slat_normalization()
    res, G = slat_resolution(slat_cfg)
    C = slat_cfg["models"]["denoiser"]["args"]["in_channels"]
    assert (u * r) % G == 0, f"SS occupancy {u * r}^3 per window does not pool to the {G}^3 token grid"
    pool = u * r // G
    sc = G // r
    gcoords = occupancy_to_slat_coords(occ, pool).to(dev)
    noise_slat = torch.randn(len(gcoords), C, generator=gen).to(dev)
    tokens = []
    with torch.no_grad():
        for b in range(0, len(maps), batch_size):
            part = maps[b : b + batch_size]
            enc = model.encode_cond({})  # no image sources: the voxel semantics are the condition
            tokens += [{src: t[j : j + 1] for src, t in enc.items()} for j in range(len(part))]
    seg_ch = int(model.token_sources["seg"].get("channels", 19))
    token_feats = {"seg": seg_token_features(torch.from_numpy(occ_coords).to(dev), seg_q, gcoords, pool, seg_ch)}
    feats = multidiffusion_slat(
        model, gcoords, [tuple(o * sc for o in off) for off in offsets], tokens, gspec, sources, noise_slat,
        slat_sampler, G, batch_size, s["slat_aggregate"], s["slat_boundary_width"], None, log=log, token_feats=token_feats,
    )
    del token_feats, model, tokens
    torch.cuda.empty_cache()
    feats_dn = feats * norm["std"].to(dev) + norm["mean"].to(dev)
    np.savez_compressed(os.path.join(out_dir, "voxels.npz"), coords=occ_coords, voxel_m=voxel_m, origin_m=origin_m)
    has = (seg_q.sum(1) > 0).cpu().numpy()
    qc = seg_q.cpu().numpy()[has]
    np.savez_compressed(
        os.path.join(out_dir, "labels.npz"), coords=occ_coords[has], labels=(qc.argmax(1) + 1).astype(np.uint8),
        probs=qc.astype(np.float16), mean_probs=seg_state["probs"].numpy()[has], count=seg_state["count"].numpy()[has],
        label_names=np.array(spec.label_names), voxel_m=voxel_m, origin_m=origin_m,
    )
    del seg_q, qc
    np.savez_compressed(
        os.path.join(out_dir, "slat.npz"), coords=gcoords.cpu().numpy().astype(np.int32),
        feats=feats_dn.cpu().numpy().astype(np.float32), voxel_m=spec.extent_m / G, origin_m=origin_m,
    )
    dec = weights.shape_decoder(res, dev, subdiv_thresh=s["subdiv_thresh"], intersect_thresh=s["intersect_thresh"])
    log(f"  [SLAT] shape decoder: subdivision logit > {dec.subdiv_thresh:g}, edge intersection logit > {dec.intersect_thresh:g}")
    vertices, faces, mesh_groups = decode_scene_mesh(
        dec, gcoords, feats_dn, [tuple(o * sc for o in off) for off in offsets], G, spec.extent_m,
        s["decode_max_voxels"] or None, s.get("hole_perim") if fill_holes else 0.0, log=log,
    )
    del dec
    torch.cuda.empty_cache()
    log(f"  [SLAT] {len(gcoords)} voxels -> {len(faces)} faces")
    timing["slat_s"] = time.time() - t0

    # ---- outputs + face semantics -------------------------------------------------------------------------------
    t0 = time.time()
    shift = origin_m if world_coords else np.zeros(3)
    ext = mesh_format
    n_faces = len(faces)
    save_mesh(os.path.join(out_dir, f"mesh_raw.{ext}"), vertices + shift, faces, y_up=mesh_y_up)
    log(f"  [mesh] mesh_raw.{ext}: {len(vertices):,} vertices, {n_faces:,} faces")
    mesh = display_mesh(vertices, faces, mesh_groups, mesh_faces, None, display_max_faces, log)
    mesh_seg_info = None
    if face_semantics:
        t1 = time.time()
        from .utils.mesh_seg import mesh_seg_batching, segment_scene, write_outputs

        seg_model = weights.face_semantic(dev)
        log(f"face semantics ({len(seg_model.class_names)} classes) ...")
        rows = seg_state["probs"].float().numpy()
        rows[seg_state["count"].numpy() == 0] = 0
        same = len(mesh[1]) == len(faces) and len(mesh[0]) == len(vertices)
        names = ["mesh_raw"] + ([] if same else ["mesh"])
        parts = [(vertices, faces)] + ([] if same else [mesh])
        seg_res, seg_run = segment_scene(
            seg_model, parts, [[o * cm for o in off] for off in offsets], spec.extent_m,
            gcoords.cpu().numpy(), feats_dn.cpu().numpy(), G, occ_coords, rows, taper_m=s["mesh_seg_taper"],
            cond_support=s["mesh_seg_cond"], log=log, **mesh_seg_batching(mesh_seg_batch_size, mesh_seg_query_chunk),
        )
        if same:
            names, parts, seg_res = ["mesh_raw", "mesh"], parts * 2, seg_res * 2
        seg_run["condition"] = "seg rows"
        mesh_seg_info = write_outputs(out_dir, seg_model, names, parts, seg_res, seg_run, shift, mesh_y_up,
                                      ply=["mesh"] + (["mesh_raw"] if mesh_seg_raw_ply else []), log=log)
        del seg_model, seg_res
        torch.cuda.empty_cache()
        timing["face_seg_s"] = time.time() - t1
    del vertices, faces
    vox_mesh = voxel_surface_mesh(occ.numpy(), voxel_m)
    save_mesh(os.path.join(out_dir, f"voxels.{ext}"), vox_mesh[0] + shift, vox_mesh[1], y_up=mesh_y_up)
    save_mesh(os.path.join(out_dir, f"mesh.{ext}"), mesh[0] + shift, mesh[1], y_up=mesh_y_up)
    log(f"  [mesh] mesh.{ext}: {len(mesh[0]):,} vertices, {len(mesh[1]):,} faces")

    # inputs overview with the windows
    H, W = canvas.shape
    img = Image.fromarray(preview(canvas, spec))
    draw = ImageDraw.Draw(img)
    for w in windows:
        for off in (0, W + 8):
            x0 = (origin[0] + w.ix * cm - canvas.origin[0]) / canvas.px_m + off
            y1 = H - (origin[1] + w.iy * cm - canvas.origin[1]) / canvas.px_m
            n = spec.map_res
            draw.rectangle([x0, y1 - n, x0 + n - 1, y1 - 1], outline=(220, 30, 30), width=3)
    img.save(os.path.join(out_dir, "inputs.png"))

    timing["outputs_s"] = time.time() - t0
    timing["total_s"] = time.time() - t_start
    info = {
        "canvas": os.path.abspath(canvas_dir),
        "region_m": region,
        "map_bounds_m": map_bounds,
        "map_pad_px": {"right": pad_px[0], "top": pad_px[1]},
        "settings": {**s, "batch_size": batch_size, "mesh_format": mesh_format, "mesh_faces": mesh_faces, "fill_holes": fill_holes,
                     "world_coords": world_coords, "mesh_y_up": mesh_y_up, "face_semantics": face_semantics},
        "weights": weights.describe(),
        "ss": {"sampler": ss_sampler, "layout_mode": ss_mode},
        "slat": {"guidance": {"mode": s["slat_mode"], "w": s["slat_w"], "terms": [["+".join(st), c] for st, c in gspec["terms"]]}, "sampler": slat_sampler},
        "voxel_semantics": seg_info,
        "face_semantics": None if mesh_seg_info is None else {k: v for k, v in mesh_seg_info.items() if k != "windows"},
        "lattice": {"cell_m": cm, "origin_m": list(origin), "voxel_m": voxel_m, "slat_voxel_m": spec.extent_m / G},
        "grid": {"lo": list(grid.lo), "shape": list(grid.shape), "origin_m": origin_m.tolist()},
        "region_cells": list(cells),
        "windows": [w.to_dict() for w in windows],
        "counts": {"windows": len(windows), "ss_voxels": int(occ.sum()), "slat_voxels": int(len(gcoords)), "mesh_raw_faces": int(n_faces),
                   "mesh_faces": int(len(mesh[1]))},
        "timing": timing,
        "peak_gpu_memory_gb": round(torch.cuda.max_memory_allocated(dev) / 2**30, 2) if dev.type == "cuda" else None,
    }
    json.dump(info, open(os.path.join(out_dir, "scene.json"), "w"), indent=1, default=str)
    log(f"done: {len(windows)} windows, {int(occ.sum())} voxels, {len(gcoords)} SLAT voxels, {n_faces:,} faces | "
        + ", ".join(f"{k} {v:.0f} s" for k, v in timing.items()) + f" -> {out_dir}")
    return info
