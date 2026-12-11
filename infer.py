"""
Planopolis inference: semantic + height map (any size) -> 3D city mesh with per-face semantics.

    python infer.py --input examples/carla_03 --output outputs/carla_03
    python infer.py --input MAP_DIR --output OUT --region 0,0,200,150 --batch_size 16
    python infer.py --input MAP_DIR --output OUT --weights /path/to/local/weights      # no download

Input (MAP_DIR, see README "Input format"):
    canvas.json   {"px_m": 0.09765625, "origin": [x0, y0], "labels": [...class names...]}  (labels optional)
    semantic.png  uint16, class id + 1 (0 = no map data), row 0 = the top (+y) edge; ids: --list_labels
    height.npy    float32 [H, W], absolute top-surface height (m), NaN = no surface / no data

The map is cut into overlapping 50 m windows that are generated jointly (MultiDiffusion), so any size works;
time and memory grow with the area (130 x 130 m: 7.4 min, 26 GB of GPU memory with --batch_size 64 on an A6000).
Weights: the latest release from Hugging Face (--weights, default sangohkim/Planopolis; --revision to pin one).
Video: --video renders a street-level camera path (the road route, or --trajectory) and, with --video_python (the
Cosmos-Transfer2.5 environment), generates its appearance video; see video.py and docs/VIDEO.md.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", "-i", help="map folder: canvas.json, semantic.png, height.npy")
    p.add_argument("--output", "-o", help="output folder")
    p.add_argument("--list_labels", action="store_true", help="print the class ids of the weights' label set and exit")
    p.add_argument("--region", default=None, help="x0,y0,x1,y1 in m (map frame); default the whole map")

    g = p.add_argument_group("weights")
    g.add_argument("--weights", default=None, help="Hugging Face repo id or local folder (default $PLANOPOLIS_WEIGHTS or sangohkim/Planopolis)")
    g.add_argument("--revision", default=None, help="repo revision (branch, tag or commit); default the latest (main)")
    g.add_argument("--cache_dir", default=None, help="Hugging Face cache folder (default ~/.cache/huggingface)")
    g.add_argument("--offline", action="store_true", help="use only files already in the cache")

    g = p.add_argument_group("sampling (default: the release's settings, planopolis.json 'defaults')")
    g.add_argument("--seed", type=int, default=None)
    g.add_argument("--ss_w", type=float, default=None, help="stage 1 guidance strength (default the SS flow's, 7.5)")
    g.add_argument("--slat_w", type=float, default=None, help="stage 2 guidance strength (default 3)")
    g.add_argument("--overlap", type=int, default=None, help="min window overlap in cells of 3.125 m (default 4)")
    g.add_argument("--min_coverage", type=float, default=None, help="drop windows with less known map than this (default 0.99)")
    g.add_argument("--subdiv_thresh", type=float, default=None, help="shape decoder subdivision logit threshold (default -8)")

    g = p.add_argument_group("runtime")
    g.add_argument("--batch_size", type=int, default=4, help="windows per model call (more = faster, more memory)")
    g.add_argument("--face_batch_size", type=int, default=None, help="windows per face semantics call (default 4)")
    g.add_argument("--device", default="cuda")

    g = p.add_argument_group("outputs")
    g.add_argument("--mesh_format", default="ply", choices=["ply", "obj", "glb"])
    g.add_argument("--mesh_faces", type=int, default=1_000_000, help="faces of mesh.<fmt> (mesh_raw keeps all; 0 = no decimation)")
    g.add_argument("--no_face_semantics", action="store_true", help="skip the face semantic decoder")
    g.add_argument("--raw_seg_ply", action="store_true", help="also write mesh_raw_seg.ply (all faces, coloured)")
    g.add_argument("--world_coords", action="store_true", help="meshes in the map frame (default: metres from the grid origin)")
    g.add_argument("--y_up", action="store_true", help="export meshes y-up (default z-up)")

    g = p.add_argument_group("video (video.py; needs face semantics)")
    g.add_argument("--video", action="store_true", help="also render a camera path through the scene (video.py render) and, "
                   "with --video_python, generate its video (video.py generate)")
    g.add_argument("--trajectory", default=None, help="camera file for the video (default: the road route)")
    g.add_argument("--video_clips", default="1", help="5 s clips along the path: 1 (default), N or all")
    g.add_argument("--prompt", default=None, help="video text prompt (default: the release's street prompt)")
    g.add_argument("--video_python", default=os.environ.get("PLANOPOLIS_VIDEO_PYTHON"),
                   help="python of the Cosmos-Transfer2.5 environment (default $PLANOPOLIS_VIDEO_PYTHON); "
                        "without it the video step stops after the renders and prints the command")
    return p.parse_args()


def main():
    opt = parse_args()
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from planopolis.pipeline import generate
    from planopolis.weights import Weights

    weights = Weights.resolve(opt.weights, opt.revision, opt.cache_dir, local_files_only=opt.offline)
    if opt.list_labels:
        print("class id (semantic.png stores id + 1; 0 = no map data):")
        for i, n in enumerate(weights.spec.label_names):
            print(f"  {i:2d}  {n}")
        return
    if not opt.input or not opt.output:
        raise SystemExit("give --input and --output")
    region = [float(v) for v in opt.region.split(",")] if opt.region else None
    if region is not None and len(region) != 4:
        raise SystemExit("--region needs x0,y0,x1,y1")
    generate(
        opt.input, opt.output, weights, region=region, batch_size=opt.batch_size, device=opt.device,
        face_semantics=not opt.no_face_semantics, mesh_seg_batch_size=opt.face_batch_size, mesh_seg_raw_ply=opt.raw_seg_ply,
        mesh_format=opt.mesh_format, mesh_faces=opt.mesh_faces, world_coords=opt.world_coords, mesh_y_up=opt.y_up,
        seed=opt.seed, ss_w=opt.ss_w, slat_w=opt.slat_w, overlap=opt.overlap, min_coverage=opt.min_coverage,
        subdiv_thresh=opt.subdiv_thresh,
    )
    if opt.video:
        run_video(opt)


def run_video(opt):
    import shlex
    import subprocess

    if opt.no_face_semantics:
        raise SystemExit("--video needs the face semantics (drop --no_face_semantics)")
    from planopolis_video.controls import render_clips

    clips = "all" if opt.video_clips == "all" else int(opt.video_clips)
    dirs = render_clips(opt.output, camera_file=opt.trajectory, clips=clips, prompt=opt.prompt, device=opt.device)
    cmd = ["video.py", "generate", "--scene", opt.output, "--name", os.path.basename(os.path.dirname(dirs[0]))]
    for k in ("weights", "revision", "cache_dir"):
        if getattr(opt, k):
            cmd += [f"--{k}", getattr(opt, k)]
    cmd += ["--offline"] if opt.offline else []
    if not opt.video_python:
        print("video step 2 (Cosmos-Transfer2.5 environment):\n  python " + " ".join(shlex.quote(c) for c in cmd))
        return
    subprocess.run([opt.video_python, os.path.join(ROOT, cmd[0])] + cmd[1:], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
