"""
Planopolis video: appearance videos along a camera path through a generated scene (infer.py output).

    # step 1, TRELLIS.2 environment (as infer.py): camera path + renders
    python video.py render --scene outputs/carla_03                          # road route (default), middle 5 s clip
    python video.py render --scene outputs/carla_03 --clips all              # the whole route, 5 s clips
    python video.py render --scene outputs/carla_03 --trajectory cams.json   # your own camera path
    # step 2, Cosmos-Transfer2.5 environment: video model
    python video.py generate --scene outputs/carla_03 [--prompt "..."]

Camera path (step 1):
  default     the road route: the longest drivable path on the generated mesh's road (vehicle) faces, along the road
              centre, eye 1.8 m above the road, pitch -5 deg, about 7 m/s (35 m per 5 s clip); --waypoints
              "x,y;x,y;..." routes through given points instead (mesh metres, see scene.json grid.origin_m)
  --trajectory FILE   JSON or text camera path in mesh metres, z up (format: planopolis_video/trajectory.py, or a
              trajectory.json written by this script). Each entry is one frame at 16 fps; --keyframes resamples
              sparse keyframes at --speed.
  The path is cut into 81-frame clips (5 s at 16 fps, the video model's length): --clips 1 (default, the middle of the
  path), N (the middle N) or all. Clips are generated independently (no continuity across a clip boundary).
Outputs: <scene>/video/<path name>/trajectory.png, clip_XX/{render.npz, render.mp4, trajectory.json, clip.json} (step 1),
  clip_XX/{controls.npz, video.mp4, controls_video.mp4, video.json} (step 2).
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # the control repair matches the paper's runs with one BLAS thread
    os.environ.setdefault(_v, "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import argparse  # noqa: E402
import glob  # noqa: E402
import sys  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))


def add_path_args(p):
    g = p.add_argument_group("camera path (step 1)")
    g.add_argument("--trajectory", default=None, help="camera file (JSON / text, mesh metres); default the road route")
    g.add_argument("--name", default=None, help="name of the path folder (default 'road' or the camera file name)")
    g.add_argument("--clips", default="1", help="1 (default, middle of the path), N or 'all'")
    g.add_argument("--keyframes", action="store_true", help="camera file entries are keyframes: resample at --speed")
    g.add_argument("--waypoints", default=None, help="road route through 'x,y;x,y;...' (mesh metres)")
    g.add_argument("--speed", type=float, default=7.0, help="m/s (road route, keyframes)")
    g.add_argument("--eye_m", type=float, default=1.8, help="road route: camera height above the road (m)")
    g.add_argument("--pitch", type=float, default=-5.0, help="deg, negative = down (road route; frames without one)")
    g.add_argument("--path_classes", default="road,vehicle", help="road route: face classes the camera drives on")
    g.add_argument("--view", default=None, choices=["road", "aerial"], help="selects the default prompt (default road)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="step", required=True)
    r = sub.add_parser("render", help="step 1: camera path + per-clip renders (TRELLIS.2 environment)")
    r.add_argument("--scene", required=True, help="infer.py output folder")
    add_path_args(r)
    r.add_argument("--prompt", default=None, help="text prompt stored with the clips (default: the release's prompt)")
    r.add_argument("--device", default="cuda")

    gp = sub.add_parser("generate", help="step 2: videos of the rendered clips (Cosmos-Transfer2.5 environment)")
    gp.add_argument("--scene", default=None, help="infer.py output folder: every clip under <scene>/video/<name>/")
    gp.add_argument("--name", default=None, help="only this path folder")
    gp.add_argument("--clip_dirs", nargs="*", default=None, help="clip folders instead of --scene")
    gp.add_argument("--prompt", default=None, help="text prompt for every clip (default: clip.json, else the release's)")
    gp.add_argument("--seed", type=int, default=None, help="noise seed root (per clip: hash of seed and clip id; default 2026)")
    gp.add_argument("--steps", type=int, default=None, help="sampling steps (default 35)")
    gp.add_argument("--guidance", type=float, default=None, help="text guidance (default 3)")
    gp.add_argument("--overwrite", action="store_true")
    gp.add_argument("--save_png", action="store_true", help="also save the 81 frames as PNG (lossless)")
    gp.add_argument("--no_comparison", action="store_true", help="skip controls_video.mp4 (controls | video)")
    g = gp.add_argument_group("weights")
    g.add_argument("--weights", default=None, help="Hugging Face repo id or local folder (default $PLANOPOLIS_WEIGHTS or sangohkim/Planopolis)")
    g.add_argument("--revision", default=None)
    g.add_argument("--cache_dir", default=None)
    g.add_argument("--offline", action="store_true")
    gp.add_argument("--device", default="cuda")
    opt = p.parse_args()
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)

    if opt.step == "render":
        from planopolis_video.controls import render_clips
        from planopolis_video.trajectory import PathSettings

        a = PathSettings(path_classes=opt.path_classes, waypoints=opt.waypoints, speed=opt.speed, eye_m=opt.eye_m,
                         pitch=opt.pitch, keyframes=opt.keyframes)
        clips = "all" if opt.clips == "all" else int(opt.clips)
        dirs = render_clips(opt.scene, camera_file=opt.trajectory, name=opt.name, clips=clips, view=opt.view,
                            prompt=opt.prompt, settings=a, device=opt.device)
        print(f"next (Cosmos environment): python video.py generate --scene {opt.scene} --name {os.path.basename(os.path.dirname(dirs[0]))}")
        return

    from planopolis_video.cosmos.generate import generate
    from planopolis_video.weights import VideoWeights

    if opt.clip_dirs:
        dirs = opt.clip_dirs
    elif opt.scene:
        dirs = sorted(glob.glob(os.path.join(opt.scene, "video", opt.name or "*", "clip_*")))
    else:
        raise SystemExit("give --scene or --clip_dirs")
    dirs = [d for d in dirs if os.path.exists(os.path.join(d, "render.npz")) or os.path.exists(os.path.join(d, "controls.npz"))]
    if not dirs:
        raise SystemExit("no rendered clips: run `python video.py render` first")
    w = VideoWeights.resolve(opt.weights, opt.revision, opt.cache_dir, local_files_only=opt.offline)
    generate(dirs, w, opt.prompt, seed=opt.seed, overwrite=opt.overwrite, save_png=opt.save_png,
             comparison=not opt.no_comparison, device=opt.device, steps=opt.steps, guidance=opt.guidance)


if __name__ == "__main__":
    main()
