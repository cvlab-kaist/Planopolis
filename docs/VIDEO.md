# Video

Planopolis's appearance stage renders semantics and depth from the generated mesh along a camera path and turns them
into a street-level video with a fine-tuned [Cosmos-Transfer2.5-2B](https://github.com/nvidia-cosmos/cosmos-transfer2.5)
(seg + depth control, LoRA). A text prompt sets the look.

It runs in two steps and two Python environments:

| step | command | environment | time (A6000) |
|---|---|---|---|
| 1. camera path + renders | `python video.py render --scene OUT` | the Planopolis (TRELLIS.2) environment of `infer.py` | ~10 s per clip + mesh loading |
| 2. controls + video | `python video.py generate --scene OUT` | a Cosmos-Transfer2.5 environment | ~1 min (CPU) + ~6 min (GPU, 18 GB) per clip |

`OUT` is an `infer.py` output folder (`mesh_raw.ply`, `mesh_seg.npz`, `scene.json`; face semantics on, z-up meshes).
`infer.py --video` runs step 1 right after the scene and, with `--video_python` (or `$PLANOPOLIS_VIDEO_PYTHON`) set to
the Cosmos environment's python, step 2 as well.

## Installation (step 2)

```bash
git clone https://github.com/nvidia-cosmos/cosmos-transfer2.5.git && cd cosmos-transfer2.5
git checkout 2ff49d0717af02057ae79bc75c00fbff9da1b4e7
git apply /path/to/Planopolis/patches/cosmos-transfer2.5-2ff49d0-control-gating.patch
uv sync --extra=cu128          # or follow the repository's docs/setup.md
```

The patch adds per-sample control gating to the control network (`minimal_v4_lvg_dit_control_vace.py`), which the
fine-tuned model was trained with. Then run step 2 with that environment's python, e.g.
`/path/to/cosmos-transfer2.5/.venv/bin/python video.py generate ...` from the Planopolis folder (`planopolis_video`
does not import the TRELLIS.2 code).

### Weights

- **Planopolis video weights** (`video/` in the [Hugging Face repo](https://huggingface.co/sangohkim/Planopolis), 3 GB): the LoRA, both trained control branches and
  the control embedders. Downloaded on first use like the scene weights (`--weights`, `--revision`, `--offline`).
- **NVIDIA base models** (gated, [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)):
  accept the terms on Hugging Face for
  [nvidia/Cosmos-Transfer2.5-2B](https://huggingface.co/nvidia/Cosmos-Transfer2.5-2B),
  [nvidia/Cosmos-Predict2.5-2B](https://huggingface.co/nvidia/Cosmos-Predict2.5-2B) and
  [nvidia/Cosmos-Reason1-7B](https://huggingface.co/nvidia/Cosmos-Reason1-7B), then `huggingface-cli login`. The
  exact files and revisions are listed in `planopolis.json` (`externals`, group `video`): the seg and depth control
  checkpoints (base DiT), the Wan2.1 VAE (`tokenizer.pth`) and the Reason1 text encoder (~17 GB). They are downloaded
  into the Hugging Face cache, not redistributed with Planopolis.

### License and safety

Built on NVIDIA Cosmos. The video weights are a Derivative Model of NVIDIA Cosmos-Transfer2.5-2B, licensed by NVIDIA
Corporation under the NVIDIA Open Model License. They are released under CC BY-NC 4.0 as provided for in Section 3.3
of that agreement, and their use must also comply with it (`video/NOTICE` and a copy of the agreement,
`video/NVIDIA_OPEN_MODEL_LICENSE.txt`, come with the weights; the copy is also in `licenses/`).

No safety guardrails are included: `video.py` runs the model without the prompt and video guardrails of the Cosmos
inference pipeline (prompt blocklist and classifier, video content filter, face blur). If you deploy the model, you
are responsible for adding appropriate safety mechanisms, e.g. the guardrails of
[cosmos-transfer2.5](https://github.com/nvidia-cosmos/cosmos-transfer2.5).

## Camera path (step 1)

```bash
python video.py render --scene OUT                               # road route, the middle 5 s clip
python video.py render --scene OUT --clips all                   # the whole route as consecutive 5 s clips
python video.py render --scene OUT --waypoints "20,30;90,110"    # road route through given points
python video.py render --scene OUT --trajectory cams.json        # your own camera path
python video.py render --scene OUT --trajectory keys.txt --keyframes --speed 5
```

**Road route (default).** The camera drives along the generated road: the near-horizontal mesh faces classified road
(or vehicle) are rasterised top-down at 0.5 m, cleaned, and the longest drivable path is traced along the road centre
(or through `--waypoints`, in mesh metres). The eye is 1.8 m above the road, looking along the route with a −5° pitch,
at about 7 m/s (`--speed`, `--eye_m`, `--pitch`). These are the settings of the paper's street-level clips. A route
shorter than one clip is slowed down to fill it.

**Camera file (`--trajectory`).** Mesh metres, z up (`scene.json` `grid.origin_m` is the map position of the mesh
origin). One entry per video frame at 16 fps; with `--keyframes` the entries are keyframes, resampled at `--speed`.

- JSON: a list of frames, or `{"frames": [...], "pitch_deg": ..., "c2w_convention": "opencv" | "opengl"}`. Each frame
  has `"eye": [x, y, z]` and at most one of `"look_at": [x, y, z]`, `"yaw_deg"` (+ `"pitch_deg"`; yaw 0 = +x,
  90 = +y, pitch < 0 = down) or `"c2w"` (4×4 camera-to-world). Frames without an orientation look along the direction
  of travel.
- Text: one frame per row, `x y z`, `x y z yaw`, `x y z yaw pitch` or `x y z look_x look_y look_z` (degrees; `#`
  comments).
- The `trajectory.json` written for each clip is itself a valid camera file, e.g. to re-render an edited path.

The field of view is fixed at 90° horizontal (768 × 432), as in training.

**Clips.** The video model makes 81-frame clips (5 s at 16 fps). A path is cut into consecutive clips; `--clips 1`
(default) keeps the middle one, `--clips N` the middle N, `--clips all` every clip. Each clip is generated
independently, so there is no continuity across a clip boundary.

**Renders.** Each frame gets Urban16 class ids (the face classes mapped by name: infrastructure → bridge,
barrier → fence; a ray that hits nothing is sky above the horizon and empty below) and camera-Z depth. Faces outside
the map (the padding) are left out.

## Video (step 2)

```bash
python video.py generate --scene OUT                             # every rendered clip under OUT/video/
python video.py generate --scene OUT --name road --prompt "A rainy evening street in ..."
python video.py generate --clip_dirs OUT/video/road/clip_01 --seed 7 --save_png
```

1. **Controls** (CPU, once per render): empty → unknown, a road / surface repair that fills small holes and relabels
   stray patches on the road plane, per-frame cleanup and a temporal vote over ±2 frames, then inverse depth
   normalised over the clip (0.5 / 99.5 percentiles) → `controls.npz`.
2. **Generation**: UniPC, 35 steps, shift 5, text guidance 3, seg and depth control weights 1. The prompt comes from
   `--prompt`, else `clip.json` (`video.py render --prompt`), else the release's default street prompt
   (`video/config.json` `default_prompts`). The noise seed of a clip is a hash of `--seed` (default 2026) and the clip
   id, so results are reproducible.

## Outputs

```
OUT/video/<path>/
  trajectory.png            top-down map: whole path (grey), each clip (red, start green)
  clip_00/
    render.npz              ids [81, 432, 768] uint8, depth float32 (m)          step 1
    render.mp4              preview: classes | depth
    trajectory.json         intrinsics, per-frame eye / yaw / pitch / c2w (OpenCV)
    clip.json               clip id, view, prompt
    controls.npz            seg_id, depth_gray, depth_valid (model inputs)        step 2
    video.mp4               the generated video (H.264, CRF 18); --save_png adds frames/
    controls_video.mp4      seg | depth | video
    video.json              prompt, seed, settings, weights
```

## Reproducing the paper's clips

With the paper's camera files, the release reproduces the paper's controls and videos bit for bit (checked on an
A6000; CUDA kernels can differ across GPU types). The control repair needs OpenCV 4.11 (installed by the Cosmos
environment) and a single BLAS thread (`video.py` sets `OPENBLAS_NUM_THREADS=1`).
