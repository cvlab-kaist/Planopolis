# Inference

`infer.py` turns a semantic map and a height map of any size into a 3D city mesh with per-face semantics.

## Installation

Linux with an NVIDIA GPU (driver >= 550) and [conda](https://docs.conda.io/en/latest/miniconda.html):

```bash
git clone https://github.com/cvlab-kaist/Planopolis.git && cd Planopolis
conda env create -f environment.yml     # Python 3.10, PyTorch 2.6 (CUDA 12.4), CUDA toolkit 12.4 for the builds
conda activate planopolis
bash install_extensions.sh              # flash-attn + TRELLIS.2's CUDA extensions
```

The environment downloads about 5 GB. Compiling the extensions takes 15-30 min.

`install_extensions.sh` installs `flash_attn` 2.7.4.post1 (prebuilt wheel) and builds `nvdiffrast` 0.4.0 and
TRELLIS.2's `cumesh`, `flex_gemm` and `o_voxel` from pinned commits, for the GPUs it finds. To build for other
GPUs, set `TORCH_CUDA_ARCH_LIST` (e.g. `"8.0;8.6;8.9"`). `MAX_JOBS` sets the number of parallel compile jobs
(default 4). This is the [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) environment, reduced to what inference
needs. The same environment runs `video.py render`; the video model itself needs a second environment (see
[VIDEO.md](VIDEO.md)).

## Weights

By default `infer.py` downloads the **latest** release from Hugging Face. This is `sangohkim/Planopolis` at revision
`main`; you can change the repo with `--weights` or `$PLANOPOLIS_WEIGHTS`. The release holds our four models:

| component | role |
|---|---|
| `ss_flow` | stage 1: layout → sparse-structure latent |
| `voxel_semantic` | voxel semantics from the latent and the layout |
| `slat_flow` | stage 2: shape SLAT conditioned on the voxel semantics |
| `face_semantic` | per-face classes of the decoded mesh |

The release also includes `planopolis.json` (label set, default settings).

The public TRELLIS decoders it needs come from Microsoft's repos, at the revisions pinned in `planopolis.json`:
- the sparse-structure decoder, from `microsoft/TRELLIS-image-large`;
- the shape decoder and the SLAT normalisation, from `microsoft/TRELLIS.2-4B`.

Weight options:
- **Pin a release:** `--revision <tag or commit>`.
- **Already-downloaded folder:** `--weights /path/to/folder`, any folder with `planopolis.json`.
- **No network:** `--offline`.
- **Local TRELLIS copies:** set `$PLANOPOLIS_TRELLIS_DIR`, laid out as `<dir>/<repo name>/<path>`.
- **Private repo** (before the public release): log in first with `hf auth login`, or set `$HF_TOKEN`, using an
  account with access to the repo.

Maintainers create the release folder from training runs with `tools/export_weights.py`.

## Input format

A map is a folder with three files on one pixel grid, in a metric map frame: x = image columns, y = up the image,
z = up.

| file | content |
|---|---|
| `canvas.json` | `{"px_m": 0.09765625, "origin": [x0, y0]}`. `origin` is the lower-left corner of the map in metres. `"labels"` (the list below) is optional and checked if present. |
| `semantic.png` | uint16, **class id + 1** per pixel (0 = no map data). Row 0 is the top (+y) edge. |
| `height.npy` | float32 `[H, W]`, **absolute** top-surface height in metres (building roofs, tree tops, ground). NaN = no surface or no data. |

The pixel size is fixed to 50 m / 512 = **0.09765625 m**; resample other maps to it. The map can be any size.

**Class ids.** The label set comes with the weights (`planopolis.json` → `spec.label_names`).
`python infer.py --list_labels` prints it. The current release uses:

| id | class | id | class |
|---|---|---|---|
| 0 | empty | 6 | infrastructure (bridges, elevated roads, railways) |
| 1 | road | 7 | vehicle |
| 2 | ground | 8 | pole (street lights, traffic lights, signs) |
| 3 | building | 9 | barrier (walls, fences, guard rails) |
| 4 | vegetation | 10 | other (street furniture, other) |
| 5 | water | | |

## Running

```bash
python infer.py --input MAP_DIR --output OUT
python infer.py --input MAP_DIR --output OUT --region x0,y0,x1,y1   # part of the map (m, map frame)
python infer.py --input MAP_DIR --output OUT --batch_size 16         # faster, more GPU memory
```

**How the map is processed:**
- **Windows:** the map is cut into 50 m windows on a 3.125 m lattice through its lower-left corner, overlapping by
  at least `--overlap` cells (default 4 = 12.5 m). Where the heights exceed a window's top, more windows are
  stacked above it.
- **MultiDiffusion:** every stage runs on all windows together (shared scene noise, overlaps averaged at every step),
  so the scene is seamless.
- **Padding:** if the map's size is not a multiple of the 3.125 m lattice, its right and top edges are padded with
  ground. The ground is set at the map's median ground height. Maps under 50 m are also padded up to one window.
  `scene.json` records the padding (`map_pad_px`).
- **Edges:** windows with less than `--min_coverage` (0.99) known map are dropped.

**Settings:**
- The defaults come with the release (`planopolis.json` → `defaults`):
  - stage 1: guidance 7.5 (rescale 0.7, interval [0.6, 1]), 12 steps;
  - stage 2: joint guidance w = 3 (rescale 0.5), 12 steps;
  - shape decoder: subdivision logit threshold −8, holes up to 3 m filled;
  - seed 0.
- Override with `--seed`, `--ss_w`, `--slat_w`, `--overlap`, `--min_coverage` and `--subdiv_thresh`.

**Measured on one RTX A6000 (48 GB):**

| map | windows | `--batch_size` | time | peak GPU memory |
|---|---|---|---|---|
| 62.5 × 62.5 m | 4 | 64 | 2.8 min | 14.8 GB |
| 98 × 85 m | 6 | 16 | 3.0 min | 8.9 GB |
| 130 × 130 m | 16 | 64 | 7.4 min | 25.9 GB |
| 88 × 110 m, high-rise (Hong Kong) | 22 (13 stacked) | 16 | 7.0 min | 7.9 GB |

About half of the time is the face semantic decoder (`--no_face_semantics` skips it).

## Outputs

| file | content |
|---|---|
| `inputs.png` | semantic and height of the map, with the generation windows |
| `mesh_raw.ply` | the decoded mesh, holes filled, all faces |
| `mesh.ply` | the same, decimated to `--mesh_faces` (default 1 M) |
| `mesh_seg.ply` | `mesh.ply` with face colours of the face semantics |
| `mesh_seg.npz` | `mesh_raw_face_labels`, `mesh_face_labels` (−1 = unsupported), `mesh_face_probs`, `class_names`, `class_colors` |
| `voxels.npz`, `voxels.ply` | scene occupancy (0.78 m voxels) and its surface |
| `labels.npz` | voxel semantics: `coords`, `labels` (class id), `probs` [M, classes − 1], `label_names` |
| `slat.npz` | shape SLAT: `coords`, `feats` [N, 32] |
| `scene.json` | settings, weights, windows, counts, timing, peak GPU memory |

**Mesh coordinates:**
- Meshes are in metres from `scene.json` → `grid.origin_m`; `--world_coords` writes them in the map frame instead.
- They are z-up; `--y_up` writes them y-up.
- `--mesh_format obj|glb` changes the file type.
- `--no_face_semantics` skips the face semantic decoder.

**Reproducibility:**
- The decimation of `mesh.ply` runs on the GPU and is not bit-reproducible: the face count varies by about ±1 %
  between runs.
- Everything else is reproducible for a given seed, and matches the research code exactly.
- Rarely (once in our tests), GPU kernel autotuning gives a slightly different shape SLAT.

## Python API

```python
from planopolis.weights import Weights
from planopolis.pipeline import generate

weights = Weights.resolve()                 # latest release; or Weights.resolve("/local/folder")
info = generate("MAP_DIR", "OUT", weights, batch_size=8, seed=1)
```
