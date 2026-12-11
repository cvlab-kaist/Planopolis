<div align="center">

# Planopolis: From a Single Layout to a Realistic 3D Urban World

[Sangoh Kim](https://www.linkedin.com/in/sangoh-kim-9395282b9/)<sup>1</sup>,
[Jinhyeok Choi](https://wlsguur.github.io/)<sup>1</sup>,
Soojong Jeon<sup>1</sup>,
[Youngjin Shin](https://jaden-shin-1214.github.io/)<sup>1</sup>,
Yoonchan Kim<sup>2</sup>,
Namwoo Kim<sup>1,3</sup>,
Donghyun Yoon<sup>1,3</sup>,
[Yoonjin Yoon](https://sites.google.com/view/yoonjintrue/home?authuser=0)<sup>1,3</sup>,
[Seungryong Kim](https://scholar.google.com/citations?user=cIK1hS8AAAAJ&hl=ko)<sup>1</sup>

<sup>1</sup>KAIST AI &nbsp;&nbsp; <sup>2</sup>Yonsei University &nbsp;&nbsp; <sup>3</sup>KAIST Urban Institute

[![Project Page](https://img.shields.io/badge/Project-Page-blue)](https://cvlab-kaist.github.io/Planopolis/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.16851-b31b1b)](https://arxiv.org/abs/2612.16851)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-ffc107)](https://huggingface.co/sangohkim/Planopolis)

<a href="https://cvlab-kaist.github.io/Planopolis/"><img src="assets/teaser.png" alt="Planopolis teaser" width="100%"></a>

</div>

Official implementation of **Planopolis**. Given a semantic map and a height map, Planopolis generates a detailed 3D urban mesh with a semantic label on every face. It then renders realistic, text-controllable videos of the generated city.

## News

- **2026-12**: Inference code and [model weights](https://huggingface.co/sangohkim/Planopolis) are released. See [Inference](#inference).
- **2026-12**: The paper is on [arXiv](https://arxiv.org/abs/2612.16851). Code is coming soon.
- **2026-12**: The [project page](https://cvlab-kaist.github.io/Planopolis/) is online. The paper and code are coming soon.

## Abstract

Generating realistic 3D urban scenes from top-down layouts remains challenging, as existing approaches struggle to produce detailed geometry while faithfully preserving the input layout. Moreover, realistic appearance generation benefits from semantic guidance that is not readily available for newly generated geometry. We introduce **Planopolis**, a framework that generates detailed semantic urban meshes directly from semantic and height maps. Building upon a pretrained 3D generative model, we propose **Cascaded Semantic Conditioning**, which progressively integrates semantic conditioning and decoding across generation stages. Height-aware semantic distribution lifting guides sparse structure generation, while predicted voxel semantics guide shape generation and subsequent face semantic decoding. The resulting semantic meshes provide spatially aligned depth and semantic conditions for video diffusion, enabling realistic appearance generation along camera trajectories with flexible text-driven control. Extensive experiments across diverse urban layouts demonstrate that Planopolis achieves state-of-the-art layout adherence and structural coherence while producing realistic and semantically faithful urban appearances.

## Method

<p align="center">
  <img src="https://cvlab-kaist.github.io/Planopolis/assets/paper/architecture.webp" alt="Planopolis architecture" width="100%">
</p>

1. **Sparse structure with voxel semantics.** Height-aware semantic distribution lifting guides sparse structure generation. Voxel semantics are decoded from the generated structure.
2. **Mesh with face semantics.** Predicted voxel semantics guide shape generation. Face semantics are then decoded, so every mesh face receives a label.
3. **Geometry- and semantics-guided appearance.** Depth and semantics rendered from the mesh along a camera trajectory condition video diffusion. A text prompt sets the appearance.

## Inference

```bash
python infer.py --input MAP_DIR --output OUT
```

`MAP_DIR` holds a semantic map (`semantic.png`), an absolute height map (`height.npy`) and `canvas.json`, at
0.0977 m per pixel and of any size. The map is generated in overlapping 50 m windows (MultiDiffusion), giving
`mesh.ply`, `mesh_raw.ply` and per-face semantics (`mesh_seg.ply`, `mesh_seg.npz`). The latest weights are
downloaded from Hugging Face ([sangohkim/Planopolis](https://huggingface.co/sangohkim/Planopolis)). See [docs/INFERENCE.md](docs/INFERENCE.md) for installation, the input format,
settings and outputs.

```bash
python video.py render --scene OUT          # camera path (road route by default, or --trajectory FILE) + renders
python video.py generate --scene OUT        # street-level video (Cosmos-Transfer2.5 environment)
```

The video step drives a camera along the generated road (or your own camera path), renders semantics and depth from
the mesh and generates a 5 s, 16 fps video per clip with the fine-tuned Cosmos-Transfer2.5 model (Built on NVIDIA
Cosmos; no safety guardrails are included). See [docs/VIDEO.md](docs/VIDEO.md).

## License

- **Code:** MIT, see [LICENSE](LICENSE).
- **Model weights:** [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), see the [model card](https://huggingface.co/sangohkim/Planopolis) on Hugging Face.
  The video weights are a Derivative Model of NVIDIA Cosmos-Transfer2.5-2B, licensed by NVIDIA Corporation under the
  [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)
  (copy in [licenses/](licenses/NVIDIA_OPEN_MODEL_LICENSE.txt)); they are released under CC BY-NC 4.0 as its
  Section 3.3 provides, and their use must also comply with it. The NVIDIA base models are downloaded from NVIDIA's
  Hugging Face repositories, not redistributed here.
- **Third-party code:** TRELLIS.2 and GenRecon (MIT); Cosmos-Transfer2.5 (Apache-2.0, installed separately, with a
  patch in `patches/`); nvdiffrast is under its own license and installed separately.
  See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Release Plan

- [x] Inference code
- [x] Model weights
- [ ] Training code
- [ ] Data processing

## Citation

If you find this work useful, please cite the [paper](https://arxiv.org/abs/2612.16851):

```bibtex
@article{kim2026planopolis,
  title = {Planopolis: From a Single Layout to a Realistic 3D Urban World},
  author = {Sangoh Kim and Jinhyeok Choi and Soojong Jeon and Youngjin Shin and
            Yoonchan Kim and Namwoo Kim and Donghyun Yoon and Yoonjin Yoon and
            Seungryong Kim},
  journal = {arXiv preprint arXiv:2612.16851},
  year = {2026}
}
```
