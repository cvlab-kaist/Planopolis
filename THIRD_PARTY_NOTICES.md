# Third-party notices

## Code in this repository

| part | origin | license |
|---|---|---|
| `planopolis/` | Forked from GenRecon (Katharina Schmid, MIT; see `LICENSE`). | MIT |
| `planopolis/models`, `planopolis/modules`, `planopolis/representations`, `planopolis/pipelines/samplers` | Adapted from [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (Microsoft, MIT). | MIT, notice below |
| `planopolis/utils/mesh_seg.py` | Inference parts of the face semantic decoder, from a TRELLIS.2 fork. | MIT, notice below |
| `patches/cosmos-transfer2.5-2ff49d0-control-gating.patch` | A modification of Cosmos-Transfer2.5's `minimal_v4_lvg_dit_control_vace.py` (Apache-2.0). | Apache-2.0 |

```
MIT License

Copyright (c) Microsoft Corporation.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## External dependencies (not included here)

- `nvdiffrast` (and `nvdiffrec`, if installed) are under the NVIDIA Source Code License (non-commercial).
  They are installed separately and not redistributed here.
- `o_voxel`, `cumesh` and `flex_gemm` come with TRELLIS.2 (MIT).
- `cosmos-transfer2.5` / `cosmos-oss` ([nvidia-cosmos/cosmos-transfer2.5](https://github.com/nvidia-cosmos/cosmos-transfer2.5),
  Apache-2.0) and their dependencies form the environment of the video step. They are installed separately.

## Model weights

- **The Planopolis weights** on Hugging Face ([sangohkim/Planopolis](https://huggingface.co/sangohkim/Planopolis)) are released under
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
- **The public TRELLIS decoders** the code downloads (`microsoft/TRELLIS-image-large`, `microsoft/TRELLIS.2-4B`) are
  under their own licenses (MIT).
- **The NVIDIA Cosmos models** the video step downloads (`nvidia/Cosmos-Transfer2.5-2B`, `nvidia/Cosmos-Predict2.5-2B`,
  `nvidia/Cosmos-Reason1-7B`) are under the
  [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)
  (gated on Hugging Face; a copy of the agreement is in [licenses/](licenses/NVIDIA_OPEN_MODEL_LICENSE.txt)).
- **The Planopolis video weights** are a Derivative Model of Cosmos-Transfer2.5-2B: Licensed by NVIDIA Corporation
  under the NVIDIA Open Model License. Built on NVIDIA Cosmos. They are released under CC BY-NC 4.0 as provided for in
  Section 3.3 of that agreement, and their use must also comply with it. No safety guardrails are included.
