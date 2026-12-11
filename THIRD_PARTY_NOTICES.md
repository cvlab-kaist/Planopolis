# Third-party notices

## Code in this repository

| part | origin | license |
|---|---|---|
| `planopolis/` | Forked from GenRecon (Katharina Schmid, MIT; see `LICENSE`). | MIT |
| `planopolis/models`, `planopolis/modules`, `planopolis/representations`, `planopolis/pipelines/samplers` | Adapted from [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (Microsoft, MIT). | MIT, notice below |
| `planopolis/utils/mesh_seg.py` | Inference parts of the face semantic decoder, from a TRELLIS.2 fork. | MIT, notice below |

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

## Model weights

- **The Planopolis weights** on Hugging Face are released under
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
- **The public TRELLIS decoders** the code downloads (`microsoft/TRELLIS-image-large`, `microsoft/TRELLIS.2-4B`) are
  under their own licenses (MIT).
