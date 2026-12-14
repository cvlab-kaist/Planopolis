#!/usr/bin/env bash
# CUDA extensions of the Planopolis environment, at the versions it was tested with. Run inside the activated conda
# environment from environment.yml, on a machine with an NVIDIA GPU:
#   conda activate planopolis && bash install_extensions.sh
# Builds for the GPUs it finds (set TORCH_CUDA_ARCH_LIST, e.g. "8.0;8.6;8.9", to build for others).
# MAX_JOBS limits the parallel compile jobs (default 4).
set -euo pipefail

: "${CONDA_PREFIX:?activate the conda environment first (conda activate planopolis)}"
export CUDA_HOME="${CUDA_HOME:-$CONDA_PREFIX}"
export PATH="$CUDA_HOME/bin:$PATH"
export MAX_JOBS="${MAX_JOBS:-4}"
if [ -z "${TORCH_CUDA_ARCH_LIST:-}" ]; then
    TORCH_CUDA_ARCH_LIST="$(python -c 'import torch; print(";".join(sorted({"%d.%d" % torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())})))')"
    export TORCH_CUDA_ARCH_LIST
fi
echo "CUDA_HOME=$CUDA_HOME  nvcc $(nvcc --version | grep -o 'release [0-9.]*')  TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"

BUILD="$(mktemp -d "${TMPDIR:-/tmp}/planopolis_ext.XXXXXX")"
trap 'rm -rf "$BUILD"' EXIT

clone() {  # clone <url> <commit or tag> <dir>
    git clone --quiet --recursive "$1" "$3"
    git -C "$3" checkout --quiet "$2"
    git -C "$3" submodule update --quiet --init --recursive
}

# flash-attention 2.7.4.post1, prebuilt for torch 2.6 / CUDA 12 / Python 3.10
pip install "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"

# nvdiffrast 0.4.0 (NVIDIA Source Code License, non-commercial)
clone https://github.com/NVlabs/nvdiffrast.git v0.4.0 "$BUILD/nvdiffrast"
pip install "$BUILD/nvdiffrast" --no-build-isolation

# CuMesh, FlexGEMM and o-voxel (TRELLIS.2)
clone https://github.com/JeffreyXiang/CuMesh.git 12289e1062f0603f2f0d0771b02e1395d247f26f "$BUILD/CuMesh"
pip install "$BUILD/CuMesh" --no-build-isolation
clone https://github.com/JeffreyXiang/FlexGEMM.git 6dd94a859c26ee8246888502eada3dd8ad85532e "$BUILD/FlexGEMM"
pip install "$BUILD/FlexGEMM" --no-build-isolation
clone https://github.com/microsoft/TRELLIS.2.git 75fbf0183001ed9876c8dbb35de6b68552ee08bd "$BUILD/TRELLIS.2"
pip install "$BUILD/TRELLIS.2/o-voxel" --no-build-isolation --no-deps

python -c "import flash_attn, nvdiffrast.torch, cumesh, flex_gemm, o_voxel; print('extensions OK')"
