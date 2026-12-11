"""
Add the video model to an exported release folder (tools/export_weights.py output). Run in the Cosmos environment.

    python tools/export_video_weights.py --out OUT_DIR --checkpoint TRAIN_DIR/checkpoints/step_00003200

Writes OUT_DIR/video/{config.json, model.safetensors} and adds components.video plus the NVIDIA base models
(externals of group "video", pinned revisions) to OUT_DIR/planopolis.json.
model.safetensors = every model tensor of the training checkpoint (PyTorch DCP): the LoRA of the base DiT, the two
trained control branches and their embedders, and the network's buffers. Optimizer state is left out.
"""
import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from planopolis_video.common import CLASS_COLORS, CLASS_NAMES, FPS, FRAMES, HEIGHT, TO_URBAN16, WIDTH  # noqa: E402

EXTERNAL = {
    "cosmos_seg": dict(repo="nvidia/Cosmos-Transfer2.5-2B", revision="23057a4167b89de89a4a397fdbf3887994d115eb",
                       path="general/seg/5136ef49-6d8d-42e8-8abf-7dac722a304a_ema_bf16.pt", files=[""], group="video",
                       role="base DiT + seg control branch + text projection"),
    "cosmos_depth": dict(repo="nvidia/Cosmos-Transfer2.5-2B", revision="dea7737ca29dd8d9086413c6dc5724b8250a0bb4",
                         path="general/depth/626e6618-bfcd-4d9a-a077-1409e2ce353f_ema_bf16.pt", files=[""], group="video",
                         role="depth control branch (shape template; replaced by ours)"),
    "cosmos_text_encoder": dict(repo="nvidia/Cosmos-Reason1-7B", revision="3210bec0495fdc7a8d3dbb8d58da5711eab4b423",
                                snapshot=True, group="video", role="text encoder"),
    "cosmos_tokenizer": dict(repo="nvidia/Cosmos-Predict2.5-2B", revision="f176dc95b4a70f53ce01c4b302851595e7322b00",
                             path="tokenizer.pth", files=[""], group="video", role="Wan2.1 video VAE"),
}

DEFAULT_PROMPTS = {
    "road": ("The video captures a forward-moving perspective along a quiet city street. Paved asphalt roads with painted "
             "lane markings run between multi-story buildings with concrete, brick, and glass facades, windows, and "
             "balconies. Concrete sidewalks line both sides of the road, with street poles, fences, and patches of grass "
             "and trees along the curb. As the camera moves steadily forward, more buildings and intersections come into "
             "view in the distance. The street is relatively quiet, with little traffic visible. The camera maintains a "
             "smooth, steady pace, providing a continuous view of the street as it progresses."),
    "aerial": ("The video captures an aerial view of a city district, with the camera gliding smoothly forward above the "
               "streets. Paved roads with lane markings run between blocks of buildings with flat and pitched rooftops and "
               "concrete, brick, and glass facades. Sidewalks, street poles, fences, and patches of grass and trees line "
               "the streets and fill the open spaces between buildings. As the camera moves forward, more rooftops, "
               "intersections, and green areas come into view. The streets are relatively quiet, with little traffic "
               "visible. The camera motion remains smooth and steady throughout."),
}

# NVIDIA Open Model License section 3.1: a copy of the agreement and this notice go with the derivative weights
NVIDIA_LICENSE = Path(__file__).resolve().parents[1] / "licenses" / "NVIDIA_OPEN_MODEL_LICENSE.txt"
NOTICE = """Licensed by NVIDIA Corporation under the NVIDIA Open Model License

Built on NVIDIA Cosmos.

The Planopolis video weights in this folder (model.safetensors) are a Derivative Model of NVIDIA Cosmos-Transfer2.5-2B
(https://huggingface.co/nvidia/Cosmos-Transfer2.5-2B): LoRA adapters plus the seg and depth control branches and
control embedders, fine-tuned from NVIDIA's checkpoints. They are licensed under CC BY-NC 4.0
(https://creativecommons.org/licenses/by-nc/4.0/), as provided for in Section 3.3 of the NVIDIA Open Model License;
their use, reproduction and distribution must also comply with that agreement (NVIDIA_OPEN_MODEL_LICENSE.txt in this
folder). The NVIDIA base models are not included; they are downloaded from NVIDIA's repositories under their own terms.

No safety guardrails are included. If you deploy the model, you are responsible for adding appropriate safety
mechanisms, e.g. the guardrails of https://github.com/nvidia-cosmos/cosmos-transfer2.5.
"""


def read_model_state(checkpoint):
    import torch
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint import DefaultLoadPlanner, FileSystemReader
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata

    reader = FileSystemReader(str(Path(checkpoint) / "state"))
    md = reader.read_metadata().state_dict_metadata
    tensors = {k.removeprefix("model."): torch.empty(v.size, dtype=v.properties.dtype, device="cpu")
               for k, v in md.items() if k.startswith("model.") and isinstance(v, TensorStorageMetadata)}
    dcp.load(dict(model=tensors), storage_reader=reader, planner=DefaultLoadPlanner(allow_partial_load=True), no_dist=True)
    return tensors


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", required=True, help="release folder with planopolis.json")
    p.add_argument("--checkpoint", required=True, help="training checkpoint step folder (metadata.json, state/)")
    opt = p.parse_args()
    from safetensors.torch import save_file

    out = Path(opt.out)
    manifest_path = out / "planopolis.json"
    manifest = json.load(open(manifest_path))
    meta = json.load(open(Path(opt.checkpoint) / "metadata.json"))
    tc = meta["config"]
    if (tc["frames"], tc["width"], tc["height"]) != (FRAMES, WIDTH, HEIGHT) or list(tc["depth_percentiles"]) != [0.5, 99.5]:
        raise ValueError("unexpected training contract")
    state = read_model_state(opt.checkpoint)
    vdir = out / "video"
    vdir.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in state.items()}, str(vdir / "model.safetensors"),
              metadata={"format": "pt", "step": str(meta["step"])})
    (vdir / "NOTICE").write_text(NOTICE)
    (vdir / "NVIDIA_OPEN_MODEL_LICENSE.txt").write_text(NVIDIA_LICENSE.read_text())
    n_params = sum(v.numel() for k, v in state.items() if not k.endswith("_extra_state"))
    lora = sum(v.numel() for k, v in state.items() if "lora_" in k)
    config = dict(
        network={k: tc[k] for k in ("attention_backend", "lora_rank", "lora_alpha", "lora_dropout", "lora_targets", "reference_image")},
        frames=FRAMES, width=WIDTH, height=HEIGHT, fps=FPS, fov_x_deg=90.0,
        depth="camera-Z -> inverse depth; clip-wide 0.5 / 99.5 percentiles (every 4th pixel) -> 0..255, near white, invalid 0",
        depth_percentiles=[0.5, 99.5], class_names=CLASS_NAMES, class_colors=CLASS_COLORS, unknown_id=255,
        mesh_class_to_id=TO_URBAN16,
        defaults=dict(steps=35, shift=5.0, guidance=3.0, seg_weight=1.0, depth_weight=1.0, control_mode="both",
                      sky_depth_valid=True, empty_seg_to_unknown=True, fps=float(FPS), seed=2026),
        default_prompts=DEFAULT_PROMPTS,
        training=dict(base="nvidia/Cosmos-Transfer2.5-2B (general seg + depth control)", step=meta["step"],
                      lora=f"r{tc['lora_rank']} alpha {tc['lora_alpha']}", control_branches="seg + depth, fully trained",
                      condition_dropout=tc["condition_dropout"], text_dropout=tc.get("text_dropout"),
                      reference_dropout_note="reference-image branch trained with dropout 0.5; inference uses zero tokens"))
    json.dump(config, open(vdir / "config.json", "w"), indent=1)
    manifest["components"]["video"] = dict(dir="video", params=int(n_params),
                                           source=dict(run=Path(tc["output"]).name, step=int(meta["step"]),
                                                       checkpoint=Path(opt.checkpoint).name, lora_params=int(lora)))
    manifest["external"].update(EXTERNAL)
    manifest["video_added"] = datetime.now().isoformat(timespec="seconds")
    json.dump(manifest, open(manifest_path, "w"), indent=1)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from export_weights import model_card

    (out / "README.md").write_text(model_card(manifest))
    size =os.path.getsize(vdir / "model.safetensors") / 1e9
    print(f"video: {len(state)} tensors, {n_params / 1e6:.0f} M parameters ({lora / 1e6:.0f} M LoRA), {size:.2f} GB -> {vdir}")


if __name__ == "__main__":
    main()
