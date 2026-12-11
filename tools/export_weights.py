"""
Maintainers: pack trained checkpoints into the Hugging Face weight layout that planopolis/weights.py reads.

    python tools/export_weights.py --out OUT_DIR \
        --ss_flow RUN_DIR:STEP --voxel_semantic RUN_DIR:STEP --slat_flow RUN_DIR:STEP --face_semantic CKPT.pt
    huggingface-cli upload sangohkim/Planopolis OUT_DIR .        # then the inference code picks it up (revision main)

Layout written to OUT_DIR:
    planopolis.json                  manifest: format, layout spec (labels, map / voxel geometry), components, the
                                     public TRELLIS files (repo, pinned revision, path) and the default settings
    ss_flow/{config.json, model.safetensors}          stage 1: sparse-structure flow (layout -> SS latent), EMA weights
    voxel_semantic/{config.json, model.safetensors}   voxel semantic head (SS latent + layout -> voxel classes), EMA
    slat_flow/{config.json, model.safetensors}        stage 2: shape SLAT flow conditioned on voxel semantics, EMA
    face_semantic/{config.json, model.safetensors}    face semantic decoder (SLAT + mesh -> per-face classes)

Run configs are kept as trained, minus training-only fields; paths to the public TRELLIS files become references
("@ss_decoder", "@shape_decoder", "@slat_normalization") that the loader resolves to the downloaded files.
"""
import argparse
import datetime
import json
import os

import torch
from safetensors.torch import save_file

FORMAT = 1
EXTERNAL = {
    # public TRELLIS weights, downloaded from Microsoft's repos at a pinned revision (checked against the files we trained with)
    "ss_decoder": {"repo": "microsoft/TRELLIS-image-large", "revision": "25e0d31ffbebe4b5a97464dd851910efc3002d96",
                   "path": "ckpts/ss_dec_conv3d_16l8_fp16", "files": [".json", ".safetensors"]},
    # SS flows with the "ss_enc" layout encoder build it from this config (its weights are then replaced by ours)
    "ss_encoder": {"repo": "microsoft/TRELLIS-image-large", "revision": "25e0d31ffbebe4b5a97464dd851910efc3002d96",
                   "path": "ckpts/ss_enc_conv3d_16l8_fp16", "files": [".json", ".safetensors"]},
    "shape_decoder": {"repo": "microsoft/TRELLIS.2-4B", "revision": "af44b45f2e35a493886929c6d786e563ec68364d",
                      "path": "ckpts/shape_dec_next_dc_f16c32_fp16", "files": [".json", ".safetensors"]},
    "slat_normalization": {"repo": "microsoft/TRELLIS.2-4B", "revision": "af44b45f2e35a493886929c6d786e563ec68364d",
                           "path": "pipeline.json", "files": [""], "key": "shape_slat_normalization"},
}
# the paper's generation setting (CVPR27 G1); infer.py takes these as defaults
DEFAULTS = {
    "seed": 0,
    "overlap": 4, "z_overlap": 4, "floor": "auto", "ground_margin": 6.0, "min_coverage": 0.99,
    "ss_aggregate": "mean", "ss_boundary_width": 1, "occ_threshold": 0.0, "ss_decode": "joint",
    "slat_mode": "joint", "slat_w": 3.0, "slat_aggregate": "central", "slat_boundary_width": 1,
    "seg_seed": 0, "seg_draws": 1, "rg_pp": True, "rg_pp_block": "majority",
    "subdiv_thresh": -8.0, "intersect_thresh": 0.0, "decode_max_voxels": 20000,
    "mesh_seg_taper": 10.0, "mesh_seg_cond": "mesh",
    "hole_perim": None,  # largest filled hole of the decoded mesh (m); None = 3% of a window (1.5 m)
}


def split_spec(s):
    run, _, step = s.rpartition(":")
    return (run, int(step)) if run and step.isdigit() else (s, None)


def ckpt_path(run, step, prefix):
    cfg = json.load(open(os.path.join(run, "config.json")))
    if step is None:
        step = json.load(open(os.path.join(run, "best.json")))["step"]
    ema = cfg["trainer"]["args"]["ema_rate"][0]
    return cfg, os.path.join(run, "ckpts", f"{prefix}_ema{ema}_step{int(step):07d}.pt"), int(step), ema


def replace_paths(obj, table):
    if isinstance(obj, dict):
        return {k: replace_paths(v, table) for k, v in obj.items()}
    if isinstance(obj, list):
        return [replace_paths(v, table) for v in obj]
    if isinstance(obj, str):
        for src, ref in table.items():
            if os.path.normpath(obj) == os.path.normpath(src):
                return ref
    return obj


def save_weights(sd, path):
    sd = {k: v.detach().contiguous().clone() for k, v in sd.items()}
    save_file(sd, path, metadata={"format": "pt"})
    return sum(v.numel() for v in sd.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ss_flow", required=True, help="RUN_DIR[:STEP] of the SS flow (EMA)")
    ap.add_argument("--voxel_semantic", required=True, help="RUN_DIR[:STEP] of the voxel semantic head (EMA)")
    ap.add_argument("--slat_flow", required=True, help="RUN_DIR[:STEP] of the seg-conditioned shape SLAT flow (EMA)")
    ap.add_argument("--face_semantic", required=True, help="checkpoint .pt of the face semantic decoder (label_schema.json two levels up)")
    ap.add_argument("--trellis_root", default="/data/sangoh/uwm/weights", help="local copies of the TRELLIS repos (path -> reference table)")
    ap.add_argument("--version", default=None, help="free-form version tag stored in the manifest")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a default setting of the release (VALUE as JSON, e.g. hole_perim=3.0, slat_w=3)")
    opt = ap.parse_args()
    defaults = dict(DEFAULTS)
    for kv in opt.set:
        k, _, v = kv.partition("=")
        assert k in defaults, f"unknown setting {k} (known: {sorted(defaults)})"
        try:
            defaults[k] = json.loads(v)
        except json.JSONDecodeError:
            defaults[k] = v
    os.makedirs(opt.out, exist_ok=True)
    table = {
        os.path.join(opt.trellis_root, "TRELLIS-image-large", EXTERNAL["ss_decoder"]["path"]): "@ss_decoder",
        os.path.join(opt.trellis_root, "TRELLIS-image-large", EXTERNAL["ss_encoder"]["path"]): "@ss_encoder",
        os.path.join(opt.trellis_root, "TRELLIS.2-4B", EXTERNAL["shape_decoder"]["path"]): "@shape_decoder",
        os.path.join(opt.trellis_root, "TRELLIS.2-4B", EXTERNAL["slat_normalization"]["path"]): "@slat_normalization",
    }
    components, spec = {}, None

    def put(name, cfg, sd, source, extra=None):
        d = os.path.join(opt.out, name)
        os.makedirs(d, exist_ok=True)
        json.dump(cfg, open(os.path.join(d, "config.json"), "w"), indent=1)
        n = save_weights(sd, os.path.join(d, "model.safetensors"))
        components[name] = {"dir": name, "params": n, "source": source, **(extra or {})}
        print(f"{name}: {n / 1e6:.1f} M params <- {source.get('run')}/{source['checkpoint']}", flush=True)

    def run_spec(run):
        nonlocal spec
        s = json.load(open(os.path.join(run, "dataset.json")))["spec"]
        if spec is None:
            spec = s
        assert s == spec, f"{run}: layout spec differs from the other runs'"

    # stage 1: SS flow
    run, step = split_spec(opt.ss_flow)
    cfg, ck, step, ema = ckpt_path(run, step, "denoiser")
    run_spec(run)
    t = cfg["trainer"]["args"]
    cfg = {"models": cfg["models"], "dataset": {"args": {"layout_mode": cfg["dataset"]["args"].get("layout_mode", "onehot")}},
           "trainer": {"args": {k: t[k] for k in ("sigma_min", "null_cond_tokens", "null_cond_channels") if k in t}
                       | {"eval": {"ss_dec": t["eval"]["ss_dec"], "sampler": t["eval"]["sampler"]}}}}
    put("ss_flow", replace_paths(cfg, table), torch.load(ck, map_location="cpu", weights_only=True),
        {"run": os.path.basename(run), "step": step, "ema": ema, "checkpoint": os.path.basename(ck)})

    # voxel semantic head
    run, step = split_spec(opt.voxel_semantic)
    cfg, ck, step, ema = ckpt_path(run, step, "head")
    run_spec(run)
    needs_e12 = any(c.get("name") in ("renoise_tokens", "zero_tokens") for c in cfg.get("features", {}).values())
    assert not needs_e12, "heads with E1-2 token features are not supported by the release loader"
    cfg = {"frozen": {"e12": None, "ss_dec": cfg["frozen"]["ss_dec"]}, "features": cfg.get("features", {}),
           "models": cfg["models"], "dataset": {"args": {k: cfg["dataset"]["args"].get(k) for k in ("layout_mode", "label_merge")}}}
    put("voxel_semantic", replace_paths(cfg, table), torch.load(ck, map_location="cpu", weights_only=True),
        {"run": os.path.basename(run), "step": step, "ema": ema, "checkpoint": os.path.basename(ck)})

    # stage 2: shape SLAT flow
    run, step = split_spec(opt.slat_flow)
    cfg, ck, step, ema = ckpt_path(run, step, "denoiser")
    run_spec(run)
    t = cfg["trainer"]["args"]
    ev = t.get("eval", {})
    cfg = {"models": cfg["models"], "condition": {k: v for k, v in cfg["condition"].items() if k != "cond_drop"},
           "dataset": {"args": {k: cfg["dataset"]["args"].get(k) for k in ("resolution", "normalization", "above_box") if k in cfg["dataset"]["args"]}},
           "trainer": {"args": {"eval": {k: ev[k] for k in ("sampler", "shape_dec", "subdiv_thresh", "intersect_thresh", "guidance") if k in ev}}}}
    put("slat_flow", replace_paths(cfg, table), torch.load(ck, map_location="cpu", weights_only=True),
        {"run": os.path.basename(run), "step": step, "ema": ema, "checkpoint": os.path.basename(ck)})

    # face semantic decoder
    c = torch.load(opt.face_semantic, map_location="cpu", weights_only=False)
    schema_path = os.path.join(os.path.dirname(os.path.dirname(opt.face_semantic)), "label_schema.json")
    schema = json.load(open(schema_path)) if os.path.exists(schema_path) else {}
    colors = schema.get("class_colors") if schema.get("class_names") == list(c["class_names"]) else None
    cfg = {"model_config": c["model_config"], "class_names": list(c["class_names"]), "class_colors": colors,
           "step": int(c.get("step", -1)), "best_metric": c.get("best_metric")}
    fs = os.path.realpath(opt.face_semantic)
    put("face_semantic", cfg, c["state_dict"], {"run": os.path.basename(os.path.dirname(os.path.dirname(fs))), "checkpoint": os.path.basename(fs),
                                                "step": cfg["step"], "val_miou": cfg["best_metric"]})

    manifest = {
        "format": FORMAT, "name": "planopolis", "version": opt.version,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "spec": spec, "components": components, "external": EXTERNAL, "defaults": defaults,
    }
    json.dump(manifest, open(os.path.join(opt.out, "planopolis.json"), "w"), indent=1)
    open(os.path.join(opt.out, "README.md"), "w").write(model_card(manifest))
    print("wrote", os.path.join(opt.out, "planopolis.json"), "and README.md (model card)")


VIDEO_LICENSE = """

The video weights (`video/`) are a Derivative Model of NVIDIA Cosmos-Transfer2.5-2B, licensed by NVIDIA Corporation
under the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/).
They are released under CC BY-NC 4.0 as provided for in its Section 3.3, and their use, reproduction and distribution
must also comply with that agreement. `video/NOTICE` and `video/NVIDIA_OPEN_MODEL_LICENSE.txt` (a copy of the agreement)
go with them."""


def model_card(m: dict) -> str:
    rows = "\n".join(f"| `{k}` | {v['params'] / 1e6:.0f} M | {v['source'].get('run', '')} (step {v['source'].get('step')}) |"
                     for k, v in m["components"].items())
    def ext_list(group):
        return "\n".join(f"- `{k}`: `{v['repo']}` @ `{v['revision'][:7]}`" + (f", `{v['path']}`" if v.get("path") else " (snapshot)")
                         for k, v in m["external"].items() if v.get("group", "scene") == group)

    ext = ext_list("scene")
    video = ""
    if "video" in m["components"]:
        video = f"""
## Video

`video/` holds the appearance video model: a fine-tune (LoRA r32 plus the seg and depth control branches) of
[NVIDIA Cosmos-Transfer2.5-2B](https://huggingface.co/nvidia/Cosmos-Transfer2.5-2B) that turns semantics and depth
rendered from the generated mesh along a camera path into a 5 s, 16 fps street-level video. Use it with `video.py`
from the code repository (docs/VIDEO.md). The NVIDIA base models are downloaded from NVIDIA's gated repos (accept their
terms on Hugging Face first) at pinned revisions, not stored here:
{ext_list("video")}

Built on NVIDIA Cosmos.

No safety guardrails are included: `video.py` runs the model without the prompt and video guardrails of the Cosmos
inference pipeline. If you deploy the model, you are responsible for adding appropriate safety mechanisms, e.g. the
guardrails of [cosmos-transfer2.5](https://github.com/nvidia-cosmos/cosmos-transfer2.5).
"""
    labels = ", ".join(f"{i} {n}" for i, n in enumerate(m["spec"]["label_names"]))
    return f"""---
license: cc-by-nc-4.0
library_name: planopolis
tags:
- 3d
- city-generation
- layout-to-3d
---

# Planopolis weights

These are the weights of [Planopolis](https://github.com/cvlab-kaist/Planopolis), which generates a 3D city mesh with
per-face semantics from a semantic map and a height map. Use them with `infer.py` from the code repository; it
downloads the latest revision of this repo by default.

Release `{m.get('version')}`, created {m.get('created')}.

| component | parameters | trained run |
|---|---|---|
{rows}

The public TRELLIS decoders are downloaded from Microsoft's repos (MIT) at pinned revisions, not stored here:
{ext}

**Classes** (`semantic.png` stores the class id + 1): {labels}.
{video}
## License

The weights in this repository are licensed under
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): non-commercial use, with attribution.
The code is MIT.{VIDEO_LICENSE if video else ""}
"""


if __name__ == "__main__":
    main()
