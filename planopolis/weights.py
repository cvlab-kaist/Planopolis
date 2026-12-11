"""
Planopolis weights: resolve the released weights (Hugging Face repo or a local folder) and build the models.

    w = Weights.resolve()                                  # latest weights from the default repo (revision "main")
    w = Weights.resolve("sangohkim/Planopolis", revision="<commit or tag>")
    w = Weights.resolve("/path/to/exported/folder")        # tools/export_weights.py output, no download

Weight layout (tools/export_weights.py): planopolis.json (manifest) + one folder per component with config.json and
model.safetensors. The public TRELLIS decoders it needs ("external" in the manifest) are downloaded from Microsoft's
repos at the pinned revision; configs refer to them as "@ss_decoder", "@shape_decoder", "@slat_normalization".
"""
import json
import os
from copy import deepcopy
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import torch

DEFAULT_REPO = os.environ.get("PLANOPOLIS_WEIGHTS", "sangohkim/Planopolis")
MANIFEST = "planopolis.json"
FORMAT = 1
COMPONENTS = ("ss_flow", "voxel_semantic", "slat_flow", "face_semantic")


def _resolve_refs(obj, refs: Dict[str, str]):
    if isinstance(obj, dict):
        return {k: _resolve_refs(v, refs) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_resolve_refs(v, refs) for v in obj]
    if isinstance(obj, str) and obj.startswith("@"):
        if obj[1:] not in refs:
            raise KeyError(f"unknown weight reference {obj}")
        return refs[obj[1:]]
    return obj


@dataclass
class Weights:
    root: str  # folder with planopolis.json
    manifest: dict
    external: Dict[str, str]  # name -> local path (without extension for model files)
    source: str  # repo id[@revision] or folder

    # ---- resolving ----------------------------------------------------------------------------------
    @classmethod
    def resolve(cls, weights: Optional[str] = None, revision: Optional[str] = None, cache_dir: Optional[str] = None,
                local_files_only: bool = False, log=print) -> "Weights":
        """weights: a local folder with planopolis.json, or a Hugging Face model repo id (default DEFAULT_REPO, revision
        default: the latest, "main")."""
        weights = weights or DEFAULT_REPO
        if os.path.isdir(weights):
            root, source = os.path.abspath(weights), os.path.abspath(weights)
        else:
            from huggingface_hub import snapshot_download

            log(f"weights: {weights}@{revision or 'main'} (Hugging Face)")
            root = snapshot_download(repo_id=weights, revision=revision, cache_dir=cache_dir, local_files_only=local_files_only,
                                     ignore_patterns=["video/*"])  # the video model: planopolis_video, only when used
            source = f"{weights}@{revision or 'main'}"
        path = os.path.join(root, MANIFEST)
        if not os.path.exists(path):
            raise FileNotFoundError(f"{path} not found: not a Planopolis weight folder")
        manifest = json.load(open(path))
        if manifest.get("format") != FORMAT:
            raise ValueError(f"weight format {manifest.get('format')} (this code reads format {FORMAT}); update the code")
        missing = [c for c in COMPONENTS if c not in manifest["components"]]
        if missing:
            raise ValueError(f"{path}: missing components {missing}")
        external = {}
        for name, e in manifest["external"].items():
            if e.get("group", "scene") != "scene":  # e.g. the NVIDIA video base models: planopolis_video fetches them
                continue
            external[name] = cls._fetch_external(e, cache_dir, local_files_only)
        return cls(root, manifest, external, source)

    @staticmethod
    def _fetch_external(e: dict, cache_dir: Optional[str], local_files_only: bool) -> str:
        local_root = os.environ.get("PLANOPOLIS_TRELLIS_DIR")  # optional local mirror: <dir>/<repo name>/<path>
        if local_root:
            base = os.path.join(local_root, e["repo"].split("/")[-1], e["path"])
            if all(os.path.exists(base + suf) for suf in e["files"]):
                return base
        from huggingface_hub import hf_hub_download

        base = None
        for suf in e["files"]:
            p = hf_hub_download(e["repo"], e["path"] + suf, revision=e.get("revision"), cache_dir=cache_dir, local_files_only=local_files_only)
            base = p[: len(p) - len(suf)] if suf else p
        return base

    # ---- accessors ------------------------------------------------------------------------------------
    @property
    def spec(self):
        from .utils.layout_ss_utils import LayoutSpec

        return LayoutSpec.from_dict(self.manifest["spec"])

    @property
    def defaults(self) -> dict:
        return dict(self.manifest.get("defaults", {}))

    def config(self, name: str) -> dict:
        d = os.path.join(self.root, self.manifest["components"][name]["dir"])
        return _resolve_refs(json.load(open(os.path.join(d, "config.json"))), self.external)

    def state_dict(self, name: str) -> dict:
        from safetensors.torch import load_file

        return load_file(os.path.join(self.root, self.manifest["components"][name]["dir"], "model.safetensors"))

    def describe(self) -> dict:
        return {"source": self.source, "version": self.manifest.get("version"), "created": self.manifest.get("created"),
                "components": {k: v.get("source") for k, v in self.manifest["components"].items()},
                "external": {k: f"{v['repo']}@{v.get('revision')}:{v['path']}" for k, v in self.manifest["external"].items()
                             if v.get("group", "scene") == "scene"}}

    # ---- models ---------------------------------------------------------------------------------------
    def ss_flow(self, device="cuda"):
        """Stage 1: layout-conditioned sparse-structure flow (EMA weights)."""
        from .models.layout_sparse_structure_flow import build_layout_ss_flow_model

        cfg = self.config("ss_flow")
        model = build_layout_ss_flow_model(cfg["models"]["denoiser"])
        model.load_state_dict(self.state_dict("ss_flow"), strict=True)
        return model.to(device).eval()

    def ss_decoder(self, device="cuda"):
        """TRELLIS sparse-structure decoder (SS latent -> 64^3 occupancy logits)."""
        from .utils.inference_ops import load_ss_decoder

        return load_ss_decoder(self.config("ss_flow")["trainer"]["args"]["eval"]["ss_dec"], device)

    def voxel_semantic(self, device="cuda", seed: int = 0, n_draws: int = 1):
        """Voxel semantic head (P2), as utils.ss_semantic_infer.SegHeadPredictor."""
        from .models.ss_semantic import SemanticFeatures, build_head
        from .utils.layout_ss_utils import layout_channels
        from .utils.ss_semantic_infer import SegHeadPredictor
        from .utils.ss_semantic_utils import HeadLabels

        cfg = self.config("voxel_semantic")
        p = SegHeadPredictor.__new__(SegHeadPredictor)  # SegHeadPredictor.__init__ reads a run dir; same build from the export
        p.run_dir, p.step, p.ckpt = "voxel_semantic", self.manifest["components"]["voxel_semantic"].get("source", {}).get("step"), "voxel_semantic"
        p.device = torch.device(device)
        p.seed, p.n_draws = int(seed), int(n_draws)
        p.spec = self.spec
        p.layout_mode = cfg["dataset"]["args"].get("layout_mode") or "onehot"
        p.e12_spec = cfg["frozen"]["e12"]
        p.ss_dec = cfg["frozen"]["ss_dec"]
        p.labels = HeadLabels(p.spec, cfg["dataset"]["args"].get("label_merge"))
        p.frozen = SemanticFeatures({**cfg["frozen"], "extractors": cfg["features"]}, p.device)
        p.head = build_head(cfg["models"]["head"], p.frozen.info(), p.labels.C, 8, layout_channels(p.layout_mode, p.spec)).to(p.device)
        p.head.load_state_dict(self.state_dict("voxel_semantic"), strict=True)
        p.head.eval()
        return p

    def slat_flow(self, device="cuda"):
        """Stage 2: shape SLAT flow conditioned on the voxel semantics (EMA weights)."""
        from .models.layout_slat_flow import build_layout_slat_flow_model

        cfg = self.config("slat_flow")
        model = build_layout_slat_flow_model(cfg["models"]["denoiser"], cfg["condition"])
        model.load_state_dict(self.state_dict("slat_flow"))
        return model.to(device).eval()

    def shape_decoder(self, resolution: int = 512, device="cuda", subdiv_thresh=None, intersect_thresh=None):
        """TRELLIS.2 shape decoder (SLAT -> mesh) with the inference thresholds."""
        from .utils.layout_slat_utils import load_shape_decoder

        return load_shape_decoder(self.config("slat_flow")["trainer"]["args"]["eval"]["shape_dec"], resolution, device=device,
                                  subdiv_thresh=subdiv_thresh, intersect_thresh=intersect_thresh)

    def slat_normalization(self):
        from .utils.layout_slat_utils import load_slat_normalization

        return load_slat_normalization(self.config("slat_flow")["dataset"]["args"].get("normalization"))

    def face_semantic(self, device="cuda"):
        """Face semantic decoder, as utils.mesh_seg.MeshSegModel."""
        from .utils.mesh_seg import MeshSegModel, QuerySegmenter

        cfg = self.config("face_semantic")
        m = MeshSegModel.__new__(MeshSegModel)  # MeshSegModel.__init__ reads a training checkpoint; same build from the export
        m.ckpt, m.step = "face_semantic", int(cfg.get("step", -1))
        m.class_names = list(cfg["class_names"])
        if cfg.get("class_colors") is not None:
            m.class_colors = np.asarray(cfg["class_colors"], np.uint8)
        else:
            m.class_colors = np.random.default_rng(1337).integers(40, 230, size=(len(m.class_names), 3), dtype=np.uint8)
        mcfg = deepcopy(cfg["model_config"])
        m.model = QuerySegmenter(**mcfg)
        m.model.load_state_dict(self.state_dict("face_semantic"), strict=True)
        m.model.to(device).eval().requires_grad_(False)
        m.device = torch.device(device)
        m.best_metric = cfg.get("best_metric")
        m.model_config = mcfg
        a = m.model.adapter
        m.source_names = list(a.source_names) if a is not None else list(m.class_names)
        assert m.source_names[0] == "empty", f"class 0 must be empty: {m.source_names}"
        return m
