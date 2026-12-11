"""
The video part of a Planopolis release (planopolis.json -> components.video, externals of group "video").

    w = VideoWeights.resolve()                     # latest release from the default Hugging Face repo
    w = VideoWeights.resolve("/path/to/folder")    # an exported folder (tools/export_video_weights.py)

The release holds only our fine-tuned part (LoRA + the two control branches, video/model.safetensors). The NVIDIA
base models are downloaded from their Hugging Face repos at the pinned revisions in planopolis.json. They are gated:
accept their license on Hugging Face and log in (`hf auth login`) once.
"""
import json
import os
from dataclasses import dataclass
from typing import Dict, Optional

DEFAULT_REPO = os.environ.get("PLANOPOLIS_WEIGHTS", "sangohkim/Planopolis")
MANIFEST = "planopolis.json"


def fetch_external(e: dict, cache_dir: Optional[str] = None, local_files_only: bool = False) -> str:
    """One pinned external file (-> its path) or a whole repo snapshot (e["snapshot"], -> its folder)."""
    if e.get("snapshot"):
        from huggingface_hub import snapshot_download

        return snapshot_download(e["repo"], revision=e.get("revision"), cache_dir=cache_dir, local_files_only=local_files_only)
    from huggingface_hub import hf_hub_download

    base = None
    for suf in e.get("files", [""]):
        p = hf_hub_download(e["repo"], e["path"] + suf, revision=e.get("revision"), cache_dir=cache_dir, local_files_only=local_files_only)
        base = p[: len(p) - len(suf)] if suf else p
    return base


@dataclass
class VideoWeights:
    root: str
    manifest: dict
    source: str
    cache_dir: Optional[str] = None
    local_files_only: bool = False

    @classmethod
    def resolve(cls, weights: Optional[str] = None, revision: Optional[str] = None, cache_dir: Optional[str] = None,
                local_files_only: bool = False) -> "VideoWeights":
        weights = weights or DEFAULT_REPO
        if os.path.isdir(weights):
            root = source = os.path.abspath(weights)
        else:
            from huggingface_hub import snapshot_download

            root = snapshot_download(repo_id=weights, revision=revision, cache_dir=cache_dir, local_files_only=local_files_only,
                                     allow_patterns=[MANIFEST, "video/*"])
            source = f"{weights}@{revision or 'main'}"
        manifest = json.load(open(os.path.join(root, MANIFEST)))
        if "video" not in manifest.get("components", {}):
            raise ValueError(f"{source}: this release has no video model")
        return cls(root, manifest, source, cache_dir, local_files_only)

    @property
    def dir(self) -> str:
        return os.path.join(self.root, self.manifest["components"]["video"]["dir"])

    @property
    def config(self) -> dict:
        return json.load(open(os.path.join(self.dir, "config.json")))

    @property
    def state_path(self) -> str:
        return os.path.join(self.dir, "model.safetensors")

    def external(self) -> Dict[str, str]:
        """name -> local path of the NVIDIA base models (downloaded on first use)."""
        out = {}
        for name, e in self.manifest["external"].items():
            if e.get("group") == "video":
                out[name] = fetch_external(e, self.cache_dir, self.local_files_only)
        return out

    def describe(self) -> dict:
        v = self.manifest["components"]["video"]
        return {"source": self.source, "version": self.manifest.get("version"), "video": v.get("source"),
                "external": {k: f"{e['repo']}@{e.get('revision')}" + (f":{e['path']}" if "path" in e else "")
                             for k, e in self.manifest["external"].items() if e.get("group") == "video"}}
