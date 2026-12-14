"""
Voxel labels for the segmented-SS condition of stage 2 (condition.token_sources "seg") at inference time.

P2 head (load_seg_head): the generated SS latent z -> P2 semantic head -> labels on the gate, exactly as
eval_ss_semantic.py --latents gen: z re-noised with fixed eps (trainers/ss_semantic_head.fixed_eps, chunk id = its
position among the split's precomputed SS chunks, index.json order, eps seed --seed), the frozen E1-2 tokens + SS
decoder skips + layout -> head (bf16 autocast) -> softmax (mean over n_draws) -> argmax; head class c = unified id c + 1.
A head trained with merged classes (dataset.args.label_merge, ss_semantic_utils.HeadLabels) has its probabilities
expanded back to the 18 unified columns (a merged-away class gets 0, its share sits on the kept class), so every
caller sees unified ids / 18-column rows either way.

    predictor = load_seg_head("<run_dir>:<step>", device)
    labels = predictor(z, predictor.layout_input(counts), ids, gate)     # uint8 [B, 64, 64, 64], 0 off the gate

GT oracle (gt_labels_on): the store's labels (cls_unified.npz vox_label on the ss_occ voxels, unlabelled voxels -> the
nearest labelled one, as LayoutSLatShape.load_occ) moved onto any occupancy: every occupied voxel takes the label of
the nearest GT voxel (its own label where it is a GT voxel).

Soft labels (token_sources.seg.labels = "soft"; occ_perturb soft (I, Q) form, Q rows = 18 unified-class probabilities):
    predictor.soft_on(z, layout, ids, gate) -> [(I, Q)] per item: the P2 mean softmax on the gate voxels
    gt_soft_on(chunk_dir, occ, spec)        -> (I, Q): the GT area fractions (load_voxel_targets) moved onto occ
                                               the same way as gt_labels_on
"""

import json
import os
from typing import Optional, Sequence

import numpy as np
import torch

DEFAULT_SEG_HEAD = None  # release: planopolis.weights.Weights.voxel_semantic


def head_checkpoint(run_spec: str):
    """'<run_dir>[:<step>]' -> (run_dir, step, config, EMA head checkpoint); step default = best.json
    (as eval_ss_semantic.load_head_run)."""
    from ..models.ss_semantic import parse_run_spec

    run_dir, step = parse_run_spec(run_spec)
    cfg = json.load(open(os.path.join(run_dir, "config.json")))
    if step is None:
        step = json.load(open(os.path.join(run_dir, "best.json")))["step"]
    ema = cfg["trainer"]["args"]["ema_rate"][0]
    ckpt = os.path.join(run_dir, "ckpts", f"head_ema{ema}_step{int(step):07d}.pt")
    assert os.path.exists(ckpt), ckpt
    return run_dir, int(step), cfg, ckpt


class SegHeadPredictor:
    """The frozen P2 pipeline (SemanticFeatures + head) of one head run; see the module docstring."""

    def __init__(self, run_spec: str, device="cuda", seed: int = 0, n_draws: int = 1):
        from ..models.ss_semantic import SemanticFeatures, build_head
        from .layout_ss_utils import STORE_MANIFEST, layout_channels, spec_from_manifest
        from .ss_semantic_utils import HeadLabels

        self.run_dir, self.step, cfg, self.ckpt = head_checkpoint(run_spec)
        self.device = torch.device(device)
        self.seed, self.n_draws = int(seed), int(n_draws)
        self.spec = spec_from_manifest(json.load(open(os.path.join(self.run_dir, STORE_MANIFEST))))
        self.layout_mode = cfg["dataset"]["args"].get("layout_mode", "onehot")
        self.e12_spec = cfg["frozen"]["e12"]
        self.ss_dec = cfg["frozen"]["ss_dec"]
        self.labels = HeadLabels(self.spec, cfg["dataset"]["args"].get("label_merge"))
        # as eval_ss_semantic.evaluate (no E1-2 sampling here: the latents come from the caller)
        self.frozen = SemanticFeatures({**cfg["frozen"], "extractors": cfg["features"]}, self.device)
        C = self.labels.C
        self.head = build_head(cfg["models"]["head"], self.frozen.info(), C, 8, layout_channels(self.layout_mode, self.spec)).to(self.device)
        self.head.load_state_dict(torch.load(self.ckpt, map_location=self.device, weights_only=True), strict=True)
        self.head.eval()

    def describe(self) -> dict:
        out = {"run": self.run_dir, "step": self.step, "checkpoint": self.ckpt, "e12": self.e12_spec, "ss_dec": self.ss_dec,
               "eps_seed": self.seed, "n_draws": self.n_draws, "layout_mode": self.layout_mode}
        if self.labels.merge:
            out.update(head_classes=self.labels.names, label_merge=self.labels.merge)
        return out

    def layout_input(self, counts: torch.Tensor) -> torch.Tensor:
        """Layout counts [C, 16^3] (layout_ss) -> the head's layout input."""
        from .layout_ss_utils import layout_counts_to_input

        return layout_counts_to_input(counts, self.spec, self.layout_mode)

    def check_frozen(self, ss_ckpt: Optional[str] = None, ss_dec: Optional[str] = None) -> list:
        """Warnings if the SS checkpoint / decoder that made the latents differ from the head's frozen ones."""
        from ..models.ss_semantic import parse_run_spec

        out = []
        if ss_ckpt is not None and self.e12_spec:  # heads without E1-2 features (x0_layout, x0_only) have frozen.e12 = None
            run_dir, step = parse_run_spec(self.e12_spec)
            if step is None:
                step = json.load(open(os.path.join(run_dir, "best.json")))["step"]
            ss_run = os.path.dirname(os.path.dirname(ss_ckpt))
            same_run = os.path.realpath(ss_run) == os.path.realpath(run_dir)
            same_step = f"_step{int(step):07d}." in os.path.basename(ss_ckpt)
            if not (same_run and same_step):
                out.append(f"P2 head {self.run_dir} was trained on the frozen E1-2 {self.e12_spec}, the SS latents come from {ss_ckpt}")
        if ss_dec is not None and os.path.realpath(ss_dec) != os.path.realpath(self.ss_dec):
            out.append(f"P2 head's SS decoder {self.ss_dec} differs from the SS run's {ss_dec}")
        return out

    @torch.no_grad()
    def probs(self, z: torch.Tensor, layout: torch.Tensor, ids: Sequence[int]):
        """
        Mean softmax [B, U, 64^3] over the U = 18 unified classes (dense, ungated; a merged head's probabilities expanded,
        HeadLabels.expand) and the head's own decoder occupancy logit [B, 64^3].
        """
        from .inference_ops import predict_probs

        z = z.to(self.device).float()
        layout = layout.to(self.device)
        p, occ = predict_probs(self.frozen, self.head, z, layout, [int(i) for i in ids], self.seed, self.n_draws)
        return self.labels.expand(p, 1), occ

    @torch.no_grad()
    def labels_and_gate(self, z: torch.Tensor, layout: torch.Tensor, ids: Sequence[int], gate: Optional[torch.Tensor] = None):
        """(labels uint8 [B, 64^3]: unified ids 1..18 on the gate (default: the head's own gate), 0 elsewhere;
        the head's own gate dec(z) > 0 [B, 64^3] bool)."""
        p, occ_logits = self.probs(z, layout, ids)
        own = occ_logits > 0
        gate = own if gate is None else torch.as_tensor(gate, device=p.device).bool()
        return torch.where(gate, p.argmax(1) + 1, 0).to(torch.uint8), own

    @torch.no_grad()
    def soft_on(self, z: torch.Tensor, layout: torch.Tensor, ids: Sequence[int], gate: Optional[torch.Tensor] = None):
        """
        ([(I [R, R, R] int32, Q [M, C] float32)] per item: the mean softmax (n_draws) on the gate voxels (default: the
        head's own gate), rows in C order of the gate voxels; the head's own gate [B, R, R, R] bool).
        """
        p, occ_logits = self.probs(z, layout, ids)
        own = occ_logits > 0
        gate = own if gate is None else torch.as_tensor(gate, device=p.device).bool()
        out = []
        for j in range(p.shape[0]):
            c = torch.nonzero(gate[j])  # [M, 3]
            Q = p[j][:, c[:, 0], c[:, 1], c[:, 2]].T.float().cpu().numpy()
            I = np.full(tuple(gate.shape[1:]), -1, np.int32)
            cn = c.cpu().numpy()
            I[tuple(cn.T)] = np.arange(len(cn), dtype=np.int32)
            out.append((I, Q))
        return out, own

    def __call__(self, z: torch.Tensor, layout: torch.Tensor, ids: Sequence[int], gate: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Labels uint8 [B, 64^3]: unified ids 1..18 on the gate (default: the head's dec(z) > 0), 0 elsewhere."""
        return self.labels_and_gate(z, layout, ids, gate)[0]


def load_seg_head(run_spec: str = DEFAULT_SEG_HEAD, device="cuda", seed: int = 0, n_draws: int = 1) -> SegHeadPredictor:
    return SegHeadPredictor(run_spec, device, seed, n_draws)


def gt_labels_on(chunk_dir: str, occ: np.ndarray) -> np.ndarray:
    """
    Oracle labels uint8 [R, R, R] on occ from the store chunk's GT: GT labels (cls_unified.npz vox_label on the
    ss_occ voxels; unlabelled -> nearest labelled, as LayoutSLatShape.load_occ) on the GT voxels, and the nearest GT
    voxel's label on the others. 0 off occ (and everywhere if the chunk has no GT voxels).
    """
    from scipy import ndimage

    from .occ_perturb import dense, fill_unlabelled

    occ = np.asarray(occ, bool)
    c = np.load(os.path.join(chunk_dir, "ss_occ.npz"))["coords"].astype(np.int64)
    out = np.zeros(occ.shape, np.uint8)
    if len(c) == 0 or not occ.any():
        return out
    G = dense(c, occ.shape[0])
    L = np.zeros(G.shape, np.int64)
    L[tuple(c.T)] = np.load(os.path.join(chunk_dir, "cls_unified.npz"))["vox_label"].astype(np.int64)
    L = fill_unlabelled(L, G)
    _, near = ndimage.distance_transform_edt(~G, return_indices=True)
    out[occ] = L[near[0][occ], near[1][occ], near[2][occ]]
    return out


def gt_soft_on(chunk_dir: str, occ: np.ndarray, spec):
    """
    Soft oracle (I, Q) on occ: the GT voxels' area-fraction distributions (ss_semantic_utils.load_voxel_targets,
    unlabelled -> nearest labelled, occ_perturb.soft_rows) and, on the other occupied voxels, the nearest GT voxel's.
    I = -1 off occ (and everywhere if the chunk has no GT voxels).
    """
    from scipy import ndimage

    from .occ_perturb import dense, soft_rows
    from .ss_semantic_utils import load_voxel_targets

    occ = np.asarray(occ, bool)
    c, q, lab = load_voxel_targets(chunk_dir, spec)
    I = np.full(occ.shape, -1, np.int32)
    if len(c) == 0 or not occ.any():
        return I, np.zeros((0, q.shape[1] if q.ndim == 2 else spec.n_labels - 1), np.float32)
    IG, Q = soft_rows(c, q, lab, occ.shape[0])
    G = dense(c, occ.shape[0])
    _, near = ndimage.distance_transform_edt(~G, return_indices=True)
    I[occ] = IG[near[0][occ], near[1][occ], near[2][occ]]
    return I, Q
