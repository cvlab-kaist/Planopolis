"""
P2 (uwm/docs/experiments/P2_semantic_head.md): voxel targets, losses and metrics of the semantic head on the frozen
E1-2 SS flow. Model-agnostic: nothing here knows which features or head produced the logits.

Classes: head logit c = unified label id c + 1 (ids 1..n_labels-1; id 0 = empty is never a target). The 6-class
collapse used for the texture stage and the metrics is one table (CLASS_GROUPS6), so it can change without
retraining an 18-class head.

Merged head classes (HeadLabels, dataset.args.label_merge {"<kept class>": ["<merged class>", ...]}): the head predicts
the kept unified classes only (in unified order); the soft targets of the merged classes are added to their kept class
(q @ matrix), and unified ids map to head classes through to_head. The store, its spec and every other model keep the
unified label set; inference expands the head's probabilities back to the unified columns (HeadLabels.expand). The
functions below that take `labels` accept a LayoutSpec (= the unmerged head) or a HeadLabels.

Per-voxel target table of a box (identity orientation, rows = GT voxels then shell voxels):
    pos   [M]     int64 linear index x * R^2 + y * R + z of the voxel in the R^3 grid
    q     [M, C]  float32 soft target (area share of each class among the voxel's labelled mesh faces; shell rows copy
                  the nearest GT voxel's row)
    m     [M]     float32 mask weight m_v (1 GT, shell_weight shell, 0 unlabelled)
    flags [M]     uint8, FLAG_* bits
D4 moves the positions only (orient_table builds a dense index volume, transforms it and reads the new positions);
the per-voxel attributes are properties of the voxel and stay as they are.
"""

import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .layout_ss_utils import LayoutSpec, column_states, coords_to_dense, d4_transform_np

FLAG_GT = 1  # a GT voxel (ss_occ); else a shell voxel
FLAG_BELOW = 2  # below the surface by the column rule (column_states: inside & z < k_top, or above-box column)
FLAG_BELOW_TOK = 4  # below the surface by the probe's token rule (layout unknown share of the voxel's token > 0.5)
FLAG_LABELLED = 8  # has a target (area entries or a fallback vox_label; shell: its source GT voxel has one)
FLAG_MIXED = 16  # more than one class in q (max share < MIXED_MAX)
MIXED_MAX = 0.999

# 6-class collapse (texture survey 2026-10-29), by unified id. Ids 6-9 and 10 / 18 are the doc's proposed default.
CLASS_GROUPS6: Dict[str, Tuple[int, ...]] = {
    "building": (3,),
    "road": (1, 6, 7, 8, 9),
    "ground": (2,),
    "vegetation": (4,),
    "water": (5,),
    "thin_structure": (10, 11, 12, 13, 14, 15, 16, 17, 18),
}
MAJOR4 = ("building", "ground", "road", "vegetation")  # the probe's 4-class mIoU
GROUP6_COLORS = {
    "building": (200, 70, 60),
    "road": (90, 90, 95),
    "ground": (170, 140, 90),
    "vegetation": (70, 160, 70),
    "water": (60, 120, 210),
    "thin_structure": (240, 200, 40),
}


class HeadLabels:
    """
    The head's classes: the map classes of the spec (unified ids 1..U, U = n_labels - 1) with optional merges
    {"<kept class>": ["<merged class>", ...]} (names). Without merges it is the plain U-class head.
        names [C], unified_ids [C] (unified id of each head class), colors [C, 3] uint8
        to_head [n_labels] int64: unified id -> head class (-1 for empty)
        matrix [U, C] float32 0/1: unified class column -> head class column (q @ matrix merges soft targets)
    """

    def __init__(self, spec: LayoutSpec, merge: Optional[Dict[str, Sequence[str]]] = None):
        unified = list(spec.label_names[1:])
        U = len(unified)
        merge = {k: list(v) for k, v in (merge or {}).items() if v}
        kept_of = {n: n for n in unified}
        for keep, srcs in merge.items():
            assert keep in unified, f"label_merge: unknown class {keep!r} (classes: {unified})"
            for s in srcs:
                assert s in unified, f"label_merge: unknown class {s!r} (classes: {unified})"
                assert s != keep and kept_of[s] == s, f"label_merge: {s!r} merged twice or into itself"
                kept_of[s] = keep
        assert all(kept_of[k] == k for k in merge), f"label_merge: a kept class is itself merged away: {merge}"
        self.spec = spec
        self.merge = merge
        self.names = [n for n in unified if kept_of[n] == n]
        self.unified_ids = np.array([unified.index(n) + 1 for n in self.names], np.int64)
        self.colors = np.asarray(spec.label_colors, np.uint8)[self.unified_ids]
        self.to_head = np.full(spec.n_labels, -1, np.int64)
        for u, n in enumerate(unified):
            self.to_head[u + 1] = self.names.index(kept_of[n])
        self.matrix = np.zeros((U, len(self.names)), np.float32)
        self.matrix[np.arange(U), self.to_head[1:]] = 1.0
        self.n_unified = U

    @property
    def C(self) -> int:
        return len(self.names)

    @property
    def is_identity(self) -> bool:
        return self.C == self.n_unified

    def __repr__(self):
        return f"HeadLabels({self.C} classes" + (f", merge {self.merge})" if self.merge else ")")

    def merge_q(self, q: np.ndarray) -> np.ndarray:
        """Unified soft targets [..., U] -> head targets [..., C] (merged classes added to their kept class)."""
        return q if self.is_identity else (q @ self.matrix).astype(q.dtype)

    def to_head_ids(self, ids: torch.Tensor) -> torch.Tensor:
        """Unified ids (any shape, long) -> head classes (-1 for empty)."""
        return torch.as_tensor(self.to_head, device=ids.device)[ids.long()]

    def expand(self, p: torch.Tensor, dim: int = 1) -> torch.Tensor:
        """Head probabilities with C classes along dim -> U unified columns (merged-away classes 0)."""
        if self.is_identity:
            return p
        shape = list(p.shape)
        shape[dim] = self.n_unified
        out = p.new_zeros(shape)
        out.index_copy_(dim, torch.as_tensor(self.unified_ids - 1, device=p.device), p)
        return out


def head_labels(labels) -> HeadLabels:
    """A HeadLabels as is; a LayoutSpec -> its unmerged head."""
    return labels if isinstance(labels, HeadLabels) else HeadLabels(labels)


def n_classes(labels) -> int:
    """Head logits: every map class except empty (minus the merged ones)."""
    return head_labels(labels).C


def class_names(labels) -> List[str]:
    return list(head_labels(labels).names)


# the same 6 groups by class name, so any label set gets them (mix3_v2 label set B: infrastructure = v1 ids 6-9 ->
# road; vehicle / pole / barrier / other -> thin_structure). groups6_for(v1 names) == CLASS_GROUPS6.
GROUP6_OF_NAME = {
    "building": "building",
    "road": "road",
    "bridge": "road",
    "elevated_road": "road",
    "railway": "road",
    "tunnel_subway": "road",
    "infrastructure": "road",
    "ground": "ground",
    "vegetation": "vegetation",
    "water": "water",
}  # every other class: thin_structure


def groups6_for(unified_names: Sequence[str]) -> Dict[str, Tuple[int, ...]]:
    """CLASS_GROUPS6 for a label set given its unified class names (ids 1..U in order)."""
    out = {g: [] for g in CLASS_GROUPS6}
    for i, n in enumerate(unified_names, 1):
        out[GROUP6_OF_NAME.get(n, "thin_structure")].append(i)
    return {g: tuple(v) for g, v in out.items()}


def group_matrix(labels, groups: Optional[Dict[str, Sequence[int]]] = None) -> np.ndarray:
    """
    [C, G] 0/1, head class c -> its group; groups are given by unified id and every unified class must be in exactly
    one group (a merged head class takes the group of its kept class). None = the 6 groups by class name.
    """
    hl = head_labels(labels)
    if groups is None:
        groups = groups6_for(hl.spec.label_names[1:])
    U = hl.n_unified
    M = np.zeros((U, len(groups)), np.int64)
    for g, ids in enumerate(groups.values()):
        for i in ids:
            assert 1 <= i <= U, f"group id {i} outside 1..{U}"
            M[i - 1, g] = 1
    assert (M.sum(1) == 1).all(), f"classes not in exactly one group: {np.nonzero(M.sum(1) != 1)[0] + 1}"
    return M[hl.unified_ids - 1]


# ---------------------------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------------------------


def load_voxel_targets(box_dir: str, spec: LayoutSpec) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    GT voxels and their soft targets from ss_occ.npz + cls_unified.npz (rows aligned with ss_occ coords):
    coords [N, 3] int64, q [N, C] float32 (rows sum to 1 where labelled), labelled [N] bool.
    A voxel without area entries takes the one-hot vox_label (nearest cell with area) when it has one.
    """
    coords = np.load(os.path.join(box_dir, "ss_occ.npz"))["coords"].astype(np.int64)
    cu = np.load(os.path.join(box_dir, "cls_unified.npz"))
    vl = cu["vox_label"].astype(np.int64)
    ai, ac, af = cu["area_idx"].astype(np.int64), cu["area_cls"].astype(np.int64), cu["area_frac"].astype(np.float64)
    N = len(coords)
    assert len(vl) == N, f"{box_dir}: vox_label {len(vl)} rows vs ss_occ {N}"
    assert len(ai) == 0 or (ai.max() < N and ac.max() < spec.n_labels), box_dir
    q = np.zeros((N, spec.n_labels), np.float64)
    np.add.at(q, (ai, ac), af)
    q[:, 0] = 0.0  # empty is never a target
    has = q.sum(1) > 0
    fb = ~has & (vl > 0)
    q[fb, vl[fb]] = 1.0
    labelled = has | fb
    q = q[:, 1:]
    q[labelled] /= q[labelled].sum(1, keepdims=True)
    return coords, q.astype(np.float32), labelled


def below_volumes(col_cls: np.ndarray, col_h: np.ndarray, counts: np.ndarray, spec: LayoutSpec) -> Tuple[np.ndarray, np.ndarray]:
    """
    Dense [R, R, R] below-surface masks in the box's own orientation:
        column rule: column_states (inside & z < k_top, or the whole of an above-box column), as the SS metrics;
        token rule:  the voxel's latent cell has a layout unknown share > 0.5 (the probe's rule).
    """
    R = spec.ss_res
    inside, above, _, k_top = column_states(torch.from_numpy(col_cls.astype(np.int64)), torch.from_numpy(col_h), spec)
    z = torch.arange(R).view(1, 1, -1)
    below = ((z < k_top[..., None]) & inside[..., None]) | above[..., None]
    unk = counts[spec.unknown_label].astype(np.float64) / spec.cell_count > 0.5  # [r, r, r]
    p = spec.pool
    below_tok = unk.repeat(p, 0).repeat(p, 1).repeat(p, 2)
    return below.numpy(), below_tok


def voxel_table(
    coords: np.ndarray,
    q: np.ndarray,
    labelled: np.ndarray,
    below: np.ndarray,
    below_tok: np.ndarray,
    res: int,
    shell_radius: int = 1,
    shell_weight: float = 0.3,
) -> Dict[str, np.ndarray]:
    """
    Target table (module docstring) of the GT voxels plus the shell dilate(GT, shell_radius) \\ GT (26-neighbourhood
    per step, as the SS metrics' _dilate); a shell voxel copies q from its nearest GT voxel (Euclidean, EDT indices)
    and has weight shell_weight (0 when that GT voxel is unlabelled).
    """
    from scipy import ndimage

    gt = coords_to_dense(coords, res)
    N = len(coords)
    pos = [coords[:, 0] * res * res + coords[:, 1] * res + coords[:, 2]]
    rows_q, rows_lab, rows_gt = [q], [labelled], [np.ones(N, bool)]
    if shell_radius > 0 and N > 0:
        k = 2 * shell_radius + 1
        shell = ndimage.binary_dilation(gt, structure=np.ones((k, k, k), bool)) & ~gt
        _, nearest = ndimage.distance_transform_edt(~gt, return_indices=True)
        row_of = np.full((res, res, res), -1, np.int64)
        row_of[coords[:, 0], coords[:, 1], coords[:, 2]] = np.arange(N)
        sx, sy, sz = np.nonzero(shell)
        src = row_of[nearest[0, sx, sy, sz], nearest[1, sx, sy, sz], nearest[2, sx, sy, sz]]
        assert (src >= 0).all()
        pos.append(sx * res * res + sy * res + sz)
        rows_q.append(q[src])
        rows_lab.append(labelled[src])
        rows_gt.append(np.zeros(len(src), bool))
    pos = np.concatenate(pos)
    q = np.concatenate(rows_q)
    lab = np.concatenate(rows_lab)
    is_gt = np.concatenate(rows_gt)
    m = np.where(lab, np.where(is_gt, 1.0, shell_weight), 0.0).astype(np.float32)
    flags = (
        is_gt * FLAG_GT
        + below.reshape(-1)[pos] * FLAG_BELOW
        + below_tok.reshape(-1)[pos] * FLAG_BELOW_TOK
        + lab * FLAG_LABELLED
        + (lab & (q.max(1) < MIXED_MAX)) * FLAG_MIXED
    ).astype(np.uint8)
    return {"pos": pos.astype(np.int64), "q": q.astype(np.float32), "m": m, "flags": flags}


def orient_table(table: Dict[str, np.ndarray], k: int, res: int) -> Dict[str, np.ndarray]:
    """The table under D4 element k: a dense row-index volume is transformed (d4_transform_np), positions read back."""
    if k == 0:
        return table
    vol = np.full(res**3, -1, np.int64)
    vol[table["pos"]] = np.arange(len(table["pos"]))
    vol = d4_transform_np(vol.reshape(res, res, res), k).reshape(-1)
    pos = np.flatnonzero(vol >= 0)
    rows = vol[pos]
    return {"pos": pos, **{key: v[rows] for key, v in table.items() if key != "pos"}}


def table_to_dense(pos: np.ndarray, values: np.ndarray, res: int, fill=0) -> np.ndarray:
    """Scatter per-row values into a dense [R, R, R] (or [R, R, R, ...]) array."""
    out = np.full((res**3,) + values.shape[1:], fill, dtype=values.dtype)
    out[pos] = values
    return out.reshape((res, res, res) + values.shape[1:])


def nearest_fill_2d(cls: np.ndarray, empty: int = 0) -> np.ndarray:
    """[R, R] labels with the empty entries replaced by the nearest non-empty one (unchanged if all are empty)."""
    from scipy import ndimage

    miss = cls == empty
    if not miss.any() or miss.all():
        return cls
    _, (ix, iy) = ndimage.distance_transform_edt(miss, return_indices=True)
    return cls[ix, iy]


# ---------------------------------------------------------------------------------------------
# Losses
# ---------------------------------------------------------------------------------------------


def class_weights(freq: Sequence[float], c: float = 1.02, max_weight: float = 50.0) -> torch.Tensor:
    """w_c = min(1 / ln(c + f_c), max_weight), f_c = share of class c among the training GT voxels (argmax q)."""
    f = torch.as_tensor(freq, dtype=torch.float64)
    return torch.clamp(1.0 / torch.log(c + f), max=max_weight).float()


def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
    p = len(gt_sorted)
    gts = gt_sorted.sum()
    inter = gts - gt_sorted.float().cumsum(0)
    union = gts + (1 - gt_sorted).float().cumsum(0)
    jac = 1.0 - inter / union
    if p > 1:
        jac[1:p] = jac[1:p] - jac[0:-1]
    return jac


def lovasz_softmax(probs: torch.Tensor, labels: torch.Tensor, classes: str = "present") -> torch.Tensor:
    """Lovasz-softmax (Berman et al. 2018) over a flat set of voxels: probs [P, C], labels [P] long."""
    if probs.numel() == 0:
        return probs.sum() * 0.0
    C = probs.shape[1]
    losses = []
    for c in range(C):
        fg = (labels == c).float()
        if classes == "present" and fg.sum() == 0:
            continue
        err = (fg - probs[:, c]).abs()
        err_sorted, perm = torch.sort(err, 0, descending=True)
        losses.append(torch.dot(err_sorted, _lovasz_grad(fg[perm])))
    if not losses:
        return probs.sum() * 0.0
    return torch.stack(losses).mean()


def semantic_loss(
    logits: torch.Tensor,
    q: torch.Tensor,
    m: torch.Tensor,
    flags: torch.Tensor,
    weights: Optional[torch.Tensor],
    targets: str = "soft",
    lovasz_weight: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """
    L = L_soft + lovasz_weight * L_Lovasz on the table rows (logits [M, C] fp32, q [M, C], m [M], flags [M]):
        L_soft = sum_v m_v w_v CE(q_v, p_v) / sum_v m_v,  w_v = weights[argmax q_v]
        L_Lovasz on the labelled GT rows, y = argmax q.
    targets "hard" replaces q by its one-hot argmax (the hard-target ablation).
    """
    y = q.argmax(1)
    if targets == "hard":
        q = F.one_hot(y, q.shape[1]).to(q.dtype)
    elif targets != "soft":
        raise ValueError(f"targets must be soft | hard, got {targets}")
    logp = F.log_softmax(logits, 1)
    ce = -(q * logp).sum(1)
    w = m if weights is None else m * weights[y]
    soft = (w * ce).sum() / m.sum().clamp(min=1e-6)
    gt = ((flags & FLAG_GT) > 0) & ((flags & FLAG_LABELLED) > 0)
    lov = lovasz_softmax(logp[gt].exp(), y[gt]) if lovasz_weight > 0 else soft * 0.0
    return {"loss": soft + lovasz_weight * lov, "soft_ce": soft, "lovasz": lov}


# ---------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------


def confusion(pred: torch.Tensor, target: torch.Tensor, C: int) -> torch.Tensor:
    """[C, C] int64 counts, rows = target, cols = prediction."""
    return torch.bincount(target.long() * C + pred.long(), minlength=C * C).view(C, C)


def iou_from_confusion(cm: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    cm = np.asarray(cm, np.float64)
    tp = np.diag(cm)
    gt = cm.sum(1)
    union = gt + cm.sum(0) - tp
    return np.where(union > 0, tp / np.maximum(union, 1), np.nan), gt


def confusion_summary(cm: np.ndarray, labels, min_count: int = 50, per_class: bool = False) -> Dict[str, float]:
    """
    miou: mean IoU over the classes with >= min_count target entries (the probe's rule); miou6 / miou4: the same on
    the 6-class collapse / over the 4 major classes of the C-class confusion (the probe's 4-class mIoU); acc.
    labels: LayoutSpec or HeadLabels (the head's classes).
    """
    cm = np.asarray(cm, np.float64)
    n = cm.sum()
    out = {"n": float(n)}
    if n == 0:
        return out
    iou, gt = iou_from_confusion(cm)
    present = gt >= min_count
    names = class_names(labels)
    out["acc"] = float(np.trace(cm) / n)
    out["miou"] = float(np.nanmean(iou[present])) if present.any() else float("nan")
    major = [names.index(c) for c in MAJOR4 if c in names]
    m4 = [iou[i] for i in major if gt[i] >= min_count]
    out["miou4"] = float(np.mean(m4)) if m4 else float("nan")
    G = group_matrix(labels)
    cm6 = G.T @ cm @ G
    iou6, gt6 = iou_from_confusion(cm6)
    out["miou6"] = float(np.nanmean(iou6[gt6 >= min_count])) if (gt6 >= min_count).any() else float("nan")
    out["n_classes"] = float(present.sum())
    if per_class:
        for i, name in enumerate(names):
            if gt[i] > 0:
                out[f"iou/{name}"] = float(iou[i])
        for g, name in enumerate(CLASS_GROUPS6):
            if gt6[g] > 0:
                out[f"iou6/{name}"] = float(iou6[g])
    return out


class SemanticCounts:
    """
    Additive statistics of a set of boxes, kept per report group (all + one per dataset tag): confusion matrices by
    "<view>/<region>" (e.g. vox/below, tok/below, b0/below, top/agree) and sums for the soft scores. Merge across ranks
    with merge(); summarize() gives the flat metric dict per group. labels: LayoutSpec or HeadLabels (the head's classes).
    """

    def __init__(self, labels, group_prefix: str = "dataset:"):
        self.labels = head_labels(labels)
        self.C = self.labels.C
        self.group_prefix = group_prefix
        self.cm: Dict[str, Dict[str, np.ndarray]] = {}
        self.sums: Dict[str, Dict[str, float]] = {}

    def groups_of(self, tags: Sequence[str]) -> List[str]:
        return ["all"] + [t for t in tags if t.startswith(self.group_prefix)]

    def add_cm(self, tags: Sequence[str], key: str, cm: np.ndarray):
        for g in self.groups_of(tags):
            d = self.cm.setdefault(g, {})
            d[key] = d.get(key, 0) + np.asarray(cm, np.int64)

    def add_sum(self, tags: Sequence[str], key: str, value: float):
        for g in self.groups_of(tags):
            d = self.sums.setdefault(g, {})
            d[key] = d.get(key, 0.0) + float(value)

    def merge(self, other: "SemanticCounts"):
        for g, d in other.cm.items():
            for k, v in d.items():
                self.cm.setdefault(g, {})[k] = self.cm.get(g, {}).get(k, 0) + v
        for g, d in other.sums.items():
            for k, v in d.items():
                self.sums.setdefault(g, {})[k] = self.sums.get(g, {}).get(k, 0.0) + v
        return self

    def state(self):
        return {"cm": self.cm, "sums": self.sums}

    @classmethod
    def from_states(cls, labels, states):
        out = cls(labels)
        for s in states:
            if s is None:
                continue
            o = cls(labels)
            o.cm, o.sums = s["cm"], s["sums"]
            out.merge(o)
        return out

    def summarize(self, min_count: int = 50, per_class: bool = False) -> Dict[str, Dict[str, float]]:
        res = {}
        for g in sorted(self.cm, key=lambda s: (s != "all", s)):
            r = {}
            for key, cm in self.cm[g].items():
                for k, v in confusion_summary(cm, self.labels, min_count, per_class).items():
                    r[f"{key}/{k}"] = v
            s = self.sums.get(g, {})
            for key in [k for k in s if k.endswith("/sum")]:
                base = key[: -len("/sum")]
                r[base] = s[key] / max(s.get(base + "/n", 0.0), 1e-12)
            res[g] = r
        return res


def table_metrics(
    counts: SemanticCounts,
    tags: Sequence[str],
    probs: torch.Tensor,
    q: torch.Tensor,
    flags: torch.Tensor,
    pos: torch.Tensor,
    spec: LayoutSpec,
    view: str = "vox",
    b0_pred: Optional[torch.Tensor] = None,
    token_view: bool = True,
    select: Optional[torch.Tensor] = None,
):
    """
    Add one box: probs [M, C] at the table rows (pos [M], flags [M], q [M, C]). Scores the labelled GT rows (or the
    labelled rows in `select`, e.g. the generated voxels that have a GT / shell pseudo-label):
        <view>/{all, below, above, below_tok}   voxel confusions (below = column rule)
        tok/{all, below}                         probe-comparable token readout: mean probs and mean q over the labelled
                                                 GT voxels of each latent cell, argmax; below = token rule
        b0/{all, below}                          b0_pred [M] (layout pushed down), when given
        <view>_soft/{kl_mixed, brier_mixed}      on mixed voxels
    """
    C = counts.C
    lab = (flags & FLAG_LABELLED) > 0
    sel = (((flags & FLAG_GT) > 0) if select is None else select) & lab
    if not sel.any():
        return
    p, t, fl, ps = probs[sel].float(), q[sel].float(), flags[sel], pos[sel]
    y, yhat = t.argmax(1), p.argmax(1)
    below = (fl & FLAG_BELOW) > 0
    regions = {"all": None, "below": below, "above": ~below, "below_tok": (fl & FLAG_BELOW_TOK) > 0}
    for r, m in regions.items():
        cm = confusion(yhat if m is None else yhat[m], y if m is None else y[m], C)
        counts.add_cm(tags, f"{view}/{r}", cm.cpu().numpy())
    if b0_pred is not None:
        b = b0_pred[sel]
        counts.add_cm(tags, "b0/all", confusion(b, y, C).cpu().numpy())
        counts.add_cm(tags, "b0/below", confusion(b[below], y[below], C).cpu().numpy())
    if token_view:
        R, pool = spec.ss_res, spec.pool
        x, yy, z = ps // (R * R), (ps // R) % R, ps % R
        tok = (x // pool) * spec.latent_res**2 + (yy // pool) * spec.latent_res + z // pool
        n_tok = spec.latent_res**3
        P = torch.zeros(n_tok, C, device=p.device).index_add_(0, tok, p)
        T = torch.zeros(n_tok, C, device=p.device).index_add_(0, tok, t)
        cnt = torch.bincount(tok, minlength=n_tok)
        tb = torch.zeros(n_tok, dtype=torch.long, device=p.device).index_add_(0, tok, ((fl & FLAG_BELOW_TOK) > 0).long())
        keep = cnt > 0
        ty, tp_ = T[keep].argmax(1), P[keep].argmax(1)
        tbelow = tb[keep] > 0  # every voxel of a token has the same token-rule flag
        counts.add_cm(tags, "tok/all", confusion(tp_, ty, C).cpu().numpy())
        counts.add_cm(tags, "tok/below", confusion(tp_[tbelow], ty[tbelow], C).cpu().numpy())
    mixed = (fl & FLAG_MIXED) > 0
    if mixed.any():
        pm, tm = p[mixed].clamp(min=1e-8), t[mixed]
        kl = (tm * (torch.log(tm.clamp(min=1e-8)) - torch.log(pm))).sum(1)
        brier = ((pm - tm) ** 2).sum(1)
        counts.add_sum(tags, f"{view}_soft/kl_mixed/sum", kl.sum().item())
        counts.add_sum(tags, f"{view}_soft/kl_mixed/n", float(mixed.sum()))
        counts.add_sum(tags, f"{view}_soft/brier_mixed/sum", brier.sum().item())
        counts.add_sum(tags, f"{view}_soft/brier_mixed/n", float(mixed.sum()))


def b0_rows(b0_cls: torch.Tensor, pos: torch.Tensor, res: int, labels: Optional[HeadLabels] = None) -> torch.Tensor:
    """
    B0 (layout pushed down) at the table rows: the head class of the voxel's column (b0_cls [R, R] unified ids; id - 1
    without labels, labels.to_head with them), empty -> 0.
    """
    u = b0_cls[pos // (res * res), (pos // res) % res]
    return ((u - 1) if labels is None else labels.to_head_ids(u)).clamp(min=0)


def top_labels(occ: torch.Tensor, labels: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """occ [R, R, R] bool, labels [R, R, R] long -> (label of the highest occupied voxel per column [R, R], has [R, R])."""
    R = occ.shape[-1]
    has = occ.any(-1)
    top = R - 1 - torch.argmax(occ.flip(-1).int(), -1)
    lab = torch.gather(labels, -1, top[..., None])[..., 0]
    return lab, has


def layout_agreement(counts, tags, key, occ, labels, col_cls, col_h, spec):
    """
    Top-down agreement with the layout: head label of the top occupied voxel vs col_cls (unified id -> head class,
    counts.labels.to_head) on inside columns; labels >= C (unlabelled) are skipped.
    """
    inside, _, _, _ = column_states(col_cls, col_h, spec)
    lab, has = top_labels(occ, labels)
    m = inside & has & (col_cls > 0) & (lab < counts.C)
    cm = confusion(lab[m], counts.labels.to_head_ids(col_cls[m]).clamp(min=0), counts.C)
    counts.add_cm(tags, key, cm.cpu().numpy())


# ---------------------------------------------------------------------------------------------
# Mesh faces (hand-off to the texture stage)
# ---------------------------------------------------------------------------------------------


def read_obj_triangles(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vertices [V, 3] float64 and triangles [F, 3] int64 of an OBJ, polygons fan-triangulated in file order: the face
    order of cls_unified.npz face_label (dataset_tools/make_class_vox.py read_obj).
    """
    V, Fs = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                V.append(line.split()[1:4])
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
                for j in range(1, len(idx) - 1):
                    Fs.append((idx[0], idx[j], idx[j + 1]))
    return np.array(V, np.float64).reshape(-1, 3), np.array(Fs, np.int64).reshape(-1, 3)


def face_labels_from_voxels(vertices: np.ndarray, faces: np.ndarray, labels: np.ndarray, occ: np.ndarray, voxel_m: float) -> np.ndarray:
    """
    Per-face class [F] from a dense voxel labelling (labels [R, R, R], read where occ): the voxel holding the face
    centroid, or the nearest occupied voxel when that one is empty.
    """
    from scipy import ndimage

    R = occ.shape[0]
    cen = vertices[faces].mean(1)
    ijk = np.clip(np.floor(cen / voxel_m).astype(np.int64), 0, R - 1)
    if occ.any():
        _, near = ndimage.distance_transform_edt(~occ, return_indices=True)
        ijk = np.stack([near[a][ijk[:, 0], ijk[:, 1], ijk[:, 2]] for a in range(3)], 1)
    return labels[ijk[:, 0], ijk[:, 1], ijk[:, 2]]


def face_id_maps(vertices: np.ndarray, faces: np.ndarray, extent_m: float, views, resolution: int = 256, device="cuda") -> List[torch.Tensor]:
    """Rasterized face index per pixel ([res, res] long, -1 = background) for each view of mesh_views' cameras."""
    import nvdiffrast.torch as dr

    from ..renderers.mesh_renderer import intrinsics_to_projection
    from .mesh_views import _RAST_CTX, MAX_RAST_TRIS
    from .ss_voxel_render import _cameras

    dev = torch.device(device)
    if dev not in _RAST_CTX:
        _RAST_CTX[dev] = dr.RasterizeCudaContext(device=dev)
    v = torch.as_tensor(vertices / extent_m - 0.5, dtype=torch.float32, device=dev)
    f = torch.as_tensor(faces, dtype=torch.int32, device=dev).contiguous()
    v_h = torch.cat([v, torch.ones_like(v[:, :1])], -1)
    out = []
    for _, extr, intr in _cameras(views, 2.7, 35.0, dev):
        clip = v_h @ (intrinsics_to_projection(intr, 0.1, 10.0) @ extr).T
        tid, depth = None, None
        for s0 in range(0, len(f), MAX_RAST_TRIS):
            rast, _ = dr.rasterize(_RAST_CTX[dev], clip[None].contiguous(), f[s0 : s0 + MAX_RAST_TRIS].contiguous(), (resolution, resolution))
            t = rast[0, ..., 3].long() - 1
            z = torch.where(t >= 0, rast[0, ..., 2], torch.full_like(rast[0, ..., 2], float("inf")))
            t = torch.where(t >= 0, t + s0, t)
            tid, depth = (t, z) if tid is None else (torch.where(z < depth, t, tid), torch.minimum(z, depth))
        out.append(tid)
    return out


def group_colors(labels, groups: Optional[Dict[str, Sequence[int]]] = None) -> np.ndarray:
    """[C + 1, 3] uint8: each logit class in its 6-class palette colour, gray for 'no label' (the texture-stage palette)."""
    G = group_matrix(labels, groups)
    groups = groups if groups is not None else CLASS_GROUPS6  # same group order
    cols = np.array([GROUP6_COLORS[g] for g in groups], np.uint8)
    return np.concatenate([cols[G.argmax(1)], np.array([[150, 150, 150]], np.uint8)])


# ---------------------------------------------------------------------------------------------
# Visuals
# ---------------------------------------------------------------------------------------------


def class_palette(labels) -> np.ndarray:
    """[C + 1, 3] uint8: logit classes (a merged class in its kept class's colour), then gray for 'no label'."""
    return np.concatenate([head_labels(labels).colors, np.array([[150, 150, 150]], np.uint8)])


def label_views(occ: np.ndarray, labels: np.ndarray, y_cut: Optional[int] = None) -> Dict[str, np.ndarray]:
    """
    occ [R, R, R] bool, labels [R, R, R] (class, C = no label) -> 2D label images (value -1 = nothing):
        top: label of the highest occupied voxel per column; bottom: the lowest; section: the x-z slice at y_cut
        (rows = z from the top). Top / bottom are [y, x] with north up, like the SS visual logs.
    """
    R = occ.shape[0]
    zs = np.arange(R)
    hi = np.where(occ, zs, -1).max(-1)
    lo = np.where(occ, zs, R).min(-1)
    ix, iy = np.meshgrid(np.arange(R), np.arange(R), indexing="ij")
    top = np.where(hi >= 0, labels[ix, iy, np.clip(hi, 0, R - 1)], -1)
    bot = np.where(lo < R, labels[ix, iy, np.clip(lo, 0, R - 1)], -1)
    yc = R // 2 if y_cut is None else y_cut
    sec = np.where(occ[:, yc, :], labels[:, yc, :], -1)  # [x, z]
    return {"top": top.T[::-1], "bottom": bot.T[::-1], "section": sec.T[::-1]}


def colorize_labels(img: np.ndarray, palette: np.ndarray, bg=(255, 255, 255)) -> np.ndarray:
    out = np.empty(img.shape + (3,), np.uint8)
    out[:] = bg
    m = img >= 0
    out[m] = palette[img[m]]
    return out
