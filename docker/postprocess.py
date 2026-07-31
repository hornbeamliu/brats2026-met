"""Post-processing cascade for BraTS 2026 Task 1 — faithful S-35 reproduction.

S-35 (avg4 LW-DSC = 0.6864) pipeline, applied per case in this exact order:

  (i)   sub2   : mm³/spacing-aware rule clean  R5_10 -> R8b10 -> R3 -> R1
  (ii)  V3     : RC boundary expansion (softmax-gated; iterations=3, allow-bg,
                 bg-rc-prob=0.10 -> BG->RC only where ensemble P[RC] > 0.10)
  (iii) brainF70: outside-brain FP suppression on RC (min-brain-frac=0.70)

The sub2 rules below are ported verbatim from scripts/postprocess_brats.py so
the container reproduces the exact voxel output of the S-35 submission. Do not
"simplify" them — connectivity (scipy default 6-connectivity), the strict `<`
threshold, and the empty-anchor edge case all matter for byte-for-byte parity.

Reads/writes with SimpleITK (same reader used to generate S-35), so spacing and
array orientation (z, y, x) match the reference exactly. Outputs are flat
`<case_id>.nii.gz` files with the input header preserved.
"""
from __future__ import annotations
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import binary_dilation, label

from rc_gap.rc_boundary_expand import expand_case, align_softmax  # V3
from rc_gap.rc_outside_brain_suppress import suppress_case         # brainF70


# Class labels (per Task 1 spec): 0=BG, 1=NETC, 2=SNFH, 3=ET, 4=RC
LABEL_BG, LABEL_NETC, LABEL_SNFH, LABEL_ET, LABEL_RC = 0, 1, 2, 3, 4

# S-35 post-processing constants. V3 here matches the run that generated the
# 179-case S-35 gold (reports/rc_gap/expand_v3.log -> dir "expandV3_iter3_bg010"):
# iterations=3, allow-bg, bg-rc-prob=0.10 WITH the 5-fold-averaged softmax gate.
# (The 260-case ablation used bg-rc-prob 0.0; that is a DIFFERENT run and is NOT
# what produced the submitted S-35. Verified: bg010+softmax reproduces the gold
# V3 output voxel-for-voxel, then brainF70(0.70) yields the S-35 gold exactly.)
V3_ITERATIONS = 3
V3_ALLOW_BG = True
V3_ALLOW_SNFH = False
V3_BG_RC_PROB = 0.10         # >0 -> BG->RC only where softmax P[RC] > 0.10
V3_SNFH_RC_PROB = 0.20
V3_SNFH_OWNER_PROB = 0.60
V3_MAX_GROWTH_FRAC = 3.0
BRAIN_FRAC_KEEP = 0.70       # brainF70: keep RC CC only if >=70% inside brain


# ---------------------------------------------------------------------------
# sub2 — ported verbatim from scripts/postprocess_brats.py
# ---------------------------------------------------------------------------

def vox_volume_mm3(spacing_xyz) -> float:
    """SimpleITK spacing is (sx, sy, sz) in mm; numpy array is (z, y, x)."""
    return float(spacing_xyz[0] * spacing_xyz[1] * spacing_xyz[2])


def mm3_to_vx(min_mm3: float, spacing_xyz) -> int:
    """Convert a volume threshold in mm³ to a voxel-count threshold for this case."""
    v = vox_volume_mm3(spacing_xyz)
    return max(1, int(round(min_mm3 / v)))


def mm_to_iters(distance_mm: float, spacing_xyz) -> int:
    """Convert a physical distance in mm to dilation iterations along the
    smallest-spacing axis (conservative: dilates at least the requested mm)."""
    smin = float(min(spacing_xyz))
    return max(1, int(round(distance_mm / smin)))


def _remove_small_cc_mm3(seg, target_label, min_mm3, spacing) -> np.ndarray:
    mask = seg == target_label
    if not mask.any():
        return seg
    cc, n = label(mask)
    if n == 0:
        return seg
    min_vx = mm3_to_vx(min_mm3, spacing)
    sizes = np.bincount(cc.ravel())
    for c in range(1, n + 1):
        if sizes[c] < min_vx:
            seg[cc == c] = LABEL_BG
    return seg


def _remove_cc_not_touching_mm(seg, target_label, anchor_mask, distance_mm,
                               spacing) -> np.ndarray:
    mask = seg == target_label
    if not mask.any() or not anchor_mask.any():
        if mask.any() and not anchor_mask.any():
            seg[mask] = LABEL_BG
        return seg
    cc, n = label(mask)
    if n == 0:
        return seg
    iters = mm_to_iters(distance_mm, spacing)
    for c in range(1, n + 1):
        team = cc == c
        if not (binary_dilation(team, iterations=iters) & anchor_mask).any():
            seg[team] = LABEL_BG
    return seg


def rule_R5_10_et_small(seg, spacing, min_mm3=10.0):
    """Gentler ET small-CC removal at 10 mm³ to preserve small met true positives."""
    return _remove_small_cc_mm3(seg, LABEL_ET, min_mm3, spacing)


def rule_R8b10_rc_small_cc(seg, spacing, min_mm3=10.0):
    """Per-CC small-RC removal at the gentler 10 mm³ threshold."""
    return _remove_small_cc_mm3(seg, LABEL_RC, min_mm3, spacing)


def rule_R3_snfh_needs_tc(seg, spacing, distance_mm=2.0):
    """SNFH CC must touch TC={NETC,ET,RC} within `distance_mm`, else removed."""
    tc_mask = np.isin(seg, [LABEL_NETC, LABEL_ET, LABEL_RC])
    return _remove_cc_not_touching_mm(seg, LABEL_SNFH, tc_mask, distance_mm, spacing)


def rule_R1_netc_needs_et(seg, spacing, distance_mm=2.0):
    """NETC is defined as 'enclosed by ET' — partner narrowed to ET only."""
    et_mask = seg == LABEL_ET
    return _remove_cc_not_touching_mm(seg, LABEL_NETC, et_mask, distance_mm, spacing)


def _sub2(seg: np.ndarray, spacing) -> np.ndarray:
    """Apply the S-35 sub2 rule chain: R5_10 -> R8b10 -> R3 -> R1 (in order)."""
    seg = seg.copy()
    seg = rule_R5_10_et_small(seg, spacing, min_mm3=10.0)
    seg = rule_R8b10_rc_small_cc(seg, spacing, min_mm3=10.0)
    seg = rule_R3_snfh_needs_tc(seg, spacing, distance_mm=2.0)
    seg = rule_R1_netc_needs_et(seg, spacing, distance_mm=2.0)
    return seg


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------

def _make_brain_mask(t1c_path: Path) -> np.ndarray:
    """BraTS is skull-stripped: T1c > 0 is a reliable brain mask.

    Read with SimpleITK so the array orientation (z, y, x) matches `seg`.
    """
    t1c = sitk.GetArrayFromImage(sitk.ReadImage(str(t1c_path)))
    return t1c > 0


def _load_softmax(npz_path: Path, seg_shape) -> np.ndarray | None:
    """Load the ensemble softmax saved by predict.py and align it to seg.

    predict.py writes `<case>.npz` (key 'probabilities', shape (5, Z, Y, X)) via
    nnUNetPredictor.save_or_return_probabilities. This ensemble softmax is the
    mean of the per-fold softmaxes — the same quantity the S-35 V3 gate used
    (load_softmax_avg over the 5 fold dirs). align_softmax fixes any axis order.
    """
    if not npz_path.exists():
        return None
    z = np.load(npz_path)
    key = "probabilities" if "probabilities" in z.files else z.files[0]
    soft = z[key].astype(np.float32)
    return align_softmax(soft, seg_shape)


def run_postprocess(
    pred_dir: Path,
    input_case_dirs: dict[str, Path],
    output_dir: Path,
) -> None:
    """Apply sub2 -> V3 -> brainF70 to each raw prediction and write to output_dir."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for pred_file in sorted(Path(pred_dir).glob("*.nii.gz")):
        case_id = pred_file.name.replace(".nii.gz", "")  # BraTS-MET-XXXXX-YYY

        img = sitk.ReadImage(str(pred_file))
        spacing = img.GetSpacing()                        # (sx, sy, sz) mm
        seg = sitk.GetArrayFromImage(img).astype(np.uint8)  # (z, y, x)

        # Stage 1: sub2 rule clean (spacing-aware, mm³ thresholds)
        seg = _sub2(seg, spacing)

        # Stage 2: V3 RC boundary expansion, gated by softmax P[RC] > 0.10.
        # Load the ensemble softmax predict.py saved alongside the argmax mask.
        softmax = _load_softmax(pred_file.parent / f"{case_id}.npz", seg.shape)
        seg, _v3_stats = expand_case(
            seg,
            softmax=softmax,
            iterations=V3_ITERATIONS,
            allow_bg=V3_ALLOW_BG,
            allow_snfh=V3_ALLOW_SNFH,
            bg_rc_prob=V3_BG_RC_PROB,
            snfh_rc_prob=V3_SNFH_RC_PROB,
            snfh_owner_prob=V3_SNFH_OWNER_PROB,
            max_growth_frac=V3_MAX_GROWTH_FRAC,
        )

        # Stage 3: brainF70 outside-brain suppression on RC
        case_dir = input_case_dirs.get(case_id)
        if case_dir is not None:
            t1c_candidates = list(Path(case_dir).glob("*-t1c.nii.gz"))
            if t1c_candidates:
                brain = _make_brain_mask(t1c_candidates[0])
                if brain.shape == seg.shape:
                    seg, _bf_stats = suppress_case(seg, brain, BRAIN_FRAC_KEEP)

        # Write flat output, preserving the exact input header.
        out_img = sitk.GetImageFromArray(seg.astype(np.uint8))
        out_img.CopyInformation(img)
        sitk.WriteImage(out_img, str(output_dir / f"{case_id}.nii.gz"))
