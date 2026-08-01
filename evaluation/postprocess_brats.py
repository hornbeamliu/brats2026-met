#!/usr/bin/env python3
"""
BraTS-MET post-processing with mm³-based, spacing-aware rules.

Class labels: 0=BG, 1=NETC, 2=SNFH, 3=ET, 4=RC

All size thresholds are specified in **mm³** and converted to voxels per case
using the image's true spacing (cases vary from 0.08 to 2.4 mm³/vox in BraTS).
All proximity dilations are specified in **mm** and converted to iterations
along the minimum spacing axis.

Each rule is a standalone callable. Pick rules via --rules R5,R8b10,... so
each can be validated independently (no implicit "stage" bundle).

Rule registry (name -> default kwargs):
    R5    ET   small CC < 27 mm³                 removed
    R8    RC   global total < 27 mm³             all RC purged
    R8b   RC   per-CC < 27 mm³                   removed
    R8b10 RC   per-CC < 10 mm³                   removed   (gentler RC clean-up)
    R4    SNFH small CC < 27 mm³                 removed
    R3    SNFH CC must touch TC within 2 mm
    R1    NETC CC must touch ET within 2 mm

Recommended presets (kept only as documentation, not hard-coded):
    RC-only fix         : --rules R8,R8b10
    Stage-2 equivalent  : --rules R5,R8,R8b,R4,R3,R1

Dropped vs. earlier version:
    R6  ET isolated-from-SNFH  — physically wrong for MET
    R9  RC must touch ET       — post-treatment cavities often no enhancement
    R13 1-vx morphological closing — no measurable effect at 1 mm iso

Usage:
    python3 scripts/postprocess_brats.py \\
        --in-dir  predictions/L_5fold_step025_wEnsemble \\
        --out-dir predictions/L_5fold_step025_wEnsemble_rc10 \\
        --rules   R8,R8b10
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import binary_dilation, label

LABEL_BG, LABEL_NETC, LABEL_SNFH, LABEL_ET, LABEL_RC = 0, 1, 2, 3, 4


# -------- spacing helpers --------------------------------------------------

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


# -------- primitive ops ----------------------------------------------------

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


# -------- rules ------------------------------------------------------------
# Each rule is a complete, self-contained processing function.
# Signature: rule(seg, spacing) -> seg   (kwargs are bound via the registry).

def rule_R5_et_small(seg, spacing, min_mm3=27.0):
    """Remove ET connected components below `min_mm3`."""
    return _remove_small_cc_mm3(seg, LABEL_ET, min_mm3, spacing)


def rule_R5_10_et_small(seg, spacing, min_mm3=10.0):
    """Gentler ET small-CC removal at 10 mm³ to preserve small met true positives."""
    return _remove_small_cc_mm3(seg, LABEL_ET, min_mm3, spacing)


def rule_R8_rc_global(seg, spacing, min_mm3=27.0):
    """If the case's total RC volume is below `min_mm3`, purge all RC."""
    min_vx = mm3_to_vx(min_mm3, spacing)
    if (seg == LABEL_RC).sum() < min_vx:
        seg[seg == LABEL_RC] = LABEL_BG
    return seg


def rule_R8b_rc_small_cc(seg, spacing, min_mm3=27.0):
    """Per-CC small-RC removal at 27 mm³. Symmetric to R5 for ET / R4 for SNFH.

    R8 only purges whole-case RC when global volume < threshold; it does
    nothing about per-CC noise inside a case that has one large real RC.
    The step025 + 5-fold ensemble produces hundreds of 1–9 vx RC FP CCs
    around every real RC, which break the lesion-wise evaluator (RC DSC = NaN).
    """
    return _remove_small_cc_mm3(seg, LABEL_RC, min_mm3, spacing)


def rule_R8b10_rc_small_cc(seg, spacing, min_mm3=10.0):
    """Per-CC small-RC removal at the *gentler* 10 mm³ threshold.

    The 27 mm³ threshold of R8b is too aggressive and kills RC CCs in the
    10–27 vx range that turn out to be real positives on the detection
    leaderboard. 10 mm³ matches the historical rc_lt10 baseline that
    achieved RC = 0.532 without hurting ET/TC/WT.
    """
    return _remove_small_cc_mm3(seg, LABEL_RC, min_mm3, spacing)


def rule_R4_snfh_small(seg, spacing, min_mm3=27.0):
    """Remove SNFH connected components below `min_mm3`."""
    return _remove_small_cc_mm3(seg, LABEL_SNFH, min_mm3, spacing)


def rule_R4_10_snfh_small(seg, spacing, min_mm3=10.0):
    """Gentler SNFH small-CC removal at 10 mm³."""
    return _remove_small_cc_mm3(seg, LABEL_SNFH, min_mm3, spacing)


def rule_R3_snfh_needs_tc(seg, spacing, distance_mm=2.0):
    """SNFH CC must touch TC={NETC,ET,RC} within `distance_mm`, else removed."""
    tc_mask = np.isin(seg, [LABEL_NETC, LABEL_ET, LABEL_RC])
    return _remove_cc_not_touching_mm(seg, LABEL_SNFH, tc_mask, distance_mm, spacing)


def rule_R1_netc_needs_et(seg, spacing, distance_mm=2.0):
    """NETC is defined as 'enclosed by ET' — partner narrowed to ET only."""
    et_mask = seg == LABEL_ET
    return _remove_cc_not_touching_mm(seg, LABEL_NETC, et_mask, distance_mm, spacing)


# -------- rule registry ----------------------------------------------------
# name -> (callable, default kwargs). Order here is the canonical "all rules"
# order for reference only; --rules controls the actual execution order.
RULES = {
    "R5":     (rule_R5_et_small,        {"min_mm3": 27.0}),
    "R5_10":  (rule_R5_10_et_small,     {"min_mm3": 10.0}),
    "R8":     (rule_R8_rc_global,       {"min_mm3": 27.0}),
    "R8b":    (rule_R8b_rc_small_cc,    {"min_mm3": 27.0}),
    "R8b10":  (rule_R8b10_rc_small_cc,  {"min_mm3": 10.0}),
    "R4":     (rule_R4_snfh_small,      {"min_mm3": 27.0}),
    "R4_10":  (rule_R4_10_snfh_small,   {"min_mm3": 10.0}),
    "R3":     (rule_R3_snfh_needs_tc,   {"distance_mm": 2.0}),
    "R1":     (rule_R1_netc_needs_et,   {"distance_mm": 2.0}),
}


def parse_rules(spec: str):
    """Parse a comma-separated rule list like 'R8,R8b10' into [(name, fn, kwargs)]."""
    out = []
    for raw in spec.split(","):
        name = raw.strip()
        if not name:
            continue
        if name not in RULES:
            raise SystemExit(
                f"[pp] unknown rule: {name!r}. Known: {', '.join(RULES)}"
            )
        fn, kwargs = RULES[name]
        out.append((name, fn, dict(kwargs)))
    if not out:
        raise SystemExit("[pp] --rules is empty; nothing to do.")
    return out


# -------- driver -----------------------------------------------------------

def postprocess(seg: np.ndarray, spacing, rules) -> np.ndarray:
    seg = seg.copy()
    for _, fn, kwargs in rules:
        seg = fn(seg, spacing, **kwargs)
    return seg


def process_dir(in_dir: Path, out_dir: Path, rules):
    out_dir.mkdir(parents=True, exist_ok=True)
    cases = sorted(in_dir.glob("*.nii.gz"))
    print(f"[pp] {len(cases)} cases | in={in_dir} | out={out_dir}")
    print(f"[pp] pipeline:")
    for name, _, kwargs in rules:
        print(f"     {name}  {kwargs}")
    for i, p in enumerate(cases, 1):
        img = sitk.ReadImage(str(p))
        spacing = img.GetSpacing()
        seg = sitk.GetArrayFromImage(img).astype(np.uint8)
        seg = postprocess(seg, spacing, rules)
        out_img = sitk.GetImageFromArray(seg)
        out_img.CopyInformation(img)
        sitk.WriteImage(out_img, str(out_dir / p.name))
        if i % 20 == 0 or i == len(cases):
            print(f"  [{i}/{len(cases)}] {p.name}  vox={vox_volume_mm3(spacing):.3f}mm^3")
    print(f"[done] wrote {len(cases)} -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", help="Dir of input .nii.gz segs")
    ap.add_argument("--out-dir", help="Dir to write post-processed segs")
    ap.add_argument("--rules",
                    help="Comma-separated rule names in execution order. "
                         f"Known: {', '.join(RULES)}. "
                         "Examples: 'R8,R8b10' (RC-only fix), "
                         "'R5,R8,R8b,R4,R3,R1' (old stage-2 equivalent).")
    ap.add_argument("--list-rules", action="store_true",
                    help="Print the rule registry and exit.")
    args = ap.parse_args()
    if args.list_rules:
        for name, (_, kw) in RULES.items():
            print(f"  {name:6s}  {kw}")
        return
    missing = [k for k in ("in_dir", "out_dir", "rules") if not getattr(args, k)]
    if missing:
        ap.error("missing required arguments: " + ", ".join("--" + m.replace("_", "-") for m in missing))
    rules = parse_rules(args.rules)
    process_dir(Path(args.in_dir), Path(args.out_dir), rules)


if __name__ == "__main__":
    main()
