"""
L3 ladder rung (= S-35 reproduction): apply brainF70 outside-brain RC suppression
on top of sub2+V3, per fold, then score the full 5-fold OOF officially.

brainF70 (docker/postprocess.py, S-35 stage 3)
----------------------------------------------
  rc_gap.rc_outside_brain_suppress.suppress_case(seg, brain, min_brain_frac=0.70)
  brain mask := T1c > 0  (BraTS is skull-stripped; T1c is channel _0000).
  For each RC connected component: if (voxels inside brain / cc size) < 0.70,
  delete the whole CC (set to BG). Highest overfit-risk rung: online only 1 CC
  ever triggered, so its OOF Δ is expected to be tiny / high-variance.

Pipeline
--------
  input  seg : logs/pp_ladder/v3/fold_{k}/{case}.nii.gz            (L2 output)
  brain      : nnUNet_raw/Dataset004_BraTS2025MET/imagesTr/{case}_0000.nii.gz > 0
  output seg : logs/pp_ladder/brainF70/fold_{k}/{case}.nii.gz
Then hands the output to scripts/eval_all_fold_OOF.py (official agg).

See docs/oof_postproc_overfit_check_plan.md (§7.5 L3).
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk

# Data root holding nnUNet_raw / logs. Override with BRATS_ROOT (default CWD).
REPO = Path(os.environ.get("BRATS_ROOT", ".")).resolve()
# rc_gap post-processing modules ship alongside this repo under docker/.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "docker"))
from rc_gap.rc_outside_brain_suppress import suppress_case  # noqa: E402

V3_ROOT = REPO / "logs/pp_ladder/v3"                 # L2 output (input seg)
OUT_ROOT = REPO / "logs/pp_ladder/brainF70"          # L3 output
IMAGES_TR = REPO / "nnUNet_raw/Dataset004_BraTS2025MET/imagesTr"
MIN_BRAIN_FRAC = 0.70


def brain_mask(case: str, seg_shape):
    t1c = IMAGES_TR / f"{case}_0000.nii.gz"           # channel 0 = T1c
    if not t1c.exists():
        return None
    arr = sitk.GetArrayFromImage(sitk.ReadImage(str(t1c)))   # (z,y,x)
    if arr.shape != seg_shape:
        return None
    return arr > 0


def process_fold(k: int):
    in_dir = V3_ROOT / f"fold_{k}"
    out_dir = OUT_ROOT / f"fold_{k}"
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = sorted(in_dir.glob("*.nii.gz"))
    print(f"=== [L3 brainF70] fold_{k}: {len(cases)} cases ===", flush=True)
    n_brain, n_supp_cases, n_supp_cc, t0 = 0, 0, 0, time.time()
    for i, pred_file in enumerate(cases, 1):
        case = pred_file.name.replace(".nii.gz", "")
        img = sitk.ReadImage(str(pred_file))
        seg = sitk.GetArrayFromImage(img).astype(np.uint8)

        brain = brain_mask(case, seg.shape)
        if brain is None:
            print(f"  WARNING {case}: no/mismatched T1c -> brainF70 skipped", flush=True)
            seg2 = seg
        else:
            n_brain += 1
            seg2, st = suppress_case(seg, brain, MIN_BRAIN_FRAC)
            if st["n_suppressed"] > 0:
                n_supp_cases += 1
                n_supp_cc += st["n_suppressed"]

        out_img = sitk.GetImageFromArray(seg2.astype(np.uint8))
        out_img.CopyInformation(img)
        sitk.WriteImage(out_img, str(out_dir / f"{case}.nii.gz"))
        if i % 40 == 0 or i == len(cases):
            print(f"  [{i}/{len(cases)}] brain={n_brain} "
                  f"cases_suppressed={n_supp_cases} CCs_removed={n_supp_cc} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    print(f"  fold_{k}: {n_supp_cc} RC CC(s) removed across {n_supp_cases} case(s)",
          flush=True)


def main():
    folds = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else [0, 1, 2, 3, 4]
    for k in folds:
        process_fold(k)

    print("\n=== [L3 brainF70] official 5-fold OOF eval ===", flush=True)
    subprocess.run(
        [sys.executable, str(HERE / "eval_all_fold_OOF.py"),
         "--pred-template", str(OUT_ROOT / "fold_{fold}"), "--label", "brainF70"],
        cwd=str(REPO), check=True,
    )
    print("=== [L3 brainF70] DONE ===", flush=True)


if __name__ == "__main__":
    main()
