"""
L2 ladder rung: apply S-35 V3 RC boundary expansion on top of sub2, per fold,
then score the full 5-fold OOF with the official pipeline.

Leak protection (CRITICAL)
--------------------------
The submitted S-35 (docker/postprocess.py) gates V3 with the 5-fold ENSEMBLE
softmax — legitimate for the hidden val/test set (no fold trained on those cases).
On OOF that would leak: for a fold-k val case, 4 of the 5 folds DID train on it,
so the ensemble P[RC] is optimistic. Here we gate each case with ONLY its own
fold's held-out softmax: PRED_ROOT/fold_{k}/validation/{case}.npz. That is the
clean OOF probability and the honest analogue of the ensemble gate.

Pipeline
--------
  input  seg : logs/pp_ladder/sub2/fold_{k}/{case}.nii.gz   (L1 output)
  gate  soft : PRED_ROOT/fold_{k}/validation/{case}.npz      (own-fold softmax)
  V3         : rc_gap.rc_boundary_expand.expand_case with the EXACT S-35 params
               (docker/postprocess.py constants)
  output seg : logs/pp_ladder/v3/fold_{k}/{case}.nii.gz
Then hands the output to scripts/eval_all_fold_OOF.py (official agg).

See docs/oof_postproc_overfit_check_plan.md (§7.5 L2).
"""
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import SimpleITK as sitk

# Data root holding nnUNet_results / logs. Override with BRATS_ROOT (default CWD).
REPO = Path(os.environ.get("BRATS_ROOT", ".")).resolve()
# rc_gap post-processing modules ship alongside this repo under docker/.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "docker"))
from rc_gap.rc_boundary_expand import expand_case, align_softmax  # noqa: E402

PRED_ROOT = REPO / ("nnUNet_results/Dataset004_BraTS2025MET/"
                    "nnUNetTrainer_ResEncL__nnUNetResEncUNetLPlans__3d_fullres")
SUB2_ROOT = REPO / "logs/pp_ladder/sub2"     # L1 output (V3 input seg)
OUT_ROOT = REPO / "logs/pp_ladder/v3"        # L2 output

# --- EXACT S-35 V3 params (docker/postprocess.py) ---
V3_ITERATIONS = 3
V3_ALLOW_BG = True
V3_ALLOW_SNFH = False
V3_BG_RC_PROB = 0.10
V3_SNFH_RC_PROB = 0.20
V3_SNFH_OWNER_PROB = 0.60
V3_MAX_GROWTH_FRAC = 3.0


def load_softmax(npz_path: Path, seg_shape):
    if not npz_path.exists():
        return None
    z = np.load(npz_path)
    key = "probabilities" if "probabilities" in z.files else z.files[0]
    return align_softmax(z[key].astype(np.float32), seg_shape)


def process_fold(k: int):
    in_dir = SUB2_ROOT / f"fold_{k}"
    npz_dir = PRED_ROOT / f"fold_{k}" / "validation"
    out_dir = OUT_ROOT / f"fold_{k}"
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = sorted(in_dir.glob("*.nii.gz"))
    print(f"=== [L2 v3] fold_{k}: {len(cases)} cases  (own-fold softmax) ===", flush=True)
    n_soft, n_touched, t0 = 0, 0, time.time()
    for i, pred_file in enumerate(cases, 1):
        case = pred_file.name.replace(".nii.gz", "")
        img = sitk.ReadImage(str(pred_file))
        seg = sitk.GetArrayFromImage(img).astype(np.uint8)          # (z,y,x)

        soft = load_softmax(npz_dir / f"{case}.npz", seg.shape)
        n_soft += soft is not None
        seg2, stats = expand_case(
            seg, softmax=soft,
            iterations=V3_ITERATIONS, allow_bg=V3_ALLOW_BG,
            allow_snfh=V3_ALLOW_SNFH, bg_rc_prob=V3_BG_RC_PROB,
            snfh_rc_prob=V3_SNFH_RC_PROB, snfh_owner_prob=V3_SNFH_OWNER_PROB,
            max_growth_frac=V3_MAX_GROWTH_FRAC,
        )
        n_touched += stats["added"] > 0

        out_img = sitk.GetImageFromArray(seg2.astype(np.uint8))
        out_img.CopyInformation(img)
        sitk.WriteImage(out_img, str(out_dir / f"{case}.nii.gz"))
        if i % 40 == 0 or i == len(cases):
            el = time.time() - t0
            print(f"  [{i}/{len(cases)}] softmax={n_soft} expanded={n_touched} "
                  f"({el:.0f}s)", flush=True)
    if n_soft != len(cases):
        print(f"  WARNING fold_{k}: {len(cases)-n_soft} case(s) had NO softmax "
              f"(gate fell back to ungated BG dilation)", flush=True)


def main():
    folds = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else [0, 1, 2, 3, 4]
    for k in folds:
        process_fold(k)

    print("\n=== [L2 v3] official 5-fold OOF eval ===", flush=True)
    subprocess.run(
        [sys.executable, str(HERE / "eval_all_fold_OOF.py"),
         "--pred-template", str(OUT_ROOT / "fold_{fold}"), "--label", "v3"],
        cwd=str(REPO), check=True,
    )
    print("=== [L2 v3] DONE ===", flush=True)


if __name__ == "__main__":
    main()
