#!/usr/bin/env bash
# L1 ladder rung: apply sub2 (R5_10 -> R8b10 -> R3 -> R1) per fold, then score the
# full 5-fold OOF with the official pipeline.
#
# Set BRATS_ROOT to the data root that holds nnUNet_results/ and logs/.
set -euo pipefail

ROOT="${BRATS_ROOT:?set BRATS_ROOT to your nnU-Net data root (holds nnUNet_results/, logs/)}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"

PRED_ROOT="${ROOT}/nnUNet_results/Dataset004_BraTS2025MET/nnUNetTrainer_ResEncL__nnUNetResEncUNetLPlans__3d_fullres"
OUT_ROOT="${ROOT}/logs/pp_ladder/sub2"
RULES="R5_10,R8b10,R3,R1"   # sub2, exact order (docker/postprocess.py authoritative)

for k in 0 1 2 3 4; do
  echo "=== [L1 sub2] postprocess fold_${k} ==="
  "${PY}" "${HERE}/postprocess_brats.py" \
    --in-dir  "${PRED_ROOT}/fold_${k}/validation" \
    --out-dir "${OUT_ROOT}/fold_${k}" \
    --rules   "${RULES}"
done

echo "=== [L1 sub2] official 5-fold OOF eval ==="
"${PY}" "${HERE}/eval_all_fold_OOF.py" \
  --pred-template "${OUT_ROOT}/fold_{fold}" --label sub2

echo "=== [L1 sub2] DONE ==="
