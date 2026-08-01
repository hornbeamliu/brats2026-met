"""
5-fold OOF evaluator — 100% official BraTS_evaluation, no home-grown logic.

Why this exists
---------------
`eval_any_fold0.py` scores a SINGLE prediction dir against a fold-0-only GT
symlink dir, and (badly) reflection-flattens the Panoptica result itself. For the
post-processing overfitting check (`docs/oof_postproc_overfit_check_plan.md`) we
need the full 5-fold OOF (1296 cases), scored with the OFFICIAL pipeline end to
end — nothing reimplemented.

Official pipeline used verbatim
-------------------------------
  * per-case scoring  : brats_evaluation.evaluate_single_exam(...)
        → already returns the fully-serialized dict
          {et:{...to_dict(True)...}, tc, wt, rc, subject_name}
          (identical to what BraTS_evaluation/example evaluation.py:main writes).
        We append this dict UNMODIFIED. No scrub / no extract_region_dict.
  * aggregation       : scripts/eval_official_agg.py
        → wraps the per-case dicts into {"metrics":[...]} and hands them to the
          OFFICIAL brats_evaluation.parse_mets_results (vol=27, overlap=0.2).

What this script adds (orchestration only, not evaluation)
----------------------------------------------------------
  1. Iterate folds; each fold's validation dir IS its OOF partition (a case
     belongs to exactly one fold's val split — no splits_final.json needed).
  2. GT from --gt-dir (labelsTr, which is what the fold-0 symlinks pointed to),
     matched by exact case name.
  3. Write per-fold jsonl (logs/oof_<label>_fold{k}.jsonl) + combined jsonl
     (logs/oof_<label>_all.jsonl), each line = one official per-case dict.
  4. Official aggregate per fold (consistency, plan §4-2) + combined (headline).

Prediction dirs are pointed to via a template containing "{fold}", so the same
script scores raw predictions or any post-processed ladder rung.

Usage
-----
  BRATS_ROOT=/path/to/data python3 eval_all_fold_OOF.py --label raw
  BRATS_ROOT=/path/to/data python3 eval_all_fold_OOF.py \
      --pred-template "$BRATS_ROOT/logs/pp_ladder/sub2/fold_{fold}" --label sub2

Options:
  --folds 0 1 2 3 4        which folds to include (default all 5)
  --gt-dir <dir>           GT dir (default nnUNet_raw/.../labelsTr)
  --out-jsonl <path>       combined jsonl (default logs/oof_<label>_all.jsonl)
  --no-agg                 only write jsonl, skip official aggregation
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from panoptica import Panoptica_Evaluator
from brats_evaluation import config_path, evaluate_single_exam

# ---- reuse the OFFICIAL aggregation wrapper verbatim -----------------------
sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_official_agg as ea  # noqa: E402  (jsonl_to_official_json, parse_mets_results, summarize, thresholds)

# Data root holding nnUNet_results / nnUNet_raw / logs.
# Override with the BRATS_ROOT environment variable (defaults to the CWD).
REPO = Path(os.environ.get("BRATS_ROOT", ".")).resolve()
DEFAULT_PRED_TEMPLATE = str(
    REPO / "nnUNet_results/Dataset004_BraTS2025MET/"
    "nnUNetTrainer_ResEncL__nnUNetResEncUNetLPlans__3d_fullres/fold_{fold}/validation"
)
DEFAULT_GT_DIR = REPO / "nnUNet_raw/Dataset004_BraTS2025MET/labelsTr"
REGIONS = ("et", "tc", "wt", "rc")


def eval_fold(evaluator, pred_dir: Path, gt_dir: Path, fold_jsonl: Path, label: str):
    """Score every case in pred_dir with the OFFICIAL evaluate_single_exam and
    write its returned dict UNMODIFIED (one per line). Returns count of scored rows."""
    cases = sorted([p.stem.replace('.nii', '') for p in pred_dir.glob("*.nii.gz")])
    print(f"[{label}] fold dir {pred_dir}  cases={len(cases)}", flush=True)
    if not cases:
        print(f"  WARNING: no .nii.gz in {pred_dir}", flush=True)
        return 0

    n_ok, n_err = 0, 0
    t0 = time.time()
    fold_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with fold_jsonl.open('w') as fout:
        for i, case in enumerate(cases, 1):
            gt_p = gt_dir / f"{case}.nii.gz"
            if not gt_p.exists():
                n_err += 1
                print(f"  [{i}/{len(cases)}] {case}  GT MISSING: {gt_p}", flush=True)
                continue

            # OFFICIAL per-case scoring — returns the complete serialized dict.
            res = evaluate_single_exam(
                prediction_filepath=str(pred_dir / f"{case}.nii.gz"),
                reference_filepath=str(gt_p),
                subject_identifier=case,
                evaluator=evaluator,
            )
            # evaluate_single_exam returns {"subject_name","error"} on failure.
            if "error" in res or not all(r in res for r in REGIONS):
                n_err += 1
                print(f"  [{i}/{len(cases)}] {case}  ERROR: "
                      f"{res.get('error', 'missing region')}", flush=True)
                continue

            fout.write(json.dumps(res) + '\n')  # UNMODIFIED official dict
            n_ok += 1

            if i % 20 == 0 or i == len(cases):
                el = time.time() - t0
                eta = el / i * (len(cases) - i)
                print(f"  [{i}/{len(cases)}]  ({el:.0f}s / eta {eta:.0f}s)", flush=True)
    if n_err:
        print(f"  [{label}] {n_err} case(s) skipped due to errors "
              f"(NOT in jsonl / not scored)", flush=True)
    return n_ok


def official_agg(jsonl_path: Path, label: str, out_csv: Path):
    """Aggregate via scripts/eval_official_agg.py → official parse_mets_results."""
    tmp_json, n = ea.jsonl_to_official_json(jsonl_path)
    try:
        ea.parse_mets_results(
            json_path=str(tmp_json),
            vol_threshold=ea.VOL_THRESHOLD,
            overlap_threshold=ea.OVERLAP_THRESHOLD,
            output_csv_path=str(out_csv),
        )
    finally:
        tmp_json.unlink(missing_ok=True)
    ea.summarize(out_csv, label, n)


def main():
    ap = argparse.ArgumentParser(description="5-fold OOF official evaluator")
    ap.add_argument("--pred-template", default=DEFAULT_PRED_TEMPLATE,
                    help="prediction dir template containing '{fold}'")
    ap.add_argument("--label", required=True, help="run label (used for output filenames)")
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--gt-dir", default=str(DEFAULT_GT_DIR))
    ap.add_argument("--out-jsonl", default=None,
                    help="combined jsonl (default logs/oof_<label>_all.jsonl)")
    ap.add_argument("--no-agg", action="store_true", help="write jsonl only, skip aggregation")
    args = ap.parse_args()

    if "{fold}" not in args.pred_template:
        print("ERROR: --pred-template must contain '{fold}'", flush=True)
        sys.exit(1)

    gt_dir = Path(args.gt_dir)
    logs = REPO / "logs"
    logs.mkdir(exist_ok=True)
    combined_jsonl = Path(args.out_jsonl) if args.out_jsonl else logs / f"oof_{args.label}_all.jsonl"

    evaluator = Panoptica_Evaluator.load_from_config(str(config_path("mets")))

    per_fold = []  # (k, jsonl_path, n_scored)
    t0 = time.time()
    for k in args.folds:
        pred_dir = Path(args.pred_template.format(fold=k))
        fold_jsonl = logs / f"oof_{args.label}_fold{k}.jsonl"
        n = eval_fold(evaluator, pred_dir, gt_dir, fold_jsonl, f"{args.label}@f{k}")
        per_fold.append((k, fold_jsonl, n))

    # combined jsonl = concat of per-fold jsonls (all scored official dicts)
    with combined_jsonl.open('w') as out:
        for _, fj, _ in per_fold:
            if fj.exists():
                out.write(fj.read_text())
    n_total = sum(n for _, _, n in per_fold)
    print(f"\nwrote combined {combined_jsonl}  ({n_total} scored rows, "
          f"{time.time()-t0:.0f}s)", flush=True)

    if args.no_agg:
        return

    # ---- OFFICIAL aggregation: per-fold (consistency) + combined (headline) --
    print("\n" + "#" * 70, flush=True)
    print(f"# PER-FOLD OFFICIAL AGGREGATE  [{args.label}]  (plan §4: consistency check)", flush=True)
    print("#" * 70, flush=True)
    for k, fj, n in per_fold:
        if n == 0:
            continue
        official_agg(fj, f"{args.label}@f{k}", fj.with_name(fj.stem + "_official_agg.csv"))

    print("\n" + "#" * 70, flush=True)
    print(f"# COMBINED 5-FOLD OFFICIAL AGGREGATE  [{args.label}]  (n={n_total})", flush=True)
    print("#" * 70, flush=True)
    official_agg(combined_jsonl, f"{args.label}-ALL",
                 combined_jsonl.with_name(combined_jsonl.stem + "_official_agg.csv"))


if __name__ == "__main__":
    main()
