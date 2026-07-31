"""
Official BraTS-2026-METs aggregation (route 1) — ZERO home-grown aggregation.

Our per-case evaluator (eval_oof_fold0_raw.py / eval_any_fold0.py) already dumps
one JSON object PER LINE (jsonl), and each line is byte-for-byte the structure the
official `parse_mets_results` expects inside data["metrics"][i]:
    {subject_name, et:{...,reference_instances:[{volume,sq_dsc,is_matched},...]}, tc, wt, rc}

So aggregation needs NO recomputation and NO custom mean logic. We only:
  1. wrap the jsonl lines into a single {"metrics": [...]} JSON (the exact schema
     `sample_mets_metrics.json` uses),
  2. hand it to the OFFICIAL parse_mets_results with the BraTS-2026-METs params
     (vol_threshold=27, overlap_threshold=0.2 -- confirmed in brats_mets.ipynb),
  3. read the CSV it writes and print the `mean` row + RC/tumour columns.

The official parser is what enforces the online rules we care about:
  - GT-absent region on a case -> lesionwise_dsc = NaN  => SKIPPED in the mean
    (matches Synapse "no penalties" rule; our old both_empty->1.0 hack is gone).
  - only lesions with volume >= 27 mm^3 enter lesion-wise DSC.
  - FP counts ONLY into detection F1 (large_instance_f1 / small_instance_f1),
    never into the DSC mean.

Usage:
  /usr/bin/python3 scripts/eval_official_agg.py <PER_CASE_JSONL> <LABEL> [OUT_CSV]

Compare two runs:
  /usr/bin/python3 scripts/eval_official_agg.py logs/eval_oof_raw_val_cases.jsonl baseline
  /usr/bin/python3 scripts/eval_official_agg.py logs/eval_rc_patchbias_R2_raw.jsonl R2@300
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from brats_evaluation import parse_mets_results

VOL_THRESHOLD = 27.0      # BraTS 2026 METs: lesions < 27mm^3 -> detection only
OVERLAP_THRESHOLD = 0.2   # BraTS 2026 METs: detection DSC criterion


def jsonl_to_official_json(jsonl_path: Path) -> Path:
    """Wrap per-case jsonl lines into a single {"metrics":[...]} temp JSON."""
    metrics = []
    with jsonl_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            metrics.append(json.loads(line))
    tmp = Path(tempfile.mkstemp(suffix=".json", prefix="official_metrics_")[1])
    with tmp.open("w") as f:
        json.dump({"metrics": metrics}, f)
    return tmp, len(metrics)


def summarize(csv_path: Path, label: str, n_cases: int):
    df = pd.read_csv(csv_path)
    # the official parser appends mean/std/median rows keyed by subject_id
    mean_row = df[df["subject_id"] == "mean"]
    if mean_row.empty:
        print(f"[{label}] no 'mean' row in {csv_path}", flush=True)
        return

    def g(col):
        if col not in df.columns:
            return None
        v = mean_row.iloc[0].get(col)
        return None if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v)

    regions = ["et", "tc", "wt", "rc"]
    # lesion-wise DSC mean per region (NaN-skipping is done by the official parser
    # per case; pandas .mean() over the column further skips per-case NaNs).
    lw = {r: g(f"lesionwise_dsc_mean_{r}") for r in regions}
    # detection F1 (large lesions >=27mm^3) -- where FP actually counts
    lf1 = {r: g(f"large_instance_f1_{r}") for r in regions}
    sf1 = {r: g(f"small_instance_f1_{r}") for r in regions}

    def fmt(x):
        return f"{x:.4f}" if isinstance(x, float) else "  -- "

    avg4 = np.nanmean([lw[r] for r in regions if lw[r] is not None]) \
        if any(lw[r] is not None for r in regions) else float("nan")

    print("\n" + "=" * 70, flush=True)
    print(f"OFFICIAL AGG [{label}]  (n={n_cases} cases, vol>=27mm^3, overlap=0.2)", flush=True)
    print(f"  lesionwise DSC  ET/TC/WT/RC : "
          f"{fmt(lw['et'])} / {fmt(lw['tc'])} / {fmt(lw['wt'])} / {fmt(lw['rc'])}", flush=True)
    print(f"  avg4 (mean of 4 region DSC) : {avg4:.4f}", flush=True)
    print(f"  large-lesion F1 ET/TC/WT/RC : "
          f"{fmt(lf1['et'])} / {fmt(lf1['tc'])} / {fmt(lf1['wt'])} / {fmt(lf1['rc'])}", flush=True)
    print(f"  small-lesion F1 ET/TC/WT/RC : "
          f"{fmt(sf1['et'])} / {fmt(sf1['tc'])} / {fmt(sf1['wt'])} / {fmt(sf1['rc'])}", flush=True)
    print("=" * 70, flush=True)
    print(f"  full CSV: {csv_path}", flush=True)


def main():
    if len(sys.argv) < 3:
        print("usage: eval_official_agg.py <PER_CASE_JSONL> <LABEL> [OUT_CSV]", flush=True)
        sys.exit(1)
    jsonl_path = Path(sys.argv[1])
    label = sys.argv[2]
    out_csv = Path(sys.argv[3]) if len(sys.argv) > 3 else \
        jsonl_path.with_name(jsonl_path.stem + "_official_agg.csv")

    tmp_json, n_cases = jsonl_to_official_json(jsonl_path)
    try:
        parse_mets_results(
            json_path=str(tmp_json),
            vol_threshold=VOL_THRESHOLD,
            overlap_threshold=OVERLAP_THRESHOLD,
            output_csv_path=str(out_csv),
        )
    finally:
        tmp_json.unlink(missing_ok=True)

    summarize(out_csv, label, n_cases)


if __name__ == "__main__":
    main()
