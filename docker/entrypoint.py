#!/usr/bin/env python3
"""
BraTS 2026 Task 1 entrypoint.

Contract (from Synapse instructions):
- /input  is READ-ONLY, contains one folder per case
- /output is WRITE, must receive a FLAT set of .nii.gz files
- No network, 12h total budget, A10G 24GB, 48GiB RAM

Workflow:
  1. Enumerate case folders under /input
  2. Stage them into a temp working dir (nnUNet expects _0000/_0001/... suffixes)
  3. Run 5-fold ensemble inference
  4. Run 3-stage post-processing (RuleClean → RC expand → brainF suppress)
  5. Write flat outputs to /output using <caseID>-<timepoint>.nii.gz
"""
from __future__ import annotations
import os
import sys
import shutil
import tempfile
from pathlib import Path

# NOTE: `from predict import run_ensemble` / `from postprocess import ...` are
# intentionally NOT imported at module top-level. nnUNet uses the 'spawn' start
# method; spawned workers re-execute this file as __main__ via runpy.run_path
# (because ENTRYPOINT invokes it by *file path*). A top-level `import torch`
# then runs inside runpy's half-initialised namespace and crashes with
# "module 'logging' has no attribute 'getLogger'". Importing them lazily inside
# main() keeps torch out of the spawn re-exec path.

INPUT_DIR = Path("/input")
OUTPUT_DIR = Path("/output")

# BraTS-MET expects 4 modalities; nnUNet channel order is fixed by dataset.json.
# Trained model's dataset.json channel_names: 0=T1c, 1=T1n, 2=T2f (FLAIR), 3=T2w.
# The stage suffix MUST match that order or every channel is fed to the wrong input.
CHANNEL_SUFFIXES = {
    "t1c": "_0000",
    "t1n": "_0001",
    "t2f": "_0002",  # FLAIR
    "t2w": "_0003",
}


def stage_inputs(case_folders: list[Path], work_dir: Path) -> dict[str, Path]:
    """Symlink /input/<CASE>/BraTS-MET-...-<mod>.nii.gz  →  <work_dir>/<CASE>_XXXX.nii.gz"""
    mapping: dict[str, Path] = {}
    for case in case_folders:
        case_id = case.name  # e.g. BraTS-MET-12345-100
        for mod_key, suffix in CHANNEL_SUFFIXES.items():
            # Filenames typically: BraTS-MET-XXXXX-YYY-t1n.nii.gz
            candidates = list(case.glob(f"*-{mod_key}.nii.gz"))
            if not candidates:
                # Some cases lack t2w (2025 rule change) — nnUNet needs a placeholder
                if mod_key == "t2w":
                    # Reuse FLAIR as fallback if native T2 missing (per BraTS 2025 note)
                    fallback = list(case.glob("*-t2f.nii.gz")) or list(case.glob("*-flair.nii.gz"))
                    if fallback:
                        candidates = fallback
                if not candidates:
                    raise FileNotFoundError(f"missing modality {mod_key} for {case_id}")
            src = candidates[0]
            dst = work_dir / f"{case_id}{suffix}.nii.gz"
            os.symlink(src.resolve(), dst)
        mapping[case_id] = case
    return mapping


def main() -> int:
    # Lazy imports (see top-of-file note): keep torch out of the spawn re-exec path.
    from predict import run_ensemble
    from postprocess import run_postprocess

    if not INPUT_DIR.is_dir():
        print(f"ERROR: {INPUT_DIR} not found", file=sys.stderr)
        return 2
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    case_folders = sorted([p for p in INPUT_DIR.iterdir() if p.is_dir()])
    if not case_folders:
        print(f"ERROR: no case folders under {INPUT_DIR}", file=sys.stderr)
        return 2
    print(f"[entrypoint] {len(case_folders)} cases to process", flush=True)

    with tempfile.TemporaryDirectory(prefix="brats_") as work:
        work_path = Path(work)
        raw_dir = work_path / "raw"
        pred_dir = work_path / "pred_raw"
        raw_dir.mkdir()
        pred_dir.mkdir()

        stage_inputs(case_folders, raw_dir)
        run_ensemble(input_dir=raw_dir, output_dir=pred_dir)
        run_postprocess(
            pred_dir=pred_dir,
            input_case_dirs={c.name: c for c in case_folders},
            output_dir=OUTPUT_DIR,
        )

    written = list(OUTPUT_DIR.glob("*.nii.gz"))
    print(f"[entrypoint] wrote {len(written)} predictions to {OUTPUT_DIR}", flush=True)
    if len(written) != len(case_folders):
        print(f"WARNING: expected {len(case_folders)} outputs, got {len(written)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
