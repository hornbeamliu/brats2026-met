#!/usr/bin/env python3
"""Suppress RC CCs that lie substantially outside the brain mask.

BraTS is skull-stripped: T1c == 0 outside brain. A real resection cavity is
inside the brain. If a predicted RC CC has less than --min-brain-frac of its
voxels inside brain (T1c > 0), it is almost certainly FP.

Rule per CC:
  - If cc_brain_fraction < min_brain_frac: suppress → set to BG (label 0).
  - Applies to CCs of ALL sizes (unlike intensity, this signal is reliable
    at any size).

Safety: never modifies ET/NETC/SNFH voxels — only RC → BG.
"""
import argparse
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy import ndimage


def suppress_case(seg, brain, min_brain_frac):
    rc = seg == 4
    if not rc.any():
        return seg, dict(n_cc=0, n_suppressed=0, vox_suppressed=0)
    lbl, ncc = ndimage.label(rc)
    stats = dict(n_cc=ncc, n_suppressed=0, vox_suppressed=0)
    new_seg = seg.copy()
    for i in range(1, ncc + 1):
        cc = lbl == i
        sz = int(cc.sum())
        in_brain = int((cc & brain).sum())
        frac = in_brain / sz if sz else 0
        if frac < min_brain_frac:
            new_seg[cc] = 0
            stats["n_suppressed"] += 1
            stats["vox_suppressed"] += sz
    return new_seg, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--images-dir", required=True,
                    help="dir with {case}_0000.nii.gz (T1c) for the brain mask")
    ap.add_argument("--min-brain-frac", type=float, default=0.70,
                    help="Suppress CC if brain fraction below this (default 0.70)")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(in_dir.glob("*.nii.gz"))
    print(f"[outside-brain] in={in_dir}  out={out_dir}  min_brain_frac={args.min_brain_frac}  {len(files)} files")

    totals = dict(cases_touched=0, n_cc_evaluated=0, n_suppressed=0, vox_suppressed=0)
    for i, f in enumerate(files):
        cid = f.name.replace(".nii.gz", "")
        img = nib.load(str(f))
        seg = np.asarray(img.dataobj, dtype=np.uint8)
        if (seg == 4).sum() == 0:
            nib.save(nib.Nifti1Image(seg.astype(np.uint8), img.affine, img.header),
                     str(out_dir / f.name))
            continue
        try:
            t1c = np.asarray(nib.load(str(Path(args.images_dir)/f"{cid}_0000.nii.gz")).dataobj, dtype=np.float32)
        except Exception:
            nib.save(nib.Nifti1Image(seg.astype(np.uint8), img.affine, img.header),
                     str(out_dir / f.name))
            continue
        if t1c.shape != seg.shape:
            if tuple(reversed(t1c.shape)) == seg.shape:
                seg_work = seg.transpose(2, 1, 0).copy()
                brain = (t1c > 0)
                new_seg_t, st = suppress_case(seg_work, brain, args.min_brain_frac)
                new_seg = new_seg_t.transpose(2, 1, 0)
            else:
                nib.save(nib.Nifti1Image(seg.astype(np.uint8), img.affine, img.header),
                         str(out_dir / f.name))
                continue
        else:
            brain = (t1c > 0)
            new_seg, st = suppress_case(seg, brain, args.min_brain_frac)
        nib.save(nib.Nifti1Image(new_seg.astype(np.uint8), img.affine, img.header),
                 str(out_dir / f.name))
        totals["n_cc_evaluated"] += st["n_cc"]
        totals["n_suppressed"] += st["n_suppressed"]
        totals["vox_suppressed"] += st["vox_suppressed"]
        if st["n_suppressed"] > 0:
            totals["cases_touched"] += 1
            print(f"  [{cid}] {st['n_suppressed']} CC suppressed ({st['vox_suppressed']} vox)")
        if (i + 1) % 30 == 0:
            print(f"  {i+1}/{len(files)}  cases_touched={totals['cases_touched']}")

    print("\n===== OUTSIDE-BRAIN SUPPRESS SUMMARY =====")
    print(f"Cases touched: {totals['cases_touched']}")
    print(f"CCs evaluated: {totals['n_cc_evaluated']}")
    print(f"CCs suppressed: {totals['n_suppressed']}")
    print(f"Voxels suppressed: {totals['vox_suppressed']}")


if __name__ == "__main__":
    main()
