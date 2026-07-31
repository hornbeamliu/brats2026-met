#!/usr/bin/env python3
"""RC boundary expansion — grow each RC connected component into safe adjacent voxels.

Policy (per case):
  1. Compute rc_mask = seg == 4
  2. Iteratively dilate by 1 voxel up to --iterations layers
  3. At each layer, accept a new voxel v iff:
       - seg[v] == 0 (BG)  → always accept  (assuming --allow-bg)
       - seg[v] == 2 (SNFH) → accept iff softmax P[RC] > --snfh-rc-prob
         AND softmax P[SNFH] < --snfh-owner-prob
         (only when --allow-snfh)
       - seg[v] in {1 NETC, 3 ET} → never accept (protect tumor regions)
  4. After expansion, run per-CC volume cap (--max-growth-frac): if a CC would
     grow more than this fraction of its original volume, roll back the extra
     voxels (largest-first stability). This prevents runaway.

Writes new .nii.gz to --out-dir. Softmax is loaded from 5-fold dirs on demand
(only for cases that have RC).
"""
import argparse
from pathlib import Path

import numpy as np
import nibabel as nib
from scipy import ndimage


def load_softmax_avg(cid: str, softmax_dirs):
    arrs = []
    for d in softmax_dirs:
        p = Path(d) / f"{cid}.npz"
        if not p.exists():
            return None
        z = np.load(p)
        key = "probabilities" if "probabilities" in z.files else z.files[0]
        arrs.append(z[key].astype(np.float32))
    return np.mean(arrs, axis=0)  # (5, Z, Y, X)


def align_softmax(soft, seg_shape):
    if soft.shape[1:] == seg_shape:
        return soft
    if tuple(reversed(soft.shape[1:])) == seg_shape:
        return soft.transpose(0, 3, 2, 1)
    raise ValueError(f"softmax shape {soft.shape} incompatible with seg {seg_shape}")


def expand_case(seg, softmax, iterations, allow_bg, allow_snfh,
                bg_rc_prob, snfh_rc_prob, snfh_owner_prob, max_growth_frac):
    seg = seg.copy()
    rc_mask = seg == 4
    if not rc_mask.any():
        return seg, dict(orig_vox=0, added=0, cases_touched=0)

    orig_vox = int(rc_mask.sum())
    accepted = np.zeros_like(rc_mask, dtype=bool)
    current = rc_mask.copy()

    for k in range(iterations):
        dilated = ndimage.binary_dilation(current, iterations=1)
        ring = dilated & ~current
        if not ring.any():
            break

        take = np.zeros_like(ring)

        # BG: gated by softmax P[RC] if softmax available and threshold > 0
        if allow_bg:
            bg_ring = ring & (seg == 0)
            if softmax is not None and bg_rc_prob > 0:
                bg_ring = bg_ring & (softmax[4] > bg_rc_prob)
            take |= bg_ring

        # SNFH: gated by softmax
        if allow_snfh and softmax is not None:
            snfh_ring = ring & (seg == 2)
            if snfh_ring.any():
                cond = (softmax[4] > snfh_rc_prob) & (softmax[2] < snfh_owner_prob)
                take |= snfh_ring & cond

        # Cap growth: per original CC
        # (Do simple global cap here; per-CC cap done after all rings)
        if not take.any():
            current = dilated
            continue

        accepted |= take
        current = current | take  # only grow from accepted voxels going forward

    added = int(accepted.sum())

    # Per-CC growth cap (recompute CCs on original)
    if max_growth_frac > 0 and added > 0:
        orig_lbl, n = ndimage.label(rc_mask)
        # Assign each accepted voxel to the nearest original CC via nearest-nonzero
        # Quick approach: dilate the CC labels
        dt_lbl, _ = ndimage.distance_transform_edt(rc_mask == 0, return_indices=True)
        # Actually use a simpler method: iterative dilation with propagation
        # scipy.ndimage.grey_dilation is not ideal; use distance_transform_edt returning indices
        _, inds = ndimage.distance_transform_edt(rc_mask == 0, return_indices=True)
        cc_of = orig_lbl[inds[0], inds[1], inds[2]]
        # Iterate CCs; if a CC's added > max_growth_frac * its orig, keep only nearest voxels
        orig_sizes = ndimage.sum(rc_mask, orig_lbl, index=list(range(1, n + 1)))
        for cc_i in range(1, n + 1):
            cc_added_mask = accepted & (cc_of == cc_i)
            cc_added = int(cc_added_mask.sum())
            cap = int(orig_sizes[cc_i - 1] * max_growth_frac)
            if cc_added > cap:
                # keep only 'cap' voxels closest to the CC
                # simple: keep the ones with smallest distance to original CC
                dt = ndimage.distance_transform_edt(~(orig_lbl == cc_i))
                d = dt[cc_added_mask]
                order = np.argsort(d)  # ascending distance
                keep_flat = order[:cap]
                cc_coords = np.argwhere(cc_added_mask)
                keep_coords = cc_coords[keep_flat]
                new_cc_mask = np.zeros_like(cc_added_mask)
                new_cc_mask[tuple(keep_coords.T)] = True
                # revoke the rest
                revoked = cc_added_mask & ~new_cc_mask
                accepted &= ~revoked

    # Write final seg
    seg[accepted] = 4
    return seg, dict(orig_vox=orig_vox, added=int(accepted.sum()), cases_touched=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--softmax-dirs", nargs="*", default=[])
    ap.add_argument("--iterations", type=int, default=2)
    ap.add_argument("--allow-bg", action="store_true", default=True)
    ap.add_argument("--no-allow-bg", dest="allow_bg", action="store_false")
    ap.add_argument("--allow-snfh", action="store_true", default=False)
    ap.add_argument("--bg-rc-prob", type=float, default=0.0,
                    help="If >0 and softmax provided, only convert BG→RC when P[RC]>this")
    ap.add_argument("--snfh-rc-prob", type=float, default=0.20)
    ap.add_argument("--snfh-owner-prob", type=float, default=0.60)
    ap.add_argument("--max-growth-frac", type=float, default=3.0,
                    help="Per-CC cap: added voxels ≤ frac × original CC size (default 3.0 = 300% growth)")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(in_dir.glob("*.nii.gz"))
    print(f"[expand] in={in_dir}  out={out_dir}")
    print(f"[expand] iter={args.iterations}  allow_bg={args.allow_bg}  allow_snfh={args.allow_snfh}")
    print(f"[expand] snfh_rc_prob={args.snfh_rc_prob}  snfh_owner_prob={args.snfh_owner_prob}  max_growth_frac={args.max_growth_frac}")
    print(f"[expand] {len(files)} files")

    totals = dict(orig_vox=0, added=0, cases_touched=0)
    for i, f in enumerate(files):
        cid = f.name.replace(".nii.gz", "")
        img = nib.load(str(f))
        seg = np.asarray(img.dataobj, dtype=np.uint8)
        if (seg == 4).sum() == 0:
            nib.save(nib.Nifti1Image(seg.astype(np.uint8), img.affine, img.header),
                     str(out_dir / f.name))
            continue
        soft = None
        need_softmax = args.softmax_dirs and (
            args.allow_snfh or args.bg_rc_prob > 0)
        if need_softmax:
            soft = load_softmax_avg(cid, args.softmax_dirs)
            if soft is not None:
                soft = align_softmax(soft, seg.shape)
        new_seg, st = expand_case(seg, soft, args.iterations,
                                   args.allow_bg, args.allow_snfh,
                                   args.bg_rc_prob,
                                   args.snfh_rc_prob, args.snfh_owner_prob,
                                   args.max_growth_frac)
        nib.save(nib.Nifti1Image(new_seg.astype(np.uint8), img.affine, img.header),
                 str(out_dir / f.name))
        totals["orig_vox"] += st["orig_vox"]
        totals["added"] += st["added"]
        totals["cases_touched"] += st["cases_touched"]
        if (i + 1) % 30 == 0:
            print(f"  {i+1}/{len(files)}  cases_touched={totals['cases_touched']}  added_vox={totals['added']}")

    print("\n===== RC BOUNDARY EXPANSION SUMMARY =====")
    print(f"cases touched   : {totals['cases_touched']}")
    print(f"orig RC voxels  : {totals['orig_vox']:,}")
    print(f"added RC voxels : {totals['added']:,}  ({100*totals['added']/max(1,totals['orig_vox']):+.1f}% growth)")


if __name__ == "__main__":
    main()
