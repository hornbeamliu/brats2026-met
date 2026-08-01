# BraTS 2026 — Pre- and Post-Treatment Brain Metastases Segmentation

Reference implementation for our BraTS 2026 Task 1 (Brain Metastases / BraTS-MET)
submission: a 5-fold [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) ResEnc-L
ensemble followed by a three-stage, rule-based post-processing cascade tuned for
the lesion-wise Dice similarity coefficient (LW-DSC).

Team `bin_JLU` · Jilin University. Paper: *Pre- and Post-Treatment Brain
Metastases Segmentation Using nnU-Net with Post-Processing for BraTS 2026*.

## Method at a glance

Four-channel multi-parametric MRI (T1c, T1n, T2-FLAIR, T2w) → voxel-wise class
probabilities from a 5-fold ResEnc-L ensemble → **three post-processing stages**:

1. **RuleClean** — small-component removal and adjacency rules
   (ET / RC min-size, SNFH & NETC 2 mm adjacency).
2. **BoundaryExpand** — confidence-gated resection-cavity (RC) boundary growth
   (3 dilation iterations, background gate `P[RC] > 0.10`).
3. **brainF70** — suppress RC components lying mostly outside the brain mask
   (`min_brain_frac = 0.70`, brain mask = T1c > 0).

Labels: `0` background, `1` NETC, `2` SNFH, `3` ET, `4` RC. Evaluation regions:
ET, TC = NETC ∪ ET, WT = NETC ∪ SNFH ∪ ET, and RC.

Final online validation (ET / TC / WT / RC / avg4): **0.7328 / 0.7510 / 0.7131 /
0.5487 / 0.6864**.

## Repository layout

```
docker/         Self-contained inference + post-processing container (authoritative pipeline)
  Dockerfile          Container recipe (PyTorch 2.3 / CUDA 12.1, Ampere-compatible)
  entrypoint.py       /input → stage → 5-fold ensemble → post-process → flat /output
  predict.py          5-fold ResEnc-L ensemble via the nnUNetv2 Python API
  postprocess.py      Three-stage cascade (RuleClean → BoundaryExpand → brainF70)
  resenc_trainer.py   Custom trainer class (checkpoints record nnUNetTrainer_ResEncL)
  rc_gap/             RC post-processing modules used by postprocess.py
  requirements.txt    Frozen Python deps
evaluation/     Leakage-free 5-fold out-of-fold (OOF) audit used for the paper's ablations
  postprocess_brats.py    Standalone RuleClean (Stage 1) applier used by the L1 rung
  eval_all_fold_OOF.py    5-fold OOF scoring, official lesion-wise aggregation
  eval_official_agg.py    Official Panoptica `mets` aggregation (vol thr 27 mm³, overlap 0.2)
  run_ladder_L1_sub2.sh   Ablation rung: + RuleClean
  run_ladder_L2_v3.py     Ablation rung: + BoundaryExpand (reads per-fold held-out softmax)
  run_ladder_L3_brainF70.py  Ablation rung: + brainF70 (= submitted pipeline)
```

Model **weights are not stored in this repository** (~3.9 GB); see below.

## Model weights

Download the 5-fold weights and place them under `docker/weights/` with this
layout (the `Dockerfile` bakes them into the image at build time):

```
docker/weights/Dataset004_BraTS2025MET/
  nnUNetTrainer_ResEncL__nnUNetResEncUNetLPlans__3d_fullres/
    fold_0/checkpoint_final.pth
    ...
    fold_4/checkpoint_final.pth
    dataset.json  plans.json  dataset_fingerprint.json
```

> **Weights download:** `<ADD RELEASE-ASSET OR DRIVE LINK HERE>`

## Build & run the container

```bash
# from the repository root, with docker/weights/ populated
docker build -t brats2026_met:latest -f docker/Dockerfile .

# run on a directory of BraTS cases (one folder per case under /input)
docker run --rm --gpus all --network none \
  -v /path/to/input:/input:ro -v /path/to/output:/output \
  brats2026_met:latest
```

`/input` is read-only with one folder per case; `/output` receives flat
`<caseID>-<timepoint>.nii.gz` predictions. Inference needs a ~24 GB GPU
(A10G class) and requires no network access.

## Reproduce the out-of-fold audit

The ablation ladder quantifies each post-processing stage on all 1,296 training
cases via leakage-free 5-fold OOF (each case scored only by the fold that held it
out). Run the rungs in order, then score:

Set `BRATS_ROOT` to the data root that holds `nnUNet_results/`, `nnUNet_raw/`,
and `logs/`, then run the rungs in order:

```bash
export BRATS_ROOT=/path/to/your/nnunet/root
bash   evaluation/run_ladder_L1_sub2.sh       # + RuleClean
python evaluation/run_ladder_L2_v3.py         # + BoundaryExpand
python evaluation/run_ladder_L3_brainF70.py   # + brainF70 (= submission)
```

Official-caliber OOF avg4 (mean of ET/TC/WT/RC LW-DSC):
Raw `0.5548` → +RuleClean `0.6188` → +BoundaryExpand `0.6209` → +brainF70 `0.6203`.
RuleClean and BoundaryExpand are per-fold-consistent improvements; brainF70's net
effect lies within fold-to-fold noise (retained for the submission but not counted
as a demonstrated improvement).

> **Note:** the ladder reproduces the audit on nnU-Net's per-fold `validation/`
> predictions (NIfTI + `.npz` softmax), which you obtain by training the 5 folds
> yourself. All data locations are resolved from `BRATS_ROOT`; helper scripts and
> `rc_gap/` modules are resolved relative to the repository, so no path editing is
> needed.

## Dependencies

nnU-Net v2 (`nnunetv2==2.5.1`), SimpleITK, nibabel, connected-components-3d,
scikit-image — see `docker/requirements.txt`. PyTorch / CUDA are provided by the
base image.

## License

Apache-2.0 — see [LICENSE](LICENSE).

## Citation

If you use this code, please cite our BraTS 2026 submission (see the paper for the
full BibTeX entry).
