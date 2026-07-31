# Inference container — BraTS 2026 Task 1

Self-contained 5-fold nnU-Net ResEnc-L ensemble + three-stage post-processing.
No network access is required at inference time.

## Files

| File | Purpose |
|---|---|
| `Dockerfile` | Container recipe (base `pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime`, Ampere-compatible) |
| `entrypoint.py` | Enumerates `/input`, stages cases, runs ensemble + post-processing, writes flat `/output` |
| `predict.py` | 5-fold ResEnc-L ensemble via the nnUNetv2 Python API |
| `postprocess.py` | Three-stage cascade: RuleClean → BoundaryExpand → brainF70 |
| `mod_trainer.py` | Custom trainer class; checkpoints record `trainer_name=nnUNetTrainer_ResEncL`, which is not in stock nnunetv2, so it must be importable |
| `rc_gap/rc_boundary_expand.py` | Stage 2 — confidence-gated RC boundary growth |
| `rc_gap/rc_outside_brain_suppress.py` | Stage 3 — outside-brain RC suppression |
| `requirements.txt` | Frozen Python deps (torch/CUDA come from the base image) |

## Weights (not in git)

Populate `docker/weights/` before building — see the top-level `README.md` for
the exact layout and download link. The `Dockerfile` fails the build if any of
the five `checkpoint_final.pth` files are missing.

## Build & run

```bash
# from the repository root (build context = repo root so COPY docker/... resolves)
docker build -t brats2026_met:latest -f docker/Dockerfile .

docker run --rm --gpus all --network none \
  -v /path/to/input:/input:ro -v /path/to/output:/output \
  brats2026_met:latest
```

`/input`: one folder per case (read-only). `/output`: flat
`<caseID>-<timepoint>.nii.gz`. Requires a ~24 GB GPU.

## Notes

- `nnUNet_compile=false` is set in the image; leaving it on makes nnU-Net attempt
  a `torch.compile` and stall.
- The container runs as root so it can always write to a `/output` mount owned by
  an arbitrary uid.
- Channel order is fixed by `dataset.json`: `_0000`=T1c, `_0001`=T1n,
  `_0002`=T2-FLAIR, `_0003`=T2w. Inputs must be staged in this order.
