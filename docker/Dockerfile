# BraTS 2026 Task 1 (Brain Metastases) submission container
# Target: NVIDIA A10G 24GB / CUDA <= 13.0 / linux/amd64
# Network: none (all deps and weights baked in at build time)
#
# Build:  docker build -t docker.synapse.org/<PROJECT>/brats2026_met:v0.1 -f Dockerfile ..
# Test:   see /mnt/data1/lhb/MoD/BRATS2026_SUBMISSION_CHECKLIST.md § Layer 1
# Push:   docker push docker.synapse.org/<PROJECT>/brats2026_met:v0.1

# Ampere sm_86 compatible; PyTorch 2.3 + CUDA 12.1 is a safe pairing under CUDA <= 13.0
# Docker Hub image (mirrorable through daocloud etc); ~4GB, Ampere-compatible
FROM pytorch/pytorch:2.3.0-cuda12.1-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    # nnUNet expects these paths; we point them into the image
    nnUNet_raw=/opt/nnunet/raw \
    nnUNet_preprocessed=/opt/nnunet/preproc \
    nnUNet_results=/opt/nnunet/results \
    nnUNet_compile=false \
    # Prevent HuggingFace / wandb network calls
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    WANDB_MODE=disabled \
    # entrypoint invoked as `python -m entrypoint`; keep /opt/app importable even
    # if the eval harness changes the working directory (spawn workers re-import it)
    PYTHONPATH=/opt/app

# System deps (minimal). Do NOT install networking clients.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/app

# --- Python deps (frozen; installed at build time) ---
COPY docker/requirements.txt /opt/app/requirements.txt
RUN pip install --no-cache-dir -r /opt/app/requirements.txt

# --- Model weights (pack at build time) ---
# Expects docker/weights/ populated by scripts/pack_weights.sh
# Layout: docker/weights/Dataset004_BraTS2025MET/nnUNetTrainer__nnUNetResEncUNetLPlans__3d_fullres/fold_{0..4}/checkpoint_final.pth
#         plus dataset.json, plans.json, dataset_fingerprint.json
COPY docker/weights /opt/nnunet/results/

# --- Inference + post-processing code ---
COPY docker/entrypoint.py       /opt/app/entrypoint.py
COPY docker/predict.py          /opt/app/predict.py
COPY docker/postprocess.py      /opt/app/postprocess.py
COPY docker/rc_gap              /opt/app/rc_gap
COPY docker/README.md           /opt/app/README.md

# Custom trainer class must be importable by nnUNetPredictor (checkpoint records
# trainer_name=nnUNetTrainer_ResEncL, which is NOT in the stock nnunetv2 package).
COPY docker/mod_trainer.py /opt/conda/lib/python3.10/site-packages/nnunetv2/training/nnUNetTrainer/mod_trainer.py

# Sanity: fail the build if a fold weight is missing
RUN test -f /opt/nnunet/results/Dataset004_BraTS2025MET/nnUNetTrainer_ResEncL__nnUNetResEncUNetLPlans__3d_fullres/fold_0/checkpoint_final.pth \
 && test -f /opt/nnunet/results/Dataset004_BraTS2025MET/nnUNetTrainer_ResEncL__nnUNetResEncUNetLPlans__3d_fullres/fold_4/checkpoint_final.pth

# Run as root. The Synapse eval harness mounts /output owned by an arbitrary uid;
# root can always write there regardless of mount ownership, and if the harness
# forces --user it simply overrides this. Non-root (USER brats) only worked when
# /output happened to be writable by uid 1000, which we cannot guarantee.

ENTRYPOINT ["python", "-m", "entrypoint"]
