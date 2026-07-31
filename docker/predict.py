"""nnU-Net v2 5-fold ensemble inference wrapper.

Uses nnUNetPredictor.predict_single_npy_array (fully in-process, NO spawn) instead
of predict_from_files. nnUNet's predict_from_files spawns CPU preprocessing/export
workers via multiprocessing.get_context("spawn"). In this conda env those spawn
workers crash on torch re-import ("module 'logging' has no attribute 'getLogger'"),
and num_processes=0 is rejected ("must be at least 1"). The single-npy path does
preprocessing + sliding window + export all in the main process, sidestepping spawn
entirely. It is slower per case but robust, and still averages all 5 folds
(predict_logits_from_preprocessed_data loops over self.list_of_parameters).
"""
from __future__ import annotations
from pathlib import Path

import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor


DATASET_NAME = "Dataset004_BraTS2025MET"
TRAINER = "nnUNetTrainer_ResEncL"  # confirmed: only trainer with full 5 folds
PLANS = "nnUNetResEncUNetLPlans"
CONFIG = "3d_fullres"
CHECKPOINT = "checkpoint_final.pth"
FOLDS = (0, 1, 2, 3, 4)  # 5-fold ensemble (per paper abstract)
NUM_CHANNELS = 4  # BraTS-MET: t1c/t1n/t2f/t2w staged as _0000.._0003


def _model_dir() -> Path:
    root = Path("/opt/nnunet/results")
    return root / DATASET_NAME / f"{TRAINER}__{PLANS}__{CONFIG}"


def run_ensemble(input_dir: Path, output_dir: Path) -> None:
    """Run 5-fold softmax-averaged inference, one case at a time (no spawn).

    Reads staged files `<case_id>_0000.nii.gz`..`_0003.nii.gz` from input_dir and
    writes `<case_id>.nii.gz` argmax masks plus `<case_id>.npz` softmax to
    output_dir (the .npz is consumed by the RC boundary-expansion post-processing).
    """
    predictor = nnUNetPredictor(
        tile_step_size=0.5,           # 0.5 overlap = default; increase to 0.7 for speed
        use_gaussian=True,
        use_mirroring=True,           # test-time flip; adds ~5% time but standard for BraTS
        perform_everything_on_device=True,
        device=torch.device("cuda"),
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=True,
    )
    predictor.initialize_from_trained_model_folder(
        model_training_output_dir=str(_model_dir()),
        use_folds=FOLDS,
        checkpoint_name=CHECKPOINT,
    )

    # Import here (not at module top) so the reader class is only pulled in when we
    # actually run inference — keeps the module import cheap for any tooling.
    from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO

    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Group staged files by case id: "<case_id>_0000.nii.gz" ... "_0003.nii.gz"
    suffix = "_0000.nii.gz"
    case_ids = sorted(p.name[: -len(suffix)] for p in input_dir.glob("*_0000.nii.gz"))
    if not case_ids:
        raise FileNotFoundError(f"no *_0000.nii.gz staged files under {input_dir}")

    io = SimpleITKIO()
    for i, case_id in enumerate(case_ids, 1):
        channels = [str(input_dir / f"{case_id}_{c:04d}.nii.gz") for c in range(NUM_CHANNELS)]
        missing = [c for c in channels if not Path(c).is_file()]
        if missing:
            raise FileNotFoundError(f"{case_id}: missing staged channels {missing}")

        # SimpleITKIO is the reader nnUNet used at training time; its full props dict
        # (spacing + sitk origin/direction) is required so export restores the exact
        # spatial header of the input (Layer 2 spatial validation depends on this).
        img, props = io.read_images(channels)
        predictor.predict_single_npy_array(
            input_image=img,
            image_properties=props,
            segmentation_previous_stage=None,
            output_file_truncated=str(output_dir / case_id),
            save_or_return_probabilities=True,   # writes <case_id>.npz for RC expansion
        )
        print(f"[predict] {i}/{len(case_ids)} done: {case_id}", flush=True)
