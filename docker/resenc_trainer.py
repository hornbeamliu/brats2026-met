"""
Custom nnU-Net trainer class required to load the BraTS 2026 ResEnc-L checkpoints.

The submitted 5-fold ensemble was trained with ``trainer_name=nnUNetTrainer_ResEncL``,
which is not part of the stock ``nnunetv2`` package. nnU-Net resolves the trainer
class by name at load time (``recursive_find_python_class`` over
``nnunetv2/training/nnUNetTrainer/``), so this class must be importable from that
directory inside the container. The Dockerfile copies this file there.

The class is behaviourally identical to the stock ``nnUNetTrainer``; only the name
differs, so that the checkpoint's recorded ``trainer_name`` resolves at inference.
"""
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_ResEncL(nnUNetTrainer):
    """Baseline ResEnc-L trainer (identical to ``nnUNetTrainer``; name only)."""
    pass
