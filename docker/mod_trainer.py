"""
nnU-Net Trainer for MoD-ResidualEncoderUNet.

Usage:
    nnUNetv2_train DATASET_ID 3d_fullres FOLD -tr nnUNetTrainerMoDResEncL

This trainer overrides build_network_architecture to use MoDResidualEncoderUNet
instead of the standard ResidualEncoderUNet. Everything else (data augmentation,
loss, optimizer, lr schedule, deep supervision) stays identical to the base
nnUNetTrainer.
"""

import sys
import os
import torch
import pydoc
from torch import nn

# Ensure mod_nnunet is importable even when loaded via symlink from nnU-Net
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager, ConfigurationManager


class nnUNetTrainerMoDResEncL(nnUNetTrainer):
    """
    Trainer that uses MoDResidualEncoderUNet with c=64, MoD on stages 2-5.

    The planner should still be nnUNetPlannerResEncL (generates the correct
    patch size, batch size, n_blocks_per_stage etc.). This trainer only
    swaps the network class.
    """

    # MoD hyperparameters
    MOD_C = 64
    MOD_SELECTOR_REDUCTION = 16
    MOD_STAGES = [2, 3, 4, 5]  # Skip stage 0-1 (high-res, k too small)

    # Optional: override n_blocks_per_stage from plans (None = use plans as-is)
    N_BLOCKS_OVERRIDE = None

    # Warmup & importance logging
    WARMUP_EPOCHS = 200
    IMPORTANCE_LOG_INTERVAL = 50  # log every N epochs (outside warmup)

    @classmethod
    def build_network_architecture(
        cls,
        plans_manager: PlansManager,
        configuration_manager: ConfigurationManager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> nn.Module:
        # Get the original architecture kwargs from plans
        arch_kwargs = dict(**configuration_manager.network_arch_init_kwargs)

        # Resolve string references to actual classes (conv_op, norm_op, etc.)
        for key in configuration_manager.network_arch_init_kwargs_req_import:
            if arch_kwargs[key] is not None:
                arch_kwargs[key] = pydoc.locate(arch_kwargs[key])

        # Remove keys not accepted by MoDResidualEncoderUNet
        # (bottleneck_channels is sometimes in plans but we use BasicBlockD)
        arch_kwargs.pop('bottleneck_channels', None)

        # Allow subclasses to deepen the network without changing plans
        if cls.N_BLOCKS_OVERRIDE is not None:
            arch_kwargs['n_blocks_per_stage'] = cls.N_BLOCKS_OVERRIDE

        # Import our MoD network
        from mod_nnunet.mod_unet import MoDResidualEncoderUNet

        network = MoDResidualEncoderUNet(
            input_channels=num_input_channels,
            num_classes=num_output_channels,
            deep_supervision=enable_deep_supervision,
            mod_c=cls.MOD_C,
            mod_selector_reduction=cls.MOD_SELECTOR_REDUCTION,
            mod_stages=cls.MOD_STAGES,
            **arch_kwargs,
        )

        if hasattr(network, 'initialize'):
            network.apply(network.initialize)

        return network

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        in_warmup = self.current_epoch < self.WARMUP_EPOCHS
        self.network.set_warmup_mode(in_warmup)

        # Enable importance logging at intervals, outside warmup
        self._logging_importance = (
            not in_warmup
            and self.current_epoch % self.IMPORTANCE_LOG_INTERVAL == 0
        )
        if self._logging_importance:
            self.network.set_importance_logging(True)

    def on_epoch_end(self):
        if getattr(self, '_logging_importance', False):
            scores = self.network.get_and_clear_importance_scores()
            if scores:
                save_dir = os.path.join(self.output_folder, 'importance_scores')
                os.makedirs(save_dir, exist_ok=True)
                save_path = os.path.join(save_dir, f'epoch_{self.current_epoch}.pt')
                torch.save(scores, save_path)
                self.print_to_log_file(f"Saved importance scores to {save_path}")
            self.network.set_importance_logging(False)
            self._logging_importance = False
        super().on_epoch_end()


class nnUNetTrainerMoDResEncL_c32(nnUNetTrainerMoDResEncL):
    """MoD with c=32 (more channels processed, less speedup, potentially better accuracy)."""
    MOD_C = 32


class nnUNetTrainerMoDResEncL_c128(nnUNetTrainerMoDResEncL):
    """MoD with c=128 (fewer channels processed, more speedup, potentially worse accuracy)."""
    MOD_C = 128


class nnUNetTrainerMoDResEncL_allstages(nnUNetTrainerMoDResEncL):
    """MoD on all stages including high-resolution ones."""
    MOD_STAGES = None  # None = all stages


class nnUNetTrainerMoDResEncL_MVV(nnUNetTrainerMoDResEncL):
    """MVV: MoD on single encoder stage (stage 3, 256ch, 6 blocks) for Go/No-Go #0."""
    MOD_STAGES = [3]

    def __init__(self, plans: dict, configuration: str, fold: int,
                 dataset_json: dict, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 100


class nnUNetTrainer_ResEncL_100ep(nnUNetTrainer):
    """Baseline ResEnc-L (1000 epochs, matching MoD training length)."""

    def __init__(self, plans: dict, configuration: str, fold: int,
                 dataset_json: dict, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 1000


class nnUNetTrainerMoDResEncL_Deep(nnUNetTrainerMoDResEncL):
    """
    MoD-Deep: same parameter budget as baseline ResEnc-L (~103M),
    but 70% more blocks ([1,3,8,12,12,12] vs [1,3,4,6,6,6]).

    CNN-MoD story: same compute → deeper network → better accuracy.
    MoD blocks make the extra depth nearly free in FLOPs.
    """
    N_BLOCKS_OVERRIDE = [1, 3, 8, 12, 12, 12]


class nnUNetTrainer_ResEncL(nnUNetTrainer):
    """Baseline ResEnc-L, standard 1000 epochs."""
    pass


class nnUNetTrainer_300ep(nnUNetTrainer):
    """Standard nnUNet, 300 epochs (for 2D datasets like BUSI)."""

    def __init__(self, plans: dict, configuration: str, fold: int,
                 dataset_json: dict, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 300


class nnUNetTrainer_ResEncL_300ep(nnUNetTrainer):
    """ResEnc-L, 300 epochs (for 2D datasets like BUSI)."""

    def __init__(self, plans: dict, configuration: str, fold: int,
                 dataset_json: dict, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 300


class nnUNetTrainer_1000ep(nnUNetTrainer):
    """Standard nnUNet, 1000 epochs."""

    def __init__(self, plans: dict, configuration: str, fold: int,
                 dataset_json: dict, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 1000


class nnUNetTrainer_ResEncL_1000ep(nnUNetTrainer):
    """ResEnc-L, 1000 epochs."""

    def __init__(self, plans: dict, configuration: str, fold: int,
                 dataset_json: dict, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 1000
