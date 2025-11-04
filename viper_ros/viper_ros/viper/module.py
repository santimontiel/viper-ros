from typing import Any

import lightning as L
import torch
import torch.nn.functional as F
import rootutils
from transformers import get_cosine_schedule_with_warmup
from torchmetrics.classification import MulticlassJaccardIndex

import torch
from omegaconf import DictConfig, ListConfig
from omegaconf.base import ContainerMetadata
import os
os.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"


# rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from viper_ros.viper.metrics import MaskedMAE, MaskedRMSE, DiceScore


class ViperModuleInference(L.LightningModule):
    def __init__(
        self,
        cfg: Any = None,
        model: torch.nn.Module = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.model = model
        self.save_hyperparameters(ignore=["model"])

        # Define the metrics.
        self.depth_mae_metric = MaskedMAE()
        self.depth_rmse_metric = MaskedRMSE()
        self.seg_dice_metric = DiceScore(num_classes=19, ignore_index=255, average="macro",)
        self.train_miou = MulticlassJaccardIndex(num_classes=19, ignore_index=255)
        self.val_miou = MulticlassJaccardIndex(num_classes=19, ignore_index=255)


    def forward(self, x: torch.Tensor) -> Any:
        return self.model(x)
    
    
def load_from_checkpoint(
    module: L.LightningModule,
    checkpoint_path: str,
    device: str = "cpu",
) -> L.LightningModule:
    """Load model weights from a checkpoint file.

    Args:
        module (L.LightningModule): The LightningModule instance to load weights into.
        checkpoint_path (str): Path to the checkpoint file.

    Returns:
        L.LightningModule: The LightningModule instance with loaded weights.
    """
    # torch.serialization.add_safe_globals([ListConfig, DictConfig, ContainerMetadata])
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    module.load_state_dict(checkpoint["state_dict"])
    module.to(device)
    return module