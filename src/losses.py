"""Loss functions."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import ExperimentConfig


class FocalLoss(nn.Module):
    """Focal loss for imbalanced binary classification (Lin et al., 2017).

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probabilities = torch.sigmoid(logits)
        p_t = probabilities * targets + (1.0 - probabilities) * (1.0 - targets)
        alpha_t = self.alpha * targets + (1.0 - self.alpha) * (1.0 - targets)
        return (alpha_t * (1.0 - p_t) ** self.gamma * bce).mean()


def build_loss(cfg: ExperimentConfig) -> nn.Module:
    if cfg.loss == "focal":
        return FocalLoss(cfg.focal_alpha, cfg.focal_gamma)
    return nn.BCEWithLogitsLoss()
