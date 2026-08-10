"""Losses from the VLM-hyster optimization objective."""

from __future__ import annotations

import torch
from torch import Tensor


def dice_loss(prediction: Tensor, target: Tensor, eps: float = 1e-6) -> Tensor:
    """Soft Dice loss over a batch of binary masks."""
    prediction = prediction.float().flatten(1)
    target = target.float().flatten(1)
    intersection = (prediction * target).sum(dim=1)
    denominator = prediction.sum(dim=1) + target.sum(dim=1)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return 1.0 - dice.mean()


def multiclass_dice_loss(probabilities: Tensor, target: Tensor, num_classes: int) -> Tensor:
    """Foreground mean Dice with a background fallback for empty samples."""
    losses = []
    for category_id in range(1, num_classes):
        target_category = target == category_id
        if target_category.any():
            losses.append(dice_loss(probabilities[:, category_id], target_category))
    if not losses:
        losses.append(dice_loss(probabilities[:, 0], target == 0))
    return torch.stack(losses).mean()

