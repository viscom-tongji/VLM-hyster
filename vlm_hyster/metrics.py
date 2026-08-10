"""Segmentation metrics reported in the manuscript."""

from __future__ import annotations

import torch
from torch import Tensor


def confusion_matrix(prediction: Tensor, target: Tensor, num_classes: int) -> Tensor:
    prediction = prediction.detach().long().flatten()
    target = target.detach().long().flatten()
    encoded = target * num_classes + prediction
    matrix = torch.bincount(encoded, minlength=num_classes * num_classes)
    return matrix.reshape(num_classes, num_classes)


def metrics_from_confusion(matrix: Tensor, ignore_background: bool = True) -> dict[str, float | list[float]]:
    matrix = matrix.float()
    intersection = matrix.diag()
    target_count = matrix.sum(dim=1)
    prediction_count = matrix.sum(dim=0)
    union = target_count + prediction_count - intersection
    iou = intersection / union.clamp_min(1.0)
    dice = 2.0 * intersection / (target_count + prediction_count).clamp_min(1.0)
    start = 1 if ignore_background else 0
    valid = union[start:] > 0
    class_iou = iou[start:][valid]
    class_dice = dice[start:][valid]
    foreground_intersection = intersection[start:].sum()
    foreground_union = union[start:].sum().clamp_min(1.0)
    return {
        "dsc": float(class_dice.mean().item()) if class_dice.numel() else 0.0,
        "miou": float(class_iou.mean().item()) if class_iou.numel() else 0.0,
        "oiou": float((foreground_intersection / foreground_union).item()),
        "per_class_dsc": [float(value) for value in dice[start:].tolist()],
        "per_class_iou": [float(value) for value in iou[start:].tolist()],
    }

