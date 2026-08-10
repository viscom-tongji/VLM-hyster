"""JSONL-backed hysteroscopy dataset and paper-matched augmentations."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode

from ..categories import NUM_CLASSES

MEDCLIP_MEAN = 0.5862785803043838
MEDCLIP_STD = 0.27950088968644304


def read_manifest(path: str | Path) -> list[dict[str, Any]]:
    """Read one JSON object per line, ignoring blank lines and comments."""
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSONL at {path}:{line_number}") from exc
            if not isinstance(record, dict):
                raise ValueError(f"manifest line {line_number} must be a JSON object")
            records.append(record)
    if not records:
        raise ValueError(f"manifest is empty: {path}")
    return records


def _resolve(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _load_label_mask(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        mask = np.load(path)
    else:
        mask = np.asarray(Image.open(path))
    if mask.ndim == 3:
        if mask.shape[-1] == NUM_CLASSES - 1:
            # Optional one-hot foreground masks, with channel 0 representing class 1.
            active = np.max(mask, axis=-1) > 0
            mask = np.argmax(mask, axis=-1).astype(np.int64) + 1
            mask[~active] = 0
        else:
            mask = mask[..., 0]
    if mask.ndim != 2:
        raise ValueError(f"mask must be HxW or HxWxC, got {mask.shape} from {path}")
    mask = mask.astype(np.int64, copy=False)
    if mask.min() < 0 or mask.max() >= NUM_CLASSES:
        raise ValueError(
            f"mask labels must be integers in [0, {NUM_CLASSES - 1}], "
            f"got [{mask.min()}, {mask.max()}] in {path}"
        )
    return mask


class PairedHysteroscopyTransform:
    """Apply identical geometric changes to an image and an integer mask."""

    def __init__(self, image_size: int, train: bool) -> None:
        self.image_size = image_size
        self.train = train

    def __call__(self, image: Image.Image, mask: Image.Image) -> tuple[Tensor, Tensor]:
        image = image.convert("RGB")
        mask = mask.convert("I")
        if self.train:
            if random.random() < 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
            if random.random() < 0.5:
                image = TF.vflip(image)
                mask = TF.vflip(mask)

            angle = random.uniform(-15.0, 15.0)
            image = TF.rotate(image, angle, interpolation=InterpolationMode.BILINEAR, fill=0)
            mask = TF.rotate(mask, angle, interpolation=InterpolationMode.NEAREST, fill=0)

            scale = random.uniform(0.85, 1.0)
            width, height = image.size
            crop_h = max(1, round(height * scale))
            crop_w = max(1, round(width * scale))
            top = random.randint(0, max(0, height - crop_h))
            left = random.randint(0, max(0, width - crop_w))
            image = TF.resized_crop(
                image,
                top,
                left,
                crop_h,
                crop_w,
                [self.image_size, self.image_size],
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            )
            mask = TF.resized_crop(
                mask,
                top,
                left,
                crop_h,
                crop_w,
                [self.image_size, self.image_size],
                interpolation=InterpolationMode.NEAREST,
            )
            brightness = random.uniform(0.85, 1.15)
            contrast = random.uniform(0.85, 1.15)
            saturation = random.uniform(0.85, 1.15)
            image = ImageEnhance.Brightness(image).enhance(brightness)
            image = ImageEnhance.Contrast(image).enhance(contrast)
            image = ImageEnhance.Color(image).enhance(saturation)
        else:
            image = TF.resize(
                image,
                [self.image_size, self.image_size],
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            )
            mask = TF.resize(mask, [self.image_size, self.image_size], interpolation=InterpolationMode.NEAREST)

        image_tensor = TF.to_tensor(image)
        image_tensor = TF.normalize(
            image_tensor,
            mean=[MEDCLIP_MEAN] * 3,
            std=[MEDCLIP_STD] * 3,
        )
        mask_tensor = torch.from_numpy(np.asarray(mask, dtype=np.int64).copy()).long()
        return image_tensor, mask_tensor


class HysteroscopyDataset(Dataset):
    """Dataset for the JSONL manifest format documented in README.md.

    Each record must include ``image`` and ``mask``. ``split`` is optional when
    a split is not requested. Masks are integer PNG/TIFF/NPY maps where 0 is
    background and 1..15 are the fixed paper categories.
    """

    def __init__(
        self,
        manifest: str | Path,
        split: Optional[str] = None,
        image_size: int = 576,
        train: Optional[bool] = None,
    ) -> None:
        self.manifest_path = Path(manifest)
        self.root = self.manifest_path.parent
        records = read_manifest(self.manifest_path)
        if split is not None:
            records = [record for record in records if record.get("split") == split]
        if not records:
            raise ValueError(f"no records found for split={split!r} in {manifest}")
        self.records = records
        self.split = split
        self.image_size = image_size
        self.train = (split == "train") if train is None else train
        self.transform = PairedHysteroscopyTransform(image_size=image_size, train=self.train)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        image_path = _resolve(self.root, record["image"])
        mask_path = _resolve(self.root, record["mask"])
        image = Image.open(image_path)
        mask = Image.fromarray(_load_label_mask(mask_path).astype(np.int32), mode="I")
        image_tensor, mask_tensor = self.transform(image, mask)
        present = torch.tensor(
            [(mask_tensor == category_id).any().item() for category_id in range(1, NUM_CLASSES)],
            dtype=torch.bool,
        )
        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "present": present,
            "image_path": str(image_path),
            "patient_id": record.get("patient_id", Path(image_path).stem),
            "subset": record.get("subset", "TJ-HS"),
        }


def make_category_balanced_sampler(dataset: HysteroscopyDataset) -> WeightedRandomSampler:
    """Oversample rare categories, approximating the paper's 300/category balance."""
    counts = torch.zeros(NUM_CLASSES - 1, dtype=torch.float64)
    presences = []
    for record in dataset.records:
        present = torch.tensor(
            [
                bool(np.any(_load_label_mask(_resolve(dataset.root, record["mask"])) == category_id))
                for category_id in range(1, NUM_CLASSES)
            ],
            dtype=torch.bool,
        )
        presences.append(present)
        counts += present.double()
    counts.clamp_(min=1)
    weights = torch.stack(
        [
            (1.0 / counts[present]).mean() if present.any() else torch.tensor(0.0, dtype=torch.float64)
            for present in presences
        ]
    )
    weights[weights == 0] = weights[weights > 0].min() if torch.any(weights > 0) else 1.0
    return WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True)
