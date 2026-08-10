"""Create a simple JSONL manifest from parallel image and mask directories."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Build a VLM-hyster JSONL manifest")
    parser.add_argument("--images", required=True)
    parser.add_argument("--masks", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--subset", default="TJ-HS")
    parser.add_argument("--patient-id-prefix", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    image_root = Path(args.images).resolve()
    mask_root = Path(args.masks).resolve()
    image_suffixes = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    records = []
    for image_path in sorted(path for path in image_root.rglob("*") if path.suffix.lower() in image_suffixes):
        relative = image_path.relative_to(image_root)
        candidates = [mask_root / relative.with_suffix(suffix) for suffix in (".png", ".tif", ".tiff", ".npy")]
        mask_path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if mask_path is None:
            continue
        patient_id = image_path.parent.name
        if args.patient_id_prefix:
            patient_id = f"{args.patient_id_prefix}{patient_id}"
        records.append(
            {
                "image": str(image_path),
                "mask": str(mask_path),
                "patient_id": patient_id,
                "split": args.split,
                "subset": args.subset,
            }
        )
    if not records:
        raise SystemExit("no image/mask pairs found")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    print(f"wrote {len(records)} records to {output}")


if __name__ == "__main__":
    main()

