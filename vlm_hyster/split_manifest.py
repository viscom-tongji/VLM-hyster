"""Assign a manifest to patient-level train/validation/test splits."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from .data.dataset import read_manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Make patient-level VLM-hyster splits")
    parser.add_argument("--input", required=True, help="input JSONL manifest")
    parser.add_argument("--output", required=True, help="output JSONL manifest")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.6)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 < args.train_ratio < 1.0 or not 0.0 <= args.val_ratio < 1.0:
        raise SystemExit("train-ratio must be in (0, 1) and val-ratio in [0, 1)")
    if args.train_ratio + args.val_ratio >= 1.0:
        raise SystemExit("train-ratio + val-ratio must be less than 1")

    records = read_manifest(args.input)
    patients: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        patient_id = record.get("patient_id")
        if not patient_id:
            raise ValueError("every record needs patient_id for a patient-level split")
        patients[str(patient_id)].append(record)

    patient_ids = list(patients)
    random.Random(args.seed).shuffle(patient_ids)
    train_end = round(len(patient_ids) * args.train_ratio)
    val_end = train_end + round(len(patient_ids) * args.val_ratio)
    split_by_patient = {
        patient_id: "train" if index < train_end else "val" if index < val_end else "test"
        for index, patient_id in enumerate(patient_ids)
    }

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            result = dict(record)
            result["split"] = split_by_patient[str(record["patient_id"])]
            handle.write(json.dumps(result) + "\n")
    print(
        f"wrote {len(records)} records from {len(patient_ids)} patients to {output} "
        f"(train={train_end}, val={val_end - train_end}, test={len(patient_ids) - val_end})"
    )


if __name__ == "__main__":
    main()
