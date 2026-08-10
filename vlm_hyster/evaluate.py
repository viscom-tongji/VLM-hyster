"""Evaluate a VLM-hyster checkpoint and print paper metrics as JSON."""

from __future__ import annotations

import argparse
import json

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .categories import NUM_CLASSES
from .data import HysteroscopyDataset
from .metrics import confusion_matrix, metrics_from_confusion
from .models import VLMHyster


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate VLM-hyster")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", default="test", help="manifest split, e.g. test, external_a, external_b, or prospective")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=576)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--medclip-checkpoint", default=None)
    parser.add_argument("--decoder-dim", type=int, default=256)
    parser.add_argument("--decoder-heads", type=int, default=8)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved_args = checkpoint.get("args", {})
    decoder_dim = saved_args.get("decoder_dim", args.decoder_dim)
    decoder_heads = saved_args.get("decoder_heads", args.decoder_heads)
    model = VLMHyster.from_medclip(
        checkpoint_dir=args.medclip_checkpoint,
        pretrained=False,
        decoder_dim=decoder_dim,
        decoder_heads=decoder_heads,
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    dataset = HysteroscopyDataset(args.manifest, split=args.split, image_size=args.image_size, train=False)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    matrix = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"evaluate:{args.split}"):
            prediction = model(batch["image"].to(device)).main_logits.argmax(dim=1).cpu()
            matrix += confusion_matrix(prediction, batch["mask"], NUM_CLASSES)
    result = metrics_from_confusion(matrix)
    result["model_name"] = VLMHyster.model_name
    result["split"] = args.split
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
