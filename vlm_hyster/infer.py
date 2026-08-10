"""Run single-image VLM-hyster inference and save an indexed label mask."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .data.dataset import MEDCLIP_MEAN, MEDCLIP_STD
from .models import VLMHyster


def parse_args():
    parser = argparse.ArgumentParser(description="Infer with VLM-hyster")
    parser.add_argument("--image", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True, help="8-bit indexed PNG label map")
    parser.add_argument("--image-size", type=int, default=576)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--medclip-checkpoint", default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved_args = checkpoint.get("args", {})
    model = VLMHyster.from_medclip(
        checkpoint_dir=args.medclip_checkpoint,
        pretrained=False,
        decoder_dim=saved_args.get("decoder_dim", 256),
        decoder_heads=saved_args.get("decoder_heads", 8),
    )
    model.load_state_dict(checkpoint["model"])
    model.to(device).eval()
    image = Image.open(args.image).convert("RGB")
    image = image.resize((args.image_size, args.image_size), Image.Resampling.BILINEAR)
    tensor = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255.0
    tensor = (tensor - MEDCLIP_MEAN) / MEDCLIP_STD
    with torch.no_grad():
        prediction = model(tensor.unsqueeze(0).to(device)).main_logits.argmax(dim=1)[0].cpu().byte().numpy()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(prediction, mode="L").save(args.output)


if __name__ == "__main__":
    main()

