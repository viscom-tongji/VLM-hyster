"""Train VLM-hyster on a JSONL hysteroscopy manifest."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.cuda.amp import GradScaler, autocast
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from .categories import NUM_CLASSES
from .data import HysteroscopyDataset, make_category_balanced_sampler
from .losses import dice_loss, multiclass_dice_loss
from .metrics import confusion_matrix, metrics_from_confusion
from .models import VLMHyster


def parse_args() -> argparse.Namespace:
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", default=None)
    bootstrap_args, _ = bootstrap.parse_known_args()
    config_defaults = {}
    if bootstrap_args.config:
        with Path(bootstrap_args.config).open(encoding="utf-8") as handle:
            config = yaml.safe_load(handle) or {}
        config_defaults = {
            "image_size": config.get("image_size"),
            "batch_size": config.get("batch_size"),
            "epochs": config.get("epochs"),
            "lr": config.get("learning_rate"),
            "warmup_epochs": config.get("warmup_epochs"),
            "weight_decay": config.get("weight_decay"),
            "distill_weight": config.get("distill_weight"),
        }
        config_defaults = {key: value for key, value in config_defaults.items() if value is not None}

    parser = argparse.ArgumentParser(description="Train the VLM-hyster segmentation model")
    parser.add_argument("--config", default=None, help="optional YAML file for paper defaults")
    parser.add_argument("--manifest", required=True, help="JSONL manifest")
    parser.add_argument("--output", default="runs/vlm-hyster", help="checkpoint directory")
    parser.add_argument("--medclip-checkpoint", default=None, help="local MedCLIP checkpoint directory")
    parser.add_argument("--image-size", type=int, default=576)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--distill-weight", type=float, default=0.75)
    parser.add_argument("--decoder-dim", type=int, default=256)
    parser.add_argument("--decoder-heads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-pretrained", action="store_true", help="initialize MedCLIP without its checkpoint")
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--no-balanced-sampler", action="store_true")
    parser.add_argument("--no-amp", action="store_true")
    parser.set_defaults(**config_defaults)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_categories(present: torch.Tensor) -> torch.Tensor:
    """Select one present foreground class per image for MDB supervision."""
    selected = []
    for row in present:
        options = torch.where(row)[0]
        if options.numel() == 0:
            selected.append(torch.randint(0, NUM_CLASSES - 1, (), device=present.device).item() + 1)
        else:
            random_index = torch.randint(0, options.numel(), (), device=options.device)
            selected.append(options[random_index].item() + 1)
    return torch.tensor(selected, dtype=torch.long, device=present.device)


def make_scheduler(optimizer: Adam, epochs: int, warmup_epochs: int) -> LambdaLR:
    warmup_epochs = max(1, warmup_epochs)

    def schedule(epoch: int) -> float:
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return LambdaLR(optimizer, lr_lambda=schedule)


def train_epoch(model, loader, optimizer, scaler, device, amp_enabled, distill_weight):
    model.train()
    total_loss = 0.0
    total_steps = 0
    progress = tqdm(loader, desc="train", leave=False)
    for batch in progress:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        present = batch["present"].to(device, non_blocking=True)
        category_ids = choose_categories(present)
        optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=amp_enabled):
            output = model(images, category_ids=category_ids, run_distillation=True)
            main_probabilities = output.main_logits.softmax(dim=1)
            main_loss = multiclass_dice_loss(main_probabilities, masks, NUM_CLASSES)
            selected_probability = output.distill_logits.softmax(dim=1)[
                torch.arange(images.shape[0], device=device), category_ids
            ]
            selected_target = masks == category_ids[:, None, None]
            valid_distillation = present.any(dim=1)
            if valid_distillation.any():
                distill_loss = dice_loss(
                    selected_probability[valid_distillation],
                    selected_target[valid_distillation],
                )
            else:
                distill_loss = main_loss.detach() * 0.0
            loss = main_loss + distill_weight * distill_loss
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(loss.detach().item())
        total_steps += 1
        progress.set_postfix(loss=f"{total_loss / total_steps:.4f}")
    return total_loss / max(1, total_steps)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    matrix = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    for batch in tqdm(loader, desc="validate", leave=False):
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"]
        prediction = model(images).main_logits.argmax(dim=1).cpu()
        matrix += confusion_matrix(prediction, masks, NUM_CLASSES)
    return metrics_from_confusion(matrix)


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch, metrics, args):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": VLMHyster.model_name,
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "metrics": metrics,
            "args": vars(args),
        },
        path,
    )


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device(args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
    amp_enabled = not args.no_amp and device.type == "cuda"
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    train_dataset = HysteroscopyDataset(args.manifest, split="train", image_size=args.image_size, train=True)
    val_dataset = HysteroscopyDataset(args.manifest, split="val", image_size=args.image_size, train=False)
    sampler = None if args.no_balanced_sampler else make_category_balanced_sampler(train_dataset)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        drop_last=len(train_dataset) >= args.batch_size,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
    )

    model = VLMHyster.from_medclip(
        checkpoint_dir=args.medclip_checkpoint,
        pretrained=not args.no_pretrained,
        freeze_encoder=args.freeze_encoder,
        decoder_dim=args.decoder_dim,
        decoder_heads=args.decoder_heads,
    ).to(device)
    optimizer = Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = make_scheduler(optimizer, args.epochs, args.warmup_epochs)
    scaler = GradScaler(enabled=amp_enabled)
    best_oiou = -1.0

    for epoch in range(args.epochs):
        loss = train_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
            amp_enabled,
            args.distill_weight,
        )
        metrics = validate(model, val_loader, device)
        scheduler.step()
        metrics["train_loss"] = loss
        metrics["epoch"] = epoch + 1
        print(json.dumps(metrics, indent=2))
        save_checkpoint(output_dir / "last.pt", model, optimizer, scheduler, epoch, metrics, args)
        if metrics["oiou"] > best_oiou:
            best_oiou = metrics["oiou"]
            save_checkpoint(output_dir / "best.pt", model, optimizer, scheduler, epoch, metrics, args)


if __name__ == "__main__":
    main()
