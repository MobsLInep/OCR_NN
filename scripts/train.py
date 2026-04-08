#!/usr/bin/env python3
"""Train the CRNN model with CTC loss.

Usage:
    python scripts/train.py [--config path/to/config.yaml] [--resume path/to/ckpt]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader

# Make ocr package importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from ocr.collate import ocr_collate_fn
from ocr.config import load_config
from ocr.crnn import CRNN
from ocr.datasets import (
    LabelEncoder, OCRDataset, build_combined_dataset,
)


def compute_ctc_loss(logits, targets, input_lengths, target_lengths, blank_label=0):
    """Wrapper for nn.CTCLoss supporting both CPU and GPU input."""
    log_softmax = nn.LogSoftmax(dim=2)(logits)
    # nn.CTCLoss expects (T, B, C) logits
    loss_fn = nn.CTCLoss(blank=blank_label, reduction="mean", zero_infinity=True)
    return loss_fn(log_softmax, targets, input_lengths, target_lengths)


@torch.no_grad()
def validate(model: CRNN, loader: DataLoader, encoder: LabelEncoder, device: torch.device) -> dict:
    """Run validation: compute average loss and CER."""
    model.eval()
    total_loss = 0.0
    correct_chars = 0
    total_chars = 0

    for batch in loader:
        images = batch["images"].to(device)
        labels = batch["labels"]
        actual_lengths = batch["label_lengths"]

        # CTC needs input_lengths per sample: this is the sequence length from the model
        input_lens = [images.shape[-1]] * images.shape[0]  # approximate T from width
        # We'll get the actual T after forward; handle below

        logits = model(images)  # (T, B, C)
        T, B = logits.shape[:2]
        input_lengths = torch.full((B,), T, dtype=torch.long)

        loss = compute_ctc_loss(
            logits, labels, input_lengths.to(device), actual_lengths.to(device)
        )
        total_loss += loss.item() * B

        # Decode for CER
        decoded = model.ctc_decode_greedy(logits)
        for dec_seq, ref_str in zip(decoded, batch["label_texts"]):
            decoded_str = encoder.decode_ctc(dec_seq)
            # Levenshtein-ish char accuracy
            matches = sum(1 for a, b in zip(decoded_str, ref_str) if a == b)
            correct_chars += matches
            total_chars += len(ref_str)

    avg_loss = total_loss / len(loader.dataset)
    char_accuracy = correct_chars / max(total_chars, 1)

    return {"loss": avg_loss, "char_accuracy": char_accuracy}


def train_epoch(
    model: CRNN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler: torch.cuda.amp.GradScaler | None,
    device: torch.device,
    grad_clip: float,
) -> float:
    """One training epoch. Returns average loss."""
    model.train()
    total_loss = 0.0
    count = 0

    for batch in loader:
        images = batch["images"].to(device)
        labels = batch["labels"]
        actual_lengths = batch["label_lengths"]

        logits = model(images)  # (T, B, C)
        T, B = logits.shape[:2]
        input_lengths = torch.full((B,), T, dtype=torch.long)

        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=scaler is not None):
            loss = compute_ctc_loss(
                logits, labels, input_lengths.to(device), actual_lengths.to(device),
            )

        optimizer.zero_grad()

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item() * B
        count += B

    return total_loss / max(count, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CRNN with CTC loss")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--dry-run", action="store_true", help="Run one batch then exit")
    args = parser.parse_args()

    cfg = load_config(args.config) if args.config else load_config()

    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    data_cfg = cfg.get("dataset", cfg.get("data", {}))

    device = torch.device(train_cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---------------------------------------------------------------
    # Dataset
    # ---------------------------------------------------------------
    charset = data_cfg.get("charset",
        "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~ "
    )
    model_cfg["num_classes"] = len(charset) + 1
    encoder = LabelEncoder(charset)

    # Build combined dataset from configured sources
    use_synth = data_cfg.get("use_synthtext", False)
    use_iiit5k = data_cfg.get("use_iiit5k", False)
    synth_dir = data_cfg.get("synthtext_dir")
    iiit5k_dir = data_cfg.get("iiit5k_dir")

    # Split: use 80% train, 20% val via random indices
    full_dataset = build_combined_dataset(
        encoder,
        synthtext_dir=synth_dir if use_synth else None,
        iiit5k_dir=iiit5k_dir if use_iiit5k else None,
        training=True,
        target_height=data_cfg.get("image_height", 32),
        min_width=data_cfg.get("image_min_width", 64),
        max_width=data_cfg.get("image_max_width", 512),
    )

    # Simple train/val split
    n = len(full_dataset)
    indices = torch.randperm(n)
    split_idx = int(0.8 * n)

    from torch.utils.data import Subset
    train_subset = Subset(full_dataset, indices[:split_idx])
    val_subset = Subset(full_dataset, indices[split_idx:])

    print(f"Dataset: {n} samples ({split_idx} train, {n - split_idx} val)")

    train_loader = DataLoader(
        train_subset,
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=train_cfg.get("num_workers", 2),
        collate_fn=ocr_collate_fn,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=train_cfg.get("num_workers", 2),
        collate_fn=ocr_collate_fn,
        pin_memory=True,
    )

    # ---------------------------------------------------------------
    # Model
    # ---------------------------------------------------------------
    model = CRNN(model_cfg).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {total_params:,} params ({trainable_params:,} trainable)")

    # ---------------------------------------------------------------
    # Optimizer + scheduler
    # ---------------------------------------------------------------
    optimizer = AdamW(
        model.parameters(),
        lr=train_cfg["lr"],
        weight_decay=train_cfg.get("weight_decay", 0.01),
    )

    total_steps = len(train_loader) * train_cfg["epochs"]
    scheduler = OneCycleLR(
        optimizer,
        max_lr=train_cfg["lr"] * 25,
        total_steps=total_steps,
        pct_start=0.3,
        anneal_strategy="cos",
    )

    # ---------------------------------------------------------------
    # Mixed precision
    # ---------------------------------------------------------------
    use_amp = train_cfg.get("mixed_precision", False) and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler() if use_amp else None
    print(f"Mixed precision: {use_amp}")

    # ---------------------------------------------------------------
    # WandB (optional)
    # ---------------------------------------------------------------
    use_wandb = train_cfg.get("log_wandb", False)
    if use_wandb:
        import wandb
        wandb.init(project=train_cfg.get("wandb_project", "ocr-crnn"), config=train_cfg)

    # ---------------------------------------------------------------
    # Resume
    # ---------------------------------------------------------------
    start_epoch = 0
    if args.resume and Path(args.resume).exists():
        state = torch.load(args.resume, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = state.get("epoch", 0) + 1
        print(f"Resumed from epoch {start_epoch}")

    # ---------------------------------------------------------------
    # Checkpoint directory
    # ---------------------------------------------------------------
    ckpt_dir = Path(cfg.get("project_root", ".")) / model_cfg.get("checkpoint_dir", "models/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------
    # Dry run
    # ---------------------------------------------------------------
    if args.dry_run:
        batch = next(iter(train_loader))
        batch["images"] = batch["images"].to(device)
        logits = model(batch["images"])
        print(f"Dry run: logit shape = {tuple(logits.shape)}")
        with torch.no_grad():
            loss = compute_ctc_loss(
                logits,
                batch["labels"],
                torch.full((batch["images"].shape[0],), logits.shape[0], dtype=torch.long, device=device),
                batch["label_lengths"],
            )
            print(f"Dry run: loss = {loss.item():.4f}")
        model.zero_grad()
        loss.backward()
        print("Dry run: backward OK")
        return

    # ---------------------------------------------------------------
    # Training loop
    # ---------------------------------------------------------------
    best_val_loss = float("inf")

    for epoch in range(start_epoch, train_cfg["epochs"]):
        t0 = time.time()

        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler, scaler, device,
            grad_clip=train_cfg.get("grad_clip", 5.0),
        )

        val_metrics = validate(model, val_loader, encoder, device)
        elapsed = time.time() - t0

        lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch+1:3d}/{train_cfg['epochs']}  "
            f"train_loss={train_loss:.4f}  "
            f"val_loss={val_metrics['loss']:.4f}  "
            f"val_char_acc={val_metrics['char_accuracy']:.3f}  "
            f"lr={lr:.6f}  "
            f"({elapsed:.0f}s)"
        )

        if use_wandb:
            wandb.log({
                "train_loss": train_loss,
                "val_loss": val_metrics["loss"],
                "val_char_accuracy": val_metrics["char_accuracy"],
                "lr": lr,
                "epoch": epoch + 1,
            })

        # Save checkpoint every epoch
        ckpt_path = ckpt_dir / f"crnn_epoch_{epoch+1:03d}.pt"
        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "num_classes": model_cfg["num_classes"],
            "charset": charset,
        }, ckpt_path)

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "train_loss": train_loss,
                    "val_loss": val_metrics["loss"],
                    "num_classes": model_cfg["num_classes"],
                    "charset": charset,
                },
                ckpt_dir / "crnn_best.pt",
            )
            print(f"  → best model saved (val_loss={val_metrics['loss']:.4f})")

    if use_wandb:
        wandb.finish()
    print("Training complete.")


if __name__ == "__main__":
    main()
