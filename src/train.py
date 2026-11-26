"""Two-stage fine-tuning of a pretrained ResNet on movie posters.

Stage 1 trains only the new output layer (backbone frozen).
Stage 2 unfreezes the whole network and fine-tunes with a small learning rate.
A checkpoint is written after every epoch, so an interrupted run resumes where it stopped.

Usage:
    python -m src.train
    python -m src.train --arch resnet18 --head-epochs 1 --finetune-epochs 2   # quick run
"""
import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from src import config
from src.dataset import load_classes, load_split, make_loader
from src.model import build_model, set_backbone_trainable


def class_weights(train_df, num_classes, device):
    """Inverse-frequency weights so smaller genres count as much as large ones in the loss."""
    counts = train_df["label_idx"].value_counts().reindex(range(num_classes), fill_value=0).values
    w = counts.sum() / (num_classes * counts.clip(min=1))
    return torch.tensor(w, dtype=torch.float32, device=device)


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    """One pass over the data: trains when an optimizer is given, otherwise evaluates."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    use_amp = device == "cuda"
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, labels)
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()     # backpropagation
                scaler.step(optimizer)            # weight update
                scaler.update()
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            n += labels.size(0)
    return total_loss / n, correct / n


def make_optimizer(model, stage, args):
    if stage == "head":
        return torch.optim.AdamW(model.fc.parameters(), lr=args.head_lr, weight_decay=config.WEIGHT_DECAY)
    return torch.optim.AdamW(model.parameters(), lr=args.finetune_lr, weight_decay=config.WEIGHT_DECAY)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    p.add_argument("--checkpoint-dir", type=Path, default=config.CHECKPOINT_DIR)
    p.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    p.add_argument("--arch", choices=["resnet50", "resnet18"], default="resnet50")
    p.add_argument("--no-pretrained", action="store_true", help="random init (for testing only)")
    p.add_argument("--head-epochs", type=int, default=config.HEAD_EPOCHS)
    p.add_argument("--finetune-epochs", type=int, default=config.FINETUNE_EPOCHS)
    p.add_argument("--head-lr", type=float, default=config.HEAD_LR)
    p.add_argument("--finetune-lr", type=float, default=config.FINETUNE_LR)
    p.add_argument("--patience", type=int, default=config.PATIENCE)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = args.checkpoint_dir / "last.pt", args.checkpoint_dir / "best.pt"

    classes = load_classes(args.data_dir)
    train_df, val_df = load_split(args.data_dir, "train"), load_split(args.data_dir, "val")
    poster_dir = args.data_dir / "posters"
    train_loader = make_loader(train_df, poster_dir, True, args.batch_size, args.workers)
    val_loader = make_loader(val_df, poster_dir, False, args.batch_size, args.workers)

    model = build_model(len(classes), args.arch, pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights(train_df, len(classes), device))
    scaler = torch.amp.GradScaler(enabled=(device == "cuda"))
    total_epochs = args.head_epochs + args.finetune_epochs

    history, start, best_acc, stale, ckpt = [], 0, 0.0, 0, None
    if last_path.exists():
        ckpt = torch.load(last_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        history, start = ckpt["history"], ckpt["epoch"] + 1
        best_acc, stale = ckpt["best_val_acc"], ckpt["epochs_no_improve"]
        print(f"Resuming from epoch {start + 1}")

    optimizer, stage_now = None, None
    for epoch in range(start, total_epochs):
        stage = "head" if epoch < args.head_epochs else "finetune"
        if stage != stage_now:
            set_backbone_trainable(model, stage == "finetune")
            optimizer, stage_now = make_optimizer(model, stage, args), stage
            if ckpt is not None and epoch == start and ckpt.get("stage") == stage:
                optimizer.load_state_dict(ckpt["optimizer"])
            print(f"--- stage: {stage} ---")

        t0 = time.time()
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, device, optimizer, scaler)
        va_loss, va_acc = run_epoch(model, val_loader, criterion, device)
        history.append(dict(epoch=epoch + 1, stage=stage, train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=va_loss, val_acc=va_acc))
        print(f"epoch {epoch + 1:2d}/{total_epochs} | train {tr_loss:.3f} / {tr_acc:.1%} | "
              f"val {va_loss:.3f} / {va_acc:.1%} | {time.time() - t0:.0f}s")

        if va_acc > best_acc:
            best_acc, stale = va_acc, 0
            torch.save(model.state_dict(), best_path)
        else:
            stale += 1
        torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), stage=stage,
                        epoch=epoch, history=history, best_val_acc=best_acc, epochs_no_improve=stale),
                   last_path)
        if stage == "finetune" and stale >= args.patience:
            print(f"Early stop: no improvement for {args.patience} epochs")
            break

    pd.DataFrame(history).to_csv(args.results_dir / "training_history.csv", index=False)
    (args.checkpoint_dir / "model_info.json").write_text(json.dumps(dict(arch=args.arch, classes=classes, head_epochs=args.head_epochs)))
    print(f"Best validation accuracy: {best_acc:.1%}  (weights: {best_path})")


if __name__ == "__main__":
    main()
