"""Evaluate the trained model on the held-out test set and save results.

Usage:
    python -m src.evaluate

Writes to results/:
    metrics.json              overall accuracy vs. baselines
    per_genre.csv             precision / recall / F1 for each genre
    confusion_matrix.png      which genres get mixed up
    top_confusions.csv        the most frequent true -> predicted mix-ups
    learning_curves.png       training vs. validation loss and accuracy
    gradcam_examples.png      heatmaps of what the model looks at, one poster per genre
    test_predictions.csv      every test poster with its predicted genre and probabilities
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

from src import config
from src.dataset import get_transforms, load_classes, load_split, make_loader, PosterDataset
from src.gradcam import GradCAM, denormalize
from src.model import build_model


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    for images, y in loader:
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=(device == "cuda")):
            logits = model(images.to(device))
        probs.append(torch.softmax(logits.float(), 1).cpu())
        labels.append(y)
    return torch.cat(probs).numpy(), torch.cat(labels).numpy()


def plot_confusion(labels, preds, classes, path):
    cm = confusion_matrix(labels, preds, labels=range(len(classes)), normalize="true")
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=classes).plot(ax=ax, cmap="Blues", values_format=".0%",
                                                            colorbar=False)
    ax.set_title("Confusion matrix (share of each true genre)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return cm


def plot_learning_curves(history_csv, path, head_epochs):
    h = pd.read_csv(history_csv)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, metric, title in [(axes[0], "loss", "Loss"), (axes[1], "acc", "Accuracy")]:
        ax.plot(h["epoch"], h[f"train_{metric}"], marker="o", label="Train")
        ax.plot(h["epoch"], h[f"val_{metric}"], marker="o", label="Validation")
        ax.axvline(head_epochs + 0.5, color="gray", linestyle="--", linewidth=1)
        ax.set_title(title); ax.set_xlabel("Epoch"); ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def plot_gradcam(model, test_df, poster_dir, classes, device, path, seed=config.SEED):
    """One test poster per genre: original, heatmap overlay, and the prediction."""
    cam = GradCAM(model)
    ds = PosterDataset(test_df, poster_dir, get_transforms(train=False))
    picks = (test_df.reset_index().groupby("label").sample(1, random_state=seed)
                    .set_index("label").reindex(classes).dropna(subset=["index"]))
    fig, axes = plt.subplots(2, len(picks), figsize=(2.4 * len(picks), 6.2), squeeze=False)
    for col, (genre, row) in enumerate(picks.iterrows()):
        image, _ = ds[int(row["index"])]
        heat, pred_idx, probs = cam(image)
        rgb = denormalize(image, config.IMAGENET_MEAN, config.IMAGENET_STD)
        axes[0, col].imshow(rgb)
        axes[0, col].set_title(f"true: {genre}", fontsize=9)
        axes[1, col].imshow(rgb)
        axes[1, col].imshow(heat, cmap="jet", alpha=0.45)
        axes[1, col].set_title(f"pred: {classes[pred_idx]} ({probs[pred_idx]:.0%})", fontsize=9)
        for r in range(2):
            axes[r, col].axis("off")
    plt.suptitle("Grad-CAM: regions that drive each prediction")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    p.add_argument("--checkpoint-dir", type=Path, default=config.CHECKPOINT_DIR)
    p.add_argument("--results-dir", type=Path, default=config.RESULTS_DIR)
    p.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = args.results_dir
    out.mkdir(parents=True, exist_ok=True)

    info = json.loads((args.checkpoint_dir / "model_info.json").read_text())
    classes = load_classes(args.data_dir)
    model = build_model(len(classes), info["arch"], pretrained=False).to(device)
    model.load_state_dict(torch.load(args.checkpoint_dir / "best.pt", map_location=device))

    train_df, test_df = load_split(args.data_dir, "train"), load_split(args.data_dir, "test")
    poster_dir = args.data_dir / "posters"
    probs, labels = predict(model, make_loader(test_df, poster_dir, False, args.batch_size, args.workers), device)
    preds = probs.argmax(1)

    # Overall accuracy vs. two baselines
    most_common = train_df["label"].mode()[0]
    metrics = dict(
        test_accuracy=float((preds == labels).mean()),
        baseline_most_common=float((test_df["label"] == most_common).mean()),
        baseline_random=1 / len(classes),
        most_common_genre=most_common,
        n_test=int(len(labels)),
    )
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    report = classification_report(labels, preds, labels=range(len(classes)), target_names=classes,
                                   output_dict=True, zero_division=0)
    pd.DataFrame(report).T.loc[classes].round(3).to_csv(out / "per_genre.csv")
    print(classification_report(labels, preds, labels=range(len(classes)), target_names=classes,
                                digits=3, zero_division=0))

    cm = plot_confusion(labels, preds, classes, out / "confusion_matrix.png")
    pairs = [(classes[i], classes[j], cm[i, j]) for i in range(len(classes))
             for j in range(len(classes)) if i != j]
    (pd.DataFrame(pairs, columns=["true", "predicted", "share"])
       .sort_values("share", ascending=False).head(10).round(3)
       .to_csv(out / "top_confusions.csv", index=False))

    if (out / "training_history.csv").exists():
        plot_learning_curves(out / "training_history.csv", out / "learning_curves.png",
                             info.get("head_epochs", config.HEAD_EPOCHS))

    plot_gradcam(model, test_df, poster_dir, classes, device, out / "gradcam_examples.png")

    pred_df = test_df.copy()
    pred_df["pred_label"] = [classes[i] for i in preds]
    pred_df["confidence"] = probs.max(1)
    for i, g in enumerate(classes):
        pred_df[f"prob_{g}"] = probs[:, i]
    pred_df.to_csv(out / "test_predictions.csv", index=False)
    print(f"Results saved to {out}/")


if __name__ == "__main__":
    main()
