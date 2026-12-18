"""Task 4: Generate training curves and baseline vs fine-tuned comparison plots from saved CSVs."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_training_curves(results_csv: Path, out_path: Path) -> None:
    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, (tr_col, val_col, title) in zip(
        [axes[0, 0], axes[0, 1], axes[1, 0]],
        [
            ("train/box_loss", "val/box_loss", "Box Loss"),
            ("train/cls_loss", "val/cls_loss", "Classification Loss"),
            ("train/dfl_loss", "val/dfl_loss", "Distribution Focal Loss (DFL)"),
        ],
    ):
        ax.plot(df["epoch"], df[tr_col], label="Train")
        ax.plot(df["epoch"], df[val_col], label="Val")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.legend()
        ax.grid(alpha=0.3)

    axes[1, 1].plot(df["epoch"], df["metrics/mAP50(B)"], label="Val mAP@0.5")
    axes[1, 1].plot(df["epoch"], df["metrics/mAP50-95(B)"], label="Val mAP@0.5:0.95")
    axes[1, 1].set_title("Validation mAP")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    plt.suptitle("YOLOv8s Fine-Tuning Curves on VisDrone2019-DET", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_comparison_bar(comparison_csv: Path, out_path: Path) -> None:
    df = pd.read_csv(comparison_csv)
    labels = ["Precision", "Recall", "mAP@0.5", "mAP@0.5:0.95"]
    base_vals = [df.iloc[0][c] for c in labels]
    ft_vals = [df.iloc[1][c] for c in labels]

    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 6))
    b1 = ax.bar(x - width / 2, base_vals, width, label="Baseline YOLOv8s", color="#5B8FF9")
    b2 = ax.bar(x + width / 2, ft_vals, width, label="Fine-Tuned YOLOv8s", color="#5AD8A6")

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(
            f"{h:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, h),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    ax.set_ylabel("Score")
    ax.set_title("Baseline vs Fine-Tuned YOLOv8s on VisDrone2019-DET Test Set", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(ft_vals) * 1.2 + 0.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate evaluation plots from saved CSVs")
    parser.add_argument("--results-csv", type=Path, default=Path("results/training_logs/results.csv"))
    parser.add_argument("--comparison-csv", type=Path, default=Path("results/metrics/comparison_table.csv"))
    parser.add_argument("--plots-dir", type=Path, default=Path("results/plots"))
    args = parser.parse_args()

    plot_training_curves(args.results_csv, args.plots_dir / "training_validation_curves.png")
    plot_comparison_bar(args.comparison_csv, args.plots_dir / "performance_comparison.png")
    print(f"Saved plots to {args.plots_dir}")


if __name__ == "__main__":
    main()
