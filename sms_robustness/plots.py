"""Produce analysis figures from recorded outputs without retraining."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_results(run_dir):
    run_dir = Path(run_dir)
    destination = run_dir / "figures"
    destination.mkdir(exist_ok=True)
    histories = sorted((run_dir / "models").glob("cnn*/history.csv"))
    if histories:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
        for path in histories:
            history = pd.read_csv(path)
            for ax, field in zip(axes, ["training_loss", "validation_score"]):
                ax.plot(history.epoch, history[field], label=path.parent.name)
                ax.set_xlabel("Epoch")
                ax.set_ylabel(field.replace("_", " ").capitalize())
        axes[1].legend(fontsize=7)
        fig.savefig(destination / "training_curves.png", dpi=180)
        plt.close(fig)
    results = run_dir / "evaluation" / "metrics_per_seed.csv"
    if not results.exists():
        return
    frame = pd.read_csv(results)
    for scenario in ("spam_only", "all_messages"):
        data = frame[(frame.scenario == scenario) | (frame.scenario == "clean")]
        table = data.groupby(["variant", "condition"], sort=False).f1.mean().unstack(0)
        ax = table.plot(marker="o", figsize=(12, 5))
        ax.set_ylabel("Spam F1 (mean across neural training seeds)")
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Test condition")
        ax.tick_params(axis="x", labelrotation=25, labelsize=8)
        ax.figure.tight_layout()
        ax.figure.savefig(destination / f"robustness_{scenario}.png", dpi=180)
        plt.close(ax.figure)
    clean = frame[frame.condition == "clean"].groupby("variant")[["tn", "fp", "fn", "tp"]].mean()
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), constrained_layout=True)
    for ax, (name, row) in zip(axes.flat, clean.iterrows()):
        matrix = np.array([[row.tn, row.fp], [row.fn, row.tp]])
        ax.imshow(matrix, cmap="Blues")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, f"{value:.1f}", ha="center", va="center")
        ax.set_title(name, fontsize=10)
        ax.set_xticks([0, 1], ["Ham", "Spam"])
        ax.set_yticks([0, 1], ["Ham", "Spam"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
    for ax in axes.flat[len(clean):]:
        ax.axis("off")
    fig.suptitle("Clean test confusion matrices (neural counts averaged across seeds)")
    fig.savefig(destination / "confusion_matrices.png", dpi=180)
    plt.close(fig)
