"""Score a saved model on the MNIST test set: python -m mlp.evaluate"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from mlp.data import DATA_DIR, load_split  # noqa: E402
from mlp.network import MLP  # noqa: E402
from mlp.train import history_path  # noqa: E402

TRAIN_COLOR = "#2a78d6"
VAL_COLOR = "#eb6834"


def confusion_matrix(labels: np.ndarray, predictions: np.ndarray, n_classes: int) -> np.ndarray:
    """Counts with true classes as rows and predicted classes as columns."""
    matrix = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(matrix, (labels, predictions), 1)
    return matrix


def per_class_table(matrix: np.ndarray) -> str:
    """Precision, recall and support for every class."""
    hits = np.diag(matrix)
    precision = hits / np.maximum(matrix.sum(axis=0), 1)
    recall = hits / np.maximum(matrix.sum(axis=1), 1)
    lines = ["class  precision  recall  support"]
    for i, (p, r, n) in enumerate(zip(precision, recall, matrix.sum(axis=1))):
        lines.append(f"{i:5d}  {p:9.4f}  {r:6.4f}  {n:7d}")
    return "\n".join(lines)


def plot_confusion(matrix: np.ndarray, path: Path) -> None:
    """Save the confusion matrix; colour is the share of each true class."""
    share = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for (i, j), count in np.ndenumerate(matrix):
        if count:
            color = "white" if share[i, j] > 0.5 else "black"
            ax.text(j, i, str(count), ha="center", va="center", color=color, fontsize=8)
    ticks = range(len(matrix))
    ax.set(xticks=ticks, yticks=ticks, xlabel="Predicted digit", ylabel="True digit")
    ax.set_title("MNIST test set confusion matrix (counts)")
    fig.colorbar(image, ax=ax, label="Share of true class", fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_history(history: list[dict[str, float]], path: Path) -> None:
    """Save loss and error curves for the training and validation images."""
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    panels = (
        (axes[0], "Cross-entropy loss", lambda row, split: row[f"{split}_loss"]),
        (axes[1], "Error rate (%)", lambda row, split: 100 * (1 - row[f"{split}_accuracy"])),
    )
    for ax, title, value in panels:
        for split, label, color in (
            ("train", "train", TRAIN_COLOR),
            ("val", "validation", VAL_COLOR),
        ):
            ax.plot(epochs, [value(r, split) for r in history], label=label, color=color, lw=2)
        ax.set(title=title, xlabel="Epoch")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point."""
    p = argparse.ArgumentParser(
        prog="python -m mlp.evaluate", description="Evaluate a saved model on the test set."
    )
    p.add_argument("--model", type=Path, default=Path("weights/model.npz"))
    p.add_argument("--docs-dir", type=Path, default=Path("docs"))
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = p.parse_args(argv)
    if not args.model.exists():
        p.error(f"{args.model} not found; run python -m mlp.train first")

    model = MLP.load(args.model)
    x, y = load_split("test", args.data_dir)
    predictions = model.predict(x)
    matrix = confusion_matrix(y, predictions, model.layer_sizes[-1])
    correct = int((predictions == y).sum())
    print(f"test accuracy {correct / len(y):.4f} ({correct}/{len(y)})\n")
    print(per_class_table(matrix))

    args.docs_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion(matrix, args.docs_dir / "confusion_matrix.png")
    history_file = history_path(args.model)
    if history_file.exists():
        history = json.loads(history_file.read_text(encoding="utf-8"))
        plot_history(history, args.docs_dir / "training_curve.png")
    else:
        print(f"no {history_file}; training curve skipped")


if __name__ == "__main__":
    main()
