"""Train on MNIST: python -m mlp.train"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from mlp.data import DATA_DIR, load_split
from mlp.network import ACTIVATIONS, MLP, SGD

VALIDATION_SIZE = 5000
# Fixed so that runs with different --seed values are compared on the same images.
SPLIT_SEED = 0


def split_validation(
    x: np.ndarray, y: np.ndarray, size: int = VALIDATION_SIZE
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (train_x, train_y, val_x, val_y)."""
    order = np.random.default_rng(SPLIT_SEED).permutation(len(x))
    val, train = order[:size], order[size:]
    return x[train], y[train], x[val], y[val]


def accuracy(model: MLP, x: np.ndarray, y: np.ndarray) -> float:
    """Fraction of rows whose argmax prediction matches the label."""
    return float((model.predict(x) == y).mean())


def fit(
    model: MLP,
    optimizer: SGD,
    train: tuple[np.ndarray, np.ndarray],
    val: tuple[np.ndarray, np.ndarray],
    epochs: int,
    batch_size: int,
    seed: int,
    out: Path,
) -> list[dict[str, float]]:
    """Train, keeping the weights of the best validation epoch in out."""
    x, y = train
    rng = np.random.default_rng(seed)
    history: list[dict[str, float]] = []
    best = -1.0
    for epoch in range(1, epochs + 1):
        order = rng.permutation(len(x))
        for start in range(0, len(x), batch_size):
            batch = order[start : start + batch_size]
            model.forward(x[batch])
            optimizer.step(model.backward(y[batch]))
        row = {
            "epoch": epoch,
            "train_loss": model.loss(x, y),
            "val_loss": model.loss(*val),
            "train_accuracy": accuracy(model, x, y),
            "val_accuracy": accuracy(model, *val),
        }
        if not np.isfinite(row["train_loss"]):
            raise FloatingPointError("loss is not finite; lower --lr")
        history.append(row)
        print(
            f"epoch {epoch:3d}  train loss {row['train_loss']:.4f}  "
            f"acc {row['train_accuracy']:.4f}  val loss {row['val_loss']:.4f}  "
            f"acc {row['val_accuracy']:.4f}",
            flush=True,
        )
        if row["val_accuracy"] > best:
            best = row["val_accuracy"]
            model.save(out)
    return history


def history_path(model_path: Path) -> Path:
    """Where the training history of a saved model lives."""
    return model_path.with_suffix(".history.json")


def build_parser() -> argparse.ArgumentParser:
    """Command line of the training script."""
    p = argparse.ArgumentParser(prog="python -m mlp.train", description="Train an MLP on MNIST.")
    p.add_argument("--layers", type=int, nargs="+", default=[784, 128, 64, 10])
    p.add_argument("--activation", choices=sorted(ACTIVATIONS), default="sigmoid")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, nargs="+", default=[0.3], help="one value or one per layer")
    p.add_argument(
        "--momentum", type=float, nargs="+", default=[0.9], help="one value or one per layer"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("weights/model.npz"))
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if args.layers[0] != 784 or args.layers[-1] != 10:
        parser.error("--layers must start with 784 and end with 10 for MNIST")
    model = MLP(args.layers, args.activation, seed=args.seed)
    try:
        optimizer = SGD(model, args.lr, args.momentum)
    except ValueError as error:
        parser.error(str(error))
    x, y, val_x, val_y = split_validation(*load_split("train", args.data_dir))
    print(f"train {len(x)}  validation {len(val_x)}")
    started = time.perf_counter()
    history = fit(
        model,
        optimizer,
        (x, y),
        (val_x, val_y),
        args.epochs,
        args.batch_size,
        args.seed,
        args.out,
    )
    seconds = time.perf_counter() - started
    best = max(history, key=lambda row: row["val_accuracy"])
    history_path(args.out).write_text(json.dumps(history, indent=1), encoding="utf-8")
    print(
        f"best epoch {best['epoch']}: train acc {best['train_accuracy']:.4f}, "
        f"val acc {best['val_accuracy']:.4f}; {seconds:.1f} s; saved {args.out}"
    )


if __name__ == "__main__":
    main()
