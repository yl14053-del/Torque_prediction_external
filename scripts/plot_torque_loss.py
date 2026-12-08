#!/usr/bin/env python3
"""Plot train and validation loss from a torque estimator run's metrics.jsonl."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="training run directory")
    args = parser.parse_args()
    log = args.run / "metrics.jsonl"
    if not log.is_file():
        parser.error(f"missing {log}; metrics are written after each epoch")
    rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
    if not rows:
        parser.error(f"no completed epochs in {log}")
    epochs = [r["epoch"] for r in rows]
    train = [r["train_loss"] for r in rows]
    val = [r["val"]["loss_nm"] if "loss_nm" in r["val"] else r["val"]["normalized_loss"] for r in rows]
    best = min(range(len(val)), key=val.__getitem__)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.plot(epochs, train, "o-", color="#165993", label="Training")
    ax.plot(epochs, val, "s--", color="#b64e19", label="Validation")
    ax.scatter(epochs[best], val[best], s=130, marker="*", color="#b64e19",
               zorder=4, label=f"Best validation: {val[best]:.6f} (epoch {epochs[best]})")
    loss_name = rows[0].get("loss_name", "smooth_l1")
    label = {"smooth_l1": "Smooth L1", "log1p": "log1p"}[loss_name]
    unit = "Nm" if "loss_nm" in rows[0]["val"] else "normalized"
    ax.set(title="Torque estimator training", xlabel="Epoch", ylabel=f"{label} loss ({unit})")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    output = args.run / "loss_curve.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
