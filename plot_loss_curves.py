import argparse
import csv
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


LOG_PATTERN = re.compile(r"epoch=(\d+)\s+train_loss=([-+0-9.eE]+)")


def parse_args():
    parser = argparse.ArgumentParser(description="Plot V0/V1/V2 train loss curves.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--v0-history", default="")
    parser.add_argument("--v1-history", default="")
    parser.add_argument("--v2-history", default="")
    parser.add_argument("--v0-log", default="")
    parser.add_argument("--v1-log", default="")
    parser.add_argument("--v2-log", default="")
    return parser.parse_args()


def read_history_csv(path):
    rows = []
    seen_epochs = set()
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epoch = int(row["epoch"])
            if epoch in seen_epochs:
                continue
            seen_epochs.add(epoch)
            rows.append((epoch, float(row["train_loss"])))
    return sorted(rows)


def read_log(path):
    rows = []
    with Path(path).open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            match = LOG_PATTERN.search(line)
            if match:
                rows.append((int(match.group(1)), float(match.group(2))))
    return rows


def load_curve(history_path, log_path):
    if history_path and Path(history_path).exists():
        return read_history_csv(history_path)
    if log_path and Path(log_path).exists():
        return read_log(log_path)
    return []


def write_summary(path, curves):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "epoch", "train_loss"])
        for name, rows in curves.items():
            for epoch, loss in rows:
                writer.writerow([name, epoch, loss])


def plot_single(path, name, rows):
    if not rows:
        return
    epochs = [epoch for epoch, _ in rows]
    losses = [loss for _, loss in rows]
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    ax.plot(epochs, losses, marker="o", linewidth=2)
    ax.set_title(f"{name} Train Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train loss")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_combined(path, curves):
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    for name, rows in curves.items():
        if not rows:
            continue
        epochs = [epoch for epoch, _ in rows]
        losses = [loss for _, loss in rows]
        ax.plot(epochs, losses, marker="o", linewidth=2, label=name)
    ax.set_title("Train Loss Comparison")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train loss")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    curves = {
        "V0 baseline": load_curve(args.v0_history, args.v0_log),
        "V1 twostage": load_curve(args.v1_history, args.v1_log),
        "V2 srssn": load_curve(args.v2_history, args.v2_log),
    }

    plot_single(output_dir / "v0_train_loss.png", "V0 baseline", curves["V0 baseline"])
    plot_single(output_dir / "v1_train_loss.png", "V1 twostage", curves["V1 twostage"])
    plot_single(output_dir / "v2_train_loss.png", "V2 srssn", curves["V2 srssn"])
    plot_combined(output_dir / "v0_v1_v2_train_loss_compare.png", curves)
    write_summary(output_dir / "train_loss_summary.csv", curves)

    for name, rows in curves.items():
        print(f"{name}: {len(rows)} epochs")
    print(f"saved loss plots to {output_dir}")


if __name__ == "__main__":
    main()
