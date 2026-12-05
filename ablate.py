"""
Feature ablations: train the same network on the same positions with different inputs and
compare test loss, to measure what each factor adds to outcome prediction.

    python ablate.py --data data --epochs 5 --seeds 0 1 2
    python ablate.py --configs board board+time board+skill board+skill+time+history

Default configs are cumulative: board -> +skill -> +time -> +history. Each (config, seed) run
saves its checkpoint and loss curve under --out; results.csv gets one row per run and runs
already in it are skipped, so an interrupted ablation resumes where it stopped.
At the end it writes summary.csv and ablation.png.

The main metric is test cross-entropy (lower is better): it rewards calibrated probabilities,
while accuracy barely moves when a feature mostly sharpens confidence.
"""
import argparse
import csv
import gc
import json
import os

import numpy as np
import torch

import train
from dataset import parse_features

DEFAULT_CONFIGS = ["board", "board+skill", "board+skill+time", "board+skill+time+history"]
FIELDS = ["features", "seed", "params", "test_loss", "test_acc", "recall_white_win",
          "recall_draw", "recall_black_win", "best_val_loss", "best_epoch",
          "baseline_majority_acc", "baseline_elo_acc", "epoch_train", "epoch_val",
          "test_mistake_loss", "test_moves_loss", "test_time_loss", "test_termination_loss",
          "test_total_loss"]
# Test losses summarized per config. Five-task runs (--tasks all) fill every column; outcome-only
# runs have only the result loss, and the other columns are left out of the summary.
TASK_COLUMNS = [("test_loss", "Result"), ("test_mistake_loss", "Mistake"), ("test_moves_loss", "Length"),
                ("test_time_loss", "Time"), ("test_termination_loss", "Ending"),
                ("test_total_loss", "Weighted total")]


def load_rows(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f))


def append_row(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: json.dumps(v) if isinstance(v, list) else v for k, v in row.items()})


def _values(rows, column):
    return [float(r[column]) for r in rows if r.get(column) not in (None, "", "None")]


def summarize(rows, configs):
    """Mean and std over seeds per config for every test loss, plus the change in each loss
    relative to board-only and to the previous config."""
    out = []
    for cfg in configs:
        rs = [r for r in rows if r["features"] == cfg]
        if not rs:
            continue
        s = {"features": cfg, "seeds": len(rs),
             "val_curve": np.mean([json.loads(r["epoch_val"]) for r in rs], axis=0)}
        for column in [c for c, _ in TASK_COLUMNS] + ["test_acc"]:
            v = np.array(_values(rs, column))
            s[column] = v.mean() if len(v) else None
            s[column + "_std"] = v.std(ddof=1) if len(v) > 1 else 0.0
        out.append(s)
    board = next((s for s in out if s["features"] == "board"), None)
    for i, s in enumerate(out):
        for column, _ in TASK_COLUMNS:
            ref, prev = (board or {}).get(column), out[i - 1].get(column) if i else None
            s[f"d_{column}_vs_board"] = s[column] - ref if None not in (s[column], ref) else None
            s[f"d_{column}_vs_prev"] = s[column] - prev if None not in (s[column], prev) else None
    # legacy names for the result loss
    for s in out:
        s["test_loss_std"] = s.get("test_loss_std", 0.0)
        s["d_loss_vs_board"], s["d_loss_vs_prev"] = s["d_test_loss_vs_board"], s["d_test_loss_vs_prev"]
    return out


def _fmt(v, signed=False):
    if v is None:
        return "---"
    return f"{v:+.4f}" if signed else f"{v:.4f}"


def print_summary(summary):
    columns = [(c, name) for c, name in TASK_COLUMNS if any(s[c] is not None for s in summary)]
    print("\n=== ABLATION SUMMARY (test set, mean over seeds; lower is better) ===")
    print(f"{'features':<28}{'seeds':>6}{'accuracy':>10}" + "".join(f"{name:>16}" for _, name in columns))
    for s in summary:
        acc = "---" if s["test_acc"] is None else f"{100 * s['test_acc']:.1f}%"
        print(f"{s['features']:<28}{s['seeds']:>6}{acc:>10}" + "".join(f"{_fmt(s[c]):>16}" for c, _ in columns))
    print("\nchange in test loss from the previous config (negative = the added input helped):")
    for s in summary[1:]:
        print(f"{s['features']:<34}" + "".join(f"{_fmt(s[f'd_{c}_vs_prev'], True):>16}" for c, _ in columns))
    if any(s["seeds"] > 1 for s in summary):
        print("seed std of the result loss: " + ", ".join(
            f"{s['features']} {s['test_loss_std']:.4f}" for s in summary))


def write_summary(summary, path):
    keys = ["features", "seeds", "test_acc", "test_acc_std"]
    for c, _ in TASK_COLUMNS:
        keys += [c, c + "_std", f"d_{c}_vs_board", f"d_{c}_vs_prev"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for s in summary:
            w.writerow([s.get(k) for k in keys])


def plot_summary(summary, path, show):
    import matplotlib
    if not show or (not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY")):
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    names = [s["features"] for s in summary]
    loss = [s["test_loss"] for s in summary]
    err = [s["test_loss_std"] for s in summary]
    ax1.bar(range(len(names)), loss, yerr=err, capsize=4, color="tab:blue")
    ax1.set_xticks(range(len(names)), names, rotation=20, ha="right")
    lo, hi = min(loss) - max(err + [0]), max(loss) + max(err + [0])
    pad = max((hi - lo) * 0.5, 0.005)
    ax1.set_ylim(lo - pad, hi + pad)  # losses are close together; don't start the axis at 0
    for i, v in enumerate(loss):
        ax1.text(i, lo - pad * 0.9, f"{v:.4f}", ha="center", va="bottom", fontsize=9, color="white")
    ax1.set_ylabel("test cross-entropy (lower is better)")
    ax1.set_title("Test loss by feature set")
    ax1.grid(axis="y", alpha=0.3)

    for s in summary:
        ax2.plot(np.arange(1, len(s["val_curve"]) + 1), s["val_curve"], "o-", label=s["features"])
    ax2.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax2.set_xlabel("epoch")
    ax2.set_ylabel("val cross-entropy (mean over seeds)")
    ax2.set_title("Validation loss")
    ax2.grid(alpha=0.3)
    ax2.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"saved ablation plot to {path}")
    if show and matplotlib.get_backend().lower() != "agg":
        plt.show()
    plt.close(fig)


def parse_args(argv=None):
    # Do not mistake train.py's --config for an abbreviation of --configs.
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                allow_abbrev=False)
    p.add_argument("--data", default=None,
                   help="override training data; otherwise use JSON or train.py's default")
    p.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS,
                   help="feature sets to compare, e.g. board board+skill board+skill+time")
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--out", default="ablations")
    p.add_argument("--no-show", action="store_true", help="save the summary plot without opening a window")
    return p.parse_known_args(argv)  # --config, --epochs, --lr, ... go to train.py


def main():
    a, train_extra = parse_args()

    configs = ["+".join(parse_features(c)) for c in a.configs]
    os.makedirs(a.out, exist_ok=True)
    results = os.path.join(a.out, "results.csv")
    done = {(r["features"], int(r["seed"])) for r in load_rows(results)}

    for cfg in configs:
        for seed in a.seeds:
            if (cfg, seed) in done:
                print(f"skip {cfg} seed {seed}: already in {results}")
                continue
            tag = f"{cfg}_s{seed}"
            print(f"\n##### {tag} #####")
            data_args = ["--data", a.data] if a.data is not None else []
            args = train.parse_args([*data_args, "--features", cfg, "--seed", str(seed),
                                     "--save", os.path.join(a.out, f"{tag}.pt"),
                                     "--plot", os.path.join(a.out, f"{tag}_loss.png"),
                                     "--no-show", *train_extra])
            append_row(results, train.run(args))
            gc.collect()
            torch.cuda.empty_cache()

    summary = summarize(load_rows(results), configs)
    print_summary(summary)
    write_summary(summary, os.path.join(a.out, "summary.csv"))
    plot_summary(summary, os.path.join(a.out, "ablation.png"), show=not a.no_show)


if __name__ == "__main__":
    main()
