"""Replot the benchmark from the saved numerical outputs."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmark import METHODS, PATTERNS, SIGMAS

LABELS = {"zero_fill": "Zero-fill", "quadratic": "Quadratic", "tv": "Total variation",
          "reference": "Reference"}
COLORS = {"zero_fill": "#a64c27", "quadratic": "#70648d", "tv": "#007d82"}
INK = "#13304b"


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def save(fig, path):
    fig.savefig(path, dpi=185, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def gallery(output, raw=False):
    prefix = "raw_" if raw else ""
    with np.load(output / f"{prefix}example.npz") as example:
        reference = np.abs(example["reference"])
        vmax = np.quantile(reference, 0.995) if raw else 1.0
        fig, axes = plt.subplots(2, 4, figsize=(10, 5), layout="constrained")
        for col, method in enumerate(("reference", *METHODS)):
            ax = axes[0, col]
            image = np.abs(example[method])
            ax.imshow(image, cmap="gray", vmin=0, vmax=vmax)
            ax.set_title(LABELS[method], color=INK)
            if col:
                heat = axes[1, col].imshow(np.abs(image-reference)/vmax, cmap="magma",
                                           vmin=0, vmax=0.35)
        if not raw:
            axes[1, 0].imshow(np.log1p(np.abs(example["kspace"])), cmap="gray")
            axes[1, 0].set_title("Sampled k-space", color=INK)
        for ax in axes.ravel():
            ax.set_axis_off()
        fig.colorbar(heat, ax=axes[1, 1:], shrink=0.76, extend="max",
                     label="Absolute error / display maximum")
        save(fig, output / f"{prefix}gallery.png")


def effects(output):
    rows = read_csv(output / "paired_effects.csv")
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 5.2), sharex=True, sharey=True,
                            layout="constrained")
    for row_index, rate in enumerate((2, 4)):
        for col_index, pattern in enumerate(PATTERNS):
            ax = axes[row_index, col_index]
            ax.axhline(0, color="#9aa7ad", linewidth=1)
            for method in METHODS[1:]:
                subset = [r for r in rows if int(r["rate"]) == rate
                          and r["pattern"] == pattern and r["method"] == method]
                mean = np.array([float(r["mean_delta_nrmse"]) for r in subset])
                lower = np.array([float(r["ci_low"]) for r in subset])
                upper = np.array([float(r["ci_high"]) for r in subset])
                ax.errorbar(SIGMAS, mean, yerr=[mean-lower, upper-mean], marker="o",
                            capsize=3, label=LABELS[method], color=COLORS[method])
            ax.set_title(f"R = {rate} · {pattern.replace('_', ' ')}", color=INK)
            ax.set_xticks(SIGMAS)
    axes[0, 0].legend(frameon=False)
    fig.supxlabel("Complex k-space noise RMS (unit-peak phantom)")
    fig.supylabel("Change in NRMSE vs zero-fill")
    save(fig, output / "paired_effects.png")


def tradeoff(output):
    rows = read_csv(output / "summary.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), layout="constrained")
    labels = {"repeat_noise_rms": "Complex repeat noise RMS",
              "edge_width_px": "10–90% vertical edge width (pixels)",
              "one_pixel_contrast_ratio": "One-pixel bar contrast / reference"}
    for ax, (metric, label) in zip(axes, labels.items()):
        for method in METHODS:
            values = [float(r["mean"]) for r in rows if int(r["rate"]) == 4
                      and r["pattern"] == "variable_density" and r["method"] == method
                      and r["metric"] == metric]
            ax.plot(SIGMAS, values, "o-", label=LABELS[method], color=COLORS[method])
        ax.set_title(label, fontsize=9, color=INK)
        ax.set_xticks(SIGMAS)
    axes[1].axhline(0.8, color="#9aa7ad", linestyle="--")
    axes[2].axhline(1, color="#9aa7ad", linestyle="--")
    axes[0].legend(frameon=False, fontsize=8)
    fig.supxlabel("Complex k-space noise RMS · R = 4 · variable density")
    save(fig, output / "tradeoff.png")


def convergence(output):
    rows = read_csv(output / "convergence.csv")
    fig, ax = plt.subplots(figsize=(6, 2.9), layout="constrained")
    ax.plot([int(r["iteration"]) for r in rows],
            [float(r["objective"]) for r in rows], color=COLORS["tv"])
    ax.axvline(240, color="#9aa7ad", linestyle="--", label="Benchmark budget")
    ax.set(xlabel="Primal–dual iteration", ylabel="TV objective", yscale="log")
    ax.legend(frameon=False)
    save(fig, output / "convergence.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    gallery(args.out)
    effects(args.out)
    tradeoff(args.out)
    convergence(args.out)
    if (args.out / "raw_example.npz").exists():
        gallery(args.out, raw=True)
