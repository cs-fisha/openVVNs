#!/usr/bin/env python3
"""Reproduce Figure 4 (bidirectional VVN activation rescaling on TextVQA-500)
from the verified summary log `logs/fig3_fig4_data.json`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "logs" / "fig3_fig4_data.json"
DEFAULT_OUT = ROOT / "assets" / "fig4_rescaling.pdf"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    payload = json.loads(args.data.read_text(encoding="utf-8"))["fig4"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 8.5,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.7,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    orange, blue, gray, grid = "#C23B22", "#2F6FA3", "#4B5563", "#D7DCE2"
    factors = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 4.0]
    labels = ["0", ".25", ".5", ".75", "1", "1.25", "1.5", "1.75", "2", "4"]
    positions = np.arange(len(factors))
    models = [("qwen35_2b", "Qwen3.5-2B"), ("qwen35_9b", "Qwen3.5-9B")]

    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.42), sharey=True)
    for idx, (ax, (mk, title)) in enumerate(zip(axes, models)):
        entry = payload[mk]
        base = float(entry["base"])
        vital = np.array([float(entry["vital"][str(f)]) for f in factors], dtype=float)
        rand = np.array([float(entry["random"][str(f)]) for f in factors], dtype=float)
        drops = base - vital

        ax.bar(
            positions, drops, bottom=vital, width=0.48, color=orange, alpha=0.10,
            edgecolor="none", label="Loss from Base", zorder=1,
        )
        ax.plot(
            positions, vital, color=orange, marker="o", markersize=4.2,
            linewidth=1.8, label="Vital-scaled", zorder=3,
        )
        ax.plot(
            positions, rand, color=blue, linestyle=(0, (3, 2)), marker="s",
            markerfacecolor="white", markeredgecolor=blue, markeredgewidth=1.15,
            markersize=4.3, linewidth=1.25, label="Random-scaled", zorder=4,
        )
        ax.axhline(base, color=gray, linestyle=(0, (1.5, 1.5)), linewidth=2.2, label="Base", zorder=6)
        ax.set_title(title, pad=4, weight="bold")
        ax.set_xlim(-0.45, len(positions) - 0.55)
        ax.set_ylim(0, 92)
        ax.set_xticks(positions)
        ax.set_xticklabels(labels, rotation=30, ha="right")
        ax.set_xlabel(r"Scaling factor $r$")
        ax.grid(axis="y", color=grid, linewidth=0.55, alpha=0.8, zorder=0)
        ax.tick_params(axis="both", length=2.7, width=0.7)
        ax.tick_params(axis="y", labelleft=True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx == 0:
            ax.set_ylabel("Accuracy (%)")

    handles, legend_labels = axes[-1].get_legend_handles_labels()
    order = [3, 1, 2, 0]
    fig.legend(
        [handles[i] for i in order],
        [legend_labels[i] for i in order],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=False,
        handlelength=1.8,
        columnspacing=1.25,
        handletextpad=0.45,
    )
    fig.subplots_adjust(left=0.078, right=0.995, bottom=0.25, top=0.79, wspace=0.20)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
