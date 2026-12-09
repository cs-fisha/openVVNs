#!/usr/bin/env python3
"""Reproduce Figure 3 (TextVQA-500 alpha-ablation & matched-k high-norm sweep)
from the verified summary log `logs/fig3_fig4_data.json`."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "logs" / "fig3_fig4_data.json"
DEFAULT_OUT = ROOT / "assets" / "fig3_alpha_sweep.pdf"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    payload = json.loads(args.data.read_text(encoding="utf-8"))["fig3"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 8.6,
            "axes.titlesize": 10,
            "axes.labelsize": 9.2,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    orange, blue, green, charcoal, grid = "#D55E00", "#2F6B9A", "#2E7D32", "#4B5563", "#D7DCE2"
    alphas = [5e-5, 1e-4, 2e-4, 5e-4, 1e-3, 2e-3, 4e-3]
    ticklabels = [
        r"$5\!\times\!10^{-5}$",
        r"$10^{-4}$",
        r"$2\!\times\!10^{-4}$",
        r"$5\!\times\!10^{-4}$",
        r"$10^{-3}$",
        r"$2\!\times\!10^{-3}$",
        r"$4\!\times\!10^{-3}$",
    ]
    models = [
        ("qwen35_08b", "Qwen3.5-0.8B"),
        ("qwen35_2b", "Qwen3.5-2B"),
        ("qwen35_9b", "Qwen3.5-9B"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(7.08, 2.38), sharex=True, sharey=True)
    for idx, (ax, (mk, title)) in enumerate(zip(axes, models)):
        entry = payload[mk]
        base = float(entry["base"])
        blank = float(entry["blank"])
        pts = sorted(entry["points"], key=lambda x: x["alpha"])
        xs = np.array([p["alpha"] for p in pts], dtype=float)
        vital = np.array([p["vvn"] for p in pts], dtype=float)
        hnorm = np.array([p["highnorm"] for p in pts], dtype=float)
        rand_items = sorted((float(k), float(v)) for k, v in entry["rand_stop"].items())
        rx = [k for k, _ in rand_items]
        ry = [v for _, v in rand_items]

        ax.set_xscale("log")
        ax.set_xlim(4.2e-5, 4.8e-3)
        ax.set_ylim(0, 92)
        ax.axhline(base, color=charcoal, linestyle=(0, (2, 1.8)), linewidth=1.35, zorder=1)
        ax.axhline(blank, color=charcoal, linestyle=(0, (1, 2)), linewidth=1.0, zorder=1)
        ax.plot(
            xs, hnorm, color=green, linestyle="--", marker="^", markersize=3.5,
            markerfacecolor="white", markeredgewidth=0.9, linewidth=1.35,
            label="High-norm (matched $k$)", zorder=2,
        )
        ax.plot(
            rx, ry, color=blue, marker="s", markersize=4.2,
            markerfacecolor="white", markeredgewidth=1.1, linewidth=1.4,
            label="Random-off", zorder=3,
        )
        ax.plot(
            xs, vital, color=orange, marker="o", markersize=4.0,
            linewidth=1.8, label="Vital-off", zorder=4,
        )

        ax.text(0.025, base + 1.4, "Base", transform=ax.get_yaxis_transform(), color=charcoal, fontsize=7.2)
        ax.text(0.025, blank + 1.2, "Blank", transform=ax.get_yaxis_transform(), color=charcoal, fontsize=7.2)
        ax.set_title(title, pad=5, weight="bold")
        ax.set_xticks(alphas)
        ax.set_xticklabels(ticklabels, rotation=38, ha="right")
        ax.set_yticks([0, 20, 40, 60, 80])
        ax.grid(axis="y", color=grid, linewidth=0.55, alpha=0.85)
        ax.tick_params(axis="both", length=2.7, width=0.7)
        ax.tick_params(axis="y", labelleft=True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx == 0:
            ax.set_ylabel("Accuracy (%)")

    axes[1].set_xlabel(r"Pre-intersection budget $\alpha$")
    handles, labels = axes[0].get_legend_handles_labels()
    order = [2, 0, 1]
    fig.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=False,
        handlelength=1.8,
        columnspacing=1.3,
    )
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.28, top=0.78, wspace=0.25)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
