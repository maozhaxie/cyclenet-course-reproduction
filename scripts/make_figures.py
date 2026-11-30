"""Regenerate report figures from the saved test-set predictions and metrics."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
NAMES = {"linear": "Linear", "daily": "Daily CycleNet", "weekend": "Sat/Sun split",
         "tue_wed": "Tue/Wed split", "seasonal24": "Seasonal naive"}
COLORS = {"linear": "#737C82", "daily": "#007A78", "weekend": "#B65D26",
          "tue_wed": "#615494", "seasonal24": "#8D7560"}


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=230, bbox_inches="tight", pad_inches=.05, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "axes.labelcolor": "#283540",
                         "axes.edgecolor": "#86939A", "legend.frameon": False})
    leads = pd.read_csv(args.results / "by_lead.csv")
    means = leads.groupby(["model", "lead"]).mse.mean().unstack("model")
    fig, ax = plt.subplots(figsize=(7.0, 2.95))
    for name, ls in (("seasonal24", ":"), ("linear", "--"), ("weekend", "-."), ("daily", "-")):
        ax.plot(means.index, means[name], color=COLORS[name], ls=ls,
                lw=1.7, label=NAMES[name])
    ax.set(xlim=(1, 96), xlabel="Forecast lead (hours)", ylabel="MSE", xticks=[1, 12, 24, 36, 48, 60, 72, 84, 96])
    ax.grid(axis="y", color="#DCE3E3", lw=.65)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.2), columnspacing=1.0)
    save(fig, args.out / "lead-error.png")

    channels = pd.read_csv(args.results / "by_channel.csv")
    wide = channels.groupby(["channel", "model"]).mse.mean().unstack("model")
    order = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
    wide = wide.loc[order]
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    x = np.arange(len(order))
    for dx, name, hatch in ((-.19, "weekend", ""), (.19, "tue_wed", "//")):
        ax.bar(x + dx, wide[name] - wide.daily, width=.36,
               color=COLORS[name], edgecolor="white", hatch=hatch, label=NAMES[name])
    ax.set(ylabel="Change in MSE vs. daily CycleNet", xticks=x, xticklabels=order)
    ax.axhline(0, color="#303A3F", lw=.9)
    ax.grid(axis="y", color="#DCE3E3", lw=.65)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.18), ncol=2)
    save(fig, args.out / "channel-change.png")

    example = pd.read_csv(args.results / "example.csv")
    history = pd.read_csv(args.results / "example_history.csv")
    fixed = example.loc[example.seed.eq(2024)]
    actual = fixed.loc[fixed.model.eq("daily")].sort_values("lead")
    fig, ax = plt.subplots(figsize=(7.0, 3.1))
    ax.plot(np.arange(1-len(history), 1), history.ot_original, color="#24292D", lw=1.3, label="History")
    ax.plot(actual.lead, actual.true_ot_original, color="#24292D", lw=1.8, label="Observed future")
    for name, ls in (("daily", "-"), ("weekend", "--")):
        frame = fixed.loc[fixed.model.eq(name)].sort_values("lead")
        ax.plot(frame.lead, frame.pred_ot_original, ls=ls, lw=1.55, color=COLORS[name], label=NAMES[name])
    ax.axvline(.5, color="#69777C", lw=.9, ls=":")
    ax.set(xlabel="Hours relative to forecast origin", ylabel="Oil temperature (original scale)",
           xticks=[-95,-72,-48,-24,0,24,48,72,96], xlim=(-95,96))
    ax.grid(axis="y", color="#DCE3E3", lw=.65)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.2), ncol=4, columnspacing=.85)
    save(fig, args.out / "ot-example.png")


if __name__ == "__main__":
    main()
