"""Draw the three ETTh1 figures from saved predictions and grouped errors."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from figure_style import configure, save
from matplotlib import pyplot as plt


ROOT = Path(__file__).resolve().parents[1]


def plot_leads(results, out, cn):
    data = pd.read_csv(results / "by_lead.csv")
    means = data.groupby(["model", "lead"]).mse.mean().unstack("model")
    series = [
        ("seasonal24", "昨日同期", "Seasonal naive", ":", None),
        ("linear", "无模板", "No template", "--", "x"),
        ("weekend", "周末分组", "Sat/Sun split", "-.", "s"),
        ("daily", "共享日模板", "Daily", "-", "o"),
    ]
    fig, ax = plt.subplots(figsize=(7.0, 3.15))
    for i, (key, label, en, line, marker) in enumerate(series):
        ax.plot(means.index, means[key], color="black", lw=1.05, ls=line, marker=marker,
                mfc="white", ms=4.0, mew=.8, markevery=(i * 2, 9), label=label if cn else en)
    ax.set(xlim=(1, 96), xlabel="预测提前量（小时）" if cn else "Forecast lead (hours)",
           ylabel="均方误差" if cn else "MSE", xticks=[1, 12, 24, 36, 48, 60, 72, 84, 96])
    ax.grid(axis="y", color=".87", lw=.5)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(.5, 1.005), columnspacing=1.5)
    save(fig, out / "lead-error.png")


def plot_channels(results, out, cn):
    data = pd.read_csv(results / "by_channel.csv")
    wide = data.groupby(["channel", "model"]).mse.mean().unstack("model")
    order = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
    wide = wide.loc[order]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(7, 2.9))
    ax.bar(x - .19, wide.weekend - wide.daily, width=.37, color=".75", edgecolor="black",
           lw=.7, label="周六、周日分组" if cn else "Sat/Sun split")
    ax.bar(x + .19, wide.tue_wed - wide.daily, width=.37, color="white", edgecolor="black",
           lw=.7, hatch="////", label="周二、周三分组" if cn else "Tue/Wed split")
    ax.set(ylabel="相对日模板的 MSE 差值" if cn else "MSE change from daily",
           xticks=x, xticklabels=order, ylim=(-.003, .020))
    ax.axhline(0, color="black", lw=.75)
    ax.grid(axis="y", color=".87", lw=.5)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=2)
    save(fig, out / "channel-change.png")


def plot_temperature(results, out, cn):
    forecasts = pd.read_csv(results / "example.csv")
    history = pd.read_csv(results / "example_history.csv")
    window = forecasts.loc[forecasts.seed.eq(2024)]
    daily = window.loc[window.model.eq("daily")].sort_values("lead")
    weekend = window.loc[window.model.eq("weekend")].sort_values("lead")
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(np.arange(1-len(history), 1), history.ot_original, color=".35",
            lw=1.15, label="历史观测" if cn else "History")
    ax.plot(daily.lead, daily.true_ot_original, color="black", lw=1.35,
            label="未来实测" if cn else "Observed future")
    for frame, lab, line, marker in (
        (daily, "共享日模板" if cn else "Daily", "--", "o"),
        (weekend, "周末分组" if cn else "Sat/Sun split", ":", "s"),
    ):
        ax.plot(frame.lead, frame.pred_ot_original, ls=line, marker=marker, ms=3.5,
                markevery=8, mfc="white", mew=.7, color="black", lw=1.05, label=lab)
    ax.axvline(.5, color=".4", lw=.9, ls="-.")
    ax.set(xlabel="相对最后一个历史点的时间（小时）" if cn else "Hours from last observation",
           ylabel="油温（原始尺度）" if cn else "Oil temperature", xlim=(-95, 96),
           xticks=[-95, -72, -48, -24, 0, 24, 48, 72, 96])
    ax.grid(axis="y", color=".87", lw=.5)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.005), ncol=4, columnspacing=1.25)
    save(fig, out / "ot-example.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    cn = configure()
    plot_leads(args.results, args.out, cn)
    plot_channels(args.results, args.out, cn)
    plot_temperature(args.results, args.out, cn)


if __name__ == "__main__":
    main()
