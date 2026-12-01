"""Compare paired calendar-template experiments on ETTh1 and Electricity."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from block_analysis import (
    BLOCK_HOURS, BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, SEEDS, block_means,
    differences_from_records,
)


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("daily", "weekend", "weekly")
PAIRS = (("weekend", "daily"), ("weekly", "daily"), ("weekend", "weekly"))
LABELS = ("Daily\n24 slots", "Weekday / weekend\n48 slots", "Full week\n168 slots")


def load_tables(folder, name):
    data = pd.read_csv(folder / (name + ".csv"))
    data = data[data.model.isin(MODELS)].copy()
    data["seed"] = data.seed.astype(int)
    return data


def compare_dataset(name, folders):
    runs = pd.concat([load_tables(p, "metrics") for p in folders], ignore_index=True)
    expected = {(model, seed) for model in MODELS for seed in SEEDS}
    if len(runs) != len(expected) or set(zip(runs.model, runs.seed)) != expected:
        raise ValueError(f"{name}: expected one result per paired model and seed")
    rows = []
    for model in MODELS:
        part = runs[runs.model == model]
        rows.append(dict(dataset=name, model=model, runs=len(part),
                         parameters=int(part.parameters.iloc[0]), mse_mean=part.mse.mean(),
                         mse_sd=part.mse.std(), mae_mean=part.mae.mean(), mae_sd=part.mae.std()))
    records = pd.concat([load_tables(p, "origin_mse") for p in folders], ignore_index=True)
    records["origin"] = pd.to_datetime(records.origin)
    grouped = records.groupby(["model", "seed"]).mse.mean()
    np.testing.assert_allclose(grouped.sort_index(), runs.set_index(["model", "seed"]).mse.sort_index(),
                               rtol=1e-5, atol=1e-7)
    diff = differences_from_records(records, PAIRS)
    intervals = []
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for block in BLOCK_HOURS:
        samples = block_means(diff, block, rng)
        limits = np.quantile(samples, [.025, .975], axis=0)
        for i, (model, ref) in enumerate(PAIRS):
            intervals.append(dict(dataset=name, model=model, reference=ref, measure="MSE",
                                  mean_difference=diff[:, i].mean(), block_hours=block,
                                  origins=len(diff), draws=BOOTSTRAP_DRAWS, rng_seed=BOOTSTRAP_SEED,
                                  lower=limits[0, i], upper=limits[1, i]))
    return rows, intervals, runs


def plot_runs(experiments, dest):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.05))
    positions = np.arange(len(MODELS))
    for ax, (dataset, runs) in zip(axes, experiments):
        wide = runs.pivot(index="seed", columns="model", values="mse").loc[:, list(MODELS)]
        for _, row in wide.iterrows():
            ax.plot(positions, row, marker="o", lw=.9, ms=3, color="#9AAAB5", alpha=.8)
        ax.plot(positions, wide.mean(), marker="o", lw=2.0, ms=4.4, color="#00696E", label="3-seed mean")
        ax.set(title=dataset, xticks=positions, xticklabels=LABELS, ylabel="Test MSE")
        ax.tick_params(labelsize=8)
        ax.set_xlim(-.25, 2.25)
        ax.grid(axis="y", lw=.6, color="#DCE3E3")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    fig.tight_layout(w_pad=2)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=230, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--etth1", type=Path, default=ROOT / "results")
    parser.add_argument("--etth1-weekly", type=Path, default=ROOT / "results/etth1_weekly")
    parser.add_argument("--electricity", type=Path, default=ROOT / "results/electricity")
    parser.add_argument("--out", type=Path, default=ROOT / "results/template_comparison")
    parser.add_argument("--figure", type=Path, default=ROOT / "figures/template-comparison.png")
    args = parser.parse_args()
    summaries, intervals, experiments = [], [], []
    for name, folders in (("ETTh1", [args.etth1, args.etth1_weekly]),
                          ("Electricity", [args.electricity])):
        s, ci, runs = compare_dataset(name, folders)
        summaries.extend(s)
        intervals.extend(ci)
        experiments.append((name, runs))
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(args.out / "summary.csv", index=False)
    pd.DataFrame(intervals).to_csv(args.out / "block_intervals.csv", index=False)
    plot_runs(experiments, args.figure)


if __name__ == "__main__":
    main()
