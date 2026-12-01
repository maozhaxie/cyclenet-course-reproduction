"""Paired circular moving-block percentile intervals for test-origin MSE differences.

Origins are hourly. Resample consecutive origins, retaining their overlapping-window
dependence within each block. At the right edge, continue from the first origin.
The interval concerns the observed test period, conditional on the three trained seeds.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PAIRS = (("daily", "linear"), ("weekend", "daily"), ("weekend", "tue_wed"))
SEEDS = (2024, 2025, 2026)
BLOCK_HOURS = (96, 168)
BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_SEED = 20261130
DEFAULT_RESULTS = Path(__file__).resolve().parents[1] / "results"


def paired_differences(path):
    records = pd.read_csv(path, parse_dates=["origin"])
    return differences_from_records(records, PAIRS)


def differences_from_records(records, pairs):
    models = {model for pair in pairs for model in pair}
    rows = records.loc[records["model"].isin(models)].copy()
    if not np.isfinite(rows["mse"]).all():
        raise ValueError("Non-finite MSE in the requested comparisons")
    # Pivot rejects duplicate origin/seed/model triples instead of averaging duplicates.
    scores = rows.pivot(index="origin", columns=["model", "seed"], values="mse").sort_index()
    expected = {(model, seed) for model in models for seed in SEEDS}
    if set(scores.columns) != expected or scores.isna().any().any():
        raise ValueError("Every hourly origin must contain each requested model and seed")
    gaps = scores.index.to_series().diff().iloc[1:]
    if scores.empty or scores.index.hasnans or not gaps.eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Origins must form one uninterrupted hourly series")

    differences = []
    for left, right in pairs:
        by_seed = scores[left].loc[:, list(SEEDS)] - scores[right].loc[:, list(SEEDS)]
        differences.append(by_seed.mean(axis=1).to_numpy())
    return np.column_stack(differences)


def block_means(differences, block, rng):
    n, comparisons = differences.shape
    if not 1 <= block <= n:
        raise ValueError("Block length must be between one and the number of origins")
    # All comparisons share the same draws. Each draw contains exactly n origins.
    k = (n + block - 1) // block
    tail = n - (k - 1) * block
    starts = rng.integers(0, n, size=(BOOTSTRAP_DRAWS, k))
    circular = np.concatenate([differences, differences[:block]])
    prefix = np.vstack([np.zeros((1, comparisons)), circular.cumsum(axis=0)])
    full_starts = starts[:, :-1]
    sums = (prefix[full_starts + block] - prefix[full_starts]).sum(axis=1)
    last_start = starts[:, -1]
    return (sums + prefix[last_start + tail] - prefix[last_start]) / n


def summarize(results_dir):
    differences = paired_differences(results_dir / "origin_mse.csv")
    points = differences.mean(axis=0)
    rows = []
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for block in BLOCK_HOURS:
        draws = block_means(differences, block, rng)
        low, high = np.quantile(draws, [0.025, 0.975], axis=0, method="linear")
        for i, (left, right) in enumerate(PAIRS):
            interval = "crosses_or_touches_zero"
            if high[i] < 0:
                interval = "below_zero"
            elif low[i] > 0:
                interval = "above_zero"
            rows.append({
                "first_model": left, "reference_model": right, "metric": "MSE",
                "difference_first_minus_reference": points[i],
                "block_hours": block, "origins": len(differences), "paired_seeds": len(SEEDS),
                "draws": BOOTSTRAP_DRAWS, "rng_seed": BOOTSTRAP_SEED,
                "percentile_2.5": low[i], "percentile_97.5": high[i], "interval_direction": interval,
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    result = summarize(args.results)
    out = args.results / "block_intervals.csv"
    result.to_csv(out, index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
