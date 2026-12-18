"""Recompute published predictions and paired intervals without changing results/."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
PUBLISHED = ROOT / "results"


def run(script, *arguments):
    subprocess.run([sys.executable, str(ROOT / script), *map(str, arguments)], cwd=ROOT, check=True)


def same_csv(recomputed, reference):
    actual = pd.read_csv(recomputed)
    expected = pd.read_csv(reference)
    pd.testing.assert_frame_equal(actual, expected, check_exact=False, rtol=1e-5, atol=1e-7)


def check_day_groups(folder):
    daily = pd.read_csv(folder / "by_day.csv")
    runs = pd.read_csv(folder / "metrics.csv")
    for frame in (daily, runs):
        frame["seed"] = frame.seed.fillna(-1).astype(int)
    keys = ["model", "seed"]
    runs = runs.set_index(keys, verify_integrity=True).sort_index()
    groups = daily.set_index([*keys, "target_day"], verify_integrity=True)
    if set(daily.target_day) != {"weekday", "weekend"} or len(groups) != 2 * len(runs):
        raise ValueError("Every run must contain both day types")
    totals = daily.groupby(keys)["count"].sum()
    pd.testing.assert_series_equal(totals, runs["count"])
    for metric in ("mse", "mae"):
        weighted = daily.assign(total=daily["count"] * daily[metric]).groupby(keys).total.sum()
        np.testing.assert_allclose(weighted / totals, runs[metric], rtol=1e-5, atol=1e-7)
    by_type = daily.groupby(["model", "target_day"]).mse.mean().unstack()
    counts = daily.loc[daily.model.eq("daily")].groupby("target_day")["count"].sum()
    changes = (by_type.loc["weekend"] - by_type.loc["daily"]) * counts
    if changes.sum() != 0:
        print(f"{folder.name}: weekend share of signed MSE change = "
              f"{changes['weekend'] / changes.sum():.2%}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables-only", action="store_true", help="Skip model scoring and check statistics.")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        if args.tables_only:
            shutil.copyfile(PUBLISHED / "origin_mse.csv", work / "origin_mse.csv")
        else:
            run("verify_results.py", "--output", work / "origin_mse.csv")
            same_csv(work / "origin_mse.csv", PUBLISHED / "origin_mse.csv")
            run("etth1_weekly.py", "--verify")
            run("experiments/electricity/verify.py")
        check_day_groups(PUBLISHED)
        check_day_groups(PUBLISHED / "electricity")
        run("scripts/block_analysis.py", "--results", work)
        same_csv(work / "block_intervals.csv", PUBLISHED / "block_intervals.csv")
        run("scripts/compare_templates.py", "--out", work / "paired", "--no-figure")
        for name in ("summary.csv", "block_intervals.csv"):
            same_csv(work / "paired" / name, PUBLISHED / "template_comparison" / name)
        print("Passed: 6 paired model summaries, 18 block intervals and both day-type decompositions.")
        if not args.tables_only:
            print("Passed: 24 checkpoints, 2 deterministic baselines and 88,260 origin errors.")


if __name__ == "__main__":
    main()
