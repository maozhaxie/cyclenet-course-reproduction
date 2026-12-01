"""Train or verify the seven-day calendar template on the original ETTh1 protocol."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dataset import CHANNELS, ETTh1, HORIZON, LOOKBACK
from run_experiment import ROOT, SEEDS, THREADS, evaluate, train, write_csv
from verify_results import compare, score


def add_weekly_keys(data):
    # Monday 00:00 is key 0, Sunday 23:00 is key 167. There are no future observations here.
    dates = data.dates.dt
    phases = torch.tensor((24 * dates.weekday + dates.hour).to_numpy(), dtype=torch.long)
    data.phases["weekly"] = phases
    data.phase_windows["weekly"] = phases.unfold(0, LOOKBACK + HORIZON, 1)


def train_weekly(data, out):
    weights = out / "weights"
    weights.mkdir(parents=True, exist_ok=True)
    rows, history = [], []
    for seed in SEEDS:
        model, epochs, best_epoch = train(data, "weekly", seed)
        torch.save(model.state_dict(), weights / f"weekly-{seed}.pt")
        metrics = evaluate(data, "weekly", model)["metrics"][0]
        rows.append({
            "model": "weekly", "seed": seed, **metrics, "parameters": sum(p.numel() for p in model.parameters()),
            "best_epoch": best_epoch, "epochs_run": len(epochs),
        })
        history.extend({"model": "weekly", "seed": seed, **e} for e in epochs)
        print(f"weekly seed={seed} best_epoch={best_epoch} MSE={metrics['mse']:.6f} "
              f"MAE={metrics['mae']:.6f}", flush=True)
    write_csv(out / "metrics.csv", rows)
    write_csv(out / "history.csv", history)
    frame = pd.DataFrame(rows)
    write_csv(out / "summary.csv", [{
        "model": "weekly", "runs": len(frame), "parameters": int(frame.parameters.iloc[0]),
        "mse_mean": frame.mse.mean(), "mae_mean": frame.mae.mean(),
        "mse_sd": frame.mse.std(ddof=1), "mae_sd": frame.mae.std(ddof=1),
    }])


def verify_weekly(data, out, write_origins=False):
    metrics = pd.read_csv(out / "metrics.csv").set_index("seed", verify_integrity=True)
    summary = pd.read_csv(out / "summary.csv").set_index("model", verify_integrity=True)
    origins = data.dates.iloc[data.starts["test"].numpy() + LOOKBACK].astype(str).to_numpy()
    params = (LOOKBACK + 1) * HORIZON + 168 * len(CHANNELS)
    if set(metrics.index) != set(SEEDS) or set(metrics.model) != {"weekly"}:
        raise ValueError("Unexpected model or seeds in metrics.csv")
    if not metrics.parameters.eq(params).all() or not metrics["count"].eq(len(origins) * HORIZON * len(CHANNELS)).all():
        raise ValueError("Unexpected parameter or observation count")
    if list(summary.index) != ["weekly"] or summary.loc["weekly", "runs"] != len(SEEDS):
        raise ValueError("Unexpected summary rows or seeds")
    per_seed, per_origin = [], []
    for seed in SEEDS:
        errors = score(data, "weekly", seed, out / "weights")
        actual = errors.mean(axis=0)
        compare(actual, metrics.loc[seed, ["mse", "mae"]].to_numpy(dtype=float), f"weekly/{seed}")
        per_seed.append(actual)
        per_origin.append(pd.DataFrame({"model": "weekly", "seed": seed, "origin": origins, "mse": errors[:, 0]}))
    for statistic, values in (("mean", np.mean(per_seed, axis=0)), ("sd", np.std(per_seed, axis=0, ddof=1))):
        compare(values, summary.loc["weekly", [f"mse_{statistic}", f"mae_{statistic}"]].to_numpy(dtype=float), statistic)
    exported = pd.concat(per_origin, ignore_index=True)
    origin_file = out / "origin_mse.csv"
    if write_origins:
        exported.to_csv(origin_file, index=False)
    else:
        saved = pd.read_csv(origin_file)
        pd.testing.assert_frame_equal(exported, saved, rtol=1e-5, atol=1e-7)
    print(f"Verified {len(SEEDS)} weekly checkpoints and {len(exported)} origin errors.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "ETTh1.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "etth1_weekly")
    parser.add_argument("--verify", action="store_true", help="Read and validate existing artifacts instead of training.")
    args = parser.parse_args()
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data = ETTh1(args.data)
    add_weekly_keys(data)
    if not args.verify:
        train_weekly(data, args.out)
    verify_weekly(data, args.out, write_origins=not args.verify)


if __name__ == "__main__":
    main()
