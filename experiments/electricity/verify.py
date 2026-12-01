"""Independently score all nine ECL checkpoints from their serialized weights."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data import C, H, L, ROOT, Electricity
from forecast import EVAL_BATCH, PHASES, SEEDS, Model, configure


@torch.inference_mode()
def score(data, model, name):
    per_origin = []
    for starts in data.starts["test"].split(EVAL_BATCH):
        x, y, _, _ = data.batch(starts)
        # Direct PyTorch window statistics independently check the training
        # entry point's precomputed input moments.
        mu = x.mean(dim=-1, keepdim=True)
        sigma = torch.sqrt(x.var(dim=-1, correction=1, keepdim=True) + 1e-5)
        phases = data.phase_windows[name][starts]
        qi = model.template[phases[:, :L]].transpose(1, 2)
        qo = model.template[phases[:, L:]].transpose(1, 2)
        forecast = (model.head((x - mu) / sigma - qi) + qo) * sigma + mu
        err = forecast - y
        per_origin.append(torch.stack([err.square().mean(dim=(1, 2), dtype=torch.float64),
                                       err.abs().mean(dim=(1, 2), dtype=torch.float64)], dim=-1).numpy())
    return np.concatenate(per_origin)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "electricity.txt.gz")
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "electricity")
    args = parser.parse_args()
    configure()
    data = Electricity(args.data)
    metrics = pd.read_csv(args.results / "metrics.csv").set_index(["model", "seed"], verify_integrity=True)
    summary = pd.read_csv(args.results / "summary.csv").set_index("model", verify_integrity=True)
    origin = pd.read_csv(args.results / "origin_mse.csv", parse_dates=["origin"])
    origin = origin.set_index(["model", "seed", "origin"], verify_integrity=True).sort_index()
    dates = data.dates[data.starts["test"].numpy() + L]
    if len(metrics) != 9 or len(summary) != 3 or len(origin) != 9 * len(dates):
        raise ValueError("Missing or unexpected ECL score rows")
    for name in PHASES:
        seeds = []
        for seed in SEEDS:
            model = Model(name)
            model.load_state_dict(torch.load(args.results / "weights" / f"{name}-{seed}.pt", weights_only=True))
            errors = score(data, model.eval(), name)
            expected = metrics.loc[(name, seed)]
            if int(expected["count"]) != len(dates) * C * H:
                raise ValueError(f"Invalid prediction count for {name}/{seed}")
            np.testing.assert_allclose(errors[:, 0], origin.loc[(name, seed), "mse"].loc[dates],
                                       rtol=1e-5, atol=1e-7)
            seeds.append(errors.mean(axis=0))
            np.testing.assert_allclose(seeds[-1], expected[["mse", "mae"]].to_numpy(),
                                       rtol=1e-5, atol=1e-7)
            print(f"{name}/{seed} MSE={seeds[-1][0]:.8f} MAE={seeds[-1][1]:.8f}", flush=True)
        stats = np.r_[np.mean(seeds, axis=0), np.std(seeds, axis=0, ddof=1)]
        np.testing.assert_allclose(stats, summary.loc[name, ["mse_mean", "mae_mean", "mse_sd", "mae_sd"]],
                                   rtol=1e-5, atol=1e-7)
    print(f"Verified 9 checkpoints, 3 summaries and {len(origin)} hourly origin MSEs.")


if __name__ == "__main__":
    main()
