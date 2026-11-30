"""Reload every checkpoint, re-score the test split and export paired errors by origin."""
import argparse
import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from dataset import ETTh1, LOOKBACK
from model import LinearForecast, naive_forecast
from run_experiment import BASELINES, BATCH, LEARNED, ROOT, SEEDS, THREADS


def compare(actual, expected, description):
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7, err_msg=description)


@torch.inference_mode()
def compare_upstream(data, source):
    # Only accept the exact upstream model at commit d807e51 (raw file bytes).
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != "28e868d7d4211082e490ed9f19e323568e5fcd0a3beb29af78ce791bcaa31c05":
        raise ValueError("Upstream model did not match the pinned reference SHA-256")
    spec = importlib.util.spec_from_file_location("upstream_cyclenet", source)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    torch.manual_seed(12)
    local = LinearForecast("daily")
    local.template.normal_()
    ref = upstream.Model(SimpleNamespace(
        seq_len=LOOKBACK, pred_len=LOOKBACK, enc_in=len(data.mean), cycle=24,
        model_type="linear", d_model=256, use_revin=True,
    ))
    ref.model.load_state_dict(local.head.state_dict())
    ref.cycleQueue.data.copy_(local.template)
    starts = torch.tensor([0, 1, 23, 139, 8544, 11424, 14208])
    x, _, keys = data.batch(starts, "daily")
    reference = ref(x.transpose(1, 2), (starts + LOOKBACK) % 24).transpose(1, 2)
    estimate = local(x, keys)
    torch.testing.assert_close(estimate, reference, rtol=2e-6, atol=2e-6)
    print(f"Upstream forward parity at 7 window starts: max absolute error = "
          f"{(estimate - reference).abs().max().item():.9g}")


@torch.inference_mode()
def score(data, name, seed, weights_dir):
    if seed is None:
        model = None
    else:
        model = LinearForecast(name)
        state = torch.load(weights_dir / f"{name}-{seed}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval()
    origin_errors = []
    for starts in data.starts["test"].split(BATCH):
        x, target, keys = data.batch(starts, name)
        prediction = model(x, keys) if model is not None else naive_forecast(x, name)
        # Per forecast origin, average over H leads and all C channels.
        error = (prediction - target).double()
        origin_errors.append(torch.stack((
            error.square().mean(dim=(1, 2)), error.abs().mean(dim=(1, 2))
        ), dim=-1).numpy())
    return np.vstack(origin_errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "ETTh1.csv")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, help="Origin-level CSV (default: <results>/origin_mse.csv)")
    parser.add_argument("--upstream-model", type=Path, help="Optionally compare against the pinned upstream CycleNet.py")
    args = parser.parse_args()
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data = ETTh1(args.data)
    if args.upstream_model:
        compare_upstream(data, args.upstream_model)
    metrics = pd.read_csv(args.results / "metrics.csv", dtype={"seed": "Int64"})
    summary = pd.read_csv(args.results / "summary.csv").set_index("model", verify_integrity=True)
    starts = data.starts["test"].numpy() + LOOKBACK
    origins = data.dates.iloc[starts].astype(str).to_numpy()
    model_names = (*BASELINES, *LEARNED)
    if set(summary.index) != set(model_names) or len(metrics) != len(BASELINES) + len(LEARNED) * len(SEEDS):
        raise ValueError("Missing or unexpected rows in score tables")
    export = []
    for name in model_names:
        seed_means = []
        for seed in ((None,) if name in BASELINES else SEEDS):
            rows = metrics[metrics.model.eq(name) & (metrics.seed.isna() if seed is None else metrics.seed.eq(seed))]
            if len(rows) != 1:
                raise ValueError(f"Expected exactly one metric row for {name}/{seed}")
            errors = score(data, name, seed, args.results / "weights")
            actual = errors.mean(axis=0)
            compare(actual, rows[["mse", "mae"]].iloc[0].to_numpy(dtype=float), f"{name}/{seed}")
            seed_means.append(actual)
            if seed is not None:
                export.append(pd.DataFrame({"model": name, "seed": seed, "origin": origins, "mse": errors[:, 0]}))
        compare(np.mean(seed_means, axis=0), summary.loc[name, ["mse_mean", "mae_mean"]].to_numpy(dtype=float), name)
        if name in LEARNED:
            compare(np.std(seed_means, axis=0, ddof=1),
                    summary.loc[name, ["mse_sd", "mae_sd"]].to_numpy(dtype=float), f"{name} SD")
    output = args.output or args.results / "origin_mse.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    per_origin = pd.concat(export, ignore_index=True)
    per_origin.to_csv(output, index=False)
    print(f"Verified {len(metrics)} runs and {len(summary)} model summaries. Wrote {len(per_origin)} origin-level rows.")


if __name__ == "__main__":
    main()
