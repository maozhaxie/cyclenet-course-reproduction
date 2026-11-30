"""Run the pre-specified ETTh1 comparison on CPU; see README for setup."""
import argparse
import copy
import csv
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from dataset import CHANNELS, ETTh1, HORIZON, LOOKBACK
from model import LinearForecast, naive_forecast


ROOT = Path(__file__).resolve().parent
SEEDS = (2024, 2025, 2026)
LEARNED = ("linear", "daily", "weekend", "tue_wed")
BASELINES = ("persistence", "seasonal24")
BATCH = 256
MAX_EPOCHS = 30
PATIENCE = 5
LR = 0.01
THREADS = 2


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


@torch.inference_mode()
def validation_mse(model, data, name):
    error, count = 0.0, 0
    for starts in data.starts["val"].split(BATCH):
        x, target, keys = data.batch(starts, name)
        error += float((model(x, keys) - target).square().sum(dtype=torch.float64))
        count += target.numel()
    return error / count


def train(data, name, seed):
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    model = LinearForecast(name)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    starts = data.starts["train"]
    best, best_epoch, best_state = float("inf"), 0, None
    history = []
    for epoch in range(1, MAX_EPOCHS + 1):
        # Upstream calls its type3 scheduler after each epoch.
        lr = LR * 0.8 ** max(0, epoch - 4)
        for group in optimizer.param_groups:
            group["lr"] = lr
        order = starts[torch.randperm(len(starts), generator=rng)]
        order = order[: (len(order) // BATCH) * BATCH]
        batch_losses = []
        model.train()
        for indexes in order.split(BATCH):
            x, target, keys = data.batch(indexes, name)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x, keys), target)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())
        model.eval()
        val = validation_mse(model, data, name)
        history.append({"epoch": epoch, "lr": lr, "train_mse": np.mean(batch_losses).item(), "val_mse": val})
        if val < best:
            best, best_epoch, best_state = val, epoch, copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    return model, history, best_epoch


def error_row(group, squared, absolute):
    return {**group, "count": squared.size, "mse": float(squared.mean()), "mae": float(absolute.mean())}


@torch.inference_mode()
def evaluate(data, name, model=None):
    all_errors, first_prediction = [], None
    for starts in data.starts["test"].split(BATCH):
        x, target, keys = data.batch(starts, name)
        prediction = naive_forecast(x, name) if model is None else model(x, keys)
        if first_prediction is None:
            first_prediction = prediction[0, -1].detach().numpy().copy()
        all_errors.append((prediction - target).numpy())
    errors = np.concatenate(all_errors).astype(np.float64)
    absolute, squared = np.abs(errors), np.square(errors)
    main = error_row({}, squared, absolute)
    by_channel = [
        error_row({"channel": channel}, squared[:, j], absolute[:, j]) for j, channel in enumerate(CHANNELS)
    ]
    by_lead = [
        error_row({"lead": h + 1}, squared[:, :, h], absolute[:, :, h]) for h in range(HORIZON)
    ]
    positions = data.starts["test"].numpy()[:, None] + LOOKBACK + np.arange(HORIZON)
    weekend = data.weekend[positions]
    by_day = [
        error_row({"target_day": label}, squared.transpose(0, 2, 1)[mask], absolute.transpose(0, 2, 1)[mask])
        for label, mask in (("weekday", ~weekend), ("weekend", weekend))
    ]
    sample_start = int(positions[0, 0])
    true_ot = data.values[sample_start:sample_start + HORIZON, -1].numpy()
    sample = [{
        "lead": h + 1, "target_time": str(data.dates[sample_start + h]),
        "true_ot_z": float(true_ot[h]), "pred_ot_z": float(first_prediction[h]),
        "true_ot_original": float(true_ot[h] * data.scale[-1] + data.mean[-1]),
        "pred_ot_original": float(first_prediction[h] * data.scale[-1] + data.mean[-1]),
    } for h in range(HORIZON)]
    return {"metrics": [main], "by_channel": by_channel, "by_lead": by_lead, "by_day": by_day, "example": sample}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "ETTh1.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data = ETTh1(args.data)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    weights = out / "weights"
    weights.mkdir(exist_ok=True)
    write_json(out / "dataset.json", data.description())
    write_json(out / "environment.json", {
        "python": sys.version.split()[0], "os": platform.system(), "os_release": platform.release(),
        "arch": platform.machine(), "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
        "device": "cpu", "intra_op_threads": THREADS, "inter_op_threads": 1,
        "deterministic_algorithms": True,
    })
    accum = {key: [] for key in ("metrics", "by_channel", "by_lead", "by_day", "example", "history")}
    tasks = [(name, None) for name in BASELINES] + [(name, seed) for seed in SEEDS for name in LEARNED]
    for name, seed in tasks:
        tag = {"model": name, "seed": seed if seed is not None else ""}
        if seed is None:
            model, history, best_epoch, params = None, [], "", 0
        else:
            model, history, best_epoch = train(data, name, seed)
            params = sum(p.numel() for p in model.parameters())
            torch.save(model.state_dict(), weights / f"{name}-{seed}.pt")
        result = evaluate(data, name, model)
        main_row = result["metrics"][0]
        main_row.update({"parameters": params, "best_epoch": best_epoch, "epochs_run": len(history)})
        result["history"] = history
        for key, rows in result.items():
            accum[key].extend({**tag, **row} for row in rows)
            if accum[key]:
                write_csv(out / f"{key}.csv", accum[key])
        print(f"{name:12s} {str(seed):5s} best={str(best_epoch):>2}  "
              f"MSE={main_row['mse']:.6f}  MAE={main_row['mae']:.6f}", flush=True)
    start = int(data.starts["test"][0])
    write_csv(out / "example_history.csv", [
        {"time": str(data.dates[t]), "ot_z": float(data.values[t, -1]),
         "ot_original": float(data.values[t, -1] * data.scale[-1] + data.mean[-1])}
        for t in range(start, start + LOOKBACK)
    ])
    frame = pd.DataFrame(accum["metrics"])
    summary = []
    for name in (*BASELINES, *LEARNED):
        part = frame.loc[frame.model.eq(name)]
        summary.append({
            "model": name, "runs": len(part), "parameters": int(part.parameters.iloc[0]),
            "mse_mean": part.mse.mean(), "mae_mean": part.mae.mean(),
            "mse_sd": part.mse.std(ddof=1) if len(part) > 1 else "",
            "mae_sd": part.mae.std(ddof=1) if len(part) > 1 else "",
        })
    write_csv(out / "summary.csv", summary)


if __name__ == "__main__":
    main()
