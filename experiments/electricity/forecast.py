"""RCF/Linear on all ECL clients, with CPU-budgeted stochastic channel gradients."""
import argparse
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd
import torch

from data import C, H, L, ROOT, Electricity


SEEDS = (2024, 2025, 2026)
PHASES = {"daily": 24, "weekend": 48, "weekly": 168}
EPOCHS = 30
PATIENCE = 5
BATCH = 64
CHANNEL_BATCH = 16
EVAL_BATCH = 32
THREADS = 2


class Model(torch.nn.Module):
    def __init__(self, name):
        super().__init__()
        self.head = torch.nn.Linear(L, H)
        self.template = torch.nn.Parameter(torch.zeros(PHASES[name], C))

    def forward(self, x, mean, scale, keys, channels=None):
        if channels is None:
            cycle = self.template[keys].transpose(1, 2)
        else:
            cycle = self.template[keys[:, None, :], channels[:, :, None]]
        residual = (x - mean) / scale - cycle[..., :L]
        return (self.head(residual) + cycle[..., L:]) * scale + mean


def configure():
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


def atomic_save(state, file):
    temp = file.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(file)


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def csv_dump(path, frame):
    temp = path.with_suffix(".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


@torch.inference_mode()
def validate(data, name, model):
    total, count = 0.0, 0
    for starts in data.starts["val"].split(EVAL_BATCH):
        x, y, mean, scale = data.batch(starts)
        prediction = model(x, mean, scale, data.phase_windows[name][starts])
        total += float((prediction - y).square().sum(dtype=torch.float64))
        count += y.numel()
    return total / count


def batch_schedule(starts, seed, epoch):
    # The same seed and epoch generate identical window/channel pairs for all models.
    rng = torch.Generator().manual_seed(seed * 1000 + epoch)
    full_size = len(starts) // BATCH * BATCH
    selected = starts[torch.randperm(len(starts), generator=rng)[:full_size]]
    # Independent uniform offsets into one random permutation give each origin
    # 16 distinct channels, each with inclusion probability 16/321.
    order = torch.randperm(C, generator=rng)
    offsets = torch.randint(C, (full_size, 1), generator=rng)
    channels = order[(offsets + torch.arange(CHANNEL_BATCH)) % C]
    if torch.bincount(channels.flatten(), minlength=C).min().item() == 0:
        raise RuntimeError("Epoch did not sample all ECL channels")
    return zip(selected.split(BATCH), channels.split(BATCH))


def train(data, name, seed, out):
    torch.manual_seed(seed)
    model = Model(name)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    saved = out / ".resume" / f"{name}-{seed}.pt"
    weights = out / "weights" / saved.name
    history = []
    best = float("inf")
    best_epoch = 0
    if saved.is_file():
        state = torch.load(saved, weights_only=True)
        history, best, best_epoch = state["history"], state["best"], state["best_epoch"]
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
    start_time = time.perf_counter()
    for epoch in range(len(history) + 1, EPOCHS + 1):
        if len(history) - best_epoch >= PATIENCE:
            break
        tick = time.perf_counter()
        model.train()
        learning_rate = 0.01 * (0.8 ** max(epoch - 4, 0))
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        losses = []
        for starts, channels in batch_schedule(data.starts["train"], seed, epoch):
            x, y, mean, scale = data.batch(starts, channels)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(x, mean, scale, data.phase_windows[name][starts], channels)
            loss = torch.nn.functional.mse_loss(prediction, y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        model.eval()
        val = validate(data, name, model)
        history.append({"model": name, "seed": seed, "epoch": epoch, "lr": learning_rate,
                        "train_sampled_mse": float(np.mean(losses)), "val_mse": val})
        if val < best:
            best, best_epoch = val, epoch
            atomic_save(model.state_dict(), weights)
        atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "best": best, "best_epoch": best_epoch, "history": history}, saved)
        print(f"{name}/{seed} epoch {epoch:2d} val={val:.6f} best={best_epoch} "
              f"{time.perf_counter()-tick:.1f}s", flush=True)
    model.load_state_dict(torch.load(weights, weights_only=True))
    return model, history, best_epoch, time.perf_counter() - start_time


def row(key, squared, absolute, count):
    return {**key, "count": int(count), "mse": float(squared / count), "mae": float(absolute / count)}


@torch.inference_mode()
def evaluate(data, name, seed, model):
    model.eval()
    sums_ch = np.zeros((2, C), np.float64)
    sums_h = np.zeros((2, H), np.float64)
    sums_day = np.zeros((2, 2), np.float64)
    count_day = np.zeros(2, np.int64)
    per_origin = []
    times = []
    for starts in data.starts["test"].split(EVAL_BATCH):
        x, y, mean, scale = data.batch(starts)
        pred = model(x, mean, scale, data.phase_windows[name][starts])
        err = (pred - y).numpy()
        target_rows = starts.numpy()[:, None] + L + np.arange(H)
        masks = data.weekend[target_rows]
        n_weekend = masks.sum() * C
        count_day += [err.size - n_weekend, n_weekend]
        for k, error in enumerate((np.square(err), np.abs(err))):
            sums_ch[k] += error.sum(axis=(0, 2), dtype=np.float64)
            sums_h[k] += error.sum(axis=(0, 1), dtype=np.float64)
            by_target = error.sum(axis=1, dtype=np.float64)
            sums_day[k] += [by_target[~masks].sum(), by_target[masks].sum()]
            if k == 0:
                per_origin.extend(by_target.mean(axis=1) / C)
        times.extend(data.dates[starts.numpy() + L].astype(str))
    n = len(times)
    outputs = {
        "metrics": [row({}, *sums_h.sum(axis=1), n * C * H)],
        "by_channel": [row({"channel": data.channel_names[i]}, *sums_ch[:, i], n * H) for i in range(C)],
        "by_lead": [row({"lead": i + 1}, *sums_h[:, i], n * C) for i in range(H)],
        "by_day": [row({"target_day": label}, *sums_day[:, i], count_day[i])
                   for i, label in enumerate(("weekday", "weekend"))],
        "origin_mse": [{"origin": date, "mse": mse} for date, mse in zip(times, per_origin)],
    }
    return {key: pd.DataFrame([{"model": name, "seed": seed, **d} for d in records])
            for key, records in outputs.items()}


def parameters():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=ROOT / "data" / "electricity.txt.gz")
    p.add_argument("--out", type=Path, default=ROOT / "results" / "electricity")
    return p


def main():
    args = parameters().parse_args()
    configure()
    data = Electricity(args.data)
    out = args.out
    for folder in (out, out / "weights", out / ".resume"):
        folder.mkdir(parents=True, exist_ok=True)
    write_json(out / "dataset.json", data.description())
    write_json(out / "config.json", {
        "seed": SEEDS, "lookback": L, "horizon": H, "phases": PHASES, "epochs_max": EPOCHS,
        "patience": PATIENCE, "training_origins_per_batch": BATCH, "channels_per_origin": CHANNEL_BATCH,
        "total_channels": C, "complete_train_batches": len(data.starts["train"]) // BATCH,
        "validation": "all origins and all channels", "test": "all origins and all channels",
        "eval_batch_size": EVAL_BATCH, "cpu_threads": THREADS, "python": sys.version.split()[0],
        "platform": platform.system(), "architecture": platform.machine(),
        "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
    })
    all_runs = {k: [] for k in ("history", "metrics", "by_channel", "by_day", "by_lead", "origin_mse")}
    for seed in SEEDS:
        for name in PHASES:
            model, history, best_epoch, elapsed = train(data, name, seed, out)
            result = evaluate(data, name, seed, model)
            result["history"] = pd.DataFrame(history)
            result["metrics"] = result["metrics"].assign(
                parameters=sum(p.numel() for p in model.parameters()),
                best_epoch=best_epoch, epochs_run=len(history))
            print(f"Completed {name}/{seed} training session {elapsed:.1f}s; "
                  f"MSE={result['metrics'].mse.iat[0]:.6f}", flush=True)
            for key, frame in result.items():
                all_runs[key].append(frame)
                csv_dump(out / f"{key}.csv", pd.concat(all_runs[key], ignore_index=True))
    metrics = pd.concat(all_runs["metrics"], ignore_index=True)
    summary = metrics.groupby("model", sort=False).agg(
        runs=("seed", "count"), parameters=("parameters", "first"), mse_mean=("mse", "mean"),
        mae_mean=("mae", "mean"), mse_sd=("mse", "std"), mae_sd=("mae", "std")).reset_index()
    csv_dump(out / "summary.csv", summary)


if __name__ == "__main__":
    main()
