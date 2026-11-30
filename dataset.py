"""ETTh1 acquisition, integrity checks and chronological forecasting windows."""
from datetime import timedelta
import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
import torch


DATA_URL = (
    "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/"
    "1d16c8f4f943005d613b5bc962e9eeb06058cf07/ETT-small/ETTh1.csv"
)
SHA256 = "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"
CHANNELS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
LOOKBACK = HORIZON = 96
BOUNDARIES = (0, 8640, 11520, 14400)


def ensure_csv(path):
    path = Path(path)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(DATA_URL, timeout=60) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != SHA256:
            raise ValueError("Downloaded ETTh1.csv did not match pinned SHA-256")
        path.write_bytes(content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Wrong ETTh1.csv content. Supply the exact upstream bytes.")


class ETTh1:
    def __init__(self, path):
        ensure_csv(path)
        frame = pd.read_csv(path, parse_dates=["date"])
        if frame.columns.tolist() != ["date", *CHANNELS]:
            raise ValueError("Unexpected feature order")
        if not frame.date.diff().iloc[1:].eq(timedelta(hours=1)).all():
            raise ValueError("ETTh1 has repeated or missing sample times")
        self.dates = frame.date
        values = frame[CHANNELS].to_numpy(dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("Non-finite observation")
        train = values[:BOUNDARIES[1]]
        self.mean, self.scale = train.mean(axis=0), train.std(axis=0, ddof=0)
        self.values = torch.tensor((values - self.mean) / self.scale, dtype=torch.float32)
        hours = frame.date.dt.hour.to_numpy()
        weekdays = frame.date.dt.weekday.to_numpy()
        self.weekend = weekdays >= 5
        self.phases = {
            "daily": torch.tensor(hours, dtype=torch.long),
            "weekend": torch.tensor(hours + 24 * self.weekend, dtype=torch.long),
            "tue_wed": torch.tensor(hours + 24 * np.isin(weekdays, [1, 2]), dtype=torch.long),
        }
        # unfold gives [start, channel, step]. Each target starts exactly L hours later.
        self.windows = self.values.unfold(0, LOOKBACK, 1)
        self.phase_windows = {
            name: indexes.unfold(0, LOOKBACK + HORIZON, 1) for name, indexes in self.phases.items()
        }
        self.starts = {
            split: torch.arange(max(0, left - LOOKBACK), right - LOOKBACK - HORIZON + 1)
            for split, left, right in zip(("train", "val", "test"), BOUNDARIES, BOUNDARIES[1:])
        }

    def batch(self, starts, name):
        keys = self.phase_windows[name][starts] if name in self.phases else None
        return self.windows[starts], self.windows[starts + LOOKBACK], keys

    def description(self):
        splits = {}
        for split, left, right in zip(self.starts, BOUNDARIES, BOUNDARIES[1:]):
            starts = self.starts[split]
            splits[split] = {
                "row_range_zero_based_half_open": [left, right], "windows": len(starts),
                "first_row_time": str(self.dates[left]), "last_row_time": str(self.dates[right - 1]),
                "first_target_time": str(self.dates[int(starts[0]) + LOOKBACK]),
            }
        return {
            "source": DATA_URL, "sha256": SHA256, "row_count": len(self.dates),
            "first_time": str(self.dates.iloc[0]), "last_time": str(self.dates.iloc[-1]),
            "unused_tail_rows": len(self.dates) - BOUNDARIES[-1], "channels": CHANNELS,
            "train_population_mean": self.mean.tolist(), "train_population_std": self.scale.tolist(),
            "hourly_regular": True, "finite": True, "splits": splits,
        }
