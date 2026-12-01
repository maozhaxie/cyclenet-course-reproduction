"""Pinned Electricity (ECL) consumption matrix and the LTSF chronological split."""
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

import numpy as np
import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ("https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/"
          "7f402f185cc2435b5e66aed13a3b560ed142e023/electricity/electricity.txt.gz")
SHA256 = "3c4c069588198c1fcc95cace7bb69c99922129edfd673b7286661dad20badefa"
N, C = 26304, 321
L = H = 96
BOUNDARIES = (0, int(N * 0.7), N - int(N * 0.2), N)
ANCHOR = "2012-01-01 00:00:00"


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def acquire(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            tmp = Path(out.name)
        try:
            with urlopen(SOURCE, timeout=180) as response, tmp.open("wb") as out:
                shutil.copyfileobj(response, out)
            if checksum(tmp) != SHA256:
                raise ValueError("Downloaded electricity.txt.gz failed SHA-256 verification")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    if checksum(path) != SHA256:
        raise ValueError(f"Wrong electricity.txt.gz bytes; expected SHA-256 {SHA256}")


class Electricity:
    def __init__(self, path):
        acquire(path)
        values = pd.read_csv(path, header=None, compression="gzip", dtype=np.float64).to_numpy()
        if values.shape != (N, C) or not np.isfinite(values).all():
            raise ValueError("Invalid ECL dimensions or measurements")
        self.mean = values[:BOUNDARIES[1]].mean(axis=0)
        self.std = values[:BOUNDARIES[1]].std(axis=0, ddof=0)
        scale = np.where(self.std > 0, self.std, 1)
        values -= self.mean
        values /= scale
        values = np.ascontiguousarray(values.T, dtype=np.float32)
        self.windows = torch.from_numpy(values).unfold(1, L, 1)
        # Precompute input-only moments; float64 prefix sums keep long-series
        # cancellation small, especially for flat consumption windows.
        means = np.empty((C, N - L + 1), np.float32)
        scales = np.empty_like(means)
        for j, row in enumerate(values):
            row64 = row.astype(np.float64)
            total = np.concatenate(([0.0], np.cumsum(row64)))
            total2 = np.concatenate(([0.0], np.cumsum(row64**2)))
            mu = (total[L:] - total[:-L]) / L
            variance = (total2[L:] - total2[:-L] - L * mu**2) / (L - 1)
            means[j] = mu
            scales[j] = np.sqrt(np.maximum(variance, 0) + 1e-5)
        self.means, self.scales = torch.from_numpy(means), torch.from_numpy(scales)
        self.dates = pd.date_range(ANCHOR, periods=N, freq="h")
        weekday = self.dates.dayofweek.to_numpy()
        hour = self.dates.hour.to_numpy()
        self.weekend = weekday >= 5
        self.channel_names = [str(i) for i in range(C - 1)] + ["OT"]
        self.phase_windows = {
            name: torch.as_tensor(phase, dtype=torch.int64).unfold(0, L + H, 1)
            for name, phase in {
                "daily": hour,
                "weekend": hour + 24 * self.weekend,
                # A fixed permutation of the upstream (absolute row + L) % 168
                # labels; all table rows start at zero and are free parameters.
                "weekly": 24 * weekday + hour,
            }.items()
        }
        self.starts = {
            split: torch.arange(max(0, lo - L), hi - L - H + 1)
            for split, lo, hi in zip(("train", "val", "test"), BOUNDARIES, BOUNDARIES[1:])
        }
        self.all_channels = torch.arange(C)

    def batch(self, starts, channels=None):
        channels = self.all_channels if channels is None else channels
        rows = starts[:, None]
        x = self.windows[channels, rows]
        y = self.windows[channels, rows + L]
        mean = self.means[channels, rows, None]
        scale = self.scales[channels, rows, None]
        return x, y, mean, scale

    def description(self):
        return {
            "data_url": SOURCE, "sha256": SHA256, "hours": N, "channels": C,
            "first_hour": str(self.dates[0]), "last_hour": str(self.dates[-1]),
            "calendar_anchor_source": "GluonTS LSTNet metadata; Monash electricity hourly",
            "date_field": "Reconstructed regular hourly index; the LSTNet gzip has no timestamps.",
            "weekly_table_phase": "24 * weekday (Monday=0) + hour; a fixed relabelling of Dataset_Custom's phase",
            "split_indices": list(BOUNDARIES),
            "split_windows": {k: len(v) for k, v in self.starts.items()},
            "first_target_time": {k: str(self.dates[int(v[0]) + L]) for k, v in self.starts.items()},
            "last_target_time": {k: str(self.dates[int(v[-1]) + L + H - 1]) for k, v in self.starts.items()},
            "constant_train_channels": int((self.std == 0).sum()),
            "means": self.mean.tolist(), "standard_deviations": self.std.tolist(),
        }
