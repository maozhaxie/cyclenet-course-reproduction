"""Compare three published copies of the Electricity matrix and their time labels.

Pass the original compressed LSTNet matrix, the Monash Zenodo ZIP and the THUML
CSV. No network access is needed during the audit.
"""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


LSTNET_URL = (
    "https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/"
    "7f402f185cc2435b5e66aed13a3b560ed142e023/electricity/electricity.txt.gz"
)
MONASH_URL = "https://zenodo.org/records/4656140/files/electricity_hourly_dataset.zip"
THUML_URL = (
    "https://huggingface.co/datasets/thuml/Time-Series-Library/resolve/"
    "2b66e59ee19dac8f6f19fb5d4997f289fdfea357/electricity/electricity.csv"
)
EXPECTED_SHAPE = (26304, 321)
ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def read_monash(path):
    values, stamps = [], set()
    with ZipFile(path) as archive:
        with archive.open("electricity_hourly_dataset.tsf") as stream:
            for line in stream:
                if not line.startswith(b"T"):
                    continue
                label, stamp, numbers = line.rstrip().split(b":")
                if label != f"T{len(values) + 1}".encode("ascii"):
                    raise ValueError("Unexpected Monash channel order")
                stamps.add(stamp.decode("ascii"))
                values.append(np.fromstring(numbers, dtype=np.float64, sep=","))
    if len(stamps) != 1:
        raise ValueError("The Monash channels do not share one anchor")
    return np.stack(values, axis=1), stamps.pop()


def audit(lstnet, monash, thuml):
    original = pd.read_csv(lstnet, header=None, compression="gzip").to_numpy()
    archive, raw_anchor = read_monash(monash)
    benchmark = pd.read_csv(thuml, parse_dates=["date"])
    values = benchmark.drop(columns="date").to_numpy()
    if any(arr.shape != EXPECTED_SHAPE for arr in (original, archive, values)):
        raise ValueError("Unexpected Electricity matrix shape")
    if not np.array_equal(original, archive) or not np.array_equal(original, values):
        raise ValueError("Observation matrices differ in values or order")
    delta = benchmark.date.diff().iloc[1:]
    if not delta.eq(pd.Timedelta(hours=1)).all():
        raise ValueError("THUML time axis is discontinuous")
    monash_start = pd.to_datetime(raw_anchor, format="%Y-%m-%d %H-%M-%S")
    restored = pd.date_range(monash_start.floor("h"), periods=len(benchmark), freq="h")
    return {
        "source_files": {
            "lstnet_gzip": {"url": LSTNET_URL, "sha256": digest(lstnet)},
            "monash_zip": {"url": MONASH_URL, "sha256": digest(monash)},
            "thuml_csv": {"url": THUML_URL, "sha256": digest(thuml)},
        },
        "rows": int(original.shape[0]),
        "channels": int(original.shape[1]),
        "scalar_values_checked_per_pair": int(original.size),
        "lstnet_equals_monash_in_order": True,
        "lstnet_equals_thuml_in_order": True,
        "thuml_hourly_contiguous": True,
        "thuml_first_label": str(benchmark.date.iloc[0]),
        "thuml_last_label": str(benchmark.date.iloc[-1]),
        "monash_first_label_all_channels": raw_anchor,
        "restored_hour_bin_first": str(restored[0]),
        "restored_hour_bin_last": str(restored[-1]),
        "restored_first_weekday_monday_zero": int(restored[0].weekday()),
        "benchmark_first_weekday_monday_zero": int(benchmark.date.iloc[0].weekday()),
        "restoration": "Floor the shared Monash anchor to the hour, then add one hour per row.",
    }


def check_quarter_hour_sample(path, lstnet):
    """Accept the full UCI text or an excerpt with its original header and required rows."""
    clients = [f"MT_{i:03d}" for i in range(1, 12)]
    grid = pd.date_range("2012-01-01 00:00", periods=4 * 96, freq="15min")
    time_column = pd.read_csv(path, sep=";", nrows=0).columns[0]
    pieces = []
    for chunk in pd.read_csv(path, sep=";", decimal=",", usecols=[time_column, *clients],
                             parse_dates=[time_column], chunksize=8192):
        rows = chunk.set_index(time_column)
        pieces.append(rows.loc[grid[0]:grid[-1], clients])
        if rows.index[-1] >= grid[-1]:
            break
    sample = pd.concat(pieces)
    if not sample.index.equals(grid) or sample.isna().any().any():
        raise ValueError("Expected all 384 quarter-hour samples in chronological order")
    whole_hours = np.ceil(sample).resample("h", closed="left", label="left").sum().to_numpy()
    hourly = pd.read_csv(lstnet, header=None, compression="gzip", nrows=96,
                         usecols=list(range(len(clients)))).to_numpy()
    if not np.array_equal(whole_hours, hourly):
        raise ValueError("The UCI sample does not reproduce the first 96 benchmark hours")
    return {
        "quarter_hour_source": "https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014",
        "mirror_for_sample": (
            "https://huggingface.co/spaces/affine/Time_Series_Model/blob/"
            "348f6fc414995c08f0eacbde92e87324ec5de9bc/data/LD2011_2014.txt"
        ),
        "first_quarter_hour": str(grid[0]), "last_quarter_hour": str(grid[-1]),
        "quarter_hour_rows": len(grid), "hour_bins": len(hourly),
        "columns": clients, "matched_hourly_values": int(hourly.size),
        "aggregation_checked_on_sample": "Ceil each reading, sum within each left-closed clock hour.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for source in ("lstnet", "monash", "thuml"):
        parser.add_argument("--" + source, type=Path, required=True)
    parser.add_argument("--uci", type=Path, help="Optional original LD2011_2014.txt for a 96-hour spot check")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "calendar_audit.json")
    args = parser.parse_args()
    result = audit(args.lstnet, args.monash, args.thuml)
    if args.uci is not None:
        result["quarter_hour_crosscheck"] = check_quarter_hour_sample(args.uci, args.lstnet)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Checked {result['scalar_values_checked_per_pair']:,} values per pair.")


if __name__ == "__main__":
    main()
