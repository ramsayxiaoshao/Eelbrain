"""Combine controlled benchmark CSV files into one stable summary."""

from __future__ import annotations

import csv
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parent
RESULTS = DIRECTORY / "results"


def run() -> Path:
    rows = []
    for path in sorted(RESULTS.glob("controlled_targets*_threads*.csv")):
        with path.open(encoding="utf-8", newline="") as file:
            rows.extend(csv.DictReader(file))
    if not rows:
        raise RuntimeError("no controlled benchmark result files")
    rows.sort(key=lambda row: (int(row["n_targets"]), int(row["threads_requested"]), row["algorithm"]))
    output = RESULTS / "controlled_summary.csv"
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return output


if __name__ == "__main__":
    print(run())
