"""Aggregate the latest valid real-MEG runs without overwriting run folders."""

from __future__ import annotations

import csv
import json
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
RESULTS = REPOSITORY_ROOT / "benchmarks" / "gram_boosting" / "results"


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def _valid_run(path: Path) -> tuple[int, dict] | None:
    metadata_path = path / "experiment_metadata.json"
    summary_path = path / "benchmark_summary.csv"
    if not metadata_path.is_file() or not summary_path.is_file():
        return None
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    equivalence = metadata.get("equivalence", {})
    if equivalence.get("max_abs_weight_difference_shared", 1.0) > 1e-10:
        return None
    rows = _read_csv(summary_path)
    if not rows:
        return None
    if any(row["algorithm"] == "optimized_gram_l2" for row in rows):
        if equivalence.get("max_abs_weight_difference_optimized", 1.0) > 1e-10:
            return None
        if not equivalence.get("path_agreement_optimized", False):
            return None
        if not equivalence.get("failure_agreement_optimized", False):
            return None
    return int(rows[0]["n_targets"]), {"path": path, "metadata": metadata, "rows": rows}


def run() -> list[dict]:
    latest = {}
    for path in sorted(RESULTS.glob("real_sub01_story1_targets*_*")):
        valid = _valid_run(path)
        if valid is not None:
            n_targets, data = valid
            latest[n_targets] = data
    if not latest:
        raise RuntimeError("no valid real-MEG benchmark runs")

    output_rows = []
    sources = {}
    for n_targets, run in sorted(latest.items()):
        sources[n_targets] = str(run["path"])
        rows = run["rows"]
        original = next(row for row in rows if row["algorithm"] == "original_eelbrain_l2")
        original_solver = float(original["total_time_seconds"])
        common_time = sum(float(original[key]) for key in (
            "data_loading_time_seconds",
            "predictor_preparation_time_seconds",
            "basis_preparation_time_seconds",
            "normalization_time_seconds",
        ))
        for row in rows:
            algorithm_time = float(row["total_time_seconds"])
            row = dict(row)
            row["solver_speedup_vs_original"] = original_solver / algorithm_time
            row["end_to_end_time_seconds"] = common_time + algorithm_time
            row["end_to_end_speedup_vs_original"] = (common_time + original_solver) / (common_time + algorithm_time)
            output_rows.append(row)

    output_path = RESULTS / "real_benchmark_summary.csv"
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    (RESULTS / "real_benchmark_sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")
    return output_rows


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
