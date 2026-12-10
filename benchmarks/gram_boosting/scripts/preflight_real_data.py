"""Load, but do not fit, the exact story-1 M4 Eelbrain TRF job."""

from __future__ import annotations

import json
from math import prod
from pathlib import Path
import sys

DATASET_ROOT = Path("D:/dataset/ds007870")
SPEECH_MODELS_ROOT = Path("C:/linux_project/speech-models")
EELBRAIN_REPOSITORY = Path(__file__).resolve().parents[3]
RESULT_PATH = EELBRAIN_REPOSITORY / "benchmarks" / "gram_boosting" / "results" / "real_data_preflight.json"
MODEL = "gammatone-8 + gammatone-on-8 + word + phoneme + lstm-m4-s000-c6a9d15b08449-phone-magnitude + lstm-m4-s000-c6a9d15b08449-phone-change"

sys.path.insert(0, str(SPEECH_MODELS_ROOT))

from pipeline import Appleseed  # noqa: E402


def _describe_ndvar(value) -> dict:
    value0 = value[0] if isinstance(value, list) else value
    dimensions = [
        {
            "name": dimension.name,
            "length": len(dimension),
            "adjacency_type": getattr(dimension, "_adjacency_type", None),
        }
        for dimension in value0.dims
    ]
    non_time = [dimension for dimension in value0.dims if dimension.name not in {"time", "case"}]
    return {
        "type": type(value).__name__,
        "shape": list(value0.shape),
        "dimensions": dimensions,
        "n_segments": len(value) if isinstance(value, list) else (len(value) if value0.has_case else 1),
        "n_scalar_rows": prod(len(dimension) for dimension in non_time),
        "n_times_first_segment": len(value0.get_dim("time")),
        "sampling_rate_hz": 1.0 / value0.get_dim("time").tstep,
    }


def run() -> dict:
    """Load cached preprocessing and return exact response/predictor metadata."""
    experiment = Appleseed(DATASET_ROOT, subject="01")
    job = experiment.load_trf_job(
        MODEL,
        0.0,
        0.5,
        estimator="boosting",
        samplingrate=50,
        filter_x="continuous",
        subject="01",
        epoch="seg1",
        raw="ica-20",
        src="ico-4",
        inv="fixed-6-MNE-0",
        parc="ftp",
    )
    response = _describe_ndvar(job.y)
    predictors = [_describe_ndvar(value) | {"name": value.name} for value in job.xs]
    estimator = job.estimator
    metadata = {
        "dataset_root": str(DATASET_ROOT),
        "predictor_root": str(DATASET_ROOT / "derivatives" / "predictors"),
        "participant": "sub-01",
        "story": "1",
        "model": MODEL,
        "response": response,
        "predictors": predictors,
        "n_predictor_channels": sum(item["n_scalar_rows"] for item in predictors),
        "tstart_seconds": job.tstart,
        "tstop_seconds": job.tstop,
        "estimator_original": {
            key: getattr(estimator, key)
            for key in ("error", "basis", "basis_window", "delta", "mindelta", "selective_stopping", "partitions", "split", "scheme", "validate", "test")
        },
        "fit_executed": False,
    }
    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
