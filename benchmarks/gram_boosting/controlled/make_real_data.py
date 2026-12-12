"""Prepare the story-1 M4 current-word/audio controlled workload."""

from __future__ import annotations

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np

DATASET_ROOT = Path("D:/dataset/ds007870")
SPEECH_MODELS_ROOT = Path("C:/linux_project/speech-models")
PREDICTOR_ROOT = DATASET_ROOT / "derivatives" / "predictors"
STORY = "1"
M4_TAG = "c6a9d15b08449"
SAMPLING_RATE = 50.0
BASIS_SECONDS = 0.05
BASIS_WINDOW = "hamming"

sys.path.insert(0, str(SPEECH_MODELS_ROOT))

from pipeline import Appleseed

import eelbrain
from eelbrain._trf.shared import DeconvolutionData


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_real_data(output_path: Path) -> dict:
    """Create a normalized real-signal workload and save it as FP64.

    Parameters
    ----------
    output_path
        Destination ``.npz`` path.

    Returns
    -------
    metadata
        Provenance and array-contract metadata.
    """
    predictor_suffixes = ("magnitude", "change")
    predictor_codes = [f"{STORY}~lstm-m4-s000-{M4_TAG}-current-word-{suffix}" for suffix in predictor_suffixes]
    response_code = f"{STORY}~gammatone-1"
    experiment = Appleseed(DATASET_ROOT, subject="01")
    predictors = [
        experiment.load_predictor(code, tstep=1.0 / SAMPLING_RATE, filter_x="continuous", raw="ica-20")
        for code in predictor_codes
    ]
    response = experiment.load_predictor(response_code, tstep=1.0 / SAMPLING_RATE, filter_x="continuous", raw="ica-20")

    data = DeconvolutionData(predictors, response)
    data.flatten()
    data.apply_basis(BASIS_SECONDS, BASIS_WINDOW)
    data.normalize("l2")
    x = np.ascontiguousarray(data.x.flat, dtype=np.float64)
    y = np.ascontiguousarray(data.y.flat, dtype=np.float64)
    if x.shape != (2, 11_230) or y.shape != (1, 11_230):
        raise AssertionError(f"unexpected prepared shapes: {x.shape=}, {y.shape=}")

    source_names = [f"{code}.pickle" for code in predictor_codes] + [f"{response_code}.pickle"]
    source_paths = [PREDICTOR_ROOT / name for name in source_names]
    metadata = {
        "dataset": "ds007870",
        "participant_context": "sub-01",
        "story": STORY,
        "response": {
            "code": response_code,
            "interpretation": "story-1 gammatone-1 audio envelope; stimulus-derived, not a participant-specific neural response",
        },
        "predictors": predictor_codes,
        "source_files": [
            {"path": str(path), "sha256": _sha256(path)}
            for path in source_paths
        ],
        "sampling_rate_hz": SAMPLING_RATE,
        "basis_seconds": BASIS_SECONDS,
        "basis_window": BASIS_WINDOW,
        "normalization": "Eelbrain DeconvolutionData.normalize('l2')",
        "eelbrain_version": eelbrain.__version__,
        "x_shape": list(x.shape),
        "y_shape": list(y.shape),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_times = x.shape[1]
    np.savez(
        output_path,
        x=x,
        y=y,
        i_val=n_times * 70 // 100,
        i_test=n_times * 85 // 100,
        n_lags=25,
        delta=0.005,
        metadata_json=json.dumps(metadata),
    )
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(make_real_data(arguments.output), indent=2))


if __name__ == "__main__":
    main()
