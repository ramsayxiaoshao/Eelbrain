# Gram Matrix L2 Boosting benchmark

This directory isolates the Gram-matrix research code from Eelbrain's production
solver and from existing L1 caches. The scientific reference is the unmodified
Cython L2 solver at commit `fe0d3a432e6505199d38a52ec3c74e2d400002fe`.

The implementation has two design matrices for training samples when necessary:

- `candidate_train` reproduces the boundary handling used while Eelbrain scores
  candidates on training segments;
- `update_train` reproduces residual updates over the merged training and
  validation segments.

They are normally identical. Keeping them separate avoids silently changing
Eelbrain behavior at partition boundaries; the Gram backend caches
`candidate_train.T @ update_train` in addition to the ordinary update Gram.

Activate the Conda environment first. This is required on Windows because
calling its `python.exe` directly does not add `Library/bin` to `PATH`; NumPy's
first BLAS call otherwise fails while loading its DLL.

```powershell
& "C:\Users\RTX5090\miniconda3\shell\condabin\conda-hook.ps1"
conda activate eelbrain-pipeline
```

The pipeline environment does not currently contain pytest, so the repository's
synthetic test suite can be run with the Conda base test runner (it imports only
NumPy and the isolated benchmark package):

```powershell
C:\Users\RTX5090\miniconda3\python.exe -m pytest benchmarks\gram_boosting\tests -q
```

V3 uses Numba for allocation-free candidate selection and contiguous in-place
Gram updates. The measured environment contains `numba==0.68.1` and
`llvmlite==0.50.0`:

```powershell
python -m pip install numba==0.68.1
```

Without Numba the module remains importable and uses a correctness fallback,
but that fallback is not a V3 performance result.

Run the Cython path check and synthetic timing benchmark in the activated
pipeline environment:

```powershell
python benchmarks\gram_boosting\scripts\validate_cython_equivalence.py
python benchmarks\gram_boosting\scripts\run_synthetic_benchmark.py
```

Real-data runs are deliberately opt-in and write only below this benchmark's
`results` directory. The configured M4 predictors are the immutable Eelbrain
files in `D:/dataset/ds007870/derivatives/predictors`.

Run the bounded real-data benchmarks from the repository root:

```powershell
python benchmarks/gram_boosting/scripts/preflight_real_data.py
python benchmarks/gram_boosting/scripts/run_meg_benchmark.py --targets 1
python benchmarks/gram_boosting/scripts/run_meg_benchmark.py --targets 8
python benchmarks/gram_boosting/scripts/run_meg_benchmark.py --targets 32
python benchmarks/gram_boosting/scripts/aggregate_results.py
python benchmarks/gram_boosting/scripts/plot_results.py
```

The current V0–V3 conclusions and limitations are in
`reports/benchmark_report.md`. Real benchmarks use the unmodified installed
Eelbrain 0.43.0b6 Cython solver as V0.

The solver/compiler/workload-controlled Claude comparison is isolated in
`controlled/`. See `controlled/controlled_report.md` for the boundary correction,
compiled Claude Cython comparison and 64/1024-target results.
The ds007870 story-1 M4 current-word/audio-envelope comparison is documented in
`controlled/real_data_report.md`.

The production-shaped sub-01 all-stories source-MEG comparison with baseline +
M4 current-word predictors is in
`reports/real_allstories_current_word_report.md`.
