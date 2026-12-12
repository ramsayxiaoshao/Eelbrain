# Controlled Gram Boosting Benchmark

This benchmark separates workload, compiler and algorithm effects using the
exact synthetic generator from `pieckliu/Eelbrain` commit
`345f4f8f70fb2dc696d9f2b9bbb04fe7178d32dd`.

## Boundary contract

The upstream Claude prototype resets lag history at the validation interval.
Eelbrain candidate scoring uses the training segment boundary, while accepted
updates use the merged train+validation segment. For this contiguous workload:

- training scores rows `[0, 42000)` with design start 0;
- validation scores rows `[42000, 51000)` with design start 0;
- test rows `[51000, 60000)` are not used for fitting.

All five adapters use this contract. `claude_gram_opt.pyx` is the upstream
Claude Cython algorithm with only this boundary parameter separated.

## Solvers

1. Installed Original Eelbrain Cython.
2. Boundary-corrected Claude Cython Gram.
3. Original Codex V3: dense design, BLAS Gram, Python state machine, Numba
   candidate/update kernels.
4. Codex full-loop Numba: the complete per-target state machine is compiled and
   parallelized across targets.
5. Codex implicit-design Numba: statistics are computed directly from `x` and
   `y`, then passed to the full-loop solver.

JIT compilation is warmed outside measured intervals. Every Gram total includes
its own setup. FP64, delta 0.005, `mindelta=delta`, selective stopping 0 and the
strict Eelbrain tie rules are fixed.

## Commands

```powershell
& "C:\Users\RTX5090\miniconda3\shell\condabin\conda-hook.ps1"
conda activate eelbrain-pipeline
cd C:\linux_project\Eelbrain\benchmarks\gram_boosting\controlled

python make_data.py results/data_64.npz 64
python make_data.py results/data_1024.npz 1024

# Locates MSVC and builds from ordinary PowerShell
powershell -ExecutionPolicy Bypass -File build_claude.ps1

python run_controlled.py results/data_64.npz --threads 1 --repetitions 3
python run_controlled.py results/data_64.npz --threads 32 --repetitions 3
python run_controlled.py results/data_1024.npz --threads 1 --repetitions 1
python run_controlled.py results/data_1024.npz --threads 32 --repetitions 1
```

The measured rows and machine-readable metadata are in `results/`; the concise
interpretation is in `controlled_report.md`.

## Real M4/audio workload

The real-signal comparison uses ds007870 story 1, M4 current-word magnitude and
change as `x`, and the story-1 gammatone audio envelope as the single `y`. The
audio envelope is stimulus-derived rather than participant-specific; sub-01 is
the experiment/story context. See `real_data_report.md` for the results and
limitations.

```powershell
python make_real_data.py results/real_data_m4_current_word_audio.npz
python run_real_controlled.py results/real_data_m4_current_word_audio.npz --threads 1 --repetitions 5
python run_real_controlled.py results/real_data_m4_current_word_audio.npz --threads 32 --repetitions 5
```

The current machine has Cython 3.2.4, Visual Studio Build Tools 2022 17.14.46,
MSVC 14.44 and Windows SDK 10.0.26100.0. `cl.exe` is configured by
`build_claude.ps1`; it does not need to be permanently added to the global PATH.
