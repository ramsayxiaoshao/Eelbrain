# Controlled Boosting Benchmark Report

## Status

The workload, boundary semantics and timing contract are controlled for all five
solvers. The boundary-corrected Claude Cython source compiles with MSVC, passes
its runtime boundary test, and has now been measured for the full 64/1024-target
by 1/32-thread matrix.

Claude source: `pieckliu/Eelbrain` commit
`345f4f8f70fb2dc696d9f2b9bbb04fe7178d32dd`, directory
`profile/boosting_gram`.

## Fixed workload

| Parameter | Value |
|---|---|
| Generator | Claude `make_data.py`, copied verbatim |
| Samples / predictors / lags | 60,000 / 2 / 50 |
| Coefficients | 100 |
| Targets | 64 and 1024 |
| Split | 42,000 train / 9,000 validation / 9,000 test |
| Loss / precision | L2 / FP64 |
| Delta / mindelta | 0.005 / 0.005 |
| Selective stopping | 0 |
| Threads | 1 and 32 |
| 64-target repetitions | 3, report median and range |
| 1024-target repetitions | 1 long run |

Dataset hashes:

- 64 targets: `f81aed7ca072e8233ae0878458d5d2635029b741f05cbcd1fb3628520d386af0`
- 1024 targets: `48b49d8f07f864618d81a6058b6ecc5515b93b1c45031d7965ba07b521b7ac78`

## Validation boundary correction

The upstream Claude call computes validation statistics with
`gram_setup(y, x, i_val, i_test, ...)`, which resets lag history at `i_val`.
Eelbrain applies accepted updates using the merged train+validation segment.
The controlled contract therefore separates score rows from convolution start:

```text
train:      score [0, 42000),     design start 0
validation: score [42000, 51000), design start 0
```

For validation sample 42000 and lag 1, the corrected design uses predictor
sample 41999; the legacy Claude boundary inserts zero. Dense and implicit
statistics agree to `atol=1e-10`, and all measured Codex kernels match Original
Eelbrain for every target.

## Total runtime results

All Gram totals include their own setup. JIT warm-up is excluded.

| Targets | Threads | Solver | Setup (s) | Loop (s) | Total (s) | Speedup vs Original | Equivalence |
|---:|---:|---|---:|---:|---:|---:|---|
| 64 | 1 | Original Eelbrain Cython | 0 | 26.593 | 26.593 | 1.00× | Reference |
| 64 | 1 | Claude Cython Gram | 0.211 | 0.00171 | 0.2125 | 125.13× | 64/64 |
| 64 | 1 | Codex V3 Numba | 0.0345 | 0.0918 | 0.1368 | 194.37× | 64/64 |
| 64 | 1 | Codex full-loop Numba | 0.0350 | 0.00131 | 0.0397 | 669.25× | 64/64 |
| 64 | 1 | Codex implicit-design | 0.328 | 0.00131 | 0.3292 | 80.78× | 64/64 |
| 64 | 32 | Original Eelbrain Cython | 0 | 1.523 | 1.523 | 1.00× | Reference |
| 64 | 32 | Claude Cython Gram | 0.0223 | 0.00204 | 0.0248 | 61.38× | 64/64 |
| 64 | 32 | Codex V3 Numba | 0.0302 | 0.0804 | 0.1346 | 11.31× | 64/64 |
| 64 | 32 | Codex full-loop Numba | 0.0248 | 0.00051 | 0.0302 | 50.34× | 64/64 |
| 64 | 32 | Codex implicit-design | 0.0285 | 0.00040 | 0.0290 | 52.58× | 64/64 |
| 1024 | 1 | Original Eelbrain Cython | 0 | 556.031 | 556.031 | 1.00× | Reference |
| 1024 | 1 | Claude Cython Gram | 4.005 | 0.0452 | 4.050 | 137.29× | 1024/1024 |
| 1024 | 1 | Codex V3 Numba | 0.499 | 1.639 | 2.213 | 251.22× | 1024/1024 |
| 1024 | 1 | Codex full-loop Numba | 0.505 | 0.0313 | 0.544 | 1021.63× | 1024/1024 |
| 1024 | 1 | Codex implicit-design | 4.241 | 0.0313 | 4.272 | 130.15× | 1024/1024 |
| 1024 | 32 | Original Eelbrain Cython | 0 | 20.206 | 20.206 | 1.00× | Reference |
| 1024 | 32 | Claude Cython Gram | 0.144 | 0.00363 | 0.1480 | 136.48× | 1024/1024 |
| 1024 | 32 | Codex V3 Numba | 0.0777 | 0.723 | 0.8461 | 23.88× | 1024/1024 |
| 1024 | 32 | Codex full-loop Numba | 0.0599 | 0.00300 | 0.0676 | 298.98× | 1024/1024 |
| 1024 | 32 | Codex implicit-design | 0.189 | 0.00227 | 0.1911 | 105.73× | 1024/1024 |

The 64-target median ranges are available in `results/controlled_summary.csv`.
The 64-target Original 1-thread range was 19.236–37.913 s, illustrating large
system variability. The Claude range was 0.2120–0.4373 s and full-loop range
0.0393–0.0999 s. Medians are used for all 64-target comparisons.

## Direct Claude-versus-Codex answer

There is no single compiler-only speed ratio unless the algorithm and setup are
also fixed:

| Targets | Threads | Claude vs V3 | Claude vs full-loop | Claude vs Codex implicit |
|---:|---:|---|---|---|
| 64 | 1 | V3 1.55× faster | full-loop 5.35× faster | Claude 1.55× faster |
| 64 | 32 | Claude 5.43× faster | Claude 1.22× faster | Claude 1.17× faster |
| 1024 | 1 | V3 1.83× faster | full-loop 7.44× faster | Claude 1.05× faster |
| 1024 | 32 | Claude 5.72× faster | full-loop 2.19× faster | Claude 1.29× faster |

The closest compiler comparison is Claude Cython implicit design versus Codex
Numba implicit design. Claude is consistently faster, but only by 1.05–1.55×.
The much larger differences against original V3 come from algorithm structure:
V3 retains a Python loop over targets. Codex full-loop removes that overhead and
usually beats Claude; Claude wins only for the small 64-target/32-thread case.

## What is separated

### Python state-machine overhead

V3 and full-loop Numba use the same dense design/BLAS setup. Compiling the full
state machine changes total runtime as follows:

| Targets | Threads | V3 | Full-loop | Full-loop / V3 improvement |
|---:|---:|---:|---:|---:|
| 64 | 1 | 0.1368 s | 0.0397 s | 3.44× |
| 64 | 32 | 0.1346 s | 0.0302 s | 4.45× |
| 1024 | 1 | 2.213 s | 0.544 s | 4.07× |
| 1024 | 32 | 0.846 s | 0.0676 s | 12.52× |

The full-loop kernel also enables `prange` across targets. Original V3 remains a
Python loop over targets, so requesting 32 threads mainly affects BLAS setup and
does not parallelize its boosting state machine.

### Dense versus implicit design

The dense design occupies about 40.8 MB for train+validation. Removing it saves
that allocation but does not automatically improve runtime. MKL dense matrix
multiplication is faster than scalar implicit loops at one thread. With 32
threads and 64 targets the implicit method is slightly faster; at 1024 targets
dense BLAS is 2.83× faster overall (0.0676 versus 0.1911 s).

Thus implicit design is currently a memory optimization, not the fastest CPU
implementation for this `P=100` workload.

### Workload scaling

Increasing targets from 64 to 1024 is a 16× workload increase. Full-loop Numba
scales by 13.7× at one thread and 2.23× at 32 threads because the shared Gram
setup is amortized. Original and Claude scaling ratios are noisier because the
1024-target cases have one repetition and Windows runtime varied substantially.

## Numerical result

- 64 targets: maximum absolute weight difference `1.73e-18`, all 64 targets
  identical at `atol=1e-10`.
- 1024 targets: maximum absolute weight difference `1.39e-17`, all 1024 targets
  identical at `atol=1e-10`.
- Mean applied steps are 160.41 (64 targets) and 157.88 (1024 targets).

The exact agreement is evidence that the corrected validation boundary, strict
tie rules and stopping state machine match Original Eelbrain for this workload.

## Rebuild environment

The measured Claude extension used Cython 3.2.4, Visual Studio Build Tools 2022
17.14.46, MSVC 14.44 and Windows SDK 10.0.26100.0. Rebuild with:

```powershell
cd C:\linux_project\Eelbrain\benchmarks\gram_boosting\controlled
powershell -ExecutionPolicy Bypass -File build_claude.ps1
```

The extension has been built and validated. The four measured commands are in
`README.md`.
