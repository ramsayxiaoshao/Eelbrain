# M4 Current-word / Audio Real-data Benchmark

## Scope

This controlled benchmark replaces the synthetic `x` and `y` with real
ds007870 story-1 signals while retaining the same five-solver timing contract.
It uses the sub-01/story-1 experiment context.

The dataset does not expose a labeled participant-specific audio waveform
channel. The response is therefore the shared story-1 `gammatone-1` audio
envelope supplied by ds007870. It is a real stimulus-derived signal, not a
neural response and not unique to sub-01. This benchmark answers the requested
audio-as-`y` performance question; it must not be reported as a real-MEG neural
benchmark.

## Workload

| Parameter | Value |
|---|---|
| Dataset / context | ds007870 / sub-01 / story 1 |
| Predictors | M4 current-word magnitude and change |
| Response | story-1 `gammatone-1` audio envelope |
| Sampling | 50 Hz |
| Samples | 11,230 (224.6 s) |
| Lags | 25 (0–500 ms) |
| Coefficients | 50 |
| Targets | 1 |
| Basis | 50 ms Hamming |
| Normalization | Eelbrain L2 |
| Split | 70/15/15: 7,861 / 1,684 / 1,685 samples |
| Loss / precision | L2 / FP64 |
| Delta / mindelta | 0.005 / 0.005 |
| Selective stopping | 0 |
| Threads | 1 and 32 |
| Repetitions | 5; median reported |

Prepared workload SHA256:
`38b9de9f1903493c6b6f6fafa721ff1bac9305bde3ddc1aa73202df75b4c1f4e`.
The source predictor hashes and complete preprocessing metadata are embedded in
both result JSON files.

## Runtime

| Threads | Solver | Setup (s) | Loop (s) | Total (s) | Speedup vs Original |
|---:|---|---:|---:|---:|---:|
| 1 | Original Eelbrain Cython | 0 | 0.030760 | 0.030760 | 1.00× |
| 1 | Claude Cython Gram | 0.004482 | 0.000027 | 0.004521 | 6.80× |
| 1 | Codex V3 Numba | 0.001818 | 0.000708 | 0.005456 | 5.64× |
| 1 | Codex full-loop Numba | 0.001500 | 0.000068 | 0.003979 | 7.73× |
| 1 | Codex implicit-design Numba | 0.005704 | 0.000032 | 0.005750 | 5.35× |
| 32 | Original Eelbrain Cython | 0 | 0.058750 | 0.058750 | 1.00× |
| 32 | Claude Cython Gram | 0.001020 | 0.001635 | 0.002679 | 21.93× |
| 32 | Codex V3 Numba | 0.002561 | 0.001459 | 0.008016 | 7.33× |
| 32 | Codex full-loop Numba | 0.002746 | 0.000157 | 0.008421 | 6.98× |
| 32 | Codex implicit-design Numba | 0.001477 | 0.000107 | 0.001596 | 36.80× |

All totals include setup; JIT warm-up is excluded. The original 32-thread
solver is slower than its one-thread run because there is only one independent
target, so target-level parallelism cannot be used and OpenMP overhead remains.
The same single-target limitation explains why these ratios must not be
extrapolated to a source-space MEG workload.

At one thread, Codex full-loop is the fastest implementation and is 1.14×
faster than Claude. At 32 threads, Codex implicit-design is fastest and is
1.68× faster than Claude. Comparing the two implicit-design implementations
most directly, Claude is 1.27× faster at one thread, while Codex is 1.68×
faster at 32 threads.

## Numerical and held-out result

All four Gram implementations reproduce Original Eelbrain exactly for this
workload:

- maximum absolute weight difference: `0.0`;
- relative weight error: `0.0`;
- applied steps reported by Gram solvers: 178;
- nonzero retained coefficients: 25;
- held-out prediction RMSE: `0.9579869770`;
- held-out Pearson correlation: `0.4302195370`;
- held-out L2 error: `1546.3902961`.

Because all weights are identical, the prediction metrics are identical across
all five solvers.

## Interpretation

This real-signal result confirms that the boundary-corrected Gram solvers remain
numerically equivalent on non-synthetic M4/audio data. It does not replace the
production real-MEG benchmark: the current workload has one response and uses
`selective_stopping=0`, whereas the production neural experiment has many
source targets, four partitions and `selective_stopping=1`.
