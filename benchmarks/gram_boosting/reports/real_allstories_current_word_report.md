# Sub-01 All-stories M4 Current-word Real-MEG Benchmark

## Workload

This benchmark uses the production-shaped sub-01 response rather than the
single audio-envelope target used by the controlled real-signal benchmark.
Eelbrain reads the continuous split FIF recording and uses the BIDS events to
create 11 independent story segments. Lagged predictors never cross story
boundaries.

| Parameter | Value |
|---|---|
| Participant / stories | sub-01 / all 11 stories |
| Response | fixed-orientation source-space MEG, first 1/8/32 of 3,801 vertices |
| Predictors | baseline 18 + M4 current-word magnitude/change |
| Total time samples | 140,756 at 50 Hz |
| Predictor channels / lags / coefficients | 20 / 25 / 500 |
| Lag window / basis | 0–500 ms / 50 ms Hamming |
| Loss / precision | L2 / FP64 |
| Delta / mindelta | 0.005 / 0.005 |
| Partitions / leaf fits | 4 / 12 per target |
| Selective stopping | 1 |
| Target selection | first N source indices |
| Preprocessing cache | warm; existing ICA/inverse/predictor caches reused |
| Repetitions | 1 (long real-data runs) |

The Pipeline estimator defaults to L1; the benchmark deliberately invokes the
low-level Original and Gram solvers with L2 so that mathematical equivalence is
defined.

## Runtime scaling

Totals include each method's design/statistics setup and boosting loop. Shared
Pipeline loading, basis application and normalization are included only in the
end-to-end column.

| Targets | Algorithm | Solver total (s) | Speedup | End-to-end (s) | End-to-end speedup |
|---:|---|---:|---:|---:|---:|
| 1 | Original Eelbrain L2 | 4.200 | 1.00× | 9.738 | 1.00× |
| 1 | Independent Gram L2 | 14.879 | 0.28× | 20.417 | 0.48× |
| 1 | Shared Gram L2 | 15.276 | 0.27× | 20.814 | 0.47× |
| 1 | Optimized Gram L2 | 14.534 | 0.29× | 20.073 | 0.49× |
| 8 | Original Eelbrain L2 | 34.571 | 1.00× | 40.085 | 1.00× |
| 8 | Independent Gram L2 | 207.945 | 0.17× | 213.459 | 0.19× |
| 8 | Shared Gram L2 | 19.565 | 1.77× | 25.079 | 1.60× |
| 8 | Optimized Gram L2 | 14.394 | 2.40× | 19.908 | 2.01× |
| 32 | Original Eelbrain L2 | 154.450 | 1.00× | 159.994 | 1.00× |
| 32 | Independent Gram L2 | 546.472 | 0.28× | 552.016 | 0.29× |
| 32 | Shared Gram L2 | 33.634 | 4.59× | 39.178 | 4.08× |
| 32 | Optimized Gram L2 | 14.659 | **10.54×** | 20.203 | **7.92×** |

The crossover lies between one and eight targets. A single target cannot
amortize Gram setup; rebuilding Gram statistics independently for every target
is always counterproductive. Cross-target reuse is the source of the scaling
gain.

## Runtime breakdown

| Targets | Algorithm | Design (s) | Gram (s) | Cross product (s) | Boosting loop (s) |
|---:|---|---:|---:|---:|---:|
| 1 | Optimized Gram | 12.611 | 1.767 | 0.146 | 0.009 |
| 8 | Optimized Gram | 12.443 | 1.739 | 0.165 | 0.046 |
| 32 | Optimized Gram | 12.486 | 1.719 | 0.238 | 0.215 |

The optimized boosting loop is no longer the bottleneck. Dense lag-design
construction accounts for about 85% of the 32-target total. Compiling the state
machine further cannot materially improve end-to-end runtime until design
construction is removed or reused. A production implementation of implicit
design must preserve ragged segment boundaries, the distinct candidate/update
row contracts and selective stopping before it can replace this setup.

Peak process RAM rose from 7.08 GB for one target to 7.14 GB for 32 targets.
This includes the loaded source-space response and all benchmark methods run in
one process, so it is not an isolated per-solver allocation measurement.

## Numerical equivalence

All measured methods preserve Original Eelbrain behavior:

- path agreement: true for Independent, Shared and Optimized Gram;
- failure-decision agreement: true;
- maximum absolute weight difference: `1.734723475976807e-18` for 8/32 targets;
- relative weight error: at most `1.0304002477915487e-17`;
- prediction RMSE versus Original: at most `2.823815872343061e-19`;
- held-out Pearson-r difference: at most `1.4094628242311558e-18`;
- L2 proportion-explained difference: `0.0`.

The 8- and 32-target workloads each contain two failed validation runs out of
96 and 384 fold-target runs respectively. All algorithms identify the same two
failures. Mean retained iterations are 18.25, 18.09 and 20.36 for 1, 8 and 32
targets.

## Why the earlier Original result was 30 ms

The earlier 30.76 ms result was a solver microbenchmark with one story, two
predictors, 50 coefficients, one response and one simple split. This benchmark
has all stories, 500 coefficients and 12 leaf fits per target. Although the MEG
fits stop after roughly 18–20 retained iterations rather than 178, the larger
time axis, tenfold coefficient count and twelve folds increase the measured
one-target Original runtime to 4.20 s.

At 32 targets, Original requires 154.45 s for one participant/model. A rough
linear target-count scale gives about 5.1 hours for all 3,801 vertices. Four
model comparisons would then be about 20 hours per participant and 12
participants about 10 days before additional orchestration and I/O. This is an
extrapolation, not a measured all-vertex runtime, but it explains why the full
M3/M4/M5/baseline Pipeline can approach one week when parallel execution and
cache effects are included.

## Claude comparison limitation

The controlled Claude Cython implementation is not included in this
production-equivalent table because it currently supports one contiguous
train/validation boundary and `selective_stopping=0`. Flattening the 11 stories
or disabling selective stopping would change the scientific workload. Claude
can only be added after implementing ragged segment statistics and the complete
selective-stopping state machine.
