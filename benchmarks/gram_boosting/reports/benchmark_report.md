# Eelbrain L2 Boosting Gram Matrix 優化與本地性能報告

## 結論摘要

本研究建立了三個彼此隔離的 FP64 L2 solver：原始 Eelbrain Cython
（V0）、每個 target 重建統計量的 Independent Gram（V1）、同一 fold 跨
targets 共用 design/Gram 的 Shared Gram（V2），以及使用 Numba、row-contiguous
Gram 與 in-place q updates 的 Optimized Gram（V3）。在 `sub-01`、story 1、
Baseline + M4 phoneme magnitude/change 的真實 MEG 資料上，V3 在 32 個
source vertices 時把 solver workload（包含 design、Gram 與 cross product）由
22.983 秒降至 5.360 秒，為 **4.29×**；計入共同資料載入、basis 與
normalization 後為 **3.22×**。單一 vertex 因無法攤銷預計算成本，總 solver
workload 仍比原版慢 7.79 倍。

數值正確性方面，所有成功 folds 的 candidate/coordinate 更新路徑、停止後保留
的迭代數與最終 weights 均一致；validation-failed folds 的判定也一致。32-target
測試的最大絕對 weight 差為 `1.73e-18`、prediction RMSE 為 `6.11e-19`、
held-out Pearson r 最大差為 `6.94e-18`，L2 proportion explained 差為 0。

因此，目前結果支持「共享 Gram + JIT/in-place update 對多 vertex L2 boosting
有可重現的 CPU 收益」。尚不支持直接替換正式 L1 pipeline，也尚未證明全腦、
多核或跨模型 cache 的收益。

## 版本、硬體與可復現範圍

| 項目 | 值 |
|---|---|
| 本地 Eelbrain Git commit | `fe0d3a432e6505199d38a52ec3c74e2d400002fe` |
| 真實 V0 runtime | 已安裝 Eelbrain `0.43.0b6` 的未修改 Cython solver |
| Python / NumPy / MNE | 3.12.12 / 2.5.5 / 1.13.2 |
| V3 compiler | Numba 0.68.1 / llvmlite 0.50.0；JIT warm-up 排除於計時外 |
| CPU | Intel Core i9-14900K，24 physical / 32 logical cores |
| RAM / OS | 63.75 GiB / Windows 11 64-bit (`10.0.26200`) |
| BLAS | Intel MKL 2026.1，benchmark 固定 1 thread |
| Eelbrain workers | 1 |
| 精度 | FP64 |
| 真實 benchmark repetitions | 1（長測試） |
| Synthetic repetitions | 3 |

本地 checkout 的 Python source 與已安裝 0.43.0b6 並非逐檔相同。本機沒有
Microsoft Visual C++ 14+、clang 或 gcc，故無法編譯本地 `_boosting_opt.pyx`；
真實 V0 timing 應解讀為 0.43.0b6 binary baseline，而 source-flow 分析基於上述
commit。這是進入 production 前必須消除的版本限制。

## 真實資料與實驗配置核查

- MEG root：`D:/dataset/ds007870`
- predictor root：`D:/dataset/ds007870/derivatives/predictors`
- 目前 all-subjects config：12 participants（`sub-01`–`sub-12`）、12 stimuli
  （`1`–`11` 與 `11b`）。本輪只讀取 `sub-01`、story 1。
- M4 checkpoint/tag：`lstm-m4-s000-c6a9d15b08449`，layer=`phone`。
- response shape：`(1, 3801, 11281)`；3801 個 scalar source vertices，沒有
  vector component dimension；50 Hz，實際長度 225.62 秒。
- predictor channels：gammatone 8 + onset 8 + word 1 + phoneme 1 + M4 phone
  magnitude/change 2，共 20 channels。
- lag：0–500 ms（stop exclusive），25 samples，合計 500 coefficients。
- basis：0.05 秒 Hamming；先按原始 segment 套用，再 normalization。
- normalization：Eelbrain L2 center/scale 行為。
- CV：4-fold、每個 test fold 內 3 個 validation folds；每 target 共 12 次
  solver run；`selective_stopping=1`。
- benchmark：`error='l2'`、`delta=0.005`、effective `mindelta=0.005`。

正式 Pipeline estimator 的預設是 L1，不是 L2。本研究沒有修改 estimator、
沒有寫入既有 L1 cache，也沒有重新執行 MEG preprocessing。資料載入時 Eelbrain
另記錄了 20 Hz low-pass 後以 factor 20 decimation 的潛在 aliasing warning；它
不是 Gram 修改造成，但正式科學分析應另行核查。

## 原始 solver 與等價替換

原版已使用 Cython、OpenMP、C-contiguous FP64 buffers 與原地 residual 更新，
所以它並不是純 Python 或每輪重算完整 prediction。然而，`generate_options()`
仍在每一 iteration 對每個 predictor × lag 掃描 training samples。原版沒有
`X.T @ X`、covariance、`X.T @ y` cache，也沒有跨 targets 共用 design 統計量。

Eelbrain 的一項關鍵邊界行為是：candidate scoring 以各 training segment 為
convolution 邊界，accepted residual update 則以合併的 train+validation segments
為邊界。因此嚴格等價的 prototype 不是只建立一個對稱 Gram，而是分開建立
candidate design `A` 與 update design `U`，並 cache `diag(A.T@A)`、`A.T@U`、
`U.T@U` 及相應 cross products。這保留了 lag padding 與 fold boundary 行為。

每個 target 仍保有獨立 weights、q、training/validation error、active predictor
集合、selective-stopping 狀態與歷史。共享的只有與 design 有關的統計量。

## Synthetic 與 Eelbrain-specific 驗證

Toy dataset 逐候選核對了正負 delta 的 error，得到指定的
`[0,0,0] -> [0,1,0] -> [-1,1,0] -> [-1,2,0]` 路徑。測試亦涵蓋獨立、
高度相關、完全相同與全零 predictors、稀疏/密集 ground truth、noise、artifact、
validation、selective stopping、不同邊界以及 multi-target shared Gram。

共 10 個 pytest tests 通過。Synthetic timing 的五種尺寸各執行 3 次，所有
Independent/Shared Gram runs 的 weight 與路徑差均為 0。另以已安裝的 Cython
solver 執行含 partition-boundary 差異的小例子，9 個 coefficients、18 個保留
updates 的路徑與 weights 完全一致。

Synthetic Python reference 的速度不能當作原始 Eelbrain speedup；它的用途是
逐候選數學驗證。實際性能結論只使用下方真實 Cython V0 比較。

## V3 implementation optimization

V3 保留 V2 的 Python stopping state machine，只替換每輪最熱的數值操作：

- Numba JIT 直接掃描 active candidates，不再為每輪分配 `errors_add` 與
  `errors_sub` arrays；正負方向與 coordinate tie-breaking 仍使用原版嚴格規則。
- `A.T@U`、`U.T@U` 與 validation Gram 在預計算後轉成 C-contiguous row layout，
  令 selected coordinate 對應一段連續記憶體。
- candidate q、update q、validation q 與 weights 由編譯 kernel 原地更新。
- `store_candidate_scores=True` 時回退到可審計的 array 路徑，仍可逐候選比較。
- 沒有 `fastmath`，沒有改變 FP64、delta、stopping 或 stagewise update。

本機沒有 MSVC，故採用 Numba 而非 Cython。Numba 不存在時 module 可用純 Python
fallback，但該 fallback 不視為 V3 性能結果。

## 核心真實 MEG 結果

下表的 Precomputation 為 design + Gram + cross product；Total 不含所有算法共同
的資料載入/basis/normalization。Speedup 為 `Original total / Algorithm total`。

| Algorithm | Targets | Precomputation (s) | Solver iterations (s) | Total (s) | Speedup | Peak process RAM | Numerical equivalence |
|---|---:|---:|---:|---:|---:|---:|---|
| Original L2 | 32 | 0.000 | 22.983 | 22.983 | 1.00× | 1038.10 MB | Reference |
| Independent Gram L2 | 32 | 162.476 | 2.520 | 165.146 | 0.139× | 1038.10 MB* | 通過 |
| Shared Gram L2 | 32 | 5.104 | 5.654 | 10.760 | 2.14× | 1038.10 MB* | 通過 |
| Optimized Gram L2 (V3) | 32 | 5.109 | 0.249 | 5.360 | **4.29×** | 1038.10 MB* | 通過 |

`*` RAM 是同一 Python process 的 peak working set，無法分離各 algorithm 的
incremental peak，故不能解讀為三者各自獨立的峰值。

### Scaling

| Targets | Original total (s) | Shared precompute (s) | Shared iterations (s) | Shared total (s) | Solver-workload speedup | End-to-end speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.640 | 4.967 | 0.013 | 4.982 | 0.128× | 0.456× |
| 8 | 5.424 | 5.107 | 0.062 | 5.172 | 1.049× | 1.033× |
| 32 | 22.983 | 5.109 | 0.249 | 5.360 | **4.288×** | **3.217×** |

單 vertex 若只看 V3 iteration loop，0.640 / 0.013 = 49.3×；但公平地加入
4.967 秒預計算後，速度為 0.128×，即慢 7.79 倍。計入共同資料準備後仍只有
0.456×。8 targets 接近 break-even，32 targets 才有明顯收益。

32-target V3 的 5.360 秒可分為：design 2.543 秒（47.4%）、Gram 2.321 秒
（43.3%）、cross product 0.245 秒（4.6%）、boosting iterations 0.249 秒
（4.6%）。V3 iteration loop 比同輪 V2 的 5.654 秒快 22.7×，V3 total 比 V2
快 2.01×。V1 的 design/Gram 被每 target 重複建立，故比原版慢 7.18 倍，證明
跨 vertex reuse 是此方法成立的必要條件。

本輪所有算法的絕對時間約為先前測量的兩倍（例如 32-target V0 由約 11 秒變成
22.98 秒），顯示單次 Windows benchmark 受系統負載/CPU frequency 影響。上述
speedup 均以同一進程、同一輪的 V0–V3 配對計算；跨輪絕對秒數不直接混比。

## 科學等價性

| Targets | Failed folds V0/V1/V2/V3 | Max abs weight diff | Relative weight error | Prediction RMSE | Max held-out r diff | L2 PE diff | 成功 fold 路徑 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0 / 0 / 0 / 0 | 1.73e-18 | 2.98e-17 | 1.17e-18 | 2.17e-18 | 0 | 一致 |
| 8 | 4 / 4 / 4 / 4 | 1.73e-18 | 1.66e-17 | 7.61e-19 | 2.17e-18 | 0 | 一致 |
| 32 | 5 / 5 / 5 / 5 | 1.73e-18 | 1.28e-17 | 6.11e-19 | 6.94e-18 | 0 | 一致 |

低階 Cython history 會包含 validation rollback 前的暫時更新；比較時以返回 kernel
可重建的最後 history prefix 作為「保留路徑」。在這個一致口徑下，成功 folds
的 coordinate、direction、delta 與 retained iteration count 完全一致。失敗
folds 不把無科學意義的暫時 kernel 混入 weight 誤差，但失敗判定逐 fold 一致。

## 對 13 個問題的回答

1. **主要瓶頸**：原 Cython `generate_options()` / `l2_for_delta()` 每輪、每個
   predictor × lag 掃描 training time；validation scan 與 residual update 次之。
2. **原版是否已有 Gram**：沒有。已有原地 residual、Cython/OpenMP 等優化，
   但沒有 covariance/Gram/cross-target cache。
3. **能否復現 candidate/path**：能，在 toy、synthetic、邊界測試及真實成功
   folds 上均一致；FP64 最終差異在 `1e-18` 級。
4. **科學行為是否保留**：prototype 沿用相同 basis、L2 normalization、lag、
   padding、early/selective stopping 與 4-fold test/validation 聚合。僅支持目前
   驗證過的 scalar L2 路徑，未宣稱涵蓋 L1 或所有 response types。
5. **單 vertex 加速**：含 Gram 預計算為 0.128×（慢 7.79×）；端到端 0.456×。
6. **vertices 增加後收益**：V3 的 1/8/32 targets 分別為 0.128×、1.049×、
   4.288×；
   共享成本在 32 targets 被有效攤銷。
7. **時間構成**：32-target V3 為 design 47.4%、Gram 43.3%、cross 4.6%、
   iterations 4.6%。
8. **Peak RAM**：32-target process peak 約 1038.10 MB；目前無 per-algorithm
   隔離量測。
9. **TRF/預測/held-out 是否一致**：是；見上方科學等價表。
10. **跨 model/partition reuse**：理論上可用 24-channel master design/Gram
    抽取各模型子矩陣，也可按 segment 統計量相加；但 normalization、basis、
    padding 與 candidate/update boundary 必須完全一致。本輪未實作，不報推測
    speedup。
11. **理論與實測差異**：`O(KTP)` 到 `O(TP²+KP)` 不代表固定加速。原版是高效
    Cython streaming；P=500 的 dense design/Gram 建置昂貴，而真實 K 只有約
    17–21 個保留 updates。只有 C 足夠大時，`TP²` 才能攤銷。
12. **限制**：只測一位 participant、一個 story、一個 20-channel model、前
    1/8/32 vertices、single-thread warm-preprocessed run、每個真實尺寸一次；未測
    baseline 450 coefficients、128/512/all 3801 vertices、cold cache、multi-core、
    vector source、adaptive mindelta、跨模型 reuse，以及本地 commit binary。
    V3 另依賴 Numba 0.68.1，且真實尺寸只有單次 timing。
13. **是否需要 CUDA**：目前不需要。先完成 partition reuse、多核公平比較
    與 128/512/all-target scaling；若 profile 仍顯示 dense Gram/B 成為主瓶頸，且
    transfer/cache 能跨大量 targets/models 攤銷，再評估 CUDA。

## 建議的下一階段

1. 安裝相容的 MSVC Build Tools，編譯本地 commit，重新固定 V0 baseline。
2. 在 V3 上避免重建 dense designs，按 partition/segment 累加 statistics；目前
   95% 的 V3 時間已在 design/Gram/cross 預計算，而非 boosting loop。
3. 隔離 process 分別量測 RAM，加入 cold/warm cache 與 3 次短測 median/min/max。
4. 執行 baseline Exp 1、128/512 targets；只有結果仍穩定再測 3801 vertices。
5. 做 single-thread 與 multi-core 的同配置公平比較，不把 thread 數差異算作
   Gram 算法收益。

## 產物索引

- `original_boosting_analysis.md`：source-flow 與邊界語義分析。
- `results/real_benchmark_summary.csv`：最新 1/8/32 target 彙總。
- `results/benchmark_summary.csv`、`equivalence_summary.csv`：synthetic 三次結果。
- 各 timestamped real result 目錄：fold-level vertex rows、iteration trace、
  metadata 與 equivalence JSON。
- `figures/runtime_comparison.png`、`speedup_vs_vertices.png`、
  `runtime_breakdown.png`：性能圖。

本輪沒有生成 `speedup_vs_predictors.png`，因為尚未執行 18-channel baseline；也
沒有用近乎全重疊的 weights/predictions 製作誤導性的散點圖。原始數值差異已在
CSV/JSON 中完整保存。
