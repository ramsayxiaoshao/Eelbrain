# 原版 Eelbrain Boosting 分析

## 版本與範圍

- 本地 Git commit：`fe0d3a432e6505199d38a52ec3c74e2d400002fe`
- 分支：`main`
- Python benchmark 環境：3.12.12
- benchmark runtime 的已安裝 Eelbrain：0.43.0b6
- 已安裝 MNE：1.13.2
- 公開入口：`eelbrain/_trf/_boosting.py::boosting()`
- 物件 API：`eelbrain/_trf/_boosting.py::Boosting`
- Cython solver：`eelbrain/_trf/_boosting_opt.pyx::boosting_runs()`、`boosting_run()`、`generate_options()`
- Pipeline estimator：`eelbrain/_experiment/trf/estimator.py::Boosting`

本分析針對 scalar L2 response。原版對每個 response row 獨立估計；vector
source 的各 component 仍是獨立 solver run，只有最終 fit metric 會按 vector
合併。Gram prototype 不會將不同 target 的權重或 stopping state 合併。

本地 checkout 的 `_boosting.py` 與環境內 0.43.0b6 檔案 SHA-256 不同。本機
沒有 MSVC 14+、clang 或 gcc，故 `setup.py build_ext --inplace` 無法編譯本地
commit（setuptools 明確回報缺少 Microsoft C++ Build Tools）。因此目前真實
MEG V0 timing 是已安裝 0.43.0b6，不宣稱為本地 commit 的 binary benchmark；
本文件的 source-flow 分析則基於本地 commit。

## 資料準備與維度

`DeconvolutionData` 將每個 predictor NDVar 的非 time 維度展平成 row，形成
`x.shape == (n_x, n_times)`；response 形成
`y.shape == (n_y, n_times)`。多 case 或 ragged story 先保留為 segment，solver
前再沿 time 串接。資料統一轉成 FP64 C-contiguous array。

每個 predictor row 的 lag window 由 `lag_window()` 轉成 sample index，`tstop`
為 exclusive。相同 0–0.5 s window 在 50 Hz 下是 lag 0–24，共 25 個 lag。
候選順序固定為 predictor row 優先、lag 次之，因此 18-channel baseline 為
450 個 coefficients；baseline 加一個 magnitude/change pair 為 500 個。

若使用 temporal basis，`DeconvolutionData.apply_basis()` 先對每個原始 data
segment 分別以 normalized SciPy window 做 `same` convolution；之後才做
normalization。最終 kernel 由 basis 再 smooth 回完整表示。

## Normalization

`scale_data=True` 時，每個 x row 與 scalar y row先減去跨所有 segment 的
全域平均。L2 模式除以 population standard deviation，即
`sqrt(sum((x-mean)^2) / n)`；vector y 的 scale 先對 vector component 求空間
norm。超出 segment 的 predictor padding 是 normalized zero：`-mean / scale`，
不是一般情況下固定的 0。

## Cross-validation

`split_data()` 先形成 partitions。`partitions=4, validate=1, test=1` 產生
4 個 top-level test split；每個 test split 內有 3 個 validation split，因此
每個 scalar target 有 12 次獨立 boosting run。每個 test partition 的 kernel
是其 3 個 validation-run kernels 的平均；held-out predictions 再跨 4 個 test
partition 組合計算 metrics。

## Cython optimization path

每一 run 初始化 `h=0`、所有 predictor active、`y_error=y`。每輪順序為：

1. 在 validation segments 計算目前 residual L2 error。
2. 以嚴格 `<` 更新歷史最佳 validation step。
3. 檢查 validation early stopping；selective stopping 會停用造成上升的整個
   predictor row，回退其更新後繼續其他 predictor。
4. `generate_options()` 依 predictor、lag 順序掃描所有 active candidates。
5. 對每一 candidate 分別計算 `+delta` 與 `-delta` 的完整 training L2 error。
6. 正負方向同分時選 `+delta`；不同 coordinate 同分時保留最早的 coordinate
   （更新條件為嚴格 `<`）。
7. 若最佳 candidate error 嚴格大於前一步記錄的 training error，delta 減半；
   只有新 delta 仍 `>= mindelta` 才繼續。
8. 若更新和前一步在同一 coordinate 完全反向，停止以避免循環。
9. 接受更新後只修改一個 coefficient，並對 train+validation segments 原地更新
   residual。
10. 結束後把 kernel 回退到 validation error 最低的歷史 step。

非 selective stopping 只有在超過 10 輪且 validation error 連續兩步上升時
停止。solver 上限為 999,999 輪。

## 原版已有的優化

- Cython tight loops、關閉 bounds/wraparound checks。
- `nogil` 與 OpenMP：`n_splits * n_y` 個獨立 run 以 guided scheduling 平行。
- residual 原地增量更新，不會每輪重新計算完整 prediction。
- flattened、C-contiguous FP64 data 與每個 thread 的 reusable buffers。

原版沒有 covariance cache、Gram Matrix、`X.T @ y` cache 或跨 target 共用
design statistics。`generate_options()` 對每一輪、每個 predictor、每個 lag
都重新掃描 training time samples，因此主要熱點預期為
`l2_for_delta()`，其次為 validation error scan 和 `update_error()`。

## Gram 等價替換與邊界限制

在一般 dense design 中，可預計算 `G=X.T@X`、`b=X.T@y`，以
`q=b-Gw` 在 O(P) 評估候選並在 O(P) 更新 q。相同 design 的 targets 可共用
G，但每個 target 必須保有自己的 q、weights、error、active predictors、歷史
與 stopping decision。

Eelbrain 有一個不能忽略的 partition-boundary 細節：

- candidate scoring 以 training segments 為 convolution 邊界；
- accepted residual update 以合併後的 train+validation segments 為邊界。

因此在邊界附近，候選矩陣 A 與 residual-update 矩陣 U 可能不同。嚴格等價
版本除了 `U.T@U`，還需要 `A.T@U`、`diag(A.T@A)`、`A.T@y`。每輪候選分數
使用 A，接受更新後以 cross-product 更新 A-space q，validation statistics 則
使用 U。直接只建立單一對稱 `X.T@X` 會改變原版邊界行為。

L1 不能使用固定 Gram quadratic objective，故不在本研究替換範圍。不同 basis、
normalization、split masks、padding 或 lag window 也不能共用同一 Gram。Vector
metric aggregation、cross-validation kernel averaging、held-out prediction與最終
metrics 仍應沿用原版 Python 層。

完全為零的 predictor 在公開入口會被 `check_data()` 當作 flat row 拒絕。如果
繞過檢查直接呼叫低階 solver，候選誤差會等於目前誤差，而原版只在嚴格 `>` 時
縮小 delta，因此會一直選取零 column 直到 999,999 iteration cap。Synthetic
suite 以較小 cap 明確驗證 direct 與 Gram 同樣失敗，不自行加入不同的停止規則。

## 真實配置核查狀態

- Dataset：`D:/dataset/ds007870`
- M4 predictor：`D:/dataset/ds007870/derivatives/predictors`
- M4 tag：`lstm-m4-s000-c6a9d15b08449`
- 已看到 story 1–11b 的 baseline、event 與 M4 magnitude/change pickle。
- Pipeline 原 estimator 是 `Boosting(selective_stopping=1, partitions=4)`，其
  estimator class 預設 `error='l1'`、`basis=0.05`、`delta=0.005`。公平 benchmark
  必須建立獨立 L2 estimator/config，不得重用或覆寫 L1 cache。

participant、story、source vertices、實際 target representation 與 iteration
counts 需要在 real-MEG preflight/benchmark 階段從 Pipeline 載入結果後記錄；
在完成 synthetic 與 Cython path equivalence 前不執行全資料 benchmark。
