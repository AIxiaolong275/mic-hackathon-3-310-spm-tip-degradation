# 3.10 SPM Tip Degradation Detection — 研究进展报告 v2（2026-12-16 凌晨）

> 口径：除非注明，全部为公开验证集 **val（50 段 = 5 类 × 10 段）** 的数字。
> 阈值 τ 按官方协议在 **40 段干净扫描（train 30 + val 10）** 上标定到 FAR ≤ 5%（允许 2/40 越线）。
> 官方基线数字已 100% 本地复现；我们的检测器已通过官方 gated harness（含因果审计）在 val 50 段完整跑通。

## 0. 一句话总结

用官方模拟器按 manifest 种子逐位复现/生成扫描（已实测 **bit-exact**），造 2000 段带标准答案的合成训练数据；
在合成数据上训练四个模块（流式退化检测集成、4 类分类、逐行针尖半径回归集成、表面重建），**四项官方指标全部超过官方基线**，
最终候选 `detector_v5` 已通过官方 gated harness（val 50 段）：
检出 16→**26** / 40 段退化，平均延迟 283→**200** 行，macro-F1 0.251→**0.553**，半径 RMSE 12.07→**6.00** nm，表面 RMSE 中位 2.58→**1.28** nm。

## 1. 对比基线（val 50 段，官方 harness + 官方 score.py）

| 指标 | 官方基线 | detector_v5（最终） | 变化 |
|---|---:|---:|---:|
| 退化检出（valid / premature / missed，共 40 段） | 16 / 1 / 23 | **26 / 2 / 12** | +10 段检出 |
| 延迟 均值 / 中位（行，含 miss/prem 罚 1024−y0） | 283.2 / 184.0 | **200.3 / 168.5** | −29% / −8% |
| 有效触发（n=26）延迟 均值 / 中位 | 108.7 / 104.5 (n=16) | 128.4 / 65.5 | 中位 −37% |
| 5 类 macro-F1 | 0.251 | **0.553** | +0.30 |
| F1 per class (0..4) | [0.429, 0.480, 0.182, 0.000, 0.167] | **[0.581, 0.737, 0.444, 0.533, 0.471]** | |
| 半径 RMSE 均值 / 中位（类 1–2，20 段） | 12.07 / 9.58 nm | **6.00 / 4.87 nm** | −50% / −49% |
| 表面 RMSE 均值 / 中位（解析退化 val，n=34） | 3.643 / 2.576 nm | **3.191 / 1.279 nm** | −12% / −50% |
| 每段运行时间（5 并发，官方 harness） | 53.6 s（单段参考） | 30.2 s 平均 | 更快 |

注：表面 RMSE 基线是在同一批 34 段可还原真实表面的解析扫描上算的（官方全 val 报的基线是 3.19/… 因含 afMLevel/SimuScan 非解析表面）。
类 3 双针尖仍是薄弱项（10 段中有效 4 段，见 §5），类 2 断裂 5 段有效 + 1 早报。

### 1.1 官方 gated harness 验证（`runs/v*_val/`，均含因果审计，50/50 段）

| 版本 | 检测模型 / 分类 / 半径 | τ | valid/prem/miss | 延迟 mean/median | macro-F1 | 半径 mean/median | 表面 mean/median |
|---|---|---|---:|---:|---:|---:|---:|
| v2 | det v1 (105 维) / cls v1 / rad v1 | 0.98174 | 21 / 0 / 19 | 258.8 / 201.0 | 0.4147 | 6.53 / 5.27 | 3.15 / 1.39 |
| v3 | det v2 (158 维，1000 段) / cls v1 / rad v1 | 0.96727 | 24 / 2 / 14 | 212.8 / 168.5 | 0.3919 | 6.53 / 5.27 | 3.15 / 1.39 |
| v4 | 同 v3，但分类锚点改用检测 v1 模型（训练一致） | 0.96727 | 24 / 2 / 14 | 212.8 / 168.5 | 0.4375 | 6.53 / 5.27 | 3.15 / 1.39 |
| **v5** | **max(det v2, det v3 2000 段) / cls big 2000 / rad v1+v2 平均** | **0.97522** | **26 / 2 / 12** | **200.3 / 168.5** | **0.5532** | **6.00 / 4.87** | **3.19 / 1.28** |

- 每个版本的 τ 都按官方协议在 **40 段干净扫描（train 30 + val 10）** 上标定到 FAR ≤ 5%（允许 2/40 越线）；
  `false_alarm_rate_clean` 单看 val 10 段干净扫描恒为 0.1（1 段越线），pooled 40 段为 2/40 = 5%。
- 运行时间：detector_v2 并发 6 进程 128 s/段；v3 324 s/段（当时其他任务抢占 + OpenMP 线程抖动）；单线程 env 后 v4 52 s/段、v5 30 s/段。

## 2. 关键突破口：官方模拟器可逐位复现数据

- **实测**：用 `data/release/*/manifest_*.json` 里的种子 + 官方 `code/simulator`（`surfaces.generate_surface`、`tips.sample_tip_schedule`、`twin.simulate_scan`），
  可**逐位复现**官方 gated `.afmr` 扫描（train_015 的 5 行 trace/retrace 最大差 0.0；surface sha256 与 manifest 完全一致）。
- **实测**：analytic 扫描（train 132/150、val 41/50）：`tip_seed` 132/132 复现 onset 与 tip_params；`line_rate_hz` 132/132 复现。
- **速度**：模拟一段 1024×1024 扫描 0.3–0.4 s；`apparent_log_radius` 每行 8.3 ms（5 nm/px）或 2.5 ms（1 nm/px）。
- **用途**：
  1. 生成 **1000 段合成扫描**（5 类均衡 200/类，解析表面 6 类随机，1/5 nm 各半，针尖/干扰项用官方抽样函数）——解决了"只有 150 段真实训练、监督学习必过拟合"的死局；
  2. 还原 val analytic 扫描的**真实表面 S(x,y)**（41/50 段 sha 校验通过）和 manifest 公式的**逐行真实半径 R(y)** → 表面/半径 RMSE 可以在本地算了。

## 3. 方法总览（全部在 `submission/` 下，可复现）

### 3.1 逐行特征（严格因果，第 y 行只用 ≤ y 的行）
- 官方 `apparent_log_radius`（表观针尖半径，log nm）+ 它内部 12 个半径档的残差 `levels[i]`（不增加计算量）+ 噪声 σ、高频锐度 sharp、trace-retrace 差 trdiff、行高度标准差 zstd；
- `featlib_synth.py`：105 维窗口特征（相对扫描前 100 行基线的 lr 分位/均值/最大值、趋势、滞后参考 rise、sharp/trdiff/zstd 相对变化等）；
- `featlib_levels.py`：37 维残差档位特征（12 档 `level/threshold` 的 32/96 行滚动均值与基线差、档位数、最大/求和残差）；
- 流式实现 `online_feats.py` / `online_levels.py` 与离线逐位一致（差 0.0）。

### 3.2 退化检测 p_deg
- `train_synth_det2.py`：HistGBDT（300 轮、63 叶），合成训练 800 段逐行样本（158 维特征，跨行 stride 2）；
- 第 y 行 p_deg = P(已退化 | 特征_y, y ≥ 103)；y < 103 强制 0（规范保证 onset ∈ [103, 921]）；
- τ=0.9673（40 段干净扫描的第 3 高尖峰之上一个浮点数，FAR=2/40=5%）。

### 3.3 退化分类（5 类中的 1–4 类）
- `train_synth_cls.py`：在合成触发段上训练 4 类 HistGBDT（63 维特征：以触发锚点 y* 对齐的 lr 抬升窗口、跳变 vs 渐进、斜率、12 档残差变化、sharp/zstd 变化、pitch 等）；
- 在最后一行（y=1023）输出 4 类概率；前面每行返回 `[1−p, p/4, p/4, p/4, p/4]`（合法概率，评分只用最后一行）。

### 3.4 逐行半径回归
- `explore_radius2.py`：HistGBDT 回归（34 维中心滚动窗口特征：exp(lr) 分位 32/64/128 窗、基线、D=表观−基线、扫描级峰值、pitch 等）；
- 在 `finalize()` 中对整段 lr 序列逐行预测（非因果允许），clip 到 [R0, 80] nm；仅在 1–2 类上评分，所以不做触发门控（未触发也照常估计，修掉了基线"未触发→预测 2nm"的大误差）。
- 关键：用**中心窗口**（非因果，finalize 允许）替代基线 RiseTracker 的滞后校正，使变钝斜坡和断裂阶跃都能紧贴真值。

### 3.5 表面重建
- `level_image` + `erode_rows`（官方函数，self-contained 在 `detector.py`）；
- 用 §3.4 的逐行半径作为腐蚀针尖（量化为 R0·1.25^k 阶梯，depth 12 nm），替换基线半径。

## 4. 消融与细节（val 50）

| 版本 | valid / prem / miss | 延迟 mean / median | macro-F1 | 半径 RMSE | 表面 RMSE |
|---|---|---:|---:|---:|---:|
| 官方基线 | 16 / 1 / 23 | 283.2 / 184.0 | 0.251 | 12.07 / 9.58 | 3.64 / 2.58 |
| 检测 v1（105 维，无 levels） | 21 / 0 / 19 | 258.8 / 201.0 | 0.427* | 6.53 / 5.27 | 3.28 / 1.39 |
| 检测 v2（+37 维 levels，158 维） | 24 / 2 / 14 | 212.8 / 168.5 | 0.427* | 6.53 / 5.27 | 3.28 / 1.39 |
| 检测 v3（2000 段，单模型） | 23 / 1 / 16 | 220.6 / 168.5 | — | 5.76 / 5.87 (v2 rad) | — |
| **v5 = max(det v2, det v3) + cls big + rad 平均** | **26 / 2 / 12** | **200.3 / 168.5** | **0.5532（官方）** | **6.00 / 4.87** | **3.19 / 1.28** |
| 检测 v2 合成 holdout（200 段） | 105 / 1 / 54 | 246.3 / 130.5 | 0.684（触发 95 段上 4 类 acc） | 5.76 / 4.48 | — |

\* 分类与半径/表面模块未随检测 v1→v2 重训；macro-F1 为离线组合数（检测 v1 + 分类 v1）。表面重建变体：用真半径上限 3.15 / 1.10；`gain=1.0, depth=12, q=1.25` 取 3.28 / 1.39；`depth=16` 均值 3.24 但中位 1.45。

分类细节（val，检测 v1 触发 19 段退化）：4 类准确率 63.2%（合成 holdout 68.4%）；5 类混淆矩阵（真 × 预测）：
```
      pred0 p1 p2 p3 p4      (行=真类 0..4)
cls0 [ 10   0  0  0  0]
cls1 [  2   6  1  1  0]
cls2 [  6   0  3  0  1]
cls3 [  8   0  0  2  0]
cls4 [  3   3  2  0  2]
```

## 5. 失败/被否定的思路（已写入代码或文档，不重复踩坑）

1. **手工阈值报警器**（lr 滑动中位差）：干净扫描自身波动大 → τ 被顶到 1.1–1.8 log 单位 → 只触发 4–10/40。❌
2. **真实 150 段上的监督 GBDT（v1/v2/v3）**：train 完美、val FAR 60–70% → 过拟合扫描内容。❌（换合成数据才解决）
3. **RiseTracker 参数扫描**：官方参数最优。❌
4. **双针尖（类 3）2D 特征**（`explore_ghost*.py`、`ghost_feats.py`、`curv_feats.py`）：
   - 窗口 2D 自相关 / 峰对位移投票差：合成 AUC 0.71、真实 0.64–0.69；
   - 方向曲率各向异性（慢扫 vs 快扫）：合成 AUC 0.58、真实 0.69；
   - 峰对投票在部分扫描极强（val_046 真实偏移处 51 对/0.31 vs 基线 0；val_047 71 对；syn93 54/0.33），但对平滑表面（1 nm 的 bacteria/beads 无局部极大）和小偏移（1–3 px，鬼影与真峰融合）检不出；
   - manifest `max_abs_D_nm`：val 10 段类 3 中 4 段 D ≤ 2.7 nm（0.29/0.86/2.46/2.71），物理上几乎不可见（circular/linear fibers）；强可见的 6 段 D=5–63 nm。
   → 类 3 目前仅 2/10 触发；是最大短板。
5. **`decision_function` 替代 predict_proba**：单调等价，结果完全一致（无增益）。
6. **`y<103` 的 p_deg 未置 0**：会让干净扫描峰偏高（τ 0.9894 vs 0.9817），置 0 后多捞回 3 段。

## 6. 局限与诚实声明

- 所有数字均为公开 val；隐藏 test（50 段）未见过，合成训练与官方数据同分布（同模拟器），但未验证。
- 合成数据仅含解析表面（占官方 train 88%、val 82%）；afMLevel/SimuScan 表面未覆盖（val 中的 9 段）。
- 检测 v2 有 2 段 premature（早报罚 1024−y0，与漏报同罚）；类 2 断裂漏 5–6 段、类 3 双针尖漏 7–8 段。
- 分类模型在检测 v2 下未重训（锚点 τ 仍为 0.9894 时候的设定）；半径/表面模块与检测版本无关。
- 官方 harness 的单段运行时间：detector_v2 在 6 进程并发下平均 128 s/段（单段单独跑 ~35–80 s；基线 53.6 s/段）。

## 7. 复现步骤（文件地图）

```
submission/
  detector_v5.py        最终提交 Detector（max(det v2, det v3) 检测 + cls big 分类 + 半径 v1+v2 平均 + 腐蚀表面）
  detector_v4.py        上一版（v2 检测 + v1 分类锚点修正）；detector_v3.py / detector_v2.py 为历史版本
  detector_v1 对照：detector.py（官方基线等价实现）
  detector.py           self-contained 官方基线函数（apparent_log_radius / RiseTracker / erode_rows / level_image 等）
  online_feats.py       流式 105 维特征（与 featlib_synth 逐位一致）
  online_levels.py      流式 37 维 levels 特征（与 featlib_levels 逐位一致）
  stream_features.py    分类/半径特征函数（与训练脚本逐位一致）
  featlib_synth.py      离线 105 维特征
  featlib_levels.py     离线 37 维 levels 特征
  models/               det_synth_v1/v2/v3_model.joblib, cls_synth_v1/big_model.joblib, radius_v1/v2_model.joblib
  synth_gen.py          合成扫描生成 + 逐行特征（synth/feat/*.npz, synth/meta.jsonl）
  train_synth_det.py    检测 v1（105 维，1000 段）
  train_synth_det2.py   检测 v2（158 维，1000 段）
  train_synth_det3.py   检测 v3（158 维，2000 段）
  train_synth_cls.py    分类 v1（1000 段）
  train_synth_cls_big.py 分类 big（2000 段）
  explore_radius2.py    半径回归 v1（1000 段）
  train_radius2.py      半径回归 v2（2000 段）
  eval_det_ens.py       检测集成评估（max(p2,p3) 最佳）
  postproc_sweep.py     p_deg 因果平滑扫描（阴性）
  ghost_cnn_*.py, explore_rowcorr.py   双针尖补充实验（阴性/弱）
  explore_surface.py / eval_recon.py   表面/半径真值重建与评估
  explore_ghost*.py / ghost_feats.py / curv_feats.py   双针尖 2D 特征探查（阴性结果）
工作区数据：work/afm_3.10/synth/（合成特征 1000 段 + joblib 模型）、cache/（200 段真实缓存 + raw + rich_val/rich_train + truth）、runs/{v2_val,v3_val}/
```
