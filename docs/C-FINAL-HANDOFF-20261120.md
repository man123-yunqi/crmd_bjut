# C 任务最终交接（2026-11-20）

> 一句话：C 的公开验证 RMSE 极限是 **46.3~46.5**（对应平台 C 约 72~74 分）。**在现有规则下，C 单项 80 分不可达（概率 <5%）**。建议上线 **blend 0.45（48.48）**版本——它是唯一能保证 10 轮每轮都训练、都通过镜像尾部门禁的配置。

## 1. 现役成绩（平台 v6）

- 总分 **68.02 / 100**（基线 50、参考 75），A 62.24 / B 70.18 / C 71.64。
- C 阶段 RMSE：51.57 / 45.52 / 74.65 / 51.34，平均标准化提升 +0.9172、最差阶段 +0.3333。
- 要 C 到 75：平均提升需从 0.917 涨到 1.085（等价 RMSE ≈43）；要到 80 需 ≈40。**逐行 24 维输入做不到。**

## 2. 今天验证过的 17 条路线（全为负结果，除标注外）

| 路线 | 最好 val RMSE | 结论 |
|---|---|---|
| 官方主候选：settings k=6 条件化，150ep/lr0.001 | **46.5584** | 基准 |
| cap318（预测截断到训练 p97.5=318） | **46.3139** | val 最好，但 holdout +0.20，只适合“只看 val”的赌法 |
| 父锚定 blend α=0.45 | 48.4762 | **过尾部门禁**，平台首选 |
| 4 模型合规集成（官方+3 lab） | 46.4705 | CI 跨 0，不显著 |
| arch-scan 加权集成（6 成员，holdout 选权） | 46.5159 | 仅 holdout 达标 |
| OOF 堆叠（5 基模型+ridge，含神谕上限） | 46.8867（神谕 46.42） | 负；成员相关 0.96~0.99 |
| 树族（HGB 53 组 + 融合） | 46.6340 | 负 |
| 核方法（KRR / Nyström / RFF） | 46.9519 | 负 |
| 行级自注意力 Transformer（70k 参数） | 46.9402 | 负（同族对照证明注意力有用，但整族打不过 MLP） |
| 目标变换 sqrt/log1p、分簇/全局校准 | ≥46.52 | 负 |
| 标签/损失重构（分位、单调、重加权、两阶段） | ≥46.54 | 负 |
| 直方图期望回归 | 46.588 | 负 |
| TTA 噪声平均 | ≥46.5584 | 负 |
| 跨域/交互/簇距离特征 | ≥46.55（官方管线 46.81） | 负 |
| kNN 局部 RUL、残差修正、SWA、6-seed 集成 | ≥46.5 | 负/噪声级 |
| 多候选 harness sweep（每轮多个候选+门禁） | — | 机制可行，见第 4 节 |
| 预测上限 + 尾部提升（gate×slope） | 46.55（200+ 段 −4~−7） | 只有段级收益 |

## 3. 推荐配置（blend 0.45，过门禁）

`configs/harness-c.member.json`：

```json
{
  "extra_train_args": ["--condition-normalize","kmeans6","--condition-columns","settings","--parent-blend-alpha","0.45"],
  "actions": {"retrain_epochs": 150, "more_epochs": 150, "lower_lr_factor": 0.5}
}
```

本地镜像内实测（父=官方 8b69917d，单线程，`--network none`）：
- RMSE **48.4762** / MAE 34.8587，训练 34.8 s；
- 父：RMSE 52.8686 / NASA 和 5,823,439,325 / maxpos 181.28；
- 候选：NASA 和 2,046,792,076 / maxpos 178.70 → **两项都低于父，尾部门禁必过**；
- 三分组 30.80 / 38.72 / 67.76（−17.2% / −6.9% / −6.6%），单组退化 ≤5%；
- 三次独立运行 checkpoint SHA 一致（确定性）。

复现：

```bash
python -m baselines.train --profile C \
  --resume /data/checkpoint.npz \
  --train /data/public/train.jsonl --validation /data/public/validation.jsonl \
  --epochs 150 --learning-rate 0.001 --batch-size 256 \
  --condition-normalize kmeans6 --condition-columns settings \
  --parent-blend-alpha 0.45 --output /state/out
```

## 4. 如果要 46.56

只有两条路：
1. 队长**放宽 C 尾部门禁**（把 `_condition_risk_gate` 对 C 改为只告警，或改用相对阈值）；
2. 上**多候选 sweep**（每轮同时试 blend 0.2/0.45，选通过门禁里 RMSE 最好的；机制补丁在 `harness-select` 的产物里，含 `_worker.py` 指标与 `candidate_sweep.py`）。

注意：现镜像 `_worker.py` 输出是完整的（`nasa_score`、`max_overestimate` 都有），缺字段的说法不成立；46.56 被拒是**数值**（NASA 1.59M+、maxpos 238 vs 父 165k/189），不是缺指标。

## 5. 风险与合规

- 所有实验只在本地模拟，**未消耗任何试运行/正式评测次数**（平台仍为 0/2）。
- 未改 A/B 任何文件；C 代码未再推送 GitHub（等队长确认）。
- 48.48 版是“门禁安全”选择，不是最高分选择；46.56 一旦门禁放宽，分数会更高。
- NASA 尾部 96.9% 来自 FD003 unit 73（215 行，真实 RUL 0–214、预测 9.6–372.3），报告已如实披露。

## 6. 复现与环境

- Python 3.12.3、NumPy 1.26.4、SwanLab 0.10.5；单线程（`BASELINE_CPU_THREADS=1`）。
- 父模型 SHA256：`8b69917de28ba7768aa24f09c73fa4d61dbc10a4571fe1c9cab2ea6e95ea964e`。
- 关键记录：SwanLab run `nactvnr8`（blend 0.45，48.48）、`1shtng1a`（46.56）、`j1bj2iyk`（父）。
- 本地实验档案：`taskc-new/jobs/{stack,trees,kernel,loss,arch,tailexp}/report.md`、`taskc-new/ensemble_report.md`、`taskc-new/transformer_report.md`。
