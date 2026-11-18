# issue #4 实验记录（目标变换 + holdout 标定）

## issue #4：目标变换与 holdout 标定（未达 1% 线）

依据 `docs/issue4.md`（2026-11-17，改进要求）尝试了「目标变换 + 训练侧 holdout 标定」方向，结论如下。全部实验**只用 public/train 拟合**，public/validation 仅用于评分；父检查点、seed、累加步数、Adam 状态均未改写。

### 方法

- 目标变换（新增 `--target-transform`，默认 `none`）：训练目标改为 `sqrt(RUL)` 或 `log1p(RUL)`，标准化与损失都在变换空间进行，预测时反变换并截断为非负。`sqrt` 适合压住低 RUL 段的正偏差，`log1p` 压得更狠但会把高 RUL 段拉低。
- 训练侧标定（新增 `--target-calibration linear_holdout`，默认关闭）：训练结束后在**留出训练发动机**（样本 ID 中 `unit % 4 == 0`，共 27,821 行）上拟合单调线性映射 `y ≈ a·p + b`，写进 checkpoint 的 `meta.target_calibration`，预测阶段自动应用。不使用 validation 拟合，也不改动预测的输入/输出 schema。
- 两个参数都不传时，训练与预测行为与官方基线逐位一致（回归见下）。

### 结果（public/validation，23,049 行）

| 配置 | 训练 | 原始 RMSE | 标定后 RMSE | MAE | low | mid | high |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 父模型 | — | 52.8686 | — | 38.8998 | 37.41 | 41.33 | 72.93 |
| sqrt, 300ep, lr 0.0007, b256 | ~130s | 51.3138 | 50.8530 | 36.8713 | 33.40 | 41.87 | 70.21 |
| sqrt, 200ep, lr 0.0007, b128 | ~52s | 51.0122 | 50.8083 | 36.8582 | 33.35 | 42.00 | 70.05 |
| sqrt, 200ep, lr 0.0007, b64 | ~67s | 51.1353 | **50.7476** | 36.7055 | 32.96 | 42.46 | 69.82 |
| sqrt, 400ep, lr 0.0005, b64 | ~130s | — | 52.7284 | 38.1197 | 33.55 | 45.56 | 71.98 |
| log1p, 100ep, lr 0.001, b256 | ~21s | 52.8361 | — | 36.1240 | 26.11 | 38.69 | 79.08 |

> 分组定义：按 validation 真实 RUL 三分位切 `low/mid/high`，与 Harness 门禁同口径。验收上限：high ≤ 72.93×1.05 = 76.58、mid ≤ 43.40、low ≤ 39.28。

### 结论

1. **最优可行候选 = sqrt + 200ep/lr 0.0007/b64 + holdout 线性标定，RMSE 50.7476**（相对 51.0736 改善 0.64%），三组均满足 ≤5% 退化（low 32.96、mid 42.46、high 69.82），高估率由 0.572 降到 0.638（标定后略升，说明尾部被拉回但低 RUL 段不再被系统性压低）。
2. **未达到 issue #4 的 1% 通过线 50.5629**，差距 0.185。目标变换单独使用只能到 51.31–51.51；log1p 会牺牲高 RUL 段（high 79.08，超出组限）；单纯标定会把 mid 抬高；400ep/lr 0.0005 训练不稳（52.73）。
3. 标定收益存在“自评”成分：用偶数/奇数发动机分半训练做 out-of-fold 校验时，跨模型可迁移的斜率只有 1.014（全量模型留出段上拟合到 1.023），说明线性映射的可迁移部分有限，不能据此宣称稳定突破。
4. 未采用的路（供队长决策）：按 settings 工况分群输出偏置/专家混合（issue 方向②）、0.5/0.9 分位双头（方向④）。方向② 在父模型上做过 settings 线性校正，validation 52.3360，仍不足以过线。

### 复现

```bash
cd tasks/c-engine
PKG="../../竞赛训练包/cpu-c-guide-20261110-v1"
python -m baselines.train --profile C --resume "$PKG/checkpoint.npz" \
  --train "$PKG/public/train.jsonl" --validation "$PKG/public/validation.jsonl" \
  --epochs 200 --learning-rate 0.0007 --batch-size 64 \
  --target-transform sqrt --target-calibration linear_holdout \
  --output runs/issue4-best
```

回归（VM，Python 3.12.3 / NumPy 1.26.4）：`python -m unittest discover -s tasks/c-engine/tests -v`、`(cd tasks/c-engine && python -m unittest discover -s baselines/tests -v)`、`python scripts/check_adapter.py c-engine` 全部通过；父检查点仍输出 `rmse=52.8685725661115`、`predict={"outputs":{"value":178.08005288179857}}`，即不改参数时与官方一致。
