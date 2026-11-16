# C：涡扇发动机剩余寿命预测

负责人：成员 4 ｜ 分支：`feat/c-engine`

## 任务

- 输入：`inputs.settings`（3 项运行设置）+ `inputs.sensors`（21 项传感器）
- 输出：剩余循环数，非负
- 主指标：RMSE；辅助：MAE、NASA 非对称误差分数，越低越好
- 官方基线：RMSE **52.87** 循环，MAE **38.90** 循环

## 数据

- 训练：`竞赛训练包/cpu-c-guide-20261110-v1/public/train.jsonl`（113,089 条）
- 验证：`public/validation.jsonl`（23,049 条）
- 覆盖 FD001–FD004，必须按**整台发动机**隔离
- 预测时只能使用当前及过去的循环，不能使用未来循环

## 初始化本目录

```bash
cp -r 竞赛训练包/cpu-c-guide-20261110-v1/baselines tasks/c-engine/baselines
python3 scripts/check_adapter.py c-engine
```

## 实验记录（2026-11-16；训练 `public/train`，指标 `public/validation`）

| 实验 | 配置 | 累计 epoch | RMSE | MAE | NASA 分数 | 结论 |
| --- | --- | --- | --- | --- | --- | --- |
| 官方基线 | 官方 checkpoint | 15 | 52.869 | 38.900 | 252,655 | 复现通过 |
| 长训练 | lr=0.001 × 200 | 215 | **51.004** | 36.780 | 175,248 | RMSE 最优（-3.5%），但 FD003 出现严重高估 |
| **主推** | **lr=0.001 × 100** | **115** | **51.074** | **36.685** | **165,117** | **RMSE -3.4%，NASA -34.7%，最稳** |
| batch 调小 | lr=0.001 × 60，batch=64 | 75 | 51.282 | 37.197 | **142,927** | **NASA 最优（-43.4%）** |
| 低学习率 | lr=0.0005 × 60 | 75 | 51.879 | 37.697 | 206,591 | 无明显优势 |
| 非对称损失 | `1+0.5·1[高估]` | 30 | 53.006 | 37.246 | 462,044 | 失败：压低预测→低估爆炸 |
| 非对称损失 | `1+1.0·1[高估]` | 30 | 54.234 | 37.442 | 768,419 | 更差，方向不成立 |
| 尾部加权 | RUL≥200 权重 2 | 115 | 52.184 | 38.814 | 175,457 | 无增益：不如普通长训 |
| FD004 加权 | ×2 | 115 | 51.384 | 37.089 | 160,506 | 无显著收益 |

完整 19 组见 `analysis/results.md`；逐区间误差分析见 `analysis/error-analysis.md`。

## 关键结论

1. 主指标 RMSE 最优：`lr=0.001` 再训 200 epoch（累计 215）→ 52.869 → **51.004**（-3.5%）；
   再训 100 epoch（累计 115）→ **51.074**（-3.4%）。两者只差 0.07，主推 **100 epoch**：
   200 epoch 在 FD003 出现「真实 88–130、预测 284–324」的严重高估，NASA 反而变差。
2. RMSE 与 NASA 分数方向不完全一致：NASA 最低是 **batch=64、lr=0.001、60 epoch** →
   **142,927（-43.4%）**，RMSE 51.282 也接近最优，是「RMSE 与 NASA 兼顾」的备选。
3. NASA 分数由真实 RUL 200+ 的 FD004 长寿命发动机主导（基线占 **96.3%**，e200 降到 76.0%），
   模型预测仍被压缩在约 40–190 的区间；单独追 NASA 容易过拟合这几台发动机。
4. 对高估加权的损失在 15 epoch 内反而恶化 NASA —— 单纯压低预测会把大量样本推入
   「低估」分支，`exp(-d/13)` 随 |d| 增长，总分反而爆炸。
5. 对 RUL≥200 样本加权（权重 2）不再带来 NASA 收益（175,457，比普通长训更差），
   RMSE 退化到 52.184 → 该方向不成立，不采用。

## NASA 分数实现

`experiments/nasa.py`：

```text
d = pred - true
d <  0（低估）: exp(-d / 13) - 1
d >= 0（高估）: exp( d / 10) - 1
score = mean(上式)
```

> 官方 C-MAPSS 论文的分数是测试集所有样本的**求和**；这里用**每行均值**，便于跨子集、跨
> 验证集比较，排序与求和口径一致。平台若按总和给分，乘以行数即可换算（23,049 行）。

同时输出按 FD 子集、按真实 RUL 区间（0/50/100/150/200+）的 RMSE / MAE / NASA / 高估率，
用于 `analysis/diagnostics.md` 与 `error-analysis.md`。

## 复现实验

```bash
python3 tasks/c-engine/experiments/run_experiments.py \
  --package 竞赛训练包/cpu-c-guide-20261110-v1 \
  --out tasks/c-engine/analysis
```

6 核 CPU（VM，6.0.2 内单线程 NumPy）实测约 **5.5 分钟（331 秒）**，覆盖 18 组实验（13 组超参 + 2 组非对称损失 + 3 组加权），输出 `results.json`、
`results.md`、`diagnostics.md`。训练只用 `public/train.jsonl`，评分只用 `public/validation.jsonl`（不泄漏）。只跑其中几组做快速复现时用 `--only`：

```bash
python3 tasks/c-engine/experiments/run_experiments.py \
  --package 竞赛训练包/cpu-c-guide-20261110-v1 --out /tmp/quickcheck \
  --only lr0.001_e100,w_highrul1_e100
```

## 代码质量与验证

- 训练循环只有一份：`experiments/run_experiments.py::fit` 与官方 `Model.fit` 逐位一致（同一 RNG 流、
  batch 顺序、梯度裁剪 5.0、Adam 更新）；`sample_weight` / `over_weight` 只改损失权重，不改数值路径。
- 数据口径：18 组实验全部只在 `public/train.jsonl`（113,089 行）上续训，只在
  `public/validation.jsonl`（23,049 行）上评分；`lr0.001_e100` 与官方标准入口
  （`baselines.train --epochs 100 --learning-rate 0.001`）两次独立运行结果一致：
  **RMSE 51.07364086724177 / MAE 36.68510290083291**。
- `experiments/nasa.py`：输入形状 / 有限性 / 非空校验、溢出保护、按 meta 分组向量化、诊断表生成。
- `adapter.py`：入口文件检查、路径与参数校验、原子写 `checkpoint.parent.json`、子进程返回值检查。
- 16 个 NASA 单元测试 + 官方 9 个基线测试 + `ruff check --select E,F,W,B --line-length 120` 零问题：

```bash
python3 -m unittest discover -s tasks/c-engine/tests
(cd tasks/c-engine && python3 -m unittest discover -s baselines/tests)
python3 -m ruff check tasks/c-engine/adapter.py tasks/c-engine/experiments tasks/c-engine/tests \
  --select E,F,W,B --line-length 120
```

## 记录到 SwanLab

已完成 3 条公开记录（组织 `crmd_bjut`，项目 `industrial-self-evolution`）：

| 阶段 | 实验名 | RMSE（前→后） | 链接 |
| --- | --- | --- | --- |
| p10 基线复现 | `20261115_member4_p10_engine-baseline_v1_none_s42` | 82.37 → 52.87 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/vukynv0n |
| p30 降学习率长训 | `20261115_member4_p30_engine-mlp_v1_lr0.001-e100_s42` | 52.87 → 51.07 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/uzrlhxse |
| p30 学习率对照 | `20261115_member4_p30_engine-mlp_v1_lr0.002-e100_s42` | 52.87 → 51.23 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/jeq1wp1t |

复现命令：

```bash
export SWANLAB_API_KEY=...   # 团队组织 crmd_bjut 下的账号
python3 scripts/train_logged.py \
  --package-root tasks/c-engine --profile C \
  --train 竞赛训练包/cpu-c-guide-20261110-v1/public/train.jsonl \
  --validation 竞赛训练包/cpu-c-guide-20261110-v1/public/validation.jsonl \
  --from-baseline 竞赛训练包/cpu-c-guide-20261110-v1/checkpoint.npz \
  --epochs 100 --learning-rate 0.001 \
  --output tasks/c-engine/runs/p30-lr001-e100 \
  --experiment-name 20261115_member4_p30_engine-mlp_v1_lr0.001-e100_s42 \
  --member member4 --stage p30 --hypothesis "lr=0.001 长训降低 RMSE 与 NASA 分数" \
  --mode online
```

## 文件

- `experiments/nasa.py`：NASA 分数与分区间报告
- `experiments/run_experiments.py`：18 组变体实验（13 组超参 + 2 组非对称损失 + 3 组加权），`--only` 支持子集复跑
- `tests/test_nasa.py`：NASA 分数、分组报告与诊断输出的 16 个单元测试
- `analysis/error-analysis.md`：一页误差分析（子集 / RUL 区间 / 灾难样本）
- `analysis/results.{json,md}`、`analysis/diagnostics.md`：实验原始结果
