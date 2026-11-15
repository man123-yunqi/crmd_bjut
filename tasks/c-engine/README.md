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

## 实验记录（2026-11-15，公开验证集）

| 实验 | 配置 | 累计 epoch | RMSE | MAE | NASA 分数 | 结论 |
| --- | --- | --- | --- | --- | --- | --- |
| 官方基线 | 官方 checkpoint | 15 | 52.869 | 38.900 | 252,655 | 复现通过 |
| **主推** | **lr=0.001** | **115** | **51.089** | **37.308** | **143,111** | **RMSE -3.4%，NASA -43%** |
| 低学习率 | lr=0.0005 | 75 | 51.462 | 38.018 | **120,925** | NASA 最好，RMSE 略差 |
| 长训练 | lr=0.001 | 215 | 51.316 | 37.875 | 151,381 | 过拟合，不采用 |
| 非对称损失 | `1+0.5·1[高估]` | 30 | 52.705 | 37.032 | 431,876 | 失败：压低预测→低估爆炸 |
| 非对称损失 | `1+1.0·1[高估]` | 30 | 54.250 | 37.453 | 752,224 | 更差，方向不成立 |
| 尾部加权 | RUL≥200 权重 2 | 115 | 52.183 | 39.525 | **88,534** | NASA -65%，但中段退化 |
| FD004 加权 | ×2 | 115 | 51.720 | 38.062 | 169,267 | 无显著收益 |

完整 19 组见 `analysis/results.md`；逐区间误差分析见 `analysis/error-analysis.md`。

## 关键结论

1. 主指标 RMSE 最优：`lr=0.001`、再训 100 epoch（累计 115），RMSE 52.869 → **51.089**。
2. RMSE 与 NASA 分数方向相反：误差集中在真实 RUL 200+ 的 FD004 长寿命发动机，
   该区间占 NASA 总分的 **96%**（基线），模型预测饱和在 150–190。
3. 对高估加权的损失在 15 epoch 内反而恶化 NASA —— 单纯压低预测会把大量样本推入
   「低估」分支，`exp(-d/13)` 随 |d| 增长，总分反而爆炸。
4. 对 RUL≥200 样本加权（权重 2）能把 NASA 从 252k 降到 **88k**，代价是中段 RMSE 变大；
   该配置建议作为对照，在私有包上复核后再决定是否上线。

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

4 核 CPU 实测约 54 秒，覆盖 18 组实验（13 组超参 + 2 组非对称损失 + 3 组加权），输出 `results.json`、
`results.md`、`diagnostics.md`。只跑其中几组做快速复现时用 `--only`：

```bash
python3 tasks/c-engine/experiments/run_experiments.py \
  --package 竞赛训练包/cpu-c-guide-20261110-v1 --out /tmp/quickcheck \
  --only lr0.001_e100,w_highrul1_e100
```

## 代码质量与验证

- 训练循环只有一份：`experiments/run_experiments.py::fit` 与官方 `Model.fit` 逐位一致（同一 RNG 流、
  batch 顺序、梯度裁剪 5.0、Adam 更新）；`sample_weight` / `over_weight` 只改损失权重，不改数值路径。
- 全量复跑校验：18 组实验的 RMSE / MAE / NASA / 分组报告与 `analysis/results.json` **逐位相同**，
  `results.md`、`diagnostics.md` **字节级不变**（2026-11-15，VM，Python 3.12 / numpy 1.26.4）。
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
| p30 降学习率长训 | `20261115_member4_p30_engine-mlp_v1_lr0.001-e100_s42` | 52.87 → 51.09 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/uzrlhxse |
| p30 学习率对照 | `20261115_member4_p30_engine-mlp_v1_lr0.002-e100_s42` | 52.87 → 51.12 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/jeq1wp1t |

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
