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
   同一协议下的 40 / 60 epoch 分别为 51.319 / 51.768，均劣于 100 epoch（见预算表），
   所以 100 epoch 是当前预算下的最优可行点，而不是“越多越好”。
2. RMSE 与 NASA 分数方向不完全一致：NASA 最低是 **batch=64、lr=0.001、60 epoch** →
   **142,927（-43.4%）**，RMSE 51.282 也接近最优，是「RMSE 与 NASA 兼顾」的备选。
3. NASA 分数由真实 RUL 200+ 的 FD004 长寿命发动机主导（基线占 **96.3%**，e200 降到 76.0%），
   模型预测仍被压缩在约 40–190 的区间；单独追 NASA 容易过拟合这几台发动机。
4. 对高估加权的损失在 15 epoch 内反而恶化 NASA —— 单纯压低预测会把大量样本推入
   「低估」分支，`exp(-d/13)` 随 |d| 增长，总分反而爆炸。
5. 对 RUL≥200 样本加权（权重 2）不再带来 NASA 收益（175,457，比普通长训更差），
   RMSE 退化到 52.184 → 该方向不成立，不采用。

## 种子方差（2026-11-16；4 核 / 4 线程）

对前两名配置各跑 3 个 seed（42/43/44，训练 `public/train`、评分 `public/validation`），
完整表见 `analysis/seed-variance.md`（`results.md` 同步）：

| 配置 | RMSE 均值 ± 标准差 | NASA 均值 ± 标准差 | 单次 RMSE |
| --- | --- | --- | --- |
| lr0.001_e100 | **51.391 ± 0.598** | 186,023 ± 36,998 | 51.074 / 51.018 / 52.080 |
| lr0.001_e60_b64 | 51.498 ± 0.705 | 246,492 ± 153,808 | 51.282 / 52.286 / 50.926 |

- 相对基线 52.869 的平均改善 **-1.478 循环**，种子标准差 0.598 ≈ 提升幅度的 40%；
  最差 seed（52.080）仍优于基线，方向稳定，但不能宣称“每次都能跑到 51.07”。
- 两个配置 RMSE 均值只差 0.11（< 种子标准差），RMSE 上不可区分；`e60_b64` 的 NASA 方差达 15 万，
  只作对照、不作为上线依据。
- 确定性：`lr0.001_e100` seed 42 连跑两次，参数 SHA-256 完全一致（计时 27.8s / 40.7s 只是机器负载差异）。

## 配置取舍（RMSE 与 NASA）

- **主推 100 epoch**：RMSE 51.074（-3.4%）、NASA 165k；平台主指标是 RMSE，最差分组也在门禁内。
- 60 epoch + batch 64：seed 42 的 NASA 142,927 最好，但种子间 14.3 万–42.3 万剧烈波动，**只作对照**。
- 200 epoch：RMSE 51.004 略优，但 FD003 出现「真实 88–130 → 预测 284–324」的高估，NASA 变差、风险高，
  不上线。

## Harness 闭环验证（2026-11-16）

```bash
python3 -m harness.cli init --config configs/harness-c.member.json --force
python3 -m harness.cli run  --config configs/harness-c.member.json \
  --batch <含 train.jsonl / validation.jsonl 的真实目录> --force-action retrain_lower_lr
```

输出：`action: retrain_lower_lr(epochs=100, learning_rate=0.001)`、`decision: accept`、
candidate RMSE **51.0736** / MAE 36.6851、gate accepted（最差分组 `target:high` 仍在限内）、训练 32.8 s。
`retrain`（profile 的 0.002）与 `retrain_lower_lr`（0.001）的分叉在 `harness/actions.py`，闭环须走后者。

SDK 口径（11/17 更新，以此为准）：队长已在 `harness/sdk_runner.py:106-108` 把 C 的 retrain
基准学习率设为 **0.001**，`retrain_lower_lr` 再乘 `lower_lr_factor=0.5` → **0.0005**。
旧本地 CLI 的 profile 学习率 0.002（`baselines/configs/C.json`）只影响 `harness/actions.py`
直接读 profile 的旧路径，不再代表 SDK 行为。README 此前“retrain 仍是 0.002、建议给 retrain
增加学习率覆盖”的提示已过期；该问题在 SDK 中已修正，**不需要再改 `harness/`、`configs/`**。
学习率必须看每次决策里实际执行的 `learning_rate`，不能按动作名猜。

## 精度—耗时—高估风险（2026-11-17，issue #3）

同一父检查点、同一 seed、lr=0.001、batch=256，仅改 epoch；完整表（1 线程/4 线程标签、按 RUL 区间与
FD 子集）见 `analysis/budget-table.md`，原始计时与参数 SHA-256 见 `analysis/budget-{4t,1t}.json`。

| 线程/限额 | epoch | 训练中位/最大 (s) | 验证 predict (s) | RMSE | MAE | 高估率 | 正误差 P95/P99 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4t / taskset 0-3 | 40 | 6.5 / 6.5 | 0.02 | 51.3193 | 37.3223 | 56.8% | 80.5 / 106.3 |
| 4t / taskset 0-3 | 60 | 9.6 / 10.0 | 0.02 | 51.7675 | 37.6226 | 57.8% | 82.8 / 108.6 |
| **4t / taskset 0-3** | **100** | **16.2 / 16.4** | 0.02 | **51.0736** | **36.6851** | 56.0% | 80.7 / 106.1 |
| 4t / taskset 0-3 | 200 | 33.2 / 33.2 | 0.03 | 51.0044 | 36.7804 | 59.1% | 81.4 / 108.3 |
| 1t（正式镜像口径）/ taskset 0 | 100 | 15.6 / 18.7 | 0.03 | 51.0736 | 36.6851 | 56.0% | 80.7 / 106.1 |

- 单 BLAS 线程与 4 线程差异在噪声内（16.2 vs 16.2 s 中位，1t 三次 15.6/18.7 极值），
  说明 MLP 小批量下线程数不是瓶颈；正式镜像按单线程计时即可，不存在“线程导致超时”。
- 三个预算里 100 epoch 最优：40 / 60 更省时但 RMSE 更差；**60 epoch 甚至劣于 40**，短线不单调，
  所以不能把“更少 epoch”默认当成降级方案。
- 200 epoch 用双倍时间只换来 0.07 RMSE，且高估率升到 59.1%、FD003 高估率 69.1%，不采用。
- 计时噪声：同一 100 epoch 配置在不同批次为 **15.6–27.8 s**；不同批次、不同线程的秒数不可直接比较。
  60 epoch + batch=64 仍只作 NASA 指标对照，不是“更快的降级配置”（它本身更慢：36–42 s）。
- 没有找到同时满足“显著更快 + 指标可接受”的替代配置；若平台预算收紧，优先建议缩短验证/上报开销，
  而非降低 epoch。复现：`budget_table.py --tag 4t/1t` + `--report`（3 次重复的中位数/最大值）。

## 高估尾部（issue #3）

主推 100 epoch 的误差口径：`error = pred - true`，正值 = 高估；分位数取自**正误差子集**，不是全样本。

- 整体：高估率 56.0%，正误差 P95 **80.7**、P99 **106.1**、最大 **189.2** 循环。
- 按真实 RUL：50–100 区间高估率 **85.5%**（P95 88.2）；0–50 高估率 64.1%；100–150 67.9%；
  150–200 30.2%；200+ 只有 7.3% 高估但 RMSE 97.65（普遍低估），即预测整体被压缩在约 40–190。
- 按 FD：FD003 最高估（61.0%，最大 189.2），FD004 RMSE 最高 62.37。
- 已知严重高估样本仍集中在 FD004 长寿命发动机（真实 397–434 → 预测 120–190）；
  这是训练集 RUL 上限压缩导致的系统性低估尾，不是随机噪声。
- 该统计只作风险证据，不改成硬门禁；阈值与取舍由队长按平台预算决定。

## 三轮续训与候选拒绝链（issue #3）

`experiments/retrain_chain.py` 用**真实** `harness.gates.compare`（rmse/lower/min_delta 0.01/
max_group_delta 0.05/max_train_seconds 900）和 `harness/_worker.py` 的 target 三分位分组，
从密封父检查点连续跑三轮；候选检查点默认跑完即删（不入库）。

| 轮 | 父 | 父 SHA-256 | 动作 | 实际 lr | epochs | 累计 | RMSE | 相对父 | 门禁 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r1 | 密封 checkpoint | `abe506d33053` | retrain | 0.001 | 100 | 115 | 51.0736 | +3.40% | accept |
| r2 | r1 | `647f815e2fd7` | retrain_lower_lr | 0.0005 | 100 | 215 | 50.7599 | +0.61% | reject |
| r3 | r1（实际选中父模型） | `647f815e2fd7` | retrain | 0.001 | 100 | 215 | 51.0044 | +0.14% | reject |

- 第二轮绝对 RMSE 反而更好（50.7599），但 +0.61% < `min_delta=1%`，按现行门禁必须拒绝；
  这说明门禁偏保守，能防“为微小公开增益换风险”。是否放宽是队长决定，成员不动门禁。
- 第三轮证明拒绝后仍从**实际选中的父模型**（r1）续训，而不是从被拒候选继续；父 SHA 与 r1 候选一致。
- 同份公开投影连续三轮只证明状态与续训路径，不等于多个未知私有批次。

## 预算不足与中断夹具（issue #3）

`experiments/failure_fixture.py` 在真实训练跑到一半时 SIGKILL，并检查四条不可破坏的约束：

- 子进程非零退出（SIGKILL → -9）；
- 输出目录不会写出 `checkpoint.npz`（半成品不会被当成成功候选）；
- 父检查点 SHA-256 前后一致（失败轮不修改父模型）；
- `Model.load` 对不完整目录直接抛错（预测端读不到半成品）。

本地实测：`killed_while_running=true`、`returncode=-9`、`artifacts=[]`、父 SHA 不变、
`incomplete_load_error="ValueError: checkpoint must be a regular file no larger than 16 MiB"`。
失败后的状态保留、轮次结束与父产物沿用属于公共 SDK 职责；本夹具与子进程行为说明供队长接入。

## 线程与确定性

- 种子 42/43/44 只用于**离线敏感性**（只改 RNG 批次顺序，不改特征/归一化）；
  正式续训固定父模型原始 seed 42、累计 epoch 与 Adam 状态，**不得**通过改写父检查点 seed
  追求更好结果；"普通续训"与"离线扰动实验"两种口径分开报告。
- 同一配置连跑两次参数 SHA-256 一致（`budget_table.py` 每次重复运行都校验；`seed_variance.py
  --repeat` 亦同）。
- 以上验证均走官方 `baselines` 训练入口，未改 `harness/`、`configs/`、`docs/`。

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
- 24 个单元测试（16 个 NASA + 8 个条件化/父锚定）+ 官方 9 个基线测试 + `ruff check --select E,F,W,B --line-length 120` 零问题：

```bash
python3 -m unittest discover -s tasks/c-engine/tests
(cd tasks/c-engine && python3 -m unittest discover -s baselines/tests)
python3 -m ruff check tasks/c-engine/adapter.py tasks/c-engine/experiments tasks/c-engine/tests \
  --select E,F,W,B --line-length 120
```

## 记录到 SwanLab

已完成 6 条公开记录（组织 `crmd_bjut`，项目 `industrial-self-evolution`）：

| 阶段 | 实验名 | RMSE（前→后） | 链接 |
| --- | --- | --- | --- |
| p10 基线复现 | `20261115_member4_p10_engine-baseline_v1_none_s42` | 82.37 → 52.87 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/vukynv0n |
| p30 降学习率长训 | `20261115_member4_p30_engine-mlp_v1_lr0.001-e100_s42` | 52.87 → 51.07 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/uzrlhxse |
| p30 学习率对照 | `20261115_member4_p30_engine-mlp_v1_lr0.002-e100_s42` | 52.87 → 51.23 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/jeq1wp1t |
| p10 官方父复测 | `20261117_member4_p10_C_official-parent_public-v1_none_s42` | 官方父 51.07 复测 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/j1bj2iyk |
| p30 工况条件化（prefix3，旧） | `20261117_member4_p30_C_condition-kmeans6_public-v1_cond150_s42` | 51.07 → 48.49 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/ae47dlp9 |
| p30 消融（同父同轮数、无条件化） | `20261117_member4_p30_C_plain_public-v1_plain150_s42` | 51.07 → 51.69 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/h7fceb2t |
| p30 settings 主候选（新） | `20261118_member4_p30_C_condition-settings-k6_public-v1_cond150_s42` | 51.07 → **46.56** | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/1shtng1a |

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
- `experiments/seed_variance.py`：前两名配置的多 seed 敏感性 + 重复运行确定性
- `experiments/budget_table.py`：精度—耗时—高估尾部对照（1t/4t 标签 + `--report` 合并）
- `experiments/retrain_chain.py`：三轮 accept/reject 闭环、真实门禁与父 SHA 链
- `experiments/failure_fixture.py`：训练中断/失败夹具与子进程行为说明
- `tests/test_nasa.py`：NASA 分数、分组报告与诊断输出的 16 个单元测试
- `tests/test_condition.py`：工况条件化与父锚定的 8 个单元测试
- `analysis/error-analysis.md`：一页误差分析（子集 / RUL 区间 / 灾难样本）
- `analysis/results.{json,md}`、`analysis/diagnostics.md`：实验原始结果
- `analysis/seed-variance.{json,md}`、`analysis/budget-table.md`、`analysis/retrain-chain.{json,md}`：seed、预算、续训链证据
- `analysis/issue5-experiments.md`：工况条件化（P1 机制）的完整实验记录

## issue #4：目标变换与 holdout 标定（未达 1% 线）

依据 GitHub issue #4（2026-11-17 改进要求；正文只在 issue，不在仓库）尝试了「目标变换 + 训练侧 holdout 标定」方向，结论如下。全部实验**只用 public/train 拟合**，public/validation 仅用于评分；父检查点、seed、累加步数、Adam 状态均未改写。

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

## issue #5：工况条件化（P1 机制，2026-11-18 更新：settings 列）

依据 GitHub issue #5（A/B/C 最终任务书）在官方父模型上验证「运行工况条件化」方向。**默认关闭**，不传参数时与官方基线逐位一致。

### 机制

- 用 C 真正的 **settings 三列**（列序 `sensors(21) + settings(3)`，即特征矩阵最后 3 列）做 KMeans：k=6（与 C-MAPSS 的 6 个工况一致）、固定 seed 42、20k 子采样、25 次迭代；聚类距离先按训练集 settings 均值/标准差标准化，避免量纲主导。
- 对每个簇的 21 个传感器通道单独计算均值/标准差；训练与预测时按样本最近的 settings 簇做簇内标准化（`clip(-10, 10)`）；settings 三列仍用全局统计量，网络结构、损失、优化器、schema 与输出格式不变。
- 检查点 `meta.condition_normalization` 记录 `columns="settings"`、簇中心、簇内统计与 settings 统计，预测时可完全复现；不含该字段的旧检查点自动回退为全局标准化。旧的「前 3 列（前 3 个传感器通道）」聚类保留为消融变体，可用 `--condition-columns prefix3` 复现。
- 可选保守变体：`--parent-blend-alpha α` 把新模型与父网络按 `α·新 + (1-α)·父` 混合；父权重、父 mean/scale 与父 target 缩放全部写入 checkpoint 的 `meta.parent_blend`，自包含、不依赖外部文件。

### 结果（public/validation，23,049 行）

**官方父模型复测（issue #5 指定父 SHA-256 = `8b69917de28ba7768aa24f09c73fa4d61dbc10a4571fe1c9cab2ea6e95ea964e`）**

| 变体 | RMSE | MAE | NASA | 高估率 | 正误差 P95 | P99 | 最大正误差 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 官方父模型（100ep） | 51.0736 | 36.6851 | 165,117 | 0.5604 | 80.7 | 106.1 | 189.2 |
| 同父续训 150ep（无条件化，消融） | 51.6860 | 36.7189 | 261,600 | 0.5360 | 81.0 | 109.6 | 199.3 |
| 条件化 prefix3-k6 150ep（旧列，消融） | 48.4946 | 33.7794 | 1,038,872 | 0.5430 | 75.9 | 115.8 | 222.9 |
| **条件化 settings-k6 150ep（主候选）** | **46.5584** | **32.3433** | 1,589,487 | 0.5488 | 73.2 | 116.0 | 238.2 |
| settings-k6 150ep + 父锚定 0.75（部署备选） | 46.8683 | 32.6594 | 299,457 | 0.5663 | 76.0 | 112.3 | 221.2 |
| settings-k6 200ep | 46.4318 | 32.5589 | — | — | — | — | — |
| settings-k6 300ep | 46.4322 | 32.3918 | — | — | — | — | — |

- 通过线 ≤ 50.5629（相对官方父 ≥1%）：主候选 46.5584，改善 **8.84%**。
- target 分组（门禁同口径，切点 72/145）：官方父 33.71 / 40.04 / 71.61 → 主候选 **26.41 / 37.77 / 66.09**（相对 −21.7% / −5.7% / −7.7%，三组全部改善，门禁允许 ≤5% 相对恶化）。
- FD 子集：父 39.24 / 40.19 / 50.54 / 62.37 → 主候选 36.87 / 38.22 / 45.49 / 55.87，四个子集全部改善。
- 长寿命区间（RUL≥200）：父 RMSE 97.647、平均偏差 −79.0、低估占比 92.7% → 主候选 87.999、平均偏差 −66.9、低估占比 89.1%，系统性低估收窄；但该区间只占 NASA 总量约 3%（父 87.6%），本版尾部风险并不在长寿命段。
- **真实整发动机 holdout**（把 `unit % 4 == 0` 的 27,821 行从训练中剔除、仅用剩余 85,268 行重训，再在这 27,821 行上评估）：父 RMSE 52.2704 / MAE 37.5754 / NASA 123,107 / 最大正误差 169.6 → 主候选 **48.7425** / **34.3736** / NASA 130,926 / 最大正误差 213.8。RMSE 在未见过的发动机上改善 **6.75%**，说明机制不是对验证集的过拟合；但 NASA 与最大误差反而略差，说明「单台目标尺度外推」是机制性风险，不只存在于验证集。
- 消融：同一官方父续训 150ep、不做条件化为 51.6860；旧的 prefix3 条件化为 48.4946；换成真正 settings 列后为 46.5584——说明收益来自「按真实工况分层」，而不是多训 50 epoch 或一般性的聚类平滑。
- 确定性：主候选两次独立运行 checkpoint SHA 一致（`sha256:33804f65794c0a79…`），训练 37.4–44.2 s（单线程，含缓存预热差异）；父文件训练前后 SHA 不变（`8b69917d…`）。
- 尾部风险：**96.9% 的 NASA 行均值（1,589,487）来自单台 FD003 unit 73**（215 行，真实 RUL 0–214、预测 9.6–372.3、最大误差 +238.2；其后 FD004 unit 201 占 1.7%、unit 179 占 1.3%）；父锚定 0.75 可把 NASA 压回 299,457、RMSE 仍为 46.8683，但 α 在 validation 上选定、存在选择偏差，只作为部署备选（默认关闭）。这是诚实披露的取舍：主指标更好，但 NASA 尾部更差。
- 与早期开发期结果的一致性：用 15ep 本地基线父（`98ec6e30…`，RMSE 52.8686）时 prefix3 条件化 = 48.5057；换官方父后 prefix3 = 48.4946，机制结论不变。
- 数据缓存（零损失提速）：`read_dataset` 现在支持 JSONL→npz 缓存（`CONTEST_DATASET_CACHE` 指定目录，默认临时目录 + 包内 `.cache`）；113,089 行训练集冷解析 8.83 s → 热缓存 0.17 s，端到端墙钟 55.0 s → 46.65 s，指标与 checkpoint SHA 逐位不变。

### 复现

```bash
cd tasks/c-engine
PARENT="/path/to/parents/C-parent-8b69917d/checkpoint.npz"   # 使用前先校验 SHA-256 = 8b69917d…
PKG="../../竞赛训练包/cpu-c-guide-20261110-v1"
export BASELINE_CPU_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m baselines.train --profile C --resume "$PARENT" \
  --train "$PKG/public/train.jsonl" --validation "$PKG/public/validation.jsonl" \
  --epochs 150 --learning-rate 0.001 --batch-size 256 \
  --condition-normalize kmeans6 --output runs/cond150-settings
# 期望 rmse=46.558359… mae=32.343344…
```

完整表格、k/epoch 敏感性、参数表与限制见 `analysis/issue5-experiments.md`。

### 簇数 k 与 epoch 扫描（settings 列，结论：维持 150ep / k=6）

在官方父上固定 seed=42、lr=0.001、batch=256、单线程，只改 k 与 epoch：

| 配置 | RMSE | MAE | 训练秒数 |
| --- | --- | --- | --- |
| k=4, 150ep | 49.3652 | 34.6714 | 42 |
| **k=6, 150ep（主候选）** | **46.5584** | **32.3433** | 44 |
| k=8, 150ep | 46.8331 | 32.5667 | 46 |
| k=6, 200ep | 46.4318 | 32.5589 | 58 |
| k=6, 300ep | 46.4322 | 32.3918 | 88 |

结论：k=6 与 C-MAPSS 的真实工况数一致，是最优点；200/300ep 只把 RMSE 再降约 0.13（0.27%），却把训练时间翻倍、并把尾部推得更极端，属于「用尾部风险换 0.3% 总分」，**不采纳**；主候选维持 150ep / k=6。`--condition-clusters` 与 `--condition-columns` 参数保留，便于复现扫描。

### 给队长的参数表

| 参数 | 默认 | 作用 | 推荐条件 | 失败条件 |
| --- | --- | --- | --- | --- |
| `--condition-normalize` | `none` | 按 settings 聚成 6 簇后做簇内传感器标准化，统计量只用 train | C 任务、24 维回归 schema、settings 分布稳定 | 非回归、非 24 维、输入非有限 |
| `--condition-columns` | `settings` | 聚类所用列：settings=尾部 3 列（推荐）；prefix3=旧的头部 3 列（仅复现） | 默认 settings；复现旧实验用 prefix3 | — |
| `--condition-clusters` | `6` | 簇数，2..32 | 6（与 C-MAPSS 6 工况一致） | 簇太小导致簇内统计不足（<2 行会报错） |
| `--parent-blend-alpha` | 关闭 | (0,1] 新模型/父网络混合，父权重自包含写入 checkpoint | 需要压单台高估尾部、父模型未变 | 无 `--resume`、schema 不符、父模型带 transform/calibration |


## 更宽网络的探索（未采纳，issue #5 后续）

settings 列条件化之后，我们又试了加宽隐藏层，结论是**收益递减，主候选保持 32 宽**：

| 变体 | RMSE | MAE | 说明 |
| --- | --- | --- | --- |
| cond150-settings（主候选） | 46.5584 | 32.3433 | 已两次确定性验证、SwanLab 1shtng1a、issue #5 回报 |
| 从零加宽 hidden=48 | 46.7884 | 32.8396 | 更差 |
| 从零加宽 hidden=64 | 46.7529 | 32.7876 | 更差 |
| 从零加宽 hidden=96 | 46.8544 | 32.7938 | 更差 |
| 32→128 零填充迁移 + 150ep@5e-4 | 46.3815 | 32.2927 | 相对主候选 −0.38% |
| 上述再加 150ep@3e-4 | 46.5136 | 32.2951 | 回退，不采用 |
| 快照/多样性集成（含 widen128） | 46.38–46.41 | — | 相对单模型无稳定收益 |

零填充迁移用 `experiments/widen_checkpoint.py`（--input/--output/--hidden 128）：把 w1/w2/b1 与 Adam 矩按列/行补零，迁移后前向与原子模型逐位一致，再用 baselines.train --resume 继续训练。

**决策**：本轮不替换主候选。原因：① widen128 只跑过一次，未做同配置二次确定性验证；② 0.38% 收益小于换候选需重跑测试、文档与公开记录的风险；③ 官方父模型上的主主张已是 8.84% 且已审核/回报。widen128 作为下一轮候选方向记录在此。

## issue #11：C 训练预算与提速（2026-11-27）

- 等价提速：`--preprocess-once` 把归一化/目标编码移出 epoch 循环，`--validation-every 0` 只算末轮全验证；150 epoch 下预测与默认路径逐位一致（max abs diff 0.0），墙钟 27.6 s → 11.3 s。
- 预算矩阵（同一父 8b69917d、cap250、无锚定）：keep 51.0736；10ep 46.9541；20ep 46.4298；40ep 46.2734；60ep **46.0523**；150ep 46.1667。整机 holdout：父 52.2704；10ep 50.6167；40ep 49.8020；60ep **49.2544**；150ep 49.5189。
- 结论：默认 60 epoch（公开与 holdout 同时最好，训练 4.1 s）；极端时间压力用 10 epoch。同一检查点上 cap250 是 NASA/最大高估门禁的必要项，锚定 0.8 无额外收益且更差，建议去掉。
- 细节与复现：`analysis/issue11-epoch-budget.md`；新测试 `tests/test_speedups.py`。

## issue #11 后续任务书：尾部诊断与截断前后对照（2026-11-28）

- 新增 `analysis/issue11-tail-diagnosis.md`：在 122 台整机留出上给出总体/分工况/分 RUL 段/每台发动机表，量化 cap=250 的命中率与前后误差。
- 结论：cap 在未见发动机上会把 RMSE 48.614→49.254、NASA 60,260→102,323，但把 maxpos 197.44→160.0（低于父 169.58，尾部门禁通过）；公开验证上的 cap 收益来自 FD003 u73 单台，不可外推。
- 有界工况残差校正（预测分箱、整机 2 折交叉拟合、|c|≤20、支持<300 不校正）使 holdout RMSE 升到 49.904，不采用；Group DRO 静态组权重未触发（弱组是单台过/欠预测）。
- 复现脚本与中间结果：`analysis/issue11-tail-diagnosis.md` §9、`tail_issue12.py`、`issue12_tail.json`。

