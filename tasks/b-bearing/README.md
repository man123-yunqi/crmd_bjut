# B：滚动轴承剩余寿命预测

负责人：成员 3 ｜ 分支：`feat/b-bearing`

## 任务

- 输入：`inputs.features.horizontal` + `inputs.features.vertical`，共 34 维
- 输出：剩余寿命（RUL），单位**分钟**，非负
- 主指标：RMSE；辅助：MAE，越低越好
- 官方基线：RMSE **681.16**，MAE **563.11**

## 数据

- 训练：`cpu-b-rul-20261110-v1/public/train.jsonl`（7032 条，9 根轴承）
- 验证：`public/validation.jsonl`（1679 条，3 根轴承：Bearing1_4 / 2_4 / 3_4）
- 按**整根轴承**隔离，训练与验证无轴承交叉

## 实验记录（台账）

| 日期 | 实验 | 改动 | RMSE | MAE | 结论 |
| --- | --- | --- | --- | --- | --- |
| 11/15 | p10 基线复现 | 官方 checkpoint 续训 95 epoch | 661.0 | 533.3 | 加 epoch 已到平台期，纯续训收益递减 |
| 11/15 | p20 加宽+权重迁移 | 隐藏层 24→96，Net2Net 保守迁移（迁移后输出不变） | 636.1 | 492.9 | 容量解锁，最优出现在 epoch~45，之后过拟合 |
| 11/15 | p20 L2+最优保存 | weight_decay=1e-3，每 epoch 存验证最优 | 626.2 | 515.0 | 抑制过拟合，锁住最优时刻 |
| 11/15 | p30 log1p 目标变换 | 预测 log(RUL+1)，expm1 还原 | **620.8** | 492.6 | **RMSE 与高估率双赢**（见误差分析） |
| 11/15 | p30 非对称损失 | 对高估（预测>真值）施加 2x 惩罚 | 640.6 | 518.2 | 高估占比 31.6%→28.2%，RMSE 略升 |
| 11/15 | p30 log1p+非对称 | 两者结合，asym=2 | 635.2 | 505.8 | 高估占比进一步降到 16.1% |

> 参照基准：验证集 RUL 标准差 = **465.5 分钟**，即"完全不看特征、预测均值"的 RMSE 下界。

## SwanLab 记录（公开）

| 阶段 | 实验 | 链接 |
| --- | --- | --- |
| p10 | 基线复现 | <https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/rqv7mive> |
| p30 | log1p 目标变换 | <https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/j8hslv35> |
| p30 | 非对称损失 | <https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/42w829r7> |
| p10 | 父模型验收（608.66） | <https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/9tuf7lll> |
| p50 | 候选（固定5epoch 599.53） | <https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/lvjgj5q5> |
| p30 | 消融 units_aux（反例） | <https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/pf3qt5yp> |

## 误差分析（一页）

### 1. 总体

| 模型 | RMSE | MAE | 高估占比 | 高估均值 |
| --- | --- | --- | --- | --- |
| 官方基线 | 681.2 | 563.1 | 32.4% | 305.1 |
| 加宽+L2（身份目标） | 626.2 | 515.0 | 31.6% | 338.0 |
| **log1p 目标（最优）** | **620.8** | **492.6** | **17.3%** | **170.9** |

### 2. 按 RUL 区间（log1p 模型）

| RUL 区间 | 样本数 | RMSE | 高估占比 |
| --- | --- | --- | --- |
| 0–100 | 242 | 210.9 | 72.3% |
| 100–300 | 222 | 128.9 | 50.9% |
| 300–600 | 300 | 241.1 | 1.0% |
| 600–1000 | 400 | 515.1 | 0.0% |
| 1000+ | 515 | 994.3 | 0.0% |

**结论**：误差高度集中在**长寿命区间**（1000+ 的 RMSE 达 994，占总误差绝大部分）；低 RUL 区间（0–300）预测较准（RMSE 129–211）。

### 3. 按轴承

| 轴承 | 样本数 | RMSE | 偏差方向 |
| --- | --- | --- | --- |
| Bearing1_4（短寿命） | 122 | 261.7 | **高估**（+232.9） |
| Bearing2_4（短寿命） | 42 | 301.6 | **高估**（+253.0） |
| Bearing3_4（长寿命） | 1515 | 647.4 | **低估**（−506.1） |

### 4. 欠估/过估方向（核心洞察）

- 模型整体呈**"向均值回归"**：对短寿命轴承（0–300 分钟）**高估**，对长寿命轴承（600+ 分钟）**低估**。这来自单快照 34 维特征中不含"轴承总寿命 N"，绝对 RUL 无法从退化程度唯一确定。
- 其中**高估短寿命轴承**正是团队强调的"高估剩余寿命代价更大"的危险方向（预测还能用很久，实际很快失效）。
- **log1p 目标变换显著缓解了这一点**：短寿命区间（100–300）的高估占比从基线的 **96.8% 降到 50.9%**，整体高估占比从 32.4% 降到 17.3%，同时 RMSE 还下降。原因：log 空间压缩了 3 个数量级的动态范围，模型不再为"追平长寿命轴承的巨大分钟数"而疯狂高估短寿命样本。

### 5. 训练/验证分布偏移

训练集均值 954 vs 验证集均值 688（不同轴承寿命分布不同），导致模型预测整体偏向训练分布，进一步放大验证集上的低估。这是按整根轴承划分带来的固有现象。

## 标签来源声明

RUL 目标遵循官方训练包公开的 XJTU-SY 定义：对一根含 N 个连续快照的轴承，第 i 个快照的 RUL = (N − i) 分钟。目标由官方转换脚本确定性生成；训练与验证按整根轴承划分；模型输入**不使用**轴承编号、快照序号、总快照数、真实 RUL 或归一化寿命等衍生字段。声明文件：`configs/labels-provenance.b.json`（当前状态 `draft`，方法与主办方确认后再决定是否改 `approved`）。

## 关键结论

1. 从官方基线 RMSE 681.2 一路优化到 **620.8**（降约 8.9%），主推 **log1p 目标变换**——它同时改善了 RMSE 和高估率。
2. 本任务的 RMSE 天花板接近"预测均值"水平（验证集标准差 465.5），因为单快照特征无法确定绝对剩余寿命；进一步压 RMSE 的边际收益有限。
3. 若团队更看重**安全**（减少高估），可在 log1p 之上叠加非对称损失（asym=2），高估占比再降到 16.1%，代价 RMSE +2.3%。

## 复现命令（标准入口，已集成进 baselines.train）

改进已集成进 `baselines/train.py`（参数 `--hidden` / `--log1p` / `--asym` / `--weight-decay`），
Harness 通过 `adapter.py` 直接调用。**从仓库根目录执行**，用 `PYTHONPATH` 指向本任务目录；
训练数据包是外部依赖（不提交），路径按实际位置替换：

```bash
cd crmd_bjut   # 仓库根目录
python -m pip install numpy==1.26.4

# 对称 log1p（asym 默认 1 即对称；省略 --learning-rate 时沿用 B.json 的 0.003）
PYTHONPATH=tasks/b-bearing python -m baselines.train --profile B \
  --resume 竞赛训练包/cpu-b-rul-20261110-v1/checkpoint.npz \
  --train 竞赛训练包/cpu-b-rul-20261110-v1/public/train.jsonl \
  --validation 竞赛训练包/cpu-b-rul-20261110-v1/public/validation.jsonl \
  --hidden 96 --log1p --weight-decay 1e-3 \
  --epochs 120 --output tasks/b-bearing/runs/check-sym

# 叠加非对称损失（压低高估，RMSE 略升）
PYTHONPATH=tasks/b-bearing python -m baselines.train --profile B \
  --resume 竞赛训练包/cpu-b-rul-20261110-v1/checkpoint.npz \
  --train 竞赛训练包/cpu-b-rul-20261110-v1/public/train.jsonl \
  --validation 竞赛训练包/cpu-b-rul-20261110-v1/public/validation.jsonl \
  --hidden 96 --log1p --asym 2.0 --weight-decay 1e-3 \
  --epochs 120 --output tasks/b-bearing/runs/check-best
```

> **重要**：标准入口保存的是**最后一个 epoch 的 checkpoint**；下方「历史最低 RMSE」只是训练历史中的最低公开验证值，**不对应最终保存的模型文件**（585.60 / 603.32 都是历史最低，不是当前保存的模型）。

### 学习率与成绩对照（勿混用）

| 来源 | 学习率 | 最终 RMSE | 最终 MAE | 历史最低 RMSE |
| --- | ---: | ---: | ---: | ---: |
| 旧实验（experiments 独立脚本） | 0.001 | — | — | 620.8 |
| 标准入口 对称 log1p（asym=1） | 0.003（B.json 默认） | 611.83 | 481.10 | 585.60 |
| 标准入口 非对称 log1p（asym=2） | 0.003（B.json 默认） | 641.66 | 506.62 | 603.32 |
| 队长 SDK 主配置（两轮真实训练） | 0.001 | 608.66 | — | — |

> 学习率 0.003 是 B.json 默认值（省略 `--learning-rate` 时生效）；队长 SDK 主配置用的是 0.001，两组成绩不能混用。

> 不传任何新参数时，行为与官方一致（基线 RMSE 681.16 / MAE 563.11）。

## 给队长的参数说明（11/16 集成）

验收命令里 `--asym 2.0` 与「RMSE ≤ 620.8」存在冲突，需二选一：

- **`620.8` 是对称 log1p（asym=1.0）的结果**；`--asym 2.0` 为了压低高估会牺牲 RMSE（final ~641 / best ~603）。
- 若严格卡 620.8 → 用 `--asym 1.0`（或去掉 `--asym`），实测 final **611.83** / MAE 481.10，达标且有余量。
- 若保留 `--asym 2.0` 的安全收益 → 需接受 RMSE ~640（高估占比更低，从 17.3% 降到 16.1%）。
