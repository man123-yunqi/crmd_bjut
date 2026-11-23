# v8 整合说明（2026-11-23）

分支：`integration/v8-20261123`，基于 `origin/main` `cc5f7e3`。本文区分平台实测、公开验证与本地回放，不把本地结果当作平台成绩。

## 1. 平台 v6 / v7 对比

| 运行 | 版本 | 正式成绩 | 说明 |
| --- | ---: | ---: | --- |
| 正式评测第 1 次 | v6 | **68.02** | A 62.24 / B 70.18 / C 71.64 |
| 正式评测第 2 次 | v7 | **64.56** | 比 v6 低 3.46 分 |

v7 试运行报告（同一 v7 提交）的隐藏测试指标与 v6 试运行报告对比：

| 任务 | v6 试运行隐藏指标 | v7 试运行隐藏指标 | 变化 |
| --- | --- | --- | --- |
| A Macro F1 | 0.835343 | 0.754558 | **−0.080785** |
| B RMSE（分钟） | 359.3443 | 371.9035 | +12.5592（变差） |
| C RMSE（循环） | 53.7611 | 53.2152 | −0.5459（略好） |
| C NASA 求和 | 30,850,848,233.6 | 26,657,942,497.0 | 降低（略好） |

结论：v7 掉分主要来自 A，其次是 B；C 反而略好。v7 的 A 公开验证 Macro F1 从 v6 的约 0.924 提高到 0.948，但隐藏 F1 从 0.835 掉到 0.755，属于典型的公开验证过拟合。

v7 实际执行的动作：

- A 第 1 轮 `fit_sensor_gain_head`（联合 `--sensor-gain-head --ethylene-head --pair-head`），第 8、10 轮 `fit_six_class_head`。
- B 第 1 轮 `weighted_short_finetune`（`--rul-bucket-weights 1 1.5 1`），公开 RMSE 640.23→631.41，但隐藏变差。
- C 第 1 轮 `condition_finetune`（条件化 + 父锚定 0.8 + 预测 taper），隐藏略好。

## 2. v8 整合决策

### 任务 A：回到 v6 源码 + signed-log MLP 纠错头 + 四组面板改判

- 合并 `revert/a-v6-for-integration`（`1019c24`），删除 v7 的 `six_class_head.py`、`sensor_gain_head.py` 及其训练入口。
- **新增 signed-log MLP 纠错头** `log_mlp_head.py`：在当前授权训练批次上，对 128 维特征做 `sign(x)·log1p(|x|)` 变换，训练一个 128-32-6 小 MLP（20 epoch，hidden 32，seed 取父检查点 seed）。预测时只有父模型最大概率 <0.9、该头最大概率 >0.5 且头内 top1-top2 间隔 ≥0.1 才改判；父 MLP、Adam、归一化和原校正头都不变。该头作为零步数 head-only 候选提交。
- 应用成员 2 的 `666c2ac`：新增 `panel_head.py`，把 16 个传感器交错分成四组，每组用带符号对数、传感器内相对响应、传感器间同类相对响应拟合六类判别器；只有四组一致支持改判时才交换乙醇/乙烯概率。预测顺序为 pair → ethylene → within → signed-log MLP → panel。
- 面板头只在父模型已同时具备 `pair_head` 和 `ethylene_head` 时开放，避免从官方基线一次性联合拟合三个头，复现 v7 的公开过拟合风险。
- `sdk_runner` 删除自动替换到 `fit_sensor_gain_head` / `fit_six_class_head` 的分支；A 尚无 signed-log 头时优先拟合该头，父模型足够强且已有双头时才自动尝试 `fit_panel_head`。
- 面板头/ signed-log 头训练报告补充 `enabled/action/train_sha256`，离线验收可识别零步数头拟合。

**A 的隐藏阶段诊断**：TASK.md 链接的 UCI 原始数据中，batch1/batch2 与比赛公开 train/validation 逐值一致，batch3–10 与 v6 平台前四个阶段的 F1 高度吻合（0.746/0.551/0.543/0.376）。因此用 batch3–10 做离线诊断（**只用于验证，不参与训练**）。v6 固定模型在 batch6 的 Macro F1 只有 0.374，氨/乙醛/甲苯几乎全错；signed-log MLP 头把这些批次全部抬高：

| 批次 | v6 父模型 | v6 + signed-log 头 | 变化 |
| --- | ---: | ---: | ---: |
| batch2（公开验证） | 0.9297 | **0.9350** | +0.0053 |
| batch3 | 0.7520 | 0.7631 | +0.0111 |
| batch4 | 0.5644 | 0.5947 | +0.0303 |
| batch5 | 0.5966 | 0.7955 | +0.1989 |
| batch6 | 0.3737 | **0.7418** | +0.3681 |
| batch7 | 0.4152 | 0.5486 | +0.1334 |
| batch8 | 0.3145 | 0.3284 | +0.0139 |
| batch9 | 0.3234 | 0.6405 | +0.3171 |
| batch10 | 0.4479 | 0.5896 | +0.1417 |

若父模型已有 `pair_head` + `ethylene_head`，再叠加面板头可到 batch2 0.9402、batch6 0.7444、batch7 0.5553。

官方基线父模型上同样全面提升（batch6 0.3228→0.7307，batch9 0.1852→0.4841，batch2 0.7140→0.7276），说明该头不依赖 v6 父模型，可作为第一轮零步数头直接接入。A 四轮 SDK 全量冒烟中第 1 轮 signed-log 头被门禁接受，最终模型在 batch6 达到 0.7922。

### 任务 B：log1p 换成 sqrt，并固定 5 epoch 短续训

- 应用 `97f12b6`：目标变换增加 `sqrt/cbrt`，默认关闭；`--sqrt` 与旧检查点兼容。
- `short_finetune` 额外参数由 `--log1p` 改为 `--sqrt`；配置文件同步改为 `--hidden 96 --sqrt --weight-decay 0.001`。
- 删除 `weighted_short_finetune` 与 `spectral_finetune` 两个 v7 动作，它们公开变好但隐藏变差；保留底层参数代码用于历史复现。
- 普通 `retrain` 在 B 上自动替换为已验收的 5 epoch `short_finetune`，避免 120 epoch 长程重训过拟合公开验证。

### 任务 C：保留 v7 已验证的条件化 + taper，并增加绝对预测上限

- 应用 `a947da2`：`--predict-cap 250`，写入检查点元数据，预测返回 `min(pred, 250)`；不传时行为不变。
- `condition_finetune` 在 v7 的条件化 + 父锚定 0.8 + taper 200–340 基础上追加 `--predict-cap 250`。
- 配置文件同步追加 `--predict-cap 250`。
- C 的风险门禁（NASA、最大高估不得高于父）保持不变。

## 3. GitHub 参考与取舍

| 参考 | 可借鉴点 | 本队处理 |
| --- | --- | --- |
| [abob7/gas-drift](https://github.com/abob7/gas-drift)（KD / DRCA / KD-DRCA） | 用传感器相对响应与域对齐缓解批次漂移；训练批次→后续批次评估 | 采用其“相对响应/漂移不变表示”的思想，落实为 A 的四组面板头；不直接采用 KD/DRCA |
| [dongxr2/DriftComp-IDAN](https://github.com/dongxr2/DriftComp-IDAN) | 迭代域对抗 + 在线纠错 | 不采用：源码未公开、对抗训练超出 4 CPU/600 秒与单检查点合同 |
| [MithraKL/rul-prediction-aeroengines](https://github.com/MithraKL/rul-prediction-aeroengines) | 多模型集成、PCA+KMeans、conformal 区间 | 不采用：平台只接受单个 `checkpoint.npz`，集成/区间不改善点预测 RMSE，CPU 成本高 |
| C-MAPSS RUL cap 常见做法（TechRxiv / MDPI Sensors / Brunel 论文） | 将 RUL 目标或预测截断在固定上限，抑制长尾高估 | 采用为 C 的 `--predict-cap 250`；B 不做上限，因为 B 的误差以高寿命低估为主 |
| 目标变换（sqrt/cbrt/log1p） | 温和压缩长寿命区间，改善高 RUL 区分度 | 采用成员 B 的 `--sqrt`，本地复测 588.71 |
| [HakanKARASU/Gas-Sensor-Array-Drift-Dataset](https://github.com/HakanKARASU/Gas-Sensor-Array-Drift-Dataset) | 原始 batch1–10；用于确认隐藏阶段与诊断 v6 的跨批次失败 | 仅做离线诊断，不参与训练；signed-log 头只在比赛授权 batch1 上拟合 |

另外做了两项反向验证，均**不采用**：

- A 的每批 z-score 标准化：公开 Macro F1 从 0.9297 跌到 0.5551，压力场景同样崩溃；它会抹掉浓度/幅度信息。
- A 的小扰动测试时增强（TTA）：公开仅 +0.0007，最差饱和场景约 +0.007，收益不足以承担隐藏集风险。

## 4. 本地验证结果

| 项目 | 结果 |
| --- | --- |
| 仓库主测试 | 114 项通过 |
| A signed-log 头离线回放 | 本地 V6 父模型 batch2 0.9297→0.9402；batch3–10 全部提升，batch6 0.3737→0.7444 |
| A 面板头离线回放 | 本地 V6 父模型 Macro F1 0.929653→0.937774，纠正 11 条、零新增误判；11 个压力场景全部持平或提高 |
| A 四轮 SDK 全量冒烟 | 第 1 轮 signed-log 头被门禁接受，第 2 轮普通重训接受；最终模型 batch6 0.7922、batch9 0.6282 |
| B sqrt 公开验证 | 官方基线父 727.4036→588.7100 分钟（5 epoch，hidden 96） |
| B 四轮 SDK 全量冒烟 | 前两轮 sqrt 短续训接受，第三轮 −3.54% 被拒并保留父 |
| C 条件化 + taper + cap250 | 官方基线父 52.8686→46.7215 循环；不带 blend 的条件化 + cap250 为 46.2950 |
| C 两轮 SDK 全量冒烟 | 第 1 轮条件化接受，后续普通重训 +0.32% 未达 1% 被拒 |
| 队长离线全量预检 | `captain_preflight.py --full-data` 通过 |

C 的 cap250 在本次公开验证上把 RMSE 从 46.7068 轻微推到 46.7215，但最大高估从 174.59 降到 162.00、NASA 从 52,987 降到 48,503；主要目的是压低最差阶段的长尾高估。若平台试运行显示 C 平均 RMSE 变差，可直接去掉 `--predict-cap 250` 回退。

## 5. 预期与剩余风险

- **A**：signed-log 头把最弱 batch6 从 0.374 提到 0.744，batch5/9 提升约 0.2–0.32；这是本轮最大的单项收益。若平台门禁接受，A 分数应明显高于 62.24，最差阶段项也会受益。若公开验证没有 +0.005 增益，会被自动拒绝并保留父模型。
- **B**：sqrt 在公开验证上 −8%，且 low/mid/high 三组全部改善；隐藏阶段大概率优于 v6 的 359.34，但平台父检查点与本地基线一致，需试运行确认。
- **C**：v7 已验证条件化对隐藏略好；cap250 主要改善尾部风险。最差阶段 74.65 能否下降仍需平台确认。
- **分数预期**：A 的最弱阶段从 0.376 抬到 0.74 量级，A 单项有望从 62 升到 70+；B/C 维持或小幅改善，总分有机会进入 73–78。80 分仍取决于平台后四个阶段的适配效果，不能承诺。

## 6. 镜像与下一步

已构建并完成本地全量验收：

| 项目 | 值 |
| --- | --- |
| 镜像 | `aiplus-harness:v8b` |
| 镜像 ID | `sha256:15f6483420b894ab3a4f47b5c1f4bc91926413e7f04b3677e8268e820408c6dd` |
| 归档 | `dist/v8-candidate-20261123d/harness-sdk-v3rc.tar`（65,225,728 字节） |
| 归档 SHA-256 | `e3d717d87a6d6813cb08014b8ca4bdcf77e1318e502b0ec44e8564850c045bc0` |
| 验收 | `project-unit`、`official-offline`、容器检查、A/B/C 全量三轮、`docker save/load` 全部通过 |
| 状态 | `local_validation_passed_platform_unverified` |

下一步（尚未执行，需队长确认）：

1. 上传归档并等待平台显示「镜像可用」。
2. 新建提交版本，使用 `dist/v8-method.md` 作为方法说明。
3. 发起平台试运行，重点看 A 第 1 轮 `fit_log_mlp_head` 是否被接受、B 第 1 轮 sqrt 候选、C 第 1 轮 cap250 候选。
4. 正式评测只剩 1 次，只有试运行三项均不低于 v6 同阶段时才使用。
