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

### 任务 A：回到 v6 源码 + 只保留保守的四组面板改判

- 合并 `revert/a-v6-for-integration`（`1019c24`），删除 v7 的 `six_class_head.py`、`sensor_gain_head.py` 及其训练入口。
- 应用成员 2 的 `666c2ac`：新增 `panel_head.py`，把 16 个传感器交错分成四组，每组用带符号对数、传感器内相对响应、传感器间同类相对响应拟合六类判别器；只有四组一致支持改判时才交换乙醇/乙烯概率。
- 面板头只在父模型已同时具备 `pair_head` 和 `ethylene_head` 时开放，避免从官方基线一次性联合拟合三个头，复现 v7 的公开过拟合风险。
- `sdk_runner` 删除自动替换到 `fit_sensor_gain_head` / `fit_six_class_head` 的分支；父模型足够强且已有双头时，才自动尝试 `fit_panel_head`。
- 面板头训练报告补充 `enabled/action/train_sha256`，离线验收可识别零步数头拟合。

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

另外做了两项反向验证，均**不采用**：

- A 的每批 z-score 标准化：公开 Macro F1 从 0.9297 跌到 0.5551，压力场景同样崩溃；它会抹掉浓度/幅度信息。
- A 的小扰动测试时增强（TTA）：公开仅 +0.0007，最差饱和场景约 +0.007，收益不足以承担隐藏集风险。

## 4. 本地验证结果

| 项目 | 结果 |
| --- | --- |
| 仓库主测试 | 112 项通过 |
| A 面板头离线回放 | 本地 V6 父模型 Macro F1 0.929653→0.937774，纠正 11 条、零新增误判；11 个压力场景全部持平或提高 |
| A 四轮 SDK 全量冒烟 | 第 1 轮 retrain、第 2 轮 ethylene head、第 3 轮 panel head 均被门禁接受；第 4 轮普通重训因 +0.0006 未达 +0.005 被拒 |
| B sqrt 公开验证 | 官方基线父 727.4036→588.7100 分钟（5 epoch，hidden 96） |
| B 四轮 SDK 全量冒烟 | 前两轮 sqrt 短续训接受，第三轮 −3.54% 被拒并保留父 |
| C 条件化 + taper + cap250 | 官方基线父 52.8686→46.7215 循环；不带 blend 的条件化 + cap250 为 46.2950 |
| C 两轮 SDK 全量冒烟 | 第 1 轮条件化接受，后续普通重训 +0.32% 未达 1% 被拒 |
| 队长离线全量预检 | `captain_preflight.py --full-data` 通过 |

C 的 cap250 在本次公开验证上把 RMSE 从 46.7068 轻微推到 46.7215，但最大高估从 174.59 降到 162.00、NASA 从 52,987 降到 48,503；主要目的是压低最差阶段的长尾高估。若平台试运行显示 C 平均 RMSE 变差，可直接去掉 `--predict-cap 250` 回退。

## 5. 预期与剩余风险

- **A**：回到 v6 隐藏水平（0.835）是基线；面板头若被平台门禁接受，预期小幅高于 v6。若面板头在平台公开验证上没有 +0.005 增益，会被自动拒绝并保留父模型，不会重复 v7 的六分类/增益头过拟合。
- **B**：sqrt 在公开验证上 −8%，且 low/mid/high 三组全部改善；隐藏阶段大概率优于 v6 的 359.34，但平台父检查点与本地基线一致，需试运行确认。
- **C**：v7 已验证条件化对隐藏略好；cap250 主要改善尾部风险。最差阶段 74.65 能否下降仍需平台确认。
- **分数预期**：先恢复到 68 以上，A/B 的改动若在隐藏集同向生效，有机会到 70–73；80 分需要 A 的最差阶段（v6 为 0.3760）出现数量级改善，当前证据不足以承诺。

## 6. 下一步（未执行）

1. 从本分支构建镜像：`docker build --platform linux/amd64 -t aiplus-harness:v8 .`
2. 运行 `scripts/verify_trial_candidate.py --image aiplus-harness:v8 --output dist/v8-candidate`。
3. 队长确认后再发起平台试运行，重点看 A 第 3 轮是否出现 `fit_panel_head` 且被接受、B 第 1 轮 sqrt 候选、C 第 1 轮 cap250 候选。
4. 正式评测只剩 1 次，只有试运行三项均不低于 v6 同阶段时才使用。
