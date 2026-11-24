# v9 队员代码更新方案（2026-11-24）

基线分支：`integration/v9-20261124`（从 v8 整合分支拉出）。
目标：**回到 v6 已验证路径，A/B 不再使用 v8 的新头/新变换，C 保留已验证的 cap250。** v8 试运行证明 A/B 的新改动在隐藏集过拟合，v9 的首要目标是不再掉分，而不是继续堆新头。

## 0. v8 试运行结论

| 任务 | v6 试运行隐藏指标 | v8 试运行隐藏指标 | 判断 |
| --- | ---: | ---: | --- |
| A Macro F1 | 0.8353 | 0.6841 | 明显回退 |
| B RMSE（分钟） | 359.34 | 569.78 | 明显回退 |
| C RMSE（循环） | 53.76 | 53.11 | 略好 |

- A：signed-log 头第 1 轮被采纳后，后续乙烯头连续 5 轮只提升 +0.0017~+0.0037 被门禁拒绝，父模型卡在公开 0.899；最终公开约 0.865，未复现 v6 后程 0.95+ 的普通重训路径。
- B：sqrt 公开 RMSE 588.71，但隐藏 569.78；v6 log1p 隐藏 359.34。sqrt 是公开验证过拟合，必须回退。
- C：条件化 + taper + cap250 隐藏 53.11，略优于 v6/v7，保留。

## 1. 全员必须遵守的防过拟合规则

1. **v9 只回退，不加新模型、不调公开验证上的超参。** A 不加新头，B 不用 sqrt/cbrt，C 不改 cap 值。
2. **训练只使用平台授权训练批次**；公开验证只用于门禁评价，不参与梯度、标准化、epoch 选择。
3. **禁止 `--save-best`、`--selection`、按公开验证挑 epoch**；A 固定 3/6 epoch，B 固定 5 epoch，C 固定 150 epoch。
4. **不降低门禁**：A Macro F1 ≥ +0.005，B/C RMSE 相对改善 ≥1%，C 另查 NASA 与最大高估。门禁拒绝就保留父模型。
5. **一次只改一项**，同父模型、同训练/验证数据、同 seed（42）对照；失败结果如实保留。
6. **UCI batch3–10 只用于离线诊断**，不得进入训练或超参选择；报告里不得把诊断结果写成平台成绩。
7. 新增的 `log_mlp_head.py`、`panel_head.py`、sqrt/cbrt 代码可以留在任务目录，但 **v9 的 harness 动作和配置不得启用**。

## 2. 任务 A（成员 2）

分支：`member2/a-v9-revert`，目标 PR：`integration/v9-20261124`。

### 目标

精确回到 v6 的 A 动作集合：`retrain / retrain_lower_lr / retrain_more_epochs / keep / rollback / fit_ethylene_head / fit_within_sensor_head`。不提供 `fit_log_mlp_head`、`fit_panel_head`、`fit_six_class_head`、`fit_sensor_gain_head`。

### 具体改动

1. `harness/actions.py`
   - 把 `SDK_TRAINING_ACTIONS` 改回 v6：
     ```python
     SDK_TRAINING_ACTIONS = TRAINING_ACTIONS + ("fit_ethylene_head", "fit_within_sensor_head",
                                                "short_finetune", "condition_finetune")
     ```
   - A 分支只保留 `fit_ethylene_head` 和 `fit_within_sensor_head` 两个选项；删除 `fit_log_mlp_head`、`fit_panel_head` 以及 128 路径/六类计数相关代码块。
2. `harness/sdk_runner.py`
   - 删除 A 的 `fit_log_mlp_head` 和 `fit_panel_head` 自动替换分支。
   - 保留 v6 的乙烯头替换，条件不变：
     ```python
     elif (rnd.dataset_key == "A" and not parent_meta.get("ethylene_head")
           and "fit_ethylene_head" in options and strong_gas_parent):
         action = options["fit_ethylene_head"]
     ```
   - `gas_batch` 的头跳过元组可以简化为空或删除；v9 不再提供这些头。
3. `tasks/a-gas/baselines/model.py` / `train.py`
   - `log_mlp_head.py`、`panel_head.py` 可以保留为研究代码，但 **v9 训练动作不再传 `--log-mlp-head` / `--panel-head`**。`model.predict` 对历史检查点仍可加载这些头，但新候选不会生成它们。
4. 测试
   - 删除或改写 `test_sdk_log_mlp_head...`、`test_sdk_panel_head...` 为“v9 不提供该动作”的断言。
   - 保留 `test_sdk_ethylene_head_requires_both_training_classes`，并断言 A 的额外动作集合恰好是 `{fit_ethylene_head, fit_within_sensor_head}`。

### 验收

```bash
python -m unittest discover -s tests -v
cd tasks/a-gas
python -m unittest discover -s experiments -p "test_task.py"
python -m unittest baselines.tests.test_baselines
cd ../..
python -B scripts/sdk_smoke.py --task A --rounds 10 --full-data --action retrain --output .tmp-tests/v9-a
```

在 `v9-a/report.json` 中确认：

- 10 轮中 **没有** `fit_log_mlp_head`、`fit_panel_head`；
- 第 3 轮公开 Macro F1 约 0.90，第 7–10 轮回到 0.95 量级；
- 若某轮被门禁拒绝，父模型保持不变，不手工放行。

## 3. 任务 B（成员 3）

分支：`feat/b-v9-log1p`，目标 PR：`integration/v9-20261124`。

### 目标

恢复 v6 的 `log1p` 目标变换和固定 5 epoch 短续训；**v9 不启用 sqrt/cbrt**。

### 具体改动

1. `configs/harness-b.member.json`
   ```json
   "extra_train_args": ["--hidden", "96", "--log1p", "--weight-decay", "0.001"]
   ```
2. `harness/actions.py` 的 `short_finetune`
   ```python
   "extra_train_args": ["--hidden", str(max(96, parent_meta.get("hidden", 96))), "--log1p",
                        "--weight-decay", "0.001", "--asym", "1"]
   ```
3. `tasks/b-bearing/baselines/model.py` / `train.py`
   - 保留 `sqrt/cbrt` 代码，但默认关闭；v9 任何配置、动作、脚本都不得传 `--sqrt` / `--cbrt`。
   - 不使用 `--rul-bucket-weights`、`--spectral-residual`、`--save-best`、`--selection`。
4. 测试
   - 把 `test_sdk_b_short_finetune...` 的期望参数改回 `--log1p`；删除/改写“sqrt 短续训”的断言。

### 验收

```bash
python -m unittest discover -s tests -v
cd tasks/b-bearing
python -m unittest discover -s baselines/tests
cd ../..
python -B scripts/sdk_smoke.py --task B --rounds 10 --full-data --action retrain --output .tmp-tests/v9-b
```

在 `v9-b/report.json` 中确认：

- 第 1 轮 `short_finetune` 参数含 `--log1p`，**不含** `--sqrt`；
- 公开 RMSE 约 640 或更好即可，**不要因为 sqrt 公开更低就切回 sqrt**；
- 后续轮次被门禁拒绝时保留父模型，不延长 epoch 追公开分数。

## 4. 任务 C（成员 4）

分支：`feat/c-v9-keep-cap`，目标 PR：`integration/v9-20261124`。

### 目标

保留 v8 已验证的工况条件化 + 父锚定 taper + `--predict-cap 250`，不做新的公开验证调参。

### 具体改动

1. 确认 `configs/harness-c.member.json` 与 `harness/actions.py` 的 `condition_finetune` 都包含：
   ```text
   --condition-normalize kmeans6 --condition-clusters 6 --condition-columns settings
   --parent-blend-alpha 0.8 --blend-confidence prediction
   --blend-taper-low 200 --blend-taper-high 340 --blend-minimum-alpha 0.35
   --predict-cap 250
   ```
2. 不新增按验证集拟合的 cap 百分位、校准或工况阈值；cap 250 是固定的绝对上限。
3. 不修改 NASA/最大高估风险门禁。

### 验收

```bash
python -m unittest discover -s tests -v
cd tasks/c-engine
python -m unittest discover -s tests
cd ../..
python -B scripts/sdk_smoke.py --task C --rounds 10 --full-data --action retrain --output .tmp-tests/v9-c
```

在 `v9-c/report.json` 中确认：

- 第 1 轮 `condition_finetune` 含 `--predict-cap 250` 并被接受；
- 公开 RMSE 不高于 46.8，NASA 与最大高估不高于父模型；
- 后续轮次门禁拒绝时保留父模型。

## 5. 队长整合与提交

1. 三位成员分别推送分支并 PR 到 `integration/v9-20261124`。
2. 队长按 A → B → C 顺序合并，跑：
   ```bash
   python -B scripts/captain_preflight.py --full-data --output .tmp-tests/preflight-v9
   docker build --platform linux/amd64 --provenance=false --sbom=false -t aiplus-harness:v9 .
   python -B scripts/verify_trial_candidate.py --image aiplus-harness:v9 --output dist/v9-candidate
   ```
3. 平台试运行只核对：A 是否回到 v6 的 0.835 量级、B 是否回到 359 量级、C 是否保持 53.1 或更好。
4. 只有试运行三项都不低于 v6 同阶段，才使用最后 1 次正式评测。

## 6. GitHub 流程

```bash
git fetch origin
git switch -c member2/a-v9-revert origin/integration/v9-20261124   # A
# 或 feat/b-v9-log1p、feat/c-v9-keep-cap
# 修改、测试、提交
git push -u origin <你的分支>
```

然后在 GitHub 对该分支发起 PR，base 选 `integration/v9-20261124`。PR 描述请附：

- 改动的文件与一句话理由；
- 测试命令与结果；
- 10 轮 SDK 冒烟的关键轮次公开指标；
- 是否触碰门禁/超参（应为“否”）。

分支地址：<https://github.com/man123-yunqi/crmd_bjut/tree/integration/v9-20261124>

## 7. 补充：训练方法、算法与数据处理

### 7.1 通用训练与复现参数

| 项目 | A | B | C |
| --- | --- | --- | --- |
| 输入 | 128（16 传感器 × 8 特征） | 34 | 24（含 settings 三列） |
| 网络 | 128→32 tanh→6 softmax | 34→96 tanh→1 | 24→32 tanh→1 |
| 优化器 | Adam β=(0.9, 0.999), ε=1e-8 | 同左 | 同左 |
| 损失 | softmax 交叉熵 | 均方误差（asym=1 即对称） | 均方误差 |
| 学习率 | 基线 0.003，动作 0.001 | 0.001 | 0.001 |
| batch | 128 | 128 | 256 |
| 固定预算 | retrain 3 epoch / more 6 / lower-lr ×0.5 | 5 epoch | 150 epoch |
| 其他 | grad clip 5，feature clip ±10，uniform 采样 | weight_decay 0.001，asym 1 | 条件化 kmeans6，父锚定 0.8 + taper 200–340（min 0.35） |
| 目标 | 6 类标签 | log1p(分钟)，预测 expm1 后非负 | 循环，预测非负；cap 250 |

全员统一：seed 42、`BASELINE_CPU_THREADS=1`、BLAS/OMP/MKL 单线程、numpy 1.26.4、CPU、无网络/无 SwanLab。固定 epoch 与固定超参；**禁止** `--save-best`、`--selection`、按公开验证挑 epoch。候选 checkpoint 总量 ≤64 MiB，单 `checkpoint.npz`，不携带数据或凭据。

### 7.2 任务 A 的数据与训练细节

- 训练 batch1 共 445 条，类别数：Ethanol 90、Ethylene 98、Ammonia 83、Acetaldehyde 30、Acetone 70、Toluene 74。
- 公开验证 batch2 共 1,244 条，类别数：Ethanol 164、Ethylene 334、Ammonia 100、Acetaldehyde 109、Acetone 532、**Toluene 仅 5**。Toluene 的验证 F1 极不稳定，不得围绕这 5 条调参；报告中单独标注 support。
- 输入只取 `inputs.features` 的 128 维，严格按平台特征编号顺序；`id`、`meta`、`answer` 不得进入模型。检查所有值有限。
- pair/ethylene 头只在训练行上拟合；每类至少 20 条训练样本。within-sensor 头要求父已有 ethylene 头；v9 不启用 panel/log 头。
- head-only 候选必须保持父 MLP、Adam、mean/scale 数组逐值不变，`steps/epochs` 不增加；训练报告如实记录 `head_only=true`、`requested_epochs=0` 和头的 `action/source_counts`。
- 头的 5 折/留出验证只能在**训练行内部**做，不得使用公开验证集拟合或挑阈值。
- 门禁：公开 Macro F1 绝对提升 ≥0.005；有足够支持（≥20）的类别 F1 降幅 ≤0.03。拒绝就保留父模型。
- 防过拟合止损：如果 10 轮冒烟中出现连续 2 次任一 head-only 动作（`fit_ethylene_head` / `fit_within_sensor_head`）被拒（增益 <0.005），下一轮必须走 `retrain` 或 `keep`，不得继续链式拟合同一个头；实现方式可在 `sdk_runner.py` 的状态里按 `(action, train_sha256)` 记录拒绝次数，达到 2 后不再自动替换。这条规则是为了避免 v8 第 4–8 轮连续乙烯头被拒、父模型卡在 0.899 的情况。

### 7.3 任务 B 的数据与训练细节

- 34 维输入；目标单位为分钟；B 必须带 `configs/labels-provenance.b.json`，状态为 `draft` 或 `approved`，不得从 RUL 静默推导健康标签。
- 训练/验证按整根轴承或时间顺序隔离，样本 ID 不得重叠；不得把验证行混入训练。
- 目标变换固定 `log1p`；预测时 `expm1` 还原并截断为非负。v9 不传 `--sqrt` / `--cbrt`。
- 固定 5 epoch 短续训，lr 0.001、hidden 96、weight_decay 0.001、asym 1；不延长 epoch，不按验证最优 epoch 取检查点。
- 分组报告：low/mid/high 的 RMSE、MAE、平均有符号误差、高估比例、support。训练侧分组边界（三等分）与验证侧分组边界分别标注，不能混用。
- 门禁：总体 RMSE 相对改善 ≥1%；任一 support ≥20 的组 RMSE 恶化 ≤5%。不足 1% 或组退化超限就保留父模型。
- 禁止方向：单轴承线性标定、`--units-aux`、`--rul-bucket-weights`、`--spectral-residual`、按公开验证挑 epoch；这些历史反例已在 `tasks/b-bearing/analysis/final-improvement.md` 记录。

### 7.4 任务 C 的数据与训练细节

- 24 维输入；工况列取最后三列 settings；KMeans6 的 centers、各簇 sensor mean/std **只在训练 settings 上拟合**，随 checkpoint 保存，验证集不参与。
- 父锚定使用本轮实际父检查点的权重；不得嵌套锚定、不得对已条件化/已混合的父重复锚定；父已有条件化时沿用原锚点。
- `--predict-cap 250` 是固定的绝对上限，不是按验证集挑的百分位；报告被截断的样本比例，并检查 low/mid 组 RMSE 是否退化。
- 预测必须非负、有限；训练报告记录条件化方法、簇数、父锚定 alpha/taper、cap 值。
- 门禁：RMSE 相对改善 ≥1%；NASA 求和与最大高估不得高于本轮父模型；support ≥20 的组不得超 5% 恶化。任一不满足就保留父模型。

### 7.5 评测记录与 Reporting

每轮至少记录：

- 父/候选 checkpoint SHA、训练/验证 JSONL SHA、seed、stage、action、epochs、lr、batch、extra args；
- 公开主指标与分组指标（A：accuracy、macro F1、逐类 F1/混淆矩阵、support；B：RMSE/MAE、low/mid/high；C：RMSE/MAE、NASA、max_overestimate、分组 RMSE）；
- 门禁逐条原因、采纳/拒绝/保留决定、重复实验签名、真实模型 call_id；
- 明确标注“本地公开验证”“平台试运行”“平台正式评测”，不得混用；失败候选如实保留，不得只报成功。

### 7.6 明确禁止

1. 用公开验证集训练、拟合标准化、挑 epoch 或挑阈值；
2. 降低 A/B/C 门禁或用人工覆盖门禁；
3. 把 UCI batch3–10 或其他隐藏近似数据用于训练或超参选择（只能做离线诊断并标注）；
4. 把 `id`、`meta`、`answer` 或隐藏标签作为输入；
5. v9 启用 `fit_log_mlp_head`、`fit_panel_head`、`--sqrt`、`--cbrt`；
6. 改 seed、改网络宽度/结构而不做显式迁移与报告；
7. 把本地公开指标写成平台成绩。

### 7.7 每位队员的 Definition of Done

- [ ] 从 `origin/integration/v9-20261124` 拉分支；
- [ ] 只做本任务书列出的回退/保留改动；
- [ ] 主测试与任务测试通过；
- [ ] 10 轮 `sdk_smoke --full-data` 通过，报告已附；
- [ ] 报告中无禁用动作/参数，门禁未被修改；
- [ ] PR 描述包含改动文件、测试命令、关键轮次公开指标、是否触碰超参（应为“否”）。

### 7.8 共享文件与合并顺序（避免互相覆盖）

- A/B/C 都可能改 `harness/actions.py` 和 `tests/test_harness.py`；请只改自己任务对应的段落，不要重构整个文件、不要改 `harness/gates.py`、`harness/llm.py` 或全局 DEFAULTS。
- 队长按 **A → B → C** 顺序合并到 `integration/v9-20261124`；冲突时保留各自任务的选项/配置段落，C 的 cap250 必须保留。
- 每个 PR 只允许一个任务范围；A/B 分支不要顺手改 C 的 cap，C 分支不要改 A/B 动作。

### 7.9 队长合并前检查清单

- [ ] A 的 `SDK_TRAINING_ACTIONS` 不再包含 `fit_log_mlp_head` / `fit_panel_head` / `fit_six_class_head` / `fit_sensor_gain_head`；
- [ ] A 的 `sdk_runner.py` 没有 log/panel 自动替换，乙烯头替换条件与 v6 一致；
- [ ] B 的配置和 `short_finetune` 都是 `--log1p`，全仓库没有 v9 动作/配置使用 `--sqrt` / `--cbrt`；
- [ ] C 的 `condition_finetune` 仍包含 `--predict-cap 250`，且未新增验证集拟合参数；
- [ ] 三份 10 轮全量冒烟报告均已附上，且无禁用动作；
- [ ] `git diff` 中没有门禁阈值、seed、网络宽度、验证集内容或数据路径的改动。

## 8. GitHub 参考与可借鉴做法

以下仓库是公开的相近问题实现。**只借鉴评测/训练协议，不直接复制模型或数据**；任何外部数据都不得进入 v9 训练。

| 仓库 | 关键做法 | 对本队的用法 |
| --- | --- | --- |
| [SuperAIfuture/gas-sensor-drift-diagnostics](https://github.com/SuperAIfuture/gas-sensor-drift-diagnostics) | UCI batch1–6 为源、batch7–10 为目标；batch-6 选择和 rolling 选择都只用源批次；目标标签不参与拟合和候选选择；固定种子与分区 | A：增加“训练侧时间留出”诊断，候选先过训练侧留出，再过官方公开门禁 |
| [KKK-cell441/rul-evaluation-star](https://github.com/KKK-cell441/rul-evaluation-star) | 评测协议本身会放大/缩小成绩；随机 60/20/20、80/10/10、时间块 70/15/15 的 split sensitivity；validation-bearing 轮换；8 个固定种子；全局/逐样本归一化对照 | B：增加整轴承留出/轮换诊断，报告均值与方差；不要用单一公开 split 选模型 |
| [Thanatosc/gas-sensor-reference-panel](https://github.com/Thanatosc/gas-sensor-reference-panel) | 参考面板输出重校准可能出现反转和误差放大；没有通用的安全参考数量；源拟合与测试集固定 | A：面板/校正头必须保守；v9 删除 log/panel 主路径是有依据的 |
| [thebrownkidd/Jet-Engine-Simulation-Project](https://github.com/thebrownkidd/Jet-Engine-Simulation-Project) | 按工况做归一化、发动机/轴承整组切分、预测有界；轴承是突发失效，稳态退化假设不总成立 | C：条件化只在训练侧拟合；B：不要假设稳态退化，单轴承标定不可迁移 |
| [sindhuja-tiwari/Predictive-Maintenance-Remaining-Useful-Life-Estimation](https://github.com/sindhuja-tiwari/Predictive-Maintenance-Remaining-Useful-Life-Estimation) | RUL 目标在 125 循环处截断；NASA 非对称分数；传感器筛选 | C：cap 与 NASA/最大高估门禁的同类做法 |
| [asgard-ai-platform/skills（rul-tutorial.md）](https://github.com/asgard-ai-platform/skills/blob/main/mfg-predictive-maintenance/references/rul-tutorial.md) | 归一化只在训练集拟合；RUL cap 125；常量传感器剔除 | C：训练侧统计量与 cap 的理由 |
| [facebookresearch/DomainBed](https://github.com/facebookresearch/DomainBed) | 训练域验证选择模型，避免用目标域/测试域调参 | 全部任务：禁止用公开验证反复挑超参 |
| [abob7/gas-drift](https://github.com/abob7/gas-drift) | batch1→batch2–10 与增量 batch 两种协议；KD/DRCA | A：批次日评测的参照；v9 不引入 KD/DRCA |
| [TYaDream/Metric_Drift_Compensation_Network](https://github.com/TYaDream/Metric_Drift_Compensation_Network) | 少样本度量网络处理电子鼻漂移，按训练/测试月份划分 | A：后续可研究的漂移方法，不进入 v9 |

### 8.1 由参考仓库得到的 v9 具体补充

1. **A 增加训练侧时间留出诊断（不改变官方门禁）**：按 `meta.source_index` 把 batch1 的时间后 20% 作为训练侧留出，头拟合只用前 80%。候选只有同时满足“训练侧留出 Macro F1 不降”和“官方公开验证 +0.005”才接受。这样可以直接发现“公开验证涨、时间外推不涨”的头，避免重复 v8 的轨迹问题。
2. **B 增加整轴承留出/轮换诊断**：在训练侧按整根轴承做 leave-one-bearing-out 或 validation-bearing offset 1/2/3，报告 log1p 短续训的 RMSE 均值/方差与 low/mid/high 分组；该诊断只用于稳定性检查，不用于挑 epoch。
3. **C 增加工况簇支持检查**：报告每个 KMeans 簇的训练/验证支持数、各簇 RMSE、长 RUL 尾部最大高估；训练侧统计量只拟合一次，验证集不参与。
4. **全员**：参考 DomainBed 的 source-validation 规则，任何“在公开验证上多试几次挑最好”的做法都禁止；公开验证只作为一次性门禁，不作为超参搜索集。

> 这些诊断是“看清是否过拟合”的工具，不是新的调参手段；诊断结果不改变门禁，也不得据此反复改超参。

## 9. 数据日程日志（2026-11-24 已实现）

`sdk_runner` 现在每轮都会在 `decision` 和候选 `change_summary` 中写入 `data_summary`：

- `train_rows`、`validation_rows`、`feature_count`；
- `train_sha256`、`validation_sha256`；
- A 的 `train_class_counts` / `validation_class_counts`；
- B/C 的 target 均值/最小/最大/分位数与 low/mid/high 组计数；
- 若 start frame 提供 `stage_id` / `dataset_version`，一并记录。

下一次试运行可直接从每轮 `change_summary` 的 `data={...}` 判断平台是“只给当前 batch”还是“累积 batch”，不需要再猜。

本地 stage-aware 回放（UCI batch3–5 仅作 stage 代理，不参与训练/调参）：

| 日程 | round1 train/val | round2 train/val | round3 train/val |
| --- | --- | --- | --- |
| current-only | 445 / 1586 | 1586 / 161 | 161 / 197 |
| cumulative | 445 / 1586 | 2031 / 161 | 2192 / 197 |

结论：harness **不会自动累积历史训练数据**，它严格使用平台本轮提供的 `train.jsonl`。因此平台如果只给当前 batch，模型就会只在该 batch 上续训；如果给累积 batch，才会看到历史数据。v9 的动作策略必须以此为前提，下一次试运行先用 `data_summary` 确认平台日程。

## 10. 队长已完成的 v9 回退（2026-11-24）

为避免等待，队长已在 `integration/v9-20261124` 直接完成 A/B 回退，队员现在只需复核自己负责的任务，不需要重复改代码：

- A：`SDK_TRAINING_ACTIONS` 恢复 v6；删除 `fit_log_mlp_head` / `fit_panel_head` 选项和自动替换；保留 `retrain` 与乙烯头替换。
- B：`short_finetune` 与 `configs/harness-b.member.json` 恢复 `--log1p`；v9 动作不再传 `--sqrt` / `--cbrt`。
- C：保留条件化 + taper + `--predict-cap 250`，未改门禁。
- 数据日程日志：每轮 `data_summary` 记录 `train_rows`、`validation_rows`、类计数/目标统计、数据 SHA。

验证结果：

| 项目 | 结果 |
| --- | --- |
| 主测试 | 114 项通过 |
| A 任务/基线测试 | 11 + 9 项通过 |
| B 任务测试 | 13 项通过（2 skip） |
| C 任务测试 | 34 项通过 |
| 全量预检 | `captain_preflight.py --full-data` 通过 |
| A 预检动作 | `retrain` 采纳 → `fit_ethylene_head` 采纳，无 log/panel |
| B 预检动作 | `short_finetune --log1p` 采纳，第二轮 -1.55% 被拒 |
| C 预检动作 | `condition_finetune + cap250` 采纳，后续 +0.32% 被拒 |

队员复核重点：只检查自己任务的动作/配置/测试是否与本节一致；若发现差异，开小 PR 修正，不要重新引入新头或 sqrt。

### 10.1 本地 10 轮 A 冒烟说明

v9 的 A 动作集合与 v6 完全一致，但本地 `sdk_smoke --task A --rounds 10 --full-data` 在**同一份数据**上会很快饱和在 0.9239（第 1 轮 retrain 0.9188、第 2 轮乙烯头 0.9239、第 3 轮 0.9238 被拒、之后 keep）。v6 平台后程能到 0.95+，依赖每个 stage 提供的新训练数据；因此下一次试运行必须结合每轮 `data_summary` 判断平台数据日程，不能把本地同数据 10 轮结果当作平台轨迹。

### 10.2 镜像 v9 验收

| 项目 | 值 |
| --- | --- |
| 镜像 | `aiplus-harness:v9` |
| 镜像 ID | `sha256:51e775ae5df07cbcd199bf2c2adef8b74204642bfda627d9b995811aec689ef2` |
| 归档 | `dist/v9-candidate-20261124/harness-sdk-v3rc.tar`（65,225,728 字节） |
| 归档 SHA-256 | `686f2617a22f816747537e8c9df1257281721b897c4a4157ae4d212c33368a1a` |
| 验收 | `project-unit`、`official-offline`、容器检查、A/B/C 全量三轮、`docker save/load` 全部通过 |
| 状态 | `local_validation_passed_platform_unverified` |

## 11. 算法优化方向（v9 试运行确认后再做）

前提：v9 先回到 v6 水平（A 0.835、B 359、C 53.1 或更好），并确认平台每轮是 current-only 还是 cumulative。以下方向 **不要和 v9 回退混在一起**，一次只做一个，且必须先过训练侧留出/整组留出，再看公开门禁。

### 11.1 优先级总表

| 优先级 | 方向 | 预期收益 | 风险/成本 | 验证方式 |
| --- | --- | --- | --- | --- |
| P0 | A/B 父锚定预测混合 | 防止新批次/新头把 v6 水平拉回去 | 低/中 | 训练侧时间留出、整轴承留出 |
| P0 | 最差阶段/最差组选模 | 直接对齐官方 20% 最差阶段权重 | 低/低 | 已见 stage 的跨阶段指标 |
| P1 | A 类别先验/长尾校正 | Macro F1，尤其稀有类 | 中/低 | batch1 时间留出 + batch2 门禁 |
| P1 | A 漂移特征重加权/传感器增广 | 跨批次泛化 | 中/中 | 按时间/传感器整组留出 |
| P1 | B 整轴承分组训练 + 跨轴承校准 | low/mid/high 最差组 | 中/中 | leave-one-bearing-out / offset 1/2/3 |
| P2 | C 工况专家/簇级混合 + 训练侧 cap | 工况相关 RMSE、长尾 | 中/高 | engine/FD 子集、工况簇留出 |
| P2 | 小集成/正则化 | 方差、稳健性 | 中/中 | 多 seed 均值/方差 |
| P3 | 架构加宽/激活/优化器 | 不确定 | 高/中 | 源域留出，最后才试 |

### 11.2 P0：A/B 父锚定预测混合

C 已有 `parent_blend`：预测 = α·新模型 + (1−α)·父模型。A/B 目前没有。

做法：

- A/B checkpoint 保存父网络权重（A 约 130 KB，B 约 36 KB，远低于 64 MB）。
- A 混合概率：`p = α·p_new + (1−α)·p_parent`；B 混合预测：`y = α·y_new + (1−α)·y_parent`。
- α 只在**训练侧留出**上选，不看公开验证；A 用 batch1 时间后 20%，B 用整根留出轴承。
- 可选：父模型不确定时 α 低、父模型强时 α 高；不要用公开验证动态调 α。

验收：同父、同数据、同 seed，对比 α∈{0.3,0.5,0.7,0.9}；训练侧留出不降、公开门禁通过、最差组不退化。

### 11.3 P0：最差阶段/最差组选模

官方分数 = 平均阶段提升 80% + 最差阶段提升 20%。当前 harness 主要看当前 stage 的平均指标。

做法：

- 保存每个候选在已见 stage/组上的指标。
- 最终选模规则：
  1. 最差 stage/组不降；
  2. 平均提升达到门槛；
  3. 同分时选更接近 v6 父模型的候选。
- A 用逐类 F1 + 最差类；B 用 low/mid/high 最差组；C 用工况簇/长尾最差组。

验收：用已见 stage 的指标回放，确认新规则不会让最差阶段变差；不改变现有门禁。

### 11.4 P1：A 类别先验/长尾校正

训练/验证类别比例差异极大：Acetone 训练 70、验证 532；Toluene 训练 74、验证只有 5。Macro F1 对稀有类敏感。

可试：

- class-balanced loss / logit adjustment：按训练类频率给损失或 logits 加权；
- mild class weights：不要用强 balanced sampling（v6 早期 balanced 在公开验证上被拒）；
- 不要围绕 Toluene 的 5 条调参，只作为报告项。

验收：batch1 时间后 20% 留出 + batch2 门禁；稀有类召回提升、其他类不降。

### 11.5 P1：A 漂移特征重加权 / 传感器增广

UCI 的 16 个传感器漂移程度不同。参考 `SuperAIfuture/gas-sensor-drift-diagnostics` 的 feature-distance reweighting / temporal validation，但只在源域做。

可试：

- 计算训练侧各传感器/特征的 PSI/KS，给高漂移特征降权或剔除；
- 传感器增益/偏移增广：训练时对每个传感器加 ±5–10% 增益、±3–5% 偏移；
- 只在训练集做增广，验证集保持原始分布。

风险：v7 的 sensor-gain 头类似思路但过拟合；这里改的是基座训练数据增广，不是新增校正头，且必须过训练侧留出。

### 11.6 P1：B 整轴承分组训练 + 跨轴承校准

B 的误差主要是 high 组低估，单轴承标定不迁移。

可试：

- group-balanced loss：low/mid/high 或按训练分位数分组，给最差组更高权重；
- 跨轴承偏差校准：在多个训练轴承上拟合简单线性/分位数修正，留出整根轴承验证；不要用单根 Bearing3_3 标定；
- 多 seed 短续训平均：3 个 log1p 5-epoch 模型平均，降低方差；
- 固定 log1p，不回到 sqrt。

验收：leave-one-bearing-out / validation-bearing offset 1/2/3；报告 mean/std RMSE 与最差组。

### 11.7 P2：C 工况专家 / 簇级混合 + 训练侧 cap

C 现在是一个全局 MLP + 条件归一化 + 父锚定。

可试：

- per-condition experts：6 个 KMeans 簇各训练一个小模型，或 mixture-of-experts 按簇加权；
- 簇级 α/taper：低支持簇更靠近父模型；
- 训练侧 cap：固定 250 改为训练侧分位数（如 99%）的软 cap，减少对真实长 RUL 的硬截断；
- engine/FD 子集留出，避免同发动机泄漏。

验收：各簇 support、簇内 RMSE、NASA、最大高估；低支持簇回退父锚点。

### 11.8 P2：小集成 / 正则化

- 3-seed 小集成：A 平均概率、B/C 平均预测；模型很小，CPU 可承受；需要 checkpoint/loader 支持多组权重。
- weight decay / input noise / dropout：A/C 目前没有 weight decay；只在源域留出上试 mild 正则，不要用公开验证挑。
- 不做大的架构搜索；B 加宽到 128 已证明恶化，A/C 先试 64 宽即可。

### 11.9 不建议现在做

- 再引入 `fit_log_mlp_head`、`fit_panel_head`、`six_class_head`、`sensor_gain_head`；
- B 用 sqrt/cbrt；
- 单轴承线性标定、`--save-best`/`--selection` 按公开验证挑 epoch；
- 用 UCI batch3–10 训练或调超参（只能做离线诊断）；
- 在公开验证上反复试候选。

### 11.10 实施顺序

1. 先做 P0 两项（A/B 父锚定混合 + 最差阶段选模），不改变基座模型，风险最低。
2. 等 v9 试运行的 `data_summary` 确认平台是 current-only 还是 cumulative：
   - cumulative → 跨 batch 域泛化/持续学习；
   - current-only → 父锚定混合和 EWC/小学习率续训更重要。
3. 再做 A 的长尾/漂移特征和 B 的整轴承分组；C 的工况专家放最后。
