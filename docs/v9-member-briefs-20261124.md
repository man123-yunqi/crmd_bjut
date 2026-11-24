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
