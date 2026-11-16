# 任务调整说明（11/16）

> 依据 11/15 晚到 11/16 上午的代码与 SwanLab 检查结果。
> 成员按各自章节修改，完成后在群里回报，队长 18:00 统一验收。
> A/C 整合后的补充要求见 [`followup-adjustments.md`](followup-adjustments.md)。

## 总览

| 任务 | 负责人 | 结论 | 需要改什么 | 优先级 |
| --- | --- | --- | --- | --- |
| A 气体识别 | 成员 2 | 基本就绪 | 队长配置加 `--pair-head`，成员确认从任意父检查点可用 | 低 |
| B 轴承 RUL | 成员 3 | **未接入 Harness** | 把 log1p、非对称损失、24→96 加宽接进标准训练入口和 adapter | **最高** |
| C 发动机 RUL | 成员 4 | 缺代码目录 | 补 `tasks/c-engine/baselines/`，队长调动作参数 | 高 |

---

## A：只需配置调整

成员 2 的 `train.py` 已支持 `--pair-head`，队长独立复现结果：

- Macro-F1 **0.928085**
- 乙醛 F1 **0.9686**
- Accuracy **0.964630**

### 队长要做

`configs/harness-a.member.json` 增加：

```json
"extra_train_args": ["--pair-head"]
```

### 成员 2 要确认

- `--pair-head` 从**非官方**父检查点（例如上一轮普通续训产物）也能正常运行
- 检查点能保存和加载 pair-head 相关参数
- `python scripts/check_adapter.py a-gas` 在任何情况下都通过

### 验收

```bash
python -m harness.cli init --config configs/harness-a.member.json --force
python -m harness.cli run --config configs/harness-a.member.json \
  --batch <批次目录> --force-action retrain --no-llm
```

候选 Macro-F1 应接近 0.92；不要求每次都必须达到，但候选记录要能解释。

---

## B：改动最大，必须改代码

B 分支的 `baselines/train.py` 和 `baselines/model.py` 与官方**完全一致**。
620.8 的 RMSE 是用 `experiments/train_log_asym.py` 等独立脚本跑出来的，
Harness 调用 `baselines.train` 时用不到这些改进。

### 1. `tasks/b-bearing/baselines/train.py`

增加参数：

```text
--log1p            目标变换 log(RUL+1)，评估和预测时还原
--asym FLOAT       高估惩罚系数，例如 2.0
--weight-decay FLOAT
--hidden INT       例如 96
```

要求：

- `--log1p` 只影响目标和反变换，不改输入特征
- `--asym` 对 `pred > true` 的样本施加系数
- `--hidden` 与父检查点宽度不同时，执行 Net2Net 加宽迁移，
  迁移后输出保持不变，再继续训练
- 检查点 `meta` 记录 `hidden`、`target_transform`、`asym`
- 不传新参数时，行为与官方完全一致

### 2. `tasks/b-bearing/baselines/model.py`

- 支持可变 `hidden`
- 支持 `target_transform`：预测时 `expm1`、截断非负
- 保存/加载校验 `hidden` 和 `target_transform`
- 保持 `checkpoint.npz` 约定和 Adam 状态

### 3. `tasks/b-bearing/adapter.py`

`train()` 把以下 config 字段传给 CLI：

```python
config["log1p"], config["asym"], config["weight_decay"], config["hidden"]
```

`evaluate()` 保持不变，指标仍用官方 `metrics`，但模型内部要完成反变换。

### 验收

```bash
python -m baselines.train --profile B \
  --resume <官方 checkpoint.npz> \
  --train <train.jsonl> --validation <validation.jsonl> \
  --hidden 96 --log1p --asym 2.0 --weight-decay 1e-3 \
  --epochs 120 --output tasks/b-bearing/runs/check-best
```

要求：

- RMSE ≤ **620.8**
- MAE ≤ **493**
- 预测输出为分钟数，非负
- `python scripts/check_adapter.py b-bearing` 通过
- 不传新参数时，基线仍为 RMSE 681.16 / MAE 563.11

如果来不及全部接进 `train.py`，最低要求是提供一个 Harness 能调用的固定入口，
并在群里说明用法；优先按标准入口做，因为 Harness 已支持 `extra_train_args`。

队长会这样配置：

```json
"extra_train_args": [
  "--hidden", "96", "--log1p", "--asym", "2.0", "--weight-decay", "0.001"
]
```

---

## C：补目录 + 调动作参数

C 分支没有 `tasks/c-engine/baselines/`，adapter 会直接报 baselines 不完整。

### 成员 4 要做

```bash
cp -r 竞赛训练包/cpu-c-guide-20261110-v1/baselines tasks/c-engine/baselines
git add tasks/c-engine/baselines
git commit -m "feat(c): add official baselines for adapter"
git push origin feat/c-engine
```

### 队长要做

`configs/harness-c.member.json`：

```json
"actions": {
  "retrain_epochs": 100,
  "more_epochs": 100,
  "lower_lr_factor": 0.5
}
```

官方 C 基线学习率 0.002，`lower_lr_factor=0.5` 对应 0.001；
100 epoch 对应主推配置。

### 验收

```bash
python scripts/check_adapter.py c-engine
```

应返回 `rmse=52.87`。

用标准训练入口复现：

```bash
python -m baselines.train --profile C \
  --resume <官方 checkpoint.npz> \
  --train <train.jsonl> --validation <validation.jsonl> \
  --epochs 100 --learning-rate 0.001 \
  --output tasks/c-engine/runs/check-best
```

要求 RMSE ≤ **51.09**。如果达不到，说明改进依赖自定义训练循环，
需要像 B 一样把关键参数接进 `baselines/train.py`。

---

## 统一验收（改完后每人执行）

```bash
# 1. adapter 接口
python scripts/check_adapter.py 你的任务

# 2. 你的训练入口能跑通
python -m baselines.train ...

# 3. 只提交自己的目录
git status
git add tasks/你的任务
git commit -m "feat(...): ..."
git push origin feat/你的分支
```

队长在 18:00 后执行：

```bash
python scripts/integrate.py check
```

---

## 时间与责任

| 时间 | 谁 | 交付 |
| --- | --- | --- |
| 15:00 | 成员 4 | `tasks/c-engine/baselines/` 推送 |
| 17:00 | 成员 3 | B 的 log1p / asym / 加宽进入 `baselines/train.py` 和 adapter |
| 17:00 | 队长 | A 配置 `--pair-head`，C 配置 100 epoch / lr 0.001 |
| 18:00 | 队长 | 验收三个分支、合并 main、重建镜像 |
| 11/17 | 队长 | Harness 证据、提交包、平台提交草稿 |

## 不要做的事

- 不要修改 `harness/`、`configs/`、`docs/`，需要改先找队长
- 不要提交数据、权重、`.env`、`workdir/`
- 不要改动别人的 `tasks/` 目录
- 不要为了通过验收而伪造指标或偷偷用隐藏测试
