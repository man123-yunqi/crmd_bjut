# 任务代码目录

三名成员各自只在自己的目录里写代码，互不修改对方文件。

```
tasks/
├── a-gas/       成员 2：A 气体识别
├── b-bearing/   成员 3：B 轴承 RUL
└── c-engine/    成员 4：C 发动机 RUL
```

## 一、目录结构（每人相同）

```
tasks/<任务>/
├── README.md          # 任务说明、实验结果摘要
├── baselines/         # 从官方训练包复制过来的代码，在这里修改
├── experiments/       # 实验脚本、配置、笔记
├── analysis/          # 漂移分析、误差分析
└── adapter.py         # 统一接口（可后补）
```

## 二、初始化自己的任务（推荐一条命令）

先在 WSL 里激活环境，然后在仓库根目录执行（以 A 为例）：

```bash
source ~/.venvs/aiplus/bin/activate
bash scripts/setup_member_task.sh a-gas
```

脚本会自动完成：

1. 切到自己的分支（要求工作区干净）
2. 把 `竞赛训练包/` 链接到仓库根目录（如果不在仓库内）
3. 复制官方 `baselines/` 到 `tasks/a-gas/baselines`
4. 用成员配置初始化 Harness 状态并打印结果

训练包在别的路径时：

```bash
bash scripts/setup_member_task.sh a-gas --packs /path/to/竞赛训练包
```

### 手工方式（脚本失败时）

```bash
git checkout feat/a-gas
cp -r 竞赛训练包/cpu-a-guide-20261110-v1/baselines tasks/a-gas/baselines
python -m harness.cli init --config configs/harness-a.member.json --force
```

B/C 换成自己的包名和配置。把 `tasks/*/baselines/` 提交到自己的分支。
数据仍然留在 `竞赛训练包/*/public/`，不复制、不提交。

### 自检 adapter

```bash
python scripts/check_adapter.py a-gas
```

会调用 `evaluate` 和 `predict`，输出官方基线指标和一条预测结果，
用来确认接口和路径都正确。

## 三、统一接口

所有任务对外提供同样的四个函数，Harness 和平台 SDK 只依赖这个接口：

```python
def train(previous_checkpoint, train_batch, config):
    """用上一轮检查点继续训练，返回新检查点路径或对象。"""

def predict(checkpoint, inputs):
    """返回平台预测协议：分类 [{label, score}]，回归 {"value": number}。"""

def evaluate(checkpoint, validation_batch):
    """返回主指标、最差分组指标、资源消耗。"""

def rollback(active_checkpoint):
    """返回上一轮检查点；没有上一轮时返回 None。"""
```

接口签名和返回结构一经确认不再更改；内部实现可以自由修改。

### 输入输出示例

**train**

```json
{
  "previous_checkpoint": "/path/to/checkpoint.npz",
  "train_batch": {
    "train": "/path/to/train.jsonl",
    "validation": "/path/to/validation.jsonl"
  },
  "config": {
    "output_dir": "/path/to/runs/cycle01-retrain",
    "epochs": 3,
    "learning_rate": 0.003,
    "stage_id": "cycle01-retrain"
  }
}
```

返回：

```json
{
  "checkpoint": "/path/to/runs/cycle01-retrain/checkpoint.npz",
  "output_dir": "/path/to/runs/cycle01-retrain"
}
```

`output_dir` 必须是新目录，已存在会抛 `FileExistsError`。B 的 `config`
可加 `"label_provenance": "/path/to/labels-provenance.json"`。

**predict**

A 输入（128 维）：

```json
{"inputs": {"features": [0.12, -0.03, 0.55, "…共 128 个数"]}}
```

A 输出：

```json
{"outputs": [
  {"label": "Ethanol", "score": 0.91},
  {"label": "Ethylene", "score": 0.04}
]}
```

B 输入（水平/垂直各 17 维）：

```json
{"inputs": {"features": {"horizontal": [0.1, "…共 17 个"], "vertical": [0.2, "…共 17 个"]}}}
```

B/C 输出：

```json
{"outputs": {"value": 1234.5}}
```

C 输入（3 项设置 + 21 项传感器）：

```json
{"inputs": {"settings": [-0.0007, 0.0004, 100.0], "sensors": [641.8, "…共 21 个"]}}
```

**evaluate**

输入：检查点路径 + 带标签的 validation.jsonl。

A 返回：

```json
{"metrics": {"accuracy": 0.8786, "macro_f1": 0.7140}, "rows": 1244}
```

B 返回：

```json
{"metrics": {"mae": 563.11, "rmse": 681.16}, "rows": 1230}
```

C 返回：

```json
{"metrics": {"mae": 38.90, "rmse": 52.87}, "rows": 23049}
```

**rollback**

输入当前检查点，返回 `train()` 记录的父检查点路径；官方基线没有父记录，
返回 `null`。

```json
"/path/to/runs/cycle01-retrain/checkpoint.npz"
```

> 示例中的数值仅表示格式，实际以运行时输出为准。

## 四、Harness 如何指向你们的代码

Harness 默认指向官方训练包。要用自己改过的代码，复制一份配置并改
`package_root` 和 `baseline_checkpoint`，例如 A：

```json
{
  "package_root": "tasks/a-gas",
  "baseline_checkpoint": "../../竞赛训练包/cpu-a-guide-20261110-v1/checkpoint.npz",
  "data": {
    "train": "../../竞赛训练包/cpu-a-guide-20261110-v1/public/train.jsonl",
    "validation": "../../竞赛训练包/cpu-a-guide-20261110-v1/public/validation.jsonl"
  }
}
```

前提是 `tasks/a-gas/baselines/configs/A.json` 存在（复制过来即可）。

## 五、分支与提交

| 成员 | 分支 | 只改这个目录 |
| --- | --- | --- |
| 成员 2 | `feat/a-gas` | `tasks/a-gas/` |
| 成员 3 | `feat/b-bearing` | `tasks/b-bearing/` |
| 成员 4 | `feat/c-engine` | `tasks/c-engine/` |

- 不修改 `harness/`、`configs/`、`docs/`（接口或文档需要改，先找队长）
- 不提交数据、检查点、权重、`.env`、运行输出
- 每个有意义的实验单独提交，提交信息写清改了什么

## 六、不能提交的内容

- `竞赛训练包/` 里的数据和官方包
- `tasks/*/runs/`、`tasks/*/artifacts/`、`*.npz`
- `.env`、`workdir/`、`.venv/`、`swanlog/`

这些已在 `.gitignore` 中排除。
