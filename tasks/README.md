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

## 二、第一步：复制官方代码

官方训练包不进 Git，但**代码要进 Git**，这样改动可追溯。
在仓库根目录执行（以 A 为例）：

```bash
cp -r 竞赛训练包/cpu-a-guide-20261110-v1/baselines tasks/a-gas/baselines
```

B/C 换成自己的包名。然后把 `tasks/*/baselines/` 提交到自己的分支。

数据仍然留在 `竞赛训练包/*/public/`，不复制、不提交。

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
