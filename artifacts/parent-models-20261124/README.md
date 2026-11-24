# 任务 A/B/C 父模型（2026-11-24）

本目录保存两类父模型，均为 `checkpoint.npz`，不含训练数据、凭据或日志。

## 1. `official-baseline/`

平台 v8 试运行第 1 轮实际使用的父模型，对应平台 artifact：

| 任务 | 平台 artifact ID | 本地文件 | SHA-256 |
| --- | --- | --- | --- |
| A 气体识别 | `baseline-cpu-a-guide-20261110-v1` | `official-baseline/a-gas/checkpoint.npz` | `fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757` |
| B 轴承 RUL | `baseline-cpu-b-rul-20261110-v1` | `official-baseline/b-rul/checkpoint.npz` | `c7d819fcee9d25459c583b5ffdb35593d4a47b524ed152d0226bf81a283314b4` |
| C 发动机 RUL | `baseline-cpu-c-guide-20261110-v1` | `official-baseline/c-engine/checkpoint.npz` | `98ec6e30e38aee56ca15b7d624a8f412226d46fe97b170667a567601c700bc4e` |

元数据：

- A：classification，6 类，hidden 32，epochs 20，steps 80，无校正头。
- B：regression，分钟，hidden 24，epochs 15，steps 825，identity 目标。
- C：regression，循环，hidden 32，epochs 15，steps 6630，无条件化。

## 2. `v6-final/`

2026-11-18 冻结的 v6 最终模型，也是当前已知隐藏表现最好的父模型（v6 正式成绩 68.02）：

| 任务 | 本地文件 | SHA-256 |
| --- | --- | --- |
| A 气体识别 | `v6-final/a-gas/checkpoint.npz` | `1bf19d579b33fa5980a7943acaad4c99fd39a7d1e5d058ec67142a9775b6c6fd` |
| B 轴承 RUL | `v6-final/b-rul/checkpoint.npz` | `ce15015834ba560eaf0eb8664d06c0e1091febd210f63bec0f935e69f649e8ff` |
| C 发动机 RUL | `v6-final/c-engine/checkpoint.npz` | `3536885536b1e6af94cac7451f6083cb3f35421c0ed917665f28366d380c9075` |

元数据：

- A：classification，6 类，hidden 32，epochs 26，steps 104，含 `pair_head`、`ethylene_head`。
- B：regression，分钟，hidden 96，epochs 245，steps 13475，`target_transform=log1p`。
- C：regression，循环，hidden 32，epochs 265，steps 117130，`condition_normalization=kmeans6`，`parent_blend.alpha=0.25`。

## 3. v8 试运行结论（2026-11-23）

v8 试运行 run `c62d47af6a0f88d279c015ed1b6cea18` 的隐藏指标：

| 任务 | v6 试运行隐藏指标 | v8 试运行隐藏指标 | 判断 |
| --- | ---: | ---: | --- |
| A Macro F1 | 0.8353 | **0.6841** | 明显回退 |
| B RMSE（分钟） | 359.34 | **569.78** | 明显回退 |
| C RMSE（循环） | 53.76 | **53.11** | 略好 |

结论：

- A 的 signed-log 头和面板头在平台轨迹中把公开验证卡在 0.86 左右，未复现 v6 后程重训到 0.95+ 的路径；下一版本应回到 v6 A 动作序列。
- B 的 sqrt 目标变换在公开验证 588.71，但隐藏 RMSE 569.78，远差于 v6 log1p 的 359.34；下一版本应回退到 log1p。
- C 的条件化 + taper + cap250 隐藏 53.11，略优于 v6，可保留。

## 4. 使用说明

这些文件只用于复现和对照，不包含比赛隐藏数据或标签。加载方式与比赛包一致：

```python
from tasks.a_gas.baselines.model import Model  # A
model = Model.load("artifacts/parent-models-20261124/official-baseline/a-gas/checkpoint.npz")
```

B/C 分别使用 `tasks/b-bearing/baselines/model.py`、`tasks/c-engine/baselines/model.py`。
