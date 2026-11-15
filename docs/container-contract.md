# Harness 容器标准约定

镜像按最常见的评测平台约定实现。平台只需要挂载三个目录、设置一个环境变量，
就可以运行完整闭环或独立预测。

## 一、标准目录

| 容器内路径 | 内容 | 权限 |
| --- | --- | --- |
| `/workspace/package` | 官方训练包：`baselines/`、`checkpoint.npz`、`public/` | 只读 |
| `/workspace/batch` | 当前批次：`train.jsonl`、`validation.jsonl`（预测时为 `requests.jsonl`） | 只读 |
| `/workspace/output` | 决策、验证 JSON、模型产物、预测结果 | 读写 |
| `/workspace/state` | Harness 状态与历史，跨轮次保留 | 读写 |

镜像内已经创建这四个目录，平台不挂载时也能运行，但输出会留在容器里、
容器结束后丢失，所以输出目录必须挂载。

## 二、运行完整闭环

```bash
docker run --rm \
  --platform linux/amd64 \
  --cpus=4 -m 8g --network none \
  -v /path/to/package:/workspace/package:ro \
  -v /path/to/batch:/workspace/batch:ro \
  -v /path/to/output:/workspace/output \
  -v /path/to/state:/workspace/state \
  -e TASK=A \
  -e PYTRIO_API_KEY=... \
  aiplus-harness:dev run
```

也可以直接执行：

```bash
docker run ... aiplus-harness:dev
```

默认命令就是 `run`。

## 三、独立预测

```bash
docker run --rm \
  --platform linux/amd64 --network none \
  -v /path/to/package:/workspace/package:ro \
  -v /path/to/batch:/workspace/batch:ro \
  -v /path/to/output:/workspace/output \
  -e TASK=A \
  aiplus-harness:dev predict
```

输入：`/workspace/batch/requests.jsonl`，每行 `{"inputs": {...}}`
（也兼容直接是 inputs 对象）。

输出：`/workspace/output/predictions.jsonl`

- 分类：`{"outputs": [{"label": str, "score": float}, ...]}`
- 回归：`{"outputs": {"value": float}}`

如果找不到 `requests.jsonl`，会自动使用 `validation.jsonl` 的 inputs。

## 四、环境变量

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `TASK` | `A` | A / B / C |
| `PYTRIO_API_KEY` | 空 | 设置后启用 LLM 诊断 |
| `PYTRIO_BASE_URL` | `https://pytrio.com/api/openai/v1` | OpenAI 兼容地址 |
| `PYTRIO_MODEL` | `Qwen/Qwen3.8-27B` | 模型 ID |
| `PACKAGE_ROOT` | 自动识别 | 覆盖训练包路径 |
| `BASELINE_CHECKPOINT` | 包内 `checkpoint.npz` | 父检查点 |
| `BATCH_DIR` | 自动识别 | 批次目录 |
| `WORKDIR` | `/workspace/state` | 状态目录 |
| `OUTPUT_DIR` | `/workspace/output` | 输出目录 |
| `FORCE_ACTION` | 空 | 人工指定白名单动作，仅试运行用 |

所有路径也可以用命令行参数覆盖：
`--task`、`--package-root`、`--checkpoint`、`--batch-dir`、
`--workdir`、`--output-dir`、`--force-action`、`--llm/--no-llm`。

## 五、输出文件

`run` 结束后写入 `/workspace/output`：

| 文件 | 内容 |
| --- | --- |
| `decision.json` | 本轮完整决策记录 |
| `validation.json` | 平台验证 JSON（当前指标、候选指标、决策） |
| `state.json` | Harness 状态快照 |
| `decisions.jsonl` | 全部历史决策 |
| `checkpoint.npz` | 当前工业模型产物 |
| `artifact_manifest.json` | 产物清单与总大小 |

产物总量必须 ≤ 64 MiB；超过时进程返回码 2。

## 六、自动识别（兼容不同平台）

如果平台不使用上面的标准路径，镜像会依次尝试：

- 训练包：`/workspace/package`、`/data/package`、`/app/package`、`/package`
- 批次：`/workspace/batch`、`/data/batch`、`/input`、`/workspace/input`
- 输出：优先真实挂载的 `/workspace/output`、`/output`、`/data/output`
- 状态：`/workspace/state`、`/state`
- 检查点：包内、`/workspace/output/checkpoint.npz`、常见挂载位置

如果仍然不匹配，只需要改 `harness/platform_runner.py` 顶部的候选列表，
或通过环境变量/命令行参数显式指定，不需要改 Harness 核心。

## 七、平台没有挂载训练包时

如果镜像内已经包含成员代码（`tasks/<任务>/baselines`），运行器会回退到
镜像内代码；但 `checkpoint.npz` 和批次数据仍然需要平台挂载或通过参数指定。

## 八、自测

```bash
bash scripts/test_container.sh
```

会用标准目录布局构建并运行一次完整闭环和一次预测，检查输出文件是否齐全。
