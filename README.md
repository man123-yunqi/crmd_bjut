# crmd_bjut · 智训引擎企业赛 v17

**企业赛正式评测得分：24.611。** 本仓库源码对应取得该成绩的提交版本：**本地 v17（评测平台 v16）**。下表列出该版本的原提交镜像及校验值。

`main` 当前只保留该版本正式运行、镜像构建和离线验证所需的文件，不包含数据集、检查点、评测日志或凭据。

| 原提交产物 | 校验值 |
| --- | --- |
| 归档 | `sdk-v17-v15fast-20261130-r27-945be80cb0df.tar` |
| 归档 SHA-256 | `945be80cb0df581007017d9346769816804d1984ada29616c9f33ef0f190267a` |
| 镜像 ID | `sha256:09c5d24275276c68514ef0f72dcb705d7d80292088fb275349cca6088b0962a6` |

训练和预测源码、正式配置及官方 SDK 均取自原提交归档。保留的 55 个原镜像文件已逐字节核对；启动脚本只删除旧的本地命令，保留正式命令和 SDK 声明的 `predict_argv` 启动方式。精简镜像不再打包旧实验和报告，因此重新构建的镜像 ID 不等同于上表中的原提交镜像 ID。

如持有原提交归档，可用以下命令核对上表中的 SHA-256：

```bash
sha256sum sdk-v17-v15fast-20261130-r27-945be80cb0df.tar
```

## 源码在哪里

| 路径 | 用途 |
| --- | --- |
| [`Dockerfile`](Dockerfile)、[`docker/entrypoint.sh`](docker/entrypoint.sh) | 构建 Linux/amd64 镜像；启动正式 SDK 入口 |
| [`contest_submission.py`](contest_submission.py) | SDK 选手模块，将训练、预测委派给 Harness |
| [`harness/sdk_runner.py`](harness/sdk_runner.py) | 读取本轮父检查点和公开数据，诊断、训练候选、按实际指标选模并保存跨轮状态 |
| [`harness/sdk_predict.py`](harness/sdk_predict.py)、[`harness/dataset.py`](harness/dataset.py) | 从选中产物逐行预测；解析公开 JSONL 与特征 |
| [`configs/`](configs/) | A/B/C 三份正式任务配置 |
| [`tasks/a-gas/baselines/`](tasks/a-gas/baselines/) | A：气体识别，使用 Macro F1；保留气体分类器与校正头 |
| [`tasks/b-bearing/baselines/`](tasks/b-bearing/baselines/) | B：轴承剩余寿命（分钟），使用 RMSE；采用 log1p 目标变换 |
| [`tasks/c-engine/baselines/`](tasks/c-engine/baselines/) | C：发动机剩余寿命（循环），使用 RMSE；工况归一化首轮为 60 epoch、学习率 0.001、batch 256、6 个簇 |
| [`vendor/`](vendor/) | 官方 `contest_harness==1.0.2` 的构建文件、入口模板与来源校验信息 |
| [`scripts/sdk_smoke.py`](scripts/sdk_smoke.py)、[`tests/`](tests/) | 离线宿主、SDK 回归和训练/预测链路验证，不进入镜像 |

v17 的提速集中在 JSONL 快速解析、A 两个校正头共享特征计算，以及对只读模型产物元数据的有限缓存。每轮仍使用当前发布数据、父模型和真实宿主回执；候选须实际测量再决定是否采用。预测协议和逐行刷新不变。

## 构建与运行

在 Linux 或 WSL 中进入仓库根目录，使用 Docker 构建。运行以 4 核、8 GiB 为限，无需 GPU。

```bash
docker build --platform linux/amd64 -t crmd-bjut:v17 .
docker run --rm --network none --read-only --cpus 4 --memory 8g crmd-bjut:v17 describe
docker save -o crmd-bjut-v17.tar crmd-bjut:v17
```

`describe` 输出一行能力声明。正式协议为 `contest.harness.workspace.v2`，三个命令分别调用 `/app/harness.py describe`、`train`、`predict`。`train` 等待评测宿主发送 `start`，通过双向 JSONL 完成模型诊断、候选测量、选模和状态提交；`predict` 从标准输入逐行读取样本，使用 `/model` 中的选中产物，逐行输出并立即刷新。不能把 `docker run ... train` 当作无需宿主的训练命令。

- 只读：`/app`、`/data`（公开训练与验证）、`/previous`（本轮父模型）、`/state`（历史状态）、`/model`（预测产物）。
- 可写：`/workspace`、`/tmp`。
- 模型调用与计费由评测宿主处理；镜像不直连模型服务，也不需要传入 API Key。官方 SDK 和 A/B/C 初始基线来自赛事主办方，来源及再分发说明见 [`vendor/README.md`](vendor/README.md)。

## 离线验证

用 Python 3.12 创建虚拟环境，在仓库根目录运行：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -p 'test_sdk_bridge.py'
```

如需验证容器里的真实训练和逐行预测，从赛事主办方另行取得公开训练包，放在 `竞赛训练包/` 下。包内应包含 `checkpoint.npz`、`public/train.jsonl` 和 `public/validation.jsonl`，不要提交这些文件。

| 任务 | 训练包目录名 |
| --- | --- |
| A | `cpu-a-guide-20261110-v1` |
| B | `cpu-b-rul-20261110-v1` |
| C | `cpu-c-guide-20261110-v1` |

```bash
for task in A B C; do
  python scripts/sdk_smoke.py --task "$task" --rounds 2 --image crmd-bjut:v17
done
```

冒烟测试使用公开样本和离线宿主，检查候选产物和预测是否能在输入 EOF 前返回，不调用真实大模型，不产生正式分数。
