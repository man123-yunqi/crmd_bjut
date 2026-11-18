# 官方 Harness SDK 接入与本地验收

更新日期：2026-11-18。本文是 SDK 版的现行约定；旧的 `/workspace/batch` 自动探测只用于本地演示，不能当成平台协议。

## 1. 来源与边界

- SDK：`contest_harness` 1.0.2。
- 协议：`contest.harness.workspace.v2`。
- 官方文档：<https://rsi-index.115.zone/downloads/contest-harness-sdk-1.0.2.md>。
- 下载包：<https://rsi-index.115.zone/downloads/contest-harness-sdk-1.0.2.tar.gz>。
- 下载归档 SHA256：`c676c8beeef69cece9cbec5a633d05dbb9832eb22b6f761913f2315bd1f85133`。
- 源码保存在 `vendor/contest-harness-sdk-1.0.2/`，原 SDK 不作修改。
- 官方 SDK 的分发包未附独立 LICENSE 文件，不擅自为其声明 MIT/Apache 等授权；对外再分发前以主办方授权为准。

本地离线宿主替身不是官方宿主，模型调用回执明确带 `offline-` 前缀，不代表真实模型调用或正式成绩。

## 2. 入口与模块

镜像中直接复制官方 `template/harness.py` 为 `/app/harness.py`，默认选手模块是 `/app/contest_submission.py`：

```text
python3 /app/harness.py describe
python3 /app/harness.py train
python3 /app/harness.py predict
```

- `contest_submission.py`：任务声明和 SDK 回调。
- `harness/sdk_runner.py`：训练协议桥接，复用现有漂移、动作、训练、门禁模块。
- `harness/sdk_predict.py`：加载选中产物的检查点、代码和配置，避免跨任务模块缓存污染。
- `harness/local_llm.py`：开发机直连客户端，不进入提交镜像。
- `harness/cli.py`：原本地闭环入口保留，与 SDK 原生状态格式分开。

## 3. 正式运行合同

| 路径 | 权限 | 用途 |
| --- | --- | --- |
| `/app` | 只读 | 代码和 SDK 入口 |
| `/data/train.jsonl`、`/data/validation.jsonl` | 只读 | 授权公开投影，以 `rnd.data` 路径为准 |
| `/previous` | 只读 | 本轮父产物；经 `rnd.parent.path()` 核对声明及摘要 |
| `/state` | 只读 | 上轮原生状态，首轮可能不存在 |
| `/model` | 只读 | 预测时挂载的选中产物 |
| `/workspace` | 可写 | 本轮工程、候选、状态副本 |
| `/tmp` | 可写 | 临时文件，不依赖其可执行权限 |

数据集代号 A/B/C 与任务类型 classification/regression 是两组不同概念。
B 当前只支持分钟单位的 RUL 回归；合同、类别、目标单位或检查点不匹配时明确失败，绝不猜测标签。
公开投影不保证提供设备分组元数据，不通过样本标识反推设备或隐藏标签。

## 4. 每轮行为

1. 读取 SDK `start` 帧，核验冻结合同和真实父检查点，不从旧状态覆盖本轮父模型。
2. 复制只读原生状态到新的 `/workspace` 子目录；读取平台历史与公开数据。
3. 计算漂移与本地诊断指标，通过 `rnd.model()` 发起诊断调用。
4. 在动作白名单内执行一次真实父模型续训，或核验允许恢复的历史产物。
5. 新候选包含 `checkpoint.npz`、预测代码与配置、真实 `training.json` 和 `history.jsonl`，通过 `submit_candidate()` 提交。
6. 候选必须同时通过本地主指标/分组/资源门禁和宿主公开指标门禁才进入允许选择列表。
7. 再通过 `rnd.model()` 基于真实测量与允许列表选择产物；模型不能越过门禁。
8. `save_state()` 保存统计、产物 ID、最近十轮摘要及最近一轮详细记录。
9. `finish()` 引用实际读取的历史 ID 和本轮真实模型回执，收到确认后退出。

RPC 或回执错误直接失败，不伪造完成记录。模型调用已成功、但回复不是合法 JSON 时，诊断可规则降级；最终选择无法解析则保留父模型。训练超时可在有有效回执的前提下记录失败并保留父模型。

宿主父模型指标取自 `start.current_validation[metric]`（平铺，例如 `current_validation.macro_f1`），候选指标取自 `candidate_response.summary.metrics[metric]`。这是 v5 试运行 `1464772c3136c27d43b131315fc16929` 的 `host_metric_contract.frame_shape/candidate_shape` 确证的实际结构；官方 SDK 原样传递，不会替父指标增加 `metrics` 包装。旧离线宿主的 `current_validation.metrics` 包装仅作兼容；两处主指标冲突时拒绝。缺失、布尔值、非有限或未知结构继续保守拒绝，不递归猜键名、不拿本地数字补造宿主分数。离线宿主已同步使用父平铺、候选嵌套结构，防止假宿主与桥接代码共同重复同一个错误。

回滚只使用本帧 `artifacts` 允许的 ID，经 SDK 恢复并核验摘要；在当前公开验证集上检查历史模型，不拿旧阶段指标与新阶段直接相减。C 的回滚恢复与训练分支使用同一风险约束：恢复模型的 NASA 与最大高估不得高于本轮父模型，否则不可选择。暂不自动按旧阶段指标触发“下降 10%”回滚；原本地 CLI 的固定参考集回滚逻辑仍保留。

训练前另有重复实验抑制：实验签名由父检查点 SHA、训练集 SHA、验证集 SHA 和动作配置组成。仅当原生状态显示同一签名已完成测量并被拒绝时，本轮跳过训练并保留父模型，原因写入 `local_fallbacks` 的 `repeat_experiment` 与 `repeat_of_round`；训练报错、超时或数据/父模型变化时允许重新实验。这是“评估后决定不实验”，不是把失败记为成功，也不改变任何采用门禁。

已验证的任务路径会做有记录的替换：C 的父模型尚未条件化时，若模型选择普通重训，改用 `condition_finetune`（普通重训的尾部风险已被验证为不可接受）；A 的父模型 Macro-F1 ≥ 0.85 且尚无乙烯头时，若模型选择普通续训，改用 `fit_ethylene_head`（弱父仍先完整续训）。替换原因写入 `local_fallbacks` 的 `action_substitution`，模型仍可选择保留父模型，所有门禁不变。

`wall_seconds` 用于本地计算的共享截止时间并预留收尾余量；真实模型 RPC 的时限仍由宿主管理。每个 start 只执行一轮，不在容器内另开十轮循环。

## 5. 预测

SDK 从 stdin 读取 `{task, inputs}`，对每行立即写出并刷新；不读取请求文件，也不等待 EOF。
检查点路径采用 `CONTEST_ARTIFACT_PATH` 并核对其位于选中产物根目录内。
优先加载该产物自己的 `baselines/`；只有没有选手元数据的官方初始产物可退回镜像内对应基线代码。

分类结果必须符合 SDK 校验：唯一非空标签、有限的 0–1 分数、唯一最高分。
回归结果为有限非负数。任何错误均明确失败，不补预测值。

## 6. 离线复现

在仓库根目录的 Python 3.12 虚拟环境安装：

```bash
uv pip install --python .venv/bin/python -r requirements.txt
python -m unittest discover -s tests -v
python scripts/sdk_smoke.py --task A --rounds 2
```

Windows 虚拟环境路径改为 `.venv/Scripts/python.exe`；建议使用 `-X utf8`。
官方 SDK 测试的可复现入口见 `scripts/test_sdk_offline.py`，不会运行 `tests/test_live.py`。

完整公开数据的受限容器测试（在 WSL 中）：

```bash
docker build --platform linux/amd64 -t aiplus-harness:sdk-v2 .
python scripts/sdk_smoke.py --task A --rounds 2 --full-data --image aiplus-harness:sdk-v2
python scripts/sdk_smoke.py --task B --rounds 2 --full-data --image aiplus-harness:sdk-v2
python scripts/sdk_smoke.py --task C --rounds 2 --full-data --image aiplus-harness:sdk-v2
```

容器使用只读根目录、无网络、4 核 8 GB、UID 65534，公开数据/父产物/状态/预测产物只读挂载；`/tmp` 为 noexec。离线宿主检查真实训练步数增加和父摘要一致，并在 stdin 保持打开时验证逐行预测。
输出位于新建的 `.tmp-tests/sdk-*/report.json`，不会覆盖旧结果。

## 7. 提交与未验证边界

本地通过不代表真实宿主通过，也不代表隐藏测试提升。
新镜像先保存为 `dist/harness-sdk-v2.tar`，保留旧 `dist/harness.tar`。
上传、新建平台 v2、真实模型调用、试运行、正式评测、邮件和在线表均需队长确认后再执行。

平台试运行应重点核对真实 `current_validation` 与候选摘要结构、模型回执、父产物血缘、跨轮原生状态、最终确认和报告生成。
