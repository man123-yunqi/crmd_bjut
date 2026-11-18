# Harness 使用说明

> 本文描述原本地 CLI 闭环。正式平台已接入官方 SDK，见
> [`sdk-integration.md`](sdk-integration.md)。平台模式每轮需要真实模型调用回执，
> 不允许完全无调用地报告成功；原本地 CLI 的纯规则模式只用于离线开发。

本目录实现赛题要求的“无人干预闭环”：漂移检测 → 原因诊断 → 实验优化 →
效果评估 → 上线/回滚。默认**不依赖任何 LLM**也能跑完；PyTRiO 只用于
诊断和建议，且不能绕过动作白名单与评价门禁。

## 1. 目录结构

```
harness/
├── config.py     # 配置加载、路径解析、.env 读取
├── dataset.py    # 读取公开 JSONL，展开输入特征
├── drift.py      # PSI / 近似 KS / 标签与目标漂移（纯 NumPy）
├── actions.py    # 动作白名单与参数构造
├── gates.py      # 主指标、最差分组、训练时长门禁
├── llm.py        # PyTRiO OpenAI 兼容客户端 + 规则兜底
├── baseline.py   # 调用官方 baselines.train / predict 的子进程桥
├── _worker.py    # 用官方 checkpoint 计算指标与分组指标
├── state.py      # 状态持久化与 decisions.jsonl
├── recorder.py   # 可选 SwanLab 记录（默认关闭）
├── loop.py       # 五步闭环状态机
└── cli.py        # 命令行入口
```

## 2. 快速开始（A 包）

```bash
cd ~/work/aiplus   # 或仓库所在目录
source ~/.venvs/aiplus/bin/activate

# 1. 初始化：从 batch 1 建立漂移参考，评估官方基线
python -m harness.cli init --config configs/harness-a.example.json

# 2. 跑一个批次（规则诊断）
python -m harness.cli run --config configs/harness-a.example.json \
  --batch 竞赛训练包/cpu-a-guide-20261110-v1/public

# 3. 打开 LLM 诊断（需要 .env 里的 PYTRIO_API_KEY）
python -m harness.cli run --config configs/harness-a.example.json \
  --batch 竞赛训练包/cpu-a-guide-20261110-v1/public --llm

# 4. 查看状态
python -m harness.cli status --config configs/harness-a.example.json
```

B/C 使用对应的 `configs/harness-b.example.json` 与 `configs/harness-c.example.json`，
`gates.metric` 为 `rmse`、`direction` 为 `lower`。

## 2.1 本地批次模拟器

把一份公开 JSONL 按时间/分组切成多个批次，每批自动分 train/validation，
用于在没有平台批次数据时演练多轮闭环：

```bash
# A：按时间顺序切分（A 没有天然分组键）
python -m harness.cli make-batches \
  --source 竞赛训练包/cpu-a-guide-20261110-v1/public/validation.jsonl \
  --out .tmp-tests/batches-a --batches 3

# B：整根轴承隔离
python -m harness.cli make-batches \
  --source 竞赛训练包/cpu-b-rul-20261110-v1/public/train.jsonl \
  --out .tmp-tests/batches-b --batches 3 \
  --group-by meta.bearing --order-by meta.snapshot

# C：整台发动机隔离（多字段用逗号）
python -m harness.cli make-batches \
  --source 竞赛训练包/cpu-c-guide-20261110-v1/public/train.jsonl \
  --out .tmp-tests/batches-c --batches 3 \
  --group-by meta.source_subset,meta.unit --order-by meta.cycle

# 依次跑完所有批次，状态自动延续
python -m harness.cli run-all \
  --config configs/harness-c.example.json --batches .tmp-tests/batches-c
```

模拟器保证同一轴承/发动机不会同时出现在 train 和 validation；
如果分组数不足以切出目标批次数，会自动减少批次并写进 `manifest.json`。

`--force-action` 仅用于演示或人工介入，取值必须在白名单内：

```
keep | retrain | retrain_lower_lr | retrain_more_epochs | rollback
```

## 3. 配置

`configs/harness-a.example.json` 是 A 包模板，字段说明：

| 字段 | 含义 |
| --- | --- |
| `package_root` | 训练包根目录（相对仓库根目录） |
| `baseline_checkpoint` | 初始检查点，相对 `package_root` |
| `workdir` | 状态、运行目录、决策日志 |
| `data` | 参考训练集与验证集 |
| `extra_train_args` | 额外传给 `baselines.train` 的参数（B 需要 provenance） |
| `drift` | PSI/KS/标签漂移阈值、回滚阈值 |
| `gates` | 主指标、方向、最小提升、最差分组、训练时长 |
| `actions` | 各动作的训练轮数与学习率系数 |
| `llm` | PyTRiO 模型、超时、重试、是否关闭思考 |
| `swanlab` | 可选云端记录，默认关闭 |

B/C 包复制模板后替换：

- `profile` / `task` / `package_root`
- `gates.metric` 改为 `rmse`，`direction` 改为 `lower`
- B 需要 `extra_train_args: ["--label-provenance", "public/labels-provenance.json"]`，
  该文件公开包未附带，需要团队按官方要求补一份 `status` + `method` 的声明。

## 4. 状态与决策记录

- `workdir/<name>/state.json`：当前检查点、上一个检查点、参考统计、历史。
- `workdir/<name>/decisions.jsonl`：每条决策一行，包含漂移证据、诊断、
  动作、候选模型指标、门禁结果和最终决策。
- `workdir/<name>/runs/cycleXX-<action>/`：每轮训练产物
  （`checkpoint.npz`、`training.json`、`history.jsonl`）。

决策记录可直接作为评分证据；每条都包含“读了什么历史、检测到什么漂移、
为什么选这个动作、结果如何、接受/拒绝/回滚的依据”。

## 5. 模型调用

- 端点：`https://pytrio.com/api/openai/v1`（OpenAI 兼容）
- 模型：`Qwen/Qwen3.8-27B`（默认）、`Qwen/Qwen3.5-4B`
- **默认关闭思考**：请求体传 `enable_thinking: false`，否则
  `message.content` 可能为空且 token 消耗大幅增加。
- 实测延迟（同一提示）：27B 约 1.7 秒，4B 约 288 秒（4B 队列拥塞时）。
  因此默认用 27B，4B 作为成本对比选项。
- LLM 超时、限流、返回非法 JSON 时自动回退到规则诊断，闭环不中断。

## 6. 门禁逻辑

候选模型必须同时满足：

1. 主指标达到最小提升（A 为 Macro-F1 +0.005；B/C 为 RMSE 相对改善 1%）。
2. 最差分组不退化超过 `max_group_delta`（A 默认 0.03，防止牺牲少数类）。
   support < `min_group_support`（默认 20）的分组不参与最差分组判断。
3. 训练时长不超过 `max_train_seconds`。

A 的 pair-head 还要通过启用守卫：训练批次乙醇/乙醛各 ≥20 条、
乙醛 support ≥20、乙醛 recall <0.9。不满足时自动去掉 `--pair-head`，
决策记录里的 `pair_head` 字段会写明原因。

另外有一条确定性安全规则：性能下滑超过 `metric_drop_threshold`（默认 10%）
且存在上一个检查点时，强制回滚，不受 LLM 建议影响。

## 7. A 包实测记录（2026-11-14）

| 场景 | 动作 | 结果 |
| --- | --- | --- |
| 初次运行 | retrain 3 epoch | 拒绝：Macro-F1 +0.0047 < +0.005 |
| 保守重试 | retrain 6 epoch | 拒绝：+0.0042 |
| 低学习率 | lr×0.5 | 拒绝：+0.0037 |
| 演示阈值 0.003 | retrain 3 epoch | **接受**：0.7140 → 0.7187 |
| 接受后 | rollback | **回滚**成功，active 回到 baseline |
| LLM 诊断 | 27B | 3.1 秒返回合法 JSON，动作 keep |

前三条说明门禁在拒绝噪声级提升；最后两条证明状态机和回滚可用。

B/C 初始化指标与官方基线一致：

| 任务 | 基线指标 | 模拟 3 批结果 |
| --- | --- | --- |
| B 轴承 RUL | RMSE 681.16 / MAE 563.11 | 3 轮漂移检测成功，候选均被拒绝 |
| C 发动机 RUL | RMSE 52.87 / MAE 38.90 | 3 轮漂移检测成功，候选均被拒绝 |

单元测试共 13 项，覆盖漂移、门禁、动作白名单、状态读写、批次隔离。

## 7.1 多批次语义

- 状态文件跨批次保留，`previous`、`active` 和历史决策不会重置
- 性能下滑改为在**固定参考验证集**上比较，避免拿上一批指标和当前批硬比
- 如果参考验证集不可用，`worsening` 记 0，由候选门禁负责拦截退化
- 本地模拟：A/B/C 各 3 批，状态连续，决策出现 accept / reject
- A 的批次在模拟时按类别分层，避免单类别批次导致无效指标

## 8. 尚未完成（下一步）

- 动作白名单里的“类别重加权”“输出层微调”需要修改官方训练代码，
  由 A 负责人实现后在 `baseline.train` 中接入。
- `predict` 桥已实现，但还没有 CLI 子命令。
- SwanLab 钩子默认关闭，需在 `config.swanlab.enabled` 打开并登录。
- 容器化、4 核 8 GB 无网自测、`docker save` 归档尚未开始。
- B 的 `configs/labels-provenance.b.json` 目前是 `draft`，需 B 负责人确认
  后与主办方对齐。

## 9. 合规

- 不读取隐藏测试数据，只使用显式传入的公开 train/validation。
- 不使用 Embedding、不调用 PyTRiO 之外的任何外部 API。
- 模型权重、数据、API Key 不进入镜像；由环境变量注入。
- 所有实验记录可追溯到 checkpoint、批次文件和决策日志。
