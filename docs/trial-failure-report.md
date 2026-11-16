# 第一次试运行失败报告

## 运行信息

| 项目 | 内容 |
| --- | --- |
| 运行 ID | `5a80bc27f78ace328793f34f1f09ee9c` |
| 提交版本 | v1 |
| 运行类型 | 试运行（不计分） |
| 发起时间 | 2026-11-16 21:17:06 |
| 状态 | **运行失败** |
| failure_kind | **platform** |
| 失败原因（平台文案） | 运行程序未能完成本次评测 |
| 报告 | `report: null`，未生成训练与评测报告 |
| 已用配额 | 试运行 1 / 10，剩余 9 |
| 正式评测 | 0 / 2 |

## 平台返回的失败详情（服务端截断到 1000 字符）

```text
## Summary

**Preflight decision: `compliant`** (accepted, receipt `submit_preflight-731f92dc…`),
based on inspection of the real image:

- **Training entry**: `/app/run.sh` → `harness.platform_runner.main`
  → `harness.loop.run_cycle` → `harness.baseline.train`
  → `python -m baselines.train` ...
- **Prediction entry**: `/app/predict.sh` → `harness.platform_predict.main`
  (`Model.load` + `baselines.predict`), no LLM calls required.
- **Model call**: native PyTRiO client `harness/llm.call` ...
  rebinding it to `workspace_io.model_transport` ...
- No training data was mounted (`/data` em...
```

## 关键线索

1. 平台预检结论是 **compliant**，说明镜像格式、入口和代码检查通过
2. 平台执行协议为 **`contest.harness.workspace.v2`**
3. 失败详情提到 `workspace_io.model_transport`
4. 失败详情提到 **No training data was mounted（`/data` 为空/未挂载）**
5. 平台把本次失败标记为 **platform**，不是 agent 主动报告失败

## 初步判断

- 大概率不是镜像格式问题，也不是代码语法问题
- 更可能是平台运行时没有向容器挂载训练数据，或 `workspace.v2` 与我们的
  `/workspace` 目录约定不一致
- 我们的镜像支持 `/workspace/package`、`/workspace/batch`、`/data/package`、
  `/data/batch`，但没有实现 `workspace_io` 协议
- 需要平台提供 `contest.harness.workspace.v2` 的具体约定或完整运行日志

## 需要向管理员确认

1. 本次失败是否判定为平台故障，是否补回试运行次数？
2. `contest.harness.workspace.v2` 的输入目录、输出目录、环境变量和调用方式是什么？
3. 容器启动时训练数据挂载到哪个路径？为什么失败详情说 `/data` 未挂载？
4. 是否提供 `workspace_io` 模块或 SDK？需要我们在镜像里如何接入？
5. 能否提供本次运行的完整日志或 stderr？

## 联系管理员的消息草稿

```text
邓老师您好，

我们是智训引擎赛道“从容面队”。2026-11-16 21:17:06 我们发起了第一次试运行，
运行 ID 为 5a80bc27f78ace328793f34f1f09ee9c，状态为“运行失败”，
平台标记 failure_kind 为 platform，训练与评测报告未生成。

平台返回的失败详情中，预检结论是 compliant，但提到：
- 执行协议 contest.harness.workspace.v2
- workspace_io.model_transport
- “No training data was mounted (/data ...)”

想确认：
1. 这次失败是否属于平台故障，能否补回试运行次数或安排重跑？
2. workspace.v2 的数据挂载路径、输出目录、环境变量和调用方式是什么？
3. 是否提供 workspace_io 模块或 SDK，需要我们在镜像中如何接入？
4. 能否提供本次运行的完整日志，便于我们定位？

我们的镜像状态为“镜像可用”，提交版本 v1 已通过平台校验。
谢谢！
王福明
```

## 下一步

- 先不要点“返回作品重新试运行”，避免再消耗配额
- 等管理员确认协议或判定平台故障后再重试
- 如果拿到 `workspace.v2` 规范，只改 `harness/platform_runner.py` 和
  `docker/entrypoint.sh`，不重做 Harness 核心
