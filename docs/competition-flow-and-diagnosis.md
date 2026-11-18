# 比赛流程图与 v2 失败排查

核查日期：2026-11-17。本页区分设计、实际证据与尚未确认的事项，不把离线测试当平台成绩。

## 1. 比赛任务到底在做什么

工业模型负责 A 气体分类、B 轴承寿命回归（minutes）、C 发动机寿命回归（cycles）。千问大模型负责基于数据漂移、公开验证结果和历史证据提出策略、选择产物，不是用大模型直接代替工业模型预测。

```text
公开数据 + 成员 A/B/C 训练/预测代码
                 |
                 v
本地真实续训与回归测试 ------> 开发实验上传 SwanLab，提供公开链接
                 |
                 v
打包 Harness 镜像 -> 上传平台 -> 指定模型、凭据、源码及记录链接
                 |
                 v
平台每轮提供 start：任务合同、授权数据、父模型、历史状态
                 |
                 v
校验合同与父 SHA -> 本地评估父模型、分析漂移
                 |
                 v
rnd.model() -> 官方 SDK RPC -> 宿主网关 -> PyTRiO 千问模型
                 |                        （凭据由宿主持有）
                 v
获得真实模型回执与策略 -> 白名单动作 -> 从指定父模型续训候选
                 |
                 v
本地安全门禁 + 宿主公开验证
       | 通过                         | 不通过
       v                              v
候选进入可选列表                  保留父模型
       |                              |
       +-----------> 模型最终选择 <----+
                         |
                         v
保存产物、训练历史与原生状态 -> finish 引用真实调用号 -> 宿主确认
                         |
                         v
下一轮继续 / 恢复允许的历史产物 -> 独立预测评测 -> 最终成绩
```

图中是正常完成路径。模型 RPC/回执失败时应明确失败，不能伪造调用号或 finish；本地候选训练失败可在已有有效回执、预算允许的情况下保留父模型。每轮由宿主启动，镜像内部不自行循环十轮。

## 2. 本次核实结果

| 疑问 | 已核实 | 尚不能声称 |
| --- | --- | --- |
| “训练未完成”是否证明代码有错 | 运行 failed，failure_kind=unknown，详细 report=null；项目回归本次 36/36 通过 | 不能确认是代码故障，也不能排除代码/真实合同不兼容、模型服务、资源或宿主故障 |
| 是否没接 PyTRiO | v2 绑定基础模型 Qwen/Qwen3.8-27B、已二次确认、版本 valid；代码通过 rnd.model() 发出宿主 RPC | 没有本次 call_id/计费证据，不能确认失败前已实际调用 PyTRiO |
| SwanLab 是否上传 | v2 training_url 已填写团队项目；最新云端查询共 25 条；匿名窗口可看项目和 A/B/C 抽查的实验、指标区 | 不能将旧开发记录当作本次 SDK 运行记录，也不能把平台 records_complete=null 当审核通过 |
| 最新 SDK 是否自动写 SwanLab | 不会。SDK 路径明确关闭云端 SwanLab，训练历史随候选及原生状态保存 | 没有本次平台产物/日志，无法补出真实平台训练历史；不能编造成功记录 |

平台模型配置只证明配置与校验状态，不证明完整训练成功或实际消费金额。官方 SDK 说明也明确：describe/校验通过不保证训练成功。

## 3. SwanLab 的实际状态

提交链接：<https://swanlab.cn/@crmd_bjut/industrial-self-evolution>

本次云端查询：25 条，其中 A 成员 16 条（含 1 条 CRASHED）、B 成员 3 条、C 成员 3 条、队长 3 条连通性/冒烟记录。不能把 25 条都称为成功训练，也不能把队长冒烟称为正式 SDK 闭环实验。

未登录上下文抽查：

- A：<https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/vlfechku/chart>，完成，显示 validation/accuracy、validation/macro_f1 等指标区。
- B：<https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/j8hslv35/chart>，完成，显示 train/loss 曲线及验证指标区。
- C：<https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/uzrlhxse/chart>，完成，显示 train/loss 曲线及验证/最终指标区。

这些是已有成员开发实验，不是 2026-11-17 v2 平台运行的十轮记录，也不逐项证明最新 SDK、学习率或候选选择策略全部已有对应云端记录。新版公开 SDK 集成实验仍需单独以真实训练/决策文件对应记录。

正式镜像不携带 SwanLab 凭据、不直连云端；不要为补记录而在无网络容器内启用在线 SwanLab。开发机如需整理真实本地 SDK 验收记录，应清楚标记公开数据、离线宿主替身、无真实模型调用，不能伪装平台结果；云端发布前核对上传范围。平台失败记录先记失败，不补造 epoch 曲线。

## 4. 为什么代码中没有 PyTRiO HTTP 地址

依据 `vendor/contest-harness-sdk-1.0.2/HARNESS_SDK.md:78-88,135-150`：

- 正式调用入口是 `rnd.model()`；真实端点、密钥和计费由宿主持有。
- `receipt.call_id` 是真实宿主回执号；结束轮次必须引用本轮调用。
- 本项目 `harness/sdk_runner.py:112-133` 使用该入口；`303-308` 引用 `rnd.call_ids`。
- 开发机旧 HTTP 客户端与正式 SDK 路径不同，不应为了看见域名而把 Key 放进镜像或绕开宿主。
- 使用赛事允许的基础模型不要求先训练 Sampler；当前版本已选择并确认基础模型。

## 5. PyTRiO 充值后的本地连通验证

2026-11-17 16:48（北京时间），队长明确允许使用已充值 PyTRiO 后，使用开发机现有凭据向 `https://pytrio.com/api/openai/v1/chat/completions` 发出一次最小请求：`Qwen/Qwen3.8-27B`，最多输出 16 tokens，关闭思考，不自动重试。结果 HTTP 200，回复 OK，耗时 0.594 秒；输入 17、输出 2、合计 19 tokens。仅发送连通性测试文本，未发送比赛数据或源码。

该结果证明本地现有凭据和指定模型当前可用，不证明平台保存的是同一凭据、不证明失败时余额充足，也不能据此认定或排除上次运行是余额问题。赛事宿主是否成功调用仍待管理员回执；没有重新发起赛事试运行。证据：`pytrio-connectivity-checks.jsonl`。

## 6. 本次回归及权限边界

本次执行：`python -m unittest discover -s tests -v`，36 项全部通过，8.519 秒，包含真实本地两轮训练和逐行预测；模型服务仍为测试替身，不涉及在线推理费用。

本次尝试重跑官方 SDK 离线套件时，被执行下载代码的权限检查拦截，因此本次未重跑该套件；此前的结果仍见 `sdk-validation.md`，不能将此前结果冒充本次新结果。没有重建镜像、没有重新上传、没有第二次试运行、没有发布或修改任何云端实验。

证据目录：`.tmp-tests/platform/sdk-v2-trial-za9fr4z9/`：

- `submission-and-run-audit.json`：本次 v2 提交与失败报告脱敏结果。
- `swanlab-ledger-current.md`：最新云端实验清单。
- `swanlab-public-inspection.json`：匿名访问团队项目结果。
- `swanlab-public-runs.json`：A/B/C 匿名访问抽查结果。
- `project-regression-after-failure.log`：本次 36 项测试结果。

## 7. 尚需管理员日志才能解决的部分

运行：`9923c25e9bf7fe06aebbdd35552841ca`；提交 v2：`bb5e90130cadd9a5ba370ef7dc1eff94`；创建时间：2026-11-17 12:13:15（北京时间）。

给管理员的请求：

> 该运行 failed，failure_kind=unknown，report=null，平台提示“训练未完成，平台尚未确认执行结果，请联系管理员核查，暂时不要重复运行”。请帮助确认：
>
> 1. 容器是否创建/启动，退出码、OOM/超时信息和完整 stderr/stdout？
> 2. 是否成功写入首个 start 帧，在哪个数据集/第几轮停止？
> 3. 是否收到 history_request/model_request，模型请求是否真正到达 PyTRiO，回执号和计量结果是什么？（无需披露密钥。）
> 4. 是否收到 candidate/state/finish，是否发送 finish_ack，若未确认停在哪一步？
> 5. 能否导出该运行真实候选与训练历史供排查和实验记录整理？
> 6. records_complete/materials_complete 仍为 null，是否仅表示待审核？本次是否计次以及是否可补回？

参赛页面前端使用的报告入口本次仍只返回空报告；单独运行详情路径返回 404，未取得底层日志。不绕过权限访问管理员后台。取得证据后再修复具体兼容问题；若为平台故障，按管理员确认处理，不盲目重跑。

另一个独立待办：当前 SDK 工作区尚未推送到源码仓库，平台源码链接不等于该镜像源码已公开。源码发布需单独审计并由队长确认，不应将此直接认定为本次训练失败原因。
