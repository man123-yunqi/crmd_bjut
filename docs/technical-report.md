# 智训引擎技术报告（草稿）

队伍：{{TEAM}}　队长：{{CAPTAIN}}　日期：{{DATE}}

> 目标篇幅 ≤ 10 页。方括号内为待补内容，提交前全部替换。

## 摘要

本方案交付一套面向工业模型漂移的自进化 Harness：在无人干预下完成漂移检测、
原因诊断、实验优化、效果评估与上线/回滚。Harness 管理的 A/B/C 三个 CPU
工业模型分别覆盖气体识别、轴承剩余寿命和发动机剩余寿命任务。系统在 4 核
8 GB、无 GPU、无外网的评测约束下运行，只调用平台允许的 PyTRiO 千问模型，
并以 SwanLab 记录完整实验链路。

[一句话结果：三个任务相对基线的提升、闭环次数、资源消耗。]

## 1. 赛题理解

- 评测对象是续训后的工业模型，Harness 负责“决定怎么训、是否上线”。
- 漂移来源：传感器老化、设备磨损、工况/供应商变化、标签分布变化。
- 必须可复查：每次决策要有历史、证据、动作、结果和结论。
- 硬约束：Linux、4 核 8 GB、无 GPU、禁外网、只允许 PyTRiO 模型、
  镜像 ≤ 2 GB 且不含权重。

## 2. 系统架构

```
批次数据 → 漂移检测 → 原因诊断 → 动作选择 → 训练实验 → 效果评估 → 上线/回滚
                ↑                         ↓
           历史状态 / 决策日志       SwanLab / 本地 JSONL
```

模块：

| 模块 | 职责 |
| --- | --- |
| `harness/drift.py` | PSI、近似 KS、标签/目标漂移 |
| `harness/llm.py` | PyTRiO 诊断 + 规则兜底 |
| `harness/actions.py` | 动作白名单与参数 |
| `harness/gates.py` | 主指标、最差分组、资源门禁 |
| `harness/loop.py` | 五步闭环状态机 |
| `harness/state.py` | 状态持久化与决策日志 |
| `tasks/<task>/adapter.py` | train / predict / evaluate / rollback |

## 3. 漂移检测与诊断

- 数值特征：PSI（参考分位数分箱）+ 近似 KS。
- 分类任务：标签分布 TV 距离；回归任务：目标均值偏移与 KS。
- 诊断优先调用 PyTRiO 千问 3.8-27B，返回 JSON 经 schema 校验；
  超时/非法输出/额度不足时自动回退规则诊断。
- LLM 只给建议，动作必须落在白名单内，不能直接执行文件操作。

[贴上 A 批次 1→2 的 PSI/KS 结果和最显著的特征。]

## 4. 实验与决策机制

动作白名单：

- `keep`：保持当前模型
- `retrain`：按原学习率继续训练
- `retrain_lower_lr`：降低学习率重训
- `retrain_more_epochs`：增加训练轮数
- `rollback`：回到上一检查点

门禁：

1. 主指标达到最小提升（A：Macro-F1 +0.005；B/C：RMSE 相对改善 1%）。
2. 最差分组退化不超过阈值。
3. 训练时长不超过预算。
4. 性能下滑超过 10% 且存在上一检查点时强制回滚。

[贴一条完整的决策记录：漂移证据 → 动作 → 前后指标 → 接受/拒绝/回滚。]

## 5. 三个任务的结果

### A 气体识别

- 基线：Macro-F1 0.7140，Accuracy 0.8786
- 改进：[实验名] → Macro-F1 [ ]
- 最差类别：Acetaldehyde / Toluene

### B 轴承 RUL

- 基线：RMSE 681.16，MAE 563.11
- 改进：[实验名] → RMSE [ ]
- 高 RUL 区间误差：[ ]

### C 发动机 RUL

- 基线：RMSE 52.87，MAE 38.90
- 改进：[实验名] → RMSE [ ]，NASA 分数 [ ]
- 高 RUL 区间误差：[ ]

## 6. 实验记录与复现

- 代码：{{REPO}}，提交 `{{COMMIT}}`
- 镜像：`docker save` 归档，digest `{{DIGEST}}`
- SwanLab 项目：`industrial-self-evolution`，工作区 `crmd_bjut`
- 公开记录：[A 链接] [B 链接] [C 链接]
- 复现命令：

```bash
bash scripts/setup_member_task.sh a-gas
python -m harness.cli init --config configs/harness-a.member.json
python -m harness.cli run  --config configs/harness-a.member.json --batch <批次目录>
```

## 7. 资源效率与稳定性

- 4 核 8 GB、无 GPU、无外网下完成完整闭环。
- 镜像 278 MB，`docker save` 归档 62 MiB，不含数据与权重。
- 27B 诊断约 1.7 秒/次；4B 在拥塞时可达数百秒，因此默认 27B。
- token 使用：[统计每次决策的 token 与总成本]
- 失败恢复：LLM 超时降级、训练失败保留原模型、门禁拒绝回滚。

## 8. 合规与安全

- 只调用 PyTRiO 提供的千问 3.8-27B / 3.5-4B。
- 不使用 Embedding 模型，不访问其他外部 API。
- 镜像不含权重、数据、API Key；密钥由运行时注入。
- 不读取隐藏测试标签，训练/验证按轴承、发动机、批次隔离。
- 开源组件与第三方素材：[逐项说明]。

## 9. 局限与改进

- 少数类（Acetaldehyde）仍是 A 的主要短板。
- B/C 高 RUL 区间误差偏大。
- 本地模拟批次不能替代隐藏测试。
- 后续可加入类别重加权、分区间损失、在线校准。

## 附录

- A：决策记录 `decisions-a.json`
- B：决策记录 `decisions-b.json`
- C：决策记录 `decisions-c.json`
- 运行说明见 `docs/integration-guide.md`
