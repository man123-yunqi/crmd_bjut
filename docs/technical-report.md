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
2. 最差分组退化不超过阈值；support <20 的分组不参与判断。
3. 训练时长不超过预算。
4. 性能下滑超过 10% 且存在上一检查点时强制回滚。
5. A 的 pair-head 启用守卫：训练批次乙醇/乙醛各 ≥20 条、
   乙醛 support ≥20、乙醛 recall <0.9；不满足时自动去掉 `--pair-head`。

[贴一条完整的决策记录：漂移证据 → 动作 → 前后指标 → 接受/拒绝/回滚。]

## 5. 三个任务的结果

### A 气体识别

- 基线：Macro-F1 0.7140，Accuracy 0.8786
- pair-head 公开验证：Macro-F1 **0.928085**，Accuracy 0.964630，
  乙醛 F1 0.9686（108/109 条）
- Harness 候选：首次 accept 0.9188；降低学习率后 accept 0.9239；
  演示了一条 rollback 记录
- 稳健性：训练批次内五折验证中，pair-head 没有改变任何一折的分类结果；
  ±5% 输入扰动下 Macro-F1 在 0.9276–0.9288
- 最差类别：Toluene 验证集仅 5 条，门禁忽略 support <20 的分组
- 判定规则：训练批次乙醇/乙醛各 ≥20 条、乙醛 support ≥20、
  乙醛 recall <0.9 时才启用 pair-head

### B 轴承 RUL

- 基线：RMSE 681.16，MAE 563.11
- 集成配置（方案 1）：hidden=96、log1p 目标、weight_decay=0.001、
  lr=0.001、120 epoch；**不使用非对称损失**
- 第一轮（官方检查点）：RMSE **648.03**，MAE **510.54**
- 第二轮续训：RMSE **608.66**，MAE **475.65**
- 高估占比：32% → 17%；选择方案 1 的原因是 RMSE 优先，
  加入 asym=2 会把 RMSE 抬到约 640，只换回 1.2 个百分点的高估率
- 已知局限：单 seed、公开验证集选择，存在选择偏差；隐藏测试未知

### C 发动机 RUL

- 基线：RMSE 52.8686，MAE 38.8998
- 主推配置：lr=0.001，再训 100 epoch
  - 单 seed：RMSE **51.0736**，MAE **36.6851**，NASA 165,117
  - 3 seed：RMSE **51.3905 ± 0.5981**，NASA 186,023 ± 36,998
  - 最差 seed 52.0803，仍优于基线
- 备选：60 epoch + batch=64，RMSE 51.4978 ± 0.7049，
  NASA 方差过大，不作为上线依据
- 高 RUL 区间：FD004 长寿命发动机主导 NASA 分数，模型预测仍偏保守

### 5.4 不确定性与选择偏差

- A：公开 batch 2 的增益可能依赖这次特定漂移方向；同批次五折实验
  无法证明普遍提升。报告同时给出 0.9188–0.9281 的区间，不把单点
  0.9281 当成隐藏测试预期。
- C：3 个种子 RMSE 标准差约 0.6，约为提升幅度（1.48 循环）的 40%；
  报告使用均值 ± 标准差，不宣称每次都能达到 51.07。
- B：两轮续训到 608.66，但只用了单 seed，且方案选择看过公开验证集；
  报告给出两轮结果和选择理由，不把 608.66 当成隐藏测试预期。
- 隐藏测试与私有评测包表现未知，本地公开验证结果不作为正式成绩。

## 6. 实验记录与复现

- 代码：https://github.com/man123-yunqi/crmd_bjut ，提交见压缩包版本
- 镜像：`docker save` 归档，digest 以平台上传后记录为准
- SwanLab 项目：`industrial-self-evolution`，工作区 `crmd_bjut`
- 公开记录：
  - A：https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/vlfechku
  - B：https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/j8hslv35
  - C：https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/uzrlhxse
- 复现命令：

```bash
bash scripts/setup_member_task.sh a-gas
python -m harness.cli init --config configs/harness-a.member.json
python -m harness.cli run  --config configs/harness-a.member.json --batch <批次目录>
```

## 7. 资源效率与稳定性

- 4 核 8 GB、无 GPU、无外网下完成完整闭环。
- 镜像 278 MB，`docker save` 归档 62 MiB，不含数据与权重。
- A 在 4 核 8 GB 容器内完成一次闭环约 6 秒；B 约 14 秒；C 约 70 秒。
- C 本地 4 核训练 100 epoch 约 25–28 秒，容器含启动/评估约 70 秒。
- 27B 诊断约 1.7 秒/次；4B 在拥塞时可达数百秒，因此默认 27B。
- token 使用：单次诊断约数百 token，按需启用，失败自动回退规则。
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
