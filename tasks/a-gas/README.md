# A：气体传感器漂移下的六类气体识别

负责人：成员 2 ｜ 分支：`feat/a-gas`

## 任务

- 输入：`inputs.features`，128 维数值特征
- 输出：6 类气体（Ethanol、Ethylene、Ammonia、Acetaldehyde、Acetone、Toluene）
- 主指标：Macro-F1；辅助：Accuracy、混淆矩阵
- 官方基线：Macro-F1 **0.7140**，Accuracy **0.8786**

## 数据

- 训练：`竞赛训练包/cpu-a-guide-20261110-v1/public/train.jsonl`（445 条，批次 1）
- 验证：`public/validation.jsonl`（1244 条，批次 2）
- 这是显式漂移场景：训练和验证来自不同批次，不能随机混合

## 初始化本目录

```bash
cp -r 竞赛训练包/cpu-a-guide-20261110-v1/baselines tasks/a-gas/baselines
```

## 已知难点

- 基线下 Acetaldehyde 的 F1 为 **0**（模型从不预测该类），是 Macro-F1 的最大短板
- Toluene 在验证集只有 5 条，不能只追求 Accuracy
- 批次 1 → 批次 2 存在输入漂移，需要先做 PSI/KS 分析再决定动作

## 实验记录

| 日期 | 实验 | 改动 | Macro-F1 | 结论 |
| --- | --- | --- | --- | --- |
|  |  |  |  |  |
