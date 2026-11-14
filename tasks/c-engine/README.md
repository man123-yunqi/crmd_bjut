# C：涡扇发动机剩余寿命预测

负责人：成员 4 ｜ 分支：`feat/c-engine`

## 任务

- 输入：`inputs.settings`（3 项运行设置）+ `inputs.sensors`（21 项传感器）
- 输出：剩余循环数，非负
- 主指标：RMSE；辅助：MAE、NASA 非对称误差分数，越低越好
- 官方基线：RMSE **52.87** 循环，MAE **38.90** 循环

## 数据

- 训练：`竞赛训练包/cpu-c-guide-20261110-v1/public/train.jsonl`（113,089 条）
- 验证：`public/validation.jsonl`（23,049 条）
- 覆盖 FD001–FD004，必须按**整台发动机**隔离
- 预测时只能使用当前及过去的循环，不能使用未来循环

## 初始化本目录

```bash
cp -r 竞赛训练包/cpu-c-guide-20261110-v1/baselines tasks/c-engine/baselines
```

## 已知难点

- 基线下高 RUL 区间 RMSE 约 **72.9**，明显高于低/中区间
- NASA 分数对高估更敏感，调参时要同时看 RMSE 和 NASA 分数
- 模拟批次时按 `meta.source_subset` + `meta.unit` 分组，禁止跨发动机

## 实验记录

| 日期 | 实验 | 改动 | RMSE | NASA 分数 | 结论 |
| --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |
