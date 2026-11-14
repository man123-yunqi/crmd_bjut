# B：滚动轴承剩余寿命预测

负责人：成员 3 ｜ 分支：`feat/b-bearing`

## 任务

- 输入：`inputs.features.horizontal` 和 `inputs.features.vertical`，共 34 维
- 输出：剩余寿命，单位**分钟**，非负
- 主指标：RMSE；辅助：MAE，越低越好
- 官方基线：RMSE **681.16** 分钟，MAE **563.11** 分钟

## 数据

- 训练：`竞赛训练包/cpu-b-rul-20261110-v1/public/train.jsonl`（7032 条，9 根轴承）
- 验证：`public/validation.jsonl`（另外 3 根轴承）
- 必须按**整根轴承**隔离，禁止把同一轴承随机拆到训练和验证

## 初始化本目录

```bash
cp -r 竞赛训练包/cpu-b-rul-20261110-v1/baselines tasks/b-bearing/baselines
```

## B 特有要求

训练时必须提供标签来源声明：

```
configs/labels-provenance.b.json
```

当前状态是 `draft`，方法说明见文件内容；正式提交前与主办方确认后
再决定是否改为 `approved`。

## 已知难点

- 基线下高 RUL 区间 RMSE 约 **1035**，误差主要来自长寿命样本
- 关注欠估/过估方向，高估剩余寿命的代价更大
- 模拟批次时按 `meta.bearing` 分组，不要打乱轴承

## 实验记录

| 日期 | 实验 | 改动 | RMSE | 结论 |
| --- | --- | --- | --- | --- |
|  |  |  |  |  |
