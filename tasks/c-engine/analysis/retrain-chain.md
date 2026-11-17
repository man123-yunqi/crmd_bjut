## 三轮续训与候选拒绝链（2026-11-17，issue #3）

- 起点：密封父检查点（seed 42）RMSE 52.8686
- 门禁：真实 `harness.gates.compare`，rmse/lower/min_delta 0.01/max_group_delta 0.05/max_train_seconds 900；分组同 `harness/_worker.py`（target 三分位）
- SDK 语义：retrain 基准 lr=0.001；`retrain_lower_lr` = 0.001 × 0.5 = 0.0005

| 轮次 | 父检查点 | 父 SHA-256 | 动作 | 实际 lr | epochs | 累计 epoch | RMSE | 相对父改善 | 门禁 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| r1 | 竞赛训练包/cpu-c-guide-20261110-v1/checkpoint.npz | `abe506d33053` | retrain | 0.001 | 100 | 115 | 51.0736 | +3.40% | accept |
| r2 | tasks/c-engine/analysis/retrain-chain/r1.npz | `647f815e2fd7` | retrain_lower_lr | 0.0005 | 100 | 215 | 50.7599 | +0.61% | reject |
| r3 | tasks/c-engine/analysis/retrain-chain/r1.npz | `647f815e2fd7` | retrain | 0.001 | 100 | 215 | 51.0044 | +0.14% | reject |

- 第三轮父 SHA 与第一轮候选 SHA 一致：是
- 拒绝发生在第二轮：候选相对父模型改善不足 `min_delta=1%`；随后第三轮仍从**实际选中的**父模型续训。
- 候选检查点仅在本机生成，脚本默认结束即删除（不入库、不打包权重）；`--keep-checkpoints` 可保留。
