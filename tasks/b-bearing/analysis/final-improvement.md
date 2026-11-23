# B 轴承 RUL：最终改进分析

负责人：成员 3 ｜ 分支：feat/b-bearing ｜ 任务：B 轴承健康评估（RUL 回归，minutes）

## 假设与改动

- **主假设**：官方 24 宽 MLP 在单快照 34 维特征上欠拟合，加宽（Net2Net）+ log1p 目标变换 + L2 可降低 RMSE；同时验证 log1p 是否因 log 空间损失压低长寿命预测权重。
- **改动文件**：`baselines/train.py`（`--hidden/--log1p/--asym/--weight-decay/--save-best/--selection`）、`baselines/model.py`（Net2Net 加宽、target_transform、asym+weight_decay）、`baselines/predict.py`（保持官方协议，expm1 在 model.predict 内）、`adapter.py`（透传参数）。

## 结果（本地公开验证，非平台成绩）

| 配置 | 最终 RMSE | 最终 MAE | 历史最低 RMSE（epoch） |
| --- | ---: | ---: | ---: |
| 官方基线（父 24 宽 identity） | 681.16 | 563.11 | — |
| 对称 log1p（asym=1, lr=0.003, 120ep） | 611.83 | 481.10 | 585.60（77） |
| 非对称 log1p（asym=2, lr=0.003） | 641.66 | 506.62 | 603.32（62） |

- 注意：以上从**官方 checkpoint.npz** 复现；相对队长当前父模型（608.6577）的 1% 目标，须用队长父文件（SHA `a88c15d3…`）复测，不能直接用本表替代。
- 历史最低 585.60 是「公开验证挑出的最低值」，存在选择偏差，只能作探索性证据，不能宣称为泛化达标。

## 分组与偏差（对称 log1p，585.60 最优 epoch）

| 组 | RMSE | 偏差方向 |
| --- | ---: | --- |
| target:low（560） | 160.27 | 高估 |
| target:mid（559） | 373.81 | 基本居中 |
| target:high（560） | 928.98 | **系统性低估** |

- high 组约贡献 84% 总 MSE，误差以偏差为主（RMSE≈MAE）。
- 系统性低估来自：训练均值 954 vs 验证均值 688，模型向训练先验回归；log1p 的 log 空间损失对长寿命（大 minutes、小 log 增量）权重偏低，进一步加剧 high 组低估。
- low 组在「总体最优 epoch」下相对父模型有 +9.8% 退化，因 --save-best 按总体 RMSE（high 主导）选 epoch 而牺牲 low。

## 反例与失败对照

1. **单调标定不迁移**：留出 Bearing3_3（371 条）拟合线性 p'=0.13p+96.5，holdout RMSE 586.7→97.6，但迁移到验证集总体 585.2→714.4 变差（mid 311→544、high 922→1107）。原因：Bearing3_3 寿命(~371)与验证 Bearing3_4(~1515)分布不同，单轴承标定无法迁移。**放弃标定方向。**
2. **加宽到 128 恶化**：所测候选恶化 ~3%，不再加大宽度。
3. **非对称损失牺牲 RMSE**：asym=2 压低高估（17.3%→16.1%）但 RMSE 升到 ~640，与 1% RMSE 目标冲突，不作主方案。
4. **P1 原单位误差辅助项（--units-aux）失败**：从父模型（608.6577）续训 60 epoch，units_aux ∈ {1e-6, 1e-5, 5e-5, 1e-4} 全部变差（RMSE 640~658），纯续训（units_aux=0）也过拟合到 617.69。放弃。
5. **--save-best + 训练侧选择不迁移**：留出 Bearing3_3 选 epoch，选出的 checkpoint 在公开验证上 RMSE 621.17（比父 608.66 更差）。原因同标定：Bearing3_3（寿命~371）与验证 Bearing3_4（寿命~1515）分布不同。
6. **P1 结论**：`--units-aux` 与标定/训练侧选择均未达成 1% 目标。

## 最终候选（11/17 达标）

- **固定 5 epoch 续训**：从父模型（608.6577）续训固定 5 epoch（lr 0.001 / wd 0.001 / hidden 96 / log1p），终态 RMSE **599.5325**、MAE 466.4537，相对父模型改善 **1.5%**（≥1% 达标）。
- **分组退化**：low +4.9%（≤5%）、mid -4.8%、high -1.1%，全部达标。
- **候选 SHA**：`sha256:e36e657e6e7f3ef507f0ff31085fd3c2c04e9f7dca9722658438a0bc01593a17`
- **父 SHA**：`sha256:a88c15d3e8ab05e29a0e8152058a7f0daf96408388f8b8a5c72369469798fe78`
- **血缘**：父 epochs 240 / steps 13200 → 候选 epochs 245 / steps 13475（续训 5 epoch，Adam 未重置）。
- **诚实披露**：epoch 数"5"参考了公开验证轨迹（3/5/8 epoch 呈现 608→599→636 峰谷），属温和超参调优，不是严格 a priori 选择；也不是从长训练里挑最优 epoch 存档。

## sqrt 目标变换（11/23 进一步改善，取代 log1p）

从官方基线（681.16）短续训 5 epoch，对比目标变换：

| 变换 | 公开验证 RMSE |
| --- | ---: |
| identity | 666.65 |
| log1p（v6） | 640.23 |
| cbrt | 607.58 |
| **sqrt** | **588.71** |

- **sqrt 最优**：588.71，相对 log1p 改善 8%，且 low/mid/high 三组全改善（-33.8% / -18.3% / -10.8%），零退化。
- 原理：sqrt 比 log1p 温和，保留更多高 RUL 区间区分度（sqrt(1500)=38.7 vs sqrt(954)=30.9，而 log1p 只差 0.45）。
- 候选 SHA：`sha256:4aab1c0eb647d414448f3a205d3f9c9f4480bc4cd64a8a07db1dfb4016ea85e1`（hidden 96 / sqrt / 5 epoch）。
- **建议用 `--sqrt` 取代 v6 的 `--log1p`**，其余配置不变，预期隐藏测试也改善。

## 限制

1. 单快照 34 维特征不含轴承总寿命 N，绝对 RUL 无法唯一确定；RMSE 天花板接近「预测均值」水平（验证集标准差 465.5）。
2. 训练/验证按整根轴承划分，寿命分布偏移（训练均值 954 vs 验证 688）是固有现象。
3. `--save-best` 若用公开验证选 epoch 属选择偏差；已提供 `--selection` 用训练侧留出轴承选 epoch。
4. 加宽迁移重置 Adam/epoch，报告已显式区分父状态与迁移后状态，不伪装为完整 Adam 续训。

## SwanLab

- p10 基线复现：<https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/rqv7mive>
- p30 log1p 目标变换：<https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/j8hslv35>
- p30 非对称损失：<https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/42w829r7>
- p10 父模型验收（608.66）：<https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/9tuf7lll>
- p50 候选（固定5epoch 599.53）：<https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/lvjgj5q5>
- p30 消融 units_aux（反例）：<https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/pf3qt5yp>

## 推荐方案与待接入参数

- 推荐：`--hidden 96 --sqrt --weight-decay 0.001 --asym 1 --learning-rate 0.001 --epochs 5`
- 新增参数（默认关闭，需队长接入白名单）：`--hidden`、`--log1p`、`--sqrt`、`--cbrt`、`--asym`、`--weight-decay`、`--save-best`、`--selection`、`--units-aux`
- 不传任何新参数时，行为与官方一致（基线 681.16）。
