# SwanLab 实验台账

项目：`crmd_bjut/industrial-self-evolution`　生成时间：2026-11-16 13:24

| 日期 | 成员 | 任务 | 阶段 | 实验名 | 假设 | 状态 | 链接 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-11-13 | yunqi |  | p00 | p00_smoke_yunqi_20261113T063433Z |  | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/s4r54swz/chart |
| 2026-11-13 | yunqi |  | p00 | p00_smoke_yunqi_20261113T063530Z |  | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/g69tuwnm/chart |
| 2026-11-15 | yunqi | A | p00 | 20261115_yunqi_p00_swanlab-online-test_v1_none_s42 | 验证 SwanLab 在线记录 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/ew5h980h/chart |
| 2026-11-15 | chashujing | C | p10 | 20261115_member4_p10_engine-baseline_v1_none_s42 | 复现官方基线：24 维输入 MLP(32)，15 epoch，seed 42 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/vukynv0n/chart |
| 2026-11-15 | chashujing | C | p30 | 20261115_member4_p30_engine-mlp_v1_lr0.001-e100_s42 | 降低学习率并延长训练到 100 epoch：小步长在 CPU 预算内是否更稳 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/uzrlhxse/chart |
| 2026-11-15 | chashujing | C | p30 | 20261115_member4_p30_engine-mlp_v1_lr0.002-e100_s42 | 学习率翻倍到 0.002 同样 100 epoch：更大步长换取更快收敛是否稳健 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/jeq1wp1t/chart |
| 2026-11-15 | alora-hico | A | p10 | 20261115_member2_p10_gas-baseline_v1_reproduction_s42 | 复现官方基线：从相同配置和种子重新训练 | CRASHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/s9bvbf91/chart |
| 2026-11-15 | alora-hico | A | p30 | 20261115_member2_p30_gas-mlp_v1_lr001_s42 | 降低学习率能改善跨批次 Macro-F1 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/4diyicqb/chart |
| 2026-11-15 | alora-hico | A | p30 | 20261115_member2_p30_gas-mlp_v1_balanced-long_s42 | 类别均衡采样并延长训练能改善少数类 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/srs90wzv/chart |
| 2026-11-15 | alora-hico | A | p30 | 20261115_member2_p30_gas-mlp_v1_noise06_s42 | 仅对训练特征加噪能提高跨批次鲁棒性 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/ek60s3b7/chart |
| 2026-11-15 | alora-hico | A | p10 | 20261115_member2_p10_gas-baseline_v1_reproduction_s42 | 复现官方基线：从相同配置和种子重新训练 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/nw3u8nn3/chart |
| 2026-11-15 | alora-hico | A | p30 | 20261115_member2_p30_gas-mlp_v1_balanced_s42 | 短程类别均衡采样能改善少数类 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/r00rhwge/chart |
| 2026-11-15 | alora-hico | A | p30 | 20261115_member2_p30_gas-mlp_v1_lr0003_s42 | 进一步降低学习率能改善跨批次 Macro-F1 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/0e66tf2p/chart |
| 2026-11-15 | alora-hico | A | p30 | 20261115_member2_p30_gas-mlp_v1_long_s42 | 从共同父模型长程续训能改善乙醛识别 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/eoxeuog2/chart |
| 2026-11-15 | alora-hico | A | p30 | 20261115_member2_p30_gas-mlp_v1_fast_s42 | 提高学习率长程续训能改善乙醛识别 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/fufa6rvt/chart |
| 2026-11-15 | alora-hico | A | p30 | 20261115_member2_p30_gas-mlp_v1_noise01_s42 | 仅训练期特征加噪 0.1 能改善跨批次鲁棒性 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/j2mgpslm/chart |
| 2026-11-15 | alora-hico | A | p30 | 20261115_member2_p30_gas-mlp_v1_noise03_s42 | 仅训练期特征加噪 0.3 能改善跨批次鲁棒性 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/xcfolfe9/chart |
| 2026-11-15 | alora-hico | A | p30 | 20261115_member2_p30_gas-mlp_v1_noise10_s42 | 仅训练期特征加噪 1.0 能改善跨批次鲁棒性 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/w1oxigjb/chart |
| 2026-11-15 | liangdianlun | B | p10 | 20261115_member3_p10_bearing-baseline_v1_none_s42 | 复现官方基线 RMSE 681 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/rqv7mive/chart |
| 2026-11-15 | liangdianlun | B | p30 | 20261115_member3_p30_log1p_v1_log1p_s42 | log1p目标变换，RMSE 681->621，高估占比 32%->17% | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/j8hslv35/chart |
| 2026-11-15 | liangdianlun | B | p30 | 20261115_member3_p30_asymloss_v1_asym2_s42 | 非对称损失（高估2x惩罚）降低高估占比 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/42w829r7/chart |
| 2026-11-15 | alora-hico | A | p30 | 20261116_member2_p30_gas-pair-head_v2_relative-ridge_s42 | 每样本相对传感器响应可稳定区分乙醇和乙醛 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/drt8bipv/chart |
| 2026-11-15 | alora-hico | A | p30 | 20261115_member2_p30_gas-pair-head_v2_harness3_s42 | Harness 命令从官方检查点续训三轮并拟合乙醛校正分支 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/l6vba03a/chart |
| 2026-11-15 | alora-hico | A | p30 | 20261116_member2_p30_gas-pair-head_v2_harness3_s42 | Harness 命令从官方检查点续训三轮并拟合乙醛校正分支 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/3z7tmana/chart |
| 2026-11-15 | alora-hico | A | p30 | 20261116_member2_p30_gas-pair-head_v3_official-relative-ridge_s42 | 每样本相对传感器响应可稳定区分乙醇和乙醛 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/vlfechku/chart |
