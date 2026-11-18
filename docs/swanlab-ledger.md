# SwanLab 实验台账

项目：`crmd_bjut/industrial-self-evolution`。

## 2026-11-18 最新整合（成员代码更新后）

在 A 新增 `within_sensor_head` 后重跑真实搜索与 C 父锚定系数精扫，共 **12 条**真实训练记录全部为 **FINISHED**（匿名 API 逐条核验，`workdir/abc-improve-20261118/swanlab-cloud-verified.json`）。PyTRiO 实际 8 次成功调用、13,707 tokens（另有 2 次 HTTP 503 失败未计费）。本批记录只代表本地公开数据实验，不是平台成绩。

| 任务 | 候选 | 结果 | 结论 | 记录 |
| --- | --- | --- | --- | --- |
| A | A-within-sensor-head | Macro-F1 0.9325769（父 0.9296532，+0.0029） | 未达 +0.005 门禁，拒绝 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/mel8ec43 |
| A | A-ethylene-refit | 0.9296532（与父一致） | 无增量，拒绝 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/83v8n72r |
| B | B-e5-lr001 | RMSE 613.7637 | 恶化，拒绝 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/4mzy7nlp |
| B | B-e5-lr001-a15 | RMSE 622.6929 | 恶化，拒绝 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/6nis4cfa |
| B | B-e5-lr001-wd002 | RMSE 615.9060 | 恶化，拒绝 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/brh60vrq |
| C | C-anchor030 | RMSE 48.8392，max 190.5068 | 门禁过，但 max 高于父，触发本队风险约束 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/ei3e8629 |
| C | C-anchor035 | RMSE 48.5349，max 193.9138 | 同上 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/p2k60gli |
| C | C-anchor025-e100 | RMSE 49.1529，max 191.7740 | 同上 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/w4vg7qcq |
| C | C-alpha026 | RMSE 49.0971，max 187.7812 | 合格但不如 alpha028 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/7anip7a5 |
| C | C-alpha027 | RMSE 49.0314，max 188.4626 | 合格但不如 alpha028 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/x43ty7d5 |
| C | **C-alpha028（冻结）** | **RMSE 48.9665，NASA 2.5030e9，max 189.1440** | 门禁与风险约束均过，PyTRiO 两次真实选择 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/cmf21oxp |
| C | C-alpha029 | RMSE 48.9024，max 189.8254 | max 高于父 189.1545，拒绝 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/j51g8qdb |

C 最终模型的 `max_overestimate` 只比父低 0.0105，余量很薄，隐藏集上是否仍满足本队自设风险约束无法保证；该约束不是官方评分规则。冻结产物与决策见 `workdir/final-models-20261118b/`。

## 2026-11-18 早间整合

本轮 7 个真实训练候选与 3 条最终风险复核记录，已按云端 URL 逐一匹配为 **FINISHED**；门禁失败的 A 单 epoch 消融、B 小学习率对照亦如实保留。PyTRiO 实际 9 次调用、19,550 tokens，不把共享设计回执按候选重复计数。完整云端核验：`workdir/member-integration-20261118/swanlab-verified.json`；原始及纠正后选择：`workdir/abc-final-20261118/`。

| 任务 | 最终公开验证结果 | 注意事项 | 最终复核记录 |
| --- | --- | --- | --- |
| A | Macro-F1 0.9296532139469887 | 新头训练，MLP epoch/step 不变；Toluene 仅5样本 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/qh6q0g58 |
| B | RMSE 599.5325314521597 minutes | low组恶化4.92843%，未超过原5%上限；尾部仍有风险 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/86u1mkmo |
| C | RMSE 49.16355599545338 cycles | 新模型权重0.25的父锚定；NASA与最大高估较父改善 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/vzrni9pe |

这是本地公开数据选择结果，不是平台成绩或独立泛化证明；本轮未训练 Qwen 大模型权重，PyTRiO 用于真实策略指导与选择，工业模型在本机实际训练。

## 以下为 2026-11-17 历史台账

当时云端共 **101 条**（前表 36 条 + 封闭候选池搜索 65 条）。

新增三条真实 PyTRiO 联调、八条模型指导优化记录及 65 条候选训练记录**逐条读取状态均为 FINISHED**；其中八条优化记录含 5 次真实训练、3 次 keep。详见 [本次整合报告](member-integration-20261117.md) 第 7、8 节。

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
| 2026-11-17 | yunqi | A | p40 | 20261117_captain_p40_A_integrated-live_A |  | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/if41t4p4/chart |
| 2026-11-17 | yunqi | B | p40 | 20261117_captain_p40_B_integrated-live_B |  | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/fpi0odqp/chart |
| 2026-11-17 | yunqi | C | p40 | 20261117_captain_p40_C_integrated-live_C |  | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/ymvvh6s4/chart |
| 2026-11-17 | yunqi | A | p40 | 20261117_captain_p40_A_optimize_round-01 | 从 0.923898 父模型续训；模型判断证据不足，选择保留 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/vkx7i3oj/chart |
| 2026-11-17 | yunqi | B | p40 | 20261117_captain_p40_B_optimize_round-01 | lr=0.0005/120ep：RMSE 608.6577→618.6991，退化 1.65%，拒绝 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/sg0tum7b/chart |
| 2026-11-17 | yunqi | B | p40 | 20261117_captain_p40_B_optimize_round-02 | lr=0.0003/120ep/weight_decay=0.003：RMSE 640.3132，中目标组 +11.35%，拒绝 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/swpz142c/chart |
| 2026-11-17 | yunqi | B | p40 | 20261117_captain_p40_B_optimize_round-03 | 两次候选均退化，模型选择保留 608.6577 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/zt1lh63f/chart |
| 2026-11-17 | yunqi | C | p40 | 20261117_captain_p40_C_optimize_round-01 | lr=0.00025/100ep：RMSE 51.07364→50.81766，改善 0.50% 未达 1%，拒绝 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/59wkuxrr/chart |
| 2026-11-17 | yunqi | C | p40 | 20261117_captain_p40_C_optimize_round-02 | lr=0.0005/100ep/batch=1024：RMSE 50.95026，改善 0.24%，拒绝 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/9vg7n0gy/chart |
| 2026-11-17 | yunqi | C | p40 | 20261117_captain_p40_C_optimize_round-03 | lr=0.0003/150ep：RMSE 50.84923，改善 0.44%，拒绝 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/sghpive8/chart |
| 2026-11-17 | yunqi | C | p40 | 20261117_captain_p40_C_optimize_round-04 | 三次候选均未达门槛，模型选择保留 51.07364 | FINISHED | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/5t2gcc49/chart |

## 2026-11-17 封闭候选池搜索批次（65 条）

每条对应一次真实本地续训与测量；**没有一个候选通过门禁**，三任务交付模型未变。逐条状态用 SwanLab SDK 只读接口读取，全部为 FINISHED；全部 ID 与对应候选键见 `.tmp-tests/abc-search/cloud-check.json`。

| 批次目录 | 任务布局 | 记录数 | 本批最好结果 |
| --- | --- | ---: | --- |
| `abc-search-hb52zhre` | A 8、C 1 | 8 | A lr .003/6ep Macro-F1 0.9260866（+0.0022，门槛 +0.005） |
| `abc-search-w7__fyp0` | A/B/C 各 6 | 18 | A batch 64 降至 0.9211；B 最好 607.8597（+0.13%，batch 128）；C 最好 50.8029（+0.53%） |
| `abc-search-bho6sav6` | A 9、B 8、C 6 | 23 | B lr .0005/200ep/wd .001 → 607.8597（+0.13%）；C → 50.7594（+0.62%） |
| `abc-search-wt012zvq` | C 9 | 9 | C lr .001/100ep/b128 → 50.7594（+0.62%） |
| `abc-search-cno6587n` | A 3、B 2、C 2 | 7 | C lr .0005/100ep/b64 → **50.7106（+0.71%）**；B 加宽 128 恶化 2.95%–3.01% |

凡未上传的记录不计入 65 条：`abc-search-hb52zhre` 中 C `lr .0005/100ep`（RMSE 50.75988）那次训练未产生云端记录；`abc-search-czu1d7bi` 因 `--pair-head` 误传给 B/C 训练器，9 次模型调用后 0 次训练成功、0 条记录。

单条代表记录：

| 任务 | 候选 | 指标 | 链接 |
| --- | --- | ---: | --- |
| A | lr .003 / 6 epoch | 0.9260866 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/fi0mth0u/chart |
| A | lr .0025 / 6 epoch / batch 256 | 0.9246109 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/ljgjssxo/chart |
| B | lr .0005 / 200 epoch / wd .001 | 607.8597 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/b1pum0jp/chart |
| B | 加宽 128 / asym 1.2 | 626.5844（恶化 2.95%） | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/kd193q1l/chart |
| B | 加宽 128 / lr .0003 | 626.9811（恶化 3.01%，中目标组 +5.35% 超限） | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/tuayrooc/chart |
| C | lr .0005 / 100 epoch / batch 64 | 50.7106（+0.71%） | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/qgc7t0di/chart |
| C | lr .001 / 100 epoch / batch 128 | 50.7594（+0.62%） | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/vwqxy5ev/chart |

已知标签缺陷：`hb52zhre` 的 `A-lr003-e10-b64` 记录标 batch 64，实际按 128 训练（当时 `batch_size` 尚未透传给训练器）；该结果本身更差，不影响任何"通过"结论。其余候选的 `action.batch_size` 与 `training_configuration.batch_size` 已逐份比对一致。
