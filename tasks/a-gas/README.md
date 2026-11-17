# 成员 2 A 气体识别交付

分支 `feat/a-gas`，修改范围仅 `tasks/a-gas/`。2026-11-16 已完成本地实验与接口实现。以下均为公开验证成绩，不是平台正式成绩。

**按主指标 Macro-F1 的当前公开验证最佳为 0.928085；乙醛 F1 0.968610（108/109 条识别正确），Accuracy 0.964630。**直接从官方检查点拟合校正头即可复现；[公开 SwanLab 记录](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/vlfechku)。长程续训候选的乙醛 F1 和 Accuracy 更高，完整对比见[第三轮乙醛分析](analysis/acetaldehyde-v3.md)。隐藏测试表现未知。

## 环境与复现

实测现有 WSL Ubuntu 24.04、Python 3.12.3、NumPy 1.26.4、CPU 单 BLAS 线程、无 GPU。与团队推荐 Ubuntu 22.04 有差异，最终镜像需由队长再次验收。未改系统程序、Harness、公共配置或其他成员目录。

仓库根目录执行（输出目录必须不存在）：

```sh
export BASELINE_CPU_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 tasks/a-gas/experiments/run_experiments.py --package 竞赛训练包/cpu-a-guide-20261110-v1 --output tasks/a-gas/runs/member2-v1
python3 tasks/a-gas/experiments/refine_acetaldehyde.py --output tasks/a-gas/runs/acetaldehyde-v2
python3 tasks/a-gas/experiments/train_pair_head.py --output tasks/a-gas/runs/acetaldehyde-v3/pair_head
python3 tasks/a-gas/experiments/train_pair_head.py --parent 竞赛训练包/cpu-a-guide-20261110-v1/checkpoint.npz --output tasks/a-gas/runs/acetaldehyde-v3/official_pair_head
python3 scripts/check_adapter.py a-gas
python3 tasks/a-gas/experiments/test_task.py
cd tasks/a-gas
python3 -m unittest discover -s baselines/tests -q
```

依赖见 `baselines/requirements.txt`。每轮保留 training.json、history.jsonl、检查点；summary.json 保留代码与数据 SHA256、混淆矩阵、漂移统计与选择结果。runs 和训练包均被忽略，不提交数据、权重和运行产物。原代码来自官方 A 包；仓库起点 a9b190de6bcc8e8dcec5192bc9ce95700d5040c7。

## 实验台账

seed=42、batch_size=128，Adam，128→32 tanh→6 softmax。仅训练集参与梯度和采样概率计算，标准化参数保持官方检查点状态。每个候选从当前已接受模型续训；验证集只做评价和候选选择。基线从头重训仅用于复现对照，所有优化候选均续训。

| 实验 | 学习率 | epoch | 采样 | 起点 F1 | 结果 F1 | Accuracy | 最差类别 F1 | 决策 | SwanLab |
|---|---:|---:|---|---:|---:|---:|---|---|---|
| p10 基线复现 | .003 | 20 | uniform | — | 0.714030 | 0.878617 | 乙醛 0 | 对照 | [记录](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/nw3u8nn3) |
| p30 lr001 | 0.001 | 10 | uniform | 0.714030 | 0.717688 | 0.884244 | 乙醛 0 | 接受 | [记录](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/4diyicqb) |
| p30 balanced | 0.001 | 20 | balanced | 0.717688 | 0.701519 | 0.870579 | 乙醛 0 | 拒绝 | [记录](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/r00rhwge) |
| p30 lr0003 | 0.0003 | 20 | uniform | 0.717688 | 0.717164 | 0.883441 | 乙醛 0 | 拒绝 | [记录](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/0e66tf2p) |
| p30 balanced_long | 0.001 | 40 | balanced | 0.717688 | 0.722833 | 0.879421 | 乙醛 0 | 接受 | [记录](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/srs90wzv) |

假设：lr001/lr0003 检查降低学习率能否改善迁移；balanced 检查类别均衡采样能否改善少数类；balanced_long 在短训练失败后检验延长训练的效果。全部候选如实保留，拒绝候选不成为下一轮起点。

基线重训最大权重差 1.11e-16，指标一致。此表最佳 Macro-F1 比基线提升 0.008803（约 0.88 个百分点）；后续改进见下方第二轮更新。当前仅单种子、单验证批次，不能宣称稳定泛化提升。

此表最佳 checkpoint SHA256：`d5e882e4599dac88f425ca2e97ebc07088352807f51eb2ade9ebadac15da7ce9`，父检查点为 lr001。复现顺序：官方基线 → uniform lr=.001 10 epoch → balanced lr=.001 40 epoch。

## 一页漂移分析

批次 1 训练 445 条，批次 2 验证 1244 条，保持时间隔离。PSI 使用仅训练集拟合的十分位分箱（去重，两端无限），每箱加 0.5 平滑。KS 为两样本经验分布的最大距离，未作显著性推断。118/128 特征 PSI>0.25；0.25 仅是描述性阈值。总体漂移包含类别比例变化与类内变化，不能全部归因于传感器老化。

| 特征编号 | PSI | KS |
|---|---:|---:|
| 36 | 1.71048 | 0.51998 |
| 37 | 1.63178 | 0.48242 |
| 79 | 1.40242 | 0.17067 |
| 101 | 1.38157 | 0.43381 |
| 74 | 1.36584 | 0.27781 |

| 类别 | 训练 | 验证 | 基线 F1 | 第一轮最佳 F1 |
|---|---:|---:|---:|---:|
| Ethanol | 90 | 164 | 0.683983 | 0.682819 |
| Ethylene | 98 | 334 | 0.942278 | 0.944615 |
| Ammonia | 83 | 100 | 0.995025 | 1.000000 |
| Acetaldehyde | 30 | 109 | 0.000000 | 0.000000 |
| Acetone | 70 | 532 | 0.996226 | 0.995279 |
| Toluene | 74 | 5 | 0.666667 | 0.714286 |

基线混淆矩阵（类别顺序同上，行真值、列预测）：

```text
158   5   1   0   0   0
 32 302   0   0   0   0
  0   0 100   0   0   0
108   0   0   0   0   1
  0   0   0   0 528   4
  0   0   0   0   0   5
```

第一轮最佳候选混淆矩阵（类别顺序同上，行真值、列预测）：

```text
155   9   0   0   0   0
 27 307   0   0   0   0
  0   0 100   0   0   0
108   0   0   0   0   1
  0   0   0   2 527   3
  0   0   0   0   0   5
```

第一轮乙醛 109 条中 108 条被预测为乙醇，乙醛 F1 仍为 0；均衡采样没有解决这个跨批次错误。甲苯验证只有 5 条，第一轮候选增益部分来自其他类别误报甲苯减少，小样本使该指标不稳定。反复使用同一验证批次选候选存在选择偏差，未做隐藏测试与多种子统计。

## 修改与整合说明

- baselines/ 从官方 A 包复制。model.py 增加可选均衡采样：概率为训练类频率倒数，每 epoch 有放回抽取相同样本数，随机数仍绑定 seed 和累计 epoch。默认 uniform 不变，保留 Adam 和标准化状态。
- train.py 支持 --sampling 并记录到配置和检查点；不传参数时沿用父模型策略，无策略字段的官方模型使用 uniform。
- adapter.py 保持四个冻结接口，透传 sampling/batch_size；将路径转为绝对路径，避免子进程切换目录后出错；独立模块命名避免 A/B/C 同名 baselines 冲突；evaluate 检查特征 schema。
- experiments/run_experiments.py 复现基线、运行四轮候选、保留接受/拒绝和漂移证据。test_task.py 验证均衡续训等价、标准化不变、预测概率及回滚链路。

队长已有 Harness 可用 extra_train_args 配置 --sampling balanced，无需改接口。是否采用候选应由当前批次门禁决定，不能把公开批次最优顺序当成未知流最优策略。四轮实验中的两个拒绝记录只表示本地模型选择，没有冒充 PyTRiO 驱动闭环。

## 待补与限制

`experiments/upload_swanlab.py` 核对数据和检查点摘要，再将已完成实验的逐 epoch 历史上传。前两轮 11 条本地记录与第三轮 3 条记录均已上传到团队项目。基线首次上传时 URL 接口调用出错，产生一条同名失败记录；上表引用重新上传且状态为“完成”的记录。第三轮 Harness 入口记录首次上传时使用了旧日期命名，另有一条相同结果的重复记录；第三轮分析引用日期正确的记录。重跑上传脚本会产生新记录，按需用 `--only` 指定单条。当前未用试运行配额、未做平台评测。PyTRiO 驱动、最终镜像和全队闭环整合属于队长范围。

## 第二轮乙醛优化更新

已完成六组后续实验：第二轮最佳整体 Macro-F1 **0.734448**、Accuracy **0.897106**、乙醛 F1 **0.052632**（109 条仅正确 3 条）。本页上方为第一轮历史记录；第二轮保留候选为 `runs/acetaldehyde-v2/noise06/checkpoint.npz`，其 [公开 SwanLab 记录](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/ek60s3b7) 已完成。训练包身份、GitHub 参考、完整新台账和修改原因见 [第二轮分析](analysis/acetaldehyde-v2.md)。

## 第三轮乙醛校正更新

针对乙醇与乙醛跨批次混淆，用训练批次拟合逐样本相对响应校正头。官方检查点 + 校正头的公开验证 Macro-F1 **0.928085**，按主指标最高；[公开记录](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/vlfechku)。`noise06` + 校正头的乙醛 F1 **0.981818**、Accuracy **0.980707**，二者更高；[公开记录](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/drt8bipv)。该方法不使用验证批次统计量拟合，但选择方法时看过同一公开验证集，存在选择偏差。[完整实验说明](analysis/acetaldehyde-v3.md)记录前后混淆矩阵、检查点摘要和复现路径。`--pair-head` 可从官方检查点经既有 Harness 训练命令启用；无需修改 Harness 或其他成员代码。

## Pair-head 稳健性与使用边界

假设是乙醇与乙醛的**相对传感器响应**在漂移后仍可分。新增[稳健性报告](analysis/pair-head-robustness.md)包含训练批次内五折、四组 ±1%/±5% 输入扰动、两种父检查点续训及两次独立重跑。五折源批次 Macro-F1 加头前后均为 0.939741，说明同批次实验没有证明跨批次泛化；公开验证集选方法存在选择偏差，隐藏测试未知。

建议只在训练批次乙醇和乙醛各不少于 20 条，且**不参与拟合**的历史有标签批次乙醛 support 不少于 20、乙醛误判乙醇比例不少于 10% 时考虑启用；候选还须使历史 Macro-F1 至少提高 0.005、乙醛 F1 不下降。成员 2 的训练入口现对两类训练 support 设置 20 条门槛：不足时不拟合新头，已有头则保留，并在 `training.json` 记录处置。队长公共 Harness 目前已有训练样本数、历史 support、乙醛召回率守卫；召回率低不等于乙醛→乙醇混淆高，完整混淆率门禁仍需队长对齐。宿主负责候选整体评估、接受或拒绝及真实回滚；成员实验建议不会绕开该门禁。[Issue #2 本地审计](analysis/issue2-reliability.md)给出具体接口、边界和反例。成员 2 未改公共配置。

公开验证的 Toluene support **只有 5**，其 F1 对单个样本敏感，不宜把它当作稳定的最差分组指标。建议队长的分组守卫标注 `support < 20` 为不稳定，同时始终在整体 Macro-F1 中保留该类。已带头的检查点普通续训会保留原头；若需完全取消头，必须由宿主回滚到仍可用的未带头历史产物。

## Issue #4：乙醇与乙烯候选

此前无条件校正的 1 epoch 版本是历史探索对照，见[旧实验](analysis/ethylene-head-issue4.md)。最终任务书要求下的候选采用默认关闭的 `--ethylene-head --head-only`（适配器配置键 `ethylene_head=true, head_only=true`）：只用授权训练批次拟合相对响应头，并从训练侧五折确定置信边界；原预测最高类别须为乙醇或乙烯才介入。证据不足时拒绝只训练头请求；普通续训跳过新头拟合。队长提供的实际父检查点 SHA256 `ea8dd692…0b67a5` 已在本地复测，公开验证 Macro-F1 **0.923898→0.929653**，绝对提升 **0.005755**，支持数足够的类别均未退化；两次独立重跑摘要一致。此结果仍需队长完成 SDK 接入与公共验收，SwanLab 本轮记录待补。[最终任务书实验、消融和限制](analysis/final-improvement.md)。

## 2026-11-18：第二道相对响应头

在上述实际父文件的已保存候选 `c28f58da…25b29a` 之上，新增默认关闭的 `--within-sensor-head --head-only`。它只用 A 授权训练数据拟合，不更新 MLP 和已有两个头。独立重载保存模型后，公开验证 Accuracy **0.975884→0.979100**、Macro-F1 **0.929653→0.932577**；六类 F1 均未下降。原权重和代码快照保留在 Git 忽略目录，可回退。隐藏测试和平台正式验收尚未完成，SwanLab 新记录待补。[方法、逐类结果、复现与回退](analysis/within-sensor-improvement.md)。
