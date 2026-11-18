# 成员 2：A 第二道乙醇／乙烯校正

本轮只在 `tasks/a-gas/` 增加可选第二头，沿用已保存的成员 2 A 候选，不改 MLP、乙醛头、原乙烯头、其他任务或 Harness。结果来自公开验证集，不是隐藏集或平台成绩。

## 来源、假设与训练

当前检查点 `c28f58dac4ea5d42a8bf6350f5dec0acf91096a07d96edbd7c4c7cd72425b29a` 的原乙烯头，已把每行 128 维整理成 16×8，并对**同一特征在 16 个传感器间**做相对缩放。本轮补充对**每个传感器内部 8 个特征**做相对缩放：带符号 `log1p` 后除以本传感器 8 个值的平均绝对值。新特征只依赖当前行。类别平衡 ridge 正则保持 1.0，只在训练集 Ethanol 90 条、Ethylene 98 条上拟合；按类别和原序号五折，185/188 条正确。门槛由正确 OOF 分数绝对值第 10 百分位给出，为 `0.8253228170493951`。该门槛没有用验证标签拟合。

第二头在原乙醛头和原乙烯头之后运行，只在当前最高分为 Ethanol 或 Ethylene 且新分数达到门槛时，重新分配这两类原有概率质量。MLP epoch/Adam step 仍为 26/104；原头及其参数保持不变。新头默认关闭，要求已有乙烯头的 A 检查点；`--within-sensor-head --head-only` 从父检查点拟合，并把结果写到全新目录。训练数据 SHA-256 为 `c724014feb2c968d144e167f4997d2ad2125df3825abf4306c9c87c8f08de6c0`，验证数据 SHA-256 为 `6be1370388bf67d017f7426a51e149a65baf9bc1186f5f41f6731ce5006ffbee`，均来自比赛 A 初始包。未读取隐藏集或外部标签。

## 保存模型的同父复测

| 指标 | 原版本 | 本轮候选 |
|---|---:|---:|
| 检查点 SHA-256 | `c28f58da…25b29a` | `968260b2fec232be75e5b098ec5a012af66a1b48d255bc82fded752d7b093b42` |
| 正确数 / 1244 | 1214 | **1218** |
| Accuracy | 0.9758842444 | **0.9790996785** |
| Macro-F1 | 0.9296532139 | **0.9325769246** |
| Ethylene→Ethanol | 15 / 334 | **11 / 334** |
| Ethanol→Ethylene | 5 / 164 | 5 / 164 |

| 类别 | 原 F1 | 候选 F1 |
|---|---:|---:|
| Ethanol | 0.934523810 | **0.945783133** |
| Ethylene | 0.964885496 | **0.971168437** |
| Ammonia | 0.995024876 | 0.995024876 |
| Acetaldehyde | 0.972972973 | 0.972972973 |
| Acetone | 0.996226415 | 0.996226415 |
| Toluene | 0.714285714 | 0.714285714 |

旧预测与新预测相差 6 条：修正 5 条，误改 1 条，净增 4 条。保存后重新加载，六类概率有限、和为 1、最高分唯一。第二次通过 A 适配器独立训练，两个新检查点完整 SHA-256 一致；`adapter.rollback()` 返回仍存在的原检查点。逐个数组核对 MLP、Adam 一二阶状态、标准化参数和两个旧头完全相同，epoch/step 均为 26/104；原检查点训练前后完整摘要不变。旧模型没有新头字段时仍按原逻辑预测。当前候选与原模型之间的公开验证差异经过模型选择，隐藏集收益不能保证。

探索阶段也看了“原特征＋新特征”的组合及更高门槛。组合在公开验证上只净增 3 条；更高门槛的单独新特征下降 1 条，均未采用。上述尝试留在本机 Git 忽略目录，不覆盖既有结果。原版本代码快照为 `runs/feature-study-20261118/source-before.zip`，原权重为 `runs/issue5-captain-candidate/checkpoint.npz`；两者都不上传 GitHub 或 SwanLab。

## 复现与回退

### 逐轮验收结论（2026-11-18）

本步骤相对直接父模型的 Macro-F1 绝对增量为 **0.0029237106414837**，低于当前 **0.005** 的逐轮采用门槛，因此结论为 **未达本步骤采用目标，保留父模型**。Accuracy 改善与六类 F1 均未下降已复测成立，仍须同时满足主指标增量。若从最初队长指定的 `ea8dd692…0b67a5` 计算两步合计，增量约 0.008679，但正式逐轮判断以宿主指定的直接父模型为准。原主候选 `c28f58da…25b29a` 相对其父提升 0.005755 的达标结论保持有效。

SDK r8 已提供 `fit_within_sensor_head`，条件为训练侧两类支持充分且父检查点已有乙烯头。在 r6 公开数据离线测试中，该动作实际产生候选并能预测，0.923908→0.925374 的增量也低于 0.005，保留父模型。2026-11-18 12:57:05 平台试运行已确认第一道乙烯头被采用，第二道头的具体线上采用情况尚未核实。成员研究、SDK 离线合同和平台正式评分分别记录。

在 `tasks/a-gas/` 下、Ubuntu 24.04 / Python 3.12.3 / NumPy 1.26.4、CPU 单线程运行；输出目录必须不存在：

```sh
BASELINE_CPU_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python3 -m baselines.train --profile A \
  --train ../../竞赛训练包/cpu-a-guide-20261110-v1/public/train.jsonl \
  --validation ../../竞赛训练包/cpu-a-guide-20261110-v1/public/validation.jsonl \
  --resume runs/issue5-captain-candidate/checkpoint.npz \
  --within-sensor-head --head-only --stage-id within-sensor-20261118 \
  --output runs/NEW-WITHIN-SENSOR-OUTPUT
```

若需要回到前一版，选用未被覆盖的 `runs/issue5-captain-candidate/checkpoint.npz`，并将 A 代码恢复到本轮变更前的 Git 提交；本机也保存了上述代码快照。不要删除或覆盖旧权重。通过适配器训练的候选还带有 `checkpoint.parent.json` 回退指针。正式 Harness 接入和平台运行由队长负责，本轮未改其白名单或动用试运行次数。

本地复核为 A 基线 9/9、A 任务测试 11/11、Issue #4 测试 2/2、新头检查点测试 1/1，`check_adapter.py a-gas` 通过；2026-11-18 全部重跑退出码为 0。适配器独立重跑、单行预测、SDK 1.0.2 的 `normalize_output` 及保存模型重载通过。原训练记录于 2026-11-18 补传到 [公开 SwanLab run](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/jeneyndr)，无登录凭据的官方接口可读 FINISHED 状态、候选 SHA、配置、候选 Accuracy 0.979100、Macro-F1 0.932577 及父 Macro-F1 0.929653。浏览器渲染核验超时，匿名 HTTP 内容核验通过。该 run 记录的是公开验证研究与未达单步门槛的结论。GitHub 提交成员 2 的 A 代码与文字说明。
