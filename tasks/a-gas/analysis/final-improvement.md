# 成员 2：最终任务书下的 A 候选

状态：**有效的本地候选，待队长同父复测与 SwanLab 补传；尚未采用。** 所有数值是公开验证集测量，不是隐藏集或赛事平台成绩。仅修改 `tasks/a-gas/`，队长负责公共参数白名单、SDK、镜像和正式运行。

## 问题、方法与数据

目标是减少 Ethanol↔Ethylene 误判，同时保留现有 Ethanol/Acetaldehyde 校正。新头使用每行 16×8 传感器输入的带符号 `log1p` 相对响应，类别平衡 ridge 正则 1.0；只在授权训练数据的 Ethanol 和 Ethylene 各至少 20 条时拟合。先应用已有乙醛头，再应用新头；新头只在**原预测最高类别是 Ethanol 或 Ethylene**、且新头分数绝对值超过训练侧门槛时，重新分配这两类的概率质量。其余类别概率原样保留。检查点新头格式 `contest.gas-ethylene-head.v2` 保存门槛和训练侧证据；旧 v1 和无头检查点仍能读取。预测仅使用当前行，不读 ID、其他行、验证统计或外网。

公开训练 445 行、验证 1244 行；训练 SHA256 `c724014feb2c968d144e167f4997d2ad2125df3825abf4306c9c87c8f08de6c0`，验证 SHA256 `6be1370388bf67d017f7426a51e149a65baf9bc1186f5f41f6731ce5006ffbee`。训练的 Ethanol/Ethylene support 为 90/98。训练集仅有 `source_batch=1`；按类别和样本序号五折为新头拟合得到 186/188 正确（.98936），取**正确分类分数绝对值的第 10 百分位**作为门槛 **0.8266081051**。五折中仍有 2 个错误，其中一个高置信度错误；该门槛不保证迁移后安全。父 MLP 与旧头此前已见过整个训练批次，此五折不是整套模型的独立跨批次评估。没有根据公开验证集修改上述正则、阈值或支持数。

## 父模型、保存模型与消融

队长指定的正式本地父 SHA256 为 `ea8dd6921af5b2de511644ca6aed86c72a2e552f927cbf519b2e6670ed0b67a5`，目前不在 GitHub 文件树或成员 2 本机现有 A 产物中。根据最终任务书，可先提交代码和复现方式，由队长使用该实际父文件复测。下表全部使用**同一个现有本地父文件**：“官方检查点＋乙醛头”，SHA256 `b5d1e17ca644391658bc24e12e741f5c12fe4ae80940dd5576e1e463778e2864`。不能拿此表直接判定队长正式父模型门禁。

| 路径 | Macro-F1 | 相对本地父模型 | 说明 |
|---|---:|---:|---|
| 现有本地父模型 | .9280854123 | — | 已有乙醛头 |
| 仅 MLP 续训 1 epoch | .9277607803 | −.000325 | 无新头，失败对照 |
| 保守新头＋MLP 续训 1 epoch | .9328373251 | +.004752 | 未达到 +.005，失败消融 |
| **保守新头，只训练头** | **.9366335282** | **+.008548** | 本地候选，需队长复测 |
| 旧 v1 无条件新头＋MLP 1 epoch | .9387624438 | +.010677 | 历史探索；不作为最终推荐 |

最终候选 SHA256 `28d26bf0cf6da70cd0c439388f0b887f6e6725a3288c7733e10b2422da412167`，两次独立运行完全一致。真实训练器报告单线程拟合耗时 **0.0087/0.0089 秒**；该口径仅含新头拟合，不包含 WSL 启动、数据加载和验证评价，故不能等同整轮宿主耗时。父/候选初始与最终 MLP epoch 均为 **20**、Adam step 均为 **80**，没有重置网络或优化器；训练内容是新头拟合，`history.jsonl` 为空，不伪造 epoch loss。保存模型重载后独立复测的 Macro-F1 与报告一致。父文件摘要在训练后不变。

按固定类别顺序 `[Ethanol, Ethylene, Ammonia, Acetaldehyde, Acetone, Toluene]`，逐类指标如下；precision、recall、F1 均来自保存模型重新加载后的预测。

| 类别 | support | 父 P/R/F1 | 候选 P/R/F1 | F1 变化 |
|---|---:|---|---|---:|
| Ethanol | 164 | .844086/.957317/.897143 | .902299/.957317/.928994 | +.031851 |
| Ethylene | 334 | .983713/.904192/.942278 | .984326/.940120/.961715 | +.019437 |
| Ammonia | 100 | .990099/1/.995025 | .990099/1/.995025 | 0 |
| Acetaldehyde | 109 | .947368/.990826/.968610 | .947368/.990826/.968610 | 0 |
| Acetone | 532 | 1/.992481/.996226 | 1/.992481/.996226 | 0 |
| Toluene | 5 | .625/1/.769231 | .625/1/.769231 | 0；小样本 |

混淆矩阵按真值行、预测列，同上述类别顺序。父模型：

```text
157  5   1   1   0   0
 29 302  0   3   0   0
  0  0 100   0   0   0
  0  0   0 108   0   1
  0  0   0   2 528   2
  0  0   0   0   0   5
```

最终候选：

```text
157  5   1   1   0   0
 17 314  0   3   0   0
  0  0 100   0   0   0
  0  0   0 108   0   1
  0  0   0   2 528   2
  0  0   0   0   0   5
```

Ethanol→Ethylene 为 5/164=.03049，未改变；Ethylene→Ethanol 从 29/334=.08683 降到 17/334=.05090；没有新增其他跨类错误。Acetaldehyde F1 及其混淆行保持不变。六类均保留在 Macro-F1；support 仅 5 的 Toluene 不用于单类硬门禁。本地候选在这个父模型上满足 +.005 和 support≥20 单类下降不超过 .03，但正式父模型尚未复测。

## 复现、工程与待交付

从仓库根目录运行，Python 3.12、NumPy 1.26.4，`BASELINE_CPU_THREADS=OPENBLAS_NUM_THREADS=OMP_NUM_THREADS=MKL_NUM_THREADS=1`。在 `tasks/a-gas/` 下，使用实际父文件路径替换 `PARENT.npz`，输出目录必须不存在：

```sh
python3 -m baselines.train --profile A \
  --train ../../竞赛训练包/cpu-a-guide-20261110-v1/public/train.jsonl \
  --validation ../../竞赛训练包/cpu-a-guide-20261110-v1/public/validation.jsonl \
  --resume PARENT.npz --ethylene-head --head-only \
  --stage-id issue5-ethylene-conservative --output runs/NEW-OUTPUT
python3 experiments/analyze_final.py --parent PARENT.npz \
  --candidate runs/NEW-OUTPUT/checkpoint.npz \
  --validation ../../竞赛训练包/cpu-a-guide-20261110-v1/public/validation.jsonl
```

适配器冻结四接口不变，新增配置键 `ethylene_head=false`、`head_only=false`；后者要求前者开启，且不允许同时请求旧乙醛头重拟合。证据不足时只训练头请求会明确失败；普通续训跳过新头拟合或保留已有头。若要由正式宿主调用这两个键，**队长需在公共白名单接入**，并用真实 `/previous` 与本轮授权验证集复测。正式候选不得写死本地父 SHA 或路径。旧 v1 头加载维持原语义，新 v2 头保存门控证据。检查点自包含且远小于 16 MiB。

已完成本地测试：新头支持不足、训练侧证据不足、旧头读取、损坏检查点拒绝、保存重载、后续续训、异常输入、唯一最高分和单行及时输出。新功能 2/2、既有 A 任务 11/11、A 基线 9/9、公共单测 13/13、A 适配器检查通过，均退出码 0。任务书列出的 `scripts/test_sdk_offline.py` 在当前仓库不存在，命令退出码 1（文件不存在），未作为通过项；没有修改公共脚本。`real_model_calls=0`，没有声称 PyTRiO 参与。公开验证已用于比较至少五种本地候选路径，存在选择偏差；有限次失败不推断方法普遍无效。

已有公开基准与历史实验记录：[p10 基线](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/nw3u8nn3)、[lr001](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/4diyicqb)、[balanced 失败对照](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/r00rhwge)。本轮最终候选及消融的 SwanLab 上传**待完成**：Linux SDK 连接 `api.swanlab.cn` 返回 `No route to host`，不能把本地记录或 run 创建尝试写成 FINISHED。恢复联网后需按真实训练时间补传，并在未登录窗口核验直接链接。数据、权重、密钥和运行产物均不入 Git。
