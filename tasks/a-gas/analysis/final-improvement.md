# 成员 2：最终任务书下的 A 候选

状态更新于 2026-11-18：**队长指定父文件的本地数值目标已通过；SDK 已接入并在平台试运行采用同类乙烯头动作；本节指定文件的历史补传状态见文末。** 本节数值来自固定公开验证集，平台运行使用宿主指定的逐轮父模型，具体线上结果见 README。修改范围为 `tasks/a-gas/`，队长负责公共参数白名单、SDK、镜像和正式运行。

## 问题、方法与数据

目标是减少 Ethanol↔Ethylene 误判，同时保留现有 Ethanol/Acetaldehyde 校正。新头使用每行 16×8 传感器输入的带符号 `log1p` 相对响应，类别平衡 ridge 正则 1.0；只在授权训练数据的 Ethanol 和 Ethylene 各至少 20 条时拟合。先应用已有乙醛头，再应用新头；新头只在**原预测最高类别是 Ethanol 或 Ethylene**、且新头分数绝对值超过训练侧门槛时，重新分配这两类的概率质量。其余类别概率原样保留。检查点新头格式 `contest.gas-ethylene-head.v2` 保存门槛和训练侧证据；旧 v1 和无头检查点仍能读取。预测仅使用当前行，不读 ID、其他行、验证统计或外网。

公开训练 445 行、验证 1244 行；训练 SHA256 `c724014feb2c968d144e167f4997d2ad2125df3825abf4306c9c87c8f08de6c0`，验证 SHA256 `6be1370388bf67d017f7426a51e149a65baf9bc1186f5f41f6731ce5006ffbee`。训练的 Ethanol/Ethylene support 为 90/98。训练集仅有 `source_batch=1`；按类别和样本序号五折为新头拟合得到 186/188 正确（.98936），取**正确分类分数绝对值的第 10 百分位**作为门槛 **0.8266081051**。五折中仍有 2 个错误，其中一个高置信度错误；该门槛不保证迁移后安全。父 MLP 与旧头此前已见过整个训练批次，此五折不是整套模型的独立跨批次评估。没有根据公开验证集修改上述正则、阈值或支持数。

## 父模型、保存模型与消融

队长给出的 `A-parent-ea8dd6921af5.zip` 内含实际父产物。**先核对 ZIP 内 `checkpoint.npz` 的完整 SHA256**，结果等于 `ea8dd6921af5b2de511644ca6aed86c72a2e552f927cbf519b2e6670ed0b67a5`；随附 `training.json` 的公开验证 Macro-F1 为 .9238978715。解压至成员 2 的 Git 忽略目录后再次核对摘要；训练前后父文件摘要不变。各候选写入**全新输出目录**，没有覆盖父文件。父/候选权重均不上传 GitHub 或 SwanLab，只记录摘要与获准的指标。

### 队长实际父文件的同父本地复测

| 路径 | 保存模型 Macro-F1 | 相对父模型 | 检查点 SHA256 |
|---|---:|---:|---|
| 队长父文件 | .9238978715 | — | `ea8dd692…0b67a5` |
| 仅 MLP 续训 1 epoch | .9172794382 | −.006618 | `9a6839d89dac90ed96b25c57eca178a2d33dc35252d4f838f4e5d9acecd02cdc` |
| 保守新头＋MLP 续训 1 epoch | .9230345152 | −.000863 | `71b1fbb0ff256fc0aa792771f03c6a5615072b1d7f2fc41615b8f04f99b704c8` |
| **保守新头，只训练头** | **.9296532139** | **+.00575534** | `c28f58dac4ea5d42a8bf6350f5dec0acf91096a07d96edbd7c4c7cd72425b29a` |

目标为 .9288978715，最终候选高出 **.00075534**。两次独立运行得到相同完整候选 SHA 和 Macro-F1；单线程新头拟合为 **.0083/.0078 秒**（不含数据加载、验证及进程启动）。父/候选 MLP epoch 均为 **26**、Adam step 均为 **104**，没有重置网络或优化器。重新加载保存模型得到同一结果。Accuracy **.969453→.975884**。Ethanol→Ethylene 仍为 5/164，Ethylene→Ethanol **23/334→15/334**，没有新增其他方向错误。

| 类别 | support | 父 precision / recall / F1 | 候选 precision / recall / F1 | F1 变化 |
|---|---:|---|---|---:|
| Ethanol | 164 | .872222/.957317/.912791 | .912791/.957317/.934524 | +.021733 |
| Ethylene | 334 | .984026/.922156/.952087 | .984424/.946108/.964885 | +.012799 |
| Ammonia | 100 | .990099/1/.995025 | .990099/1/.995025 | 0 |
| Acetaldehyde | 109 | .955752/.990826/.972973 | .955752/.990826/.972973 | 0 |
| Acetone | 532 | 1/.992481/.996226 | 1/.992481/.996226 | 0 |
| Toluene | 5 | .555556/1/.714286 | .555556/1/.714286 | 0；小样本 |

支持数 ≥20 的类别没有 F1 下降；Toluene 虽仅 5 条，仍计入 Macro-F1。

同父完整混淆矩阵（行真值、列预测，类别顺序见下）：

```text
父：                         候选：
157  5   1   1   0   0       157  5   1   1   0   0
 23 308  0   3   0   0        15 316  0   3   0   0
  0  0 100   0   0   0         0  0 100   0   0   0
  0  0   0 108   0   1         0  0   0 108   0   1
  0  0   0   1 528   3         0  0   0   1 528   3
  0  0   0   0   0   5         0  0   0   0   0   5
```

完整同父 precision/recall/F1/support 与双向误判率由 `experiments/analyze_final.py` 独立生成，本地 JSON 为 `runs/issue5-captain-analysis.json`（不入 Git）。**本地数值门禁通过不等于 SDK 已采用**；公共参数接入、正式宿主的预测/资源/血缘检查仍由队长完成。

### 早期离线探索对照

下表使用另一现有本地父文件：“官方检查点＋乙醛头”，SHA256 `b5d1e17ca644391658bc24e12e741f5c12fe4ae80940dd5576e1e463778e2864`；仅保留研究过程，不参与上述队长父文件门禁。

| 路径 | Macro-F1 | 相对本地父模型 | 说明 |
|---|---:|---:|---|
| 现有本地父模型 | .9280854123 | — | 已有乙醛头 |
| 仅 MLP 续训 1 epoch | .9277607803 | −.000325 | 无新头，失败对照 |
| 保守新头＋MLP 续训 1 epoch | .9328373251 | +.004752 | 未达到 +.005，失败消融 |
| **保守新头，只训练头** | **.9366335282** | **+.008548** | 本地候选，需队长复测 |
| 旧 v1 无条件新头＋MLP 1 epoch | .9387624438 | +.010677 | 历史探索；不作为最终推荐 |

早期离线探索候选 SHA256 `28d26bf0cf6da70cd0c439388f0b887f6e6725a3288c7733e10b2422da412167`，两次独立运行完全一致。真实训练器报告单线程拟合耗时 **0.0087/0.0089 秒**；该口径仅含新头拟合，不包含 WSL 启动、数据加载和验证评价，故不能等同整轮宿主耗时。父/候选初始与最终 MLP epoch 均为 **20**、Adam step 均为 **80**，没有重置网络或优化器；训练内容是新头拟合，`history.jsonl` 为空，不伪造 epoch loss。保存模型重载后独立复测的 Macro-F1 与报告一致。父文件摘要在训练后不变。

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

这组早期离线探索的 Ethanol→Ethylene 为 5/164=.03049，未改变；Ethylene→Ethanol 从 29/334=.08683 降到 17/334=.05090；没有新增其他跨类错误。Acetaldehyde F1 及其混淆行保持不变。六类均保留在 Macro-F1；support 仅 5 的 Toluene 不用于单类硬门禁。队长实际父模型的独立复测结果见本节开头，不能将两组父模型指标混用。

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

已有公开基准与历史实验记录为 [p10 基线](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/nw3u8nn3)、[lr001](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/4diyicqb)、[balanced 失败对照](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/r00rhwge)。2026-11-17 的上传因 `No route to host` 失败，记录当时保留为 pending。2026-11-18 已按原训练时间完成补传，直接链接与匿名查询结果见文末。数据、权重、密钥和运行产物均不入 Git。

## SDK 1.0.2 追加核对（2026-11-17）

规则页提供的 `contest-harness-sdk-1.0.2.tar.gz` SHA-256 为 `c676c8beeef69cece9cbec5a633d05dbb9832eb22b6f761913f2315bd1f85133`，本地下载包核对一致。官方 SDK 的 `tests.test_sdk`、`tests.test_contract_regressions`、`tests.test_transport_regressions` 在 Ubuntu 24.04 / Python 3.12.3 下共 15/15 通过。保存的 A 候选经 `adapter.predict` 重载后，拿一条公开验证样本的输出交给 SDK 1.0.2 的 `normalize_output("classification", ...)`，通过六个标签、有限区间分数和唯一最高分校验；该行六个分数之和为 1。A 基线 9/9、新头 2/2、A 任务 11/11 亦重新通过。这只是 SDK 输出合同的局部检查，不等于公共 `describe/train/predict` 全链或赛事宿主验收。

补传脚本 `experiments/upload_final_swanlab.py` 显式关闭 SwanLab 0.10.5 的终端、Git、运行环境、依赖、硬件及监控自动采集，上传获准指标、配置与摘要。2026-11-17 再次尝试时仍因 `No route to host` 退出码 1；本次 2026-11-18 补传已完成，原失败尝试保留为历史。公共网络、SDK、镜像与平台提交由队长负责。

## 2026-11-18 交付复核

重新加载主候选、仅 MLP 消融、头加 MLP 消融、第二道头四个保存模型，逐项校验完整父/候选 SHA、训练/验证摘要及公开 Accuracy/Macro-F1；均与历史 training.json 相符。主候选相对实际父 +0.005755 达标，两个消融分别 -0.006618、-0.000863，均保留父模型。追加第二道头相对 `c28f58da…25b29a` 的 +0.002924 未达逐轮 +0.005，具体结论见 [追加研究](within-sensor-improvement.md)。

现有测试在 Ubuntu 24.04 / Python 3.12 / NumPy 1.26.4、请求单 BLAS 线程下重跑。A 基线 9/9，A 任务 11/11，Issue #4 的 2/2，第二道头 1/1，共 **23/23**；`check_adapter.py a-gas` 通过。五条命令退出码均为 0，无跳过。测试日志保存在 Git 忽略的 `runs/final-delivery-check-0.log` 至 `-4.log`，汇总为 `runs/final-delivery-checks.json`。

补传脚本支持四条独立实验与 `--dry-run`，每次上传前从实际保存模型重算逐类指标、混淆矩阵及双向误判率。真实训练日期按 Asia/Shanghai 命名，保留原 created_at，历史源码完整摘要作为执行代码依据；旧实验补传不冒充新训练。head-only 无逐 epoch 曲线，消融只使用原 history 中实际存在的 loss 和公开指标。完成 SDK 上传后保存本地回执，重复执行跳过已有回执的相同检查点，匿名访问状态单独核验。

队长的 SDK r8 已接入乙烯头和可选第二道头。平台运行 `806b7a62036fb9433c7ad0e859f7f630` 的 A 第 2 轮 `fit_ethylene_head` 被采用，其公开 Macro-F1 0.918840→0.923908，确认该方法可经平台动作执行。该轮父文件与本节固定父文件不同，不能把两组数值当作同父复测。平台最终 A 隐藏 Macro-F1 0.841640、Accuracy 0.850184，最终采用第 10 轮候选；该记录为试运行。页面未显示镜像标签，第二道头在该运行中的具体采用情况尚未核实。

### SwanLab 补传验收

以下四条在 2026-11-18 完成补传，真实训练日期为主候选及两个消融 11 月 17 日、追加第二道头 11 月 18 日。四条上传进程退出码均为 0，均能通过无 Authorization、无 Cookie 的官方公开查询接口读取，状态均为 **FINISHED**，配置中的候选 SHA 与本地保存模型一致，公开候选 Accuracy/Macro-F1、父 Macro-F1 与重载复测一致。浏览器窗口核验持续超时，因此采用匿名 HTTP 接口复核；网页渲染未单独验收。

| 实验 | 直接父 Macro-F1 | 保存候选 Macro-F1 | 本地采用结论 | 公开记录 |
|---|---:|---:|---|---|
| 保守乙烯头，仅拟合头 | 0.923898 | 0.929653 | +0.005755，达本轮数值目标 | [主候选](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/rne389ls) |
| 仅 MLP 1 epoch | 0.923898 | 0.917279 | 退化，保留父模型 | [消融](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/fwnjh66g) |
| 乙烯头 + MLP 1 epoch | 0.923898 | 0.923035 | 退化，保留父模型 | [消融](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/amwrk9mj) |
| 追加传感器内部头 | 0.929653 | 0.932577 | +0.002924，未达单步采用目标 | [追加研究](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/jeneyndr) |

FINISHED 表示上传记录完成。主候选的数值目标、SDK 本轮采用、正式评测结果各按对应证据记录。旧 run、原检查点和原训练报告保留。补传 SDK 安装在成员 A 的忽略目录 `runs/record-deps`，通过显式 PYTHONPATH 使用，未增加正式训练或容器依赖。
