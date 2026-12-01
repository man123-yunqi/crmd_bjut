# 任务 A · V6 续训触发与等价提速

保留 V6 回放权重作为交付基准。固定 3 epoch 的末轮验证模式通过本地等价验收。受控短训在一个累计数据代理阶段通过公开和独立留出检查，外部诊断出现退步，保留候选供分析。类别均衡回放的三组同父对照均未通过原门禁。

## 版本与数据

- V6 源码基准 `450dd643abba1f203e3d19021671cf131aca8b32`。当前成员分支 `member2/a-formal3-replay` 的起点为 `314fb235ed06452be72f39e09e8343501014c0eb`。
- V6 第 2 轮本地回放权重位于 `.tmp-tests/v9-member2/smoke-final/offline-candidate-2-1/checkpoint.npz`，SHA-256 为 `636defedd876ecac58c2e6881b4e29a2b2cebfa2587404904860dce5c4aab5a1`。1,244 条初始公开验证上准确率 **0.977492**，Macro F1 **0.923908**，乙醇召回 **157/164**，甲苯召回 **5/5**。
- 初始官方包 `cpu-a-guide-20261110-v1` 中的 445 条训练数据 SHA-256 为 `c724014feb2c968d144e167f4997d2ad2125df3825abf4306c9c87c8f08de6c0`。公开验证 SHA-256 为 `6be1370388bf67d017f7426a51e149a65baf9bc1186f5f41f6731ce5006ffbee`。
- 核对过 V9 正式和 V10 企业赛试运行的选模记录。实际第 7、8、9、10 轮的授权训练与公开验证 JSONL、进入该轮的父产物及其摘要仍缺失。还缺 V10 运行镜像摘要与实际代码、配置和权重的绑定记录。现有回放模拟按内容去重后的更新机会，平台逐轮指令和训练数据待真实快照复验。

## 等价提速

`baselines/train.py` 的可选参数 `--final-validation-only` 用一次 `Model.fit` 运行固定 epoch，复用训练归一化。保留训前和最终全量验证、中间真实 epoch 损失与步数。中间未执行的验证以 JSON `null` 保存。现有调用继续按每个 epoch 验证，便于队长做独立集成验收。

用验证过的 V6 回放父模型、同一训练/公开验证文件、seed 42、学习率 0.003、batch size 128。4 核、8 GiB cgroup、单 BLAS 线程，WSL2 Ubuntu 22.04、Python 3.10、NumPy 1.26.4，两个模式分别运行 7 个独立进程，交替执行。计时包含本地训练入口涉及的数据读取、训练、验证和工件保存。表内格式为中位数 [最小值, 最大值]。

| 指标 | 每 epoch 验证 | 固定末轮验证 |
| --- | ---: | ---: |
| 训练和内循环验证，秒 | 0.01925 [0.01775, 0.04836] | 0.00823 [0.00776, 0.00874] |
| 训练入口墙钟，秒 | 0.73057 [0.68167, 0.81019] | 0.64053 [0.61414, 0.70759] |
| 训练入口进程 CPU，秒 | 0.49774 [0.47083, 0.54142] | 0.47500 [0.45686, 0.49218] |
| 进程峰值内存，MiB | 51.59 [51.30, 52.02] | 51.46 [51.10, 52.04] |

墙钟中位数下降 **12.3%**，CPU 中位数下降 **4.6%**。内存范围重叠。14 次训练的 epoch 损失、最终 104 步 Adam 状态、检查点文件和重载后的六类概率一致。从 `450dd643` 导出原版训练 CLI 后复核，原版和优化 CLI 的候选文件逐字节相同，SHA-256 均为 `e070d4cb6421abf2ebb73f0a513fc7978306390cb828e8679739926db583bfd2`。公开概率字节 SHA-256 为 `5290504b5dff137b23741a66276702f0f413cbaa96e934a084303f13c3ac9f08`。

两个模式的候选准确率均为 **0.976688**，Macro F1 均为 **0.923762**，同样被 **+0.005** 原门禁拒绝。提速适用于这条训练路径，V6 父权重仍为保留产物。云端 Token、候选上传、资源排名需要由队长的全流程测量确认。

## 受控短训

按类内原顺序将起始训练文件分成十块。每类前五块训练初始代理父模型，第六到第八块作为三次到达，第九到第十块共 86 条作为独立留出。模拟传感器增益改变，固定对数增益幅度 0.4、0.55、0.7，训练增益种子 100–102，公开与留出诊断种子 200–202。留出包含原样和三种固定扰动视图。训练过程只使用允许的训练侧数据。公开验证作为触发和门禁证据，独立留出只用于验收。独立数据与拟合、门禁数据按特征内容核对无交集。

候选触发需要至少 20 条内容去重后的新训练样本，且当轮至少一个有 20 条验证支持的类别召回低于 0.50，或同一父模型相对上一验证快照的该类 F1 下降至少 0.10。前一快照类支持不足时，仅使用当轮低召回条件。特征 PSI、近似 KS 和标签总变差写入诊断。预算同时允许才开放一次原有 3 epoch 普通续训。强父加弱类下跌时，有效动作仍为普通续训，可供队长验证乙烯头替换优先级。

| 训练日程 | 代理轮次 | 新训练行 | 同轮公开 Macro F1，父 → 短训 | 决策 |
| --- | ---: | ---: | ---: | --- |
| 累计 | 2 | 44 | 0.618061 → 0.408172 | 拒绝 |
| 累计 | 4 | 44 | 0.683252 → 0.707431 | 代理公开采用，四个留出视图均通过 |
| 累计 | 6 | 44 | 0.756523 → 0.735644 | 拒绝 |
| 仅当前 | 2 | 44 | 0.618061 → 0.647030 | 拒绝，准确率和多个类 F1 下降 |
| 仅当前 | 4 | 44 | 0.683252 → 0.678675 | 拒绝 |
| 仅当前 | 6 | 44 | 0.754244 → 0.737625 | 拒绝 |

两种日程共六个重排并改名的重复轮次识别为零新增。累计日程从第 2 轮首次触发并尝试，到第 4 轮首次通过门禁。四个代理阶段等权平均公开 Macro F1 为 **0.697881 → 0.704495**，最差阶段 **0.618061**。累计第 4 轮同时改善公开准确率 **85.93% → 86.58%**，乙醇召回 **3/164 → 8/164**，甲苯召回 **4/5 → 5/5**。公开甲苯支持只有 5 条。干净独立留出准确率 **94.19% → 95.35%**、Macro F1 **0.950767 → 0.961099**，乙醇召回 **15/18 → 16/18**，甲苯 **14/14 → 14/14**。同一留出集的三种固定增益视图上所有预测类别指标与父模型持平。

观察到旧类退步后，在累计快照内用固定 seed 对四分之一的历史位置做均衡重采样。新增样本全部保留，总行数、更新步数、父模型、验证集、原有校正头策略和 3 epoch 参数相同。三次公开 Macro F1 为 **0.460898、0.688137、0.720758**，均未通过原门禁。该方案仅作消融。每个候选在公开集与所有留出视图均复查了保存重载概率一致性。

### 冻结模型外部诊断

代理第 4 轮候选冻结后，在 UCI batch 3–10 上评估。归档 SHA-256 为 `91e8f466f202e7a093d657673ce47311c3e90416f7df3057966058961c351fe4`。仅用 batch 1–2 的特征一致性核对标签映射。外部批次未进入拟合、触发或参数选择。

相对同父，八个批次中五个 Macro F1 下降。Batch 5 从 **0.491227** 降至 **0.476452**，准确率从 **54.31%** 降至 **52.28%**。Batch 6、7 的甲苯正确数从 **5/467 → 9/467** 和 **4/568 → 16/568**，召回仍低。按各项不得下降的要求，不提交该权重替换 V6。

## 五项验收状态

| 项目 | 本地可确认的证据 | 平台待确认 |
| --- | --- | --- |
| 漂移综合 | 累计代理均值上升，外部多批退步 | 真实八阶段及同阶段基线、参考 F1 |
| 最差阶段 | 累计代理最差公开 F1 持平 | 各真实阶段的标准化增益 |
| 恢复速度 | 代理第 2 轮首次尝试，第 4 轮首次通过 | 是否能由 V10 第 8 轮提前到第 7 轮 |
| 稳定性 | 通过候选的四个独立留出视图无退步，外部诊断出现退步 | 正式历史最低保持率 |
| 资源 | 等价训练入口墙钟和 CPU 中位数下降 | 团队运行完整资源成本与冻结效率排名 |

## 复现与产物

```bash
# 仓库根目录。选择各自的新输出目录。
public='竞赛训练包/cpu-a-guide-20261110-v1/public'
parent='.tmp-tests/v9-member2/smoke-final/offline-candidate-2-1/checkpoint.npz'
export BASELINE_CPU_THREADS=1
python3 -B tasks/a-gas/experiments/controlled_resume.py "$public" tasks/a-gas/runs/repro-cumulative --proxy cumulative --compare-balanced --v6-parent "$parent"
python3 -B tasks/a-gas/experiments/controlled_resume.py "$public" tasks/a-gas/runs/repro-current --proxy current --v6-parent "$parent"
python3 -B tasks/a-gas/experiments/benchmark_fixed_epochs.py "$public" "$parent" tasks/a-gas/runs/repro-fixed-epochs --repeat 7
cd tasks/a-gas
PYTHONPATH=experiments python3 -B -m unittest test_task test_issue4 test_log_mlp_head test_panel_head test_within_sensor_head test_controlled_resume
python3 -B -m unittest discover -s baselines/tests
```

本次交付范围内 **34 项测试通过**，包含 6 项触发回归。工作区在实验期间另有并行新增的 `test_v10_trigger.py`，整目录发现测试时该文件有一例缺少 `package_root` 的错误。上面的命令固定了本次验收范围。性能基准的 cgroup 运行参数为 `AllowedCPUs=0-3` 和 `MemoryMax=8G`。代理回放输出含训练数据摘要、六类 F1、召回、支持数、混淆矩阵、逐轮用时、门禁、候选和选中权重摘要。本地原始产物在 `runs/v6-fixed-epochs-20261129/`、`runs/v6-source-equivalence-20261129/`、`runs/controlled-balanced-20261129/` 和 `runs/controlled-current-final-20261129/`。

累计代理候选 `runs/controlled-balanced-20261129/candidate-04.npz` 的 SHA-256 为 `67399e10c4bd36b7ea0f8ee66e0ca9b73ec9d91b0be42319e3b1229029048f71`。其代理父 SHA-256 为 `1310bda42f02c3d995449649bc843a38f215f727f71bcb45ee6ba750a435657d`。

真实授权快照可通过 `controlled_resume.py manifest.json NEW_OUTPUT --manifest` 运行。清单以自身目录为相对路径根，包含 `parent`、`parent_sha256`，以及顺序排列的 `rounds`。每轮包含 `train`、`validation`、`train_sha256`、`validation_sha256` 和预算布尔值 `can_train`。独立留出用 `holdouts` 名称映射至 `{path, sha256}`。摘要使用 `sha256:` 前缀。若要逐轮核对真实 V10 父权重，可用每个真实父和其前一轮验证快照分别发起一次同父回放，再和平台已记录的实际动作并列。

清单入口用官方起始训练包的两份代理快照冒烟成功，核对了初始父摘要、快照摘要、44 条新数据和候选拒绝的记录。

任务依据为 [Issue #11](https://github.com/man123-yunqi/crmd_bjut/issues/11) 和 [11 月 28 日补充任务书](https://github.com/man123-yunqi/crmd_bjut/issues/11#issuecomment-7239611710)。分离训练侧开发、公开门禁与独立验证参考了 [DomainBed](https://arxiv.org/abs/2007.01434)。历史样本回放作为单项对照参考了 [Experience Replay for Continual Learning](https://proceedings.neurips.cc/paper_files/paper/2019/file/fa7cdfad1a5aaf8370ebeda47a1ff1c3-Paper.pdf) 的稳定性与适应性比较。现有 NumPy 训练栈即可运行。
