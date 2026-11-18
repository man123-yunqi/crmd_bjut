# A/B/C 成员更新整合记录（2026-11-17）

## 1. 实际整合范围

在 `feat/sdk-workspace-v2` 上保留原有未提交的 SDK 工作，仅将三个成员任务目录从此前集成版本更新到最新远端版本：

| 任务 | 原版本 | 最新版本 | 任务目录更新文件数 |
| --- | --- | --- | ---: |
| A | 854c823 | 2542780dcc0ee24d074757a9f57108b47ab91a5e | 5 |
| B | 9719ed9 | ef72d4755f8c069a8391bb43eafdf18ba8811478 | 4 |
| C | 820a2e0 | f8b31dc96310d3b6f4df607e5f27036d93eb06e4 | 9 |

应用前已核验每个待更新任务文件与原集成版本一致，保存原字节及补丁，应用后逐文件比对新远端内容。没有将成员分支上的公共配置覆盖队长工作区，没有 reset/clean，也没有提交或推送。

备份、补丁及准确清单：`.tmp-tests/abc-integration-3zujkfm8/`。

### 成员更新摘要

- A：源训练乙醇/乙醛不足各 20 条时不拟合新 pair-head，有头父模型保留旧头；新增跨轮、混淆方向、成组漂移测试与完整负结果。
- B：区分真实父状态、迁移和训练初始状态；校验 asym / weight_decay；处理自定义 profile 宽度冲突；外部官方制包测试有理由条件跳过；完善复现说明。
- C：新增固定 batch 的精度—时间—高估风险对照、三轮续训/拒绝链及失败夹具，保留 0.001 / 100 epoch 主配置。

## 2. 队长公共层对齐

- `harness/_worker.py`：分类诊断新增按真实类分组的完整预测混淆计数。
- `harness/actions.py`：pair-head 改为检查真实 `Acetaldehyde -> Ethanol` 混淆比例 >= 10%，不再把召回率下降等同于该特定混淆。缺统计或统计不一致时拒绝启用；支持阈值等号。
- `harness/config.py`：对应默认阈值改为 `pair_head_min_confusion=0.1`。
- `configs/harness-c.member.json`：本地 CLI 基准学习率显式改为 0.001，与 SDK 一致；lower_lr 为 0.0005。
- `tests/test_harness.py`：覆盖错分其他类、10% 边界、低 support、缺少/无效计数。
- `scripts/integration_live.py`：准备真实 PyTRiO 单候选策略联调与 SwanLab 聚合记录；默认不执行付费请求，显式 `--execute` 最多三任务共六次模型请求，另需 `--publish-swanlab` 才公开发布；不会访问赛事接口。
- `tests/test_integration_live.py`：模型选择必须属于允许列表，必须给出理由，拒绝候选不能被模型越权选中；测试不联网。

正式 SDK 的宿主模型 RPC 路径不变，正式容器仍不直连 PyTRiO 或 SwanLab。PyTRiO/SwanLab 本地联调与赛事宿主的真实调用回执不是同一回事。

## 3. 本次真实回归

环境：WSL Ubuntu-22.04，Python 3.12.16 / NumPy 1.26.4，单 BLAS 线程。

| 套件 | 本次结果 |
| --- | --- |
| 公共测试（含新增联调选择校验） | 41 通过 |
| A 专项 | 11 通过 |
| A 基线 | 9 通过 |
| B 基线 | 10 通过、2 跳过 |
| C 专项 | 16 通过 |
| C 基线 | 9 通过 |
| 三任务适配器 | 3 项检查通过 |

共 98 项单元/专项测试：96 通过、2 跳过，另有 3 项适配器检查。B 跳过的是依赖仓库未提供的官方 `scripts.package_baselines` 的两个制包测试，不当作通过。此前结构冲突的失败已不再复现。完整输出在整合证据目录各 `*.log`，最后公共结果为 `project-final.log`。

## 4. 两轮完整公开数据实际续训

由于外发权限拦截（见下一节），独立完成不调用模型服务、不上传云端的本地训练，操作员预先指定两轮分别为 retrain / retrain_lower_lr。不能将这些动作伪称为 PyTRiO 决策，也不把同一份公开数据称为不同私有批次。

结果目录：`workdir/abc-local-integrated-0h251h7m/`。

| 任务 | 指标 | 初始父模型 | 第一轮候选/决定 | 第二轮候选/决定 | 最终选中 |
| --- | --- | ---: | --- | --- | ---: |
| A | Macro-F1，越高越好 | 0.714030 | 0.918840 / accept | 0.923898 / accept | 0.923898 |
| B | RMSE，minutes，越低越好 | 681.1598 | 648.0311 / accept | 623.2365 / accept | 623.2365 |
| C | RMSE，cycles，越低越好 | 52.86857 | 51.07364 / accept | 50.75988 / reject | 51.07364 |

- A 两轮 lr=0.003 / 0.0015，每轮 3 epoch。
- B 两轮 lr=0.001 / 0.0005，每轮 120 epoch，hidden96 / log1p / weight_decay0.001，asym1。第二轮不是此前相同 lr=0.001 的 608.6577 方案；本次 623.2365 **并未超过该历史公开结果**，不能据此替换主方案。
- C 两轮 lr=0.001 / 0.0005，每轮 100 epoch；第二轮仅改善 0.61%，不足 1% 门槛，因此保留第一轮。
- 原始父检查点摘要均未改变。每轮真实候选、训练历史、门禁与最终所选模型保存在各任务状态和 decisions.jsonl。
- 这是本地公开数据结果，不是赛事分数，不证明隐藏泛化提升。

## 5. PyTRiO 与 SwanLab 的真实完成状态

### 真实联调已完成（此前的 Auto 拦截已解除）

队长切换出 Auto 后授权继续，2026-11-17 17:21–17:23（北京时间）完成本地真实联调。调用 `Qwen/Qwen3.8-27B` 共 **6 次**，每任务诊断和最终选择各一次；输入 **3,581 tokens**、输出 **340 tokens**，合计 **3,921 tokens**。没有额外重试或赛事试运行。

| 任务 | 模型实际选择的动作 | 原始父指标 | 候选/选中指标 | 门禁与决定 | SwanLab 新记录 |
| --- | --- | ---: | ---: | --- | --- |
| A | retrain，lr=0.003，3 epoch，守卫允许 pair-head | Macro-F1 0.714030 | 0.918840 | accept | [if41t4p4](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/if41t4p4) |
| B | retrain，lr=0.001，120 epoch，hidden96/log1p/weight_decay0.001 | RMSE 681.1598 | 648.0311 | accept | [fpi0odqp](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/fpi0odqp) |
| C | retrain_lower_lr，lr=0.0005，100 epoch | RMSE 52.86857 | 51.28408 | accept | [ymvvh6s4](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/ymvvh6s4) |

每个任务均从固定原始父模型开始，候选通过门禁后由真实模型在允许列表中选择；每个选中模型完成 3 条本地预测检查，所有原始父 SHA 均未改变。B 训练报告如实显示父状态 steps=825/epochs=15/hidden24/identity、加宽与 log1p 两项迁移、本轮 Adam 初始 steps=0/最终6600，没有将迁移伪称为完整优化器续训。

**不能将本次联调称为新的最优方案**：A 0.918840 低于本地两轮 0.923898；B 648.0311 未超过历史两轮 608.6577；C 0.0005 的 51.28408 不及 0.001 主配置的 51.07364。因此不自动替换主配置或此前更好的候选。本次证明真实 PyTRiO 策略调用、训练、门禁、选择与记录链路可用，不证明隐藏泛化提升。

模型解释也不是测量事实：C 的解释称降低学习率可缓解高估风险，但本次并未单独测量该候选的高估尾部，不能将此假设当作已验证结论；target:high 的高 RMSE 本身也不能确定误差方向。A 所谓“无组别退化”只在当前门禁已检查分组范围成立，小 support 甲苯仍纳入整体 Macro-F1，但分组门禁跳过，不能泛化为所有类别都更好。B 的中目标分组 RMSE 实际上升约 1.84%，仍在 5% 容忍范围，不称为各组全部改善。

### 云端上传与匿名访问已核验

SwanLab SDK 对三条记录分别返回 Upload complete；随后独立读取云端清单，三条均为 **FINISHED**，团队总数由 25 增至 **28**。再次使用无登录上下文访问三个新链接，均 HTTP 200、显示对应实验名、“完成”和指标目录；对应匿名实验详情 API 也均返回 200。

实际记录：`workdir/abc-live-20261117-2542780-ef72d47-f8b31dc/`，含每任务 `report.json`、`model-calls.jsonl`、候选检查点和真实训练历史。云端核验清单为 `.tmp-tests/abc-integration-3zujkfm8/swanlab-ledger-live.md`，匿名访问证据为该目录的 `live-public-verification.json`。

### 先前离线记录仍保留，不与真实联调混用

此前 Auto 拦截期间生成的三个 SwanLab 离线 ID：A `ud36gddo`、B `2xha78d8`、C `xvgllmby`，位于 `workdir/abc-local-integrated-0h251h7m/swanlab-offline/`，仍未上传。这些记录明确标记 operator-actions、model_calls=0；新云端三条才是 real-pytrio 联调，不将两者重复计数或混写。

## 6. 外发边界与后续限制

本次按授权发送给 PyTRiO 的只有任务代号、聚合公开验证指标和类别混淆计数、白名单动作及超参数、门禁与候选测量。SwanLab 记录包含实际曲线、超参数、选择理由、源码/父/数据 SHA256 与调用用量。没有上传原始样本、权重、API Key 或源码正文；源码/Git、环境和终端自动采集均关闭。

按队长要求，主动修改的项目文件、实验输出、SwanLab 运行目录及子进程 HOME/XDG 缓存/临时目录全部位于 E 盘；未主动修改 C 盘配置或项目文件，既有凭据只读并在内存传给子进程，不重新保存凭据。

本次六次调用已用完预设联调预算。再次运行应使用新的输出目录、重新确认实验目标，不覆盖现有证据或自动扩大搜索规模。

本次没有重建/导出新镜像或材料 ZIP；`dist/sdk-v2-b-9719ed9/` 仍是此前上传平台的旧冻结快照，不包含本次 A/B/C 更新。没有重新上传赛事平台、没有第二次试运行或正式评测、没有 Git commit/push。现有平台失败仍待管理员日志；本地真实服务联调通过不等于赛事宿主失败根因已解决。

## 7. 后续模型指导优化：真实执行与云端核验完成

队长要求用真实 PyTRiO 指导进一步训练，而非仅验证联调。重新 fetch 后，三个成员分支仍为第 1 节版本；再次逐文件核验 18 个更新文件与远端一致，并核对上次三份真实联调报告中的 baseline/harness 源码摘要，全部匹配，确认上次实际使用的确为更新后的代码。

本次将 `scripts/integration_live.py` 扩展为显式父检查点、最多每任务 4 轮的优化流程，每轮至多两次真实 PyTRiO 请求；模型接收此前动作、测量和门禁拒绝原因，同一父模型不重复选择已试动作。候选未通过原门禁则保留父模型，模型选择 keep 则提前结束该任务。增加有限的低学习率、延长训练及均衡采样/正则化/大 batch 白名单选项，不允许模型生成任意命令。没有修改主配置或正式 SDK 动作范围。

已用当前成员代码重新评估优化起点：A Macro-F1=0.9238978714953943、B RMSE=608.6577192639529、C RMSE=51.07364086724177，均与历史记录一致。父摘要、逐任务完整复测及源码核验证据在 `.tmp-tests/abc-optimize-lqoyd46d/`。新增优化流程及真实流程拒绝候选保护测试后，最终公共测试本次实跑 **46 项全部通过**；不据此声称重新执行了全部成员专项测试。

首次执行曾被 Auto 外发检查拦截，未产生调用；队长随后退出 Auto 并明确授权，2026-11-17 18:00–18:04（北京时间）实际完成 **16 次真实 PyTRiO 请求**，输入 13,173、输出 1,107，合计 **14,280 tokens**。八轮决策包含 **5 次真实候选训练和 3 次 keep**；A 首轮即 keep，B 两次训练后 keep，C 三次训练后 keep，没有为了凑满预算强行执行剩余轮次。PyTRiO 请求未自动重试；SwanLab 认证曾超时重试一次，最终上传完成，不是额外模型调用。

| 任务/轮次 | 千问选择 | 候选主指标 | 门禁/最终选择 | SwanLab |
| --- | --- | ---: | --- | --- |
| A/1 | keep | 无新候选 | 保留 Macro-F1 0.923898 | [vkx7i3oj](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/vkx7i3oj) |
| B/1 | lr=0.0005，120 epoch | RMSE 618.6991 | 比父 608.6577 恶化 1.65%，reject | [sg0tum7b](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/sg0tum7b) |
| B/2 | lr=0.0003，120 epoch，weight_decay=0.003 | RMSE 640.3132 | 恶化 5.20%，中目标组恶化 11.35%，reject | [swpz142c](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/swpz142c) |
| B/3 | keep | 无新候选 | 保留 RMSE 608.6577 | [zt1lh63f](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/zt1lh63f) |
| C/1 | lr=0.00025，100 epoch | RMSE 50.81766 | 比父 51.07364 改善约 0.50%，未达 1%，reject | [59wkuxrr](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/59wkuxrr) |
| C/2 | lr=0.0005，100 epoch，batch=1024 | RMSE 50.95026 | 改善约 0.24%，未达 1%，reject | [9vg7n0gy](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/9vg7n0gy) |
| C/3 | lr=0.0003，150 epoch | RMSE 50.84923 | 改善约 0.44%，未达 1%，reject | [sghpive8](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/sghpive8) |
| C/4 | keep | 无新候选 | 保留 RMSE 51.07364 | [5t2gcc49](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/5t2gcc49) |

**本次没有得到通过门禁的新模型**，不得表述成 A/B/C 都重新训练或主方案已提升。C 最好新候选 50.81766 也未超过此前被拒的 50.75988。A 的 keep 理由是模型判断，不是证明所有其它训练方法都无效；B 首轮理由声称历史 lr=0.001 续训持平，但本轮输入未提供该测量，不应将这句模型解释当作事实。三任务原父摘要不变，每轮所选模型 3 条预测检查通过，最终选中检查点用当前代码复测仍与起点一致。

八条新云端实验的 SDK 均提示 Upload complete；独立、未登录访问每条实验详情 API 均 HTTP 200，slug 匹配且 state=FINISHED。只读拉取团队清单确认总数由 28 增至 **36**，其中队长 14 条。包括三条无训练的 keep 决策记录，不能把八条记录算成八次训练。未额外进行本批浏览器页面可见性核验。

结果位于 `workdir/abc-optimize-lqoyd46d/`，各轮保留报告、真实调用 ID/usage、训练历史和候选；`best-models.json` 指向最终保留的原模型，不覆盖原文件。独立复核汇总为 `.tmp-tests/abc-optimize-lqoyd46d/optimization-verified.json`，八条匿名云端响应为同目录 `cloud-*.json`。

后续不继续重复低学习率/增 epoch 搜索，也不降低门槛来制造成功；如需更深入优化，应先确定新的训练目标和可验证假设，尤其 A 稀少类稳定性、B 训练/验证目标分布差异及 C 高 RUL 低估问题。所有主动写入仍在 E 盘，无 Git commit/push、镜像重建或赛事运行。

## 8. 封闭候选池批量搜索：66 次训练完成，0 个通过门禁

队长要求继续用真实 PyTRiO 指导训练、不节省额度。为此新增 `scripts/optimize_search.py`：由脚本**枚举**每任务 12–18 个候选（epochs、learning rate、batch、以及各任务训练器已支持的 `--hidden/--log1p/--weight-decay/--asym/--pair-head/--input-noise/--sampling`），模型只能从这些键中点选，每轮至多 3 个，返回空列表即表示停止；模型不得生成任意命令。外部候选池文件同样按白名单校验（epochs 1–300、lr (0, 0.01]、batch ∈ {64,128,256,512,1024}、flag 白名单、`--pair-head` 仅 A），任一不合法即整体拒绝。

每个候选从固定父检查点续训，训练后先校验父摘要未变，再用当前成员代码评估主指标与分组门禁；通过才替换父模型并写入 `best-models.json`，否则保留父模型并把拒绝原因反馈给下一轮。每候选单独 `report.json`，每次模型调用记录 `response_id/usage/elapsed`。门禁参数未做任何调整。

### 批次与真实结果

五个批次（`workdir/abc-search-*/`）共 **66 次真实训练完成并测量、1 次被训练器拒绝**，全部未通过门禁：

| 批次 | 任务布局 | 最好候选 | 结果 |
| --- | --- | --- | --- |
| `abc-search-hb52zhre` | A 8 / C 1 | A lr .003 / 6ep | Macro-F1 **0.9260866**（+0.0022，门槛 +0.005） |
| `abc-search-w7__fyp0` | A/B/C 各 6 | 见下 | 均未达门槛 |
| `abc-search-bho6sav6` | A 9 / B 8 / C 6 | 见下 | 均未达门槛 |
| `abc-search-wt012zvq` | C 9 | C lr .001 / 100ep / b128 | RMSE 50.7594（+0.62%） |
| `abc-search-cno6587n` | A 3 / B 2 / C 2 | C lr .0005 / 100ep / b64 | RMSE **50.7106**（+0.71%） |

按任务汇总的最佳值与门槛差距：

- **A**：最好 `0.9260866433675653`（父 `0.9238978714953943`，绝对 **+0.00219**，需 +0.005）。提高学习率到 .006 或延长到 10 epoch 均回落；`batch=64` 降到 0.9211；`batch=256` 仅 +0.0006~+0.0007。类别均衡采样与训练期加噪在本轮都未带来额外收益。
- **B**：最好 `607.859677901023`（父 `608.6577192639529`，**+0.131%**，需 +1%）。Net2Net 加宽到 128 反而恶化 **2.95%–3.01%**，其中一个候选还让 target:mid 组恶化 5.35%，超出 5% 分组上限；`--hidden 64` 被训练器直接拒绝。
- **C**：最好 `50.71058909486404`（父 `51.07364086724177`，**+0.711%**，需 +1%）；`50.75938015296717`（`lr .001 / 100ep / b128`）次之，`50.759876880091504`（`lr .0005 / 100ep`，默认 batch 256）第三；延长到 250 epoch 反而恶化 0.38%。批量搜索里 C 的收益集中在"更小 batch + 较低学习率"，但仍在门槛之下。

### 三个真实缺陷（已修复并加回归测试）

1. **候选目录未递归创建**：`round-XX/cN-<key>` 是两级新目录，`mkdir()` 未带 `parents=True`，`optimize_search` 与 `integration_live` 各出现过一次整批失败；已修复并在 `tests/test_optimize_search.py` 中固化。
2. **`--pair-head` 泄漏到 B/C**：`pair_head_ok` 初值为 `True` 且拼接时未按任务判断，导致 B/C 训练器 argparse 退出。该批 9 次模型调用选出的候选 **0 次训练成功、0 条云端记录**。现已改为仅 A 且在守卫允许时才附加，并有专门测试。
3. **`batch_size` 从未传参**：`harness/baseline.py` 原先没有 `batch_size` 形参，标着 b64/b128 的候选实际跑默认 batch。修复后逐份报告比对 `action.batch_size` 与 `training_configuration.batch_size`：**仅 `hb52zhre/A-lr003-e10-b64` 一条**标签为 64、实际为 128（该结果本来就更差，不构成对结论有利的偏差），其余一致。

### 成本与记录

本轮搜索共 **39 次真实 PyTRiO 调用、88,480 tokens**；连同此前联调 6 次与优化 16 次，本地累计 **61 次调用、106,681 tokens**。训练在 8 线程本机 CPU 上进行，与官方容器单线程环境不完全等价（线程数改变浮点累加顺序），因此这些数值只能用于候选间比较，不等于平台成绩。

五个批次新增 **65 条 SwanLab 记录**，逐条用 SDK 只读接口读取状态，**全部 FINISHED**；其中 `hb52zhre` 的 C 候选 `50.75988` 那次训练没有上传记录。云端总数由 36 增至 **101**。全量 ID 清单在 `.tmp-tests/abc-search/cloud-check.json`，本地报告与候选检查点在各自 `workdir/abc-search-*/` 下，父模型文件未被覆盖。

### 结论

**没有任何候选通过门禁，三个任务的交付模型仍是 A `0.9238978714953943`、B `608.6577192639529`、C `51.07364086724177`。** 66 次从同一父模型出发的超参邻域搜索已经在学习率、epoch、batch、weight decay、非对称损失、加噪、类别均衡和加宽上覆盖了训练器支持的全部维度，最好成绩分别只到 +0.22%、+0.13%、+0.71%。这不是调参不够，而是这些维度的边际收益已耗尽；继续同类搜索预计不会跨过 +0.005 / +1% 的门槛。若要真正提升，需要结构或特征级改动（A 的成对相对响应特征与稀少类处理、B 的训练/验证目标分布差异与分组误差、C 的高 RUL 尾部），并先明确可验证假设和对应门禁，而不是再加一轮超参搜索。没有修改门禁，没有用未通过检验的候选替换主模型。
