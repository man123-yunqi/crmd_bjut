# 成员任务书（最终执行版）

> 智训引擎赛道 · 校赛材料与平台提交截止 **11 月 18 日 17:00**
> 仓库：<https://github.com/man123-yunqi/crmd_bjut>
> 成员硬截止：**11 月 16 日 18:00**（之后不再接收新实验）

---

## 0. 全员必读

### 0.1 我们在做什么

交付一套无人干预的 Harness：检测漂移 → 诊断原因 → 做实验 → 评估效果 →
决定上线或回滚。A/B/C 是 Harness 管理的三个 CPU 工业模型任务。
评分对象是续训后的工业模型；Harness 调用 PyTRiO 千问模型做分析和决策。

### 0.2 分工

| 成员 | 分支 | 目录 | 任务 | 主指标 |
| --- | --- | --- | --- | --- |
| 成员 2 | `feat/a-gas` | `tasks/a-gas/` | A 气体识别 | Macro-F1 |
| 成员 3 | `feat/b-bearing` | `tasks/b-bearing/` | B 轴承 RUL | RMSE / MAE |
| 成员 4 | `feat/c-engine` | `tasks/c-engine/` | C 发动机 RUL | RMSE / NASA 分数 |
| 队长 | `feat/harness` | `harness/`、`configs/`、`docs/` | Harness、镜像、整合、提交 | — |

### 0.3 第一次使用（每人一次）

```bash
git clone https://github.com/man123-yunqi/crmd_bjut.git
cd crmd_bjut
git checkout feat/你的分支
source ~/.venvs/aiplus/bin/activate
bash scripts/setup_member_task.sh 你的任务
python scripts/check_adapter.py 你的任务
```

`setup_member_task.sh` 会自动切分支、链接训练包、复制官方 `baselines/`、
初始化 Harness。训练包不在仓库根目录时加 `--packs /path/to/竞赛训练包`。

### 0.4 每天的命令

```bash
# 拉取最新
git pull --rebase origin feat/你的分支

# 自检
python scripts/check_adapter.py 你的任务

# 提交（只加自己的目录）
git add tasks/你的任务
git commit -m "feat(a): 说明改了什么"
git push origin feat/你的分支
```

### 0.5 禁止事项

- 不提交数据、模型权重、`.env`、`workdir/`
- 不修改别人的 `tasks/` 目录
- 不修改 `harness/`、`configs/`、`docs/`，需要改先找队长
- 不直接向 `main` 推送
- 不使用 PyTRiO 之外的模型或外部 API，不使用 Embedding 模型

### 0.6 SwanLab 记录模板

每个实验都要有公开链接。在实验脚本里这样包一层：

```python
import swanlab

run = swanlab.init(
    project="industrial-self-evolution",
    workspace="crmd_bjut",
    experiment_name="20261115_成员2_p10_gas-baseline_v1_none_s42",
    config={
        "hypothesis": "复现官方基线",
        "git_commit": "...",
        "dataset_version": "A-v1",
        "hyperparameters": {"epochs": 5, "learning_rate": 0.003, "batch_size": 128},
        "seed": 42,
        "environment": "Ubuntu 22.04 / Python 3.12 / NumPy 1.26.4 / CPU",
    },
)
# ... 运行训练 ...
swanlab.log({"macro_f1": result["validation_after"]["macro_f1"],
             "accuracy": result["validation_after"]["accuracy"]})
run.finish()
```

命名：`<日期>_<负责人>_<阶段>_<模型或策略>_<数据版本>_<关键改动>_<seed>`
阶段：`p00` 冒烟、`p10` 基线、`p20` 漂移、`p30` 策略、`p40` 闭环、`p50` 候选。

---

## 1. 成员 2：任务 A（气体识别）

目录：`tasks/a-gas/`　分支：`feat/a-gas`

### 1.1 任务定义

- 输入：`inputs.features`，128 维
- 输出：6 类气体
- 主指标：Macro-F1；辅助：Accuracy、混淆矩阵
- 官方基线：Macro-F1 **0.7140**，Accuracy **0.8786**

### 1.2 数据与已知难点

- 训练 445 条（批次 1），验证 1244 条（批次 2），显式漂移
- Acetaldehyde 基线 F1 = 0，模型从不预测该类
- Toluene 验证集只有 5 条
- 批次 1 → 2 存在输入漂移

### 1.3 必做实验（至少 2 轮）

建议方向，任选其二：

1. 类别重加权 / 均衡采样，提升 Acetaldehyde 和 Toluene
2. 输出层微调 + 校准（温度缩放、置信度校准）
3. 学习率与训练轮数扫描（保留最优）
4. 漂移适配（特征标准化重估、批次归一化）

每轮必须有：假设、改动、前后 Macro-F1、最差类别、SwanLab 链接。

### 1.4 交付清单

- [ ] 基线复现，SwanLab `p10` 记录
- [ ] 至少 2 轮实验，SwanLab 链接公开
- [ ] 一页漂移分析：PSI/KS + 混淆矩阵 + 少数类
- [ ] `tasks/a-gas/adapter.py` 通过 `check_adapter.py a-gas`
- [ ] 实验台账写进 `tasks/a-gas/README.md`
- [ ] 代码只提交 `tasks/a-gas/`，11/16 18:00 前推送

### 1.5 每日节点

| 时间 | 目标 |
| --- | --- |
| 11/15 12:00 | 基线进 SwanLab |
| 11/15 22:00 | 漂移分析初稿 + 第 1 轮实验 |
| 11/16 18:00 | 全部交付 |

---

## 2. 成员 3：任务 B（轴承 RUL）

目录：`tasks/b-bearing/`　分支：`feat/b-bearing`

### 2.1 任务定义

- 输入：水平/垂直双通道，共 34 维
- 输出：剩余寿命，单位分钟
- 主指标：RMSE；辅助：MAE，越低越好
- 官方基线：RMSE **681.16**，MAE **563.11**

### 2.2 数据与已知难点

- 训练 7032 条（9 根轴承），验证另外 3 根
- 必须按整根轴承隔离
- 高 RUL 区间 RMSE 约 1035，误差主要来自长寿命轴承
- 训练必须带 `configs/labels-provenance.b.json`

### 2.3 必做实验（至少 2 轮）

1. 鲁棒损失（Huber / 非对称损失）
2. 学习率与训练轮数扫描
3. 分区间建模或样本重加权
4. 轴承级归一化 / 域适配

每轮报告：前后 RMSE、MAE、高 RUL 区间误差、欠估/过估方向。

### 2.4 交付清单

- [ ] 基线复现，SwanLab `p10` 记录
- [ ] 至少 2 轮实验，SwanLab 链接公开
- [ ] 一页误差分析：按 RUL 区间、按轴承、欠估/过估
- [ ] `tasks/b-bearing/adapter.py` 通过 `check_adapter.py b-bearing`
- [ ] 标签来源声明确认，写进 README
- [ ] 代码只提交 `tasks/b-bearing/`，11/16 18:00 前推送

### 2.5 每日节点

| 时间 | 目标 |
| --- | --- |
| 11/15 12:00 | 基线进 SwanLab |
| 11/15 22:00 | 误差分析初稿 + 第 1 轮实验 |
| 11/16 18:00 | 全部交付 |

---

## 3. 成员 4：任务 C（发动机 RUL）

目录：`tasks/c-engine/`　分支：`feat/c-engine`

### 3.1 任务定义

- 输入：3 项运行设置 + 21 项传感器
- 输出：剩余循环数
- 主指标：RMSE；辅助：MAE、NASA 非对称分数，越低越好
- 官方基线：RMSE **52.87**，MAE **38.90**

### 3.2 数据与已知难点

- 训练 113,089 条，验证 23,049 条，FD001–FD004
- 必须按整台发动机隔离，不能用未来循环
- 高 RUL 区间 RMSE 约 72.9
- NASA 分数对高估更敏感

### 3.3 必做实验（至少 2 轮）

1. 非对称损失 / NASA 加权损失
2. 学习率与训练轮数扫描
3. 分区间建模（低/中/高 RUL）
4. FD 子集差异分析后的加权训练

每轮报告：前后 RMSE、MAE、NASA 分数、高 RUL 区间。

### 3.4 交付清单

- [ ] 基线复现，SwanLab `p10` 记录
- [ ] 至少 2 轮实验，SwanLab 链接公开
- [ ] 一页误差分析：按 FD 子集、按 RUL 区间、NASA 分数
- [ ] `tasks/c-engine/adapter.py` 通过 `check_adapter.py c-engine`
- [ ] NASA 分数实现与结果写进 README
- [ ] 代码只提交 `tasks/c-engine/`，11/16 18:00 前推送

### 3.5 每日节点

| 时间 | 目标 |
| --- | --- |
| 11/15 12:00 | 基线进 SwanLab |
| 11/15 22:00 | 误差分析初稿 + 第 1 轮实验 |
| 11/16 18:00 | 全部交付 |

---

## 4. 队长：整合与提交

### 4.1 核心任务

1. **Harness**：漂移检测、诊断、动作白名单、门禁、回滚（已完成）
2. **平台接口**：向邓老师确认容器入口、环境变量、挂载路径、时限、SwanLab 可达性
3. **镜像**：`bash scripts/build_image.sh` 生成 `dist/harness.tar`，4 核 8 GB 无网自测
4. **整合**：11/16 18:00 后验收、合并、跑 `integrate.py all`
5. **材料**：技术报告（≤10 页）、演示视频（≤5 分钟）、作品文档（≤2 MiB）
6. **提交**：镜像上传、新建提交版本、试运行、正式评测、邮件压缩包、在线收集表

### 4.2 关键交付物

- [ ] `dist/harness.tar`（linux/amd64，已 62 MiB）
- [ ] 3 条以上完整闭环记录
- [ ] `dist/智训引擎—从容面队—yunqi.zip`
- [ ] 技术报告、演示视频、作品文档
- [ ] 平台提交版本（模型、API Key、源码链接、SwanLab 链接）
- [ ] 邮件与在线收集表

### 4.3 时间节点

| 时间 | 目标 |
| --- | --- |
| 11/14 今晚 | 平台接口确认、额度确认（已完成部分） |
| 11/15 | 镜像自测、方法说明框架、SwanLab 证据 |
| 11/16 18:00 | 成员硬截止 |
| 11/16 22:00 | 验收合并、冻结成员代码 |
| 11/17 12:00 | `integrate.py all` 出包、镜像更新 |
| 11/17 18:00 | 平台提交草稿、报告/视频初稿 |
| 11/18 12:00 | 最终回归、压缩包、邮件准备 |
| 11/18 15:00 | 全部提交完成 |

### 4.4 配额纪律

- 试运行 **10 次**，正式评测 **2 次**，全队累计
- 本地没跑通、镜像未自测、输出未验证，不动用试运行
- 每次试运行前登记目的、候选版本、预期验证内容

---

## 5. 统一验收标准（每人必须满足）

- [ ] 基线复现，指标与官方一致
- [ ] 至少 2 轮实验，每轮有公开 SwanLab 链接
- [ ] 一页漂移/误差分析写进自己的 README
- [ ] `python scripts/check_adapter.py 你的任务` 通过
- [ ] `git status` 只包含自己的 `tasks/<任务>/`
- [ ] 11/16 18:00 前推送到自己的分支
- [ ] 没有提交数据、权重、`.env`、`workdir/`

## 6. 汇报与升级

- 每天 09:30 站会 15 分钟：完成项、今日交付、阻塞
- 21:00 收尾：明天计划、风险
- 卡住超过 2 小时：直接在群里说，不要自己耗
- 截止前未完成的，优先保证：基线 + adapter + 1 轮完整实验 + 分析初稿

## 7. 平台硬性要求（所有人知悉）

- 提交物是 **Harness 镜像**，平台只接受 `docker save` 的 tar
- 提交版本需要：模型（`trio://` Sampler 或基础模型）、PyTRiO API Key、
  训练记录链接、源码链接、作品文档（≤2 MiB）
- 材料还包括技术报告（≤10 页）和演示视频（≤5 分钟）
- 每个数据集最多 10 轮优化，最终用隐藏测试数据评测
- 效果不得低于平台基线；至少 3 条完整决策记录
