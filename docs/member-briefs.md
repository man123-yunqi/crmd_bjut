# 成员任务书（可直接转发）

> 智训引擎赛道 · 校赛截止 11 月 18 日 17:00
> 仓库：<https://github.com/man123-yunqi/crmd_bjut>

## 通用说明（全员先看）

我们交付的不是三个模型，而是一套能自动检测漂移、做实验、评估并决定
上线/回滚的 Harness。A/B/C 是 Harness 管理的三个工业模型任务。

| 成员 | 分支 | 目录 | 任务 |
| --- | --- | --- | --- |
| 成员 2 | `feat/a-gas` | `tasks/a-gas/` | A 气体识别 |
| 成员 3 | `feat/b-bearing` | `tasks/b-bearing/` | B 轴承 RUL |
| 成员 4 | `feat/c-engine` | `tasks/c-engine/` | C 发动机 RUL |
| 队长 | `feat/harness` | `harness/`、`configs/`、`docs/` | 整合与提交 |

统一命令：

```bash
source ~/.venvs/aiplus/bin/activate
bash scripts/setup_member_task.sh <你的任务>
python scripts/check_adapter.py <你的任务>
```

禁止事项：

- 不提交数据、模型权重、`.env`、`workdir/`
- 不修改别人的 `tasks/` 目录
- 不修改 `harness/`、`configs/`、`docs/`，需要改先找队长
- 不直接向 `main` 推送

### 截止纪律

**11 月 16 日 18:00 是硬截止。** 队长需要在 11/16 晚验收、11/17 全天整合，
没有时间等延迟提交。到点未推送的内容按“未完成”处理，不进入最终提交包。

如果某个实验没跑完，优先保证：基线复现 + adapter 可用 + 至少 1 轮完整实验
+ 分析初稿。宁可少一轮，也不要交半成品。

---

## 成员 2：任务 A（气体识别）

目录：`tasks/a-gas/`　分支：`feat/a-gas`

### 任务定义

- 输入：128 维气体传感器特征
- 输出：6 类气体
- 主指标：Macro-F1；辅助：Accuracy
- 官方基线：Macro-F1 **0.7140**，Accuracy **0.8786**

### 数据

- 训练 445 条（批次 1）
- 验证 1244 条（批次 2）
- 这是显式漂移场景，不能随机混合

### 已知难点

1. Acetaldehyde 基线 F1 = 0，模型从不预测该类
2. Toluene 验证集只有 5 条
3. 批次 1 → 2 存在输入漂移

### 必须交付

1. 复现基线，SwanLab 记录（`p10`）
2. 一页漂移分析：PSI/KS、混淆矩阵、少数类分析
3. 至少 2 轮改进实验（类别重加权、校准、输出层微调等），每轮有 SwanLab 链接
4. `tasks/a-gas/adapter.py` 通过 `python scripts/check_adapter.py a-gas`
5. 实验台账写进 `tasks/a-gas/README.md`

### 时间（硬截止 11/16 18:00）

- 11/15 12:00：基线复现并进 SwanLab
- 11/15 22:00：漂移/误差分析初稿 + 第 1 轮改进实验
- **11/16 18:00：2 轮实验、adapter、分析、SwanLab 链接全部推送**
- 11/16 22:00：队长验收，之后不再接收新实验

---

## 成员 3：任务 B（轴承 RUL）

目录：`tasks/b-bearing/`　分支：`feat/b-bearing`

### 任务定义

- 输入：水平和垂直双通道，共 34 维特征
- 输出：剩余寿命，单位分钟
- 主指标：RMSE；辅助：MAE，越低越好
- 官方基线：RMSE **681.16** 分钟，MAE **563.11** 分钟

### 数据

- 训练 7032 条（9 根轴承）
- 验证另外 3 根轴承
- 必须按整根轴承隔离，禁止把同一根拆到训练和验证

### 已知难点

1. 高 RUL 区间 RMSE 约 1035，误差主要来自长寿命轴承
2. 关注欠估/过估方向
3. 训练必须带标签来源声明 `configs/labels-provenance.b.json`

### 必须交付

1. 复现基线，SwanLab 记录（`p10`）
2. 一页误差分析：按 RUL 区间、按轴承、欠估/过估
3. 至少 2 轮改进实验（鲁棒损失、学习率、域适配等），每轮 SwanLab 链接
4. `tasks/b-bearing/adapter.py` 通过 `python scripts/check_adapter.py b-bearing`
5. 确认标签来源声明，写进 `tasks/b-bearing/README.md`

### 时间（硬截止 11/16 18:00）

- 11/15 12:00：基线复现并进 SwanLab
- 11/15 22:00：漂移/误差分析初稿 + 第 1 轮改进实验
- **11/16 18:00：2 轮实验、adapter、分析、SwanLab 链接全部推送**
- 11/16 22:00：队长验收，之后不再接收新实验

---

## 成员 4：任务 C（发动机 RUL）

目录：`tasks/c-engine/`　分支：`feat/c-engine`

### 任务定义

- 输入：3 项运行设置 + 21 项传感器
- 输出：剩余循环数
- 主指标：RMSE；辅助：MAE、NASA 非对称分数，越低越好
- 官方基线：RMSE **52.87**，MAE **38.90**

### 数据

- 训练 113,089 条，验证 23,049 条
- 覆盖 FD001–FD004
- 必须按整台发动机隔离，预测不能使用未来循环

### 已知难点

1. 高 RUL 区间 RMSE 约 72.9，明显高于低/中区间
2. NASA 分数对高估更敏感
3. FD001–FD004 子集差异大

### 必须交付

1. 复现基线，SwanLab 记录（`p10`）
2. 一页误差分析：按 FD 子集、按 RUL 区间、NASA 分数
3. 至少 2 轮改进实验（损失函数、学习率、分区间建模等），每轮 SwanLab 链接
4. `tasks/c-engine/adapter.py` 通过 `python scripts/check_adapter.py c-engine`
5. NASA 分数的实现和结果写进 `tasks/c-engine/README.md`

### 时间（硬截止 11/16 18:00）

- 11/15 12:00：基线复现并进 SwanLab
- 11/15 22:00：漂移/误差分析初稿 + 第 1 轮改进实验
- **11/16 18:00：2 轮实验、adapter、分析、SwanLab 链接全部推送**
- 11/16 22:00：队长验收，之后不再接收新实验

---

## 队长（整合与提交）

### 任务

1. Harness 闭环：漂移检测、诊断、动作白名单、门禁、回滚
2. 平台与 PyTRiO：入口、额度、模型调用、提交格式
3. 整合：合并三个分支、运行 `integrate.py`、生成提交包
4. 提交：平台提交、邮件压缩包、在线收集表
5. 对外：和邓老师确认规则与额度

### 每日节奏

| 时间 | 动作 |
| --- | --- |
| 09:30 | 15 分钟站会：完成项、今日交付、阻塞 |
| 18:00 | 合并代码、更新台账 |
| 21:00 | 跑 `check_remote.sh`，确认没人误推 main |

### 关键命令

```bash
wsl bash scripts/check_remote.sh
python scripts/integrate.py all --team 从容面队 --captain yunqi
```

---

## 统一验收标准

- [ ] 基线复现，指标与官方一致
- [ ] 至少 2 轮实验，每轮有公开 SwanLab 链接
- [ ] 一页漂移/误差分析，写进自己的 README
- [ ] `check_adapter.py` 通过
- [ ] 只提交自己的 `tasks/<任务>/`
- [ ] 不提交数据、权重、`.env`
- [ ] **11/16 18:00 前推送到自己的分支**
