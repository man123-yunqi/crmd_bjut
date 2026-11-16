# 智训引擎竞赛 · 任务与工具总览

## 一、赛题本质

- 交付的不是三个模型，而是一套**无人干预的自进化 Harness**
- 五步闭环：**漂移检测 → 原因诊断 → 实验优化 → 效果评估 → 上线/回滚**
- 评分对象：Harness 续训后的三个工业模型（A/B/C）
- 核心约束：受控迭代、可回滚、可复查、至少 3 条完整决策记录

## 二、三个工业模型任务

> **术语说明**
>
> - **A 包**：官方公开训练包，包含 A/B/C 三个任务的数据与基线代码。
> - **私有评测包 B**：不公开的评测数据，按批次下发，**不是任务 B**。
> - 本文和代码里的“任务 B”专指**轴承剩余寿命预测**。

| 任务 | 输入 | 输出 | 主指标 | 官方基线 | 数据边界 |
| --- | --- | --- | --- | --- | --- |
| A 气体识别 | 128 维传感器特征 | 6 类气体 | Macro-F1 | 0.7140 | 批次 1 训练 / 批次 2 验证 |
| B 轴承 RUL | 34 维（水平+垂直） | 剩余分钟 | RMSE/MAE | 681.16 / 563.11 | 按整根轴承隔离 |
| C 发动机 RUL | 3 设置 + 21 传感器 | 剩余循环 | RMSE/NASA | 52.87 / 38.90 | 按整台发动机隔离 |

## 三、硬性约束

- 评测环境：Linux、4 核 CPU、8 GB 内存、**无 GPU、无外网**
- 模型：只允许 PyTRiO 的千问 3.8-27B / 3.5-4B，**不能用 Embedding**
- 镜像：`docker save` 归档、≤2 GB、不含权重、含实际代码和独立预测入口
- 产物：`checkpoint.npz`，总量 ≤64 MiB
- 训练：每个数据集最多 10 轮优化，必须基于平台父检查点续训
- 配额：试运行 10 次、正式评测 2 次（全队累计）

## 四、需要用到的东西

### 1. 开发环境

| 东西 | 版本/用途 | 状态 |
| --- | --- | --- |
| Windows 11 | 宿主系统 | 已有 |
| WSL 2 | Windows 里跑 Linux | 3.0.1，已装 |
| Ubuntu 22.04 | 开发环境 | 22.04.5，已装 |
| Python 3.12 | 训练与 Harness | 3.12.16，已装 |
| uv | Python 包管理 | 0.13.8，已装 |
| NumPy 1.26.4 | 官方基线唯一依赖 | 已装 |
| Git | 代码版本管理 | 2.56.1（Windows）/ 2.34（WSL） |
| Docker Engine | 构建/导出提交镜像 | 29.9.3，已装 |

### 2. 平台与云服务

| 东西 | 用途 | 状态 |
| --- | --- | --- |
| GitHub 私有仓库 | 代码托管、分支协作 | 已建并推送 |
| SwanLab 0.10.5 | 训练过程记录、公开链接 | 已登录，项目已公开 |
| PyTRiO 千问 API | Harness 诊断与决策 | 额度可用，27B 约 1.7 秒/次 |
| 竞赛平台 | 镜像上传、提交版本、试运行、正式评测 | 已登录，0 次运行 |

### 3. 代码组件

| 模块 | 作用 |
| --- | --- |
| `harness/drift.py` | PSI、KS、标签/目标漂移检测 |
| `harness/llm.py` | PyTRiO 诊断 + 规则兜底 |
| `harness/actions.py` | 动作白名单 |
| `harness/gates.py` | 主指标、最差分组、资源门禁 |
| `harness/loop.py` | 五步闭环状态机 |
| `harness/state.py` | 状态与决策日志 |
| `harness/platform_runner.py` | 容器内闭环入口 |
| `harness/platform_predict.py` | 独立预测入口 |
| `tasks/a-gas`、`b-bearing`、`c-engine` | 三个任务的代码与 adapter |
| `scripts/train_logged.py` | 训练 + SwanLab 自动记录 |
| `scripts/swanlab_ledger.py` | 汇总全队实验台账 |
| `scripts/build_image.sh` | 构建并导出 `docker save` 镜像 |
| `scripts/integrate.py` | 检查、证据导出、提交包生成 |

### 4. 数据与模型产物

- 官方训练包 A/B/C（公开 JSONL + 初始 `checkpoint.npz` + 基线代码）
- 每个任务的 adapter（train / predict / evaluate / rollback）
- 每轮训练产物：`checkpoint.npz`、`training.json`、`history.jsonl`
- Harness 决策记录：`decisions.jsonl`、`validation.json`
- 提交镜像：`dist/harness.tar`（当前 62 MiB）

## 五、最终要交的东西

### 平台提交

《校赛选拔规则》第九节对智训引擎列出的材料：

- 模型配置与 Harness 系统镜像（`docker save` 的 tar）
- 完整的云端实验记录链接或查询依据（SwanLab）
- 系统运行说明文档

平台提交版本表单实际还需要：

- 模型类型与模型标识：PyTRiO 训练的模型，或 Qwen3.8-27B
- PyTRiO API Key（表单填写）
- 训练记录链接（SwanLab）
- 源码链接（GitHub）
- 作品文档（≤2 MiB）

说明：技术报告（≤10 页）和演示视频（≤5 分钟）是平台通用/企业赛规范，
**不在校赛智训引擎的材料清单里**；时间允许可做简要版本。

### 校赛邮件

- 压缩包命名：`智训引擎—队伍名称—队长姓名`
- 方法说明、验证 JSON、运行说明、源代码、`requirements.txt`
- ≤600 MB，不含数据、权重、完整环境
- 发送到 `dengheng_bjut@163.com`
- 填写校赛群在线收集表
- 11/21 现场平台操作评测（自带电脑）

## 六、人力分工

| 角色 | 负责 |
| --- | --- |
| 成员 2 | A 气体识别：基线 + 2 轮实验 + 漂移分析 + adapter |
| 成员 3 | B 轴承 RUL：基线 + 2 轮实验 + 误差分析 + adapter |
| 成员 4 | C 发动机 RUL：基线 + 2 轮实验 + NASA 分数 + adapter |
| 队长 | Harness、平台、镜像、整合、报告、视频、提交 |

## 七、时间节点

| 时间 | 目标 |
| --- | --- |
| 11/15 22:00 | 三人基线跑通 + 第 1 轮实验启动 |
| **11/16 18:00** | 成员硬截止：2 轮实验、adapter、分析、SwanLab 链接 |
| 11/16 22:00 | 队长验收、合并、冻结代码 |
| 11/17 | 整合出包、镜像更新、平台提交草稿、报告/视频 |
| 11/18 15:00 | 全部提交完成（17:00 截止） |
| 11/21 08:30 | 校赛现场平台操作评测 |

## 八、当前主要风险

1. **平台容器运行协议未明确**：入口、环境变量、挂载路径、时限，需向邓老师确认
2. **成员尚未推送代码**：基线节点已过，需立刻催办
3. **报告与视频未开始**：只有骨架和脚本
4. **试运行配额不能浪费**：本地镜像自测通过后才能用
5. **网络限制**：GitHub / Docker Hub 需代理或镜像源

## 九、相关文档

- 团队入门：[`team-onboarding.md`](team-onboarding.md)
- 成员任务书：[`member-briefs.md`](member-briefs.md)
- Harness 设计：[`harness.md`](harness.md)
- 平台接口：[`platform-interface.md`](platform-interface.md)
- 提交清单：[`submission-checklist.md`](submission-checklist.md)
- SwanLab：[`swanlab-guide.md`](swanlab-guide.md)
- 协作规则：[`team-workflow.md`](team-workflow.md)
