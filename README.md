# 工业制造模型自进化：团队仓库

智训引擎赛道团队仓库：WSL2 开发环境、自进化 Harness、A/B/C 三个任务的代码、
SwanLab 实验记录与校赛提交材料。

> **2026-11-17 SDK 适配**：正式入口已切换到官方 `contest_harness` 1.0.2 / `contest.harness.workspace.v2`。
> 当前接入说明见 [`docs/sdk-integration.md`](docs/sdk-integration.md)，验收证据见
> [`docs/sdk-validation.md`](docs/sdk-validation.md)。旧的目录探测与 CLI 仅作本地兼容，不代表平台协议。
> 本地离线验证不等于真实平台试运行通过。

- 校赛时间与材料：[`docs/school-round-plan.md`](docs/school-round-plan.md)、
  [`docs/submission-checklist.md`](docs/submission-checklist.md)
- 校赛提交状态：[`docs/school-submission-status.md`](docs/school-submission-status.md)
- 试运行失败报告：[`docs/trial-failure-report.md`](docs/trial-failure-report.md)
- 材料全面核对：[`docs/materials-gap-review.md`](docs/materials-gap-review.md)
- 下一步行动清单：[`docs/next-actions.md`](docs/next-actions.md)
- 校赛邮件草稿：[`docs/school-email-draft.md`](docs/school-email-draft.md)
- 平台接口与提交要求：[`docs/platform-interface.md`](docs/platform-interface.md)
- 容器标准约定：[`docs/container-contract.md`](docs/container-contract.md)
- 平台提交操作手册：[`docs/platform-submission-runbook.md`](docs/platform-submission-runbook.md)
- 平台提交草稿：[`docs/platform-submission-draft.md`](docs/platform-submission-draft.md)
- 技术报告草稿：[`docs/technical-report.md`](docs/technical-report.md)
- 开源合规说明：[`docs/open-source-compliance.md`](docs/open-source-compliance.md)
- 演示视频脚本：[`docs/demo-video-script.md`](docs/demo-video-script.md)
- 11/21 现场演示清单：[`docs/onsite-demo.md`](docs/onsite-demo.md)
- SwanLab 记录指南：[`docs/swanlab-guide.md`](docs/swanlab-guide.md)
- 任务与工具总览：[`docs/overview.md`](docs/overview.md)
- 团队入门与群公告：[`docs/team-onboarding.md`](docs/team-onboarding.md)
- 成员任务书（可直接转发）：[`docs/member-briefs.md`](docs/member-briefs.md)
- 任务调整说明（11/16）：[`docs/task-adjustments.md`](docs/task-adjustments.md)
- 第二轮调整说明（A/C）：[`docs/followup-adjustments.md`](docs/followup-adjustments.md)
- 团队分工与协作规则：[`docs/team-workflow.md`](docs/team-workflow.md)
- 今晚任务：[`docs/tonight-tasks.md`](docs/tonight-tasks.md)
- 实验与配额台账：[`docs/ledger.md`](docs/ledger.md)

## 团队统一环境（推荐）

4 名成员统一使用 WSL2 + Ubuntu 22.04 开发，与评测环境（Linux、4 核 8 GB、
无 GPU）保持一致：

```powershell
# 1. Windows 侧：安装 WSL2 运行时与 Ubuntu 22.04（自动提权）
powershell -NoProfile -ExecutionPolicy RemoteSigned -File scripts\setup_windows_wsl.ps1

# 2. Ubuntu 侧：创建用户、Python 3.12、uv、SwanLab 环境
wsl -d Ubuntu-22.04 -u root -e bash scripts/setup_ubuntu.sh

# 3. 队长额外安装 Docker Engine，用于构建提交镜像
wsl -d Ubuntu-22.04 -u root -e bash scripts/setup_docker_captain.sh
```

完整步骤、验证清单和常见问题见 [`docs/team-env-setup.md`](docs/team-env-setup.md)。

> 注意：`wsl --install --web-download` 在团队网络下会因 GitHub 403 失败，
> 请使用上面的脚本（微软商店渠道）。

## 任务代码与协作

三名成员各自只在自己的目录里写代码，互不修改对方文件：

| 成员 | 分支 | 目录 | 任务 |
| --- | --- | --- | --- |
| 成员 2 | `feat/a-gas` | `tasks/a-gas/` | A 气体识别 |
| 成员 3 | `feat/b-bearing` | `tasks/b-bearing/` | B 轴承 RUL |
| 成员 4 | `feat/c-engine` | `tasks/c-engine/` | C 发动机 RUL |
| 队长 | `feat/harness` | `harness/`、`configs/`、`docs/` | Harness 与集成 |

每人目录结构：

```
tasks/<任务>/
├── README.md          # 任务指标、数据边界、实验记录
├── adapter.py         # 冻结接口，不要改函数签名
├── baselines/         # 从官方训练包复制，在这里修改
├── experiments/       # 实验脚本与配置
└── analysis/          # 漂移 / 误差分析
```

初始化（以 A 为例，代码进 Git，数据不进）：

```bash
source ~/.venvs/aiplus/bin/activate
bash scripts/setup_member_task.sh a-gas    # 切分支 + 复制 baselines + 初始化
git add tasks/a-gas
git commit -m "feat(a): import official baseline"
git push origin feat/a-gas
```

训练包不在仓库根目录时加 `--packs /path/to/竞赛训练包`。

统一接口（`tasks/<任务>/adapter.py` 已提供模板）：

```python
train(previous_checkpoint, train_batch, config) -> {"checkpoint", "output_dir"}
predict(checkpoint, inputs) -> 平台预测协议
evaluate(checkpoint, validation) -> {"metrics", "rows"}
rollback(active_checkpoint) -> 上一轮检查点或 None
```

规则：

- 只改自己的 `tasks/<任务>/`，不改别人的目录
- 不改 `harness/`、`configs/`、`docs/`；接口变更先找队长
- 不提交数据、检查点、权重、`.env`、`workdir/`、运行输出
- 详细说明见 [`tasks/README.md`](tasks/README.md)

## Harness 闭环

`harness/` 实现漂移检测 → 诊断 → 实验 → 评估 → 上线/回滚，默认不依赖 LLM：

```bash
python -m harness.cli init --config configs/harness-a.example.json
python -m harness.cli run  --config configs/harness-a.example.json \
  --batch 竞赛训练包/cpu-a-guide-20261110-v1/public
python -m harness.cli status --config configs/harness-a.example.json
```

设计与实测记录见 [`docs/harness.md`](docs/harness.md)；模型调用约束见
[`docs/model-and-platform-constraints.md`](docs/model-and-platform-constraints.md)。

## 整合与提交（一条命令）

成员代码合并后，自动完成检查、证据导出和提交包生成：

```bash
python scripts/integrate.py all --output-dir dist/sdk-v2-20261117
```

产物：

- `evidence/`：每个任务的验证 JSON、决策记录、证据摘要
- `dist/sdk-v2-20261117/智训引擎—从容面队—王福明/`：方法说明、验证 JSON、运行说明、
  源代码、附件
- `dist/sdk-v2-20261117/智训引擎—从容面队—王福明.zip`：审阅后用于校赛邮件提交

分步执行：`check` / `evidence` / `package`。完整说明见
[`docs/integration-guide.md`](docs/integration-guide.md)。

## 提交镜像

```bash
bash scripts/build_image.sh  # 新 SDK 镜像默认导出 dist/harness-sdk-v2.tar
```

生成 `dist/harness-sdk-v2.tar`（linux/amd64，体积以本次构建记录为准）。平台只接受
`docker save` 归档；镜像不含数据、权重和 API Key。正式运行约定见
[`docs/sdk-integration.md`](docs/sdk-integration.md)，旧 `dist/harness.tar` 保留不覆盖。

## 重建 Python 环境（Windows 原生，备用）

本项目使用 Python 3.12：

```powershell
uv venv --python 3.12 .venv
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

## 首次云端连通性测试

先从 SwanLab 云端取得个人 API Key，然后用交互式登录，避免把 Key 写进命令历史：

```powershell
.\.venv\Scripts\swanlab.exe login
$env:TEAM_MEMBER="your-name"
$env:TEAM_PROJECT="industrial-self-evolution"
$env:TEAM_WORKSPACE="crmd_bjut"
.\.venv\Scripts\python.exe scripts\swanlab_smoke.py
```

看到云端项目中出现 `p00_smoke_...` 后，再开始正式基线实验。
`TEAM_WORKSPACE` 使用组织用户名，而不是组织显示名称。不要设置
`SWANLAB_PROJECT` 或 `SWANLAB_WORKSPACE`；在 SwanLab 0.10.x 中它们是复合配置字段，
需要 JSON，而不是普通字符串。

完整实验要求见 `docs/experiment-record.md`。
