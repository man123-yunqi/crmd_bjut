# 工业制造模型自进化：团队实验环境

本目录当前只完成了 SwanLab 云端记录的最小环境，训练代码和官方数据尚未加入。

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
