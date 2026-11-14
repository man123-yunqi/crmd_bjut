# 团队执行手册（智训引擎，11.18 17:00 截止）

## 一、组员安装清单（直接转发）

每个人只装这些，**版本必须一致**：

| 组件 | 版本 |
| --- | --- |
| Windows | 11（build ≥ 19041） |
| WSL 运行时 | 3.0.1（脚本自动安装） |
| Ubuntu | 22.04.5 LTS |
| Python | 3.12.x |
| uv | 0.13.x |
| SwanLab | 0.10.5 |
| NumPy | 1.26.4 |
| Git | Ubuntu 自带 2.34.x |

不用装 Docker（只有队长装）。

每人执行：

```powershell
cd E:\competiton\人工智能+
powershell -NoProfile -ExecutionPolicy RemoteSigned -File scripts\setup_windows_wsl.ps1
wsl -d Ubuntu-22.04 -u root -e bash scripts/setup_ubuntu.sh 你的名字
wsl --terminate Ubuntu-22.04
```

然后：

```bash
wsl -d Ubuntu-22.04
source ~/.venvs/aiplus/bin/activate
swanlab login      # 用自己的账号
swanlab verify
python -c "import swanlab, numpy; print(swanlab.__version__, numpy.__version__)"
```

预期输出：`0.10.5 1.26.4`。

> 如果安装报 `0x80073D21`，是默认应用安装盘不是 C 盘，脚本会自动修正。
> 不要用 `wsl --install --web-download`，GitHub 会 403。

### 仓库与数据

- Git 仓库**不包含** `竞赛训练包/`、`比赛讲解/`、`报名承诺书/`。
- clone 后，把 `竞赛训练包/` 整个目录复制到仓库根目录（从群文件/网盘获取）。
- 分支配对：`feat/a-gas`、`feat/b-bearing`、`feat/c-engine`、`feat/harness`。
- GitHub 推送/拉取失败时，在 Windows 上配置 Git 代理（端口按实际代理软件）：
  `git config --global http.proxy http://127.0.0.1:7897` 和
  `git config --global https.proxy http://127.0.0.1:7897`。
  WSL 默认不能用 Windows 的 localhost 代理，可在 Windows 侧 clone 或启用镜像网络。
- 首次使用先设置提交身份：

```bash
git config user.name "你的名字"
git config user.email "你的邮箱"
```

## 二、分工

| 角色 | 分支 | 主责 | 11/18 前交付 |
| --- | --- | --- | --- |
| 队长 | `feat/harness` | Harness、集成、容器、提交 | 3 条闭环、镜像、方法说明、运行说明、压缩包 |
| 成员 2 | `feat/a-gas` | 任务 A 气体识别 | 基线、2 轮实验、漂移分析、adapter、SwanLab 链接 |
| 成员 3 | `feat/b-bearing` | 任务 B 轴承 RUL | 基线、2 轮实验、误差分析、adapter、SwanLab 链接 |
| 成员 4 | `feat/c-engine` | 任务 C 发动机 RUL | 基线、2 轮实验、NASA 分数、adapter、SwanLab 链接 |

规则：

- 一人独占一个任务，别人不改他的模型目录。
- 接口以 `harness` 为准，不在任务目录里各自定义输入输出。
- 代码合并由队长审查，接口变更必须同步全队。

## 三、每日节奏

| 时间 | 事项 |
| --- | --- |
| 09:30 | 15 分钟站会：完成项、今日交付、阻塞、是否需要资源 |
| 12:00 | 当日第一交付检查（基线/实验/闭环） |
| 18:00 | 代码合并、实验台账更新、SwanLab 链接检查 |
| 21:00 | 10 分钟收尾：明天计划、风险升级 |

## 四、实验台账（每天更新）

| 日期 | 负责人 | 任务 | 实验名 | 改动 | 主指标 | SwanLab 链接 | 结论 |
| --- | --- | --- | --- | --- | --- | --- | --- |
|  |  |  |  |  |  |  |  |

命名规范：`<日期>_<负责人>_<阶段>_<模型或策略>_<数据版本>_<关键改动>_<seed>`

阶段：`p00` 冒烟、`p10` 基线、`p20` 漂移分析、`p30` 策略/模型更新、
`p40` 闭环评估、`p50` 提交候选。

## 五、平台配额台账（队长维护）

| 日期 | 目的 | 候选版本 | 预期验证 | 结果 | 剩余次数 |
| --- | --- | --- | --- | --- | --- |
|  |  |  |  |  | 试运行 10 / 正式 2 |

规则：本地没跑通、镜像超限、输出协议未验证，不申请试运行。

## 六、分支协作与合并规则

### 6.1 权限

| 角色 | GitHub 权限 | 能做什么 |
| --- | --- | --- |
| 队长 | Admin | 改设置、加成员、合并 main、删除仓库 |
| 组员 | Write | 推自己的 `feat/*` 分支、开 PR；不能改仓库设置 |
| 指导老师（可选） | Read | 只读 |

**默认 Write 权限可以强推 main**，所以必须用 6.2 的规则约束。

### 6.2 保护 main

仓库 → Settings → Branches（或 Rulesets）→ New branch ruleset：

- 目标分支：`main`
- 勾选 **Require a pull request before merging**
- 勾选 **Block force pushes**
- 如可选项里有 **Require approvals**，设为 1

注意：GitHub 免费版的私有仓库可能不开放分支保护。如果没有这个选项，
按下面的流程规则执行，并每周检查一次远程提交记录。

### 6.3 合并流程

1. 组员只推自己的分支：

```bash
git checkout feat/a-gas
git add .
git commit -m "feat(a): ..."
git pull --rebase origin feat/a-gas
git push origin feat/a-gas
```

2. 在 GitHub 开 Pull Request：`feat/xxx` → `main`。
3. 队长审查，本地验证：

```bash
git checkout main
git pull origin main
git merge --no-ff feat/a-gas
python -m unittest discover -s tests
python -m harness.cli status --config configs/harness-a.example.json
```

4. 验证通过后推送并打标签：

```bash
git push origin main
git tag -a v0.1-a-gas -m "A baseline and experiments"
git push origin v0.1-a-gas
```

5. 其他分支同步最新 main（避免长期落后）：

```bash
git checkout feat/b-bearing
git merge main
```

### 6.4 冲突与回滚

- 冲突时先 `git pull --rebase origin 自己的分支`，手动解决后 `git rebase --continue`。
- **不要 force push 共享分支**（`main` 和别人的 `feat/*`）。
- 误合并用 `git revert <commit>` 生成反向提交，不要改写历史。
- 如果必须回退到某个版本：

```bash
git checkout main
git revert --no-commit <错误提交>..HEAD
git commit -m "revert: ..."
git push origin main
```

### 6.5 禁止进入 Git 的内容

- 数据集、模型权重、`.env`、`workdir/`、`.venvs`、`swanlog/`
- 提交前用 `git status` 检查，发现上述文件先加进 `.gitignore`
- 每个功能分支只改自己的目录；`harness/` 和 `configs/` 的接口变更需队长确认

### 6.6 每日远程检查

队长每天执行一次：

```bash
wsl bash scripts/check_remote.sh
# 或进入 WSL 后：
bash scripts/check_remote.sh
```

检查内容：

- `origin/main` 上是否有非队长作者的提交（直接推送的迹象）
- 四个功能分支是否存在、落后/超前 main 多少
- 是否有禁止路径被误提交（数据、`.env`、`workdir/`）
- 本地是否有未提交改动

退出码为 0 表示正常；非 0 需要处理。网络不通时加 `--no-fetch`，
使用本地已有的远程引用。

作者白名单可通过环境变量覆盖：

```bash
CAPTAIN_IDENTITIES='yunqi|yunqi@bjut.local' bash scripts/check_remote.sh
```

### 6.7 任务代码归属

三名成员各自在 `tasks/<任务>/` 里写代码，互不修改对方目录：

| 成员 | 分支 | 目录 |
| --- | --- | --- |
| 成员 2 | `feat/a-gas` | `tasks/a-gas/` |
| 成员 3 | `feat/b-bearing` | `tasks/b-bearing/` |
| 成员 4 | `feat/c-engine` | `tasks/c-engine/` |

初始化时把官方代码复制进自己的目录（代码进 Git，数据不进）：

```bash
bash scripts/setup_member_task.sh a-gas
# 或手工：
# cp -r 竞赛训练包/cpu-a-guide-20261110-v1/baselines tasks/a-gas/baselines
```

脚本会自动切分支、复制 baselines、初始化 Harness 状态。

然后在 `tasks/<任务>/` 下修改、加实验、写分析。详细规则见
`tasks/README.md`，任务指标和数据边界见各目录的 README。

Harness 要跑成员改过的代码时，把配置里的 `package_root` 改成
`tasks/<任务>`，例如：

```json
{
  "package_root": "tasks/a-gas",
  "baseline_checkpoint": "../../竞赛训练包/cpu-a-guide-20261110-v1/checkpoint.npz",
  "data": {
    "train": "../../竞赛训练包/cpu-a-guide-20261110-v1/public/train.jsonl",
    "validation": "../../竞赛训练包/cpu-a-guide-20261110-v1/public/validation.jsonl"
  }
}
```

## 七、11/18 前的时间表

| 时间 | 全员目标 |
| --- | --- |
| 11/14 今晚 | 环境装好、SwanLab 登录、分支建立、任务确认 |
| 11/15 12:00 | A/B/C 基线各跑通并进 SwanLab |
| 11/15 22:00 | 漂移/误差分析初稿；第 1 轮改进实验启动 |
| **11/16 18:00** | **成员硬截止：2 轮实验、adapter、分析、SwanLab 链接全部推送** |
| 11/16 22:00 | 队长验收三个分支，冻结成员代码 |
| 11/17 12:00 | 队长整合：3 条闭环、证据导出、提交包初版 |
| 11/17 18:00 | 容器与 4 核 8 GB 自测；平台提交草稿 |
| 11/18 12:00 | 最终回归、压缩包、邮件准备完成 |
| 11/18 15:00 | 全部提交完成（17:00 截止） |
