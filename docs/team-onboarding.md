# 团队入门与群公告

## 一、直接转发到群里的公告

```
【智训引擎 · 全员必做】

仓库（私有，先接受邀请）：
https://github.com/man123-yunqi/crmd_bjut

一、拉代码
git clone https://github.com/man123-yunqi/crmd_bjut.git
cd crmd_bjut
git checkout feat/你的分支
分支：成员2=a-gas，成员3=b-bearing，成员4=c-engine
git config user.name "你的名字"
git config user.email "你的邮箱"

二、装环境（版本必须一致）
cd E:\competiton\人工智能+
powershell -NoProfile -ExecutionPolicy RemoteSigned -File scripts\setup_windows_wsl.ps1
wsl -d Ubuntu-22.04 -u root -e bash scripts/setup_ubuntu.sh 你的名字
wsl --terminate Ubuntu-22.04

验证：
wsl -d Ubuntu-22.04
source ~/.venvs/aiplus/bin/activate
python -c "import swanlab, numpy; print(swanlab.__version__, numpy.__version__)"
输出 0.10.5 1.26.4 即通过

三、初始化自己的任务
bash scripts/setup_member_task.sh 你的任务
python scripts/check_adapter.py 你的任务
看到官方基线指标（A 0.714、B 681.16、C 52.87）即正确

四、SwanLab
1. 接受 SwanLab 组织 crmd_bjut 邀请
2. swanlab login（用自己账号，不共用）
3. 跑实验用：
   python scripts/train_logged.py ...（命令见 docs/swanlab-guide.md）
4. 所有实验记录到 industrial-self-evolution 项目
5. 每人至少 3 条：p10 基线 + 2 轮改进实验

五、时间节点
11/15 22:00 前：基线跑通 + 第 1 轮实验启动
11/16 18:00 前：2 轮实验、adapter、分析、SwanLab 链接全部推送（硬截止）
11/16 22:00：队长验收并冻结代码

六、回报
群里发：环境是否通过 / 基线指标 / SwanLab 链接 / 卡在哪里
任务书：https://github.com/man123-yunqi/crmd_bjut/blob/main/docs/member-briefs.md
SwanLab 指南：https://github.com/man123-yunqi/crmd_bjut/blob/main/docs/swanlab-guide.md
```

## 二、GitHub 详细步骤

1. 接受邮件或 <https://github.com/notifications> 里的邀请
2. 登录 GitHub 后打开仓库，能看到代码才算成功
3. clone 并切分支

```bash
git clone https://github.com/man123-yunqi/crmd_bjut.git
cd crmd_bjut
git checkout feat/a-gas        # 成员3 feat/b-bearing；成员4 feat/c-engine
git config user.name "你的名字"
git config user.email "你的邮箱"
```

如果打开是 404：邀请未接受，或登录的不是被邀请的账号。

如果 clone 报 `Connection was reset`：

```powershell
git config --global http.proxy http://127.0.0.1:7897
git config --global https.proxy http://127.0.0.1:7897
```

端口按自己的代理软件调整。WSL 内仍失败时，在 Windows 侧 clone 后再进 WSL 使用。

## 三、环境与任务初始化

```powershell
cd E:\competiton\人工智能+
powershell -NoProfile -ExecutionPolicy RemoteSigned -File scripts\setup_windows_wsl.ps1
wsl -d Ubuntu-22.04 -u root -e bash scripts/setup_ubuntu.sh 你的名字
wsl --terminate Ubuntu-22.04
```

```bash
wsl -d Ubuntu-22.04
source ~/.venvs/aiplus/bin/activate
bash scripts/setup_member_task.sh 你的任务
python scripts/check_adapter.py 你的任务
```

`setup_member_task.sh` 自动切分支、链接训练包、复制 `baselines/`、初始化 Harness。
训练包不在仓库根目录时加 `--packs /path/to/竞赛训练包`。

## 四、SwanLab 团队记录

1. 接受组织 `crmd_bjut` 邀请
2. 每人用自己的账号：

```bash
swanlab login
swanlab verify
```

3. 用统一脚本跑实验：

```bash
python scripts/train_logged.py \
  --package-root tasks/a-gas --profile A \
  --train 竞赛训练包/cpu-a-guide-20261110-v1/public/train.jsonl \
  --validation 竞赛训练包/cpu-a-guide-20261110-v1/public/validation.jsonl \
  --from-baseline 竞赛训练包/cpu-a-guide-20261110-v1/checkpoint.npz \
  --epochs 5 --output tasks/a-gas/runs/p10-baseline \
  --experiment-name 20261115_成员2_p10_gas-baseline_v1_none_s42 \
  --member 成员2 --stage p10 --group A-gas \
  --hypothesis "复现官方基线"
```

4. 规则：
   - 所有实验进 `industrial-self-evolution`，不建个人项目
   - 不共用账号或 API Key
   - 项目已设为公开，链接自动可访问

5. 队长每天汇总：

```bash
python scripts/swanlab_ledger.py
```

生成 `docs/swanlab-ledger.md`，包含每个人的记录数和链接。

## 五、提交规则

- 只改自己的 `tasks/<任务>/`
- 不修改 `harness/`、`configs/`、`docs/`，需要改先找队长
- 不提交数据、权重、`.env`、`workdir/`
- 不直接推 `main`

```bash
git add tasks/你的任务
git commit -m "feat(a): 说明改了什么"
git push origin feat/你的分支
```

## 六、常见问题

| 现象 | 处理 |
| --- | --- |
| GitHub 打开 404 | 接受邀请，确认登录账号正确 |
| clone 超时/重置 | 配置 Git 代理，或在 Windows 侧 clone |
| `wsl` 命令不存在 | 运行安装脚本，重启后重试 |
| `0x80073D21` | 默认应用安装盘不是 C 盘，脚本会自动修正 |
| `check_adapter` 报 baselines 缺失 | 先运行 `setup_member_task.sh` |
| SwanLab `API key is required` | 检查 `.env` 里是否有一行空的 `SWANLAB_API_KEY=`，注释掉 |
| SwanLab 链接提示登录 | 项目未公开，找队长确认 |
| 分支落后 | `git pull --rebase origin feat/你的分支` |

## 七、相关文档

- 任务书：[`member-briefs.md`](member-briefs.md)
- 环境安装：[`team-env-setup.md`](team-env-setup.md)
- SwanLab：[`swanlab-guide.md`](swanlab-guide.md)
- 协作规则：[`team-workflow.md`](team-workflow.md)
- 实验规范：[`experiment-record.md`](experiment-record.md)
