# 今晚任务（11 月 14 日）

> 目标：21:00 前全员环境可用、代码拉取完成、SwanLab 登录成功。
> 明天 12:00 前，A/B/C 基线各跑通一次并进入 SwanLab。

## 一、接受邀请并拉取代码

仓库（私有）：<https://github.com/man123-yunqi/crmd_bjut>

1. 先接受 GitHub 邀请（邮箱或 <https://github.com/notifications>）
2. 登录 GitHub 后打开仓库，能看到代码才算成功
3. 拉取：

```powershell
git clone https://github.com/man123-yunqi/crmd_bjut.git
cd crmd_bjut
git checkout feat/你的分支
git config user.name "你的名字"
git config user.email "你的邮箱"
```

如果提示 404：邀请未接受，或登录的不是被邀请的账号。
如果 clone 要求登录：用户名填 GitHub 用户名，密码填 Personal Access Token
（不是账号密码）。

如果 clone 报 `Connection was reset` 或一直卡住：

- Windows 上配置 Git 代理（端口按自己代理软件的实际端口改）：

```powershell
git config --global http.proxy http://127.0.0.1:7897
git config --global https.proxy http://127.0.0.1:7897
```

- WSL 内如果仍然失败：WSL 默认 NAT 模式不能用 Windows 的 localhost 代理。
  可以直接在 Windows 侧 clone 到 E 盘，再在 WSL 里访问；
  或参考 `docs/team-env-setup.md` 启用镜像网络。
- 实在不行找队长要仓库 ZIP，先看代码，网络恢复后再补 clone。

## 二、分支分配

| 角色 | 分支 | 任务 |
| --- | --- | --- |
| 成员 2 | `feat/a-gas` | A 气体识别 |
| 成员 3 | `feat/b-bearing` | B 轴承 RUL |
| 成员 4 | `feat/c-engine` | C 发动机 RUL |
| 队长 | `feat/harness` | Harness、集成、提交 |

规则：只在自己的分支提交，不直接改 `main`。

## 三、安装环境

版本必须一致：Ubuntu 22.04.5、Python 3.12.x、SwanLab 0.10.5、
NumPy 1.26.4、WSL 3.0.1。

在仓库根目录打开 PowerShell：

```powershell
cd E:\competiton\人工智能+
powershell -NoProfile -ExecutionPolicy RemoteSigned -File scripts\setup_windows_wsl.ps1
wsl -d Ubuntu-22.04 -u root -e bash scripts/setup_ubuntu.sh 你的名字
wsl --terminate Ubuntu-22.04
```

验证：

```bash
wsl -d Ubuntu-22.04
source ~/.venvs/aiplus/bin/activate
swanlab login
python -c "import swanlab, numpy; print(swanlab.__version__, numpy.__version__)"
```

预期输出：`0.10.5 1.26.4`。

## 四、训练数据

仓库**不含**训练包。找队长拿自己任务的压缩包，解压到仓库根目录的
`竞赛训练包/` 下：

- 成员 2：`cpu-a-guide-20261110-v1`
- 成员 3：`cpu-b-rul-20261110-v1`
- 成员 4：`cpu-c-guide-20261110-v1`

不要把数据、权重、`.env`、`workdir/` 提交到 Git。

## 五、21:00 前在群里回报

- [ ] GitHub 邀请已接受
- [ ] clone 完成，已切到自己的分支
- [ ] 环境自检通过（`0.10.5 1.26.4`）
- [ ] SwanLab 登录成功（`swanlab verify` 通过）
- [ ] 训练包已解压到 `竞赛训练包/`

## 六、21:00 站会

每人只回答三个问题：

1. 环境是否通过？
2. 基线几点能跑完？
3. 有没有卡住的地方？

## 七、11 月 15–16 日安排

| 时间 | 目标 |
| --- | --- |
| 11/15 12:00 | A/B/C 基线各跑通一次，SwanLab 有公开记录 |
| 11/15 22:00 | 漂移/误差分析初稿，第 1 轮改进实验启动 |
| **11/16 18:00** | **成员硬截止：2 轮实验、adapter、分析、SwanLab 链接全部推送** |
| 11/16 22:00 | 队长验收并冻结成员代码，之后不再接收新实验 |

## 八、禁止事项

- 不要提交数据集、模型权重、`.env`、`workdir/`、`.venv`
- 不要直接向 `main` 推送
- 不要共用 SwanLab 账号或 API Key
- 不要用 `wsl --install --web-download`（GitHub 403）
