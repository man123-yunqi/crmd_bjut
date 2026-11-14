# 团队环境安装说明：WSL2 + Ubuntu 22.04

本文对应赛题要求：评测环境是 **Linux、4 核 CPU、8 GB 内存、无 GPU、无外网**，
最终通过 `docker save` 提交不超过 2 GB 的镜像。因此本地统一使用
WSL2 + Ubuntu 22.04 开发，尽量贴近评测环境。

## 0. 角色与安装范围

| 角色 | 必装 | 加装 | 用途 |
| --- | --- | --- | --- |
| 全员（4 人） | WSL2、Ubuntu 22.04、Python 3.12、uv、Git、SwanLab | — | 复现基线、跑实验、上传记录 |
| 队长 | 同上 | Ubuntu 内 Docker Engine、PyTRiO 接入 | Harness 集成、构建并导出镜像 |
| 成员 2 / 3 / 4 | 同上 | 不需要 Docker | 各自只负责 A / B / C 一个任务 |

原则：**统一底座、按角色加装**。不要四台机器都装 Docker Desktop，
也不要各人用不同的 Ubuntu 或 Python 版本。

## 1. 前置条件

- Windows 11（本机已用 build 26300 验证；最低要求 build 19041）。
- BIOS 中已开启 CPU 虚拟化（VT-x / AMD-V）。任务管理器 → 性能 → CPU
  可以看到“虚拟化：已启用”。
- 约 5 GB 空闲磁盘；首次安装完成后 WSL 虚拟磁盘约 1.4 GB。
- 有管理员权限（脚本会弹 UAC）。
- **不要**使用 `wsl --install --web-download`：团队网络下 GitHub 返回
  HTTP 403，安装会卡住。统一走微软商店渠道。

## 2. 全员：Windows 侧一键安装

在仓库根目录打开 PowerShell（普通权限即可，脚本会自动提权）：

```powershell
cd E:\competiton\人工智能+
powershell -NoProfile -ExecutionPolicy RemoteSigned -File scripts\setup_windows_wsl.ps1
```

脚本依次完成：

1. 启用 `Microsoft-Windows-Subsystem-Linux` 和 `VirtualMachinePlatform`。
2. 检查应用默认安装位置。如果被改到 D: 等非系统盘，会改回系统盘。
   否则 WSL 安装会报 `0x80073D21`（系统组件只能装系统盘）。
3. 通过 `winget` 从微软商店安装 WSL 运行时（应用 ID `9P9TQF7MRM4R`）。
4. 安装 Ubuntu 22.04（不自动启动）。
5. 打印下一步命令。

如果提示需要重启：重启 Windows 后**再运行一次**同一个脚本即可
（脚本是幂等的）。

## 3. 全员：Ubuntu 侧初始化

仍在仓库根目录，执行：

```powershell
wsl -d Ubuntu-22.04 -u root -e bash scripts/setup_ubuntu.sh
```

需要自定义用户名时：

```powershell
wsl -d Ubuntu-22.04 -u root -e bash scripts/setup_ubuntu.sh 你的名字
```

默认用户名为 `admin`。脚本会：

- 创建 Linux 用户并加入 `sudo` 组，生成**临时随机密码**（屏幕上打印一次）；
- 写入 `/etc/wsl.conf`：默认用户 + `systemd=true`；
- 安装基础包（git、build-essential 等）；
- 配置清华 PyPI 镜像（可用 `PIP_INDEX=...` 覆盖）；
- 安装 Python 3.12、uv；
- 创建共享虚拟环境 `~/.venvs/aiplus`，安装 `swanlab==0.10.5`、`numpy==1.26.4`；
- 运行自检（Python、numpy、SwanLab、`/mnt/c`、swanlab.cn 连通性）。

完成后，在 Windows 执行一次让默认用户生效：

```powershell
wsl --terminate Ubuntu-22.04
```

之后直接 `wsl -d Ubuntu-22.04` 进入，默认就是该用户。

> 临时密码只用于首次登录，进去后马上执行 `passwd` 修改。
> 注意：Windows 下的 `.venv` 是给 Windows Python 用的，**不要在 WSL 里复用**；
> WSL 用 `~/.venvs/aiplus`。

## 4. 验证清单（每人装完自查）

在 WSL 里执行：

```bash
source ~/.venvs/aiplus/bin/activate
python --version            # 3.12.x
uv --version
git --version
python -c "import swanlab, numpy; print(swanlab.__version__, numpy.__version__)"
ls /mnt/c                   # Windows 互操作正常
```

在 Windows PowerShell 里执行：

```powershell
wsl --version               # WSL 3.x，默认版本 2
wsl --list --verbose        # Ubuntu-22.04  Running  2
```

然后各自用自己的 SwanLab 账号登录（不要共用账号或 Key）：

```bash
swanlab login
swanlab verify
```

## 5. 数据与仓库位置

- 仓库可以放在 Windows（如 `E:\competiton\人工智能+`），WSL 通过
  `/mnt/e/competiton/人工智能+` 访问。
- 训练数据按任务分发，每人只需要自己任务的包：
  - 成员 2：`cpu-a-guide-20261110-v1`
  - 成员 3：`cpu-b-rul-20261110-v1`
  - 成员 4：`cpu-c-guide-20261110-v1`
- 大文件（数据、检查点、镜像）走网盘或群文件，不进 Git。
  `.gitignore` 已排除 `data/raw/`、`models/`、`outputs/` 等目录。
- 在 WSL 里跑训练时，建议把工作目录放在 Linux 文件系统（如 `~/work/`），
  比直接在 `/mnt/e/...` 上跑快很多；数据可以软链接过去：

```bash
mkdir -p ~/work
ln -s "/mnt/e/competiton/人工智能+/竞赛训练包" ~/work/packs
```

## 6. 队长加装：Docker Engine

只装队长机器，在 Ubuntu 内执行：

```powershell
wsl -d Ubuntu-22.04 -u root -e bash scripts/setup_docker_captain.sh
```

如果官方源太慢，可换阿里云镜像：

```powershell
wsl -d Ubuntu-22.04 -u root -e env DOCKER_REPO=https://mirrors.aliyun.com/docker-ce/linux/ubuntu bash scripts/setup_docker_captain.sh
```

装完重开一个 WSL 终端，验证：

```bash
docker --version
docker info --format '{{.ServerVersion}}'
```

注意事项：

- 基础镜像必须拉 `linux/amd64`：`docker pull --platform linux/amd64 python:3.12-slim`。
- 国内拉 Docker Hub 可能失败，需要在 `/etc/docker/daemon.json` 配可用的
  `registry-mirrors`，或从别处 `docker load` 基础镜像 tar 包。
- 构建与导出：

```bash
docker build --platform linux/amd64 -t team/aiplus:dev .
docker save team/aiplus:dev | gzip > team-aiplus.tar.gz
```

- 归档必须小于 2 GB，且**不能包含任何模型权重**。

## 7. 常见问题

### `0x80073D21` / “此应用必须安装在系统盘”

系统默认应用安装位置被改到了非系统盘。脚本会自动把默认卷切回系统盘。
装完后可在“设置 → 系统 → 存储 → 高级存储设置 → 新内容的保存位置”改回原设置，
不影响已安装的 WSL。

### `wsl --install` 卡住或报 `已禁止 (403)`

说明走了 GitHub 下载。停掉后改用本仓库脚本（商店渠道），不要加 `--web-download`。

### 提示“检测到 localhost 代理配置，但未镜像到 WSL”

Windows 上的本地代理（如 Clash）在 WSL 默认 NAT 模式下不可用；
WSL 内直连通常正常（`archive.ubuntu.com`、`swanlab.cn` 可访问）。
如果确实需要代理，可在 `C:\Users\<你>\.wslconfig` 中启用镜像网络（WSL 2.0+）：

```ini
[wsl2]
networkingMode=mirrored
```

保存后执行 `wsl --shutdown` 再启动。

### 虚拟化未开启

进 BIOS 打开 VT-x / AMD-V，或在“启用或关闭 Windows 功能”里确认
“虚拟机平台”已勾选。

### `winget` 不存在

从微软商店安装“应用安装程序（App Installer）”，或打开
`ms-windows-store://pdp/?ProductId=9P9TQF7MRM4R` 手动安装 WSL。

### Python 3.12 安装失败

脚本会先尝试 deadsnakes PPA，再回退到 uv 托管 Python。两者都失败时，
先确认 WSL 能访问 `launchpad.net`，或让队长统一打包 Python 3.12。

## 8. 版本基线

统一记录到实验台账，出现差异先对齐环境再对比结果：

| 组件 | 版本 |
| --- | --- |
| Windows | 11 build 26300（已验证） |
| WSL 运行时 | 3.0.1.0 |
| WSL 内核 | 6.18.40.1 |
| Ubuntu | 22.04.5 LTS |
| Python | 3.12 |
| SwanLab | 0.10.5 |
| NumPy | 1.26.4 |
| Docker Engine | 队长机器，latest（构建时记录 digest） |

## 9. 使用 Mac / 已有 Linux 的成员

- Mac 成员不需要 WSL，直接安装 Python 3.12 + uv 即可；SwanLab、Git 命令相同。
- 但**最终镜像必须由队长在 Linux/amd64 环境构建**，Mac 上的 arm64 镜像
  不能直接提交。
- 如果组员已有 Linux 机器，可直接复用，按本文档第 3 节的软件清单配置。
