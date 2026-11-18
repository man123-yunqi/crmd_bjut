# 开源合规说明

队伍：从容面队
赛题：智训引擎
日期：2026-11-18

## 一、声明范围

本文覆盖：

- 提交的 Harness 镜像
- 仓库中的源代码与脚本
- 使用的公开数据与官方训练包
- 调用的大模型服务

## 二、开源软件组件

| 组件 | 版本 | 许可证 | 用途 | 是否进入镜像 |
| --- | --- | --- | --- | --- |
| Python | 3.12 | PSF-2.0 | 运行时 | 是 |
| NumPy | 1.26.4 | BSD-3-Clause | 工业模型训练与统计 | 是 |
| 官方 contest_harness SDK | 1.0.2 | 分发包未附独立 LICENSE，按赛事授权使用，待主办方确认再分发范围 | 宿主协议、模型 RPC、预测 | 是 |
| Debian slim（python:3.12-slim 基础层） | 12 | 各组件各自许可证 | 基础镜像 | 是 |
| SwanLab SDK | 0.10.5 | Apache-2.0 | 实验记录（开发阶段） | 否 |
| Docker Engine | 29.9.3 | Apache-2.0 | 构建与导出镜像 | 否 |
| Git | 2.x | GPL-2.0 | 版本管理 | 否 |
| uv | 0.13.x | MIT / Apache-2.0 | Python 环境管理 | 否 |

说明：

- 镜像额外安装 NumPy 和官方 contest_harness SDK，没有打包 SwanLab、Docker、Git、uv。
- 官方 SDK 来源、版本和原归档 SHA256 见 `vendor/README.md`；未改动其源码。
- 开发机直连客户端 `harness/local_llm.py` 和官方 live 测试不进入镜像。
- 基础镜像中的 Debian 组件保留其原始许可证，许可证文本位于
  `/usr/share/doc/<package>/copyright`。
- 我们未修改 NumPy 或 Python 源码。

## 三、官方训练包代码

三个任务的初始代码来自赛事官方训练包：

| 任务 | 训练包 | 我们的修改 |
| --- | --- | --- |
| A 气体识别 | `cpu-a-guide-20261110-v1` | `model.py` 增加可选均衡采样；`train.py` 增加 `--sampling`、`--input-noise`、`--pair-head`、`--ethylene-head`、`--head-only`、`--within-sensor-head`；新增 `pair_head.py`、`ethylene_head.py`、`within_sensor_head.py`（成员提交 `ffbaf84`）；`adapter.py` 改为独立模块加载 |
| B 轴承 RUL | `cpu-b-rul-20261110-v1` | 标准训练入口已接入加宽迁移、log1p 目标变换、权重衰减与非对称参数，保持真实父检查点续训历史 |
| C 发动机 RUL | `cpu-c-guide-20261110-v1` | `baselines/model.py`、`train.py` 增加 settings 工况 k-means 归一化、目标变换/校准和父锚定混合，并增加守卫拒绝在已条件化或已混合父上重复锚定；新增 `experiments/nasa.py`、`experiments/run_experiments.py`、`experiments/widen_checkpoint.py`（成员提交 `022f9cc`）、`tests/` 与误差分析函数；不再声称 `baselines/` 为官方原样 |

声明：

- 官方训练包的版权归赛事主办方所有，我们按比赛规则使用。
- 修改文件保留原始版权声明；新增文件由团队成员编写。
- 未把官方训练包中的数据集、权重或完整环境打包进镜像。
- 任务 A/B/C 属于公开 A 包；私有评测包 B 是隐藏数据，不是任务 B。

## 四、数据来源

| 数据 | 来源 | 使用方式 |
| --- | --- | --- |
| 气体传感器漂移 | UCI Machine Learning Repository #224<br><https://archive.ics.uci.edu/dataset/224/gas> | 官方公开训练/验证集；不重新分发原始数据 |
| 轴承剩余寿命 | XJTU-SY Bearing Datasets<br><https://github.com/WangBiaoXJTU/xjtu-sy-bearing-datasets> | 官方公开训练/验证集；按整根轴承隔离 |
| 发动机剩余寿命 | NASA C-MAPSS<br><https://catalog.data.gov/dataset/cmapss-jet-engine-simulated-data> | 官方公开训练/验证集；按整台发动机隔离 |

- 数据集不进入 Git 仓库，也不进入提交镜像。
- 未使用隐藏测试标签，未把原始数据重新分发。
- 数据使用遵循原始数据集和赛事规则的要求。

## 五、模型服务

- 只调用 PyTRiO 平台提供的千问模型：
  - `Qwen/Qwen3.8-27B`
  - `Qwen/Qwen3.5-4B`（可切换）
- 不调用其他外部模型 API，不使用 Embedding 模型。
- 模型权重不下载、不打包、不进入镜像。
- 提交版本填写模型 ID 与 API Key，Key 由平台持有；镜像只通过 SDK 宿主 RPC 调用，不注入真实 Key。
- 未对千问模型进行再分发或修改权重。

## 六、团队原创内容

以下内容由团队成员编写：

- `harness/`：漂移检测、诊断、动作白名单、门禁、C 额外风险约束、状态机、SDK 桥接、容器入口
- `scripts/`：环境安装、SwanLab 记录、台账、镜像构建、整合打包、离线 SDK 宿主替身
- `tasks/a-gas/experiments/`、`tasks/b-bearing/experiments/`、`tasks/c-engine/experiments/`
- 各任务的 adapter、分析文档、实验记录
- `contest_submission.py` 与 SDK 预测/训练适配代码
- 本仓库的文档与提交材料

未发现从其他项目复制且未声明的代码片段。如后续引入第三方代码，会在本文件追加来源与许可证。

## 七、合规检查清单

- [ ] 镜像内没有模型权重、训练数据、API Key
- [ ] 镜像内没有 SwanLab、Docker、Git 等开发工具
- [ ] 只调用 PyTRiO 的千问模型
- [ ] 不使用 Embedding 模型
- [ ] 不访问其他外部 API
- [ ] 只使用公开训练/验证数据，不使用隐藏标签
- [ ] 官方训练包代码保留版权声明
- [ ] 团队成员新增代码已列明
- [ ] 数据集不进入 Git 和镜像
- [ ] SwanLab 记录已公开
- [ ] 技术报告和运行说明中注明数据与模型来源

## 八、联系方式

如对开源合规有疑问，请联系队长（王福明）或团队指导教师。
