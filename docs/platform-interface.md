# 竞赛平台接口与提交要求

> **2026-11-17 更新**：官方已发布 SDK 1.0.2，现行合同、入口和模型调用方式见
> [`sdk-integration.md`](sdk-integration.md)。下文的“尚未提供 SDK”、环境变量注入 Key、
> `/workspace/batch` 自动探测等是旧版调研记录，不再用于正式平台运行。

> 术语：**A 包**是官方公开训练包，包含 A/B/C 三个任务；
> **私有评测包 B** 是隐藏数据，不是任务 B。任务 B 专指轴承 RUL。

平台：<https://rsi-index.115.zone/>
查看时间：2026-11-14，账号「王福明」（队长）。

> 本文记录只读查看到的内容，不代表官方完整文档。容器运行协议仍需向主办方确认。

## 一、账号与配额

| 项目 | 当前值 |
| --- | --- |
| 队伍账号 | 王福明（队长） |
| 参赛队伍数 | 1 |
| 提交版本 | 0 |
| 评测运行 | 0 |
| 试运行 | 0 / 10（队伍累计，换版本不重置） |
| 正式评测 | 0 / 2（取有效成绩较高的一次） |

## 二、页面结构

- **赛事总览**：流程 提交方案 → 标准运行 → 自动化评测 → 核验与发布
- **队员信息**
- **训练起点**：下载 A/B/C 训练包（与本地公开包内容一致）
- **作品提交**：上传 Harness 镜像、新建提交版本
- **评测运行**：运行记录、重跑申请
- **赛事规则**：评分与材料要求

## 三、镜像提交方式

1. 本地构建镜像
2. `docker save -o harness.tar 你的镜像名:标签`
3. 在「作品提交」上传 `harness.tar`

规则：

- 只接受 `docker save` 的归档；不接受源码 ZIP、Dockerfile、`docker export` 产物
- 上传后状态依次为：上传中 → 等待导入/发布与核验 → **镜像可用**
- 只有「镜像可用」后才能点击「用于新版本」
- 上传完成 ≠ 镜像可用 ≠ 通过模型校验/评测
- 平台会记录镜像 digest

## 四、新建提交版本的表单字段

从平台前端代码确认的字段：

| 字段 | 说明 |
| --- | --- |
| 模型类型 | `sampler`（微调权重）或平台允许的基础模型 |
| 模型标识 | sampler 必须填 PyTRiO 返回的完整 `trio://...` Sampler 路径，不能填基础模型名、训练 ID 或本机路径 |
| PyTRiO API Key | 必填，平台运行时使用 |
| 训练记录链接 | `training_url`，建议填 SwanLab 公开链接 |
| 源码仓库链接 | `source_url`，填 GitHub 仓库 |
| 作品文档 | 上传单个文档，**≤ 2 MiB** |
| 已选择的 Harness 镜像 | 从「镜像可用」的归档中选择 |

提交接口会把上述字段与 `image_archive_id`、`document_id` 一起保存。

## 五、材料与评分（平台通用页）

> 注意：以下技术报告、演示视频等是平台通用/企业赛规范。
> 《校赛选拔规则》第九节对智训引擎只要求三项：模型配置与 Harness 镜像、
> 云端实验记录链接、系统运行说明文档。校赛以规则附件为准。
> 详见 [`school-round-plan.md`](school-round-plan.md)。

提交材料：

- 镜像和源码
- 模型调用信息
- 实验记录链接
- 设计说明
- **技术报告（不超过 10 页）**
- **演示视频（不超过 5 分钟）**
- 来源声明
- 平台没有单独入口的材料随作品文档提交或提供链接

评分：

- 客观 35 分：平均性能提升 15、最差阶段与恢复速度 10、稳定性 5、资源效率 5
- 专家 65 分：方法设计 30、实验分析 15、安全与工业落地 10、报告与答辩 10
- 加分最多 10 分

要求：

- 无人干预运行
- 至少 3 次“读历史—做实验—依据结果决策”的完整记录
- 效果不低于平台基线
- 只使用平台允许的数据，不获取隐藏测试标签
- 每个数据集最多 10 轮优化，最终用隐藏测试数据评测
- Harness 调用 PyTRiO 大模型，参数量不超过 27B

## 六、尚未确认的关键接口

平台前端与训练包中都没有容器运行协议，以下必须向主办方确认：

1. 镜像入口：`ENTRYPOINT`/`CMD` 的约定，是否需要固定路径（如 `/app/run.sh`）
2. 环境变量：`PYTRIO_API_KEY`、模型路径、控制服务地址如何注入
3. 输入目录：批次数据挂载到哪个路径、如何判断“下一批”
4. 输出目录：检查点、指标、决策记录写到哪里、格式要求
5. 运行预算：单次运行时限（平台有 `wall_seconds` 字段）、token 预算
6. 健康检查/心跳：平台如何判断容器存活
7. SwanLab 在评测环境是否可达
8. 试运行与正式评测的触发方式（页面有 `/submissions/{id}/trial` 接口）

## 七、对当前方案的影响

1. **必须补技术报告（≤10 页）和演示视频（≤5 分钟）**，原计划中“不做视频”的判断不再成立。
2. 提交版本需要填 `source_url` 和 `training_url`，仓库和 SwanLab 链接必须提前准备好。
3. 作品文档 ≤ 2 MiB，方法说明不能无限长。
4. 镜像必须能被平台导入并运行，`docker save` 归档要控制在平台允许大小内。
5. 每数据集 10 轮优化的限制要写进 Harness 的配额控制。

## 七·补充 本地容器自测（2026-11-14）

- `Dockerfile`：基于 `python:3.12-slim`，只装 `numpy==1.26.4`，不包含数据、权重
- 构建：`bash scripts/build_image.sh`
- 导出：`dist/harness.tar`，**62 MiB**（镜像 278 MB）
- 入口：`/app/docker/entrypoint.sh`，默认 `python -m harness.platform_runner`

运行时通过环境变量适配平台：

| 变量 | 默认值 | 说明 |
| --- | --- | --- |
| `TASK` | `A` | A / B / C |
| `PACKAGE_ROOT` | `/workspace/package` | 平台挂载的训练包 |
| `BASELINE_CHECKPOINT` | `$PACKAGE_ROOT/checkpoint.npz` | 起始检查点 |
| `BATCH_DIR` | `/workspace/batch` | 含 train.jsonl / validation.jsonl |
| `WORKDIR` | `/workspace/state` | 状态与决策日志 |
| `OUTPUT_DIR` | `/workspace/output` | decision.json / validation.json |
| `PYTRIO_API_KEY` | 空 | 有值时启用 LLM 诊断 |
| `PYTRIO_MODEL` | `Qwen/Qwen3.8-27B` | 模型 ID |
| `FORCE_ACTION` | 空 | 人工指定动作，仅用于试运行 |

实测（4 核 8 GB、`--network none`、挂载 A 包、`FORCE_ACTION=retrain`）：

- 初始化 + 完整闭环耗时约 **5.9 秒**
- 决策 `reject`（Macro-F1 提升不足 0.005）
- 输出 `decision.json`、`validation.json`、`state.json`、`decisions.jsonl`
- 镜像内单元测试 13 项通过（2 项依赖训练包的测试自动跳过）

平台 SDK 到位后只需要改 `platform_runner.py` 里的环境变量名和目录约定，
不需要改 Harness 核心逻辑。

## 七·补充 2 续训与产物约定（11/13 平台通知）

平台明确要求：

1. 必须基于官方 baseline 的训练代码和初始检查点修改，后续轮次使用**平台提供的父检查点**，
   保留真实实验历史。
2. 禁止从头训练新模型冒充续训；禁止只改文件后缀、附带未使用的父检查点、
   补造数据元信息来通过校验。
3. 镜像必须包含**实际运行所需的代码和配置**，并提供**独立预测入口**。
4. 当前模型产物必须符合 `checkpoint.npz` 交付约定，**产物总量 ≤ 64 MiB**。

本仓库的实现：

- 独立预测入口：`docker run ... aiplus-harness:dev predict`
  - 环境变量：`TASK`、`CHECKPOINT`、`INPUT`、`OUTPUT`、`PACKAGE_ROOT`
  - 输入 JSONL 每行 `{"inputs": {...}}`，输出平台预测协议
- 闭环运行结束后把当前模型复制为 `OUTPUT_DIR/checkpoint.npz`
- 同时写出 `artifact_manifest.json` 并检查总量 ≤ 64 MiB
- 实测产物：`checkpoint.npz` 132 KB，全部产物约 **574 KB**
- 预测入口实测：3 条请求全部返回合法分类结果

## 七·补充 3 标准容器约定（主办方未提供 SDK）

完整标准约定见 [`container-contract.md`](container-contract.md)，
镜像内也附带了 `/app/CONTAINER.md`。

老师没有下发容器接口文档，因此镜像按通用约定实现，并自动识别常见挂载路径。

入口：

```bash
/app/docker/entrypoint.sh run       # 或 train / train-cycle
/app/docker/entrypoint.sh predict   # 或 infer / inference
/app/run.sh                         # run 的快捷方式
/app/predict.sh                     # predict 的快捷方式
```

环境变量（都可选）：

| 变量 | 默认/自动识别 |
| --- | --- |
| `TASK` | `A` |
| `PACKAGE_ROOT` | `/workspace/package`、`/data/package`、`/app/package`、`/package` |
| `BASELINE_CHECKPOINT` | 包内 `checkpoint.npz` 或常见挂载位置 |
| `BATCH_DIR` | `/workspace/batch`、`/data/batch`、`/input`、`/workspace/input` |
| `WORKDIR` | `/workspace/state`、`/state` |
| `OUTPUT_DIR` | 优先**真实挂载**的 `/workspace/output`、`/output`、`/data/output` |
| `PYTRIO_API_KEY` | 设置后启用 LLM 诊断 |
| `PYTRIO_BASE_URL` | `https://pytrio.com/api/openai/v1` |
| `PYTRIO_MODEL` | `Qwen/Qwen3.8-27B` |
| `FORCE_ACTION` | 可选，人工指定白名单动作 |

也支持命令行参数：`--task`、`--package-root`、`--checkpoint`、`--batch-dir`、
`--workdir`、`--output-dir`、`--force-action`、`--llm/--no-llm`。

行为：

- 如果平台不挂载训练包，会回退到镜像内的 `tasks/<任务>/baselines`（需要成员代码已打进镜像）
- 输出优先写入真实挂载目录，避免写进容器临时盘
- `run` 输出 `decision.json`、`validation.json`、`state.json`、`decisions.jsonl`、
  `checkpoint.npz`、`artifact_manifest.json`
- `predict` 读取 JSONL 请求，输出平台预测协议；找不到请求文件时可用 validation.jsonl 的 inputs

已实测两种布局：

| 布局 | 包 | 批次 | 输出 | 结果 |
| --- | --- | --- | --- | --- |
| 标准 | `/workspace/package` | `/workspace/batch` | `/workspace/output` | 通过 |
| 替代 | `/data/package` | `/data/batch` | `/data/output` | 通过 |

## 八、下一步

- [ ] 向邓老师/平台管理员索取 Harness 容器接口说明
- [ ] 确认 PyTRiO 在运行环境中的注入方式
- [ ] 确认 SwanLab 是否在白名单
- [ ] 构建 Harness 镜像并 `docker save`
- [ ] 准备技术报告和 5 分钟演示视频
- [ ] 准备 `source_url`（GitHub）和 `training_url`（SwanLab）
