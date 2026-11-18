# 平台提交记录（v4 当前状态，旧版本记录保留）

> **2026-11-18 当前状态**：按队长授权新建 v4，仅修正 v3 将源码仓库误填为 SwanLab 的问题；沿用已就绪的 r2 镜像、基础模型与 `method-r2.txt`。v4 已校验通过，没有发起试运行、选为正式版本或正式评测；校验通过不代表材料审核或评测通过。

## 当前 v4（2026-11-18）

| 项目 | 实际记录 |
| --- | --- |
| 提交版本 / ID | v4 / `2e06757d990574e0193a99fc2b29f7c2` |
| 创建时间 | 2026-11-18 00:01:39（北京时间） |
| 镜像归档 ID | `ec57e7eeaa3d9b58ee61acdbb8d8b99d`，沿用用户上传的镜像 3，ready |
| 镜像本地交付 | `dist/sdk-v3rc-20261117-r2/harness-sdk-v3rc.tar`，65,155,072 字节；平台列表未提供 SHA256，不宣称已完成服务器端逐字节核验 |
| 模型 | 基础模型 `Qwen/Qwen3.8-27B`，完成二次确认 |
| 源码仓库链接 | `https://github.com/man123-yunqi/crmd_bjut` |
| 训练记录链接 | `https://swanlab.cn/@crmd_bjut/industrial-self-evolution` |
| 作品文档 | `method-r2.txt`，10,387 字节；下载内容摘要与本地一致 |
| 文档 SHA256 | `33d1199f52938b4aceec8932aec32d98be089ac5121f81384a6d856192c99493` |
| 平台校验 | valid，`validation_error` 为空 |
| 记录 / 材料审核 | 待审核，`records_complete`、`materials_complete` 为 null |
| 正式版本 / 新运行 | 创建校验时 `selected=false`，本助手未启动；用户发起的 v4 运行 `8bffeb9699805e3825d8886ef4a71a56` 在 2026-11-18 只读复核中仍为 running、score=null、eligible=false，尚无报告或成绩（证据 `.tmp-tests/platform/v4-status-20261118/v4-runs-readonly.json`）；本助手未启动、停止或重跑该运行 |
| 证据目录 | `.tmp-tests/platform/sdk-v4-correction-20261117/`，含创建回执、校验回执、最终复核和截图 |

仅新建并校验一次 v4，没有重新上传镜像，没有删除或修改 v3，没有启动任何训练/评测。提交前只读列表中最新运行 `b98761f6a672d3c369693d3b6c005aa9` 属于 v2，状态 completed、score=null、eligible=false；它不是 v4 的成绩，不能仅据 completed 宣称评测通过。当前源码快照仍未 commit/push，GitHub 链接修正不等于代码已经发布。

## v2 后续成功试运行（2026-11-18 只读复核）

运行 `b98761f6a672d3c369693d3b6c005aa9` 属于 v2，状态 completed，报告明确训练、用量结算与记录完整；总用量 100,231 tokens、训练时间 4,687.905 秒。试运行 score=null、eligible=false，不代表正式评分或材料审核已通过。

A 共8个候选，均未晋级；报告明确宿主未返回可识别的父/候选公开指标。B/C十轮均保留。平台最终指标为 A Macro-F1 0.406823、B RMSE 720.06594、C RMSE 56.22592，验证样本与本地公开集不同，不能直接横比或拿其隐藏标签调参。报告不含原始 RPC 帧，具体指标字段映射仍未确证；工作区仅新增安全的结构诊断并调整无漂移提示，没有降低门禁。原始证据：`.tmp-tests/platform/v2-reference-nf1xgfgd/`。

A 第3—5轮可作“读历史→假设→实验→决策”的报告级完整迭代证据（分别引用 2/3/4 条历史、各 2 次真实模型回执，父→候选 Macro-F1 为 .696943→.898454、.696943→.898454、.691287→.896601），但三轮均因宿主指标不可识别而保留父模型，不能写成已采用。证据：`.tmp-tests/platform/host-summary-evidence-20261118-un89avkd/closed-loop-v2-A-rounds-03-05.json`；现行前端只提供 `/runs/{id}/report`，没有候选文件、原生状态或原始 RPC 下载入口，因此不据此猜测新字段映射。

2026-11-18 新成员代码的本地真实训练已另行完成，最终模型与云端记录见 `workdir/final-models-20261118/manifest.json`、[`swanlab-ledger.md`](swanlab-ledger.md)；没有据此创建新平台版本或启动运行，也没有改动冻结 r2 镜像。

## 以下为 v2 的历史观察记录

> **2026-11-17 当时状态**：B 同步版 SDK 镜像已上传，v2 校验通过，但当时记录的真实试运行已失败：`failure_kind=unknown`、`report=null`，平台要求联系管理员核查、暂勿重复运行。不能据此确认代码故障或平台故障。流程图、PyTRiO 与 SwanLab 核查见 [`competition-flow-and-diagnosis.md`](competition-flow-and-diagnosis.md)。
> 当时镜像为 `dist/sdk-v2-b-9719ed9/harness-sdk-v2.tar`；当前 r2 本地验收见
> [`sdk-integration.md`](sdk-integration.md)、[`sdk-validation.md`](sdk-validation.md)。

## 历史 v2（2026-11-17）

| 项目 | 实际记录 |
| --- | --- |
| 镜像归档 ID | `3a86fa3adcbb2e845199ccc055fea91a`，状态 ready |
| 镜像 SHA256 | `36561c687d1684d7c273225990da3b103a068cee04768a01276c48684efbe567` |
| 镜像上传时间 | 2026-11-17 12:05:06（北京时间） |
| 提交版本 | v2，`bb5e90130cadd9a5ba370ef7dc1eff94` |
| 创建时间 | 2026-11-17 12:11:12（北京时间） |
| 模型 | 基础模型 `Qwen/Qwen3.8-27B`，已完成二次确认 |
| 作品文档 | 最新 SDK 材料中的 `01_方法说明/方法说明.md` |
| 平台校验 | valid（校验通过） |
| 试运行 ID | `9923c25e9bf7fe06aebbdd35552841ca` |
| 试运行发起时间 | 2026-11-17 12:13:15（北京时间） |
| 最新已观察状态 | failed；failure_kind=unknown，report=null（2026-11-17 只读复核） |
| 实时配额 | 试运行 1 / 10，剩余 9；正式评测 0 / 2 |
| 唯一启动 | 仅点击 v2 试运行按钮一次；现行页面直接入队，没有额外确认弹窗 |
| 证据目录 | `.tmp-tests/platform/sdk-v2-trial-za9fr4z9/` |

用户已明确授权新镜像和作品文档上传、v2 创建与校验、一次真实试运行及指定模型调用；未进行第二次试运行、选为正式版本或正式评测。密钥只填平台密码输入框，未输出到日志或截图；实际模型调用数量、费用及平台结果仍待报告确认。

此前只读监测遇到 `preparing` 未识别状态而停止，该脚本退出不代表平台运行失败；本次重新查询确认平台终态确为 failed，脱敏证据保存在 `submission-and-run-audit.json`。v2 的 `training_url` 已填写团队 SwanLab 项目，匿名访问与最新云端清单已核对，但 `records_complete`、`materials_complete` 仍为 null，不代表审核通过。失败不自动重跑。源码仓库尚未推送当前 SDK 工作区，镜像和交付源码快照为本次实际代码证据；正式提交前须确认源码发布方式。

本次操作前平台显示试运行 0 / 10，且运行列表为空，与下面历史 v1 记录不同；此处仅记录实时观察，不推断是否为管理员补次或清理历史。

## 以下为旧 v1 历史记录，不代表当前状态

## 基本信息

| 项目 | 内容 |
| --- | --- |
| 平台 | <https://rsi-index.115.zone/#submissions> |
| 队伍 | 从容面队 |
| 队长账号 | 王福明 |
| 截止 | 11 月 18 日 17:00 |
| 试运行 | 0 / 10 |
| 正式评测 | 0 / 2 |

## 提交版本字段

| 字段 | 草稿值 |
| --- | --- |
| 模型类型 | 基础模型（未训练 Sampler 时） |
| 模型 | `Qwen/Qwen3.8-27B` |
| PyTRiO API Key | 从 PyTRiO 控制台复制，只填表单，不写文档 |
| 训练记录链接 | A/C 用下文的 SwanLab 链接，B 集成后补 |
| 源码仓库链接 | `https://github.com/man123-yunqi/crmd_bjut` |
| 作品文档 | 方法说明或运行说明，≤2 MiB |
| Harness 镜像 | `dist/harness.tar`，上传后选择「镜像可用」并「用于新版本」 |

如果后续通过 PyTRiO 训练了 Sampler，把模型类型改为 Sampler，
并粘贴 `save_weights_for_sampler` 返回的完整 `trio://` 路径。

## 当前结果

| 任务 | 基线 | 当前候选 | 备注 |
| --- | --- | --- | --- |
| A 气体识别 | Macro-F1 0.7140 | 0.9188–0.9281 | pair-head 有选择偏差，报告区间 |
| B 轴承 RUL | RMSE 681.16 | 608.66（两轮续训） | hidden=96 + log1p + weight_decay=0.001，lr=0.001，120 epoch；不再加 asym |
| C 发动机 RUL | RMSE 52.8686 | 51.0736 单次；51.3905 ± 0.5981（3 seed） | 主推 lr=0.001、100 epoch |

## 公开实验记录

- A：<https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/vlfechku>
- B：<https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/j8hslv35>
- C：<https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/uzrlhxse>
- 团队项目：<https://swanlab.cn/@crmd_bjut/industrial-self-evolution>

## 镜像

**已上传**：2026-11-16 21:07:54，平台状态「镜像可用」，原归档 62.0 MiB。

**提交版本 v1 已创建**：2026-11-16 21:15:27

- 模型类型：基础模型
- 模型：`Qwen/Qwen3.8-27B`
- 镜像：已选择（archive id `97b8d764f65da10663b8c7643e1e4b15`）
- 训练记录：`https://swanlab.cn/@crmd_bjut/industrial-self-evolution`
- 源码：`https://github.com/man123-yunqi/crmd_bjut`
- 作品文档：`方法说明.md`
- 平台校验：**校验通过**
- 状态：草稿；记录审核、材料审核待审核

## 试运行记录

| 时间 | 状态 | 配额 |
| --- | --- | --- |
| 2026-11-16 21:17:06 | **运行失败（platform）** | 1 / 10，剩余 9 |

- 运行 ID：`5a80bc27f78ace328793f34f1f09ee9c`
- 运行类型：试运行，不计分
- 报告：未生成
- 失败详情：见 [`trial-failure-report.md`](trial-failure-report.md)
- 运行页：`https://rsi-index.115.zone/#runs`

```bash
bash scripts/build_image.sh
sha256sum dist/harness.tar
```

- 文件：`dist/harness.tar`
- 大小：约 62 MiB
- 架构：linux/amd64
- 内容：Harness、A/B/C 代码、配置；不含数据、权重、API Key
- 产物：`checkpoint.npz` + decision/validation，总量约 0.2–1 MB
- 上传截图：`.tmp-tests/platform/upload-ready.png`

提交前重新构建后，把新的 SHA256 记录到实验台账。

## 上传步骤（等 B 集成后）

1. 登录平台 → 作品提交
2. 上传 `dist/harness.tar`
3. 等待状态变为「镜像可用」
4. 点击「用于新版本」
5. 新建提交版本，填写上面的字段
6. 保存后平台做模型校验和续训协议验证
7. **本地验证通过后再考虑试运行**，不要先烧配额

## 不要做的事

- 不要在 B 集成前上传最终镜像
- 不要把 API Key 写进文档或截图
- 不要上传源码 ZIP 或 `docker export` 产物
- 不要在本地镜像未自测前使用试运行
