# 平台提交草稿（截至 11/16 16:10）

> 这是提交信息草稿，**尚未上传任何东西**。
> B 集成完成、镜像冻结后再执行上传。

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
