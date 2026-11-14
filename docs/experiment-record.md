# 实验记录最小规范

每个会影响模型选择、系统行为或评分证据的实验都要单独建立 SwanLab run。

## 命名

`<日期>_<负责人>_<阶段>_<模型或策略>_<数据版本>_<关键改动>_<seed>`

示例：`20261113_X_p10_harness-v1_gas-v1_psiwindow128_s42`

建议固定的阶段标签：

- `p00`: 环境与云端连通性冒烟测试
- `p10`: 基线复现
- `p20`: 漂移检测与归因
- `p30`: 策略搜索或模型层自更新
- `p40`: 端到端闭环评估
- `p50`: 提交候选与复现审计

## 必填 config

- `hypothesis`: 本实验要验证的一句话假设
- `git_commit`: 代码提交哈希
- `dataset_version`: 数据版本及其清单位置
- `dataset_sha256`: 关键数据文件的校验值
- `split`: 训练、验证、测试划分
- `model_name`: 模型名称和来源
- `model_revision`: 权重或仓库版本
- `hyperparameters`: 学习率、batch size、epoch、优化器等
- `seed`: 随机种子
- `hardware`: GPU 型号和数量
- `environment`: Python、PyTorch、CUDA、关键包版本
- `docker_image`: 若使用容器，填写镜像 digest
- `compute_budget`: GPU 时长或最大训练额度

## 必填指标与证据

- 质量指标：任务主指标、各子集指标、失败案例数量
- 计算指标：GPU 时长、显存峰值、吞吐、端到端耗时
- 稳定性：多个 seed 的结果和波动范围
- 闭环指标：漂移发现时延、归因准确度、策略成功率、回滚次数
- 产物：最终 checkpoint 的外部存储地址和 SHA256
- 结论：接受、拒绝或待复核，以及下一步动作

## 协作规则

- 每位成员使用自己的账号和个人 API Key，再加入同一个团队/项目。
- 不共享账号；不把 API Key 写进代码、截图、聊天记录或 Git。
- 每个实验只保留一个负责人；实验链接登记到团队实验台账。
- 提交候选必须能由 `git_commit + config + 数据版本 + 镜像 digest` 重新构建。
- 云端记录至少保留到赛事结束并完成成绩复核。

