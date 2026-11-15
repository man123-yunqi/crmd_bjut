# SwanLab 训练记录指南

SwanLab 用于记录工业模型的训练过程，平台要求记录**公开可访问**，
至少覆盖三次迭代。每位成员使用自己的账号，不共用 Key。

## 1. 登录（每人一次）

```bash
wsl -d Ubuntu-22.04
source ~/.venvs/aiplus/bin/activate
swanlab login
swanlab verify
```

也可以不交互登录：

```bash
swanlab login -k 你的API_KEY
```

Key 在 SwanLab 网页的个人设置里；不要写进代码、截图或聊天记录。

## 2. 用脚本跑训练并自动记录

仓库提供了 `scripts/train_logged.py`：调用官方 `baselines.train`，
训练完成后把每个 epoch 的 loss、验证指标和最终指标上传到 SwanLab。

### A 气体识别

```bash
python scripts/train_logged.py \
  --package-root tasks/a-gas --profile A \
  --train 竞赛训练包/cpu-a-guide-20261110-v1/public/train.jsonl \
  --validation 竞赛训练包/cpu-a-guide-20261110-v1/public/validation.jsonl \
  --from-baseline 竞赛训练包/cpu-a-guide-20261110-v1/checkpoint.npz \
  --epochs 5 --output tasks/a-gas/runs/p10-baseline \
  --experiment-name 20261115_member2_p10_gas-baseline_v1_none_s42 \
  --member member2 --stage p10 --hypothesis "复现官方基线"
```

### B 轴承 RUL

```bash
python scripts/train_logged.py \
  --package-root tasks/b-bearing --profile B \
  --train 竞赛训练包/cpu-b-rul-20261110-v1/public/train.jsonl \
  --validation 竞赛训练包/cpu-b-rul-20261110-v1/public/validation.jsonl \
  --from-baseline 竞赛训练包/cpu-b-rul-20261110-v1/checkpoint.npz \
  --label-provenance configs/labels-provenance.b.json \
  --epochs 5 --output tasks/b-bearing/runs/p10-baseline \
  --experiment-name 20261115_member3_p10_bearing-baseline_v1_none_s42 \
  --member member3 --stage p10 --hypothesis "复现官方基线"
```

### C 发动机 RUL

```bash
python scripts/train_logged.py \
  --package-root tasks/c-engine --profile C \
  --train 竞赛训练包/cpu-c-guide-20261110-v1/public/train.jsonl \
  --validation 竞赛训练包/cpu-c-guide-20261110-v1/public/validation.jsonl \
  --from-baseline 竞赛训练包/cpu-c-guide-20261110-v1/checkpoint.npz \
  --epochs 5 --output tasks/c-engine/runs/p10-baseline \
  --experiment-name 20261115_member4_p10_engine-baseline_v1_none_s42 \
  --member member4 --stage p10 --hypothesis "复现官方基线"
```

注意事项：

- `--output` 必须是**新目录**，已存在会报错
- 续训第二轮把 `--from-baseline` 换成 `--resume 上一轮/checkpoint.npz`
- `--package-root` 用 `tasks/<任务>` 时会跑你们改过的代码
- 训练结果一定会保留，SwanLab 上传失败不会丢模型

## 3. 脚本自动记录的字段

SwanLab config：

- `hypothesis`：本实验假设
- `git_commit`：当前提交
- `dataset_version`、`dataset_sha256`：数据版本与校验
- `split`：训练/验证划分
- `model_name`、`model_revision`：模型与父检查点
- `hyperparameters`：epochs、学习率、batch size
- `seed`、`hardware`、`environment`、`compute_budget`
- `stage`、`output`

曲线：

- `train/loss`：逐 epoch 损失
- `validation/accuracy`、`validation/macro_f1`（A）
- `validation/mae`、`validation/rmse`（B/C）
- `final/*`：最终验证指标

## 4. 让记录公开（必须手动设置一次）

`public=True` 只影响新建 run 的默认值，**不会把已有的私有项目改成公开**。
第一次使用时要在网页里设置：

1. 登录 <https://swanlab.cn>
2. 打开项目 `crmd_bjut / industrial-self-evolution`
3. 项目设置 → 可见性/公开 → 设为公开
4. 用**无痕窗口**打开 run 链接，确认不登录也能看到指标

提交前把链接填进 `docs/ledger.md` 和 `tasks/<任务>/README.md`。

## 5. 命名规范

```
<日期>_<负责人>_<阶段>_<模型或策略>_<数据版本>_<关键改动>_<seed>
```

阶段：

- `p00` 连通性冒烟
- `p10` 基线复现
- `p20` 漂移与归因
- `p30` 策略或模型更新
- `p40` 闭环评估
- `p50` 提交候选

## 6. 离线与调试

```bash
# 只训练，不联网
python scripts/train_logged.py ... --mode offline

# 只验证脚本，不上传也不落盘
python scripts/train_logged.py ... --mode disabled
```

## 7. 团队协作：一个项目记录所有人

原则：**一个组织、一个项目、每人自己的账号**。不要每人建一个项目，
也不要共用账号或 API Key。

1. 组织管理员在 SwanLab 组织 `crmd_bjut` 的成员管理里邀请三名组员
2. 每人在自己的 WSL 里 `swanlab login`，使用自己的 Key
3. 所有实验都记录到 `industrial-self-evolution` 项目
4. 用 `scripts/train_logged.py` 跑训练，自动带上：
   - tag：阶段（p10/p20/...）、任务（A/B/C）、成员
   - group：可选，建议用 `A-gas` / `B-bearing` / `C-engine`
5. 项目公开设置一次，所有 run 都会继承

队长每天汇总一次：

```bash
source ~/.venvs/aiplus/bin/activate
python scripts/swanlab_ledger.py
```

会生成 `docs/swanlab-ledger.md`，包含每个人的运行数、实验名、假设和链接。
发现某人没有记录时，直接对照台账催办。

验收标准（每人）：

- 至少 3 条记录：基线 `p10` + 2 轮改进实验
- 每条都有公开链接
- 实验名包含负责人、阶段、任务和关键改动

## 8. 常见问题

| 现象 | 处理 |
| --- | --- |
| `You are not logged in` | 先 `swanlab login` |
| `API key is required` | 检查 `.env` 里是否有一行空的 `SWANLAB_API_KEY=`；它会让 SDK 跳过 `.netrc` 登录。注释掉该行即可 |
| 上传失败但训练完成 | 结果已保留，修好网络后用 `--mode online` 重跑记录 |
| 项目里看不到运行 | 检查 project / workspace 是否为 `industrial-self-evolution` / `crmd_bjut` |
| 看不到别人的运行 | 确认对方已加入 `crmd_bjut` 组织，且登录的是自己的账号 |
| 链接提示“登录后查看” | 项目还是私有，到网页项目设置里改为公开 |
| 想记录额外指标 | 在脚本的 `swanlab.log` 处追加字段 |
