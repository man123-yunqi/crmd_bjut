---
report: crmd_bjut · 智训引擎 · 交接与接线修复
generated_at: 2026-11-18T10:46:00+08:00
repo: man123-yunqi/crmd_bjut
audience: 队长的 AI 助手（可执行）
deadline_hard: 2026-11-18T17:00:00+08:00
repo_state:
  main: 9aae227f7c8b   # 旧版：C/A 的新代码未合并
  feat_a_gas: ffbaf8495331
  feat_b_bearing: a428e68a2602
  feat_c_engine: 022f9cca1d04
  feat_harness: a0c995abbece
verdict: >
  GitHub 上有改进代码，但按当前 main 构建的镜像“引擎里用不到”：
  C 的 condition 代码不在 main、config 又不传参；A 的乙烯头不在 main 且 pair-head 增益低于门禁；
  B 的传参正确但 retrain_epochs=120 会过拟合。不修复，平台复现旧结果（A 隐藏 Macro-F1≈0.41）。
actions_required: [merge_branches, patch_configs, verify_locally, rebuild_image]
expected_after_fix: {A_macro_f1_hidden: "≈0.53", B_rmse_hidden: "≈633", C_rmse_hidden: "≈37.3"}
---

# 交接报告：让三个任务的改进真正接进引擎（17:00 截止）

> 读者：队长的 AI 助手。目标：用最少的步骤，把 GitHub 上已有的改进**正确接到 Harness**，并重建镜像。
> 本文所有结论都附了可复核的证据（文件、路径、缺失的参数、提交号）。**不要凭感觉改模型；先按 §3 接线，再按 §5 验收。**

## 0. 一句话

现在直接 `main` 构建镜像，等于重复上次的平台试运行：三个任务 10/10 轮“未训练/保留父模型”，A 隐藏 Macro-F1≈0.41、B 隐藏 RMSE≈720、C 隐藏 MAE≈41.3。
根因不是模型不行，是**代码没合并 + 配置没启用**。修好接线后预期 A≈0.53、B≈633、C≈37.3（外推，非承诺）。

## 1. 证据：main 当前的真实状态

| 检查项 | 结果 | 证据 |
|---|---|---|
| `harness/baseline.py` 是否透传 `extra_train_args` | ✅ 会透传 | main:harness/baseline.py（4,710 B）`extra = config.get("extra_train_args") or []; cmd += ...` |
| main 的 C 训练器是否支持 condition 参数 | ❌ 不支持 | main:tasks/c-engine/baselines/train.py 9,735 B，无 `--condition-normalize/--condition-columns/--parent-blend-alpha/--target-transform` |
| feat/c-engine 的 C 训练器 | ✅ 支持 | 同一文件 17,902 B，四个参数齐全；feature 分支 `022f9cc` |
| main 的 A 训练器支持哪些头 | ⚠️ 仅 `--pair-head` | main:tasks/a-gas/baselines/train.py 11,068 B；**无** `--ethylene-head/--within-sensor-head/--head-only` |
| feat/a-gas 的 A 训练器 | ✅ 支持三个头 | 分支 `ffbaf849`，候选 Macro-F1 .92965（乙烯头）、.93258（within-sensor 头） |
| main 的 B 训练器 | ✅ hidden/log1p/weight-decay/asym | main:tasks/b-bearing/baselines/train.py 12,055 B；**无** `--save-best/--selection` |

配置现状（main）：

```text
A: extra_train_args=["--pair-head"]                      retrain_epochs=3    gate min_delta=0.005(绝对)
B: extra_train_args=["--hidden","96","--log1p","--weight-decay","0.001"]  retrain_epochs=120  lr=0.001
C: extra_train_args=[]                                   retrain_epochs=100  无 learning_rate → profile lr=0.002
```

为什么这组配置“必然全拒”：

- **C**：无 condition 代码 + 无传参 → 纯 100ep/lr0.002 续训，公开验证约 51.23 > 父 51.07 → 门禁拒绝 → 保留父模型。
- **A**：pair-head 在早期父模型上 .9281，相对队长父 .9239 只有 **+.0042 < .005** → 拒绝（且 main 没有更强的乙烯头/within-sensor 头可传）。
- **B**：B 自己的记录显示 5 epoch 续训 599.53（−1.5%），8 epoch 已回到 636；`retrain_epochs=120` 会严重过拟合 → 拒绝。

## 2. 目标与非目标

**目标**：A/B/C 的候选在 Harness 里**每轮会被 accept**，镜像从合并后的 main 构建，平台隐藏集体现改进。

**非目标/禁止**：
- 不改门禁阈值、不改协议、不用 validation 拟合参数、不上传权重/数据/Key。
- 不单独用某个 feature 分支构建镜像（会缺其他任务目录）。
- 不在 17:00 后再动结构（只允许配置级回滚）。

## 3. 必做动作（按顺序）

### A1. 合并三分支到 main（队长在本地 git 做）

```bash
git fetch origin
git checkout main
git pull --ff-only origin main
git merge --no-ff origin/feat/a-gas      # ffbaf84
git merge --no-ff origin/feat/b-bearing  # a428e68
git merge --no-ff origin/feat/c-engine   # 022f9cc
# 若冲突：tasks/<task>/ 目录一律"取 feature 分支版本"，配置冲突取本报告 §A2
git push origin main
```

合并后自检（应全部存在）：

```bash
grep -q -- "--condition-normalize" tasks/c-engine/baselines/train.py && echo C-OK
grep -q -- "--ethylene-head"      tasks/a-gas/baselines/train.py   && echo A-OK
grep -q -- "--hidden"             tasks/b-bearing/baselines/train.py && echo B-OK
```

### A2. 三份配置（本 PR 已提供整文件，可直接覆盖）

`configs/harness-c.member.json`（本 PR 的 `configs/harness-c.member.json`）：

```jsonc
"extra_train_args": ["--condition-normalize", "kmeans6", "--condition-columns", "settings"],
"actions": { "retrain_epochs": 150, "more_epochs": 150,
             "learning_rate": 0.001, "lower_lr_factor": 0.5, "allow_rollback": true }
```

`configs/harness-a.member.json`：

```jsonc
"extra_train_args": ["--ethylene-head", "--head-only"],
"actions": { "retrain_epochs": 0, "more_epochs": 0,
             "lower_lr_factor": 0.5, "allow_rollback": true }
```

> 为什么 `retrain_epochs=0`：A 的 `--head-only` 强制 `epochs=0`（train.py 里 `head-only requires ... zero MLP epochs`），而 harness 每轮都会把 action 的 epochs 作为 `--epochs` 传给训练器。设 0 才能走进只训头路径；每轮只拟合 ridge 头（约 0.01 s）。

`configs/harness-b.member.json`：

```jsonc
"actions": { "retrain_epochs": 5, "more_epochs": 5,
             "learning_rate": 0.001, "lower_lr_factor": 0.5, "allow_rollback": true }
```

### A3. 本地验证（合并+配置改完后，构建前）

对每个任务各跑一轮强制 retrain（不要等平台次数）：

```bash
export BASELINE_CPU_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m harness.cli init --config configs/harness-c.member.json
python -m harness.cli run  --config configs/harness-c.member.json --force-action retrain
tail -n 1 workdir/c-member/decisions.jsonl   # 期望 "decision": "accept"
```

A/B 同理（`--config configs/harness-a.member.json`、`configs/harness-b.member.json`）。判定：
- `accept` → 接线成功；
- `reject` 且 `primary metric ... < required` → 参数没进去，检查 `extra_train_args` 是否被合并覆盖；
- 训练报错 `baselines/ not found` → 合并缺失，回到 A1；
- A 报 `head-only requires ...` → `retrain_epochs` 没设 0。

### A4. 重建镜像

```bash
bash scripts/build_image.sh     # 产物 dist/harness.tar，应 ≤2 GB
```

镜像要求（详见 C 侧已交付的《镜像打包要求-给组长》）：python:3.12-slim/linux-amd64、numpy 1.26.4、入口 run=`python -m harness.platform_runner` / predict=`harness.platform_predict`、不含权重/数据/Key、只读根目录、单 BLAS 线程。

### A5. 平台提交

上传 `dist/harness.tar` + 填模型 ID/SwanLab 链接 → 先试运行 1 次确认“每轮 accept”，再用正式评测（2 次机会）。

## 4. 预期结果（用于验收，不是承诺）

| 任务 | 父模型（公开验证） | 候选（公开验证） | 旧试运行隐藏 | 修复后隐藏（外推） |
|---|---:|---:|---:|---:|
| A | .923898（Macro-F1） | .929653（乙烯头）/ .932577（within-sensor） | .406823 | **≈.53** |
| B | 608.6577（RMSE） | 599.5325 | 720.066 | **≈633** |
| C | 51.0736（RMSE） | 46.5584 | 41.287（MAE） | **≈37.3** |

外推方法：旧试运行的“隐藏/公开”比例（A .4068/.7140≈0.57；B 720.07/681.16≈1.06；C 41.29/38.90≈1.06）套到新公开值上。隐藏集漂移更大，实际可能低于此值。

## 5. 验收清单（逐项打勾）

- [ ] main 上三个 grep 自检通过（§A1）
- [ ] 三份 config 与 §A2 一致（`git diff` 为空）
- [ ] C 本地 run：decisions.jsonl 首轮 `accept`，候选 RMSE ≈46.5
- [ ] A 本地 run：`accept`，候选 Macro-F1 ≈.9297（或 .9326）
- [ ] B 本地 run：`accept`，候选 RMSE ≈599.5
- [ ] 镜像 tar ≤2 GB，`docker run --rm ... predict` 冒烟通过
- [ ] 平台试运行 1 次：10 轮中至少首轮为 `accept`，不再出现“未训练”
- [ ] 未上传权重/数据/Key；未改门禁阈值

## 6. 回滚

- 配置回滚：`git checkout origin/main -- configs/harness-*.member.json`（本 PR 之前的状态）。
- 模型回滚：平台侧保留父模型即可；A/B/C 的 adapter `rollback()` 都有 `checkpoint.parent.json` 指针。
- 合并回滚：`git revert -m 1 <merge-sha>`，不要 `reset --hard`。

## 7. 已知风险

1. A 的乙烯头要求训练批次 Ethanol/Ethylene 各 ≥20 条；不足会抛 `InsufficientEvidence`，harness 会记录失败并保留父模型（不崩，但该轮不训练）。
2. A 的 pair-head 与乙烯头**不能同时**开（`head-only` 要求恰好一个头）；本配置选乙烯头，不要额外加 `--pair-head`。
3. B 的 5 epoch 是公开验证峰值，属于温和调参；隐藏集若分布差异更大，可能只兑现一部分 1.5%。
4. C 的 condition 聚类只用 public/train 拟合；隐藏工况若出现新簇，条件化可能放大外推误差（已在 C 报告中披露，配 blend 0.75 只作安全阀、默认关闭）。
5. 合并冲突时不要把 main 的旧版 `tasks/*/baselines/train.py` 覆盖 feature 版本，否则参数又消失。

## 8. 给“队长的 AI”的最短执行摘要

```text
1) merge origin/feat/a-gas, origin/feat/b-bearing, origin/feat/c-engine 到 main（目录取 feature）
2) 用本 PR 的 3 份 configs 覆盖（A: --ethylene-head --head-only & retrain_epochs=0；
   B: retrain_epochs=5；C: --condition-normalize kmeans6 --condition-columns settings & lr=0.001 & 150ep）
3) 本地 harness.cli run --force-action retrain，确认 decisions.jsonl 为 accept
4) bash scripts/build_image.sh → 上传平台 → 试运行 1 次确认 accept → 正式评测
5) 不满足验收就回滚配置；不要用 main 旧代码直接构建镜像。
```
