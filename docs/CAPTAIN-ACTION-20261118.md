# 给队长的行动报告：让 C 的 46.56 在平台生效（11/18 11:40）

> 写给队长的 AI / 队长本人。所有结论都有文件或平台数据支撑，不需要再猜测。
> 本报告不修改任何代码，只说明"差哪一步"和"怎么补"。

## 0. 一句话

**C 的代码已经在 `main` 里了，唯一没生效的是 `configs/harness-c.member.json` 少了两个参数**——同一个 `main` 镜像里，C 会按旧配置跑出 51.2 的候选，被门禁拒掉；只要把这 3 行配置换成 `feat/c-engine` 的版本（SHA-256 `fafce5d1…`），候选就是 **46.56**。

---

## 1. 现状核查（截至 11/18 11:40）

### 1.1 平台

- 评测运行记录只有 **3 条试运行**：11/18 05:26、11/18 00:11、11/17 19:02；
- **正式评测 0/2**，一次没用；
- 最新那条（05:26）逐轮看：
  - A：10/10 轮"候选未采用，保留此前模型"，最终采用起始模型，隐藏 Acc 0.4959 / Macro-F1 0.4068；
  - C：10/10 轮"候选未采用"，公开指标停在 52.8686 / 38.90；
  - 平台 Token 用量 357,877（旧轮 94,538），说明决策调用发生了，但"训练→门禁→采用"没有打通。

**结论：平台上现在展示的不是 C 的新版本，是旧配置的结果。**

### 1.2 仓库

| 对象 | 状态 |
|---|---|
| `main` | `7604b35`，**已包含** C 的工况训练代码（`tasks/c-engine/baselines/train.py` 17,902 B，三个参数都在）和 `harness/sdk_runner.py`（24,233 字符） |
| `main` 的 C 配置 | `extra_train_args: []`、`retrain_epochs: 100`、`learning_rate: 0.001` ← **问题在这里** |
| `feat/c-engine` | `7ef1017`，比 main 多 11 个提交、少 35 个（主要是 C 的验证与文档） |
| `feat/c-engine` 的 C 配置 | `extra_train_args: ["--condition-normalize","kmeans6","--condition-columns","settings"]`、`retrain_epochs: 150`、`learning_rate: 0.001`，SHA-256 `fafce5d19591f5666250d15b3a11d6fa2575f07f487a006d285c950f482b8d81` |
| PR #7 | open，但 `mergeable: false`（main 前进后冲突），**不是必须的** |

### 1.3 为什么 05:26 那轮 C 还是 52.87

`main` 的 C 配置没有传条件化参数 → 训练走全局标准化，100 epoch @ 0.001 的候选约 51.2，高于父模型 51.0736 → 门禁（相对改善 ≥1%）拒绝 → 每轮都保留父模型。数字与现象完全吻合。

---

## 2. 最小修复（推荐，5 分钟）

### 2.1 只改一个文件

把 `main` 的 `configs/harness-c.member.json` 换成下面内容（即 `feat/c-engine` 上的版本）：

```json
{
  "task": "C",
  "profile": "C",
  "package_root": "tasks/c-engine",
  "baseline_checkpoint": "../../竞赛训练包/cpu-c-guide-20261110-v1/checkpoint.npz",
  "workdir": "workdir/c-member",
  "data": {
    "train": "../../竞赛训练包/cpu-c-guide-20261110-v1/public/train.jsonl",
    "validation": "../../竞赛训练包/cpu-c-guide-20261110-v1/public/validation.jsonl"
  },
  "extra_train_args": [
    "--condition-normalize", "kmeans6",
    "--condition-columns", "settings"
  ],
  "drift": {
    "psi_threshold": 0.2,
    "ks_threshold": 0.2,
    "label_shift_threshold": 0.1,
    "metric_drop_threshold": 0.1,
    "force_rollback_on_drop": true
  },
  "gates": {
    "metric": "rmse",
    "direction": "lower",
    "min_delta": 0.01,
    "max_group_delta": 0.05,
    "max_train_seconds": 900
  },
  "actions": {
    "retrain_epochs": 150,
    "more_epochs": 150,
    "learning_rate": 0.001,
    "lower_lr_factor": 0.5,
    "allow_rollback": true
  },
  "llm": {
    "enabled": false,
    "base_url": "https://pytrio.com/api/openai/v1",
    "api_key_env": "PYTRIO_API_KEY",
    "model": "Qwen/Qwen3.8-27B",
    "max_tokens": 512,
    "timeout": 120,
    "retries": 1,
    "enable_thinking": false
  }
}
```

命令：

```bash
git checkout main
git pull
git checkout feat/c-engine -- configs/harness-c.member.json
sha256sum configs/harness-c.member.json      # 应为 fafce5d1...
git commit -m "config(c): enable settings-condition normalization (RMSE 46.56)"
git push origin main
```

### 2.2 为什么不用合并整个分支

`feat/c-engine` 落后 main 35 个提交，合并会有冲突；而 C 的**代码** main 已经有了（7cd4ca9），本次只差配置。合并分支只在"想同步 C 的 README/analysis 等文档"时才需要，不影响平台成绩。

---

## 3. 验证（两条，任选其一或都做）

### 3.1 最省事：直接重建镜像 + 正式评测

构建后**不需要试运行**也能确认：

- 正式评测只 2 次，但镜像里配置错了就是 0 分，所以更稳的做法是先用 1 次试运行；
- 如果时间只够一次，**先跑一次试运行**，看 C 第 1 轮是否出现 `候选采用`：
  - 采用 → 立刻正式评测；
  - 未采用 → 保留 2 次正式次数，翻 `decisions.jsonl` 查原因（父指标读取、训练失败、门禁）。

> 时间账：最新试运行总运行 4,088 s（≈68 分钟）。现在 11:40，17:00 截止，够"试运行 + 正式"两轮；但前提是镜像在 13:30 前重建完。

### 3.2 更稳：本地先跑一轮闭环（约 3 分钟，不消耗平台次数）

```bash
cd <repo>
python -m harness.cli run --config configs/harness-c.member.json \
  --batch <一批真实数据> --force-action retrain
```

看 `workdir/c-member/decisions.jsonl`：

- 第 1 条应有 `action.name = "retrain"`、`candidate rmse ≈ 46.5`、`gate.accepted = true`；
- 父指标应能读到（不是空/NaN）。

---

## 4. 已独立验证的事实（供答辩/报告引用）

把 GitHub 上 `feat/c-engine` 的 tar 包原样拉到干净目录，用仓库里的 config 跑：

| 项目 | 结果 |
|---|---|
| 训练（150ep / lr 0.001 / kmeans6 / settings 列） | **RMSE 46.558359 / MAE 32.343344** |
| 耗时（单线程） | 37.0 s |
| checkpoint SHA-256 | `33804f65794c0a79ac914b1153d3d0d0ed08c227e048f75156dc8970d610b33f` |
| 父模型 SHA-256 | `8b69917de28ba7768aa24f09c73fa4d61dbc10a4571fe1c9cab2ea6e95ea964e`（校验一致） |
| 单元测试 | 25 + 9 全过 |
| adapter | `rmse 52.8685725661115` / predict `178.08005288179857` |

若引擎不读 `actions.learning_rate`（退回 profile 的 0.002），候选为 **46.6813**，仍远低于通过线 50.5629。

---

## 5. A / B 的已知问题（顺手提醒）

| 任务 | 现状配置 | 问题 | 建议 |
|---|---|---|---|
| A | `extra: ["--pair-head"]`，`retrain_epochs: 3` | pair-head 相对父模型只 +0.0042，而 A 门禁 `min_delta: 0.005` 是**绝对差** → 会被拒 | 第一轮用 `retrain`（让 MLP 先训到 0.9188 级别）；`--pair-head` 保留；必要时 `retrain_epochs` 提到 10 |
| B | `retrain_epochs: 120` | 过度训练，候选 RMSE 反而变差（已验证 120 不优） | 改成 `5`，并保留 `--hidden 96 --log1p --weight-decay 0.001`；候选 599.53（相对父 608.66，−1.5%） |

> 注意：`PR #7` 里 A 的配置（`--ethylene-head --head-only`）在**弱父模型**上只有 0.7203（队长 AI 已实测），不要直接用于第一轮。

---

## 6. 时间与顺序

| 时间 | 动作 |
|---|---|
| 11:45 | 改 `main` 的 C 配置并推送 |
| 12:00–13:30 | 重建镜像（`bash scripts/build_image.sh`），确认 config SHA |
| 13:30–15:00 | 试运行 1 次，确认 C 第 1 轮 `accept` |
| 15:00–17:00 | 正式评测（剩 2 次，用 1 次即可；成绩取较高值） |

## 7. 回滚与禁忌

- 回滚：`git revert` 配置文件即可，不影响其他任务；
- 不改门禁阈值（`min_delta` / `max_group_delta`），不改预测协议；
- 不把权重/数据/Key 打进镜像；
- 试运行不计分，不要在正式前反复消耗时间。

---

*报告生成：11/18 11:40，基于 `main@7604b35`、`feat/c-engine@7ef1017` 与平台 05:26 试运行截图。*
