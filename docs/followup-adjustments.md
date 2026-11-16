# 第二轮调整说明（A / C）

> 依据 11/16 下午的独立验证结果。
> A 已合并 main，C 已合并 main，B 仍待修复。
> 本文只列还需要补强的地方，已完成的部分不再重复。

## 当前状态

| 任务 | 状态 | 结果 |
| --- | --- | --- |
| A 气体识别 | 已集成 | 基线 0.7140 → Harness 候选 0.9188 / 0.9239 |
| B 轴承 RUL | **未集成** | 仍停在 `cecf8bf`，见 [`task-adjustments.md`](task-adjustments.md) |
| C 发动机 RUL | 已集成 | 基线 52.8686 → Harness 候选 51.0736 |

---

## 一、A 还需要补的改进

负责人：成员 2 ｜ 目录：`tasks/a-gas/`

### 1. pair-head 稳健性分析（必做）

现状：0.9281 是在公开验证集上选出的，存在选择偏差。

需要补：

- 在训练批次内做按批次/按类别的交叉验证，报告 Macro-F1 和最差类别 F1 的均值、方差
- 对输入特征加 ±1%、±5% 噪声，观察乙醛 F1 和 Macro-F1 是否稳定
- 明确启用条件：例如乙醛样本数 ≥ N、乙醇/乙醛混淆率 ≥ 阈值时才启用 pair-head
- 明确失败条件：不满足时退回普通续训

交付文件：

```
tasks/a-gas/analysis/pair-head-robustness.md
```

验收：文档里包含至少 3 组扰动/子集结果，并给出“启用/不启用”的判定规则。

### 2. 非官方父检查点测试（必做）

现在只验证了“官方 checkpoint → pair-head”。需要补：

- 普通续训后的 checkpoint → `--pair-head`
- 已经是 pair-head 的 checkpoint → 再次 `--pair-head`

如果二次拟合导致指标下降，adapter/train 必须检测 `meta` 里的 pair-head 标记并跳过或重拟合。

交付：

- 更新 `tasks/a-gas/experiments/test_task.py`，覆盖两种父检查点
- 必要时更新 `tasks/a-gas/baselines/train.py` 和 `adapter.py`

验收：

```bash
cd tasks/a-gas
python -m unittest discover -s experiments -p 'test_task.py' -v
python scripts/check_adapter.py a-gas
```

两种父检查点都能正常训练、预测，且指标不出现异常下降。

### 3. 固定线程与确定性（必做）

pair-head 的 ridge 求解对 BLAS 线程敏感。

- 实验脚本和文档统一设置 `BASELINE_CPU_THREADS=1`
- 同一输入连续跑两次，Macro-F1 必须完全一致

验收：在 README 或 robustness 文档里贴出两次运行的指标与 SHA256。

### 4. 最差分组样本量的说明（必做）

Toluene 验证集只有 5 条，用它的 F1 做最差分组会抖动。

- 在 `tasks/a-gas/README.md` 里注明 support 和该限制
- 建议队长门禁忽略 support <20 的分组（队长侧实现）

### 5. README 补充（必做）

`tasks/a-gas/README.md` 增加：

- pair-head 的假设：乙醇/乙醛的相对传感器响应可分
- 什么时候启用、什么时候不启用
- 已知失败模式和选择偏差

---

## 二、C 还需要补的改进

负责人：成员 4 ｜ 目录：`tasks/c-engine/`

### 1. 确认 Harness 动作使用最优配置（必做）

C 的最优是 **lr=0.001、再训练 100 epoch**，而 Harness 的 `retrain` 默认用 profile 的 0.002。

- 队长已把 `configs/harness-c.member.json` 的 `retrain_epochs` 设为 100
- 必须确认闭环走的是 `retrain_lower_lr`（0.001），不是 `retrain`（0.002）

如果自动闭环可能选到 `retrain`，向队长提出增加“C 的 retrain 学习率覆盖”配置。

验收：

```bash
python -m harness.cli run --config configs/harness-c.member.json ...
```

候选必须是 lr=0.001 / 100 epoch，RMSE 约 51.07。

### 2. 种子方差（必做）

C 在同一个验证集上比较了 18 组配置，选出的 51.07 有乐观偏差。

需要：

- 对前两名配置各跑 2–3 个 seed
  - `lr0.001_e100`
  - `lr0.001_e60_b64`
- 报告均值 ± 标准差

交付：`tasks/c-engine/analysis/results.md` 增加“种子方差”一节。

如果种子方差接近提升幅度（约 1.8 循环），不能宣称稳定提升。

### 3. RMSE 与 NASA 的取舍写清楚（必做）

- 100 epoch：RMSE 51.07，NASA 165k
- 60 epoch + batch=64：RMSE 51.28，NASA 142k
- 200 epoch：RMSE 51.00，但 FD003 严重高估

需要写明：平台主指标是 RMSE，主推 100 epoch；NASA 更优配置只作对照，不上线。

交付：`tasks/c-engine/README.md` 增加“配置取舍”小节。

### 4. 4 核运行时间（必做）

100 epoch 在 113k 行上要实测 4 核容器耗时。

- 记录秒数
- 如果接近平台时限，准备 60 epoch + batch=64 的降级配置

交付：README 增加“运行时间”一行。

### 5. 固定线程与确定性（必做）

- 固定 `BASELINE_CPU_THREADS`（1 或 4）
- 同一配置跑两次，RMSE 必须一致

### 6. 数据泄漏说明（已完成，补充到 README）

已修正为“训练只用 public/train，评分只用 public/validation”。
在 README 里保留这一句，避免评审误读。

---

## 三、队长侧要补的

| 项目 | 说明 |
| --- | --- |
| C 的容器 4C8G 自测 | 重建包含 C 的镜像，跑 `TASK=C`、`retrain_lower_lr`，记录耗时 |
| C 的决策记录 | 补到 3 条以上（accept / keep / reject 或 rollback） |
| 门禁分组样本量 | 忽略 support <20 的分组，避免 Toluene 抖动 |
| 方法说明 | 写清 A/C 的选择偏差、线程设置、隐藏测试未知 |
| B 的集成 | 等成员 3 把 log1p/asym/加宽接进 `baselines/train.py` 后再合并 |
| 镜像重建 | A/C 合并后重新 `bash scripts/build_image.sh` |

已由队长实现：

- `gates.min_group_support = 20`：`harness/gates.py` 自动跳过 support <20 的分组，
  避免 Toluene 5 条样本左右门禁
- A 的 pair-head 启用守卫：`harness/actions.py::pair_head_allowed`，
  在 `loop.py` 中执行。条件为训练批次乙醇/乙醛各 ≥20 条、
  乙醛 support ≥20、乙醛 recall <0.9；不满足时自动去掉 `--pair-head`
- 每条决策记录新增 `pair_head` 字段，写明是否启用及原因

---

## 三·补充 第二轮完成情况（11/16 16:10）

| 任务 | 项目 | 状态 |
| --- | --- | --- |
| A | 五折稳健性、±5% 扰动 | ✅ 已完成 |
| A | 非官方父检查点、二次 pair-head | ✅ 已完成 |
| A | 固定线程与复现 | ✅ 已完成 |
| A | 启用规则 | ✅ 已实现进 Harness |
| C | 种子方差（3 seeds） | ✅ 已完成 |
| C | 4 核运行时间 | ✅ 已完成 |
| C | RMSE/NASA 取舍 | ✅ 已写入 README |
| C | 数据泄漏修正 | ✅ 已完成 |
| B | log1p/asym/加宽接入 | ❌ 仍未提交 |
| 队长 | pair-head 守卫、小样本门禁 | ✅ 已实现 |
| 队长 | A/C 容器自测 | ✅ A 约 6 秒，C 约 70 秒 |
| 队长 | 提交草稿 | ✅ `docs/platform-submission-draft.md` |

## 四、时间安排

| 时间 | 谁 | 交付 |
| --- | --- | --- |
| 11/16 17:00 | 成员 3 | B 的 log1p/asym/加宽进入标准入口 |
| 11/16 18:00 | 成员 2 | A 的稳健性、非官方父检查点、线程固定 |
| 11/16 18:00 | 成员 4 | C 的种子方差、配置取舍、运行时间 |
| 11/16 20:00 | 队长 | 验收、合并、重建镜像、跑 C 容器自测 |
| 11/17 12:00 | 队长 | 三条任务证据、提交包、平台草稿 |

## 五、不要做的事

- 不要修改 `harness/`、`configs/`、`docs/`，需要改先找队长
- 不要提交数据、权重、`.env`、`workdir/`
- 不要为了指标好看而动验证集或隐藏测试
- 不要把 experiments 脚本里的改进停留在脚本里，必须进入标准训练入口
