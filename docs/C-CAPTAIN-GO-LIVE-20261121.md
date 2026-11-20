# C 任务上线清单（给队长）· 2026-11-21 00:35

> 一句话：**按下面步骤换镜像，第 1 轮必须 accept；如果试运行第 1 轮不是 accept，就别交这版，退回 v6。**

## ⚠️ 三句必须遵守的话（先读这个）

1. **镜像必须用 `feat/c-engine-taper` @ `b9f26cb` 的 `tasks/c-engine/baselines/`**（`model.py` + `train.py`）。构建后先跑 `python -m baselines.train --help | grep -E "blend-confidence|blend-taper"`，**没有输出就别交这版镜像**。
2. **试运行第 1 轮必须是 `decision=accept`**。是 → 立刻打正式评测；不是（keep/reject/rollback）→ **停手，退回 v6 镜像（68.02）**，不要花正式次数赌。
3. **C 尾部门禁三条同时满足**：RMSE 相对改善 ≥1%、NASA 求和 ≤ 本轮父模型、`max_overestimate` ≤ 本轮父模型。**不要用固定 `--parent-blend-alpha 0.45`**——官方父下 maxpos 200.7 > 189.2 必挂；只有锥形（0.9 + prediction_taper 180→320）能同时过三条。

## 0. 现在的状态

| 项 | 值 |
|---|---|
| 代码分支 | `feat/c-engine-taper` @ `b9f26cb`（领先 main `f6c660f` 两个提交） |
| 改了什么 | `tasks/c-engine/baselines/model.py`、`train.py`、`tests/test_blend_confidence.py`、`configs/harness-c.member.json` |
| C 配置 | `extra_train_args` = condition 两参数 + `--parent-blend-alpha 0.9 --blend-confidence prediction --blend-taper-low 180 --blend-taper-high 320`；retrain 150 / more 150 / lr 0.001 |
| 本地实测（官方父 8b69917d） | RMSE **46.4391**、MAE 32.3550、NASA 和 1.463e9、maxpos **172.03**（父 51.0736 / 3.806e9 / 189.15）→ 全部过门禁 |
| 本地实测（平台基线父 52.8686） | RMSE **46.6493**、NASA 1.214e9、maxpos **175.53**（父 5.823e9 / 181.28）→ 全部过门禁 |
| 第 2 轮 | 从第 1 轮产物续训 → 46.2434，但只再改善 0.42% < 1% → 会被拒、保留 46.44（稳定，不倒退） |
| 测试 | 33 个任务测试全过；`check_adapter` 不变 |

## 1. 合并与构建（两选一）

- **方案 A（推荐）**：从 `feat/c-engine-taper` 直接构建镜像（不用先合 main）。
- **方案 B**：`git checkout main && git merge --ff-only feat/c-engine-taper`，再从 main 构建。

构建前确认两件事：

1. 镜像里的 `tasks/c-engine/baselines/train.py` **必须包含** `--blend-confidence` 和 `--blend-taper-low/high`；
2. 镜像里的 `tasks/c-engine/baselines/model.py` **必须包含** prediction_taper 的逐行权重与 `meta["parent_blend"]["confidence"]`。

**这两样缺任何一个，配置参数会被旧代码忽略/报错 → 候选仍是 46.56 / NASA 3.66e10 → 尾部门禁必拒 → C 掉到 50 分。**

## 2. 构建后先自检（5 分钟，别跳过）

在镜像里跑：

```bash
# ① 参数存在
python -m baselines.train --help | grep -E "blend-confidence|blend-taper"

# ② 用平台给的父模型跑一轮（真实数据）
python -m baselines.train --profile C \
  --resume /data/checkpoint.npz \
  --train /data/public/train.jsonl --validation /data/public/validation.jsonl \
  --epochs 150 --learning-rate 0.001 --batch-size 256 \
  --condition-normalize kmeans6 --condition-columns settings \
  --parent-blend-alpha 0.9 --blend-confidence prediction \
  --blend-taper-low 180 --blend-taper-high 320 \
  --output /state/check

# 期望：rmse ≈46.6~46.8、maxpos ≈175、NASA ≈1.2e9（都要低于父模型）
```

3. 打开 `runs/check/checkpoint.npz` 的 `metadata`，确认 `parent_blend.confidence.method == "prediction_taper"`。
4. `python -m baselines.predict` 跑 5 行，输出 `{"outputs":{"value":…}}`、非负有限。

## 3. 试运行（关键一步）

- 用一次试运行跑新镜像，打开第 1 轮报告，**只看一件事：`decision` 是不是 `accept`**。
- accept → 立刻打正式评测（优先用第一次；第二次要管理员审批，留作保险）。
- **不是 accept（keep/rollback/reject）→ 不要打正式评测**，退回 v6 镜像（仍 68.02）。

## 4. 门禁为什么这么严（务必盯）

C 的门禁是三条同时满足：

1. RMSE 相对改善 ≥ 1%；
2. NASA 非对称分数（求和口径）**不高于本轮父模型**；
3. `max_overestimate` **不高于本轮父模型**。

我们的主候选（无锥形）是 46.56，但 NASA 3.66e10、maxpos 238 —— 比父模型（5.82e9 / 189）差，**必被拒**。
固定 α=0.45 也不行：在官方父下 maxpos 200.7 > 189.2。
只有「高预测段回退到父模型」的锥形版本，同时满足 RMSE、NASA、maxpos 三条。

## 5. 预期分数

| 情况 | C 单项 | 总分 |
|---|---|---|
| 换镜像且第 1 轮 accept | 71.6–73.5 | **68.0–68.7（最可能 68.3–68.5）** |
| 第 1 轮被拒（镜像没带代码） | ≈50 | 60.6 |
| 保持 v6 不动 | 71.64 | 68.02 |

## 6. 回滚

- 试运行 reject → 平台保留父模型；此时**不要提交新版本**，直接沿用 v6。
- 若已提交正式评测且结果更差：保留 v6 的报告作为最终材料，正式评测按“取较高”规则处理（需向管理员确认）。

## 7. 现场

- 11/21 8:15 前到 三教 105 签到，8:30–12:00 平台操作评测（不答辩）。
- 带：C 的方法说明/精髓一页纸、复现命令、父/候选 SHA 记录、SwanLab 链接。

## 8. 附：C 的证据文件

- 一页纸交接：`docs/C-FINAL-HANDOFF-20261120.md`（main）
- 17 条路线表 + 门禁说明：`docs/C任务-最终交接-20261120.md`
- 精髓（现场用）：`docs/C任务-精髓-20261121.md`
- SwanLab：`nactvnr8`（48.48 版）、`1shtng1a`（46.56 版）
- 本地复现产物：`E:\share\zhixun\final\verify48\`（48.48 版三跑一致）、`E:\share\zhixun\holdout\`（holdout 48.7425）
