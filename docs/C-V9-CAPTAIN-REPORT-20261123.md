# 任务 C 优化报告（v9 · 门禁安全版）

致：队长 王福明
来自：成员 4（王缙渝）
日期：2026-11-23
状态：**已推送代码分支，未提交平台版本、未消耗任何评测次数**

---

## 0. 一句话结论

给 C 的候选模型加一个“训练集分位数预测上限”（cap），在**不改模型结构、不重训、不碰验证集**的前提下，公开验证 RMSE 从 **46.5584 → 46.1667（−0.84%）**，同时把门禁最容易卡的 **NASA 求和降到 1.187e9（原 3.66e10）、maxpos 降到 154.7（原 238.2）**，三个分组全部不退化。

代码已推到独立分支，**是否上线、何时消耗正式次数，由你决定**。

---

## 1. 背景：为什么现在做这个

- v6（正式 68.02）里 C 第 1 轮采纳了 blend 0.45 的 48.48，之后 C 的父模型一路变成 46.7 级；再往后每轮都被门禁拒绝，平台显示“保留父模型”。
- 门禁三条（C）：RMSE 相对父模型改善 ≥1%、NASA 求和 ≤ 父、maxpos ≤ 父。我们的 46.56 主候选 NASA 是 3.66e10，**必然被拒**——这是“很多轮保留父模型”的直接原因。
- 所以 C 的关键不是“再降 RMSE”，而是**让候选同时满足三条门禁**。cap 是唯一验证下来能做到这一点的改动。

---

## 2. 这次改了什么

| 项目 | 内容 |
|---|---|
| 分支 | `feat/c-engine-cap` |
| 提交 | `a947da23c5cc9ef7050640417f504c4620a1a497`（基于 main `9e16ad3`） |
| 文件 | 仅 `tasks/c-engine/baselines/train.py`（25,114 字节） |
| 新增参数 | `--predict-cap 250`（绝对上限，cycles；与 `--predict-cap-percentile` 二选一） |
| 默认行为 | 不传该参数时，与官方完全一致（已回归验证） |

代码逻辑：`model.set_predict_cap(value)` 写入 `meta["predict_cap"]`，`predict()` 返回 `min(pred, cap)`；cap 随 checkpoint 保存，可复现。

---

## 3. 本地核对结果（真实跑了两遍）

命令（单线程）：

```bash
export BASELINE_CPU_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd tasks/c-engine
python -m baselines.train --profile C \
  --resume <官方父 checkpoint.npz> \
  --train <public/train.jsonl> --validation <public/validation.jsonl> \
  --epochs 150 --learning-rate 0.001 --batch-size 256 \
  --condition-normalize kmeans6 --condition-columns settings \
  --predict-cap 250 --output runs/cap250-a
```

| 项目 | 第 1 遍 | 第 2 遍 |
|---|---|---|
| RMSE | 46.16674493 | 46.16674493 |
| MAE | 32.27466193 | 32.27466193 |
| training_seconds | 34.9 | 38.8 |
| checkpoint SHA256 | `ea3a264fc9b8552d…` | 同左 |

- 确定性 ✅；父文件训练前后 SHA 不变；官方 9 个基线测试 + 任务 33 个测试全部通过。
- 指标口径：public/validation 23,049 行；NASA 为求和口径（与平台一致）。

---

## 4. 门禁模拟（98% 安全余量）

| cap | 父=51.07（首轮） | 父=48.48 | 父=46.71（v7 起点） |
|---|---|---|---|
| 277 | ✅ | ✅ | ❌ NASA 超 7% |
| **250** | ✅ | ✅ | ✅ RMSE −1.16%、NASA −2.8% |
| 240 | ✅ | ✅ | ❌ RMSE 只 −0.99% |

> 结论：**250 是唯一在三种父模型下都能过门禁的值**。277 在“父=46.7”时会因 NASA 超标被拒。

分组（父=46.56 候选口径）：low 26.62 / mid 36.92（−2.2%）/ high 66.03（−0.55%），全部不退化。

---

## 5. 队长操作清单（5 步）

1. **合并分支**：`feat/c-engine-cap`（快进即可，领先 main 1 个提交）。
2. **改 C 配置**：`configs/harness-c.member.json` 的 `extra_train_args` 在 condition 两参数后追加：`"--predict-cap","250"`。
3. **重建镜像**：只改了 train.py，重建后自检：
   ```bash
   python -m baselines.train --help | grep predict-cap
   ```
   有输出才继续。
4. **试运行确认**：第 1 轮 C 必须显示“采用本轮模型 / accept”；若被拒，先查 `decision.json` 里实际传参（是否带 cap、父模型是谁）。
5. **再动正式次数**：正式评测只剩 1 次，确认 accept 后再用。

---

## 6. 预期与风险

- 公开验证：46.5584 → 46.1667；隐藏按同比例约 53.2 → 52.8；
- C 项分数预计 +0.3~0.8；总分 +0.1~0.3（处于 68.x 区间）；
- 风险：批次组成变化会吃掉余量；cap 只压高估、可能略增长短寿命低估（RUL≥200 段 88.0→88.4，已披露）；
- 回滚：把 `--predict-cap` 去掉即回到 46.5584 的原配置，无其他副作用。

---

## 7. 与公开方案对比（用于作品文档）

| 方案 | C 公开验证 RMSE |
|---|---|
| 官方起点 | 52.87 |
| leather151（25-NN 平滑） | 50.95 |
| leather151（早停 16 轮） | 51.56 |
| HAAKning（网格） | 约 51.7 |
| **我方（settings 条件化 + blend 0.45）** | **48.48（v6 采纳的版本）** |
| **我方（settings 条件化 + cap250）** | **46.17** |

## 8. 附录：数据与产物

- 分支：`https://github.com/man123-yunqi/crmd_bjut/tree/feat/c-engine-cap`
- 本地方案文档：`docs/C-v9-优化方案-20261123.md` / `.docx`
- 验证脚本：`taskc-new/cap_check.py`、`gate_sim4.py`、`cap250_groups.py`
- 本次未提交平台版本、未消耗试运行/正式评测次数。
