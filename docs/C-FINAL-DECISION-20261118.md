# 最终决定（C 任务，给队长）：用 48.x 的稳妥版本

> 2026-11-18 12:35 · 成员 4 · 依据镜像 `harness-sdk-v3rc(1).tar`（sdk-v3rc-20261118-r6）实测
> 一句话：**改 C 的 config 加 `--parent-blend-alpha 0.45`，重建镜像，首轮应 accept（RMSE≈48.5，尾部指标不高于父模型）；若仍被拒，保留父模型即可，不比现在差。**

## 1. 为什么不能用 46.5 / 48.49

镜像里的 `sdk_runner.py`（`9d132a1` 引入）对 C 加了尾部安全门：

> 候选的 `nasa_score`（逐行惩罚之和）与 `max_overestimate` 必须都 **不高于当前父模型**，否则整轮拒绝。

| 候选 | RMSE | NASA(和) | maxpos | 门禁 |
|---|---|---|---|---|
| 父模型（baseline 52.87） | 52.869 | 5.82e9 | 181.28 | 基准 |
| 旧 48.4946（prefix3） | 48.49 | ≈2.4e10 | ≈235 | ❌ |
| 当前最优 46.56（settings） | 46.56 | 3.66e10 | 238.2 | ❌ |
| **父锚定 α=0.45（本次选择）** | **48.48** | **2.05e9** | **178.70** | ✅ |
| 父锚定 α=0.40（更保守） | 48.84 | 2.22e9 | 175.74 | ✅ |
| 父锚定 α=0.50 | 48.14 | 1.92e9 | 182.92 | ❌（maxpos 超 1.6） |

α=0.45 三分组也全部改善：low −17.1%、mid −6.7%、high −6.6%，满足“单组退化 ≤5%”。

> 说明：上表是**平台首轮真实父模型（baseline 52.8686）**上训练的 settings 条件化候选（150ep/lr 0.001/b256）与父模型按 α 混合后的 public/validation 结果，已在 VM 用镜像同版本代码复现（训练 50 s）。

## 2. 要改的唯一一处

`configs/harness-c.member.json`：

```json
"extra_train_args": [
  "--condition-normalize", "kmeans6",
  "--condition-columns", "settings",
  "--parent-blend-alpha", "0.45"
],
"actions": { "retrain_epochs": 150, "more_epochs": 150, "lower_lr_factor": 0.5 }
```

（其余字段不动；`--parent-blend-alpha` 镜像里的 train.py 已支持，无需改代码。）

## 3. 操作顺序（约 90 分钟）

1. 12:45 前改配置、提交 main；
2. 13:15 前重建镜像（`bash scripts/build_image.sh`），跑 `entrypoint.sh describe` 确认协议；
3. 13:45 前发起试运行，看 C 第 1 轮：
   - `模型选择` 应为“已采用候选”（accept），产物不是 `baseline-cpu-c-guide…`；
   - 公开验证 RMSE 应 ≈48.4–48.6，NASA 与 maxpos 都低于该轮父模型。
4. 14:30 前跑正式评测（2 次机会，取较高值）。

## 4. 验收与回退

- 成功判据：C 首轮 accept 且 RMSE ≤50.56、分组不退化；
- 若首轮仍 reject：不要反复试运行，直接保留父模型提交（父模型比旧镜像的 52.87 仍好，成绩不倒退）；
- 禁止：α>0.5（maxpos 必超）、把 46.5 候选直接上线（必被拒）、动 A/B 文件。

## 5. 如果还有 10 分钟余量（可选）

我已验证一个更优但需合并代码的方案：在 train.py 加 `--predict-cap-percentile 95`（预测上限取训练标签 p95=277），从 baseline 父模型训练 150ep 得 **RMSE 46.27 / NASA 和 9.88e8 / maxpos 171.0**，同样能过尾部安全门；代码已在本地分支改好并通过 28+9 测试，但尚未推送。时间不够就不做，用上面的 48.x 方案即可。

## 6. 风险声明

- 48.x 是“安全通过 + 稳定提升”的方案，比 46.5 少约 2.1 RMSE，但保证能进正式评测并拿到提升；
- blend 的 α 是在 public/validation 上观察后选的，报告中如实标注为“部署安全阀参数”，默认该配置即为本次提交值；
- 尾部风险（FD003 unit 73）依然存在，但已被 α 混合压到父模型以下，公开验证 NASA 和 maxpos 均不高于父。
