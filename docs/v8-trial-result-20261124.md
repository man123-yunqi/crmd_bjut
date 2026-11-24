# v8 试运行结果与 v9 回退方案（2026-11-24）

运行：`c62d47af6a0f88d279c015ed1b6cea18`，提交版本 v8，2026-11-23 22:19:45 发起，2026-11-23 23:36 完成。试运行不计正式成绩；正式评测仍为 2/3，剩余 1 次。

## 1. 隐藏指标

| 任务 | v6 试运行 | v7 试运行 | v8 试运行 | 结论 |
| --- | ---: | ---: | ---: | --- |
| A Macro F1 | 0.8353 | 0.7546 | **0.6841** | 明显回退 |
| B RMSE（分钟） | 359.34 | 371.90 | **569.78** | 明显回退 |
| C RMSE（循环） | 53.76 | 53.22 | **53.11** | 略好 |

v8 用量：413,911 tokens，训练 4,408.6 秒，10 轮全部完成。

## 2. 逐任务定位

### A：动作轨迹被早期头拟合卡住

实际动作：

- 第 1 轮 `fit_log_mlp_head` 公开 Macro F1 0.7140→0.7276，采纳；
- 第 2 轮 `fit_ethylene_head` +0.0045，未达 +0.005，拒绝；
- 第 3 轮 `retrain` 公开 0.8990，采纳；
- 第 4–8 轮连续 `fit_ethylene_head`，增益 +0.0017~+0.0037，全部拒绝，父模型停在 0.8990；
- 第 9 轮 `fit_ethylene_head` +0.0051，采纳；
- 第 10 轮 `fit_panel_head` +0.0072，采纳。

最终公开验证约 0.865，而 v6 后程重训到 0.95+。signed-log 头和面板头本身在 UCI batch3–10 上有效，但平台轨迹里它们挤占了 v6 的普通重训路径，导致最终父模型公开分数和隐藏 F1 都低于 v6。

### B：sqrt 目标变换在隐藏集过拟合

- 第 1 轮 `short_finetune --sqrt` 公开 RMSE 681.16→588.71，采纳；
- 第 2 轮继续短续训 609.56，拒绝；
- 第 3–10 轮保持第 1 轮候选，公开约 588–590。

公开验证改善 13.5%，但隐藏 RMSE 569.78，远差于 v6 log1p 的 359.34。sqrt 在这批隐藏阶段上属于公开验证过拟合，必须回退。

### C：条件化 + taper + cap250 有效

- 第 1 轮 `condition_finetune` 公开 RMSE 52.87→46.72，采纳；
- 后续轮次保持，最终隐藏 53.11，略优于 v6 53.76、v7 53.22。

C 的改动可以保留。

## 3. v9 建议

1. **A 回到 v6 动作序列**：不使用 `fit_log_mlp_head` 自动替换，不主动拟合 `fit_ethylene_head`，让普通 `retrain` 按 v6 节奏把公开验证推到 0.95+；`panel_head` 仅保留为可选动作，不作为早期主路径。
2. **B 回退到 log1p**：`short_finetune` 和配置改回 `--log1p`，删除 sqrt/cbrt 的自动使用；保留代码能力但默认关闭。
3. **C 保留**：条件化 + 父锚定 taper + `--predict-cap 250`。
4. 重新构建镜像、跑离线全量验收，再发起一次试运行；确认 A/B 不低于 v6 后才考虑使用最后 1 次正式评测。

## 4. 父模型归档

已推送到 GitHub 分支 `artifacts/parent-models-20261124`：

<https://github.com/man123-yunqi/crmd_bjut/tree/artifacts/parent-models-20261124/artifacts/parent-models-20261124>

包含：

- `official-baseline/`：平台 v8 试运行第 1 轮实际父模型（A/B/C）；
- `v6-final/`：2026-11-18 冻结的 v6 最终模型（A/B/C）；
- `README.md`：SHA-256、元数据与本次试运行结论；
- `SHA256SUMS.txt`。

代码分支：<https://github.com/man123-yunqi/crmd_bjut/tree/integration/v8-20261123>
