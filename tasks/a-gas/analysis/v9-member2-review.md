# 成员 2：V9 任务 A 复核与补充

日期：2026-11-24。基线：integration/v9-20261124 @ 845520f。
范围：任务 A；本地公开验证与离线 SDK 替身，不是平台试运行或正式成绩。

## 已复核 / 已补充

- 队长已恢复 V6 动作集合；A 额外动作仅 ethylene / within_sensor，不提供 log/panel/six_class/sensor_gain。保留旧模型加载兼容性。
- 补齐 §7.2 连续失败止损：同训练 SHA 最近连续两次 head-only 被公开主指标门禁拒绝，下一次头动作改为 keep。错误/超时不计入，新训练 SHA 可重试；公开验证 SHA 变化不会绕过该止损。记录 a_head_stop_loss。只作用于 A，原门禁阈值、训练参数和模型未改。
- 新增训练侧时间留出诊断脚本，仅接受 batch1 唯一整数 source_index；前 80% 拟合新头、后 20% 评价。不覆盖父文件，不保存或上传新权重。
- 主测试 118 项通过，A 接口 11 项通过，A 基线 9 项通过，时间划分 2 项通过。主测试包括真实 SDK 流程和新增止损整合测试。

## 10 轮结果

命令：`python -B scripts/sdk_smoke.py --task A --rounds 10 --full-data --action retrain --output .tmp-tests/v9-member2/smoke-final`

1. retrain 接受，公开 Macro F1 0.918839619。
2. fit_ethylene_head 接受，公开 Macro F1 约 0.9239。
3. retrain 拒绝，仍保留第 2 轮模型。
4. 第 4–10 轮 keep，最终保留第 2 轮模型。

20 次模型调用为离线替身，真实大模型调用 0 次。每轮相同 445 条训练 / 1244 条验证；没有模拟平台新 stage，也未消耗平台配额。详细精确指标、分组指标及摘要见 v9-review-evidence.json。该结果复现任务书 §10.1 的固定数据轨迹，不能承诺隐藏集不降。

## 时间留出要求存在的数据限制

严格执行 source_index 后 20% 得到 89 条：Acetone 15、Toluene 74，其余四类均为 0。该留出完全不覆盖 Ethanol / Ethylene，因此两个校正头即使分数持平，也不能认定有防过拟合证据。脚本将 eligible 标为 false，并报告不足的支持数；没有把诊断强行接到生产门禁来封死 V6 路径。

指标采用固定六类 Macro F1，缺失类别按 0 计，因此该两类完美预测时为 1/3；必须同时查看 support，不可误解为六类预测只有三分之一正确。父模型可能已见过 batch1 全部行，本诊断仅隔离新增头的拟合行，不是父模型独立测试集。

§8.1 的“有效时间留出不降且公开 +0.005 才接受”尚不能完整验收：需队长确认可提供包含目标类别的真实时间留出或修订诊断协议；不能自行重排类别、把验证集拿去拟合或把 source_index 当作已证实的时间戳。当前 PR 为小范围复核补充，正式版本仍由队长整合决定。

## 复现

Linux Python 3.12 / NumPy 1.26.4，BLAS/OMP/MKL/BASELINE_CPU_THREADS 均为 1。本机额外用项目 .venv 的 pth 指向随仓库 SDK（无需网络安装），Windows worktree 在 WSL 中通过 GIT_DIR/GIT_WORK_TREE 指定正确路径。

```sh
python -m unittest discover -s tests -v
cd tasks/a-gas
python -m unittest discover -s experiments -p test_task.py
python -m unittest baselines.tests.test_baselines
python -m unittest discover -s experiments -p test_v9_holdout.py
cd ../..
python tasks/a-gas/experiments/v9_time_holdout.py --train 竞赛训练包/cpu-a-guide-20261110-v1/public/train.jsonl --parent .tmp-tests/v9-member2/smoke-final/offline-candidate-2-1/checkpoint.npz --output .tmp-tests/v9-member2/time-v6-new.json
```

日志/权重只留本地 .tmp-tests/v9-member2；Git 仅提交代码、测试与汇总证据。恢复点 845520f，未改正式分支。后续父锚定、长尾校正、增广属 §11 的后续研究，需先完成 V9 平台确认，本次未启用。
