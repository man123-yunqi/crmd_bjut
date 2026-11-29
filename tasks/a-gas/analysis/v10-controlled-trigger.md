# 企业赛 v10 · 任务 A 受控续训

对应 [Issue #11 的 2026-11-28 任务书](https://github.com/man123-yunqi/crmd_bjut/issues/11#issuecomment-7239611710)。开发基准为 `845520f`，在成员既有回放提交 `314fb23` 上追加。此交付提供可接入的触发信号、动作优先级用例和离线回放。平台集成由队长负责。

## 触发条件与接入

- 训练数据必须有实际新增。对特征数值和标签计算规范化指纹，忽略样本名、行重排和 JSON 编码差异。首次只登记证据。跨轮统计只需指纹，训练始终读取当轮授权文件。
- 当前类别支持数须至少为配置中的 `min_group_support`（20）。当前召回低于 0.50，或两个快照都达到支持门槛、**同一父检查点**的该类召回下降至少 0.10，才给出触发信号。0.50 是本次离线预设，0.10 沿用配置中的下降阈值。输入漂移只记录。前一轮只有 5 条甲苯时，只凭当前轮达到支持门槛后的绝对召回触发，5 条样本的估计不进入下降量。
- `assess(before, same_parent_previous, ...)` 只接收评估摘要。线上若无权访问上一轮验证数据，可使用附有相同父 SHA 的上一轮摘要，或传空字典，仅使用当前召回分支。核对父评估成功和剩余预算后，在原强父乙烯头替换点之前应用信号。受控触发保留一次原 `retrain`（3 epoch），然后继续用原配方校验、重复拦截、候选上传和采用门禁。未触发时保留原诊断与优先级。
- 候选沿用当前训练参数和已有校正头，使用 SDK 的有效参数规则。原本地门禁保持 Macro F1 至少 +0.005、支持数足够的类别 F1 最多下降 0.03、训练耗时不超过 600 秒。线上仍需宿主回执。可用预算不足、配方已完成并被拒绝等情况记为未执行，保留原原因。离线回放把本地门禁通过后的选择标记为 `adopted_offline`。
- 误差信号参考 [River ADWIN](https://github.com/online-ml/river/blob/main/river/drift/adwin.py#L7)，此处用固定的可审计召回阈值。若普通受控续训在旧验证窗口使有支持的类别 F1 退步超过原门禁，才单独从同一个父检查点做类别均衡对照。借鉴 [Avalanche 类别均衡回放](https://github.com/ContinualAI/avalanche/blob/master/avalanche/training/storage_policy.py#L246)，使用既有 NumPy 训练器的均衡采样和当轮授权累计训练文件。均衡分支不改变后续回放父权重。

## 回放与证据边界

本地可用的是授权起始包中的 445 条训练样本和 1,244 条公开验证样本。训练按文件顺序分为五段，验证按类别内原顺序分窗口。每窗口两轮，第二轮使用相同训练内容但重排并改写编码。两条十轮日程共用初始父 SHA、数据和固定的诊断建议，唯一对照变量为受控触发。首段 89 条训练 20 epoch 生成代理父模型，和企业赛 v10 的平台权重有差异。任务 A 的输入没有设备 ID。该划分验证顺序、内容去重、优先级与退化检测，不能证明跨设备或企业赛隐藏集收益。

本地回放使用固定的代理诊断建议，优先级测试直接读取本仓库 SDK 的预算降级与强父替换代码。测试覆盖强父但甲苯召回约 0.11、只有分布数据变化、验证支持不足、内容重复、预算不足及已拒绝配方。真实 v10 训练和验证快照、初始父文件、原诊断建议和预算回执仍需平台授权导出。

## 复现

从仓库根目录执行。实际测量使用 WSL2 Linux x86_64、Python 3.10.12、NumPy 1.26.4、CPU 0–3 和 cgroup 内存上限 8 GiB。独立进程运行，对比 1、2、4 个 NumPy 线程，每种三次。

```bash
set -eu
public=竞赛训练包/cpu-a-guide-20261110-v1/public
out=$(mktemp -d)
for t in 1 2 4; do
  export BASELINE_CPU_THREADS=$t OPENBLAS_NUM_THREADS=$t OMP_NUM_THREADS=$t MKL_NUM_THREADS=$t
  for n in 1 2 3; do
    systemd-run --user --scope -p MemoryMax=8G taskset -c 0-3 \
      python3 -B tasks/a-gas/experiments/v10_trigger_replay.py "$public" "$out/$t-$n"
  done
done
(cd tasks/a-gas && python3 -B -m unittest discover -s experiments -p 'test_v10*.py')
```

授权回放用 `--manifest`。清单包含 `parent`、`parent_sha256`、`baseline_description` 以及按时间顺序排列的 10 条 `rounds`。每条包含 `stage`、`train`、`train_sha256`、`validation`、`validation_sha256`、SDK 降级前的 `recommended`、`budget_available`，并在确认为累计快照时填 `cumulative: true`。数据路径相对清单，SHA 使用 `sha256:` 前缀。当前工具覆盖 `keep` 和任务 A 训练动作，历史产物回退路径需另行提供宿主产物记录。可用 `--config` 指定经核验的 A 配置。清单、数据与检查点保存在本地。

```bash
python3 -B tasks/a-gas/experiments/v10_trigger_replay.py /path/to/manifest.json /path/to/new-output --manifest
```

## 企业赛计分与抗遗忘复测

评分脚本 `contest_scoring.py` 按用户提供的企业赛公式，先对每阶段计算标准化增益，再按包等权计算。漂移分使用截断到 [0, 1] 的包均值，资源收益使用未截断均值。资源成本使用整场 CPU 核秒、GPU 秒、已结算 Token 和已释放标签。正收益时需要冻结批次中其他队伍的最佳效率才能计算排名分。最差阶段只输出最小标准化增益，其余正式分项需要对应规则和数据。

评分输入 JSON 的 `stages` 包含 A、B、C，每包按阶段名提供 `{measured, baseline, reference}`。可选 `resources` 包含 `cpu_core_seconds`、`gpu_seconds`、`settled_tokens`、`released_labels`。可选 `other_team_best` 是其他各队的最佳效率数组。缺少正式基线、参考或团队成本时，只复核代理结果或成本方向。

| 五个代理阶段 | 原优先级 | 受控触发 | 受控触发加指标保护 |
| --- | ---: | ---: | ---: |
| 阶段等权 Macro F1 | 0.249877 | 0.334609 | 0.249877 |
| 最差阶段 Macro F1 | 0.169512 | 0.190109 | 0.169512 |
| 短训尝试 | 2 | 3 | 3 |
| 本地采用 | 0 | 2 | 0 |
| 全十轮逐轮分类指标退步 | 0 | 4 轮 | 0 |

受控触发在代理第 5、9 轮本地采用。后续窗口乙醛或乙烯有分类指标退步。新增的保护对照同时要求当轮和上一可用快照的总体指标及逐类 F1、召回均守住。代理第 5 轮虽有明显当轮增益，但上一窗口有乙醇 F1、乙烯召回和丙酮指标退步。保护启用后保持原表现，同时多执行了一次短训。类别均衡对照只在观察到旧类下降后运行，独立记录。五个代理窗口各只有 1 条甲苯，本实验无法验收后期甲苯恢复。保留原策略作为交付基准。

单次推理评估从现有混淆计数恢复准确率和 Macro F1。V6 回放父权重与 1,244 条公开验证样本固定，7 组交替运行，每组每方法执行 200 次，CPU 中位数从 **13.783 ms** 降到 **6.994 ms**。使用单次推理和原评估的六次十轮回放，在排除计时字段后，逐轮指标、门禁、候选 SHA 及采用决定一致。整段回放 CPU 的变化方向随策略不同，尚未确认端到端节省。固定末轮验证另做三次复测，预测、训练损失和权重逐值一致，训练内循环中位数从 20.69 ms 降至 11.84 ms，但整段训练入口 CPU 从 0.494 秒变为 0.501 秒，资源排名收益待整场测量。

```bash
parent=.tmp-tests/v9-member2/smoke-final/offline-candidate-2-1/checkpoint.npz
public=竞赛训练包/cpu-a-guide-20261110-v1/public
out=$(mktemp -d)
export BASELINE_CPU_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
systemd-run --user --scope -p MemoryMax=8G taskset -c 0-3 \
  python3 -B tasks/a-gas/experiments/benchmark_v10_evaluation.py "$parent" "$public/validation.jsonl"
for n in 1 2 3; do
  systemd-run --user --scope -p MemoryMax=8G taskset -c 0-3 \
    python3 -B tasks/a-gas/experiments/v10_trigger_replay.py "$public" "$out/original-$n" --protect-retention
  systemd-run --user --scope -p MemoryMax=8G taskset -c 0-3 \
    python3 -B tasks/a-gas/experiments/v10_trigger_replay.py "$public" "$out/single-$n" \
    --protect-retention --single-pass-evaluation
done
python3 -B tasks/a-gas/experiments/contest_scoring.py "$out/single-1/result.json" --replay
python3 -B tasks/a-gas/experiments/contest_scoring.py /path/to/verified-score-input.json
```
