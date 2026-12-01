# Issue 11 · A 气体识别回放

开发起点为 `845520f9a82b736716060542692abc43db9d81a5`。本 PR 交付独立回放、分类误差和资源测量，生产训练器与 Harness 仍使用基线版本。

## 数据与实验边界

公开起始包有 445 条授权训练行和 1,244 条公开验证行。按训练文件原始顺序分成五段，每段 89 条。仅用首段训练 20 epoch 得到 seed=42 的代理父检查点，避免完整起始模型提前见过后四段。该父模型明显弱于正式第 2 轮模型。训练文件 SHA-256 为 `c724014feb2c968d144e167f4997d2ad2125df3825abf4306c9c87c8f08de6c0`，公开验证文件为 `6be1370388bf67d017f7426a51e149a65baf9bc1186f5f41f6731ce5006ffbee`。批次 3–10 的外部 UCI 数据未进入实验。正式后续训练快照和对应父权重未在此实验中重放。

每段回放两轮，第二轮反序并重新编码训练行；共十轮。分别提供累计训练集、仅当前训练批次。先用连续验证窗口检查数据重排与类别集中场景，再按类别在各自原顺序内切五份，使每个窗口包含六类。第二种是见到连续窗口的类别偏斜后增加的敏感性检查，不能视为独立测试集。公开集仅用于评估；各窗口实际支持数见结果中的 groups。原始连续窗口末段只有丙酮，因此单窗口胜出不足以证明六分类改善。完整公开集只有 5 条甲苯，也不足以验证正式后期的甲苯恢复。

## 建议的任务 A 触发条件

对授权训练行的 128 维数值与标签做规范化指纹，跨轮累计已见指纹。文件哈希可快速识别完全相同的文件；重排序、键顺序、样本改名及单独变更验证集均不构成新增训练证据。本方案将特征和标签完全相同的观测保守计作重复。首次建立参考；后续真正新增至少 20 条，且满足以下任一条件时，开放一次 3 epoch 训练候选：

- 在本轮和上一轮验证快照上重新评估**同一父模型**，公开 Macro F1 下降至少 0.1。
- 对新增部分与首批训练参考运行既有漂移检测。特征 PSI > 0.2、近似 KS > 0.2 或标签总变差 > 0.1。

这些数值沿用基线配置，在读取后续窗口结果前固定。跨阶段下降仅用于预警。比较父与候选时始终使用同一轮验证快照。去重失败实验需要匹配父 SHA、规范化训练及验证内容和有效动作（此回放固定学习率与轮数，仅 pair head 开关可变）。运行异常不能作为已测拒绝。建议队长持久化已见训练行及拒绝签名，接入上述条件时仍由现有决策和宿主门禁决定是否采用。

使用基线的 3 epoch、学习率 0.003 和既有 pair head 开放规则，调用原分类评估、类别支持检查及 gates.compare。公开 Macro F1 至少 +0.005，支持数至少 20 的类别最多下降 0.03，候选训练预算 600 秒。每次候选检查父 SHA、加载后的指标及重复加载后的逐样本概率。

## 结果与采用判断

六类验证窗口中，累计日程在第 5、9 轮通过门禁，仅当前批次日程在第 3、5 轮通过。每种日程的五个重复轮次均保留父模型。连续窗口累计日程第 5 轮虽然整体提高，乙醛 F1 下降约 0.4934，门禁拒绝；第 9 轮为单类验证。完整公开集回看如下：

| 代理模型 | Accuracy | Macro F1 | 乙醇召回率 | 乙醛 F1 |
|---|---:|---:|---:|---:|
| 首段父模型 | 0.409968 | 0.274965 | 0.817073 | 0.512821 |
| 仅当前批次日程最终模型 | 0.416399 | 0.302932 | 0.756098 | 0.689655 |
| 累计日程最终模型 | 0.671222 | 0.461204 | 0.768293 | 0.000000 |

乙醇召回在两种日程中均下降，累计日程还出现乙醛退化。按用户要求保留正式模型。这组实验支持为漂移批次开放候选、继续保留门禁；公开代理结果不能证明正式分数、最差阶段或恢复速度提高。

同父补测了一种六分类校正。先取各传感器内的标准化响应和保留幅度的均值，再用训练行拟合对父模型分类分数的岭回归残差。累计日程仅第 7 轮通过门禁，Macro F1 从 0.395245 升至 0.418078。仅当前批次的四次候选全部被拒绝，其中第 7、9 轮均损害乙醛。按这组证据保留短训对照，校正只供离线复核。[六分类校正明细](formal3-shadow-results.json)

完整数字见 [逐阶段证据](formal3-replay-results.json)。其中 before/after 包括 Macro F1、Accuracy、分类支持数、F1、召回率和按真实类别统计的混淆矩阵；组缺失表示真实样本数为零。每轮附训练和验证 SHA、父及可用候选 SHA、依据、决策和耗时。分线程结果附三个独立进程的墙钟秒、进程 CPU 秒和峰值 RSS MiB 的中位数、范围及原始值。回放计时含读写、拟合、门禁、重载校验，另附的全公开集诊断放在回放计时之外。

六类窗口下，单线程累计日程的墙钟中位数为 2.687 秒、CPU 为 2.250 秒，仅当前批次分别为 1.939 秒、1.539 秒。两线程墙钟略快，CPU 用时接近翻倍。代理回放建议使用单线程，正式批次到位后再复测线程选择。已有基线与实验回归测试共 28 项通过。

## 复现

从仓库根目录运行，实际测量环境为 WSL2 Linux x86_64、Python 3.10.12、NumPy 1.26.4。以 cgroup v2 限制 CPU 0–3、MemoryMax=8G；每次启动新的 Python 进程，工作目录放在 Linux 文件系统。所需的竞赛初始包由本机提供。以下命令应在同样限制的 Linux 环境内执行。

```bash
set -eu
out=$(mktemp -d)
mkdir "$out/metrics"
src=tasks/a-gas/experiments
public=竞赛训练包/cpu-a-guide-20261110-v1/public
for t in 1 2 4; do
  export BASELINE_CPU_THREADS=$t OPENBLAS_NUM_THREADS=$t MKL_NUM_THREADS=$t OMP_NUM_THREADS=$t
  for n in 1 2 3; do
    for mode in current cumulative; do
      for layout in ordered stratified; do
        args=()
        if [[ $layout == stratified ]]; then args+=(--stratified); fi
        tag=$layout-$t-$n-$mode
        python3 "$src/formal3_replay.py" "$public" "$out/$tag" "$mode" "${args[@]}"
        cp "$out/$tag/result.json" "$out/metrics/$tag.json"
      done
    done
  done
done
python3 "$src/formal3_summary.py" "$out/metrics" "$out/summary.json"
export BASELINE_CPU_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
for mode in current cumulative; do
  python3 "$src/formal3_shadow.py" "$out/stratified-1-1-$mode"
done
```

取得正式授权快照后，可另建 `manifest.json`。填写 `parent`、带 `sha256:` 前缀的 `parent_sha256` 和顺序排列的十条 `rounds`。每条包含 `train`、`validation`，路径相对清单文件。清单首轮记录输入父模型和参考训练数据，更新条件从下一轮生效。

```bash
python3 tasks/a-gas/experiments/formal3_replay.py /path/to/manifest.json /path/to/new-output --manifest
```
