# 乙醛优化第二轮与数据来源核验

日期：2026-11-15。所有改动限定 tasks/a-gas/；未使用平台试运行配额。SwanLab 公开链接以实际上传结果为准。

## 初始包与数据来源

新文件 cpu-a-guide-20261110-v1(1).zip 与原文件 cpu-a-guide-20261110-v1.zip 的完整 SHA256 都是：

`7a992b92d92c807869c3eccf25b3bf82dcdeba9174e161d6e8b61d82c3ec8851`

已逐字节核对包内 checkpoint.npz、public/train.jsonl、public/validation.jsonl 与本地实际使用文件完全相同。训练集 445 条来自 batch 1，验证集 1244 条来自 batch 2；只使用这两个集合，来源为包内 TASK.md 声明的 [UCI Gas Sensor Array Drift #224](https://archive.ics.uci.edu/dataset/224/gas)。本工作读取了 UCI 网页说明，但没有重新下载原始网站数据并逐条对照，因此不把包内来源声明说成独立的原始数据校验。B/C 两个网站的数据未用于 A。

官方初始 checkpoint SHA256：fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757。

续训链：官方 checkpoint → lr001 → balanced_long → 本轮候选；每一步保留 Adam 状态、训练均值/标准差及累计步数。六组候选固定同一个 balanced_long 父检查点进行受控比较，未把失败候选串入后续起点。这是本地开发实验，不是平台六次优化提交。

## 诊断与参考

官方基线在训练集上乙醛 F1=0.823529，验证集 F1=0；验证乙醛 109 条中 108 条误判成乙醇。这说明跨批次泛化是重点，增加训练拟合程度不等于解决漂移。

阅读了 [ContextSkillDrift 的无上下文基线源码](https://github.com/nnrg/ContextSkillDrift/blob/main/main_backprop_nocontext.py)，其按历史批次训练、后续批次评价的设计支持保持时间隔离。没有复制其 PyTorch 网络或从头替换官方模型。

参考 [Keras 官方 GaussianNoise 实现](https://github.com/keras-team/keras/blob/master/keras/src/layers/regularization/gaussian_noise.py) 的训练期加噪、推理期关闭原则，自行在 NumPy 基线中实现。没有引入 Keras/PyTorch 依赖，也没有复制第三方代码。噪声作用于使用原始检查点统计量标准化后的训练特征，均值 0，标准差为 input_noise；未读取验证特征估计噪声或拟合统计量。验证标签仅用于评分与选择候选。

## 六组实验

均为 balanced 采样、seed=42、batch=128、200 个追加 epoch；标准化参数和推理预处理完全不变。父模型整体 Macro-F1=0.722833、乙醛 F1=0。

| 候选 | lr | 噪声标准差 | Macro-F1 | Accuracy | 乙醛 F1 | 乙醛正确数/109 | 选择 | SwanLab |
|---|---:|---:|---:|---:|---:|---:|---|---|
| long | 0.003 | 0 | 0.628251 | 0.823151 | 0.052632 | 3 | 未选 | [记录](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/eoxeuog2) |
| fast | 0.01 | 0 | 0.649295 | 0.838424 | 0.052632 | 3 | 未选 | [记录](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/fufa6rvt) |
| noise01 | 0.003 | 0.1 | 0.661094 | 0.844855 | 0.053097 | 3 | 未选 | [记录](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/j2mgpslm) |
| noise03 | 0.003 | 0.3 | 0.733510 | 0.895498 | 0.052632 | 3 | 未选 | [记录](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/xcfolfe9) |
| noise06 | 0.003 | 0.6 | 0.734448 | 0.897106 | 0.052632 | 3 | 保留 | [记录](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/ek60s3b7) |
| noise10 | 0.003 | 1.0 | 0.717334 | 0.890675 | 0.018018 | 1 | 未选 | [记录](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/w1oxigjb) |

选择依据为公开验证 Macro-F1。noise01 的乙醛 F1 略高，但总体成绩明显退化，未选。最佳 noise06 的乙醛预测共 5 条，3 条正确，precision=0.6、recall=3/109=0.027523、F1=0.052632。仍有 105 条乙醛预测为乙醇、1 条预测为甲苯，因此只是有限改善，不能宣称解决。

最佳模型混淆矩阵（行真值、列预测；Ethanol/Ethylene/Ammonia/Acetaldehyde/Acetone/Toluene）：

```text
156   8   0   0   0   0
 10 324   0   0   0   0
  0   0 100   0   0   0
105   0   0   3   0   1
  0   0   0   1 529   2
  0   0   0   1   0   4
```

最佳 checkpoint SHA256：`ea0da2e074cf83135a2d35c1206d5c55233b6290bc387b38bd5b479c9be6b67a`。本地位置 `runs/acetaldehyde-v2/noise06/checkpoint.npz`。

## 实现与复现

model.py 新增可选 input_noise，只影响训练，并验证数值有限及范围；默认 0 保持旧行为。随机数仍按 seed 和累计 epoch 生成，使拆分续训可复现。train.py 新增 --input-noise 参数并写入报告和检查点；adapter.py 透传该参数。refine_acetaldehyde.py 保存六组完整逐 epoch 记录、数据/代码摘要、指标和检查点。test_task.py 新增加噪续训等价、推理不受噪声配置影响、无效参数拒绝测试。

仓库根目录运行（先完成第一轮脚本生成父模型）：

```sh
python3 tasks/a-gas/experiments/refine_acetaldehyde.py --output tasks/a-gas/runs/acetaldehyde-v2
```

最佳续训参数：epochs=200、learning_rate=.003、sampling=balanced、input_noise=.6。这只是当前公开划分选出的候选；未知批次上应重新通过 Harness 门禁，不能无条件上线。

## 实验局限

当前没有外部测试成绩，所有调参仍使用同一公开验证批次，有选择偏差。官方检查点固定 seed=42，没有重新初始化做多种子结论。四轮旧实验加六组新实验共十组本地候选，不代表平台已使用任何评测次数。11 条记录（含基线）已上传团队 SwanLab 项目；无登录浏览器确认项目和指标可访问。

## 最终验证

9 项官方基线测试与 4 项 A 任务测试全部通过；最佳候选独立重跑后 checkpoint SHA256 完全一致。git diff --check 通过，所有新增或修改路径均位于 tasks/a-gas/。

