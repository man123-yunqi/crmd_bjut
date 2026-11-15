# 乙醛类别校正：第三轮实验

日期：2026-11-16。范围仅为成员 2 的 `tasks/a-gas/`；以下均为官方 A 包的公开验证批次成绩，未使用平台隐藏测试或试运行配额。

## 问题和假设

官方 A 包的批次 1 有 445 条训练样本、批次 2 有 1244 条公开验证样本。官方基线将 109 条乙醛中的 108 条判为乙醇，乙醛 F1=0。第二轮训练期加噪后的模型仍将 105 条乙醛判为乙醇，乙醛 F1=0.052632。

假设：同一次测量内，16 个传感器在相同响应特征上的**相对幅度**比绝对幅度更能区分乙醇与乙醛。UCI [Gas Sensor Array Drift 数据集说明](https://archive.ics.uci.edu/dataset/224/gas)给出每个样本 16 个传感器、每个传感器 8 个响应特征的结构。本实现据此按 `16×8` 重排 128 维输入；没有复制外部代码。

## 方法与数据边界

1. 对每个输入值作带符号的 `log1p(abs(x))`，再按同一条样本、同一种特征在 16 个传感器上的平均绝对值缩放。每条样本独立处理，预测时不依赖目标批次的统计量。
2. 只取训练批次的 90 条乙醇和 30 条乙醛，计算训练均值、标准差，并拟合逆类频率加权的岭回归二分类头（正则系数 1）。其 129 个系数及训练统计量写入原 MLP 检查点的元数据。
3. 推理时保留原六分类模型对乙醇与乙醛的总概率，以及其余四类的概率；二分类头只决定将这部分概率质量给乙醇还是乙醛。原有 MLP 权重和 Adam 状态不变，仍可继续训练及回滚。

拟合只读取官方包 `public/train.jsonl`。`public/validation.jsonl` 的标签只用于事后评分和选择候选。没有重新下载 UCI 原始数据；数据来源依据官方 A 包的任务说明，包内训练和验证文件与用户提供的两个同名 A ZIP 已核对一致。B、C 数据集未用于本任务。

## 公开验证结果

做了两个校正头候选：一是直接使用官方初始检查点，二是使用第二轮 `noise06` 续训检查点。两者均只拟合校正头，本轮没有额外训练 MLP。前者按赛题主指标 Macro-F1 排名更高，后者的乙醛 F1 和 Accuracy 更高。

| 模型 | Macro-F1 | Accuracy | 乙醛 F1 | 乙醛正确数/109 | SwanLab |
|---|---:|---:|---:|---:|---|
| 官方初始检查点 | 0.714030 | 0.878617 | 0 | 0 | [第一轮基线](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/nw3u8nn3) |
| 第二轮 `noise06` | 0.734448 | 0.897106 | 0.052632 | 3 | [第二轮记录](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/ek60s3b7) |
| 官方初始检查点 + 相对响应校正 | **0.928085** | 0.964630 | 0.968610 | **108** | [本轮主指标最佳记录](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/vlfechku) |
| `noise06` + 相对响应校正 | 0.926813 | **0.980707** | **0.981818** | **108** | [本轮乙醛 F1 最佳记录](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/drt8bipv) |

主指标最佳的混淆矩阵（行真值、列预测；顺序为乙醇、乙烯、氨、乙醛、丙酮、甲苯）：

```text
157   5   1   1   0   0
 29 302   0   3   0   0
  0   0 100   0   0   0
  0   0   0 108   0   1
  0   0   0   2 528   2
  0   0   0   0   0   5
```

`noise06` + 校正头的混淆矩阵：

```text
155   8   0   1   0   0
  9 324   0   1   0   0
  0   0 100   0   0   0
  0   0   0 108   0   1
  0   0   0   1 529   2
  1   0   0   0   0   4
```

主指标最佳候选的乙醛预测共 114 条，其中 108 条正确，precision=108/114，recall=108/109；`noise06` 候选预测乙醛 111 条，其中 108 条正确，precision=108/111。其余四类的概率在校正前后保持不变。仅在训练批次乙醇/乙醛样本上做的分层五折交叉验证得到 30 TP、0 FP、0 FN；这只验证源批次内部拟合，不能证明对未来批次的表现。

## 可复现性与 Harness 接口

训练文件 SHA256：`c724014feb2c968d144e167f4997d2ad2125df3825abf4306c9c87c8f08de6c0`；公开验证文件 SHA256：`6be1370388bf67d017f7426a51e149a65baf9bc1186f5f41f6731ce5006ffbee`。主指标最佳候选由官方检查点 `fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757` 得到，检查点 SHA256 为 `b5d1e17ca644391658bc24e12e741f5c12fe4ae80940dd5576e1e463778e2864`。乙醛 F1 最佳候选的父检查点 SHA256 为 `ea0da2e074cf83135a2d35c1206d5c55233b6290bc387b38bd5b479c9be6b67a`，校正后检查点 SHA256 为 `36a92c1e0203f04f4e17bcd3875b1754e4d1be5b59c38030d4c1f0db49893286`。后者独立重跑得到完全相同的检查点摘要和指标。

主指标最佳只需要官方 A 包；从仓库根目录运行：

```sh
python3 tasks/a-gas/experiments/train_pair_head.py --parent 竞赛训练包/cpu-a-guide-20261110-v1/checkpoint.npz --output tasks/a-gas/runs/acetaldehyde-v3/official_pair_head
```

乙醛 F1 最佳需先按 `README.md` 运行第一轮和第二轮脚本，生成 `runs/acetaldehyde-v2/noise06/checkpoint.npz`，再运行：

```sh
python3 tasks/a-gas/experiments/train_pair_head.py --output tasks/a-gas/runs/acetaldehyde-v3/pair_head
python3 scripts/check_adapter.py a-gas
python3 tasks/a-gas/experiments/test_task.py
```

Harness 的既有训练入口可直接使用 `extra_train_args: ["--pair-head"]`，由 `baselines.train` 在每次训练时仅用传入的训练批次拟合校正头；`adapter.train` 也可用 `config["pair_head"] = true`。本轮从官方初始检查点续训 3 个 epoch 并启用该参数的真实命令行运行，得到公开验证 Macro-F1=0.918840、Accuracy=0.971865；[SwanLab 逐 epoch 记录](https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/3z7tmana)。该检查点 SHA256：`1ee5cd58e286fce2d67e5d757c6b8d25f3cd0d21fc8fba95ba5dec5ab40263b8`。这是可由当前 Harness 入口直接重现的独立验证；其额外 MLP 训练使成绩不同于表中的纯校正头候选。

权重和数据按任务书不提交 GitHub；脚本、参数、摘要、公开记录均在成员 2 目录。主指标最佳检查点在本机忽略目录 `tasks/a-gas/runs/acetaldehyde-v3/official_pair_head/checkpoint.npz`；乙醛 F1 最佳检查点在 `tasks/a-gas/runs/acetaldehyde-v3/pair_head/checkpoint.npz`。构建比赛镜像时需按上述步骤在允许的数据环境重建或由队长整合检查点。

## 限制与上线判断

相对响应变换经过多次公开验证批次探索才选定，最终岭回归的系数虽只由训练批次拟合，**方法选择仍受公开验证集影响**，成绩存在选择偏差。没有隐藏测试、第三批次或多种子结论。甲苯公开验证仅 5 条；目前不能保证未来批次或平台正式评测同样达到 0.928085。该校正使用硬二分类路由，概率未做校准；生产上线仍应由 Harness 在独立数据上执行门禁和回滚，不能只据此公开验证成绩自动上线。
