# Issue #4：乙醇／乙烯相对响应候选

此文件记录成员 2 的**本地探索候选**。队长指定的公开验证 Macro-F1 为 0.9238978714953943 的父检查点不在当前 GitHub 文件树或本机 A 产物目录，因此还没有完成队长要求的同父验收，也没有改动公共门禁。以下指标来自现有“官方检查点＋乙醛头”父模型的公开验证集，不是平台成绩。

## 方法与训练来源

沿用原乙醛头的 `16×8` 逐样本相对响应特征：带符号 `log1p`、每个特征类型按本样本 16 个位置的平均绝对值缩放；在训练批次的 Ethanol 90 条、Ethylene 98 条上做类别平衡 ridge，正则固定为原头的 `1.0`，阈值固定为 0。只重新分配这两类的原预测概率质量，先运行已有乙醛头，再运行新头。乙醇或乙烯不足 20 条时跳过新拟合并报告原因；已有头在未请求重拟合时保留。参数、标准化、阈值均未用公开验证集拟合。训练器参数 `--ethylene-head` 默认关闭。

公开训练包仅有 `source_batch=1`，没有第二个可独立留出的训练批次。为检查明显过拟合，在该批次内按类别和样本序号做五折、每折仅由其他四折拟合新头；五折原模型 Macro-F1 约 .95/.96/.98/.98/.95，新头约 .94/.96/.98/.98/.95。第一折退化、其余基本持平，**没有训练侧跨批次改善证据**。原 MLP 和已有乙醛头曾使用同一公开训练批次，这个五折只能检查新头的拟合行为，不能声称整套模型的独立验证。若队长能提供其他授权训练批次，应按整批次再验证。

## 同一现有父模型的本地对照

复现父检查点：`tasks/a-gas/runs/acetaldehyde-v3/official_pair_head/checkpoint.npz`，SHA256 `b5d1e17ca644391658bc24e12e741f5c12fe4ae80940dd5576e1e463778e2864`。从该父模型续训 1 epoch 且启用新头，候选 SHA256 `ec16ab905daad7e207843645ce4e2b667a3e032b134b648650f3dbe88e9fa8c5`；单线程训练器记录 **0.0122 秒**（拟合新头和 MLP 更新，不含进程启动与数据加载），低于 600 秒。训练数据 SHA256 `c724014feb2c968d144e167f4997d2ad2125df3825abf4306c9c87c8f08de6c0`，公开验证数据 SHA256 `6be1370388bf67d017f7426a51e149a65baf9bc1186f5f41f6731ce5006ffbee`。

| 指标 | 父模型 | 候选 | 方向 |
|---|---:|---:|---|
| Macro-F1 | .928085 | **.938762** | +.010677 |
| Accuracy | .964630 | **.985531** | +.020900 |
| Ethanol F1 / support 164 | .897143 | **.966154** | 提升 |
| Ethylene F1 / support 334 | .942278 | **.983508** | 提升 |
| Acetaldehyde F1 / support 109 | .968610 | **.977376** | 提升 |
| Ammonia F1 / support 100 | .995025 | .995025 | 持平 |
| Acetone F1 / support 532 | .996226 | .996226 | 持平 |
| Toluene F1 / support 5 | .769231 | .714286 | 下降，样本极少 |

静态头测试中，乙烯→乙醇错误从 29 降到 4；续训后该方向也是 4。甲苯 support 5，其波动保留在 Macro-F1 里，不用于 support≥20 的单类 3% 门禁。其余五类均未退化。公开验证集已被用于评估候选，存在选择偏差；没有把它用于选择正则、阈值、权重或训练 epoch。

复现命令（在 `tasks/a-gas/` 下，Python 3.12 / NumPy 1.26.4，线程环境变量均设为 1）：

```sh
python3 -m baselines.train --profile A \
  --train ../../竞赛训练包/cpu-a-guide-20261110-v1/public/train.jsonl \
  --validation ../../竞赛训练包/cpu-a-guide-20261110-v1/public/validation.jsonl \
  --resume runs/acetaldehyde-v3/official_pair_head/checkpoint.npz \
  --epochs 1 --ethylene-head --stage-id issue4-ethylene --output runs/issue4-candidate
```

`experiments/test_issue4.py` 检查 19 条训练边界、检查点保存加载、预测概率、同一父产物的提升、support≥20 单类退化上限、父摘要和耗时。SwanLab 上传脚本为 `experiments/upload_issue4_swanlab.py`，先核对父／候选及数据摘要；当前 Linux 环境连接 `api.swanlab.cn` 返回 `No route to host`，**尚无公开记录链接**。联网后需上传并记录链接。候选产物保留在被 Git 忽略的 `runs/issue4-candidate/`，不提交数据或权重。
