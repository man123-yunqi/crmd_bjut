"""把任务 B 的 24 隐藏单元 MLP 加宽到更大宽度（默认 96），并做权重迁移。

保守式加宽（Net2Net 风格）：
- 前 24 个隐藏单元完全复制源权重（w1[:, :24]、b1[:24]、w2[:24, :]、b2）
- 新增单元 w1[:, 24:] 随机初始化，b1[24:] 与 w2[24:, :] 置 0，
  使加宽后初始输出与源模型完全一致，训练中逐步激活新容量
- 保留源模型的标准化（mean/scale）与目标缩放（target_mean/target_scale）
- 优化器（Adam）状态与 epoch/step 计数清零（等价于从迁移权重 warm start）
- 在 meta 里记录 migrated_from（源检查点 sha256）作为来源证据
"""
import argparse
import json
from pathlib import Path

import numpy as np

from baselines.model import Model, checkpoint_digest
from baselines.data import read_dataset


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, help="源检查点（hidden=24），例如 round-2/checkpoint.npz")
    ap.add_argument("--train", required=True, help="public/train.jsonl")
    ap.add_argument("--hidden", type=int, default=96, help="目标隐藏宽度，默认 96")
    ap.add_argument("--output", required=True, help="新检查点路径，例如 round-widen/checkpoint.npz")
    args = ap.parse_args()

    source = Model.load(args.source)
    if source.meta["task"] != "regression":
        raise ValueError("只支持回归任务")
    h0 = source.meta["hidden"]
    if args.hidden <= h0:
        raise ValueError(f"目标宽度 {args.hidden} 必须大于源宽度 {h0}")

    train = read_dataset(args.train, "regression", [])
    new = Model("regression", train["paths"], [], train["x"], train["y"],
                hidden=args.hidden, seed=source.meta["seed"],
                learning_rate=source.meta["learning_rate"],
                batch_size=source.meta["batch_size"])

    # 迁移复制下来的权重
    new.params["w1"][:, :h0] = source.params["w1"]
    new.params["b1"][:h0] = source.params["b1"]
    new.params["w2"][:h0, :] = source.params["w2"]
    new.params["b2"] = source.params["b2"].copy()

    # 新增单元保守初始化：偏置与输出连接置 0
    new.params["b1"][h0:] = 0.0
    new.params["w2"][h0:, :] = 0.0

    # 保留标准化与目标缩放
    new.mean = source.mean.copy()
    new.scale = source.scale.copy()
    new.meta["target_mean"] = source.meta["target_mean"]
    new.meta["target_scale"] = source.meta["target_scale"]

    # 优化器状态与计数器清零
    for k in new.params:
        new.first[k] = np.zeros_like(new.params[k])
        new.second[k] = np.zeros_like(new.params[k])
    new.meta["epochs"] = 0
    new.meta["steps"] = 0
    new.meta["profile"] = "B"
    new.meta["target_unit"] = "minutes"
    new.meta["migrated_from"] = checkpoint_digest(args.source)
    new.meta["migration_note"] = (
        f"widen hidden {h0}->{args.hidden}; first {h0} units copied from source; "
        "new units: random w1, zero b1/w2; norm & target scale preserved; Adam reset")

    new.validate()

    # 自检：保守加宽后，前若干样本预测应与源模型完全一致
    x0 = train["x"][:16]
    diff = float(np.max(np.abs(new.predict(x0) - source.predict(x0))))
    print(f"max prediction diff vs source (should be ~0): {diff:.3e}")
    if diff > 1e-6:
        raise RuntimeError("迁移导致预测改变，请检查")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    new.save(args.output)
    print(json.dumps({
        "source": args.source,
        "source_sha256": checkpoint_digest(args.source),
        "output": args.output,
        "output_sha256": checkpoint_digest(args.output),
        "hidden": args.hidden,
        "parameter_count": new.meta["parameter_count"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
