"""任务 B 误差分析：按 RUL 区间 / 按轴承 / 欠估过估方向。

用法: python analyze_error.py <checkpoint> <validation.jsonl>
对 log1p 目标的 checkpoint 会自动 expm1 还原成分钟。
"""
import json
import sys
from pathlib import Path
import numpy as np
from baselines.model import Model
from baselines.data import read_dataset


def main():
    ckpt, val_path = sys.argv[1], sys.argv[2]
    model = Model.load(ckpt)
    data = read_dataset(val_path, "regression", [])
    x, y = data["x"], data["y"]
    pred = model.predict(x)
    if model.meta.get("target_transform") == "log1p":
        pred = np.expm1(pred)
    err = pred - y  # >0 高估，<0 低估

    rows = [json.loads(l) for l in open(val_path, encoding="utf-8") if l.strip()]
    bearings = [r["meta"]["bearing"] for r in rows]

    print("=== 总体 ===")
    print(f"n={len(y)} rmse={np.sqrt(np.mean(err**2)):.1f} mae={np.mean(np.abs(err)):.1f}")
    print(f"真值: mean={y.mean():.1f} min={y.min():.0f} max={y.max():.0f} std={y.std():.1f}")

    print("\n=== 按 RUL 区间 ===")
    bins = [(0, 100), (100, 300), (300, 600), (600, 1000), (1000, 1e9)]
    for lo, hi in bins:
        m = (y >= lo) & (y < hi)
        if m.sum() == 0:
            continue
        e = err[m]
        label = f"{lo}-{int(hi)}" if hi < 1e9 else f"{lo}+"
        print(f"{label:>10}: n={m.sum():4d} rmse={np.sqrt(np.mean(e**2)):7.1f} "
              f"mae={np.mean(np.abs(e)):7.1f} mean_err={e.mean():7.1f}")

    print("\n=== 按轴承 ===")
    for b in sorted(set(bearings)):
        m = np.array([bb == b for bb in bearings])
        e = err[m]
        print(f"{b}: n={m.sum():4d} rmse={np.sqrt(np.mean(e**2)):7.1f} "
              f"mae={np.mean(np.abs(e)):7.1f} mean_err={e.mean():7.1f}")

    print("\n=== 欠估/过估 ===")
    over = err > 0
    print(f"高估样本: {over.sum()} ({over.mean()*100:.1f}%)  低估样本: {(~over).sum()} ({(~over).mean()*100:.1f}%)")
    if over.any():
        print(f"高估均值: {err[over].mean():.1f}  最大高估: {err[over].max():.1f}")
    if (~over).any():
        print(f"低估均值: {(-err[~over]).mean():.1f}  最大低估: {(-err[~over]).max():.1f}")
    # 各区间的高估占比
    print("\n=== 各区间高估占比 ===")
    for lo, hi in bins:
        m = (y >= lo) & (y < hi)
        if m.sum() == 0:
            continue
        label = f"{lo}-{int(hi)}" if hi < 1e9 else f"{lo}+"
        print(f"{label:>10}: 高估占比 {(err[m] > 0).mean()*100:.1f}%")


if __name__ == "__main__":
    main()
