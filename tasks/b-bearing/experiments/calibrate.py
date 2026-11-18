"""B RUL 单调标定实验：留出 1 根训练轴承拟合线性 a*p+b，检验能否消除 high 组系统性低估。

流程：
1. 训练集 9 根轴承，留出 1 根作为标定 holdout，其余 8 根训练
2. 训练（lr 0.003 + log1p + wd 1e-3 + --save-best），用公开验证集做 early-stop 选最优 epoch
3. 在 holdout 上拟合线性 p' = a*p + b
4. 在公开验证集上对比 未标定 vs 标定（总体 + 按 RUL 三分位分组）
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '/home/liu/cpu-b-rul-20261110-v1')


def split_by_bearing(path):
    groups = {}
    for line in open(path, encoding='utf-8'):
        row = json.loads(line)
        b = row['meta']['bearing']
        groups.setdefault(b, []).append(row)
    return groups


def write_jsonl(path, rows):
    with open(path, 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')


def rmse(p, t):
    return float(np.sqrt(np.mean((p - t) ** 2)))


def mae(p, t):
    return float(np.mean(np.abs(p - t)))


def main():
    train_path = 'public/train.jsonl'
    val_path = 'public/validation.jsonl'

    train_groups = split_by_bearing(train_path)
    bearings = sorted(train_groups.keys())
    print(f"训练轴承（{len(bearings)} 根）: {bearings}")

    holdout_bearing = bearings[-1]
    cal_bearings = bearings[:-1]
    print(f"holdout 标定轴承: {holdout_bearing}（{len(train_groups[holdout_bearing])} 条）")
    print(f"训练轴承: {cal_bearings}")

    cal_train_rows = [r for b in cal_bearings for r in train_groups[b]]
    holdout_rows = train_groups[holdout_bearing]
    write_jsonl('/tmp/cal_train.jsonl', cal_train_rows)
    write_jsonl('/tmp/cal_holdout.jsonl', holdout_rows)

    from baselines.train import train_run
    report = train_run('B', '/tmp/cal_train.jsonl', val_path, 'runs/cal-model',
                       resume='checkpoint.npz', epochs=120, hidden=96, log1p=True,
                       weight_decay=1e-3, save_best=True, stage_id='cal')
    print(f"\n训练完成: validation_best={report['validation_best']}, validation_after={report['validation_after']}")

    from baselines.model import Model
    from baselines.data import read_dataset

    model = Model.load('runs/cal-model/best/checkpoint.npz')

    # holdout 标定
    hd = read_dataset('/tmp/cal_holdout.jsonl', 'regression', [])
    pred_h = model.predict(hd['x'])
    true_h = hd['y']
    A = np.vstack([pred_h, np.ones_like(pred_h)]).T
    (a, b), *_ = np.linalg.lstsq(A, true_h, rcond=None)
    print(f"\n线性标定（holdout {holdout_bearing} 上拟合）: p' = {a:.4f} * p + {b:.2f}")
    print(f"  holdout 未标定 RMSE={rmse(pred_h, true_h):.2f}, 标定 RMSE={rmse(a * pred_h + b, true_h):.2f}")

    # 验证集
    vd = read_dataset(val_path, 'regression', [])
    pred_v = model.predict(vd['x'])
    pred_c = a * pred_v + b
    true_v = vd['y']

    q33, q67 = np.quantile(true_v, [1 / 3, 2 / 3])
    group = np.where(true_v < q33, 'low', np.where(true_v < q67, 'mid', 'high'))

    print(f"\n=== 验证集（未标定 vs 标定）===")
    print(f"总体: 未标定 RMSE={rmse(pred_v, true_v):.2f} MAE={mae(pred_v, true_v):.2f} | "
          f"标定 RMSE={rmse(pred_c, true_v):.2f} MAE={mae(pred_c, true_v):.2f}")
    print("分组:")
    for g in ['low', 'mid', 'high']:
        m = group == g
        print(f"  {g}: n={m.sum()}, 未标定 RMSE={rmse(pred_v[m], true_v[m]):.2f} | "
              f"标定 RMSE={rmse(pred_c[m], true_v[m]):.2f}")


if __name__ == '__main__':
    main()
