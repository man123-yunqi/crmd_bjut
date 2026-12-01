"""Task A's overall and per-class validation metrics from a single prediction."""

from controlled_resume import np


def evaluate_once(model, validation):
    return classification_metrics(model.meta["classes"], validation["y"], model.predict(validation["x"]).argmax(axis=1))


def classification_metrics(classes, expected, predicted):
    size = len(classes)
    expected = expected.astype(int, copy=False)
    counts = np.bincount(expected * size + predicted, minlength=size * size).reshape(size, size)
    support = counts.sum(axis=1)
    correct = counts.diagonal()
    denominator = counts.sum(axis=0) + support
    present = denominator > 0
    groups = {
        f"class:{classes[index]}": {
            "support": int(support[index]),
            "macro_f1": float(2 * correct[index] / denominator[index]),
            "recall": float(correct[index] / support[index]),
            "confusion": dict(zip(classes, counts[index].tolist())),
        }
        for index in np.flatnonzero(support)
    }
    return {"metrics": {"accuracy": float(correct.sum() / counts.sum()),
                        "macro_f1": float(np.mean(2 * correct[present] / denominator[present]))},
            "groups": groups}
