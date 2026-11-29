"""Task A's overall and per-class validation metrics from a single prediction."""

from controlled_resume import _classification_groups, np


def evaluate_once(model, validation):
    groups = _classification_groups(model, validation)
    classes = model.meta["classes"]
    counts = np.array([[groups.get(f"class:{label}", {}).get("confusion", {}).get(predicted, 0)
                        for predicted in classes] for label in classes])
    correct = counts.diagonal()
    denominator = counts.sum(axis=0) + counts.sum(axis=1)
    present = denominator > 0
    return {"metrics": {"accuracy": float(correct.sum() / counts.sum()),
                        "macro_f1": float(np.mean(2 * correct[present] / denominator[present]))},
            "groups": groups}
