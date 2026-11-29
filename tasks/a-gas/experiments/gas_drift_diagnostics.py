"""Offline scoring of frozen task A models on the UCI diagnostic batches."""

import io
import re
from zipfile import ZipFile

from baselines.data import sha256
import numpy as np


def metrics(model, x, y):
    count = len(model.meta["classes"])
    pred = model.predict(x).argmax(axis=1)
    matrix = np.bincount(y * count + pred, minlength=count**2).reshape(count, count)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    correct = matrix.diagonal()
    present = support + predicted > 0
    f1 = 2 * correct / np.maximum(support + predicted, 1)
    return {
        "accuracy": float(correct.sum() / len(y)),
        "macro_f1": float(f1[present].mean()),
        "recall": (correct / np.maximum(support, 1)).tolist(),
        "f1": f1.tolist(),
        "support": support.tolist(),
        "confusion": matrix.tolist(),
    }


def paired_metrics(models, x, y):
    return {name: metrics(model, x, y) for name, model in models.items()}


def read_archive_batches(archive, batches):
    for name in archive.namelist():
        if "__MACOSX" in name:
            continue
        if name.lower().endswith(".zip"):
            with ZipFile(io.BytesIO(archive.read(name))) as nested:
                read_archive_batches(nested, batches)
        match = re.search(r"(?:^|/)batch(\d+)\.dat$", name, re.IGNORECASE)
        if match:
            number = int(match[1])
            if number in batches:
                raise ValueError(f"Duplicate UCI batch {number}")
            batches[number] = archive.read(name)


def read_batch(raw):
    features, labels = [], []
    expected_columns = list(range(1, 129))
    for line in raw.splitlines():
        fields = line.split()
        if not fields:
            continue
        columns, values = zip(*(field.split(b":", 1) for field in fields[1:]))
        if list(map(int, columns)) != expected_columns:
            raise ValueError("Unexpected UCI feature order")
        labels.append(int(fields[0].split(b";", 1)[0]))
        features.append(list(map(float, values)))
    return np.asarray(features), np.asarray(labels)


def diagnose(archive_path, source, public, models):
    """Score frozen checkpoints on historical batches for diagnostics only."""
    raw = archive_path.read_bytes()
    batches = {}
    with ZipFile(io.BytesIO(raw)) as archive:
        read_archive_batches(archive, batches)
    if set(batches) != set(range(1, 11)):
        raise ValueError("Expected UCI batches 1 through 10")
    x, labels = read_batch(batches[1])
    if not np.array_equal(x, source["x"]):
        raise ValueError("UCI batch 1 doesn't match the supplied source features")
    mapping = {int(index): int(label) for index, label in zip(labels, source["y"])}
    if len(set(mapping.values())) != len(mapping) or [mapping[index] for index in labels] != source["y"].tolist():
        raise ValueError("UCI class mapping doesn't match the source labels")
    x, labels = read_batch(batches[2])
    if not np.array_equal(x, public["x"]) or [mapping[index] for index in labels] != public["y"].tolist():
        raise ValueError("UCI batch 2 doesn't match the supplied validation data")
    scores = {}
    for number in range(3, 11):
        x, labels = read_batch(batches[number])
        scores[number] = paired_metrics(models, x, np.asarray([mapping[index] for index in labels]))
    return {"archive_sha256": sha256(raw), "batches": scores}
