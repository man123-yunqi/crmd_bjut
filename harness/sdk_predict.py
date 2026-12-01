"""workspace.v2 预测：加载选中产物自己的代码，SDK 负责逐行刷新输出。"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASK_DIRS = {"A": "a-gas", "B": "b-bearing", "C": "c-engine"}


def load_backend(directory: Path):
    """使用独立包名加载，避免 A/B/C 或历史版本共用 baselines 模块缓存。"""
    directory = directory.resolve()
    name = "_contest_baselines_" + hashlib.sha256(str(directory).encode()).hexdigest()[:24]
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, directory / "__init__.py", submodule_search_locations=[str(directory)]
        )
        if spec is None or spec.loader is None:
            raise ValueError("产物缺少可加载的 baselines 包")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return importlib.import_module(name + ".model"), importlib.import_module(name + ".predict")


@lru_cache(maxsize=8)
def _loaded(code: str, checkpoint: str, stamp: int, size: int):
    del stamp, size
    model_module, prediction_module = load_backend(Path(code))
    return model_module.Model.load(checkpoint), prediction_module.predict


@lru_cache(maxsize=8)
def _artifact_metadata(path: Path, revision: tuple[int, ...]):
    return json.loads(path.read_text(encoding="utf-8"))


def predict(sample, model_dir):
    root = Path(model_dir).resolve()
    raw_checkpoint = os.environ.get("CONTEST_ARTIFACT_PATH")
    checkpoint = Path(raw_checkpoint).resolve() if raw_checkpoint else root / "checkpoint.npz"
    if not checkpoint.is_relative_to(root) or not checkpoint.is_file():
        raise ValueError("选中检查点不在挂载产物目录内或不存在")

    dataset = sample.dataset_key
    metadata_file = root / "submission.json"
    metadata = {}
    if metadata_file.is_file():
        if root == Path("/model"):
            stamp = metadata_file.stat()
            revision = (stamp.st_dev, stamp.st_ino, stamp.st_size, stamp.st_mtime_ns, stamp.st_ctime_ns)
            metadata = _artifact_metadata(metadata_file, revision)
        else:
            metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    if metadata:
        if metadata.get("schema") != "aiplus.sdk.artifact.v1":
            raise ValueError("不支持的产物元数据")
        if dataset and metadata.get("dataset_key") != dataset:
            raise ValueError("预测上下文与产物数据集不一致")
        if metadata.get("task") != sample.task:
            raise ValueError("预测任务与产物任务不一致")
        dataset = metadata["dataset_key"]

    # 官方初始产物可能没有选手代码；仅这种情况使用镜像中对应的基线实现。
    code = root / "baselines"
    if not code.is_dir():
        if metadata or dataset not in TASK_DIRS:
            raise ValueError("产物缺少预测代码，且无法识别官方初始产物")
        code = ROOT / "tasks" / TASK_DIRS[dataset] / "baselines"
    info = checkpoint.stat()
    model, infer = _loaded(str(code), str(checkpoint), info.st_mtime_ns, info.st_size)
    if model.meta["task"] != sample.task:
        raise ValueError("预测任务与检查点类型不一致")
    if dataset and model.meta.get("profile") != dataset:
        raise ValueError("预测数据集与检查点 profile 不一致")
    return infer(model, sample.inputs)
