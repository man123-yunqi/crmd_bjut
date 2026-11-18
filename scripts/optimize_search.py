#!/usr/bin/env python3
"""PyTRiO 设计候选配置、本地真实训练的超参搜索；显式 --execute 才产生费用。

模型只能从脚本事先生成的候选清单中点选，不能发明命令或超参。
每个候选独立训练、独立门禁、独立 SwanLab 记录；未过门禁不替换父模型。
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness import actions, baseline, gates, llm, state
from harness.config import load_config
from harness.dataset import read_jsonl

MODEL = "Qwen/Qwen3.8-27B"
ENDPOINT = "https://pytrio.com/api/openai/v1/chat/completions"
TASK_DIRS = {"A": "a-gas", "B": "b-bearing", "C": "c-engine"}
PICKS_PER_ROUND = 3

INSTRUCTION = (
    "你是工业模型的训练策略专家。你的输出决定接下来真实训练哪些配置，所以要按证据推理，不要凭感觉。\n"
    "任务背景：A 是气体分类，指标 Macro-F1 越高越好，门禁要求绝对提升 >= 0.005；"
    "B 是轴承剩余寿命回归，RMSE 越低越好，门禁要求相对改善 >= 1%；"
    "C 是发动机剩余寿命回归，RMSE 越低越好，门禁要求相对改善 >= 1%。"
    "所有候选都从给定的父检查点续训，父模型已包含当前最优权重与优化器状态。\n"
    "你可以从候选清单中最多选择 3 个配置，它们会在本地按受控 CPU 线程真实训练并公开验证。"
    "head-only 是训练侧新头拟合，不更新 MLP epoch 或 Adam step；不能把零 epoch 说成 MLP 续训。"
    "训练预算充足，优先探索有明确机制解释、且与历史失败配置不同的方向；"
    "同一父模型下不要重复已试过的配置。若历史证据说明继续训练只会小幅波动（例如改善远低于门槛），"
    "返回空列表表示停止，而不是凑满 3 个。\n"
    "注意：超长训练可能过拟合或放大高 RUL 低估；提高学习率可能破坏已收敛的权重；"
    "均衡采样/加噪只在训练集上生效，可能损害整体精度。请把这些风险写进理由。\n"
    "只返回 JSON，不要输出解释性段落。"
)

PICK_SCHEMA = '{"picks": ["候选键", "..."], "reason": "每个选择一句话机制解释，含风险"}'
SELECT_SCHEMA = '{"selected": "parent 或某个候选键", "reason": "为什么这个候选在门禁允许范围内更可信"}'


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")


def candidate(epochs, learning_rate, extra, batch_size=None):
    item = {"epochs": int(epochs), "learning_rate": float(learning_rate), "extra_train_args": list(extra)}
    if batch_size is not None:
        item["batch_size"] = int(batch_size)
    return item


def build_shortlist(task: str, pair_head_ok: bool) -> dict[str, dict]:
    """脚本生成的封闭候选集；模型只能按键点选。"""
    head = ["--pair-head"] if (task == "A" and pair_head_ok) else []
    if task == "A":
        rows = {
            "A-lr003-e10-bal": (10, 0.003, ["--sampling", "balanced"], None),
            "A-lr003-e10-n001": (10, 0.003, ["--input-noise", "0.01"], None),
            "A-lr0015-e15-bal": (15, 0.0015, ["--sampling", "balanced"], None),
            "A-lr006-e6": (6, 0.006, [], None),
            "A-lr006-e10-bal": (10, 0.006, ["--sampling", "balanced"], None),
            "A-lr003-e15-n003": (15, 0.003, ["--input-noise", "0.03"], None),
            "A-lr00075-e15-bal": (15, 0.00075, ["--sampling", "balanced"], None),
            "A-lr0015-e10-n001": (10, 0.0015, ["--input-noise", "0.01"], None),
            "A-lr003-e10-b64": (10, 0.003, [], 64),
            "A-lr0015-e10-b128": (10, 0.0015, [], 128),
            "A-lr0005-e15": (15, 0.0005, [], None),
            "A-lr003-e6": (6, 0.003, [], None),
        }
    elif task == "B":
        base = ["--hidden", "96", "--log1p"]
        rows = {
            "B-lr001-e120-wd001-a1": (120, 0.001, base + ["--weight-decay", "0.001", "--asym", "1"], None),
            "B-lr0005-e200-wd001": (200, 0.0005, base + ["--weight-decay", "0.001"], None),
            "B-lr002-e120-wd001-a15": (120, 0.002, base + ["--weight-decay", "0.001", "--asym", "1.5"], None),
            "B-lr001-e200-wd01": (200, 0.001, base + ["--weight-decay", "0.01"], None),
            "B-lr0005-e300-wd01-a2": (300, 0.0005, base + ["--weight-decay", "0.01", "--asym", "2"], None),
            "B-lr001-e60-wd0-a15": (60, 0.001, base + ["--asym", "1.5"], None),
            "B-lr0003-e200-wd003-a15": (200, 0.0003, base + ["--weight-decay", "0.003", "--asym", "1.5"], None),
            "B-lr0015-e100-wd003": (100, 0.0015, base + ["--weight-decay", "0.003"], None),
            "B-lr0005-e120-wd01-b64": (120, 0.0005, base + ["--weight-decay", "0.01"], 64),
            "B-lr002-e60-wd001-a2": (60, 0.002, base + ["--weight-decay", "0.001", "--asym", "2"], None),
            "B-lr0008-e300-wd003": (300, 0.0008, base + ["--weight-decay", "0.003"], None),
            "B-lr001-e120-wd001-a2": (120, 0.001, base + ["--weight-decay", "0.001", "--asym", "2"], None),
        }
    else:
        rows = {
            "C-lr0005-e100": (100, 0.0005, [], 256),
            "C-lr001-e200": (200, 0.001, [], 256),
            "C-lr0005-e200-b512": (200, 0.0005, [], 512),
            "C-lr0003-e200": (200, 0.0003, [], 256),
            "C-lr0008-e150": (150, 0.0008, [], 256),
            "C-lr001-e100-b128": (100, 0.001, [], 128),
            "C-lr0005-e300": (300, 0.0005, [], 256),
            "C-lr002-e100": (100, 0.002, [], 256),
            "C-lr0003-e300-b512": (300, 0.0003, [], 512),
            "C-lr0008-e200-b128": (200, 0.0008, [], 128),
            "C-lr0015-e150": (150, 0.0015, [], 256),
            "C-lr0005-e60-b64": (60, 0.0005, [], 64),
        }
    options = {}
    for key, (epochs, learning_rate, extra, batch) in rows.items():
        options[key] = candidate(epochs, learning_rate, head + extra, batch)
    return options


def ask(config, payload, schema, key, allowed, log_path, budget, retries=2):
    """真实调用 PyTRiO；失败只重试网络类错误，不重复已成功的解析失败。"""
    token = os.environ.get("PYTRIO_API_KEY", "").strip()
    if not token or "***" in token:
        raise RuntimeError("没有可用的 PyTRiO 凭据")
    messages = [
        {"role": "system", "content": INSTRUCTION + " 输出格式：" + schema + f"；{key} 必须在允许列表内。"},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, allow_nan=False)},
    ]
    body = {"model": MODEL, "max_tokens": budget, "temperature": 0, "enable_thinking": False, "messages": messages}
    request = urllib.request.Request(
        ENDPOINT, data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + token}, method="POST")
    for attempt in range(retries + 1):
        started = time.monotonic()
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                data = json.loads(response.read().decode("utf-8"))
            break
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"PyTRiO HTTP {error.code}；未自动重试") from None
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries:
                raise RuntimeError("PyTRiO 网络失败；已用尽重试") from None
            time.sleep(2 * (attempt + 1))
    receipt = {"model": data.get("model"), "response_id": data.get("id"), "usage": data.get("usage") or {},
               "elapsed_seconds": round(time.monotonic() - started, 3), "request": payload.get("stage")}
    with Path(log_path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(receipt, ensure_ascii=False) + "\n")
    text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    value = llm._extract_json(text)
    if not isinstance(value, dict) or not isinstance(value.get(key), (list, str)):
        raise ValueError("模型输出结构不符合要求")
    reason = value.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("模型没有给出理由")
    return value[key], reason[:1500], receipt


def pick_candidates(value, allowed):
    if not isinstance(value, list) or len(value) > PICKS_PER_ROUND:
        raise ValueError("选择数量超出上限")
    picks = []
    for item in value:
        if not isinstance(item, str) or item not in allowed:
            raise ValueError("模型选择的配置不在候选清单内")
        if item in picks:
            raise ValueError("重复选择同一配置")
        picks.append(item)
    return picks


def publish(report, folder):
    import swanlab
    if not os.environ.get("SWANLAB_API_KEY"):
        os.environ.pop("SWANLAB_API_KEY", None)
    settings = swanlab.Settings(
        probe={name: False for name in ("git", "requirements", "conda", "hardware", "runtime", "swanlab", "monitor")},
        terminal={"proxy_type": "none"})
    run = swanlab.init(
        workspace="crmd_bjut", project="industrial-self-evolution", public=True,
        name=f"{datetime.now(timezone.utc):%Y%m%d}_captain_{report['task']}_{folder.name}",
        group="ABC-search-real-pytrio", job_type="p41",
        tags=["p41", report["task"], "captain", "real-pytrio", "public-only"],
        description="模型设计配置、本地真实续训的公开数据实验；不是赛事宿主或平台成绩。",
        config={key: report.get(key) for key in (
            "kind", "task", "candidate_key", "action", "parent_sha256", "gate", "decision",
            "parent_unchanged", "source_sha256", "dataset_sha256", "training_configuration",
            "guidance", "guidance_scope")},
        mode="online", on_online_error="raise", settings=settings, log_dir=str(folder / "swanlog"))
    history = folder / "candidate" / "history.jsonl"
    if not history.is_file():
        history = folder / "history.jsonl"
    if history.is_file():
        for line in history.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            metrics = {"train/loss": row.get("loss")}
            metrics.update({"validation/" + k: v for k, v in row.get("validation", {}).items()})
            swanlab.log({k: v for k, v in metrics.items() if type(v) in (int, float) and math.isfinite(v)},
                        step=int(row["epoch"]))
    metrics = {}
    for group in ("before", "candidate"):
        metrics.update({f"{group}/{k}": v for k, v in (report.get(group) or {}).get("metrics", {}).items()
                        if type(v) in (int, float) and math.isfinite(v)})
    swanlab.log(metrics)
    identity, url = run.id, run.url
    swanlab.finish()
    return {"id": identity, "url": url, "upload_requested": True}


def run_candidate(task, config, option, key, parent, parent_sha, before, folder, publish_cloud, guidance=None):
    folder.mkdir(parents=True)
    config["extra_train_args"] = list(option["extra_train_args"])
    training = baseline.train(config, config["data"]["train"], config["data"]["validation"], parent,
                              str(folder / "candidate"), option["epochs"], option["learning_rate"], f"search-{key}",
                              option.get("batch_size"))
    if training["parent_checkpoint_sha256"] != parent_sha:
        raise RuntimeError("训练报告父摘要不匹配")
    measured = baseline.evaluate(config, training["checkpoint"], config["data"]["validation"])
    measured["training_seconds"] = training["training_seconds"]
    report = {"kind": "local-public-search-real-pytrio-not-platform-score", "task": task, "candidate_key": key,
              "action": option, "parent_sha256": parent_sha, "before": before, "candidate": measured,
              "gate": gates.compare(config, before, measured), "parent_unchanged": state.checkpoint_sha256(parent) == parent_sha,
              "training_configuration": training["configuration"],
              "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for base in (ROOT / "tasks" / TASK_DIRS[task] / "baselines", ROOT / "harness")
                                for p in sorted(base.glob("*.py"))},
              "dataset_sha256": {k: hashlib.sha256(Path(v).read_bytes()).hexdigest() for k, v in config["data"].items()}}
    if not report["parent_unchanged"]:
        raise RuntimeError("父检查点被修改")
    report["decision"] = "eligible_candidate_not_final_selection" if report["gate"]["accepted"] else "rejected_candidate"
    report["guidance"] = guidance
    report["guidance_scope"] = "shared_round_design_receipt_not_an_additional_model_call"
    selected_metric = measured["metrics"][config["gates"]["metric"]]
    if publish_cloud:
        try:
            report["swanlab"] = publish(report, folder)
        except Exception as error:
            report["swanlab"] = {"error_type": type(error).__name__, "upload_confirmed": False}
    save(folder / "report.json", report)
    return report, training["checkpoint"], selected_metric


def load_parents(path):
    parents = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(parents, dict) or set(parents) != set(TASK_DIRS):
        raise ValueError("起始检查点清单必须恰好包含 A/B/C")
    for task, item in parents.items():
        if not Path(item["checkpoint"]).is_file() or state.checkpoint_sha256(item["checkpoint"]) != item["sha256"]:
            raise ValueError(f"{task} 起始检查点不存在或摘要不匹配")
    return parents


ALLOWED_BATCH = {64, 128, 256, 512, 1024}
FLAG_RULES = {
    "A": {"--sampling": ("uniform", "balanced"), "--input-noise": (float, 0, 0.1),
          "--pair-head": None, "--ethylene-head": None, "--within-sensor-head": None,
          "--head-only": None},
    "B": {"--hidden": (int, 1, 128), "--log1p": None,
          "--weight-decay": (float, 0, 0.1), "--asym": (float, 1, 10)},
    "C": {"--condition-normalize": ("none", "kmeans6"), "--condition-clusters": (int, 2, 32),
          "--condition-columns": ("settings", "prefix3"), "--parent-blend-alpha": (float, 0.001, 1)},
}


def validate_extra(task, extra):
    if not isinstance(extra, list) or any(not isinstance(arg, str) for arg in extra):
        raise ValueError("extra_train_args 必须是字符串列表")
    rules = {**FLAG_RULES[task], "--batch-size": (int, 64, 1024)}
    tokens, seen = iter(extra), set()
    for flag in tokens:
        if flag not in rules or flag in seen:
            raise ValueError(f"{task} 参数未允许或重复：{flag}")
        seen.add(flag)
        rule = rules[flag]
        if rule is None:
            continue
        value = next(tokens, None)
        if value is None:
            raise ValueError(f"{flag} 缺少参数值")
        if rule[0] in (int, float):
            try:
                number = rule[0](value)
            except ValueError:
                raise ValueError(f"{flag} 参数类型错误") from None
            if not math.isfinite(number) or not rule[1] <= number <= rule[2]:
                raise ValueError(f"{flag} 参数超出范围")
            if flag == "--batch-size" and number not in ALLOWED_BATCH:
                raise ValueError("batch_size 不在允许集合")
        elif value not in rule:
            raise ValueError(f"{flag} 参数不在允许集合")
    return seen


def load_pool(path):
    """外部候选池同样必须封闭：只允许已知开关和有限范围。"""
    pool = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(pool, dict) or set(pool) != set(TASK_DIRS):
        raise ValueError("候选池必须恰好包含 A/B/C")
    for task, options in pool.items():
        if not isinstance(options, dict) or not options:
            raise ValueError(f"{task} 候选池为空")
        for key, option in options.items():
            epochs, rate = option.get("epochs"), option.get("learning_rate")
            extra = option.get("extra_train_args", [])
            flags = validate_extra(task, extra)
            head_only = "--head-only" in flags
            heads = [flag for flag in ("--ethylene-head", "--within-sensor-head") if flag in flags]
            if head_only and (len(heads) != 1 or "--pair-head" in flags or epochs != 0):
                raise ValueError("head-only 必须仅拟合一个新头且 MLP epochs=0")
            if len(heads) == 2:
                raise ValueError("每轮只能请求一个新头")
            if type(epochs) is not int or not (0 if head_only else 1) <= epochs <= 300:
                raise ValueError(f"{key} epochs 超出范围")
            if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not 0 < rate <= 0.01:
                raise ValueError(f"{key} learning_rate 超出范围")
            batch = option.get("batch_size")
            if batch is not None and (type(batch) is not int or batch not in ALLOWED_BATCH):
                raise ValueError(f"{key} batch_size 不在允许集合")
            if batch is not None and "--batch-size" in flags:
                raise ValueError("batch_size 不能重复声明")
    return pool


def load_replay(path, task):
    """复用上一轮模型已选配置，避免重复调用。"""
    picks = {}
    for file in sorted(Path(path).glob(f"{task}/round-*-design.json")):
        data = json.loads(file.read_text(encoding="utf-8"))
        round_number = int(file.name.split("-")[1])
        picks[round_number] = data["picks"]
    return picks


def run_task(task, output, rounds, publish_cloud, parent_override=None, replay=None, pool=None):
    task_dir = output / task
    task_dir.mkdir(parents=True)
    config = load_config(ROOT / "configs" / f"harness-{task.lower()}.member.json")
    config["python"] = sys.executable
    config["_model_call_log"] = str(task_dir / "model-calls.jsonl")
    parent = parent_override["checkpoint"] if parent_override else config["baseline_checkpoint"]
    parent_sha = state.checkpoint_sha256(parent)
    before = baseline.evaluate(config, parent, config["data"]["validation"])
    metric = config["gates"]["metric"]
    pair_head_ok = False
    if "--pair-head" in config["extra_train_args"]:
        classes = json.loads((Path(config["package_root"]) / "baselines/configs/A.json").read_text())["classes"]
        data = read_jsonl(config["data"]["train"], "classification", classes)
        ok, reason = actions.pair_head_allowed(config, before, data, classes)
        config["extra_train_args"] = [x for x in config["extra_train_args"] if x != "--pair-head"]
        pair_head_ok = bool(ok)
        (task_dir / "pair-head-guard.json").write_text(json.dumps({"enabled": ok, "reason": reason}, ensure_ascii=False), encoding="utf-8")
    shortlist = build_shortlist(task, pair_head_ok) if not pool else pool[task]
    if pool and (task != "A" or not pair_head_ok):
        for option in shortlist.values():
            option["extra_train_args"] = [arg for arg in option["extra_train_args"] if arg != "--pair-head"]
    tried, history = set(), []
    best = {"key": "parent", "checkpoint": parent, "sha256": parent_sha, "metric": before["metrics"][metric]}
    eligible = {"parent": {**best, "metrics": before["metrics"], "groups": before["groups"]}}
    for iteration in range(1, rounds + 1):
        available = {key: value for key, value in shortlist.items() if key not in tried}
        if not available:
            break
        if replay is not None:
            picks = pick_candidates(replay.get(iteration, []), list(available))
            reason, receipt = "replay of saved model picks", {"replay": True}
        else:
            picks, reason, receipt = ask(config, {
                "stage": "design", "task": task, "round": iteration, "max_training_runs": PICKS_PER_ROUND,
                "parent_metric": {metric: before["metrics"][metric]}, "parent_metrics": before["metrics"],
                "parent_groups": before["groups"], "gate": config["gates"], "candidate_pool": available,
                "already_trained": history, "rounds_left": rounds - iteration + 1,
                "note": "训练与评估均为本机真实计算；不允许修改门禁或指标定义。",
            }, PICK_SCHEMA, "picks", list(available), config["_model_call_log"], 1024)
            picks = pick_candidates(picks, available)
        save(task_dir / f"round-{iteration:02d}-design.json",
             {"picks": picks, "reason": reason, "receipt": receipt, "pool": list(available)})
        if not picks:
            history.append({"round": iteration, "picks": [], "reason": reason})
            break
        round_rows = []
        for index, key in enumerate(picks, start=1):
            tried.add(key)
            folder = task_dir / f"round-{iteration:02d}" / f"c{index}-{key}"
            try:
                report, checkpoint, value = run_candidate(task, config, shortlist[key], key, parent, parent_sha,
                                                          before, folder, publish_cloud,
                                                          {"reason": reason, "receipt": receipt,
                                                           "design_record": f"round-{iteration:02d}-design.json"})
                row = {"key": key, "action": shortlist[key], "metric": value,
                       "gate": report["gate"]["accepted"], "reasons": report["gate"]["reasons"],
                       "training_seconds": report["candidate"]["training_seconds"],
                       "swanlab": report.get("swanlab"),
                       "checkpoint": str(checkpoint), "sha256": state.checkpoint_sha256(checkpoint)}
                if report["gate"]["accepted"]:
                    eligible[key] = {"key": key, "checkpoint": str(checkpoint),
                                     "sha256": state.checkpoint_sha256(checkpoint), "metric": value,
                                     "metrics": report["candidate"]["metrics"], "groups": report["candidate"]["groups"],
                                     "gate": report["gate"], "swanlab": report.get("swanlab")}
                    better = (value > best["metric"]) if config["gates"]["direction"] == "higher" else (value < best["metric"])
                    if best["key"] == "parent" or better:
                        best = {"key": key, "checkpoint": str(checkpoint),
                                "sha256": state.checkpoint_sha256(checkpoint), "metric": value}
            except Exception as error:
                row = {"key": key, "error_type": type(error).__name__, "error": str(error)[:800]}
            round_rows.append(row)
            save(task_dir / "summary.json", {"parent": before["metrics"], "best": best, "rounds": history + [{"round": iteration, "picks": picks, "results": round_rows}]})
            print(json.dumps({"task": task, "round": iteration, "candidate": row}, ensure_ascii=False), flush=True)
        history.append({"round": iteration, "picks": picks, "reason": reason, "results": round_rows})
        if best["key"] != "parent":
            break
    selection = None
    if replay is None:
        selected, reason, receipt = ask(config, {
            "stage": "select", "task": task, "eligible": eligible,
            "instruction": "仅能选原父或门禁已通过的候选。RMSE改善不代表安全风险改善；"
                           "比较 NASA 和正误差尾部，明显放大风险时优先较保守的合格候选或父。"
                           "公开验证已参与选择，不能声称是独立泛化证明。",
        }, SELECT_SCHEMA, "selected", list(eligible), config["_model_call_log"], 1024)
        if not isinstance(selected, str) or selected not in eligible:
            raise ValueError("最终选择不在门禁允许列表内")
        best = eligible[selected]
        selection = {"selected": selected, "reason": reason, "receipt": receipt}
        save(task_dir / "final-selection.json", selection)
    save(task_dir / "result.json", {"task": task, "parent": before["metrics"], "best": best,
                                    "rounds": history, "metric": metric, "selection": selection})
    return {"task": task, "before": before["metrics"], "best": best, "rounds": history, "selection": selection}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="产生真实 PyTRiO 费用")
    parser.add_argument("--publish-swanlab", action="store_true", help="每个真实候选发布一条公开记录")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--parents", help="起始检查点清单；省略则用官方初始检查点")
    parser.add_argument("--replay", help="复用该目录中模型已选的配置，不新增模型调用")
    parser.add_argument("--pool", help="覆盖候选集：JSON，键为任务，值为 候选键->配置")
    parser.add_argument("--tasks", default="".join(TASK_DIRS))
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if not args.execute:
        parser.error("真实调用需显式 --execute")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    parents = load_parents(args.parents) if args.parents else None
    if parents:
        save(output / "parents.json", parents)
    selected_tasks = [task for task in TASK_DIRS if task in args.tasks]
    if not selected_tasks:
        parser.error("--tasks 为空")
    pool = load_pool(args.pool) if args.pool else None
    summary = []
    for task in selected_tasks:
        try:
            summary.append(run_task(task, output, args.rounds, args.publish_swanlab,
                                    parents[task] if parents else None,
                                    load_replay(args.replay, task) if args.replay else None, pool))
        except Exception as error:
            summary.append({"task": task, "error_type": type(error).__name__, "error": str(error)[:400]})
        save(output / "summary.json", summary)
    return int(any("error_type" in item for item in summary))


if __name__ == "__main__":
    raise SystemExit(main())
