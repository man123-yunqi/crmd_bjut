#!/usr/bin/env python3
"""Integration helper for the 智训引擎 submission.

Commands:
    python scripts/integrate.py check
    python scripts/integrate.py evidence
    python scripts/integrate.py package --team 从容面队 --captain yunqi
    python scripts/integrate.py all --team 从容面队 --captain yunqi

``check``     compile, unit tests, config validation, adapter interface check
``evidence``  export decisions and validation JSON from workdir/* to evidence/
``package``   build dist/智训引擎—队伍—队长/ and a zip ready to email
``all``       check -> evidence -> package

No network access is required.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from harness.config import load_config  # noqa: E402

EVIDENCE = ROOT / "evidence"
DIST = ROOT / "dist"
TEAM_FILE = ROOT / "configs" / "team.json"

TASKS = [
    {"task": "A", "name": "a-gas", "example": "configs/harness-a.example.json", "member": "configs/harness-a.member.json"},
    {"task": "B", "name": "b-bearing", "example": "configs/harness-b.example.json", "member": "configs/harness-b.member.json"},
    {"task": "C", "name": "c-engine", "example": "configs/harness-c.example.json", "member": "configs/harness-c.member.json"},
]

SOURCE_ITEMS = [
    "harness",
    "tasks",
    "configs",
    "scripts",
    "tests",
    "docs",
    "vendor",
    "docker",
    "Dockerfile",
    ".dockerignore",
    "contest_submission.py",
    "README.md",
    "requirements.txt",
    ".gitignore",
    ".gitattributes",
]

SKIP_NAMES = {
    "__pycache__",
    ".venv",
    "workdir",
    "dist",
    "evidence",
    "swanlog",
    ".git",
    ".tmp-tests",
    ".browser-profile",
    "竞赛训练包",
    "比赛讲解",
    "报名承诺书",
    ".env",
    ".pytest_cache",
    ".ruff_cache",
}

# Debug / browser-automation helpers are not part of the submission source.
PACKAGE_SKIP_FILES = {
    "page_dump.py",
    "pytrio_dump.py",
    "pytrio_bench.py",
    "pytrio_replay.py",
    "pytrio_ping.py",
    "rules_inspect.py",
    "launch_edge_debug.ps1",
    "install_wsl2.ps1",
    "launch_wsl_install.ps1",
    "install_docker_desktop.ps1",
    "launch_docker_install.ps1",
    "open_docker_installer.cmd",
    "open_wsl_installer.cmd",
    "build_summary_docx.py",
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def _ignore(directory: str, names: list[str]) -> list[str]:
    skipped = []
    for name in names:
        if (
            name in SKIP_NAMES
            or name in PACKAGE_SKIP_FILES
            or name.endswith(".pyc")
            or name.endswith(".npz")
            or name.endswith(".vhdx")
            or name.endswith(".egg-info")
            or name == "build"
        ):
            skipped.append(name)
    return skipped


# --------------------------------------------------------------------------
# check
# --------------------------------------------------------------------------
def _run(cmd: list[str]) -> tuple[bool, str]:
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    output = (proc.stdout + proc.stderr).strip()
    return proc.returncode == 0, output


def _check_compile() -> list[str]:
    failures = []
    ok, output = _run([sys.executable, "-m", "compileall", "-q", "harness", "tasks", "scripts", "tests"])
    if not ok:
        failures.append(f"compile failed:\n{output[-800:]}")
    return failures


def _check_tests() -> list[str]:
    ok, output = _run([sys.executable, "-m", "unittest", "discover", "-s", "tests"])
    tail = "\n".join(output.splitlines()[-6:])
    if not ok:
        return [f"unit tests failed:\n{tail}"]
    print(f"  tests: OK ({tail.splitlines()[-1] if tail else 'passed'})")
    return []


def _check_configs() -> list[str]:
    failures = []
    for path in sorted((ROOT / "configs").glob("harness-*.json")):
        try:
            config = load_config(path)
            root = Path(config["package_root"])
            if not root.is_dir():
                failures.append(f"{path.name}: package_root missing: {root}")
            elif path.name.endswith(".member.json") and not (root / "baselines").is_dir():
                print(f"  config {path.name}: warning, {root.name}/baselines not copied yet")
            else:
                print(f"  config {path.name}: OK")
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{path.name}: {type(exc).__name__}: {exc}")
    return failures


def _check_adapters() -> list[str]:
    failures = []
    for item in TASKS:
        path = ROOT / "tasks" / item["name"] / "adapter.py"
        if not path.is_file():
            failures.append(f"missing adapter: {path}")
            continue
        try:
            spec = importlib.util.spec_from_file_location(f"adapter_{item['name'].replace('-', '_')}", path)
            module = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(module)
            for function in ("train", "predict", "evaluate", "rollback"):
                if not callable(getattr(module, function, None)):
                    failures.append(f"{path.name}: missing {function}()")
            print(f"  adapter {item['name']}: OK")
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{path.name}: {type(exc).__name__}: {exc}")
    return failures


def _check_adapters_runtime() -> list[str]:
    failures = []
    for item in TASKS:
        if not (ROOT / "tasks" / item["name"] / "baselines").is_dir():
            print(f"  adapter {item['name']}: baselines not copied, runtime check skipped")
            continue
        ok, output = _run([sys.executable, "scripts/check_adapter.py", item["name"]])
        if not ok:
            failures.append(f"adapter {item['name']} runtime failed:\n{output[-800:]}")
        else:
            first = output.splitlines()[0] if output else "OK"
            print(f"  adapter {item['name']}: {first}")
    return failures


def check() -> bool:
    print("== check ==")
    failures: list[str] = []
    for step in (_check_compile, _check_configs, _check_adapters, _check_adapters_runtime, _check_tests):
        failures.extend(step())
    if failures:
        print("\nFAILED:")
        for failure in failures:
            print(f"  - {failure}")
        return False
    print("\nresult: OK")
    return True


# --------------------------------------------------------------------------
# evidence
# --------------------------------------------------------------------------
def _pick_workdir(item: dict[str, Any]) -> tuple[dict[str, Any] | None, Path | None]:
    for key in ("member", "example"):
        path = ROOT / item[key]
        if not path.is_file():
            continue
        try:
            config = load_config(path)
        except Exception:  # noqa: BLE001
            continue
        state_file = Path(config["workdir"]) / "state.json"
        if state_file.is_file():
            return config, state_file
    return None, None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def evidence() -> bool:
    print("== evidence ==")
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"generated_at": now(), "tasks": {}}
    files: list[Path] = []

    for item in TASKS:
        config, state_file = _pick_workdir(item)
        if config is None or state_file is None:
            print(f"  {item['task']}: no harness state, skipped")
            summary["tasks"][item["task"]] = {"status": "missing"}
            continue
        state = json.loads(state_file.read_text(encoding="utf-8"))
        decisions = _read_jsonl(Path(config["workdir"]) / "decisions.jsonl")
        active = state.get("active", {})
        gates = config["gates"]
        validation = {
            "format": "aiplus.validation.v1",
            "task": state.get("task"),
            "profile": state.get("profile"),
            "metric": gates.get("metric"),
            "direction": gates.get("direction"),
            "metrics": active.get("metrics"),
            "groups": active.get("groups"),
            "checkpoint": active.get("checkpoint"),
            "checkpoint_sha256": active.get("checkpoint_sha256"),
            "cycle": state.get("cycle"),
            "generated_at": now(),
        }
        target = EVIDENCE / f"validation-{item['task'].lower()}.json"
        target.write_text(json.dumps(validation, ensure_ascii=False, indent=2), encoding="utf-8")
        files.append(target)

        decision_path = EVIDENCE / f"decisions-{item['task'].lower()}.json"
        decision_path.write_text(
            json.dumps(decisions[-30:], ensure_ascii=False, indent=2), encoding="utf-8"
        )
        files.append(decision_path)

        summary["tasks"][item["task"]] = {
            "status": "ok",
            "cycle": state.get("cycle"),
            "metrics": active.get("metrics"),
            "decisions": len(decisions),
            "last": [
                {
                    "cycle": record.get("cycle"),
                    "action": record.get("action", {}).get("name"),
                    "decision": record.get("decision"),
                    "worsening": record.get("performance_worsening"),
                    "drift": record.get("drift", {}).get("drifted"),
                    "cause": (record.get("diagnosis") or {}).get("cause"),
                    "hypothesis": record.get("hypothesis"),
                }
                for record in decisions[-5:]
            ],
            "workdir": config["workdir"],
        }
        print(f"  {item['task']}: {len(decisions)} decisions, cycle {state.get('cycle')}")

    summary_path = EVIDENCE / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    files.append(summary_path)

    lines = ["# Harness 证据摘要", "", f"生成时间：{now()}", "", "| 任务 | 当前指标 | 决策数 | 最近决策 |", "| --- | --- | --- | --- |"]
    for task, info in summary["tasks"].items():
        if info.get("status") != "ok":
            lines.append(f"| {task} | 缺失 | 0 | — |")
            continue
        recent = ", ".join(
            f"c{item['cycle']}:{item['decision']}" for item in info["last"]
        ) or "—"
        lines.append(f"| {task} | {json.dumps(info['metrics'], ensure_ascii=False)} | {info['decisions']} | {recent} |")
    summary_md = EVIDENCE / "summary.md"
    summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    files.append(summary_md)

    manifest = {
        "generated_at": now(),
        "files": {path.name: sha256_file(path) for path in files},
    }
    (EVIDENCE / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"  written to {EVIDENCE.relative_to(ROOT)}")
    return any(info.get("status") == "ok" for info in summary["tasks"].values())


# --------------------------------------------------------------------------
# package
# --------------------------------------------------------------------------
def _team_defaults() -> dict[str, Any]:
    if TEAM_FILE.is_file():
        return json.loads(TEAM_FILE.read_text(encoding="utf-8"))
    return {"team_name": "队伍名称", "captain": "队长姓名"}


HYPOTHESES = {
    "retrain": "继续训练应提升主指标，且最差分组不退化",
    "retrain_lower_lr": "降低学习率应更稳定地提升主指标",
    "retrain_more_epochs": "增加训练轮数应提升主指标",
    "rollback": "回滚应恢复上一检查点的稳定性与最差分组",
    "keep": "当前模型无需更新，保持现有性能",
}


def _method_doc(team: str, captain: str, summary: dict[str, Any]) -> str:
    rows = []
    decision_rows = []
    for task, info in summary.get("tasks", {}).items():
        if info.get("status") == "ok":
            rows.append(f"| {task} | {json.dumps(info['metrics'], ensure_ascii=False)} | {info['decisions']} |")
            for item in info.get("last", []):
                hypothesis = (
                    item.get("hypothesis")
                    or HYPOTHESES.get(item.get("action"))
                    or item.get("cause")
                    or "由漂移与门禁结果决定"
                )
                decision_rows.append(
                    f"| {task} | {item.get('cycle')} | {item.get('action')} | "
                    f"{item.get('decision')} | {hypothesis} |"
                )
        else:
            rows.append(f"| {task} | 待补充 | 0 |")
    table = "\n".join(rows)
    decision_table = "\n".join(decision_rows) or "| — | — | — | — | 待补充 |"
    return f"""# 智训引擎 · 方法说明

队伍：{team}　队长：{captain}

## 1. 方案定位

本方案交付的是一套无人干预的模型自进化 Harness，而不是单一模型。
Harness 接收批次数据，完成漂移检测、原因诊断、实验优化、效果评估、
上线或回滚，并把每一步写入可复查的记录。

## 2. 五步闭环

1. **漂移检测**：对输入特征计算 PSI 与近似 KS，对分类任务计算标签分布 TV
   距离，对回归任务计算目标分布偏移。全部为 NumPy 实现，不依赖外部模型。
2. **原因诊断**：正式运行通过官方 SDK 的宿主 RPC 调用指定千问模型，
   记录真实回执；模型文本无法解析可规则降级，但 RPC/回执失败不能伪造完成。
3. **实验优化**：动作从白名单选择——保持、继续训练、降低学习率、增加轮数、回滚。
   模型层与策略层解耦，LLM 不能直接执行文件操作或绕过门禁。
4. **效果评估**：比较主指标、最差分组指标和训练资源消耗。
5. **上线或回滚**：新候选同时通过本地安全门禁与宿主公开指标门禁后，
   由真实模型回复在允许列表中选择；否则保留父模型。回滚只恢复平台允许的历史产物，
   在当前公开验证集核验，不拿不同阶段指标直接比较。

正式协议为 `contest.harness.workspace.v2`，SDK 1.0.2；本地离线宿主测试不等于真实平台通过。

## 3. 实验证据（原公开包本地实验，非平台成绩）

| 任务 | 当前指标 | 决策记录数 |
| --- | --- | --- |
{table}

每条决策记录包含：读取的历史、检测到的漂移、选择的动作、候选模型结果、
门禁结论以及接受/拒绝/回滚依据。

### 3.0 三次以上“读历史—提假设—做实验—做决策”记录

| 任务 | cycle | 动作 | 决策 | 假设 / 原因 |
| --- | --- | --- | --- | --- |
{decision_table}

### 3.1 结果解读与不确定性

- **A**：公开验证 Macro-F1 0.7140 → 0.9281（pair-head），Harness 候选
  0.9188–0.9239。同批次五折验证中 pair-head 未改变任何一折，公开增益
  可能依赖特定漂移方向；报告同时给出区间，不把 0.9281 当成隐藏测试预期。
- **B**：RMSE 681.16 → 648.03 → 608.66（两轮，hidden=96 + log1p），
  选择不加 asym 以优先 RMSE；单 seed，存在选择偏差。
- **C**：RMSE 52.8686 → 51.3905 ± 0.5981（3 seeds），单次最好 51.0736。
  种子标准差约为提升幅度的 40%，报告使用均值 ± 标准差。
- 隐藏测试与私有评测包表现未知，本地公开验证结果不作为正式成绩。

## 4. 资源与合规

- 评测环境：Linux、4 核 CPU、8 GB 内存、无 GPU、无外网。
- 只调用 PyTRiO 提供的千问 3.8-27B / 3.5-4B，不使用 Embedding 或其他外部 API。
- 模型权重、训练数据、API Key 不进入镜像。
- SwanLab 记录公开，链接见附件。

## 5. 局限与改进

- 分类任务中少数类仍是主要短板，后续可加入类别重加权与校准。
- 回归任务的高 RUL 区间误差偏大，后续可加入分区间损失与滚动窗口特征。
- 当前本地模拟批次不能替代平台隐藏测试，最终以平台评测为准。
"""


def _run_doc(team: str) -> str:
    return f"""# 运行说明

队伍：{team}

## 1. 环境和安装

Python 3.12、NumPy 1.26.4、官方 contest_harness 1.0.2；开发实验使用 SwanLab 0.10.5。
在源码根目录安装 `requirements.txt`。评测容器为 Linux、4 核 8 GB、无 GPU、无外网。

## 2. 正式平台入口

```text
python3 /app/harness.py describe
python3 /app/harness.py train
python3 /app/harness.py predict
```

训练由平台通过 stdin 发送 start 帧，使用冻结合同提供的数据路径和父产物。
公开数据默认位于 `/data`，父模型位于 `/previous`，原生状态位于只读 `/state`；
写入仅发生在 `/workspace`。候选、状态和最终选择通过 SDK 提交，不是写文件后自行退出。

模型调用使用 `rnd.model()` 的宿主网关，Key 只填平台密钥栏；每轮必须引用真实回执。
预测从 stdin 读取 task/inputs，在读取下一行前输出并刷新，使用 `/model` 中选中产物自己的代码与检查点。

## 3. 本地复现

```bash
python -m unittest discover -s tests -v
python scripts/test_sdk_offline.py
python scripts/sdk_smoke.py --task A --rounds 2
python scripts/sdk_smoke.py --task A --rounds 2 --full-data --image aiplus-harness:sdk-v2
```

B/C 替换任务代号。真实训练测试需要另行取得公开训练包，不包含在材料包里。
离线宿主的模型回执为明确标记的替身，不消耗额度，也不产生平台成绩。
完整说明见源码 `docs/sdk-integration.md`。

## 4. 失败处理

- RPC/模型回执失败：明确失败，不伪造完成。
- 有有效模型回执但文本不合法：可规则降级，最终选择保守保留父模型。
- 本地训练超时或失败：记录错误，在宿主正常时保留父模型。
- 本地或宿主门禁未通过：拒绝候选。
- 宿主公开指标字段无法识别：保守保留父模型并记录原因，不能以本地指标冒充平台分数。
- 回滚只选择本轮允许恢复的历史产物，并在当前公开验证集上核验。

## 5. 验证边界

历史实验指标与 SDK 离线测试都不是隐藏测试或正式平台成绩。
新镜像尚需队长确认上传、新建版本并进行真实平台试运行。
"""


def _swanlab_doc() -> str:
    return """# SwanLab 记录链接

| 任务 | 实验名 | 链接 | 公开检查 |
| --- | --- | --- | --- |
| A | 公开基线与改进实验 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/vlfechku | 待提交前复核 |
| B | RUL 续训实验 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/j8hslv35 | 待提交前复核 |
| C | RUL 与种子方差实验 | https://swanlab.cn/@crmd_bjut/industrial-self-evolution/runs/uzrlhxse | 待提交前复核 |

要求：每条链接在未登录状态可访问，至少覆盖三次迭代。
"""


def _compliance_doc() -> str:
    return """# 合规声明

- [ ] 正式容器只通过官方 SDK 的宿主 RPC 调用赛事允许的模型，使用真实回执
- [ ] 不使用 Embedding 模型
- [ ] 正式容器不直连外部模型 API，真实端点和密钥由宿主持有
- [ ] 镜像中不包含模型权重、训练数据、API Key
- [ ] 只使用公开训练/验证数据，不使用隐藏测试标签
- [ ] 开源组件、预训练模型、第三方素材逐项说明
- [ ] SwanLab 记录已设为公开
"""


def package(team: str, captain: str) -> Path:
    print("== package ==")
    if not (EVIDENCE / "summary.json").is_file():
        print("  evidence/ missing, running evidence export first")
        evidence()
    summary = json.loads((EVIDENCE / "summary.json").read_text(encoding="utf-8"))

    name = f"智训引擎—{team}—{captain}"
    dest = DIST / name
    if dest.exists() or (DIST / (name + ".zip")).exists():
        raise FileExistsError(f"不覆盖已有材料包：{dest}；请用 --output-dir 指定新目录")
    folders = {
        "method": dest / "01_方法说明",
        "validation": dest / "02_验证JSON",
        "run": dest / "03_运行说明",
        "source": dest / "04_源代码",
        "attach": dest / "05_附件",
    }
    for folder in folders.values():
        folder.mkdir(parents=True, exist_ok=True)

    (folders["method"] / "方法说明.md").write_text(_method_doc(team, captain, summary), encoding="utf-8")
    (folders["run"] / "运行说明.md").write_text(_run_doc(team), encoding="utf-8")
    (folders["attach"] / "SwanLab链接.md").write_text(_swanlab_doc(), encoding="utf-8")
    (folders["attach"] / "合规声明.md").write_text(_compliance_doc(), encoding="utf-8")
    report = ROOT / "docs" / "technical-report.md"
    if report.is_file():
        shutil.copy2(report, folders["attach"] / "技术报告草稿.md")
    compliance = ROOT / "docs" / "open-source-compliance.md"
    if compliance.is_file():
        shutil.copy2(compliance, folders["attach"] / "开源合规说明.md")

    for task in ("a", "b", "c"):
        source = EVIDENCE / f"validation-{task}.json"
        if source.is_file():
            shutil.copy2(source, folders["validation"] / source.name)
        else:
            (folders["validation"] / f"validation-{task}.json").write_text(
                json.dumps({"status": "missing"}, ensure_ascii=False, indent=2), encoding="utf-8"
            )
    if (EVIDENCE / "summary.md").is_file():
        shutil.copy2(EVIDENCE / "summary.md", folders["attach"] / "Harness证据摘要.md")
    if (EVIDENCE / "decisions-a.json").is_file():
        shutil.copy2(EVIDENCE / "decisions-a.json", folders["attach"] / "decisions-a.json")
    if (EVIDENCE / "decisions-b.json").is_file():
        shutil.copy2(EVIDENCE / "decisions-b.json", folders["attach"] / "decisions-b.json")
    if (EVIDENCE / "decisions-c.json").is_file():
        shutil.copy2(EVIDENCE / "decisions-c.json", folders["attach"] / "decisions-c.json")

    for item in SOURCE_ITEMS:
        source = ROOT / item
        if not source.exists():
            continue
        target = folders["source"] / item
        if source.is_dir():
            shutil.copytree(source, target, ignore=_ignore)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

    # 为包含未提交修改的交付保留逐文件摘要，不把旧 HEAD 冒充新版本。
    source_root = folders["source"]
    version = {"generated_at": now(), "kind": "working-tree-source-snapshot",
               "git_base_commit": None, "working_tree_dirty": None,
               "files": {p.relative_to(source_root).as_posix(): sha256_file(p)
                         for p in sorted(source_root.rglob("*")) if p.is_file()}}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True)
    if commit.returncode == 0:
        version["git_base_commit"] = commit.stdout.strip()
    if status.returncode == 0:
        version["working_tree_dirty"] = bool(status.stdout.strip())
    (folders["attach"] / "源码版本清单.json").write_text(
        json.dumps(version, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    sdk_validation = ROOT / "docs" / "sdk-validation.md"
    if sdk_validation.is_file():
        shutil.copy2(sdk_validation, folders["attach"] / "SDK离线验收说明.md")
    archive = DIST / (name + ".zip")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, strict_timestamps=False) as output:
        for path in sorted(dest.rglob("*")):
            if path.is_file():
                output.write(path, path.relative_to(DIST).as_posix())
    size_mb = archive.stat().st_size / (1024 * 1024)
    count = sum(1 for _ in dest.rglob("*"))
    print(f"  folder: {dest.relative_to(ROOT)}")
    print(f"  zip:    {Path(archive).relative_to(ROOT)} ({size_mb:.2f} MB, {count} items)")
    return Path(archive)


def main() -> int:
    global DIST
    defaults = _team_defaults()
    parser = argparse.ArgumentParser(description="Integration helper")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    sub.add_parser("evidence")
    for name in ("package", "all"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--team", default=defaults.get("team_name", "队伍名称"))
        cmd.add_argument("--captain", default=defaults.get("captain", "队长姓名"))
        cmd.add_argument("--output-dir", type=Path, default=DIST,
                         help="材料输出目录；已存在的同名包不会被覆盖")
    args = parser.parse_args()
    if hasattr(args, "output_dir"):
        DIST = args.output_dir.resolve()
        DIST.mkdir(parents=True, exist_ok=True)

    if args.command == "check":
        return 0 if check() else 1
    if args.command == "evidence":
        return 0 if evidence() else 1
    if args.command == "all":
        if not check():
            print("\ncheck failed; fix the issues and rerun. Use package separately to override.")
            return 1
        evidence()
        package(args.team, args.captain)
        return 0
    package(args.team, args.captain)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
