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
2. **原因诊断**：优先调用 PyTRiO 千问模型（默认 Qwen3.8-27B，关闭思考），
   返回受 schema 校验的结构化诊断；调用失败或返回非法 JSON 时自动回退规则诊断。
3. **实验优化**：动作从白名单选择——保持、继续训练、降低学习率、增加轮数、回滚。
   模型层与策略层解耦，LLM 不能直接执行文件操作或绕过门禁。
4. **效果评估**：比较主指标、最差分组指标和训练资源消耗。
5. **上线或回滚**：满足门禁则提升为当前模型，否则保留原模型；
   性能下滑超过阈值且存在上一检查点时强制回滚。

## 3. 实验证据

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

## 1. 环境

- Linux / WSL2 Ubuntu 22.04
- Python 3.12
- NumPy 1.26.4
- SwanLab 0.10.5
- 4 核 CPU、8 GB 内存、无 GPU、无外网（评测环境）

## 2. 安装

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## 3. 初始化与运行

```bash
python -m harness.cli init --config configs/harness-a.example.json
python -m harness.cli run  --config configs/harness-a.example.json --batch <批次目录>
python -m harness.cli status --config configs/harness-a.example.json
```

B/C 使用对应配置；批次目录需包含 train.jsonl 与 validation.jsonl。

## 4. 输入输出协议

- 分类：`{{"outputs": [{{"label": str, "score": float}}, ...]}}`
- 回归：`{{"outputs": {{"value": float}}}}`

## 5. 失败处理

- LLM 不可用：自动回退规则诊断，闭环继续。
- 训练失败：记录 error，当前模型保持不变。
- 指标不达标：拒绝候选，保留原检查点。
- 性能严重下滑：存在上一检查点时强制回滚。

## 6. 复现

- 代码版本：见压缩包内 Git 提交说明或提交哈希
- 数据版本：竞赛训练包公开数据，SHA256 见训练产物 training.json
- 模型调用：PyTRiO OpenAI 兼容接口，模型 ID 由环境变量注入
"""


def _swanlab_doc() -> str:
    return """# SwanLab 记录链接

| 任务 | 实验名 | 链接 | 公开检查 |
| --- | --- | --- | --- |
| A |  |  | [ ] |
| B |  |  | [ ] |
| C |  |  | [ ] |

要求：每条链接在未登录状态可访问，至少覆盖三次迭代。
"""


def _compliance_doc() -> str:
    return """# 合规声明

- [ ] 只调用 PyTRiO 提供的千问 3.8-27B / 3.5-4B，不使用其他模型
- [ ] 不使用 Embedding 模型
- [ ] 不访问 PyTRiO 之外的任何外部 API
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
    if dest.exists():
        shutil.rmtree(dest)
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

    archive = shutil.make_archive(str(DIST / name), "zip", root_dir=DIST, base_dir=name)
    size_mb = Path(archive).stat().st_size / (1024 * 1024)
    count = sum(1 for _ in dest.rglob("*"))
    print(f"  folder: {dest.relative_to(ROOT)}")
    print(f"  zip:    {Path(archive).relative_to(ROOT)} ({size_mb:.2f} MB, {count} items)")
    return Path(archive)


def main() -> int:
    defaults = _team_defaults()
    parser = argparse.ArgumentParser(description="Integration helper")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check")
    sub.add_parser("evidence")
    for name in ("package", "all"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--team", default=defaults.get("team_name", "队伍名称"))
        cmd.add_argument("--captain", default=defaults.get("captain", "队长姓名"))
    args = parser.parse_args()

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
