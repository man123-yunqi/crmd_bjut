#!/usr/bin/env python3
"""离线验收并导出已构建的试运行候选；不上传、不调用真实模型或赛事接口。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "vendor/contest-harness-sdk-1.0.2"


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")


def audit_archive(archive):
    """只读扫描镜像应用层：不解包、不执行归档代码，不输出匹配到的秘密正文。"""
    live = {}
    with tarfile.open(archive) as outer:
        manifests = json.load(outer.extractfile("manifest.json"))
        if len(manifests) != 1:
            raise RuntimeError("归档必须只含本次候选镜像")
        for layer in manifests[0]["Layers"]:
            with tarfile.open(fileobj=outer.extractfile(layer), mode="r|*") as content:
                for member in content:
                    name = member.name.removeprefix("./").lstrip("/")
                    if not name.startswith(("app/", "opt/contest-harness-sdk/")):
                        continue
                    path = Path(name)
                    if path.name.startswith(".wh."):
                        live.pop(str(path.with_name(path.name[4:])), None)
                        continue
                    if member.issym() or member.islnk():
                        raise RuntimeError(f"应用目录有未审查链接：{name}")
                    if member.isfile():
                        if member.size > 4 * 1024 * 1024:
                            raise RuntimeError(f"应用文件过大，需人工审查：{name}")
                        live[name] = content.extractfile(member).read()
    banned = []
    credential_files = []
    mismatches = []
    source = {}
    generated = []
    secrets = re.compile(rb"(?:trio_[A-Za-z0-9_-]{24,}|sk-[A-Za-z0-9_-]{24,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----)")
    for name, raw in live.items():
        parts = Path(name).parts
        base = parts[-1]
        if (base in {".env", ".netrc", "local_llm.py", "test_live.py", "integration_live.py", "optimize_search.py"}
                or base.startswith(".env.") or base.endswith((".npz", ".jsonl", ".pem", ".key", ".tar"))
                or any(x in parts for x in ("runs", "swanlog", "workdir", "竞赛训练包"))):
            banned.append(name)
        if secrets.search(raw):
            credential_files.append(name)
        # pip 构建会重写 SOURCES 等元数据，开发机同名 egg-info 也不是原始 SDK 源码。
        if ".egg-info/" in name:
            generated.append(name)
            continue
        if name == "app/harness.py":
            original = SDK / "template/harness.py"
        elif name == "app/CONTAINER.md":
            original = ROOT / "docs/container-contract.md"
        elif name in {"app/run.sh", "app/predict.sh"}:
            action = "train" if name.endswith("run.sh") else "predict"
            expected = f'#!/bin/sh\nexec /app/docker/entrypoint.sh {action} "$@"\n'.encode()
            if raw != expected:
                mismatches.append(name)
            generated.append(name)
            continue
        elif name.startswith("app/"):
            original = ROOT / name[4:]
        else:
            original = SDK / name.removeprefix("opt/contest-harness-sdk/")
        if original.is_file():
            if hashlib.sha256(raw).hexdigest() != digest(original):
                mismatches.append(name)
            source[original.relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
        else:
            # SDK 安装生成的元数据不是工作区源文件。
            if ".egg-info/" not in name:
                mismatches.append(name)
            generated.append(name)
    if banned or credential_files or mismatches:
        raise RuntimeError(json.dumps({"forbidden_files": banned,
            "credential_pattern_files": credential_files, "source_mismatches": mismatches}, ensure_ascii=False))
    return {"application_files_inspected": len(live), "source_files_verified": len(source),
            "source_manifest": source, "generated_files": generated,
            "forbidden_matches": banned, "credential_pattern_matches": credential_files,
            "scope": "仅镜像应用/SDK目录；常见凭据模式静态扫描不构成任意格式秘密的全面证明"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True, type=Path, help="E 盘交付目录；默认必须全新")
    parser.add_argument("--resume-audit", action="store_true", help="仅恢复全部运行测试已通过、停在归档审计的候选")
    args = parser.parse_args()
    output = args.output.resolve()
    previous = None
    if args.resume_audit:
        previous = json.loads((output / "build-info.json").read_text(encoding="utf-8"))
        required = {"project-unit", "official-offline", "container-check", "describe",
                    "predict-empty", "train-no-start", "full-A", "full-B", "full-C", "docker-save"}
        completed = previous.get("steps", [])
        if (previous.get("status") != "failed_not_for_submission"
                or previous.get("image") != args.image
                or len(completed) != len(required)
                or {x["step"] for x in completed} != required
                or not all(x["passed"] and Path(x["log"]).is_file() for x in completed)
                or not (output / "harness-sdk-v3rc.tar").is_file()):
            raise ValueError("不满足仅恢复归档审计的条件；请使用全新目录完整验收")
        evidence = Path(previous["evidence"])
        recovery = output / "audit-first-failure.json"
        if recovery.exists():
            recovery = output / f"audit-retry-failure-{time.time_ns()}.json"
        with recovery.open("x", encoding="utf-8") as stream:
            json.dump(previous, stream, ensure_ascii=False, indent=2)
    else:
        output.mkdir(parents=True, exist_ok=False)
        evidence = Path(tempfile.mkdtemp(prefix="trial-candidate-", dir=ROOT / ".tmp-tests"))
    runtime = evidence / "runtime"
    for name in ("home", "tmp", "cache", "config"):
        (runtime / name).mkdir(parents=True, exist_ok=args.resume_audit)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("PYTRIO_", "SWANLAB_", "CONTEST_", "SDK_TEST_"))}
    env.update(PYTHONDONTWRITEBYTECODE="1", BASELINE_CPU_THREADS="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               TMPDIR=str(runtime / "tmp"), TMP=str(runtime / "tmp"), TEMP=str(runtime / "tmp"),
               XDG_CACHE_HOME=str(runtime / "cache"), XDG_CONFIG_HOME=str(runtime / "config"))
    # 保留 Docker 的既有只读客户端配置；不读取凭据文件、不执行登录。
    steps = list(previous["steps"]) if previous else []

    def run(name, argv, timeout=600, expected=0, stdin=None):
        started = time.monotonic()
        with (evidence / f"{name}.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(argv, cwd=ROOT, env=env, input=stdin, text=True,
                                    stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=False)
        passed = result.returncode == expected if expected is not None else result.returncode != 0
        item = {"step": name, "passed": passed, "returncode": result.returncode,
                "seconds": round(time.monotonic() - started, 3), "log": str(evidence / f"{name}.log")}
        steps.append(item)
        print(json.dumps(item, ensure_ascii=False), flush=True)
        if not passed:
            raise RuntimeError(f"{name} 失败；见 {item['log']}")

    report = {"kind": "local-trial-candidate-not-platform-passed", "image": args.image,
              "generated_at": datetime.now(timezone.utc).isoformat(), "status": "running",
              "evidence": str(evidence), "platform_tested": False, "real_model_calls": 0,
              "platform_runs": 0, "swanlab_uploads": 0}
    if previous:
        report["initial_validation_at"] = previous.get("initial_validation_at", previous["generated_at"])
        report["audit_recovery_record"] = recovery.name
    try:
        if not args.resume_audit:
            python = sys.executable
            run("project-unit", [python, "-B", "-m", "unittest", "discover", "-s", "tests", "-v"])
            run("official-offline", [python, "-B", "scripts/test_sdk_offline.py"])
            common = ["docker", "run", "--rm", "-i", "--network", "none", "--read-only",
                      "--cpus", "4", "--memory", "8g", "--user", "65534:65534",
                      "--tmpfs", "/tmp:rw,nosuid,nodev,noexec,mode=1777",
                      "--tmpfs", "/workspace:rw,nosuid,nodev,mode=1777"]
            run("container-check", [*common, args.image, "check"], stdin="")
            run("describe", [*common, args.image, "describe"], stdin="")
            run("predict-empty", [*common, args.image, "predict"], stdin="")
            run("train-no-start", [*common, args.image, "train"], expected=None, stdin="")
            for task in "ABC":
                run(f"full-{task}", [python, "-B", "scripts/sdk_smoke.py", "--task", task,
                    "--rounds", "3", "--full-data", "--image", args.image,
                    "--output", str(evidence / task)], timeout=1200)
        inspection = subprocess.check_output(["docker", "image", "inspect", args.image], env=env, text=True)
        image = json.loads(inspection)[0]
        if image["Os"] != "linux" or image["Architecture"] != "amd64":
            raise RuntimeError("镜像架构不是 linux/amd64")
        archive = output / "harness-sdk-v3rc.tar"
        if not args.resume_audit:
            run("docker-save", ["docker", "save", "-o", str(archive), args.image])
        with tarfile.open(archive) as content:
            manifest = json.load(content.extractfile("manifest.json"))
            if len(manifest) != 1:
                raise RuntimeError("归档必须只含本次候选镜像")
            config = content.extractfile(manifest[0]["Config"]).read()
            config_digest = "sha256:" + hashlib.sha256(config).hexdigest()
            identities = {config_digest}
            if "index.json" in content.getnames():
                index = json.load(content.extractfile("index.json"))
                for descriptor in index["manifests"]:
                    algorithm, value = descriptor["digest"].split(":", 1)
                    if algorithm != "sha256" or not re.fullmatch(r"[0-9a-f]{64}", value):
                        raise RuntimeError("归档 OCI 摘要格式无效")
                    blob = content.extractfile(f"blobs/sha256/{value}").read()
                    if hashlib.sha256(blob).hexdigest() != value:
                        raise RuntimeError("归档 OCI 索引摘要不匹配")
                    identities.add(descriptor["digest"])
            if (image["Id"] not in identities
                    or json.loads(config)["rootfs"]["diff_ids"] != image["RootFS"]["Layers"]):
                raise RuntimeError("现有归档与镜像标签的 ID 或层摘要不一致")
        audit = audit_archive(archive)
        save(output / "source-manifest.json", audit.pop("source_manifest"))
        run("docker-load", ["docker", "load", "-i", str(archive)])
        loaded = json.loads(subprocess.check_output(["docker", "image", "inspect", args.image], env=env, text=True))[0]
        if loaded["Id"] != image["Id"]:
            raise RuntimeError("重新导入后的镜像 ID 不一致")
        # 只报告实际运行的离线结果，不把本地回执称为真实平台回执。
        results = {task: json.loads((evidence / task / "report.json").read_text()) for task in "ABC"}
        if any(x.get("container_image") != args.image or x.get("rounds") != 3
               or not x.get("full_data") or x.get("real_model_calls") != 0
               or len(x.get("records", [])) != 3 for x in results.values()):
            raise RuntimeError("三任务报告与本次完整离线容器验收不一致")
        test_summary = {}
        for name in ("project-unit", "official-offline", "container-check"):
            text = (evidence / f"{name}.log").read_text(encoding="utf-8")
            count = re.search(r"Ran (\d+) tests", text)
            outcome = re.search(r"^OK(?: \(skipped=(\d+)\))?$", text, re.MULTILINE)
            if count is None or outcome is None:
                raise RuntimeError(f"无法从原始日志确认测试通过：{name}")
            total, skipped = int(count[1]), int(outcome[1] or 0)
            test_summary[name] = {"total": total, "passed": total - skipped, "skipped": skipped}
        save(output / "local-validation.json", results)
        report.update(status="local_validation_passed_platform_unverified", test_summary=test_summary, image_id=image["Id"],
            os=image["Os"], architecture=image["Architecture"], image_size_bytes=image["Size"],
            archive={"path": archive.name, "bytes": archive.stat().st_size, "sha256": digest(archive),
                     "config_digest": config_digest},
            container_constraints={"network": "none", "read_only": True, "user": "65534:65534",
                "cpus": 4, "memory": "8g", "blas_threads": 1, "tmp": "writable/noexec"},
            audit=audit, mock_model_calls=sum(x["mock_model_calls"] for x in results.values()),
            steps=steps, platform_blocker="上次真实试运行unknown/report=null，缺少管理员日志；本地通过不保证平台通过")
        (output / "SHA256SUMS.txt").write_text(f"{digest(archive)}  {archive.name}\n", encoding="utf-8")
    except Exception as exc:
        report.update(status="failed_not_for_submission", error=f"{type(exc).__name__}: {exc}", steps=steps)
        save(output / "build-info.json", report)
        raise
    save(output / "build-info.json", report)
    print(json.dumps({"status": report["status"], "output": str(output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
