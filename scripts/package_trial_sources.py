#!/usr/bin/env python3
"""将已验收镜像对应源码冻结为 ZIP；不打包数据、权重或开发机配置。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="已通过 verify_trial_candidate 的交付目录")
    args = parser.parse_args()
    directory = args.directory.resolve()
    info = json.loads((directory / "build-info.json").read_text(encoding="utf-8"))
    if info.get("status") != "local_validation_passed_platform_unverified":
        raise ValueError("仅可为已通过本地验收的候选冻结源码")
    manifest = json.loads((directory / "source-manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest.items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("源码清单路径不安全")
        path = ROOT / relative
        if not path.is_file() or path.is_symlink() or sha256(path) != expected:
            raise ValueError(f"镜像源文件已变化，不得把新工作区冒充已验证源码：{name}")
    extras = ["Dockerfile", ".dockerignore", ".gitattributes", "scripts/build_image.sh",
              "scripts/verify_trial_candidate.py", "scripts/package_trial_sources.py",
              "scripts/test_sdk_offline.py", "docs/sdk-integration.md", "docs/sdk-validation.md",
              "vendor/contest-harness-sdk-1.0.2/example/contest_submission.py",
              "docs/requirements-alignment-20261117.md",
              "vendor/contest-harness-sdk-1.0.2/tests/__init__.py",
              "vendor/contest-harness-sdk-1.0.2/tests/support.py",
              "vendor/contest-harness-sdk-1.0.2/tests/test_sdk.py",
              "vendor/contest-harness-sdk-1.0.2/tests/test_contract_regressions.py",
              "vendor/contest-harness-sdk-1.0.2/tests/test_transport_regressions.py"]
    files = dict(manifest)
    for name in extras:
        path = ROOT / name
        if path.is_file():
            files[name] = sha256(path)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True).strip())
    provenance = {"kind": "working-tree-release-source-not-a-new-git-commit",
                  "generated_at": datetime.now(timezone.utc).isoformat(),
                  "git_base_commit": commit, "working_tree_dirty": dirty,
                  "image_id": info["image_id"], "files": files,
                  "scope": "镜像应用/SDK匹配源码与显式列出的构建/验收说明，不包含数据/权重/开发凭据"}
    source = directory / "submission-source.zip"
    # 不覆盖旧冻结文件；目录内有旧产物时由调用方换全新交付目录。
    with zipfile.ZipFile(source, "x", compression=zipfile.ZIP_DEFLATED, strict_timestamps=False) as archive:
        for name in sorted(files):
            archive.write(ROOT / name, name)
        archive.writestr("RELEASE-SOURCE.json", json.dumps(provenance, ensure_ascii=False, indent=2))
    with zipfile.ZipFile(source) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("源码 ZIP CRC 校验失败")
        for name, expected in files.items():
            if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                raise RuntimeError("源码 ZIP 内容摘要不一致")
    # 补充文件自身的摘要：交付包与镜像应用源码分开，不声称镜像含开发验收工具。
    record = {"kind": "trial-candidate-delivery", "platform_tested": False,
              "image_id": info["image_id"], "source_provenance": provenance,
              "files": {p.name: {"bytes": p.stat().st_size, "sha256": sha256(p)}
                        for p in sorted(directory.iterdir()) if p.is_file()
                        and p.name not in {"delivery-manifest.json", "SHA256SUMS.txt"}}}
    (directory / "delivery-manifest.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    sums = "".join(f"{value['sha256']}  {name}\n" for name, value in record["files"].items())
    (directory / "SHA256SUMS.txt").write_text(sums, encoding="utf-8")
    print(json.dumps({"source": str(source), "source_sha256": sha256(source),
                      "files": len(files), "dirty_snapshot": dirty}, ensure_ascii=False))


if __name__ == "__main__":
    main()
