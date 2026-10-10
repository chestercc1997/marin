#!/usr/bin/env python3
"""Build a checksum-gated deployment archive without credentials or run outputs."""
import argparse
import hashlib
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def public_header(info):
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mtime = 0
    info.pax_headers = {}
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "dist/marin1.tar.gz")
    args = parser.parse_args()
    files = set()
    for directory in ("configs", "jobs", "marin1", "tests", "tools", "evaluation", "docs", "paper_tools", "plots"):
        files.update(p for p in (ROOT / directory).rglob("*") if p.is_file()
                     and not p.is_relative_to(ROOT / "docs/log") and not p.is_symlink() and "__pycache__" not in p.parts and p.suffix not in (".pyc", ".log"))
    files.update(ROOT / name for name in ("README.md", "ARCHITECTURE.md", "Dockerfile", "pyproject.toml",
                                         "requirements-convert.txt", "requirements-eval.txt", "start.sh", "train_start.sh", "16gpu.sh", "vertikv16gpu.sh",
                                         ".gitignore", ".dockerignore", "AGENTS.md", "PUBLIC_RELEASE_CHECK.json"))
    files = {p for p in files if p.is_file()}
    manifest = ROOT / "MANIFEST.sha256"
    manifest.write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT)}\n"
                                for p in sorted(files)))
    output = args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(output, "w:gz") as archive:
        for path in sorted(files | {manifest}):
            archive.add(path, arcname=path.relative_to(ROOT), filter=public_header)
    output.with_suffix(output.suffix + ".sha256").write_text(
        f"{hashlib.sha256(output.read_bytes()).hexdigest()}  {output.name}\n")
    print(f"Packaged {len(files)} public files into {output.name}")


if __name__ == "__main__":
    main()
