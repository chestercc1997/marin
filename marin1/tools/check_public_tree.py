#!/usr/bin/env python3
"""Check upload files for private locations, addresses, credentials and symlinks."""
from __future__ import annotations
import argparse
import ipaddress
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_DIRS = {".git", "__pycache__", ".pytest_cache", ".venv", "dist", "build"}
PATTERNS = {
    "private_absolute_path": re.compile(r"[/](?:home|mnt|root|Users)[/]"),
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "provider_credential": re.compile(r"\b(?:AKIA[A-Z0-9]{16}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
    "credential_value": re.compile(r'''(?i)(?:api[_-]?(?:key|token)|access[_-]?token|secret[_-]?key|password)\s*[=:]\s*["']([^"'\s]{12,})["']'''),
    "url_password": re.compile(r"[a-z]+://[^/\s:@]+:[^/\s@]+@"),
}

def findings(path, text):
    result = []
    for name, pattern in PATTERNS.items():
        for match in pattern.finditer(text):
            result.append(dict(file=str(path), line=text.count("\n", 0, match.start()) + 1, category=name))
    for match in re.finditer(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", text):
        try:
            address = ipaddress.ip_address(match.group())
        except ValueError:
            continue
        octets = address.packed
        if (octets[0] == 10 or octets[0] == 172 and 16 <= octets[1] <= 31
                or octets[0] == 192 and octets[1] == 168):
            result.append(dict(file=str(path), line=text.count("\n", 0, match.start()) + 1, category="private_ipv4"))
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    issues, count = [], 0
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if PRIVATE_DIRS.intersection(rel.parts):
            continue
        if path.is_symlink():
            issues.append(dict(file=str(rel), category="symlink"))
            continue
        if not path.is_file():
            continue
        count += 1
        if rel.parts[0] in {"logs", "artifacts", "deployments", "private", "runs", "data"} or path.suffix in {".pem", ".key", ".log"} or path.name.startswith(".env"):
            issues.append(dict(file=str(rel), category="private_runtime_file"))
            continue
        if path.suffix == ".pdf":
            output = subprocess.run(["pdftotext", str(path), "-"], check=True, capture_output=True, text=True).stdout
            issues.extend(findings(rel, output))
        elif path.suffix != ".png":
            issues.extend(findings(rel, path.read_text(errors="replace")))
    result = dict(files_checked=count, findings=issues, passed=not issues)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 1 if issues else 0

if __name__ == "__main__":
    raise SystemExit(main())
