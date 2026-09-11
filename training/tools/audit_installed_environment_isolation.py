#!/usr/bin/env python3
"""Audit the installed Marin environment for external/local-path contamination."""

from __future__ import annotations

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import repo_path

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any


SOURCE_COMMIT = "97cfef3590679c41908f5b9432d853b0228aac8c"
BOOTSTRAP_UV_WHEEL = "provenance/packages/uv-0.12.3-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
BOOTSTRAP_UV_WHEEL_SHA256 = "1482d1462b1aecd18ee33627363fe1c63d6a194f12d40d37efc446d9e0d800a1"
PROHIBITED_TEXT = (
    "ABC-LLM_data",
    "olmo_ddp",
    "marin-legacy-quarantine",
    "dolma17",
    "pes2o",
    "recipe_port",
)


def read_status(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            key, separator, value = line.partition("\t")
            if separator:
                result[key] = value
    return result


def read_json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.is_file() else None


def pid_alive(path: Path) -> bool:
    try:
        os.kill(int(path.read_text().strip()), 0)
        return True
    except (FileNotFoundError, ValueError, OSError):
        return False


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(repo_path()))
    parser.add_argument(
        "--output",
        default="./provenance/env/INSTALLED_ENVIRONMENT_ISOLATION.json",
    )
    args = parser.parse_args()
    root = Path(args.root).resolve()
    output = Path(args.output).resolve()
    environment = root / "envs/marin-97cfef-cuda12"
    source = root / f"code/marin-{SOURCE_COMMIT}"
    runtime_source = Path(str(source) + "-runtime")
    bootstrap_uv_wheel = root / BOOTSTRAP_UV_WHEEL
    bootstrap_uv_wheel_sha256 = sha256(bootstrap_uv_wheel)
    status_path = root / "provenance/env_status/marin-97cfef-cuda12.status.tsv"
    status = read_status(status_path)
    lock_audit = read_json(root / "provenance/env/ENVIRONMENT_LOCK_ISOLATION.json") or {}
    install_alive = pid_alive(root / "provenance/env_status/marin-97cfef-cuda12.pid")
    watcher_alive = pid_alive(
        root / "provenance/env_status/marin-97cfef-cuda12.watcher.pid"
    )

    base = {
        "checked_at_utc": dt.datetime.now(dt.timezone.utc)
        .replace(microsecond=0)
        .isoformat(),
        "environment": str(environment),
        "source_commit": SOURCE_COMMIT,
        "source_root": str(source),
        "runtime_source_root": str(runtime_source),
        "bootstrap_uv_wheel": str(bootstrap_uv_wheel),
        "bootstrap_uv_wheel_sha256": bootstrap_uv_wheel_sha256,
        "environment_status": status,
        "install_process_alive": install_alive,
        "watcher_process_alive": watcher_alive,
        "lock_audit_state": lock_audit.get("state"),
        "model_evaluation_run": False,
        "training_run": False,
        "tokenization_run": False,
    }

    if status.get("state") == "WAITING_FOR_INSTALL":
        failures = []
        if not install_alive or not watcher_alive:
            failures.append("environment reports WAITING but installer or watcher is not alive")
        report = {
            **base,
            "state": "WAITING_FOR_INSTALL" if not failures else "ERROR",
            "scan_performed": False,
            "failures": failures,
        }
        atomic_json(output, report)
        print(json.dumps({"state": report["state"], "failures": failures}, indent=2))
        return 0 if not failures else 2

    failures: list[str] = []
    if status.get("state") != "READY":
        failures.append(f"environment status is not READY: {status.get('state')}")
    if lock_audit.get("state") != "READY_LOCK_ISOLATED" or lock_audit.get("failures"):
        failures.append("environment lock-source audit is not READY_LOCK_ISOLATED")
    if bootstrap_uv_wheel_sha256 != BOOTSTRAP_UV_WHEEL_SHA256:
        failures.append("isolated bootstrap uv wheel hash mismatch")
    if not environment.is_dir() or not (environment / "bin/python").is_file():
        failures.append("installed environment or Python executable is missing")

    provenance_files: list[Path] = []
    site_package_roots: list[Path] = []
    if environment.is_dir():
        pyvenv = environment / "pyvenv.cfg"
        if pyvenv.is_file():
            provenance_files.append(pyvenv)
        site_package_roots = sorted(environment.glob("lib/python*/site-packages"))
        for site_packages in site_package_roots:
            provenance_files.extend(site_packages.glob("*.pth"))
            provenance_files.extend(site_packages.glob("*.egg-link"))
            provenance_files.extend(site_packages.glob("*.dist-info/direct_url.json"))
    provenance_files = sorted(set(provenance_files))

    prohibited_references: list[dict[str, str]] = []
    direct_urls: list[dict[str, Any]] = []
    absolute_pth_entries: list[dict[str, str]] = []
    allowed_local_roots = (environment, source, runtime_source, bootstrap_uv_wheel)
    for path in provenance_files:
        try:
            text = path.read_text(errors="replace")
        except OSError as error:
            failures.append(f"cannot read environment provenance file {path}: {error}")
            continue
        for prohibited in PROHIBITED_TEXT:
            if prohibited.lower() in text.lower():
                prohibited_references.append(
                    {
                        "path": str(path.relative_to(environment)),
                        "reference": prohibited,
                    }
                )
        if path.name == "direct_url.json":
            try:
                value = json.loads(text)
            except json.JSONDecodeError as error:
                failures.append(f"invalid direct_url.json {path}: {error}")
                continue
            url = value.get("url")
            entry = {
                "path": str(path.relative_to(environment)),
                "url": url,
                "editable": value.get("dir_info", {}).get("editable"),
            }
            direct_urls.append(entry)
            if isinstance(url, str) and url.startswith("file://"):
                local = Path(url.removeprefix("file://")).resolve()
                if not any(local == allowed or allowed in local.parents for allowed in allowed_local_roots):
                    failures.append(f"prohibited local direct_url source: {url}")
        if path.suffix in {".pth", ".egg-link"}:
            for line in text.splitlines():
                line = line.strip()
                if not line or line.startswith(("#", "import ")):
                    continue
                candidate = Path(line)
                if candidate.is_absolute():
                    resolved = candidate.resolve()
                    absolute_pth_entries.append(
                        {
                            "path": str(path.relative_to(environment)),
                            "entry": line,
                            "resolved": str(resolved),
                        }
                    )
                    if not any(
                        resolved == allowed or allowed in resolved.parents
                        for allowed in allowed_local_roots
                    ):
                        failures.append(f"prohibited absolute .pth/.egg-link entry: {line}")

    if prohibited_references:
        failures.append("installed environment provenance contains prohibited legacy references")

    sys_path: list[str] = []
    sys_path_probe_exit_code: int | None = None
    sys_path_probe_stderr = ""
    if (environment / "bin/python").is_file():
        probe_environment = {
            "PATH": f"{environment / 'bin'}:/usr/bin:/bin",
            "HOME": str(root),
            "PYTHONNOUSERSITE": "1",
        }
        probe = subprocess.run(
            [
                str(environment / "bin/python"),
                "-c",
                "import json,sys; print(json.dumps(sys.path))",
            ],
            text=True,
            capture_output=True,
            env=probe_environment,
            check=False,
        )
        sys_path_probe_exit_code = probe.returncode
        sys_path_probe_stderr = probe.stderr[-4000:]
        if probe.returncode == 0:
            try:
                sys_path = json.loads(probe.stdout)
            except json.JSONDecodeError:
                failures.append("installed environment sys.path probe emitted invalid JSON")
        else:
            failures.append("installed environment sys.path probe failed")
    prohibited_sys_path = [
        entry
        for entry in sys_path
        if any(prohibited.lower() in entry.lower() for prohibited in PROHIBITED_TEXT)
    ]
    if prohibited_sys_path:
        failures.append("installed environment sys.path contains prohibited legacy paths")

    report = {
        **base,
        "state": "READY_INSTALLED_ENVIRONMENT_ISOLATED" if not failures else "ERROR",
        "scan_performed": True,
        "provenance_file_count": len(provenance_files),
        "provenance_scan_scope": [str(path) for path in site_package_roots],
        "provenance_files": [str(path.relative_to(environment)) for path in provenance_files],
        "direct_urls": direct_urls,
        "absolute_pth_entries": absolute_pth_entries,
        "prohibited_references": prohibited_references,
        "sys_path_probe_exit_code": sys_path_probe_exit_code,
        "sys_path_probe_stderr": sys_path_probe_stderr,
        "sys_path": sys_path,
        "prohibited_sys_path": prohibited_sys_path,
        "failures": failures,
    }
    atomic_json(output, report)
    print(
        json.dumps(
            {
                "state": report["state"],
                "provenance_file_count": len(provenance_files),
                "direct_url_count": len(direct_urls),
                "prohibited_reference_count": len(prohibited_references),
                "failures": failures,
            },
            indent=2,
        )
    )
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
