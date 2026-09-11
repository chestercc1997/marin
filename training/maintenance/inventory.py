#!/usr/bin/env python3
"""Classify first-party code and run non-executing syntax checks; delete nothing."""

import sys as _path_sys
from pathlib import Path as _RepoPath
_path_sys.path.insert(0, str(_RepoPath(__file__).resolve().parents[2]))
from marin_paths import repo_path, checkpoint_path, supplementary_path
import ast
import csv
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent


def category(path):
    parts = path.relative_to(ROOT).parts
    name = path.name
    if parts[0] == 'vertikv_marin':
        return '01_model_and_optimizer'
    if 'maintenance' in parts or path.name in ('workspace.py', 'marin_paths.py'):
        return '02_workspace_maintenance'
    if 'tests' in parts or name.startswith('test_'):
        return '03_tests'
    if 'analysis' in parts:
        return '04_analysis_current' if 'vertikv_scaling_audit' in parts else '05_analysis_historical'
    if any(x in name for x in ('download', 'tokeniz', 'subset', 'snapshot_view', 'data_gate', 'raw_input')):
        return '06_data_preparation'
    if any(x in name for x in ('downstream', 'paloma', 'evaluation', 'eval_', 'aggregate', 'finalize', 'marin_core')):
        return '07_evaluation_and_reporting'
    if any(x in name for x in ('train', 'baseline_stage', 'vertikv_stage', 'vertikv_ours', 'sequence_vertikv', 'bootstrap_vertikv')):
        return '08_training_entrypoints_preserve_paths'
    if name.startswith(('audit_', 'verify_', 'render_')):
        return '09_provenance_and_acceptance'
    return '10_infrastructure_and_legacy_adapters'


def main():
    candidates = [ROOT / 'workspace.py', ROOT / 'marin_paths.py']
    for directory in ('vertikv_marin', 'training/tools', 'training/tests', 'training/analysis', 'training/maintenance'):
        candidates.extend((ROOT / directory).rglob('*'))
    paths = sorted({p for p in candidates if p.is_file() and p.suffix in ('.py', '.sh')
                    and 'public_sources' not in p.parts and '__pycache__' not in p.parts})
    rows = []
    duplicates = defaultdict(list)
    failures = []
    for path in paths:
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        duplicates[digest].append(str(path.relative_to(ROOT)))
        state = 'PASS'
        error = ''
        try:
            if path.suffix == '.py':
                tree = ast.parse(data, filename=str(path))
                compile(tree, str(path), 'exec')  # Compile only; no module code executes.
            else:
                result = subprocess.run(['bash', '-n', str(path)], capture_output=True, text=True, timeout=10)
                if result.returncode:
                    raise ValueError(result.stderr.strip())
        except (SyntaxError, ValueError, subprocess.TimeoutExpired) as exc:
            state, error = 'FAIL', str(exc)
            failures.append({'path':str(path.relative_to(ROOT)), 'error':error})
        rows.append({'path':str(path.relative_to(ROOT)), 'category':category(path),
                     'syntax':state, 'bytes':len(data), 'sha256':digest})
    protected = {}
    for directory in sorted((ROOT / 'code').iterdir()):
        if directory.is_dir():
            protected[directory.name] = {
                'policy':'upstream/runtime snapshot: classified, not edited or imported',
                'python_files':sum(1 for _ in directory.rglob('*.py')),
                'shell_files':sum(1 for _ in directory.rglob('*.sh'))}
    groups = {sha:names for sha,names in duplicates.items() if len(names)>1}
    report = {'checked_at_utc':datetime.now(timezone.utc).isoformat(),
              'state':'FAIL' if failures else 'PASS', 'local_source_files':len(rows),
              'category_counts':dict(sorted(Counter(row['category'] for row in rows).items())),
              'syntax_failures':failures, 'exact_duplicate_groups':groups,
              'protected_snapshots':protected,
              'not_scanned':['envs/ third-party environment', 'tools/uv* toolchains', 'training/logs/',
                             'data/ payloads', 'compilation-cache/', 'checkpoint storage'],
              'deletions':[], 'moves':[]}
    with (OUT / 'code_inventory.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    (OUT / 'maintenance_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    lines=['# 本地代码分类索引', '', '由 `python3 workspace.py check` 自动生成。分类不代表授权直接运行；训练入口仍需遵守既有合同与 gate。', '']
    for group in sorted(set(row['category'] for row in rows)):
        lines += [f'## {group}', '']
        for row in rows:
            if row['category']==group:
                lines.append(f"- [{row['path']}]({Path('../..') / row['path']}) — syntax {row['syntax']}")
        lines.append('')
    lines += ['## 保护的官方快照', '', '以下目录保留原位置与内容；依赖环境和数据不作为可清理的业务代码。', '']
    for name, info in protected.items():
        lines.append(f"- `code/{name}`：{info['python_files']} Python / {info['shell_files']} shell 文件。")
    (OUT / 'CODE_INDEX.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps(report,indent=2))
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
