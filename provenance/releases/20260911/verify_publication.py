#!/usr/bin/env python3
"""Verify the published snapshot without the training environment or GPUs."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess


def main():
    root = Path(__file__).resolve().parents[3]
    manifest = json.loads(Path(__file__).with_name('publication_manifest.json').read_text())
    counts = {'files': 0, 'json': 0, 'python': 0, 'shell': 0}
    for name, item in manifest['files'].items():
        path = root / name
        if not path.resolve().is_relative_to(root) or path.is_symlink():
            raise ValueError(f'Invalid publication path: {name}')
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != item['published_sha256']:
            raise ValueError(f'Published hash mismatch: {name}')
        if len(data) != item['bytes']:
            raise ValueError(f'Published size mismatch: {name}')
        counts['files'] += 1
        if path.suffix == '.json':
            json.loads(data)
            counts['json'] += 1
        elif path.suffix == '.py':
            compile(ast.parse(data, filename=name), name, 'exec')
            counts['python'] += 1
        elif path.suffix == '.sh':
            subprocess.run(['bash', '-n', str(path)], check=True, capture_output=True)
            counts['shell'] += 1
    print(json.dumps({'state': 'PASS', **counts,
                      'scope': 'Published file hashes and syntax; no training or environment imports.'}, indent=2))


if __name__ == '__main__':
    main()
