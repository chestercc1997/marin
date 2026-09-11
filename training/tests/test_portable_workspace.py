"""Relocation checks for repository defaults and archived evidence resolution."""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]


class PortableWorkspaceTests(unittest.TestCase):
    def test_defaults_resolve_from_relocated_module_not_caller_directory(self):
        with tempfile.TemporaryDirectory(prefix='marin relocation ') as directory:
            target = Path(directory) / 'checkout with spaces'
            target.mkdir()
            shutil.copy2(ROOT / 'marin_paths.py', target)
            env = {k: v for k, v in os.environ.items() if not k.startswith('MARIN_')}
            script = (
                'import sys; sys.path.insert(0, sys.argv[1]); import marin_paths as p; '
                'print(p.repo_path("training")); print(p.checkpoint_path("model"))'
            )
            output = subprocess.check_output([sys.executable, '-c', script, str(target)],
                                             cwd=directory, env=env, text=True).splitlines()
            self.assertEqual(output, [str(target / 'training'), str(target / 'checkpoints/model')])

    def test_shell_defaults_support_spaces_and_an_unrelated_working_directory(self):
        with tempfile.TemporaryDirectory(prefix='marin shell ') as directory:
            target = Path(directory) / 'checkout with spaces'
            folder = target / 'training/tools'
            folder.mkdir(parents=True)
            shutil.copy2(ROOT / 'training/tools/workspace_paths.sh', folder)
            env = {k: v for k, v in os.environ.items() if not k.startswith('MARIN_')}
            output = subprocess.check_output(
                ['bash', '-c', 'source "$1"; printf "%s\\n" "$MARIN_ROOT" "$MARIN_CHECKPOINT_ROOT"',
                 'test', str(folder / 'workspace_paths.sh')], cwd=directory, env=env, text=True).splitlines()
            self.assertEqual(output, [str(target), str(target / 'checkpoints')])

    def test_checked_in_deployment_paths_are_relative(self):
        for name in ('V100_32GPU_CLUSTER.json', 'V100_32GPU_CLUSTER.example.json'):
            config = json.loads((ROOT / 'training/configs' / name).read_text())
            paths = [*config['storage'].values(), config['environment']['runtime_tree_manifest']]
            for path in paths:
                self.assertFalse(Path(path).is_absolute(), (name, path))


if __name__ == '__main__':
    unittest.main()
