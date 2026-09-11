#!/usr/bin/env python3
"""Safe workspace navigation and analysis entrypoint; never launches training."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / 'envs/marin-v100-jax052/bin/python'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('check', help='Inventory local source and check syntax, without running training.')
    scaling = commands.add_parser('scaling', help='Rebuild the scaling report figures, budgets and sampler audit.')
    scaling.add_argument('--install', action='store_true', help='Also back up and update the 520M figures.')
    commands.add_parser('verify', help='Verify the scaling artifacts and formulas without regenerating them.')
    args = parser.parse_args()
    if args.command == 'check':
        command = [sys.executable, str(ROOT / 'training/maintenance/inventory.py')]
    else:
        if not PYTHON.is_file():
            parser.error(f'Pinned analysis environment is missing: {PYTHON}')
        audit = ROOT / 'training/analysis/vertikv_scaling_audit'
        command = [str(PYTHON), str(audit / ('verify_scaling.py' if args.command == 'verify' else 'rebuild_scaling.py'))]
        if args.command == 'scaling' and args.install:
            command.append('--install')
    subprocess.run(command, check=True, cwd=ROOT)


if __name__ == '__main__':
    main()
