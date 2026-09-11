#!/usr/bin/env python3
"""Read one configured cluster field for shell entrypoints; no network I/O."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from marin_paths import cluster_value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('alias')
    parser.add_argument('field', nargs='?', default='private_ip')
    args = parser.parse_args()
    print(cluster_value(args.alias, args.field))


if __name__ == '__main__':
    main()
