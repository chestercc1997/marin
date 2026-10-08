#!/usr/bin/env bash
set -euo pipefail
plot_code_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python3 "$plot_code_dir/plot_scaling.py" --max-size 520m
python3 "$plot_code_dir/plot_scaling.py" --max-size 1.2b
python3 "$plot_code_dir/plot_downstream.py"
