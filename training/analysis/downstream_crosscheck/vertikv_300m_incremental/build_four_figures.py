#!/usr/bin/env python3
"""Entry point for the reusable four-figure builder kept beside this result."""

from pathlib import Path
import runpy


SOURCE = Path(__file__).resolve().parents[1] / "vertikv_130m_incremental/build_four_figures.py"
runpy.run_path(str(SOURCE), run_name="__main__")
