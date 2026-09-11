"""Locate all CPU analysis inputs inside a relocated repository checkout."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from marin_paths import (REPO_ROOT, artifact_id, artifact_path, levanter_source,
                         repo_path, supplementary_path)
