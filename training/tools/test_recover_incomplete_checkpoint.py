#!/usr/bin/env python3

import json
import tempfile
import unittest
from pathlib import Path

from recover_incomplete_checkpoint import recover


class RecoverIncompleteCheckpointTests(unittest.TestCase):
    def _checkpoint(self, root: Path, step: int, *, is_temporary: bool = False) -> Path:
        path = root / f"step-{step}"
        path.mkdir()
        (path / "metadata.json").write_text(
            json.dumps(
                {
                    "step": step,
                    "timestamp": "2026-08-30T00:00:00+00:00",
                    "is_temporary": is_temporary,
                }
            )
        )
        return path

    def test_moves_only_incomplete_checkpoint_and_preserves_complete(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "full"
            root.mkdir()
            complete = self._checkpoint(root, 3123)
            incomplete = root / "step-3174"
            incomplete.mkdir()
            (incomplete / "model-shard").write_bytes(b"partial")

            quarantine = base / "quarantine"
            records = recover(root, quarantine)

            self.assertEqual([record["step"] for record in records], [3174])
            self.assertTrue(complete.is_dir())
            self.assertFalse(incomplete.exists())
            destination = Path(str(records[0]["destination"]))
            self.assertEqual((destination / "model-shard").read_bytes(), b"partial")
            self.assertTrue((quarantine / "RECOVERY_AUDIT.jsonl").is_file())

    def test_noop_keeps_all_complete_checkpoints(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "full"
            root.mkdir()
            complete = self._checkpoint(root, 3072)
            records = recover(root, base / "quarantine")
            self.assertEqual(records, [])
            self.assertTrue(complete.is_dir())

    def test_preserves_complete_temporary_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "full"
            root.mkdir()
            temporary = self._checkpoint(root, 16, is_temporary=True)

            records = recover(root, base / "quarantine")

            self.assertEqual(records, [])
            self.assertTrue(temporary.is_dir())

    def test_moves_checkpoint_with_invalid_temporary_flag(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "full"
            root.mkdir()
            checkpoint = self._checkpoint(root, 16)
            metadata_path = checkpoint / "metadata.json"
            metadata = json.loads(metadata_path.read_text())
            metadata["is_temporary"] = "true"
            metadata_path.write_text(json.dumps(metadata))

            records = recover(root, base / "quarantine")

            self.assertEqual([record["step"] for record in records], [16])
            self.assertIn("boolean is_temporary", str(records[0]["reason"]))
            self.assertFalse(checkpoint.exists())
            self.assertTrue(Path(str(records[0]["destination"])).is_dir())

    def test_rejects_quarantine_inside_live_root(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "full"
            root.mkdir()
            with self.assertRaisesRegex(RuntimeError, "outside"):
                recover(root, root / "quarantine")


if __name__ == "__main__":
    unittest.main()
