"""Regression: legacy finalization must not restore the obsolete scaling axis."""
import contextlib
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'training/tools'))
spec = importlib.util.spec_from_file_location('finalize520', ROOT / 'training/tools/finalize_vertikv_520m_evaluation.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class CalibratedFinalizeTests(unittest.TestCase):
    def test_calibrated_marker_routes_to_new_pipeline_without_touching_old_audit(self):
        with tempfile.TemporaryDirectory(prefix='vertikv-finalize-test-') as directory:
            out = Path(directory)
            (out / 'figures').mkdir()
            (out / 'figures/scaling_figure_artifact_manifest.json').touch()
            with mock.patch.object(module, 'OUT', out), mock.patch.object(module.subprocess, 'run') as run, \
                    mock.patch.object(module, 'load', side_effect=AssertionError('Old evaluation must not be rewritten')), \
                    contextlib.redirect_stdout(io.StringIO()):
                module.main()
            self.assertEqual(run.call_count, 2)
            self.assertIn('--install', run.call_args_list[0].args[0])
            self.assertTrue(run.call_args_list[0].args[0][1].endswith('rebuild_scaling.py'))
            self.assertTrue(run.call_args_list[1].args[0][1].endswith('verify_scaling.py'))
            self.assertFalse((out / 'results/completion_audit.json').exists())


if __name__ == '__main__':
    unittest.main()
