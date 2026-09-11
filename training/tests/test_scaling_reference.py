"""Equal-loss arrows must use the requested baseline, not a reference curve."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'training/analysis/vertikv_scaling_audit'))
import rebuild_scaling as scaling


class ScalingReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.audit = json.loads((scaling.OUT / 'audit.json').read_text())

    def test_drawn_arrow_connects_reproduced_baseline_and_vertikv(self):
        points = self.audit['marin']
        series = {key: ([p['full_V_C' if key == 'vertikv' else 'full_C'] for p in points],
                        [p[f'{key}_loss'] for p in points])
                  for key in ('official', 'reproduction', 'vertikv')}
        fits = self.audit['marin_fits']['full']['fits']
        with tempfile.TemporaryDirectory(prefix='vertikv-scaling-test-') as directory:
            with mock.patch.object(scaling, 'OUT', Path(directory)), \
                    mock.patch.object(scaling.plt, 'close'):
                scaling.pair_plot(series, fits, 3.15, 'reference-test', 'Test', 'Compute',
                                  baseline_key='reproduction')
                fig = scaling.plt.gcf()
                zoom = fig.axes[1]
                arrow = next(t for t in zoom.texts if getattr(t, 'arrow_patch', None) is not None)
                self.assertAlmostEqual(arrow.xy[0], scaling.crossing(fits['reproduction'], 3.15))
                self.assertAlmostEqual(arrow.xyann[0], scaling.crossing(fits['vertikv'], 3.15))
                self.assertFalse(np.isclose(arrow.xy[0], scaling.crossing(fits['official'], 3.15)))
                self.assertIn('Reproduced Marin baseline', zoom.get_title())
                self.assertTrue((Path(directory) / 'reference-test.pdf').is_file())
            scaling.plt.close(fig)

    def test_baseline_cannot_silently_default_to_official(self):
        with self.assertRaisesRegex(TypeError, 'baseline_key'):
            scaling.pair_plot({}, {}, 3.15, 'unused', 'unused', 'unused')


if __name__ == '__main__':
    unittest.main()
