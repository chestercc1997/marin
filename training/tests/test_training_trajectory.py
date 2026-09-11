"""No GPUs: interpolation must expose brackets and must never extrapolate."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'analysis/vertikv_scaling_audit'))
from audit_training_trajectory import interpolate


class InterpolationTests(unittest.TestCase):
    def setUp(self):
        self.rows = [{'step':'100', 'ce':'4.0'}, {'step':'200', 'ce':'3.0'}]

    def test_interior(self):
        result = interpolate(self.rows, 125, 'ce')
        self.assertEqual(result, {'target_step':125, 'left_step':100, 'right_step':200,
                                  'right_weight':.25, 'loss':3.75})

    def test_endpoints_are_observed(self):
        for step, loss in ((100,4.), (200,3.)):
            result = interpolate(self.rows, step, 'ce')
            self.assertEqual(result['left_step'], result['right_step'])
            self.assertEqual(result['loss'], loss)
            self.assertEqual(result['right_weight'], 0.)

    def test_extrapolation_rejected(self):
        for step in (99, 201):
            with self.assertRaises(AssertionError):
                interpolate(self.rows, step, 'ce')

    def test_duplicate_or_unsorted_steps_rejected(self):
        for rows in (self.rows[::-1], self.rows[:1]*2):
            with self.assertRaises(AssertionError):
                interpolate(rows, 100, 'ce')


if __name__ == '__main__':
    unittest.main()
