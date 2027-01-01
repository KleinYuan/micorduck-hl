"""Core checks use only the Python standard library."""

import ast
import math
import random
import unittest
from pathlib import Path

import walk


class TestGait(unittest.TestCase):
    def test_only_math(self):
        tree = ast.parse(Path(walk.__file__).read_text())
        imports = [
            n for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom))
        ]
        self.assertEqual([getattr(n, "module", None) for n in imports], ["math"])

    def test_ramp_and_wrap(self):
        gait = walk.Gait()
        for i in range(1, 65):
            gait.step([0.0] * 14, 0.035, 0, 0.18)
            self.assertEqual(gait.phase, i % 16)
            self.assertAlmostEqual(gait.amplitude, 1 - 0.8**i)
        self.assertEqual(walk.Gait().amplitude, 0.0)

    def test_braking(self):
        gait = walk.Gait()
        for _ in range(80):
            gait.step([0.0] * 14, 0, 0, 1)
        for _ in range(80):
            previous = gait.amplitude
            gait.step([0.0] * 14, 0, 0, -1)
            self.assertLessEqual(previous - gait.amplitude, 0.0500001)
        self.assertLess(gait.amplitude, 0.01)
        phase = gait.phase
        gait.step([0.0] * 14, 0, 0, 0)
        self.assertEqual(phase, gait.phase)

    def test_mirror_and_pitch_feedback(self):
        nominal = walk.Gait().step([0.0] * 14, 0.035, 0, 0)
        pitched = walk.Gait().step([0.0] * 14, 0.045, 0, 0)
        for i in range(5):
            self.assertAlmostEqual(nominal[i], -nominal[9 + i])
        self.assertAlmostEqual(pitched[4] - nominal[4], 0.875 * 0.03)
        self.assertAlmostEqual(pitched[13] - nominal[13], -0.875 * 0.03)

    def test_finite_in_range_observations(self):
        rng = random.Random(23897)
        gait = walk.Gait()
        for _ in range(2000):
            q = [rng.uniform(-b, b) for b in walk.BOUNDS]
            y = gait.step(
                q, rng.uniform(-1, 1), rng.uniform(-15, 15), rng.uniform(-0.2, 0.4)
            )
            self.assertEqual(len(y), 14)
            for a, b, limit in zip(q, y, walk.BOUNDS, strict=True):
                self.assertTrue(math.isfinite(b))
                self.assertLessEqual(abs(b), limit)
                self.assertLessEqual(abs(b - a), 0.87500001)

    def test_invalid_packet_leaves_state_unchanged(self):
        g = walk.Gait()
        obs = [0.0] * 14
        g.step(obs, 0.035, 0.0, 0.18)
        before = vars(g).copy()
        for i in range(17):
            for bad in (math.inf, -math.inf, math.nan):
                values = [*obs, 0.035, 0.0, 0.18]
                values[i] = bad
                with self.assertRaises(ValueError):
                    g.step(values[:14], *values[14:])
                self.assertEqual(vars(g), before)
        for q in ([], obs[:-2], obs + [1], [1.5] + obs[1:]):
            with self.assertRaises(ValueError):
                g.step(q, 0.035, 0.0, 0.18)
            self.assertEqual(vars(g), before)

    def test_independent_gaits(self):
        baseline = walk.Gait()
        variant = walk.Gait((*walk.TUNING[:-1], 0.0))
        args = ([0.0] * 14, 0.035, 0.0, 0.18)
        base = baseline.step(*args)
        self.assertEqual(variant.phase, 0)
        self.assertNotEqual(base[2], variant.step(*args)[2])
        self.assertEqual(walk.Gait().step(*args), base)

    def test_channel_count(self):
        for n in (13, 15):
            with self.assertRaises(ValueError):
                walk.Gait().step([0.0] * n, 0, 0, 0.18)


if __name__ == "__main__":
    unittest.main()
