"""Run after setup.sh. Cover the reset, scoring and provenance regressions."""

import json
import unittest
from collections import Counter
from itertools import product

import numpy as np

from archive.verify import Graph, rescore
from sim import DATA, start
from sim.environment import Dynamics
from sim.physics import mj
from sim.room import scene


class ReviewTests(unittest.TestCase):
    def test_starting_clearance_and_support_on_both_floors(self):
        p = scene()
        configs = json.loads((DATA / "mat-fit.json").read_text())
        for stage, label in product(
            ("before", "after"), ("live15", "live16", "live22")
        ):
            velocity = []
            for x, floor in ((0.0, 0), (1.15, 0), (1.75, 1)):
                with self.subTest(stage=stage, label=label, x=x):
                    p.start_x = x
                    p.reset(*start(label), Dynamics(**configs[stage]))
                    velocity.append(p.d.qvel[:3].copy())
                    # Probe down a millimetre to measure the small initial gap.
                    p.d.qpos[2] -= 0.001
                    mj.mj_forward(p.m, p.d)
                    gap = 0.001 + min(h.dist for h in p.d.contact if floor in h.geom)
                    self.assertAlmostEqual(gap, 0.0003, delta=0.00001)
            np.testing.assert_allclose(velocity[0], velocity[2], atol=1e-5)
        p.start_x = 0.0

    def test_optimized_runtime_rejects_changed_graph_and_packets(self):
        cfg = json.loads((DATA / "hardware.json").read_text())["live15"]
        with self.assertRaisesRegex(ValueError, "graph hash"):
            Graph(dict(cfg, walk_sha256="0" * 64))
        with self.assertRaisesRegex(ValueError, "packet digest"):
            rescore("live15", dict(cfg, walk_data_sha256="0" * 64))

    def test_each_pair_and_forward_score(self):
        keys = set(
            product(
                ("before", "after"),
                ("mat", "edge", "wood"),
                ("live15", "live16", "live22"),
                range(431501, 431513),
            )
        )
        for path, expected in [
            (DATA, (144, 189, 0, 0)),
            (DATA / "reviewed", (138, 191, 1, 0)),
        ]:
            rows = json.loads((path / "fresh.json").read_text())["runs"]
            self.assertEqual(len(rows), 2 * len(keys))
            forward, wood = Counter(), Counter()
            for arm in ["scalar", "no_drive"]:
                runs = [r for r in rows if r["arm"] == arm]
                self.assertEqual(
                    {(r["stage"], r["surface"], r["name"], r["seed"]) for r in runs},
                    keys,
                )
                for r in runs:
                    if r["stop"] == "complete":
                        self.assertEqual(r["active_ticks"], 64)
                        forward[arm] += int(r["distance_cm"] > 2)
                    if r.get("wood_finish"):
                        self.assertEqual(
                            (r["surface"], r["stop"]), ("edge", "complete")
                        )
                        wood[arm] += 1
            self.assertEqual(
                (
                    forward["scalar"],
                    forward["no_drive"],
                    wood["scalar"],
                    wood["no_drive"],
                ),
                expected,
            )


if __name__ == "__main__":
    unittest.main()
