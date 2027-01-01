"""Check deployed file hashes, local arithmetic, physical walk metrics and stop decisions."""

import json
from hashlib import sha256

import numpy as np
import onnxruntime as ort

from sim import DATA, ROOT
from sim.physics import mj
from sim.plant import Plant

from .controller import Controller, bank
from .export import make
from .supervisor import Cycle, tilt

OPS = set(
    "Abs Add And Cast Concat Div Gather Greater Less Max Min Mul Reciprocal ReduceSum Reshape Sqrt Sub TopK Where".split()
)


class Graph:
    """Same float32 arithmetic and state width as the recorded walk slot."""

    def __init__(self, settings):
        graph = make(settings["gains"])
        raw = graph.SerializeToString()
        assert sha256(raw).hexdigest() == settings["walk_sha256"]
        assert not graph.functions and not graph.training_info
        assert all(not t.external_data for t in graph.graph.initializer)
        for n in graph.graph.node:
            assert not n.domain and n.op_type in OPS
            assert all(a.type not in (a.GRAPH, a.GRAPHS) for a in n.attribute)
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.rt = ort.InferenceSession(raw, options, providers=["CPUExecutionProvider"])
        self.h = self.c = np.zeros((1, 1, 17), "f4")

    def step(self, x):
        data = dict(obs=x.astype("f4")[None], h_in=self.h, c_in=self.c)
        a, self.h, self.c = self.rt.run(None, data)
        return a[0].astype(float)


def parity(cfg):
    """Match the human-readable law and state updates against the exact hardware graph."""
    graph = Graph(cfg)
    policy = Controller(cfg["gains"])
    centers, _, scale, *_ = bank()
    rng = np.random.default_rng(457)
    peak = 0.0
    for i in range(1100):
        x = np.zeros(61, "f4")
        x[:49] = rng.choice(centers) + rng.normal(size=49) * scale * 0.04
        if i % 4:
            x[5] = -1
        x[48] = 0.22 if 100 <= i % 700 < 600 else 0.0
        if i % 89 == 0:
            x[34:48] = 0.0
        out = graph.step(x)
        ref = policy.step(x.astype(float))
        np.testing.assert_allclose(
            graph.h.flatten(), np.r_[policy.h, policy.prev], atol=1e-5
        )
        np.testing.assert_allclose(
            graph.c.flatten(),
            np.r_[policy.c[:2], policy.turn, 1.0, np.zeros(13)],
            atol=1e-5,
        )
        peak = max(peak, float(np.max(np.abs(out - ref))))
    assert peak < 2e-4
    return peak


def packet(row, i):
    return dict(
        policy="walk",
        joints=row["joints"][i],
        velocities=row["velocities"][i],
        currents_ma=row["currents_ma"][i],
        loop=dict(hz=row["hz"][i]),
        imu=dict(gyro=row["gyro"][i], quat=row["quat"][i]),
        safety=dict(
            gravity=row["gravity"][i],
            picked_up=row["picked_up"][i],
            fallen=row["fallen"][i],
        ),
        move=dict(
            requested=row["requested"][i].tolist(), applied=row["applied"][i].tolist()
        ),
        odom=dict(position=row["position"][i], yaw=row["yaw"][i]),
    )


def rescore(name, cfg):
    """Sample 0 is the last standing packet. The rest are all walking packets."""
    with np.load(DATA / f"{name}-walk.npz", allow_pickle=False) as src:
        row = dict(src)
    samples = len(row["time"]) - 1
    assert samples == cfg["walk_packets"]
    assert not np.any(row["requested"][:, 1:]) and not np.any(row["applied"][:, 1:])
    assert not np.any(row["picked_up"]) and not cfg["pickup_enabled"]
    policy = Cycle(cfg["walk_seconds"], soft_stop=cfg["soft_stop"])
    policy.phase = "walk"
    policy.at = row["elapsed"][0]
    policy.origin = row["position"][0, :2]
    policy.yaw = row["yaw"][0]
    start = None
    duration = 0.0
    p = Plant()
    d = mj.MjData(p.m)
    events = []
    side = n = 0
    ts = row["time"] - row["time"][1]
    for i in range(1, samples + 1):
        s = packet(row, i)
        decision = policy.update(s, row["elapsed"][i])
        if i < samples:
            assert decision == ("move", cfg["vx"]), (i, decision)
        if s["move"]["applied"][0] > 0.08 and tilt(s) < 25:
            if start is None or not 0 < ts[i] - ts[i - 1] < 0.105:
                start = ts[i]
            duration = max(duration, ts[i] - start)
        else:
            start = None
        d.qpos[p.qid] = s["joints"]
        d.qpos[3:7] = s["imu"]["quat"]
        mj.mju_normalize4(d.qpos[3:7])
        mj.mj_forward(p.m, d)
        gap = d.site_xpos[p.feet[0], 2] - d.site_xpos[p.feet[1], 2]
        foot = int(gap > 0.004) - int(gap < -0.004)
        n = n + 1 if foot == side else 1
        side = foot
        if side and n >= 2 and (not events or side != events[-1][1]):
            events.append((ts[i], side))
    angle = row["yaw"][1]
    along = (row["position"][-1, :2] - row["position"][1, :2]) @ [
        np.cos(angle),
        np.sin(angle),
    ]
    gap = max(np.diff([0.0, *[t for t, _ in events], 10.0]))
    passed = (
        duration >= 9.8
        and along > 0.2
        and len(events) >= 16
        and len({int(t) for t, _ in events}) >= 9
        and gap < 1.1
    )
    outcome = cfg["outcome"]
    assert len(events) == outcome["kinematic_alternating_lifts"]
    np.testing.assert_allclose(
        [duration, along, gap],
        [
            outcome["walking_input_seconds"],
            outcome["projected_odometry_m"],
            outcome["longest_gap_seconds"],
        ],
        atol=1e-9,
    )
    expected = (
        ("move", 0.0)
        if outcome["stop"] == "seated hold complete"
        else ("abort", outcome["stop"])
    )
    assert decision == expected, (decision, expected)
    print(
        f"{name}  {duration:.2f} s  {len(events)} lifts  {100 * along:.1f} cm odometry  {decision}  10 s pass = {bool(passed)}"
    )


def main():
    film = json.loads((DATA / "trial15.json").read_text())
    history = json.loads((DATA / "hardware.json").read_text())
    assert (
        sha256((ROOT / "media/trial15.mp4").read_bytes()).hexdigest()
        == film["sha256"]["walking-comparison.mp4"]
    )
    assert history["live15"]["walk_sha256"] == film["sha256"]["walk.onnx"]
    assert history["live15"]["source_sha256"] == film["sha256"]["live15.jsonl"]
    for name, cfg in history.items():
        print(f"{name}  SHA-256 matched, max error {parity(cfg):.3g}")
        rescore(name, cfg)


if __name__ == "__main__":
    main()
