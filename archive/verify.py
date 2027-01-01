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

OPS = {
    "Abs",
    "Add",
    "And",
    "Cast",
    "Concat",
    "Div",
    "Gather",
    "Greater",
    "Less",
    "Max",
    "Min",
    "Mul",
    "Reciprocal",
    "ReduceSum",
    "Reshape",
    "Sqrt",
    "Sub",
    "TopK",
    "Where",
}


class Graph:
    """Same float32 arithmetic and state width as the recorded walk slot."""

    def __init__(self, settings):
        graph = make(settings["gains"])
        raw = graph.SerializeToString()
        if sha256(raw).hexdigest() != settings["walk_sha256"]:
            raise ValueError("Walking graph hash differs from the recorded file")
        if graph.functions or graph.training_info:
            raise ValueError("Unexpected functions or training metadata")
        if any(t.external_data for t in graph.graph.initializer):
            raise ValueError("External tensor data in walking graph")
        for n in graph.graph.node:
            if n.domain or n.op_type not in OPS:
                raise ValueError("Unexpected operator in walking graph")
            if any(a.type in (a.GRAPH, a.GRAPHS) for a in n.attribute):
                raise ValueError("Unexpected nested graph")
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.rt = ort.InferenceSession(raw, options, providers=["CPUExecutionProvider"])
        self.h = self.c = np.zeros((1, 1, 17), "f4")

    def step(self, x):
        data = {"obs": x.astype("f4")[None], "h_in": self.h, "c_in": self.c}
        if data["obs"].shape != (1, 61) or not np.isfinite(data["obs"]).all():
            raise ValueError("Expected 61 finite inputs")
        a, h, c = self.rt.run(None, data)
        if not all(np.isfinite(u).all() for u in (a, h, c)):
            raise ValueError("Nonfinite arithmetic output")
        self.h, self.c = h, c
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
    if not peak < 2e-4:
        raise ValueError("Controller and graph actions differ")
    return peak


def packet(row, i):
    return {
        "policy": "walk" if row["is_walk"][i] else "other",
        "joints": row["joints"][i],
        "velocities": row["velocities"][i],
        "currents_ma": row["currents_ma"][i],
        "loop": {"hz": row["hz"][i]},
        "imu": {"gyro": row["gyro"][i], "quat": row["quat"][i]},
        "safety": {
            "gravity": row["gravity"][i],
            "picked_up": row["picked_up"][i],
            "fallen": row["fallen"][i],
        },
        "move": {
            "requested": row["requested"][i].tolist(),
            "applied": row["applied"][i].tolist(),
        },
        "odom": {"position": row["position"][i], "yaw": row["yaw"][i]},
    }


def rescore(name, cfg):
    """Sample 0 is the last standing packet. The rest are all walking packets."""
    source = DATA / f"{name}-walk.npz"
    if sha256(source.read_bytes()).hexdigest() != cfg["walk_data_sha256"]:
        raise ValueError("Walk packet digest mismatch")
    with np.load(source, allow_pickle=False) as src:
        row = dict(src)
    samples = len(row["time"]) - 1
    if samples < 1 or any(
        len(v) != samples + 1 or not np.isfinite(v).all() for v in row.values()
    ):
        raise ValueError("Incomplete or nonfinite packet series")
    if not np.all(np.diff(row["time"]) > 0) or not np.all(np.diff(row["elapsed"]) > 0):
        raise ValueError("Non-monotonic packet clocks")
    if not cfg["stock_paths_masked"]:
        raise ValueError("Factory model paths were not isolated")
    if samples != cfg["walk_packets"]:
        raise ValueError("Incorrect walk packet count")
    if np.any(row["requested"][:, 1:]) or np.any(row["applied"][:, 1:]):
        raise ValueError("Unexpected lateral or turn command")
    if np.any(row["picked_up"]) or cfg["pickup_enabled"]:
        raise ValueError("Unexpected pickup state")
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
        if i < samples and decision != ("move", cfg["vx"]):
            raise ValueError("Unexpected move decision", (i, decision))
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
    if len(events) != outcome["kinematic_alternating_lifts"]:
        raise ValueError("Lift count differs from the saved score")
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
    if decision != expected:
        raise ValueError(
            "Stop decision differs from the saved outcome", (decision, expected)
        )
    if passed != outcome["walk_10s_pass"]:
        raise ValueError("10-second classification differs from the walk record")
    print(
        f"{name}  {duration:.2f} s  {len(events)} lifts  {100 * along:.1f} cm odometry  {decision}  10 s pass = {bool(passed)}"
    )


def main():
    film = json.loads((DATA / "trial15.json").read_text())
    history = json.loads((DATA / "hardware.json").read_text())
    if (
        sha256((ROOT / "media/trial15.mp4").read_bytes()).hexdigest()
        != film["sha256"]["walking-comparison.mp4"]
    ):
        raise ValueError("Video digest mismatch")
    if history["live15"]["walk_sha256"] != film["sha256"]["walk.onnx"]:
        raise ValueError("Trial 15 graph digests differ")
    if history["live15"]["source_sha256"] != film["sha256"]["live15.jsonl"]:
        raise ValueError("Trial 15 source log digests differ")
    for name, cfg in history.items():
        print(f"{name}  arithmetic graph SHA-256 matched, max error {parity(cfg):.3g}")
        rescore(name, cfg)


if __name__ == "__main__":
    main()
