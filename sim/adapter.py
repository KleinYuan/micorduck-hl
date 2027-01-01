"""Firmware adapter for the two-leg equation. One counter, one speed filter."""

from hashlib import sha256

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, numpy_helper
from onnx import helper as h

from walk import BOUNDS, SPEED, TUNING, Gait

from . import BASE

FACTORY_SHA = "ce894d30b3343036d499bfac1102bdaa58d59a21c1b58401ecb70fb6a2f63e0a"
MATH_SHA = "8e534084d38d20e2316f6bf3d367cc9353c0b9bda41fa2f0c3b73cff4b35ca89"
V = 7.50  # The 61-input skill interface does not include supply voltage.
RATIO, TRIM, SWING, LIFT, SWAY, DRIVE = TUNING


def build(
    ratio=RATIO, ankle_trim=TRIM, hip_swing=SWING, lift=LIFT, sway=SWAY, drive=DRIVE
):
    nodes, params = [], []

    def val(x):
        if isinstance(x, str):
            return x
        name = f"p{len(params)}"
        params.append(numpy_helper.from_array(np.asarray(x, dtype="f4"), name))
        return name

    def op(typ, *args, name=None, **kw):
        key = name or f"x{len(nodes)}"
        nodes.append(h.make_node(typ, [val(x) for x in args], [key], **kw))
        return key

    def idx(*items):
        key = f"i{len(params)}"
        params.append(numpy_helper.from_array(np.array(items, dtype="i8"), key))
        return key

    def x(*i):
        return op("Gather", "obs", idx(*i), axis=1)

    def add(*a):
        z = a[0]
        for b in a[1:]:
            z = op("Add", z, b)
        return z

    def mul(a, b):
        return op("Mul", a, b)

    def bound(x, lo, hi):
        return op("Max", lo, op("Min", hi, x))

    prev = op("Gather", "c_in", idx(0), axis=2)
    last = op("Gather", "c_in", idx(1), axis=2)
    amp = add(mul(0.8, prev), mul(0.2, bound(op("Div", x(48), SPEED), 0.0, 1.0)))
    active = op("Max", amp, add(last, -0.05))
    op("Concat", amp, active, axis=2, name="c_out")
    a = op("Reshape", active, idx(1, 1))
    nxt = add("h_in", op("Cast", op("Greater", active, 0.01), to=1))
    op("Where", op("Greater", nxt, 15.0), 0.0, nxt, name="h_out")
    t = mul(np.pi / 8, op("Reshape", op("Gather", "h_out", idx(0), axis=2), idx(1, 1)))
    u = mul(a, op("Cos", t))
    e = add(mul(3.0, add(x(3), -0.035)), mul(0.35, x(1)))
    bend = add(mul(0.5, op("Sub", x(9), x(18))), BASE[3])
    roll = add(-0.18, mul(0.13, a))
    hip = add(-0.43, mul(-0.01, a), mul(1.3, mul(a, e)))
    knee = add(-0.25, mul(0.25, a), mul(-0.6, mul(a, add(bend, -0.22))))
    ankle = add(0.56, mul(0.055 * (7.7 - V) - 0.1 + ankle_trim, a), e)
    shift = mul(sway, mul(a, op("Cos", add(t, -0.3))))
    push = mul(drive, mul(a, op("Cos", add(t, -np.pi / 2)))) if drive else 0.0

    def leg(s):
        return [
            [[0.0]],
            add(mul(s, roll), shift),
            add(mul(s, hip), mul(-hip_swing, u), push)
            if drive
            else add(mul(s, hip), mul(-hip_swing, u)),
            add(mul(s, knee), mul(lift, u)),
            mul(s, ankle),
        ]

    goal = op("Concat", *leg(1.0), [[0.28, 0.32, 0.0, 0.0]], *leg(-1.0), axis=1)
    q = add(x(*range(6, 20)), BASE)
    y = bound(bound(goal, add(q, -1.0), add(q, 1.0)), -np.array(BOUNDS), BOUNDS)
    # Keep the existing motor gain 200. Scale the error for nominal gain 175.
    y = bound(add(q, mul(ratio, op("Sub", y, q))), -np.array(BOUNDS), BOUNDS)
    op("Mul", op("Sub", y, BASE), V / (0.9 * 7.4), name="actions")

    def tensor(n, w=None):
        return h.make_tensor_value_info(
            n, TensorProto.FLOAT, [1, w] if w else [1, 1, 2]
        )

    g = h.make_graph(
        nodes,
        "WalkOnly",
        [tensor("obs", 61), tensor("h_in"), tensor("c_in")],
        [tensor("actions", 14), tensor("h_out"), tensor("c_out")],
        initializer=params,
    )
    model = h.make_model(g, opset_imports=[h.make_opsetid("", 16)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    return model


class Slot:
    def __init__(self, path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            path if isinstance(path, bytes) else str(path),
            opts,
            providers=["CPUExecutionProvider"],
        )
        self.state = len(self.session.get_inputs()) == 3
        self.reset()

    def reset(self):
        self.phase = self.amp = np.zeros((1, 1, 2), dtype="f4")

    def __call__(self, x):
        obs = np.asarray(x, dtype="f4")
        if obs.shape != (61,) or not np.isfinite(obs).all():
            raise ValueError("Expected 61 finite inputs")
        data = {"obs": obs[None]}
        if self.state:
            data.update(h_in=self.phase, c_in=self.amp)
        y, *state = self.session.run(None, data)
        if not np.isfinite(y).all() or any(not np.isfinite(v).all() for v in state):
            raise ValueError("Invalid response from walking graph")
        if state:
            self.phase, self.amp = state
        return y[0].astype(float)


def verify():
    model = build()
    raw = model.SerializeToString()
    ops = {n.op_type for n in model.graph.node}
    allowed = {
        "Mul",
        "Div",
        "Sub",
        "Min",
        "Max",
        "Add",
        "Cos",
        "Reshape",
        "Gather",
        "Where",
        "Greater",
        "Cast",
        "Concat",
    }
    if model.functions or not ops <= allowed or any(n.domain for n in model.graph.node):
        raise ValueError("Unexpected arithmetic graph operator")
    if sha256(raw).hexdigest() != MATH_SHA:
        raise ValueError("Unexpected walking graph digest")
    b = Slot(raw)
    rng = np.random.default_rng(8107)
    peak = 0
    for _ in range(100):
        b.reset()
        ref = Gait()
        for i in range(100):
            x = rng.normal(size=61).astype("f4")
            x[3] = np.clip(x[3] * 0.2, -1, 1)
            x[6:20] = rng.uniform(-np.array(BOUNDS), BOUNDS) - BASE
            x[48] = SPEED if i < 70 else 0
            q = BASE + x[6:20]
            # Test the step command used by the skill and its bounded decay.

            goal = np.array(ref.step(q, x[3], x[1], float(x[48])))
            expected = (goal - BASE) * V / (0.9 * 7.4)
            actual = b(x)
            peak = max(peak, float(max(abs(expected - actual))))
            if int(b.phase.flat[0]) != ref.phase:
                raise ValueError("Phase disagreement")
    if not peak < 4e-6:
        raise ValueError("Joint target disagreement", peak)
    print(len(raw), sha256(raw).hexdigest(), sorted(ops), peak)


if __name__ == "__main__":
    verify()
