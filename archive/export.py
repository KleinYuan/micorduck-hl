"""Reconstruct the robot's float32 arithmetic file. Only walking revisions 13 to 16."""

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as H
from onnx import numpy_helper as N

from .controller import LEGS, PITCH, RISE, ROLL, WAVE, bank


def graph():
    c, b, s, h, q, lo, hi, r = bank()
    nodes = []
    const = []

    def value(a):
        if isinstance(a, str):
            return a
        k = f"param_{len(const)}"
        const.append(N.from_array(np.asarray(a, dtype="i1" if a is q else "f4"), k))
        return k

    def ids(*a):
        k = f"index_{len(const)}"
        const.append(N.from_array(np.array(a, dtype="i8"), k))
        return k

    def op(kind, *xs, out=None, **kw):
        name = out or f"result_{len(nodes)}"
        nodes.append(H.make_node(kind, [value(a) for a in xs], [name], **kw))
        return name

    def total(x, axis):
        return op("ReduceSum", x, ids(axis), keepdims=0)

    def take(x):
        return op("Gather", x, "neighbors", axis=0)

    def mul(a, b):
        return op("Mul", a, b)

    state = op("Gather", "obs", ids(*range(48)), axis=1)
    command = op("Gather", "obs", ids(48), axis=1)
    x = op(
        "Concat",
        state,
        op("Min", op("Max", command, 0.0), 0.30),
        axis=1,
    )
    delta = op("Div", op("Sub", x, c), s)
    dist = total(mul(delta, delta), 1)
    nodes.append(
        H.make_node(
            "TopK",
            [dist, ids(4)],
            ["distance", "neighbors"],
            axis=0,
            largest=0,
            sorted=1,
        )
    )
    d = op("Reshape", "distance", ids(4, 1))
    z = op("Add", d, 0.01)
    w = op("Reciprocal", mul(z, z))
    limit = op("Min", 1.0, op("Div", r, op("Sqrt", op("Max", d, 1e-8))))
    shift = op("Reshape", mul(take(delta), limit), ids(4, 1, 49))
    local = total(mul(op("Cast", take(q), to=T.FLOAT), shift), 2)
    corrected = op("Add", take(b), mul(take(h), local))
    action = op("Div", total(mul(w, corrected), 0), total(w, 0))
    joint = op("Div", op("Gather", "obs", ids(*range(6, 20)), axis=1), 0.87)
    radius = np.array([1.06] * 5 + [0.75] + [1.06] * 8)
    action = op(
        "Max", op("Sub", joint, radius), op("Min", op("Add", joint, radius), action)
    )
    last = op("Gather", "obs", ids(*range(34, 48)), axis=1)
    slew = np.full(14, 1e8, dtype="f4")
    slew[7] = 0.26
    action = op("Min", op("Max", action, op("Sub", last, slew)), op("Add", last, slew))
    op("Reshape", op("Min", op("Max", action, lo), hi), ids(1, 14), out="actions")
    g = H.make_graph(
        nodes,
        "HeuristicLearning",
        [H.make_tensor_value_info("obs", T.FLOAT, [1, 61])],
        [H.make_tensor_value_info("actions", T.FLOAT, [1, 14])],
        initializer=const,
    )
    m = H.make_model(g, opset_imports=[H.make_opsetid("", 16)], ir_version=8)
    onnx.checker.check_model(m, full_check=True)
    return m


def make(gains):
    if not 8 <= len(gains) <= 14:
        raise ValueError("Unexpected gain vector")

    model = graph()
    g = model.graph
    if g.node[-1].output[0] != "actions":
        raise ValueError("Unexpected base graph output")
    g.node[-1].output[0] = "base"
    width = 17
    for name in ["h", "c"]:
        g.input.append(H.make_tensor_value_info(name + "_in", T.FLOAT, [1, 1, width]))
        g.output.append(H.make_tensor_value_info(name + "_out", T.FLOAT, [1, 1, width]))

    def const(x, dtype="f4"):
        if isinstance(x, str):
            return x
        k = "p" + str(len(g.initializer))
        g.initializer.append(N.from_array(np.array(x, dtype=dtype), k))
        return k

    def op(typ, *args, out=None, **kwargs):
        key = out or "arithmetic" + str(len(g.node))
        g.node.append(H.make_node(typ, [const(x) for x in args], [key], **kwargs))
        return key

    def sub(a, b):
        return op("Sub", a, b)

    def add(a, b):
        return op("Add", a, b)

    def mul(a, b):
        return op("Mul", a, b)

    def clamp(x, l, h):
        return op("Min", op("Max", l, x), h)

    def get(x, *i):
        return op("Gather", x, const(i, "i8"), axis=1)

    def mat(x):
        return op("Reshape", x, const([1, width], "i8"))

    def obs(*idx):
        return get("obs", *idx)

    # Use the unboosted reference for the arithmetic feedback term.
    # Initial entry uses the observation supplied by the firmware.
    inner = list(g.node)
    del g.node[:]
    for node in inner:
        for i, arg in enumerate(node.input):
            if arg == "obs":
                node.input[i] = "feedback_obs"
    initial = obs(*range(34, 48))
    have_previous = op(
        "Greater",
        op("ReduceSum", op("Abs", initial), const([1], "i8"), keepdims=1),
        1e-6,
    )
    initialized = op("Greater", get(mat("c_in"), 3), 0.0)
    reference = op(
        "Where",
        op("And", initialized, have_previous),
        get(mat("h_in"), *range(3, 17)),
        initial,
    )
    op(
        "Concat",
        obs(*range(34)),
        reference,
        obs(*range(48, 61)),
        axis=1,
        out="feedback_obs",
    )
    g.node.extend(inner)
    h = mat("h_in")
    c = mat("c_in")
    moving = op("Greater", obs(48), 0.01)
    k = op("Where", moving, op("Min", add(get(c, 0), 1.0), 11.0), 0.0)
    brake = op("Where", moving, 75.0, op("Max", 0.0, sub(get(c, 1), 1.0)))
    active = op("And", op("Greater", brake, 0.0), op("Less", obs(5), -0.95))
    jump = op("Max", *[op("Abs", sub(obs(i + 1), get(h, i))) for i in [0, 1]])
    shock = op(
        "Max", mul(0.92, get(h, 2)), clamp(op("Div", sub(jump, 0.10), 0.3), 0.0, 1.0)
    )
    shift = op("Gather", WAVE, op("Cast", k, to=T.INT64), axis=0)
    pd = clamp(add(mul(0.30, obs(3)), mul(0.04, obs(1))), -0.1, 0.1)
    a = add("base", op("Div", add(mul(ROLL, shift), mul(PITCH, pd)), 0.9))
    q = op("Div", obs(*range(6, 20)), 0.87)
    a = add(a, mul(mul(0.1 * LEGS, shock), sub(q, a)))
    radius = np.array([1.06] * 5 + [0.75] + [1.06] * 8)
    a = clamp(clamp(a, sub(q, radius), add(q, radius)), *bank()[5:7])
    rise = clamp("base", sub(q, RISE), add(q, RISE))
    yaw_limit = np.full(14, 1e8)
    yaw_limit[7] = 0.26
    prev = reference
    rise = clamp(clamp(rise, sub(prev, yaw_limit), add(prev, yaw_limit)), *bank()[5:7])
    op(
        "Where",
        active,
        a,
        op("Where", op("Greater", brake, 0.0), "base", rise),
        out="pending",
    )
    _, boost, neck, rate, history, *balance = gains
    if not history:
        raise ValueError("Walking feedback requires history")
    factors = boost * LEGS
    factors[5:7] = [neck, neck * 0.5]
    error = sub("pending", op("Div", obs(*range(6, 20)), 0.88))
    offset = clamp(mul(factors, error), -rate, rate)
    solution = clamp(add("pending", offset), *bank()[5:7])
    wz = op("ReduceSum", mul(obs(0, 1, 2), obs(3, 4, 5)), const([1], "i8"), keepdims=1)
    turn = op(
        "Where",
        op("And", moving, op("Less", obs(5), -0.95)),
        clamp(sub(get(c, 2), mul(0.02, wz)), -0.7, 0.7),
        0.0,
    )
    steering = balance[0] if balance else -0.22
    if len(balance) > 3:
        lead, trim, scale = balance[3:6]
        lateral_g = sub(obs(4), balance[7]) if len(balance) > 7 else obs(4)
        phase = mul(scale, sub(lateral_g, mul(lead, obs(0))))
        delta = op(
            "Where",
            op("And", moving, op("Less", obs(5), -0.95)),
            add(mul(steering, turn), trim),
            0.0,
        )
        steer = mul(clamp(delta, -0.12, 0.12), clamp(phase, -1.0, 1.0))
    else:
        steer = mul(
            clamp(mul(steering, turn), -0.12, 0.12),
            clamp(mul(15.0, obs(4)), -1.0, 1.0),
        )
    yaw = np.zeros(14)
    yaw[[0, 9]] = [1, -1]
    goal = add(solution, mul(yaw, steer))
    if balance:
        # Small angular-rate and gravity correction when catching a rise.
        _, sagittal, lateral = balance[:3]
        weight = op(
            "Where",
            op("Greater", brake, 0.0),
            0.0,
            clamp(mul(6.0, sub(-0.8, obs(5))), 0.0, 1.0),
        )
        ankle = clamp(mul(sagittal, add(obs(3), mul(0.10, obs(1)))), -0.095, 0.095)
        hip = clamp(mul(lateral, sub(obs(4), mul(0.10, obs(0)))), -0.075, 0.075)
        goal = add(goal, mul(weight, add(mul(ankle, PITCH), mul(hip, ROLL))))
    if len(balance) >= 7:
        # Knee asymmetry indicates step phase. Shift both hip rolls to
        # counter accumulated yaw only during an active, upright stride.
        phase = clamp(mul(6.0, add(obs(9), obs(18))), -1.0, 1.0)
        trim = mul(balance[6], mul(phase, clamp(mul(-6.0, turn), -1.0, 1.0)))
        goal = add(clamp(goal, *bank()[5:7]), mul(ROLL, trim))
    if len(balance) >= 9:
        # Paired hip pitch trim follows the signed leg phase. Turn resets
        # outside an upright stride, including the transition to sitting.
        pitch_pair = np.zeros(14)
        pitch_pair[[2, 11]] = 1.0
        phase = clamp(mul(6.0, add(obs(8), obs(17))), -1.0, 1.0)
        trim = mul(balance[8], mul(phase, clamp(mul(-6.0, turn), -1.0, 1.0)))
        goal = add(clamp(goal, *bank()[5:7]), mul(pitch_pair, trim))
    low, high = bank()[5:7]
    op("Min", op("Max", low, goal), high, out="actions")
    state = [k, brake, turn, [[1]]]
    # Keep the original node order so earlier builds remain reproducible.
    for name, data in [
        ("h", op("Concat", obs(1, 2), shock, "pending", axis=1)),
        ("c", op("Concat", *state, np.zeros((1, 17 - len(state))), axis=1)),
    ]:
        op("Reshape", data, const([1, 1, width], "i8"), out=name + "_out")
    onnx.checker.check_model(model, full_check=True)
    return model
