"""Short walk benchmark. Default mode uses only the Python gait for every tick."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np

import walk
from walk import SPEED, Gait

from . import BASE, DATA, HOME, start
from .environment import Dynamics
from .metrics import track
from .physics import IDX, filter_targets
from .room import scene
from .signals import HEAVY, Guard, model, tilt

# First parameter set used in the constants sweep. Last entry is the quadrature term.
INITIAL = (0.875, 0.0, 0.28, 0.90, 0.40, 0.0)
TICKS = 64


class Scalar:
    """Wrap the plain Python gait in the same 61-channel interface."""

    def __init__(self, arm):
        self.tuning = {
            "scalar": walk.TUNING,
            "start": INITIAL,
            "no_drive": (*walk.TUNING[:-1], 0.0),
        }[arm]

    def reset(self):
        self.gait = Gait(self.tuning)

    def __call__(self, x):
        angles = self.gait.step(x[6:20] + BASE, x[3], x[1], x[48])
        return (np.array(angles) - BASE) * 7.5 / (0.9 * 7.4)


@lru_cache
def paired(path):
    # Optional mixed benchmark only. Verify both byte streams before use.
    from .adapter import FACTORY_SHA, MATH_SHA, Slot, build

    reference = path.read_bytes()
    if sha256(reference).hexdigest() != FACTORY_SHA:
        raise ValueError("Use the pinned velstand.onnx reference")
    raw = build().SerializeToString()
    if sha256(raw).hexdigest() != MATH_SHA:
        raise ValueError("Unexpected walking graph digest")
    return {
        "factory": Slot(reference),
        "math": Slot(raw),
        "initial": Slot(build(*INITIAL).SerializeToString()),
    }


def rollout(p, r, k, c, arm, seed, reference):
    ticks = TICKS
    p.reset(r, k, c, seed)
    post = 50
    if reference is None:
        pre = 0
        idle = gait = Scalar(arm)
    else:
        pre = 50
        slots = paired(reference)
        idle, gait = slots["factory"], slots[arm]
    idle.reset()
    if gait is not idle:
        gait.reset()
    guard = Guard()
    prev = r.cmd[k - 1].copy()
    mix = np.array([0.7] * 5 + [0.5] * 4 + [0.7] * 5)
    last = (
        ((prev[IDX] - (1 - mix) * r.cmd[k - 2, IDX]) / mix - BASE) * p.vin / (0.9 * 7.4)
    )
    err = (prev - r.q[k]) * p.vin / 7.6
    pars = p.sensor_params["current"]
    path = []
    angles = []
    ma = []
    off = None
    q0 = r.q[k]
    floor_contacts = []
    soles = {p.m.body(n).id for n in ("ankle_left", "ankle_right")}
    for t in range(pre + ticks + post + 1):
        q, v, w, g = p.sense()
        if t == 0:
            q, v, w, g = r.q[k], r.v[k], r.gyro[k], r.g[k]
            p.previous_v = v
        if not np.isfinite(np.r_[q, v, w, g, p.d.qpos]).all():
            raise ValueError(f"Nonfinite state at tick {t}")
        e = (prev - q) * p.vin / 7.6
        z = np.stack([e, err, (q - q0) * 50], -1)
        m = np.where(HEAVY, model(z, pars[1]), model(z, pars[0]))
        err = e
        q0 = q
        a = tilt(g)
        angles.append(a)
        ma.append(m.max())
        path.append(p.d.qpos.copy())
        if p.start_x == 1.15:
            wood = set()
            rubber = set()
            for pair in p.d.contact.geom:
                if pair[0] in (0, 1):
                    ground, other = pair
                elif pair[1] in (0, 1):
                    other, ground = pair
                else:
                    continue
                bid = p.m.geom_bodyid[other]
                if bid in soles:
                    (wood if ground else rubber).add(bid)
            floor_contacts.append((len(wood), len(rubber)))
        if guard.step(m, v) is not None:
            off = "current"
        if a > 25 or p.d.qpos[2] < 0.08 or np.linalg.norm(w) > 15:
            off = "tilt or height"
        if off or t == pre + ticks + post:
            break
        moving = pre <= t < pre + ticks
        x = np.r_[
            w, g, q[IDX] - BASE, v[IDX], last, SPEED if moving else 0.0, np.zeros(12)
        ]
        last = (gait if moving else idle)(x)
        goal = HOME.copy()
        goal[9] = -np.pi / 36
        goal[IDX] += last * 0.9 * 7.4 / p.vin
        prev = filter_targets(goal, prev, True)
        p.advance(prev, 200)
    path = np.array(path)
    origin = min(pre, t)
    route = track(path[origin:, :2], path[origin:, 3:7])
    end = min(ticks, len(route) - 1)
    s = {
        "arm": arm,
        "seed": seed,
        "ticks": ticks,
        "active_ticks": end,
        "stop": off or "complete",
        "distance_cm": round(route[end, 0] * 100, 2),
        "side_cm": round(route[end, 1] * 100, 2),
        "yaw_deg": round(route[end, 2], 2),
        "tilt_deg": round(float(max(angles)), 2),
        "peak_ma": round(float(max(ma)), 1),
        "finish_cm": round(route[-1, 0] * 100, 2),
    }
    if floor_contacts:
        s["wood_touch"] = any(wood > 0 for wood, _ in floor_contacts[pre:])
        s["wood_finish"] = bool(
            off is None
            and all(wood == 2 and mat == 0 for wood, mat in floor_contacts[-10:])
        )

    return s


def case(job):
    stage, surface, name, arm, seed, reference, original_reset = job
    c = Dynamics(**json.loads((DATA / "mat-fit.json").read_text())[stage])
    p = scene(original_reset)
    p.start_x = {"mat": 0.0, "wood": 1.75, "edge": 1.15}[surface]
    try:
        s = rollout(p, *start(name), c, arm, seed, reference)
    finally:
        p.start_x = 0
    return dict(stage=stage, surface=surface, name=name, **s)


def summarize(cases):
    rows = []
    for stage, surface, arm in dict.fromkeys(
        (r["stage"], r["surface"], r["arm"]) for r in cases
    ):
        batch = [
            r
            for r in cases
            if (r["stage"], r["surface"], r["arm"]) == (stage, surface, arm)
        ]
        ok = [r for r in batch if r["stop"] == "complete"]
        success = [r for r in ok if r["distance_cm"] > 2]
        median = float(np.median([r["distance_cm"] for r in ok])) if ok else None
        row = {
            "stage": stage,
            "surface": surface,
            "arm": arm,
            "total": len(batch),
            "complete": len(ok),
            "forward": len(success),
            "cm": median,
        }
        if surface == "edge":
            row.update(
                touched_wood=sum(r["wood_touch"] for r in batch),
                both_on_wood=sum(r["wood_finish"] for r in batch),
            )
        print(
            f"{stage:6} {surface:5} {arm:8} {len(success):2}/{len(batch)} forward, {len(ok)} completed, median {median} cm"
        )
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--factory",
        type=Path,
        help="Opt into the published A/B protocol with stock balance and a factory baseline",
    )
    parser.add_argument(
        "--initial",
        action="store_true",
        help="Also score the starting constants. In scalar mode include a run with the sine drive disabled.",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Run the frozen scalar comparison on a second seed set",
    )
    parser.add_argument(
        "--original-reset",
        action="store_true",
        help="Replay the historical mat penetration and mat-only support estimate",
    )
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare every rounded row with the saved report on the reference machine",
    )
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    print("Original reset" if args.original_reset else "Corrected reset")
    arms = ["factory", "math"] if args.factory else ["scalar"]
    if args.initial:
        arms += ["initial"] if args.factory else ["start", "no_drive"]
    reports = ["comparison"] if args.factory else ["scalar"]
    if args.initial:
        reports.append("initial" if args.factory else "ablation")
    seeds = [None, *range(9281, 9289)]
    if args.fresh:
        if args.factory or args.initial:
            parser.error("--fresh is a separate scalar-only test")
        arms = ["scalar", "no_drive"]
        seeds = list(range(431501, 431513))
        reports = ["fresh"]
    jobs = list(
        product(
            ["before", "after"],
            ["mat", "wood", "edge"],
            ["live15", "live16", "live22"],
            arms,
            seeds,
            [args.factory],
            [args.original_reset],
        )
    )
    with ProcessPoolExecutor(args.jobs) as pool:
        cases = list(pool.map(case, jobs, chunksize=3))
    doc = {"summary": summarize(cases), "runs": cases}
    if args.output:
        with args.output.open("x") as f:
            json.dump(doc, f, indent=2)
    if args.check:
        directory = DATA if args.original_reset else DATA / "reviewed"
        checked = set()
        for name in reports:
            stored = json.loads((directory / f"{name}.json").read_text())
            allowed = {r["arm"] for r in stored["summary"]}
            if (
                not allowed
                or checked.intersection(allowed)
                or not allowed.issubset(arms)
            ):
                raise ValueError(f"Unexpected controller list in {name}.json")
            checked.update(allowed)
            for k in ["runs", "summary"]:
                current = [r for r in doc[k] if r["arm"] in allowed]
                if len(stored[k]) != len(current):
                    raise ValueError(f"Missing or extra {k} in {name}.json")
                if stored[k] != current:
                    n = sum(a != b for a, b in zip(stored[k], current, strict=True))
                    raise ValueError(
                        f"{n} {k} differ from {name}.json. Check versions and platform."
                    )
            print(f"{len(stored['runs'])} cases matched {name}.json")
        if checked != set(arms):
            raise ValueError("Missing controller results")


if __name__ == "__main__":
    main()
