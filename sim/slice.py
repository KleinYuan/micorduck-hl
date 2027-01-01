"""Recompute the illustration's left hip pitch surfaces using the optional factory file."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

from walk import SPEED, Gait

from . import BASE
from .adapter import FACTORY_SHA, MATH_SHA, Slot, V, build


def samples(file):
    stock = file.read_bytes()
    math = build().SerializeToString()
    if (sha256(stock).hexdigest(), sha256(math).hexdigest()) != (FACTORY_SHA, MATH_SHA):
        raise ValueError("The illustration requires the two pinned graphs")
    factory, scalar = Slot(stock), Slot(math)
    x = np.zeros(61)
    x[48] = SPEED
    for rate in np.linspace(-1.8, 1.8, 41):
        for gx in np.linspace(-0.20, 0.20, 51):
            x[1] = rate
            x[3] = gx
            x[5] = -np.sqrt(1 - gx * gx)
            scalar.phase = np.full((1, 1, 2), 15, dtype="f4")
            scalar.amp = np.ones((1, 1, 2), dtype="f4")
            policy = Gait()
            policy.phase = 15
            policy.speed = policy.amplitude = 1.0
            expected = (
                (policy.step(BASE, gx, rate, SPEED)[2] - BASE[2]) * V / (0.9 * 7.4)
            )
            a, b = factory(x)[2], scalar(x)[2]
            if not (abs(expected - b) < 4e-06):
                raise ValueError("Response grid disagrees with Python gait")
            yield gx, rate, a, b


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("factory", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    values = np.array(list(samples(args.factory)))
    print(f"{len(values)} points checked. Min and max normalized actions")
    for name, v in zip(("factory", "scalar"), values[:, 2:].T, strict=True):
        print(name, v.min(), v.max())
    if args.csv:
        with args.csv.open("x", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(["gravity_x", "pitch_rate_rad_s", "factory", "scalar"])
            writer.writerows(values)


if __name__ == "__main__":
    main()
