"""Numerical reference for the archived walking law. Tables hold local affine fits."""

from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache
def bank():
    keys = [
        "centers",
        "actions",
        "scales",
        "units",
        "slopes",
        "lower",
        "upper",
        "radius",
    ]
    with np.load(Path(__file__).with_name("tables.npz"), allow_pickle=False) as z:
        return tuple(z[k] for k in keys)


def law(x, rate=0.26):
    c, b, s, h, q, lo, hi, r = bank()
    z = x[:49].astype(float).copy()
    z[-1] = np.clip(z[-1], 0, 0.30)
    delta = (z - c) / s
    d = np.einsum("ij,ij->i", delta, delta)
    ix = np.argpartition(d, 3)[:4]
    w = 1 / (0.01 + d[ix]) ** 2
    # Cap the tangent correction in poorly covered states.
    limited = np.minimum(1.0, r / np.sqrt(np.maximum(1e-8, d[ix])))
    v = b[ix] + h[ix] * np.einsum("kij,kj->ki", q[ix], delta[ix] * limited[:, None])
    result = w @ v / w.sum()
    radius = np.array([1.06] * 5 + [0.75] + [1.06] * 8)
    result = np.clip(result, z[6:20] / 0.87 - radius, z[6:20] / 0.87 + radius)
    result[7] = np.clip(result[7], z[41] - rate, z[41] + rate)
    return np.clip(result, lo, hi)


WAVE = np.r_[0.0, 0.13 * np.sin(np.pi * np.arange(1, 11) / 11), 0.0]
ROLL = np.zeros(14)
ROLL[[1, 10]] = 1
PITCH = np.zeros(14)
PITCH[[4, 13]] = [1, -1]
LEGS = np.r_[np.ones(5), np.zeros(4), np.ones(5)]


# Tighter error envelope while rising and standing. Never bypass yaw slew.
RISE = np.array([0.9] * 5 + [0.64] + [0.85] * 3 + [0.9] * 5)


def bound_rise(a, x):
    q = x[6:20] / 0.87
    a = np.clip(a, q - RISE, q + RISE)
    a[7] = np.clip(a[7], x[41] - 0.26, x[41] + 0.26)
    return np.clip(a, *bank()[5:7])


class Controller:
    """Local feedback, pitch stabilization, compliance, turn integration and hip trims."""

    def __init__(self, gains):
        _, self.boost, self.neck, self.rate, history, *balance = gains
        if not history:
            raise ValueError("Walking feedback requires history")
        self.yaw_gain, self.sagittal, self.lateral = balance[:3]
        self.lead, self.trim, self.roll_gain = balance[3:6] or (0.0, 0.0, 15.0)
        self.hip_roll, self.center, self.hip_pitch = (balance[6:] + [0.0, 0.0, 0.0])[:3]
        self.turn = 0.0
        self.prev = None
        self.h = np.zeros(3)
        self.c = np.zeros(3)

    def base(self, x):
        a = law(x)
        wy, wz, shock = self.h
        k, brake, _ = self.c
        moving = x[48] > 0.01
        k = min(k + 1, 11) if moving else 0
        brake = 75 if moving else max(0, brake - 1)
        shock = max(
            0.92 * shock,
            np.clip((max(abs(x[1] - wy), abs(x[2] - wz)) - 0.1) / 0.3, 0, 1),
        )
        self.h = np.array([x[1], x[2], shock])
        self.c = np.array([k, brake, 0.0])
        if brake == 0:
            return bound_rise(a, x)
        if x[5] >= -0.95:
            return a
        a += (
            ROLL * WAVE[int(k)]
            + PITCH * np.clip(0.30 * x[3] + 0.04 * x[1], -0.10, 0.10)
        ) / 0.9
        q = x[6:20] / 0.87
        a += LEGS * 0.10 * shock * (q - a)
        radius = np.array([1.06] * 5 + [0.75] + [1.06] * 8)
        return np.clip(np.clip(a, q - radius, q + radius), *bank()[5:7])

    def step(self, x):
        if self.prev is not None and np.sum(np.abs(x[34:48])) > 1e-6:
            x = x.copy()
            x[34:48] = self.prev
        a = self.base(x)
        self.prev = a.copy()
        q = x[6:20] / 0.88
        weights = self.boost * LEGS
        weights[5:7] = [self.neck, self.neck * 0.5]
        a = np.clip(a + np.clip(weights * (a - q), -self.rate, self.rate), *bank()[5:7])
        if x[48] > 0.01 and x[5] < -0.95:
            self.turn = np.clip(self.turn - 0.02 * (x[:3] @ x[3:6]), -0.7, 0.7)
            correction = np.clip(
                self.yaw_gain * self.turn + self.trim, -0.12, 0.12
            ) * np.clip(
                self.roll_gain * (x[4] - self.center - self.lead * x[0]), -1.0, 1.0
            )
            a[0] += correction
            a[9] -= correction
            a = np.clip(a, *bank()[5:7])
            phase = np.clip(6.0 * (x[9] + x[18]), -1.0, 1.0)
            a = np.clip(
                a + ROLL * self.hip_roll * phase * np.clip(-6.0 * self.turn, -1.0, 1.0),
                *bank()[5:7],
            )
            phase = np.clip(6.0 * (x[8] + x[17]), -1.0, 1.0)
            a[[2, 11]] += self.hip_pitch * phase * np.clip(-6.0 * self.turn, -1.0, 1.0)
            a = np.clip(a, *bank()[5:7])
        else:
            self.turn = 0.0
        if self.c[1] == 0:
            weight = np.clip(6.0 * (-0.8 - x[5]), 0.0, 1.0)
            ankle = np.clip(self.sagittal * (x[3] + 0.10 * x[1]), -0.095, 0.095)
            hip = np.clip(self.lateral * (x[4] - 0.10 * x[0]), -0.075, 0.075)
            a = np.clip(a + weight * (ankle * PITCH + hip * ROLL), *bank()[5:7])
        return a
