"""50 Hz timed walk. Pure scalar math. No model loader or other dependencies."""

from math import cos, isfinite, pi, sin

SPEED = 0.18
LIMITS = (0.44, 0.38, 1.57, 1.57, 1.57)
BOUNDS = LIMITS + (1.05, 1.57, 2.97, 0.44) + LIMITS
TUNING = (0.875, -0.039, 0.093, 0.633, 0.351, -0.079)


class Gait:
    def __init__(self, tuning=TUNING):
        self.tuning = tuple(tuning)
        if len(self.tuning) != 6 or not all(map(isfinite, self.tuning)):
            raise ValueError("Expected six finite gait constants")
        self.speed = self.amplitude = self.phase = 0

    def step(self, q, g, omega, forward):
        # Reject invalid measurements before advancing the clock or filters.
        if len(q) != 14 or not all(map(isfinite, (*q, g, omega, forward))):
            raise ValueError("Expected 14 joint angles and finite observations")
        if any(abs(x) > m + 1 for x, m in zip(q, BOUNDS)):
            raise ValueError("Encoder and joint bounds do not overlap")
        ratio, trim, swing, lift, sway, drive = self.tuning
        self.speed = 0.8 * self.speed + 0.2 * max(0, min(forward / SPEED, 1))
        a = self.amplitude = max(self.speed, self.amplitude - 0.05)
        self.phase = (self.phase + (a > 0.01)) % 16
        t = self.phase * pi / 8
        u = a * cos(t)
        e = 3 * (g - 0.035) + 0.35 * omega
        b = (q[3] - q[12]) / 2

        def leg(s):
            return (
                0,
                s * (-0.18 + 0.13 * a) + sway * a * cos(t - 0.3),
                s * (-0.43 - 0.01 * a + 1.3 * a * e) - swing * u + drive * a * sin(t),
                s * (-0.25 * (1 - a) - 0.6 * a * (b - 0.22)) + lift * u,
                s * (0.56 + (-0.089 + trim) * a + e),
            )

        targets = leg(1) + (0.28, 0.32, 0, 0) + leg(-1)

        def goal(x, target, m):
            def clip(v):
                return max(-m, min(m, v))

            y = clip(max(x - 1, min(x + 1, target)))
            return clip(x + ratio * (y - x))

        return tuple(goal(*args) for args in zip(q, targets, BOUNDS, strict=True))
