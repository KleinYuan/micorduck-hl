import numpy as np

NAMES = [
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "mouth",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
]
HEAVY = np.isin(np.arange(15), [2, 3, 5, 12, 13])
LEGS = [0, 1, 2, 3, 4, 10, 11, 12, 13, 14]
STEP = 2 * np.pi / 4096
VEL = 0.229 * 2 * np.pi / 60


def grav(quat):
    w, x, y, z = np.moveaxis(quat, -1, 0)
    return np.stack(
        [2 * (w * y - x * z), -2 * (w * x + y * z), 2 * (x * x + y * y) - 1], -1
    )


def tilt(g):
    return np.rad2deg(np.arccos(np.clip(-g[..., 2], -1, 1)))


class Guard:
    def __init__(self, legacy=False):
        self.legacy = legacy
        self.streak = np.zeros(15, int)
        self.rest = self.streak.copy()
        self.all = 0

    def step(self, ma, v):
        high = ma > 740
        self.streak = (self.streak + 1) * high
        self.rest = (self.rest + 1) * (high & (np.abs(v) < 0.6))
        self.all = (self.all + 1) if np.any(high) else 0
        if max(ma) > 1100 or (self.legacy and self.all >= 4):
            return int(ma.argmax())
        if not self.legacy:
            hit = (self.streak >= 8) | (self.rest >= 4)
            hit[5:9] |= self.streak[5:9] >= 4
            if np.any(hit):
                return int(np.flatnonzero(hit)[0])
        return None


def model(x, par):
    # Approximate unsigned bus current, including duty, back EMF and sample phase.
    floor, a, b, d, lag, power, cap = par[:7]
    e, prev, w = np.moveaxis(x, -1, 0)
    diff = np.clip((1 - lag) * e + lag * prev, -cap, cap)
    speed = w
    moving = floor + (a + b * np.abs(diff) ** power) * np.abs(diff - d * speed)
    if len(par) == 10:
        # At dwell the measured duty/current law is quadratic. Fade back to
        # the moving fit outside the quiet band, including abrupt goal writes.
        base, linear, quadratic = par[7:]
        stationary = base + linear * np.abs(diff) + quadratic * diff**2
        w = np.clip(2 - np.abs(speed) / 0.12, 0, 1) * np.clip(
            2 - np.abs(e - prev) / 0.02, 0, 1
        )
        moving += w * (stationary - moving)
    return np.minimum(1030, moving)
