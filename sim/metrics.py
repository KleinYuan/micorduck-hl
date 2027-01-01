"""Projects free-base travel onto the initial heading, radians in and degrees out."""

import numpy as np

from .signals import grav, tilt


def yaw(q):
    w, x, y, z = q.T
    return np.unwrap(np.arctan2(2 * (w * z + x * y), 1 - 2 * (z * z + y * y)))


def track(xy, q):
    a = yaw(q)
    c, s = np.cos(a[0]), np.sin(a[0])
    return np.column_stack(
        (
            (xy - xy[0]) @ np.array([[c, -s], [s, c]]),
            np.rad2deg(a - a[0]),
            tilt(grav(q)),
        )
    )
