"""Finite mat over wood. The film used two different estimates of the yoga mat."""

from functools import lru_cache

import numpy as np

from .environment import Environment, mj

L, W, D = 1.8, 0.66, 0.005


def furnish(spec):
    mat = spec.geom("floor")
    mat.pos = [0.30, 0, -D / 2]
    mat.size = [L / 2, W / 2, D / 2]
    floor = spec.geom("far_floor")
    floor.pos = [0, 0, -0.5 - D]
    floor.size = [3, 3, 0.5]


@lru_cache
def scene(original_reset=False):
    return Environment(
        edge_height=D,
        far_surface="wood",
        scene_hook=furnish,
        original_reset=original_reset,
    )


MAT_CORNER = np.array([0.613, -0.021])
MAT_ANGLE = np.deg2rad(-40.0)
DROP = 0.006
PRE = 50


def historical(intervals):
    p = Environment(
        edge_height=DROP,
        far_surface="wood",
        intervals=intervals,
        original_reset=True,  # Reproduce the filmed trial exactly.
    )
    # Both runs use the same finite mat over wood. The corner and angle are
    # estimated from the video. The thickness is an assumption.
    m = p.m
    if list(m.bvh_nodeid[:3]) != [-1, 0, 1] or m.body_bvhnum[0] != 3:
        raise ValueError("Unexpected collision structure for the historical floor")
    a = MAT_ANGLE
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    m.geom_size[0] = [0.91, 0.305, DROP / 2]
    m.geom_pos[0, :2] = MAT_CORNER - rot @ m.geom_size[0, :2]
    m.geom_pos[0, 2] = -DROP / 2
    m.geom_quat[0] = [np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)]
    m.geom_pos[1, :2] = 0.0
    m.geom_size[1, :2] = [3.0, 3.0]
    # Update the two world-body collision leaves and their parent after resizing.
    m.geom_rbound[:2] = np.linalg.norm(m.geom_size[:2], axis=1)
    m.geom_aabb[:2, 3:] = m.geom_size[:2]
    m.bvh_aabb[1:3, :3] = m.geom_pos[:2]
    m.bvh_aabb[1:3, 3:] = m.geom_size[:2]
    m.bvh_aabb[1, 3:5] = abs(rot) @ m.geom_size[0, :2]
    m.bvh_aabb[0] = [0, 0, -0.5, 3, 3, 0.51]
    mj.mj_setConst(m, p.d)
    return p
