"""Isolated, resettable MuJoCo/BAM test fixture for recorded starts."""

import io
from contextlib import redirect_stdout
from dataclasses import dataclass

import numpy as np

from .physics import mj, robot
from .signals import NAMES, STEP, VEL, grav
from .surfaces import SURFACES


@dataclass(frozen=True)
class Setting:
    kp: float = 200
    lag: int = 4  # 5 ms units
    limit: float | None = None
    friction: float = 1
    viscous: float = 1
    arm: float = 1
    mass: float = 1
    head: float = 1
    surface: str = "yoga_mat"
    widening: float = 0
    sensors: bool = False
    contact: float = 1
    grip: float = 0.5
    # Stress only. Fixed per-episode encoder bias, gyro line and packet jitter.
    bias: float = 0
    vibration: float = 0
    jitter: bool = False
    packet_hold: int = 0
    voltage: float = 0


class Plant:
    sensor_params = None

    def __init__(self, *, edge_height=None, scene_hook=None, original_reset=False):
        self.original_reset = original_reset
        with redirect_stdout(io.StringIO()):
            m, d, b = robot(edge_height=edge_height, scene_hook=scene_hook)
        self.edge_height = edge_height
        self.floor_ids = (0,) if edge_height is None else (0, m.geom("far_floor").id)
        self.start_x = 0.0
        self.m, self.d, self.b = m, d, b
        if list(b.actuator) != NAMES or m.opt.timestep != 0.005:
            raise ValueError("Wrong motor order or simulation time step")
        self.qid = b.qpos_indexes
        self.vid = b.dof_indexes
        self.base = {
            k: getattr(m, k).copy()
            for k in (
                "body_mass",
                "body_inertia",
                "dof_armature",
                "jnt_range",
                "dof_damping",
                "dof_frictionloss",
                "geom_solref",
            )
        }
        self.group = [
            m.body(s).id for s in ("bottom_head_shell", "jaw", "yaw_bearing_surface")
        ]
        self.feet = [m.site(s + "_foot").id for s in ("left", "right")]
        self.cfg = None

    def configure(self, c):
        m, d, b = self.m, self.d, self.b
        if c == self.cfg:
            return
        self.cfg = c
        for k, a in self.base.items():
            getattr(m, k)[:] = a
        m.body_mass[:] *= c.mass
        m.body_inertia[:] *= c.mass
        m.body_mass[self.group] *= c.head
        m.body_inertia[self.group] *= c.head
        m.dof_armature[:] *= c.arm
        m.jnt_range[1:] += np.array([-1, 1]) * c.widening
        SURFACES[c.surface].apply(m, c.grip)
        m.geom_solref[1:, 0] *= c.contact
        mj.mj_setConst(m, d)
        b.model.actuator.max_current = c.limit

    def reset(self, r, k, c, seed=None):
        self.configure(c)
        m, d, b = self.m, self.d, self.b
        m.dof_frictionloss[:] = self.base["dof_frictionloss"]
        m.dof_damping[:] = self.base["dof_damping"]
        mj.mj_resetDataKeyframe(m, d, m.key("STAND").id)
        d.qpos[0] = self.start_x
        d.qpos[self.qid] = r.q[k]
        d.qpos[3:7] = r.quat[k]
        mj.mju_normalize4(d.qpos[3:7])
        d.qpos[2] = 0.005
        mj.mj_forward(m, d)

        def place_above_floor():
            depths = [
                -hit.dist
                for hit in d.contact
                if any(i in self.floor_ids for i in hit.geom)
            ]
            if not depths:
                raise ValueError("No supporting surface at this start pose")
            d.qpos[2] += max(depths) + 0.0003

        place_above_floor()
        if not self.original_reset:
            # Deep initial intersections can miss a thin mat. Probe again near
            # the surface so the uppermost support sets the 0.3 mm clearance.
            d.qpos[2] -= 0.003
            mj.mj_forward(m, d)
            place_above_floor()
        d.qvel[3:6] = r.gyro[k]
        d.qvel[self.vid] = r.v[k]
        mj.mj_forward(m, d)
        self.vin = r.volts + c.voltage
        b.model.actuator.vin = self.vin
        b.reset(d.qpos)
        b.last_ts = 0
        self.history = [
            (r.cmd[a], r.gain[a]) for a in range(k - 3, k) for _ in range(4)
        ]
        self.sensors = [np.r_[r.gyro[j], grav(r.quat[j])] for j in (k - 2, k - 1)]
        self.previous_q = r.q[k]
        self.previous_dq = (r.q[k] - r.q[k - 1]) * 50
        self.previous_v = r.v[k]

        self.t = 0
        rng = np.random.default_rng(seed or 0)
        self.bias = rng.uniform(-c.bias, c.bias, 15)
        self.wave = rng.uniform(0, np.pi * 2, 3)
        self.hz = rng.uniform(8, 21)
        self.lags = rng.integers(-1, 2, 1300) if c.jitter else np.zeros(1300, int)
        self.queue = []
        self.active = self.history[-max(1, c.lag)]
        for a in range(-2, 0):
            if 4 * a + c.lag >= 0:
                self.queue.append((4 * a + c.lag, r.cmd[k + a], r.gain[k + a]))

    def imu(self):
        return self.d.qvel[3:6].copy(), grav(self.d.qpos[3:7])

    def sense(self):
        d = self.d
        q = d.qpos[self.qid]
        gyro, g = self.imu()
        if not self.cfg.sensors:
            return q, d.qvel[self.vid], gyro, g
        q = q + self.bias
        gyro += self.cfg.vibration * np.sin(
            2 * np.pi * self.hz * self.t / 50 + self.wave
        )
        gyro = np.round(gyro / np.deg2rad(0.0175)) * np.deg2rad(0.0175)
        self.sensors.append(np.r_[gyro, g])
        z = np.median(self.sensors[-3:], axis=0)
        q = np.round(q / STEP) * STEP
        dq = (q - self.previous_q) * 50
        a, b, c = self.sensor_params["velocity"]
        v = np.round((a * dq + b * self.previous_dq + c * self.previous_v) / VEL) * VEL
        self.previous_q, self.previous_dq, self.previous_v = q, dq, v
        return q, v, z[:3], z[3:]

    def integrate(self, tick, ticks, kp):
        m, d, b, c = self.m, self.d, self.b, self.cfg
        friction = getattr(self, "friction", c.friction)
        for j in range(ticks):
            while self.queue and tick + j >= self.queue[0][0]:
                _, goal, level = self.queue.pop(0)
                self.active = (goal, level)
            goal, level = self.active
            b.q_target[:] = goal
            b.model.actuator.kp = kp * level / 200
            b.update()
            if level == 0 and getattr(self, "open_circuit", False):
                # BAM's zero-gain target still produces back-EMF braking.
                # In a real torque-off state there is no commanded motor torque.
                d.ctrl[b.act_indexes] = 0.0
                b._prev_motor_torque.fill(0.0)
            m.dof_frictionloss[self.vid] *= friction
            m.dof_damping[self.vid] *= c.viscous
            mj.mj_step(m, d)
