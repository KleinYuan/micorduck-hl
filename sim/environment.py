"""One physical model for all experiments. Only observations and inputs vary by run."""

import json
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from . import DATA, check_version
from .plant import Plant, Setting, mj
from .signals import HEAVY, NAMES, grav


@dataclass(frozen=True)
class Dynamics(Setting):
    heavy_scale: float = 1
    velocity_mix: float = 0
    contact_speed: float = 0
    sag: float = 0.10
    envelope: bool = False
    alignment_scale: float = 0
    neck_friction: float = 1
    neck_gain: float = 1
    trunk_x: float = 0
    ankle_offset: float = 0
    hip_offset: float = 0
    dof_friction: bool = False
    leg_gain_skew: float = 0
    ankle_skew: float = 0
    hip_skew: float = 0


class Environment(Plant):
    def __init__(
        self,
        profile=None,
        *,
        intervals=None,
        edge_height=None,
        far_surface=None,
        measured_start=False,
        open_circuit=False,
        scene_hook=None,
        original_reset=False,
    ):
        check_version()
        self.measured_start = measured_start
        self.open_circuit = open_circuit
        self._nominal_range = None
        if (edge_height is None) != (far_surface is None):
            raise ValueError("specify both edge height and far surface")
        self.far_surface = far_surface
        super().__init__(
            edge_height=edge_height,
            scene_hook=scene_hook,
            original_reset=original_reset,
        )
        self.intervals = (
            None if intervals is None else np.asarray(intervals, dtype=float).copy()
        )
        if self.intervals is not None and (
            self.intervals.ndim != 1
            or not self.intervals.size
            or not np.all((0 < self.intervals) & (self.intervals <= 0.1))
        ):
            raise ValueError("Expected a nonempty packet schedule in seconds")
        self.profile = profile or json.loads((DATA / "plant.json").read_text())
        if self.profile["joints"] != NAMES or self.profile["engine"] != "4.1.0":
            raise ValueError("Calibration does not match the simulator")
        self.sensor_params = self.profile["sensors"].copy()
        with np.load(DATA / "noise.npz", allow_pickle=False) as z:
            self.sensor_params["rest"] = z["rest"]
        self.default = Dynamics(**self.profile["dynamics"])
        self.joint_ids = list(self.b.joint_indexes)
        self.base.update({k: getattr(self.m, k).copy() for k in ("body_ipos", "qpos0")})
        self.configure(self.default)

    def configure(self, c):
        if self.cfg == c:
            return
        super().configure(c)
        if self.far_surface is not None:
            from .surfaces import SURFACES

            SURFACES[self.far_surface].apply(self.m, c.grip, name="far_floor")
        # BAM caches qpos and dof addresses in __init__. Its update uses this
        # remaining lookup only for mjCNSTR_FRICTION_DOF constraint IDs.
        self.b.joint_indexes = list(self.vid) if c.dof_friction else self.joint_ids
        self.kp = np.where(HEAVY, c.heavy_scale, 1.0) * c.kp
        self.kp[5] *= c.neck_gain
        self.kp[:5] *= 1 + c.leg_gain_skew
        self.kp[10:] *= 1 - c.leg_gain_skew
        self.friction = np.full(15, c.friction, dtype=float)
        self.friction[5] *= c.neck_friction
        self.m.body_ipos[1, 0] += c.trunk_x
        self.m.qpos0[self.qid[[4, 14]]] = [c.ankle_offset, -c.ankle_offset]
        self.m.qpos0[self.qid[[2, 12]]] = [c.hip_offset, -c.hip_offset]
        # Opposite pitch axes. Common signed encoder errors make the two
        # physical leg angles differ. Defaults preserve the 59-log baseline.
        self.m.qpos0[self.qid[[4, 14]]] += c.ankle_skew
        self.m.qpos0[self.qid[[2, 12]]] += c.hip_skew
        self.rotation = np.array([1.0, 0, 0, 0])
        mj.mju_quatIntegrate(
            self.rotation,
            np.array(self.profile["alignment"]["rotvec"]),
            float(c.alignment_scale),
        )
        self.mount = np.empty((3, 3))
        mj.mju_quat2Mat(self.mount.ravel(), self.rotation)
        self.b.vin_drop_gain = c.sag
        if c.envelope:
            lo, hi = np.array(self.profile["excursions"])
            m = self.m
            j = m.dof_jntid[self.vid]
            m.jnt_range[j, 0] = np.minimum(m.jnt_range[j, 0], lo)
            m.jnt_range[j, 1] = np.maximum(m.jnt_range[j, 1], hi)
        self._nominal_range = self.m.jnt_range.copy()
        mj.mj_setConst(self.m, self.d)

    def orientation(self):
        v = np.empty(4)
        mj.mju_mulQuat(v, self.d.qpos[3:7], self.rotation)
        return v

    def imu(self):
        return self.d.qvel[3:6] @ self.mount, grav(self.orientation())

    def reset(self, r, k=None, c=None, seed=None):
        """Initialize from the last four packets, left padded at startup."""
        k = r.p if k is None else k
        c = c or self.default
        if not 0 <= k < len(r.q):
            raise IndexError(k)
        ix = np.maximum(0, np.arange(k - 3, k + 1))
        a = SimpleNamespace(
            **{n: getattr(r, n)[ix] for n in ("q", "v", "cmd", "gyro", "quat", "gain")}
        )
        a.volts = r.volts if r.volts is not None else self.profile["default_voltage"]
        # A held packet's goal is stale. Firmware latches the current angles at enable.
        if k <= r.p + 2:
            a.cmd[ix < r.p] = r.q[r.p] if k >= r.p else r.q[k]
            a.gain[ix < r.p] = r.gain[k] if k < r.p else r.gain[r.p]
        self.configure(c)
        if self.measured_start:
            # A passively folded joint can rest beyond its nominal MJCF stop.
            # Do not inject a constraint impulse at reset. Never use future
            # excursions, change actuator targets or carry this across resets.
            limits = self.m.jnt_range
            limits[:] = self._nominal_range
            j = self.m.dof_jntid[self.vid]
            limits[j, 0] = np.minimum(limits[j, 0], a.q[-1])
            limits[j, 1] = np.maximum(limits[j, 1], a.q[-1])
        if c.alignment_scale:
            inv = self.rotation * np.array([1.0, -1, -1, -1])
            mj.mju_mulQuat(a.quat[-1], r.quat[k], inv)
            a.gyro[-1] = self.mount @ r.gyro[k]
        super().reset(a, 3, c, None)
        self.elapsed = 0.0
        self.tick = 0
        self.rng = np.random.default_rng(seed) if seed is not None else None
        self.err = (a.cmd[-2] - a.q[-1]) * a.gain[-2] / 200 * self.vin / 7.6
        if k and c.velocity_mix and getattr(r, "measured_v", True):
            self.d.qvel[self.vid] += c.velocity_mix * (self.previous_dq - a.v[-1])
        if c.contact_speed:
            self._support_velocity(c.contact_speed)
        self.ma = np.zeros(15)
        self._noise_start = (
            0
            if self.rng is None
            else int(self.rng.integers(len(self.sensor_params["rest"])))
        )
        self._observation = None

    def _support_velocity(self, weight):
        # Estimate free-base velocity under a near-stationary lowest contact.
        m, d = self.m, self.d
        mj.mj_forward(m, d)
        d.qpos[2] -= 0.003
        mj.mj_forward(m, d)
        jac = np.empty((3, m.nv))
        vel = []
        floors = self.floor_ids[:1] if self.original_reset else self.floor_ids
        for hit in d.contact:
            a, b = hit.geom
            if a not in floors and b not in floors:
                continue
            other = b if a in floors else a
            mj.mj_jac(m, d, jac, None, hit.pos, m.geom_bodyid[other])
            vel.append(jac @ d.qvel)
        d.qpos[2] += 0.003
        if vel:
            d.qvel[:3] = -weight * np.clip(np.mean(vel, axis=0), -0.6, 0.6)
        mj.mj_forward(m, d)

    def sense(self):
        if self._observation is None:
            if self.rng is not None:
                sample = self.sensor_params["rest"][
                    (self.t + self._noise_start) % len(self.sensor_params["rest"])
                ]
                self.bias = np.asarray(sample[3:])
            q, v, w, g = super().sense()
            if self.rng is not None:
                w = w + sample[:3]
            self._observation = (q, v, w, g)
        return self._observation

    def advance(self, cmd, gain=200, dt=None):
        """Integrate to the nearest physics tick, carrying fractional time."""
        if dt is None and self.intervals is not None and self.t < len(self.intervals):
            dt = float(self.intervals[self.t])
        if dt is None:
            # Explicit dt always wins. Only seeded stress runs draw packet jitter.
            dt = (
                0.02
                if self.rng is None
                else self.rng.choice(self.sensor_params["packet_quantiles_ms"]) * 0.001
            )
        if not 0 < dt <= 0.1 or not np.isfinite(gain) or not 0 <= gain <= 400:
            raise ValueError("packet timing or gain")
        cmd = np.asarray(cmd, dtype=float)
        if cmd.shape != (15,) or not np.isfinite(cmd).all():
            raise ValueError("expected 15 finite joint goals")
        self.elapsed += dt
        end = round(self.elapsed / 0.005)
        self.queue.append((self.tick + self.cfg.lag, cmd.copy(), gain))
        self.integrate(self.tick, end - self.tick, self.kp)
        self.tick = end
        self.t += 1
        self._observation = None
