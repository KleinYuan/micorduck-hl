"""Offline copy of the original hardware supervisor. Returns decisions only."""

import math

VX = 0.18


def check(test, info):
    if not test:
        raise RuntimeError(info)


def tilt(s):
    return math.degrees(math.acos(max(-1, min(1, -s["safety"]["gravity"][2]))))


def peak(s):
    return max(map(abs, s["currents_ma"]))


def speed(s):
    return math.hypot(*s["imu"]["gyro"])


def still(s):
    return max(map(abs, s["move"]["requested"] + s["move"]["applied"])) < 0.001


def extended(s):
    # A vertical IMU also occurs mid-roll while the neck is still folded.
    q = s["joints"]
    return abs(q[5]) < 0.78 and max(abs(q[3]), abs(q[13])) < 0.65


class Cycle:
    def __init__(self, walk_seconds=10, *, soft_stop=False):
        self.soft_stop = soft_stop
        check(walk_seconds in (0, 1, 10), "unsupported walk duration")
        self.walk_seconds = walk_seconds
        self.phase = "recover"
        self.at = 0
        self.stable = None
        self.current = [0] * 15
        self.stall = [0] * 15
        self.origin = None
        self.prev = None

    def joints_ok(self, q):
        return max(map(abs, q)) <= 2.95

    def interlock(self, s, t):
        m = s["policy"]
        w = speed(s)
        if self.prev is not None and not (0 < t - self.prev < 0.105):
            return "abort", "sensor gap"
        self.prev = t
        for k, b in enumerate(s["currents_ma"]):
            self.current[k] = self.current[k] + 1 if abs(b) > 740 else 0
            self.stall[k] = (
                self.stall[k] + 1
                if self.current[k] and abs(s["velocities"][k]) < 0.6
                else 0
            )
        if (
            peak(s) > 1100
            or max(self.current) >= 8
            or max(self.stall) >= 4
            or max(self.current[5:9]) >= 4
        ):
            return "abort", "current"
        if (
            s["loop"]["hz"] < 43
            or s["safety"]["picked_up"]
            or w > 15
            or not self.joints_ok(s["joints"])
            or m
            not in ("held", "homing", "walk", "limp_pose", "limp_fall", "rise", "sit")
            or (m == "held" and t > 0.45)
            or t > 50
        ):
            return "abort", "motion interlock"
        if not all(
            math.isfinite(v)
            for row in [
                s["joints"],
                s["velocities"],
                s["safety"]["gravity"],
                s["imu"]["gyro"],
                s["currents_ma"],
                s["odom"]["position"],
                [s["odom"]["yaw"]],
                s["move"]["applied"],
                s["move"]["requested"],
            ]
            for v in row
        ):
            return "abort", "nonfinite"

    def update(self, s, t):
        stop = self.interlock(s, t)
        if stop:
            return stop
        m = s["policy"]
        z = s["odom"]["position"][2]
        a = tilt(s)
        w = speed(s)
        for key in ["requested", "applied"]:
            u = s["move"][key]
            if (
                abs(u[1]) > 0.001
                or abs(u[2]) > 0.001
                or not -0.001 <= u[0] <= VX + 0.001
            ):
                return "abort", "outside command"
        elapsed = t - self.at
        if self.phase in ("walk", "brake"):
            x, y = s["odom"]["position"][:2]
            dx = x - self.origin[0]
            dy = y - self.origin[1]
            along = math.cos(self.yaw) * dx + math.sin(self.yaw) * dy
            cross = -math.sin(self.yaw) * dx + math.cos(self.yaw) * dy
            turn = math.remainder(s["odom"]["yaw"] - self.yaw, 2 * math.pi)
            if (
                m != "walk"
                or a > 25
                or z < 0.08
                or s["safety"]["fallen"]
                or along < -0.08
                or along > 1.55
                or abs(cross) > 0.4
                or abs(turn) > 0.68
            ):
                return "abort", "walking envelope"
        if self.phase == "recover":
            if not still(s):
                return "abort", "external command"
            if self.stable is None and t > 14:
                return "abort", "recovery timeout"
            if t > 24:
                return "abort", "stand timeout"
            ok = m == "walk" and a < 13 and 0.093 < z < 0.16 and w < 2.0 and extended(s)
            if (
                self.stable is not None
                and t - self.stable > 2
                and (m != "walk" or a > 25)
            ):
                return "abort", "lost stand"
        elif self.phase == "walk":
            if elapsed > 0.4 and s["move"]["requested"][0] < VX - 0.002:
                return "abort", "drive interrupted"
            brake_early = self.soft_stop and (
                abs(turn) > 0.52 or abs(cross) > 0.30 or along > 1.25
            )
            if elapsed < self.walk_seconds and not brake_early:
                return "move", VX
            self.phase = "brake"
            self.at = t
            self.stable = None
            return "move", 0.0
        elif self.phase == "brake":
            if elapsed > 4:
                return "abort", "stop timeout"
            ok = still(s) and a < 13 and 0.093 < z < 0.16 and w < 2.0 and extended(s)
        else:
            if elapsed > 14 or (elapsed > 0.5 and m != "sit") or a > 40 or not still(s):
                return "abort", "sit timeout or tilt"
            ok = (
                m == "sit"
                and a < 23
                and w < 0.5
                and 0.025 < z < 0.087
                and s["joints"][3] > 0.9
                and s["joints"][13] < -0.9
            )
        self.stable = (t if self.stable is None else self.stable) if ok else None
        if self.stable is None or t - self.stable < (
            1.5 if self.phase == "brake" else 10.0
        ):
            return "wait", None
        self.at = t
        self.stable = None
        if self.phase == "recover":
            if self.walk_seconds == 0:
                self.phase = "seat"
                return "sit", None
            self.phase = "walk"
            self.origin = s["odom"]["position"][:2]
            self.yaw = s["odom"]["yaw"]
            return "move", VX
        if self.phase == "brake":
            self.phase = "seat"
            return "sit", None
        return "release", "seated hold complete"
