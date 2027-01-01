"""Reconstruct both simulated panels. Feedback sees only simulated sensors after reset."""

import json

import numpy as np

from archive.verify import Graph

from . import BASE, DATA, HOME, start
from .environment import Dynamics
from .metrics import track
from .physics import IDX, filter_targets, mj
from .room import PRE, historical
from .signals import HEAVY, LEGS, Guard, model


def replay(config, cfg):
    r, k = start("trial15")
    p = historical(r.intervals)
    p.reset(r, k, Dynamics(**config))
    law = Graph(cfg)
    gain = cfg["gains"][0]
    pars = p.sensor_params["current"]
    guard = Guard()
    last = np.zeros(14)
    previous = r.q[k]
    cmd = r.cmd[k - 1]
    err = (cmd - previous) * r.gain[k - 1] / 200 * p.vin / 7.6
    poses = []
    for t, vx in enumerate(r.command):
        q, v, gyro, g = p.sense()
        if t == 0:
            q, v, gyro, g = r.q[k], r.v[k], r.gyro[k], r.g[k]
            p.previous_v = v
            ma = np.zeros(15)
        else:
            e = (cmd - q) * (gain / 200) * (p.vin / 7.6)
            x = np.stack([e, err, (q - previous) * 50], -1)
            ma = np.where(HEAVY, model(x, pars[1]), model(x, pars[0]))
            err = e
        if (
            guard.step(ma, v) is not None
            or max(abs(q)) > 2.95
            or np.linalg.norm(gyro) > 15
        ):
            raise RuntimeError(f"Motion guard at packet {t}")
        if t >= PRE:
            poses.append(p.d.qpos.copy())
        observation = np.r_[gyro, g, q[IDX] - BASE, v[IDX], last, vx, np.zeros(12)]
        last = law.step(observation)
        goal = HOME.copy()
        goal[9] = -np.pi / 36
        goal[IDX] += last * 0.9 * 7.4 / p.vin
        cmd = filter_targets(goal, cmd, True) if t else goal
        previous = q
        p.advance(cmd, gain)
    pose = np.array(poses)
    quat = np.empty_like(pose[:, 3:7])
    for sensed, body in zip(quat, pose[:, 3:7], strict=True):
        mj.mju_mulQuat(sensed, body, p.rotation)
    return track(pose[:, :2], quat), pose[:, p.qid][:, LEGS]


def main():
    report = json.loads((DATA / "trial15.json").read_text())
    cfg = json.loads((DATA / "hardware.json").read_text())["live15"]
    if report["sha256"]["walk.onnx"] != cfg["walk_sha256"]:
        raise ValueError("Mismatched walking graph digests")
    # Read reference telemetry only for scoring. The schedule stops when the robot braked.
    with (
        np.load(DATA / "tracks.npz", allow_pickle=False) as ref,
        np.load(DATA / "live15-walk.npz", allow_pickle=False) as z,
    ):
        r, _ = start("trial15")
        if np.any(r.command[:PRE]):
            raise ValueError("Unexpected motion in the warmup command")
        np.testing.assert_array_equal(r.command[PRE:], z["applied"][1:, 0])
        np.testing.assert_allclose(
            np.diff(z["time"][1:]), r.intervals[PRE:], atol=1e-12
        )
        real = track(z["position"][1:, :2], z["quat"][1:])
        np.testing.assert_allclose(real, ref["real"], atol=1e-9)
        for key in ["uncalibrated", "calibrated"]:
            row = report[key]
            path, legs = replay(row["config"], cfg)
            xy = np.linalg.norm(path[:, :2] - real[:, :2], axis=1).mean()
            rms = np.sqrt(np.mean(np.rad2deg(legs - z["joints"][1:, LEGS]) ** 2))
            print(
                f"{key:14} {100 * path[-1, 0]:5.1f} cm  yaw {path[-1, 2]:5.1f}°  mean planar error {100 * xy:4.1f} cm  leg RMS {rms:.1f}°"
            )
            np.testing.assert_allclose(path, ref[key], atol=1e-6)
            np.testing.assert_allclose(
                [xy, rms], [row["xy_mean_m"], row["leg_rms_deg"]], atol=1e-6
            )
        print(
            f"robot odometry {100 * real[-1, 0]:5.1f} cm  yaw {real[-1, 2]:5.1f}°  {len(real)} packets"
        )


if __name__ == "__main__":
    main()
