"""Physics only. Adapted from Pollen Robotics microduck_rl 5cb94ac,
scripts/infer_policy.py BAM setup (Apache-2.0). No policy or inference import.
"""

import sys

import mujoco as mj
import numpy as np

from . import ROOT

SOURCE = ROOT / "vendor" / "microduck_rl" / "src"
IDX = np.r_[0:9, 10:15]


def filter_targets(goal, previous, split):
    result = 0.7 * goal + 0.3 * previous
    if split:
        result[5:9] = 0.5 * (goal[5:9] + previous[5:9])
        result[9] = goal[9]
    return result


def robot(*, edge_height=None, scene_hook=None):
    for path in (ROOT / "vendor" / "bam", SOURCE):
        if str(path) not in sys.path:
            sys.path.insert(1, str(path))
    from bam.model import load_model
    from bam.mujoco import MujocoController
    from mjlab_microduck import bam_servos

    xml = SOURCE / "mjlab_microduck/robot/microduck/scene_allcollisions.xml"
    spec = mj.MjSpec.from_file(str(xml))
    if edge_height is not None:
        # World x=0 is the seam. Positive values step down off the mat.
        if not np.isfinite(edge_height) or abs(edge_height) > 0.025:
            raise ValueError("unsupported floor step")
        left = spec.geom("floor")
        left.type = mj.mjtGeom.mjGEOM_BOX
        left.size = [2.0, 3.0, 0.5]
        left.pos = [-2.0, 0.0, -0.5]
        spec.worldbody.add_geom(
            name="far_floor",
            type=mj.mjtGeom.mjGEOM_BOX,
            pos=[2.0, 0.0, -0.5 - edge_height],
            size=[2.0, 3.0, 0.5],
        )
    if scene_hook is not None:
        scene_hook(spec)
    axes = {joint.name: joint for joint in spec.joints}
    motors = []
    for motor in spec.actuators:
        name = getattr(motor.target, "name", str(motor.target))
        if not name.startswith("passive_"):
            motors.append((name, motor))
    primary = load_model(motor_name="xl330", model="m6")
    primary.actuator.kp = 200.0
    primary.actuator.vin = 8.2
    primary.actuator.max_current = None
    rules = ((r"(left|right)_hip_pitch|(left|right)_knee|neck_pitch", "xl330m288t-MG"),)
    carrier, models, _ = bam_servos.resolve_joint_models(
        [name for name, _ in motors], "xl330", "m6", rules, default_model=primary
    )
    carrier.actuator.kp = 200.0
    carrier.actuator.vin = 8.2
    carrier.actuator.max_current = None
    tau = max(8.2 * x.kt.value / x.R.value for x in models)
    for name, motor in motors:
        motor.set_to_motor()
        motor.forcelimited = True
        motor.forcerange = (-tau, tau)
        motor.ctrllimited = False
        motor.gear = [1.0, 0, 0, 0, 0, 0]
        axis = axes[name]
        axis.damping = np.zeros((3, 1))
        axis.frictionloss = 0.0
        axis.solref_friction = (-5.0e4, -2.0e2)
        axis.solimp_friction = (0.99, 0.9999, 0.001, 0.5, 2.0)
    bam_servos.vectorize_parameters(carrier, models)
    m = spec.compile()
    m.opt.timestep = 0.005
    d = mj.MjData(m)
    return (
        m,
        d,
        MujocoController(
            carrier, [a.name for _, a in motors], m, d, vin_drop_gain=0.1, vin_min=6.0
        ),
    )
