# What changed and what failed

## The scalar walk

The [scalar gait](walk.py) needs 14 joint angles in radians, the forward component of body-frame gravity, pitch rate in rad/s and a forward speed request in m/s. Pass a new observation every 20 ms. Start a new gait per trial. The 14 outputs are joint goals in radians.

Each leg is ordered hip yaw, hip roll, hip pitch, knee, ankle. Between the left and right legs come neck pitch, head pitch, head yaw and head roll. The mouth is separate. The Python gait rejects missing or nonfinite values and encoder readings incompatible with its angle limits. The caller must supply calibrated observations. This package does not drive motors.

```python
from walk import Gait

gait = Gait()
# Example upright measurement in the joint order above
q = (0, -.18, -.43, -.25, .56, .28, .32, 0, 0, 0, .18, .43, .25, -.56)
goals = gait.step(q, g=.035, omega=0., forward=.18)
```

The speed request saturates between 0 and 0.18. Amplitude rises with a first-order filter and falls by at most 0.05 per tick. The phase advances above 0.01 amplitude. A pitch error of `3(g − 0.035) + 0.35ω` changes both ankle and hip targets. The controller clips each goal to within 1 radian of the encoder, clips to joint limits, applies 87.5% of the error and clips again. The [adapter](sim/adapter.py) uses 7.5 V for action scaling because the slot has no voltage channel.

### Original development runs

1. **Initial gait.** The initial constants produced 150 tilt or height stops in 162 standalone simulations. During development we used short MuJoCo rollouts to screen changes to ankle trim, hip swing, knee lift, sway and a sine term on hip pitch. The search rewarded forward progress through braking and penalized drift, tilt, yaw and current. It used no gradients.
2. **Smaller excursions.** We reduced hip swing from 0.28 to 0.093, knee lift from 0.90 to 0.633 and sway from 0.40 to 0.351. Ankle trim became −0.039 and sine drive became −0.079. On the same standalone cases, forward passes rose from [10/162](evidence/ablation.json) to [109/162](evidence/scalar.json).
3. **Check the added term.** The video benchmark used stock balance after walking. With scalar control from the initial stand through braking, 31 of 53 failures were near the edge. Setting only the sine coefficient to zero yielded [140/162](evidence/ablation.json). We froze both variants and the [test protocol](PROTOCOL.md) before running the second seed set.

### Reviewed simulation

We found that the original height calculation could place the feet about 4.7 mm into the 5 mm mat. Its velocity estimate also ignored wood contacts. The [reset](sim/plant.py) now probes again close to the surface, aiming for 0.3 mm clearance. The [support estimate](sim/environment.py) uses contacts on both surfaces. The equations and scoring rules are unchanged.

| Surface | Original hip drive | Sine term removed |
|---|---:|---:|
| Mat | 51/72 | 63/72 |
| Wood | 56/72 | 72/72 |
| Near edge | 31/72 | 56/72 |
| **All forward passes** | **138/216** | **191/216** |
| Both feet contacting only wood for the final ten samples at the edge | 1/72 | 0/72 |

Among 216 matched cases, 58 changed from fail to pass and five changed from pass to fail. Among the 133 that passed both ways, median forward travel decreased from 5.57 to 4.08 cm. [All reviewed runs](evidence/reviewed/fresh.json) include failures. The [original frozen run](evidence/fresh.json) scored 144/216 and 189/216. The review reused the same seeds after the bug fix.

A forward pass requires over 2 cm of travel along the starting heading during 64 command ticks, followed by 50 ticks without a guard stop. The base starts 5 cm from the drop in the edge cases. Forward travel alone can include sliding. Edge completion counts contacts by foot, without measuring load. The same three upright starts and two physical profiles recur across 12 timing and sensor noise seeds.

The [reviewed development cases](evidence/reviewed/ablation.json) scored 10/162 for the initial constants and 139/162 with sine drive removed. The [tuned gait](evidence/reviewed/scalar.json) scored 111/162. Use `--original-reset` to reproduce the earlier reports.

```sh
python -m sim.bench --initial --check
python -m sim.bench --fresh --check
python -m sim.bench --fresh --original-reset --check
```

## What ran on hardware

The [video](media/trial15.mp4) uses revision 15 throughout. The right panel shows the camera recording with a tighter crop and a softened background. The full-speed and slow sections show the same attempt. [Hardware records](evidence/hardware.json) contain the four walks in this iteration series, their configurations, hashes and outcomes. Each `liveNN-walk.npz` includes the last standing sample and every walking packet. Horizontal positions and timestamps are relative to the recording. Yaw is in the onboard odometry frame. The raw camera feeds, host logs and deployment tools stay local.

| Trial | Main change | Drive time | Lifts | Forward odometry | Outcome |
|---|---|---:|---:|---:|---|
| 13 | Short command with yaw feedback | 0.94 s | 3 | 2.6 cm | One-second probe completed |
| 14 | Added hip roll tied to knee phase | 3.44 s | 11 | 24.6 cm | Stopped at 39° of heading drift |
| 15 | Added paired hip pitch correction and earlier braking | 5.32 s | 17 | 73.1 cm | Braked at 30° and sat |
| 16 | Changed roll-rate lead, steering trim and hip correction | 3.92 s | 14 | 65.6 cm | Tipped at the mat edge |

The long target required at least 9.8 s of continuous drive, over 20 cm forward, at least 16 alternating lifts in nine one-second windows and gaps under 1.1 s. All three long attempts failed. Trial 13 used a shorter command. We changed walking revisions three times in these four trials. There was no frozen zero-shot hardware cohort.

### Trace the walking path

- [Supervisor](archive/supervisor.py) requests 0.18 m/s forward and handles braking. From trial 15 it requests zero above 0.52 rad of turning, 30 cm lateral drift or 1.25 m forward. Current, tilt and heading limits can abort the walk. Recorded lateral and turn requests are zero.
- [Controller](archive/controller.py) combines four nearby affine approximations from 2,080 centers. It adds pitch feedback, shock damping, bounded gain compensation and steering. [The tables](archive/tables.npz) contain sampled actions and quantized local derivatives obtained offline from Pollen’s factory model. This dependency matters when judging challenge eligibility. The table-based controller and the scalar gait are separate implementations.
- [Exporter](archive/export.py) reconstructs the arithmetic graph required by the firmware. The revision 15 graph is 2,085,408 bytes. [Verification](archive/verify.py) matches the recorded SHA-256, checks operators, compares actions and state against NumPy, then replays stop decisions and scores each recording. The firmware handled sensor packing, odometry, motor I/O, filtering and voltage compensation. The recorded configuration reports pickup disabled and stock model directories masked. Checksums connect the exported files to the recorded identifiers. The release alone cannot independently attest to every service running on the robot.
- [Demo reconstruction](sim/trial15.py) restores the logged stand, then uses simulated sensor feedback with the measured forward command and packet timing. It does not replay joint targets during walking. The brake time comes from the recorded schedule. The 270 packets span 5.38 s, of which 5.32 s met the drive criterion. Lifts are kinematic estimates. Odometry can drift.

### Simulation gap

The historical film used the original reset and assumed a 6 mm mat. The original model predicted 37.5 cm forward and 14.8° left. Fitting the physical parameters to this same walk gave 72.3 cm and 30.1° right, against 73.1 cm and 29.8° right on the robot. Mean planar error fell from 15.5 to 4.8 cm. This measures reconstruction quality on the fit trial. [Tracks](evidence/tracks.npz) · [Parameters and hashes](evidence/trial15.json)

The newer [scene](sim/room.py) uses a 1.80 × 0.66 m mat, 5 mm high, over wood. The before profile already includes a 59-record calibration. The refit changed delay from 20 to 25 ms alongside actuator gain, joint offsets, IMU alignment and contact parameters. Mean planar RMSE on the nine fit windows fell from 2.72 to 1.18 cm. On seven separate check windows it rose from 3.03 to 3.57 cm. Both profiles remain in the tests. [Calibration windows](evidence/mat-fit.json)

## Reproduce the factory comparison

The [A/B video](media/simulation.mp4) shows the original reset and upright start 16 at fixed timing and half speed. The optional benchmark uses the factory network for one second before and after the 64-tick walking window in both arms. Only the timed walk changes. The standalone experiment above starts directly from the upright measurement and handles its own stop.

```sh
curl -fL 'https://huggingface.co/pollen-robotics/microduck-policies/resolve/9a27b7ae49d1d1fadfaeb8e0a4a783514319d8dc/velstand.onnx' -o velstand.onnx
python -m sim.adapter
python -m sim.slice velstand.onnx --csv hip.csv
python -m sim.bench --factory velstand.onnx --initial --check
python -m sim.bench --factory velstand.onnx --initial --original-reset --check
```

The factory file is hash-checked. The plot varies gravity and pitch rate over 2,091 inputs at neutral joints, zero previous action and full gait amplitude at phase zero. It samples one output channel.

The A/B benchmark covers three starts, three surfaces, two physical profiles and nine timing conditions. Both use a common network for balance outside the walking window.

| Forward passes | Initial equations | Tuned equations | Factory |
|---|---:|---:|---:|
| [Reviewed reset](evidence/reviewed/comparison.json) | [19/162](evidence/reviewed/initial.json) | 129/162 | 152/162 |
| [Original reset](evidence/comparison.json) | [12/162](evidence/initial.json) | 146/162 | 156/162 |

In the reviewed runs on the refitted physical profile, 0/27 tuned edge cases and 16/27 factory cases ended with both feet contacting only wood. [All nine hardware setup attempts](evidence/setup.json) stopped before either timed arm started. Hardware A/B success rates are undefined.

## Sources

[Pollen Robotics](https://github.com/pollen-robotics/microduck_rl/tree/5cb94acc14fdaeca0e0e2b20e076b18761db0aaf) supplied the robot model and the basis for the servo setup. The simulation uses [Rhoban BAM](https://github.com/Rhoban/bam/tree/7aa9bb8c2d6d926fb60972e3de121893a3d7d6ec). The rendered robot uses Pollen’s meshes with changed colors and floor materials under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The hardware tables derive from the [public motion models](https://huggingface.co/pollen-robotics/microduck-policies/tree/9a27b7ae49d1d1fadfaeb8e0a4a783514319d8dc). See the [attribution](archive/NOTICE) and [upstream license](archive/LICENSE).
