# MicroDuck walking with Heuristic Learning

A walking experiment for [the real-world Heuristic Learning challenge](https://x.com/Trinkle23897/status/2138731170716414161). The goal is to walk a small biped across a yoga mat and onto wood using inspectable feedback rules.

[![Trial 15 in nominal MuJoCo, calibrated MuJoCo and on the real robot](media/trial15.gif)](media/trial15.mp4)

[Watch the robot comparison](media/trial15.mp4) · [Watch the original factory vs math simulation](media/simulation.mp4) · [Read the experiment log](EXPERIMENTS.md)

**Hardware.** The [earlier controller](archive/controller.py) drove the robot forward for 5.32 seconds. The command ended after about 30° of rightward turning. Encoders and the IMU indicated 17 alternating lifts. Onboard odometry estimated 73 cm of forward travel. None of the three long walks met the 10-second target.

**Simulation only.** In the [reviewed experiment](EXPERIMENTS.md#reviewed-simulation), removing the hip sine term increased short forward passes from 138 to 191 out of 216. A pass requires over 2 cm of travel and no guard stop through braking. The simpler gait finished with both feet on wood in **0 of 72** edge trials. The original gait did so once.

## How it walks

[walk.py](walk.py) is 2,054 bytes and imports only Python’s `math` module. At 50 Hz a 16-tick oscillator alternates the knees. A phase offset shifts weight sideways. Gravity and pitch rate correct the ankles and hips, while knee feedback adjusts leg bend. Each update bounds the requested angles and their distance from the measured joints. No neural network, stored gait table or optimizer runs in this controller.

![Factory network, walking equations, bounds and left hip pitch response surfaces](media/walking.png)

The figure shows the compact gait used in the A/B **simulation**, including its hip sine term. The 3,985-byte file is the exported arithmetic graph for valid observations. Python input validation and the simulator are separate. The 793,705-byte factory network covers more behaviors. The two plots show one two-dimensional slice of left hip pitch. [Recompute the plots’ values](EXPERIMENTS.md#reproduce-the-factory-comparison).

## Reproduce locally

Use Python 3.12. The first command tests the equations with the standard library alone. The remaining commands install the simulation and fetch pinned robot and actuator models. No robot connection is needed.

```sh
python3.12 -m unittest tests.test_walk
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sh setup.sh
python -m unittest discover -s tests
python -m sim.bench --fresh --check
python -m archive.verify
python -m sim.trial15
```

- `sim.bench` runs the two scalar variants in MuJoCo 4.1.0. It loads no factory network.
- `archive.verify` rebuilds the four historical walking files, checks their hashes and rescores the recorded walks.
- `sim.trial15` checks 270 samples per simulated track against the saved demo trajectories. The video also shows the real walk used for calibration.

The exact checks target the original Apple Silicon environment. Contact dynamics can diverge on other machines. Omit `--check` and add `--output my-runs.json` to inspect local results.

## Challenge status

This is a partial result. The real robot used an arithmetic controller with tables derived offline from factory model responses. The archived walking graphs use arithmetic and lookup operations. The release includes the observed graph hashes and numerical walk records, while the original service logs remain local. The compact gait has no such tables. Nine setup attempts stopped on current before timed A/B walking began. We have no qualifying series of ten randomized hardware runs on a single frozen controller.

[Controller details and outcomes](EXPERIMENTS.md) · [Test protocol](PROTOCOL.md) · [Per-run results](evidence/) · [Hardware supervisor](archive/supervisor.py)
