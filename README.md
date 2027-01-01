# MicroDuck walking with Heuristic Learning

A walking experiment for [Jiayi Weng’s real-world Heuristic Learning challenge](https://x.com/Trinkle23897/status/2138731170716414161). The goal is to walk a small biped across a yoga mat and onto wood using inspectable feedback rules.

[![Trial 15 in nominal MuJoCo, calibrated MuJoCo and on the real robot](media/trial15.gif)](media/trial15.mp4)

[Watch the robot comparison](media/trial15.mp4) · [Watch the factory vs math simulation](media/simulation.mp4) · [Read the experiment log](EXPERIMENTS.md)

**The robot walked for 5.32 seconds** with the [earlier controller](archive/controller.py). It made 17 alternating lifts and braked after turning 30° right. Onboard odometry estimated 73 cm of forward travel. We did not reach the 10-second goal.

**The compact gait is simulation-only.** [walk.py](walk.py) is 1,420 bytes and imports only Python’s `math` module. In a [frozen simulation test](PROTOCOL.md), removing one hip term raised short-walk passes from 144 to 189 out of 216. Steps covered less ground. Neither finished with both feet on wood in the edge test.

## How it walks

At 50 Hz a 16-tick oscillator alternates the knees. A phase offset shifts weight sideways. Gravity and pitch rate correct the ankles and hips, while knee feedback adjusts leg bend. Each update limits tracking error and joint travel. No neural network, stored gait table or optimizer runs in this controller.

![Factory network, walking equations, bounds and left hip pitch response surfaces](media/walking.png)

The figure shows the compact gait used in the A/B **simulation**, including its hip sine term. The 3,985-byte file is the arithmetic graph for the firmware interface. The 793,705-byte factory network covers more behaviors. The two plots show one two-dimensional slice of left hip pitch. [Recompute the plots’ values](EXPERIMENTS.md#reproduce-the-factory-comparison).

## Reproduce locally

Use Python 3.12. The first command tests the equations with the standard library alone. The remaining commands install the simulation and fetch pinned robot and actuator models. No robot connection is needed.

```sh
python3.12 -m unittest tests.test_walk
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sh setup.sh
python -m sim.bench --fresh --check
python -m archive.verify
python -m sim.trial15
```

- `sim.bench` runs the two scalar variants in MuJoCo 4.1.0. It loads no factory network.
- `archive.verify` rebuilds the four historical walking files, checks their hashes and rescores the recorded walks.
- `sim.trial15` checks both simulated tracks against all 270 samples in the demo. Calibration used the same walk.

The exact checks target the original Apple Silicon environment. Contact dynamics can diverge on other machines. Omit `--check` and add `--output my-runs.json` to inspect local results.

## Challenge status

This is a partial result. The real robot used an arithmetic controller with tables derived offline from factory model responses. Its walking loop ran without neural inference. The compact gait has no such tables. Nine setup attempts stopped on current before timed A/B walking began. We have no qualifying series of ten randomized hardware runs on a single frozen controller.

[Controller details and all outcomes](EXPERIMENTS.md) · [Test protocol](PROTOCOL.md) · [Per-run results](evidence/) · [Hardware supervisor](archive/supervisor.py)
