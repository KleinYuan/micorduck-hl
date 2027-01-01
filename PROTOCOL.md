# Frozen scalar walk test

## Question

Does removing the hip sine term increase the number of short, upright forward walks? The change improved a development sweep. We freeze both variants and the rules here before testing a separate seed range.

- Reproduce the frozen run with `python -m sim.bench --fresh --original-reset --check` with the dependencies and robot model pinned in `requirements.txt` and `setup.sh`. Use the scalar Python gait for every tick. Both variants have the same 50 Hz target filter, servo model and stops.
- Compare `scalar` from `walk.py` with `no_drive`, which sets only the final tuning constant to zero. Each starts with a new gait state. Issue 0.18 m/s for 64 ticks and zero for 50 ticks.
- Cross three recorded upright starts, two physical parameter sets and three surfaces with 12 new packet timing and sensor noise seeds, 431501 through 431512. That gives 216 matched cases per variant. These share the same poses and geometry as development.
- Count a forward pass when travel along the initial heading at the end of the command exceeds 2.00 cm after rounding to 0.01 cm and the robot completes all ticks without a guard stop. Include all early stops in the denominator. Report each surface separately.
- Count an edge crossing separately when both feet contact only wood for the last ten samples and the trial completes. Do not infer a crossing from forward travel.

This test measures simulated short walks. It cannot establish real-world reliability or sustained walking.

## Review rerun

The simulator originally initialized some feet inside the mat and ignored wood contacts when estimating support velocity. Run `python -m sim.bench --fresh --check` to use the corrected reset with the same controller parameters, criteria and seeds. The rerun reuses known cases. Only the original experiment used these seeds for the first time.
