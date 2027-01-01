"""Hypothetical flat MuJoCo contact profiles, not laboratory material measurements."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Surface:
    low: float
    high: float
    time: float
    impedance: float
    width: float

    def apply(self, m, draw, *, name="floor"):
        floor = m.geom(name)
        # Give only the floor priority so lower friction than the feet is possible.
        floor.priority[0] = 1
        floor.solref[:] = (self.time, 1.0)
        floor.solimp[:] = (self.impedance, 0.95, self.width, 0.5, 2.0)
        floor.friction[0] = self.low + (self.high - self.low) * draw
        return float(floor.friction[0])


SURFACES = {
    "tile": Surface(0.30, 0.50, 0.012, 0.93, 0.0006),
    "wood": Surface(0.50, 0.80, 0.016, 0.90, 0.001),
    "rubber": Surface(1.0, 1.30, 0.019, 0.90, 0.0015),
    "carpet": Surface(0.70, 1.00, 0.026, 0.83, 0.003),
    "yoga_mat": Surface(1.05, 1.40, 0.032, 0.75, 0.004),
}
