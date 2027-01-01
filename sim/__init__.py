"""Offline physics and evidence for the walking experiments."""

from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "evidence"
VENDOR = ROOT / "vendor"
BASE = np.array(
    [
        0,
        -0.0873,
        -0.4579,
        -0.0049,
        0.453,
        0.3491,
        0.3491,
        0,
        0,
        0,
        0.0873,
        0.4579,
        0.0049,
        -0.453,
    ]
)

HOME = np.insert(BASE, 9, 0.0)


def check_version():
    if (mj.__version__, mj.mj_versionString()) != ("4.1.0", "4.1.0"):
        raise RuntimeError("Install the pinned MuJoCo 4.1.0 packages")


def start(label):
    """Four packets through the starting instant. No future poses."""
    with np.load(DATA / f"{label}-start.npz", allow_pickle=False) as data:
        s = SimpleNamespace(**data)
    s.volts = float(s.volts)
    s.p = 0
    return s, 3
