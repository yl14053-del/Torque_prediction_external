#!/usr/bin/env python3
"""Collect one robot configuration per scene, with three unloaded calibration passes before the task."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from torque_collect.cli import main


if __name__ == "__main__":
    sys.exit(main(default_mode="air_pick"))
