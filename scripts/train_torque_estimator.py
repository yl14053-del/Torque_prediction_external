#!/usr/bin/env python3
"""Train on scene_*/robot_*.npz files produced by the task collector."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from torque_estimation.train import main

if __name__ == "__main__":
    main()
