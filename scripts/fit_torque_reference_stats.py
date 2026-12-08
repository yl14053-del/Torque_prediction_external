#!/usr/bin/env python3
"""Create fixed per-joint nominal-torque statistics from reference simulation NPZs."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from torque_estimation.normalization import reference_torque_stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-type", required=True, help="model ID, e.g. ur10e; not a config ID")
    parser.add_argument("--reference", type=Path, nargs="+", required=True,
                        help="NPZ recordings from the common reference simulation protocol")
    parser.add_argument("--std-floor-nm", type=float, default=1.0)
    parser.add_argument("--output", type=Path, required=True, help="new reference-statistics JSON")
    args = parser.parse_args()
    try:
        stats = reference_torque_stats(args.reference, args.std_floor_nm)
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(dict(format_version=1, robots={args.robot_type: stats}), stream, indent=2)
        stream.write("\n")
    print(f"{args.robot_type}: {stats['valid_frames']} valid reference frames -> {args.output}")


if __name__ == "__main__":
    main()
