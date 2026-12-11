"""Reuse the release triangle-cover pruner; increase only its offline input reader limits."""

from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np


def prune_groups(root, old, meshes):
    from generate_spheres import balls
    from link_names import CAD_LINKS

    result = {}
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        tool = old / "verification/sphere_tools"
        shutil.copyfile(tool / "prune_cover.cc", tmp / "prune_cover.cc")
        (tmp / "cover_io.h").write_text(
            (tool / "cover_io.h")
            .read_text()
            .replace("16 * 1024 * 1024", "64 * 1024 * 1024")
            .replace("count > 250000", "count > 750000")
        )
        (tmp / "sphere_cover.cc").write_text(
            (tool / "sphere_cover.cc")
            .read_text()
            .replace("kMaxTriangles = 250000", "kMaxTriangles = 750000")
        )
        exe = tmp / "prune"
        subprocess.run(
            [
                "g++",
                "-O2",
                "-std=c++17",
                "-I/usr/include/eigen3",
                "-I" + str(tool / "include"),
                str(tmp / "prune_cover.cc"),
                str(tmp / "sphere_cover.cc"),
                "-lcrypto",
                "-ltinyxml2",
                "-o",
                str(exe),
            ],
            check=True,
        )
        for cad in [
            "shoulder_Link",
            "wrist_Link",
            "flange_Link",
            "suction_cup_Link",
            "solenoid_valve_Link",
            "cam_suction_bottom_link",
            "cam_suction_top_link",
        ]:
            name = CAD_LINKS.get(cad, cad)
            b = balls(root, name)
            if name == "cam_suction_top_link":
                b[:, :2] *= -1
            np.savetxt(tmp / "input", b, fmt="%.17g")
            subprocess.run(
                [
                    str(exe),
                    str(meshes / (cad + ".STL")),
                    str(tmp / "input"),
                    str(tmp / "output"),
                ],
                check=True,
            )
            out = np.loadtxt(tmp / "output", ndmin=2)
            if name == "cam_suction_top_link":
                out[:, :2] *= -1
            result[name] = out
    return result
