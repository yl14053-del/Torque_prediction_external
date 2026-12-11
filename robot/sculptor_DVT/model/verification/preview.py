"""Orthographic CAD and sphere views using the same pose and scale per row."""

from pathlib import Path
import argparse, sys, xml.etree.ElementTree as E
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib import colors

p = argparse.ArgumentParser()
p.add_argument("--repo", type=Path, required=True)
a = p.parse_args()
model = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(a.repo / "DVT_model_1110/verification"))
from generate_spheres import fk, balls, pose
from generate_collision import records

mesh = E.parse(model / "urdf/sculptor_collision.urdf").getroot()
s = E.parse(model / "urdf/sculptor_spheres.urdf").getroot()
q = np.deg2rad([0, -40, 150, 0, 20, 0])
frames = fk(s, q)
palette = {
    "suction_cup_link": "#126d79",
    "flange_link": "#d17c43",
    "cam_suction_bottom_link": "#4776af",
    "cam_suction_top_link": "#4776af",
    "solenoid_valve_link": "#a64246",
    "mast_link": "#6378a6",
    "wrist_link": "#80929b",
}


def shade(n, color):
    norm = np.linalg.norm(n, axis=1)
    light = np.array([0.35, -0.5, 0.79])
    intensity = 0.62 + 0.38 * np.abs(n @ light) / np.maximum(norm, 1e-18)
    return np.clip(np.asarray(colors.to_rgb(color)) * intensity[:, None], 0, 1)


u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 17), np.linspace(0, np.pi, 11))
grid = np.stack((np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)), axis=2)
ball_tri = np.concatenate(
    [
        np.stack([grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:]], axis=2).reshape(
            -1, 3, 3
        ),
        np.stack([grid[:-1, :-1], grid[1:, 1:], grid[:-1, 1:]], axis=2).reshape(
            -1, 3, 3
        ),
    ]
)


def project(ax, tool, spheres):
    view = np.array([0.95, -1.55, 1.25] if tool else [2.0, -2.8, 1.45])
    view /= np.linalg.norm(view)
    x = np.cross([0, 0, 1], view)
    x /= np.linalg.norm(x)
    y = np.cross(view, x)
    cam = np.stack([x, y, view], axis=1)
    tris = []
    shade_rgb = []
    for link in mesh.findall("link"):
        name = link.get("name")
        if tool == "head" and name != "mast_link":
            continue
        if tool is True and (
            name not in palette or name in ("wrist_link", "mast_link")
        ):
            continue
        t = (
            frames[name]
            if not tool
            else np.linalg.inv(frames["mast_link" if tool == "head" else "flange_link"])
            @ frames[name]
        )
        if spheres:
            geom = [ball_tri * b[3] + b[:3] for b in balls(s, name)]
        else:
            geom = []
            for col in link.findall("collision"):
                tag = col.find("geometry/mesh")
                if tag is None:
                    if not col.get("name").endswith("_all_angles"):
                        continue
                    path = (
                        model
                        / "source_meshes"
                        / (col.get("name").removesuffix("_all_angles") + ".STL")
                    )
                    g = records(path)[1]["vertices"].astype(float)
                else:
                    path = model / "urdf" / tag.get("filename")
                    g = records(path)[1]["vertices"].astype(float)
                    xf = pose(col.find("origin"))
                    g = g @ xf[:3, :3].T + xf[:3, 3]
                geom.append(g)
        for index, g in enumerate(geom):
            color = palette.get(name, "#9caeb2")
            if tool == "head":
                # Cut away the enclosing tube to show the lidar and cameras.
                if spheres:
                    if g[:, :, 2].max() < 0.99:
                        continue
                    if index >= len(geom) - 3:
                        color = "#d17c43"
                else:
                    part = link.findall("collision")[index].get("name")
                    if part == "mast_link":
                        continue
                    if part == "mast_lidar_link":
                        color = "#d17c43"
            g = (g @ t[:3, :3].T + t[:3, 3]) @ cam
            tris.append(g)
            shade_rgb.append(
                shade(
                    np.cross(g[:, 1] - g[:, 0], g[:, 2] - g[:, 0]),
                    color,
                )
            )
    g = np.concatenate(tris)
    rgb = np.vstack(shade_rgb)
    idx = np.argsort(g[:, :, 2].mean(1))
    ax.add_collection(
        PolyCollection(
            g[idx, :, :2],
            facecolors=rgb[idx],
            edgecolors="none",
            antialiaseds=False,
            rasterized=True,
        )
    )
    ax.set_aspect("equal")
    ax.axis("off")
    return np.min(g[:, :, :2], axis=(0, 1)), np.max(g[:, :, :2], axis=(0, 1))


fig, axes = plt.subplots(3, 2, figsize=(10, 13), dpi=175)
for row, tool in enumerate([False, True, "head"]):
    bounds = [project(ax, tool, i == 1) for i, ax in enumerate(axes[row])]
    lo = np.min([b[0] for b in bounds], axis=0)
    hi = np.max([b[1] for b in bounds], axis=0)
    pad = (hi - lo) * 0.04
    for ax in axes[row]:
        ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
        ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
axes[0, 0].set_title("Collision meshes", size=16, loc="center")
axes[0, 1].set_title(
    f"Sphere model  ·  {len(s.findall('.//collision'))} balls", size=16, loc="center"
)
fig.suptitle(
    "Sculptor DVT   /   1208",
    x=0.06,
    ha="left",
    fontsize=23,
    weight="bold",
    color="#22353e",
)
fig.text(
    0.05,
    0.632,
    "End effector in flange coordinates",
    size=13,
    weight="bold",
    color="#22353e",
)
fig.text(
    0.05,
    0.035,
    "Teal   suction cup       Orange   flange       Blue   cameras       Red   solenoid valve",
    size=10,
    color="#344958",
)
fig.text(
    0.05,
    0.329,
    "Mast head  /  shell hidden at left, lidar in orange",
    size=13,
    weight="bold",
    color="#22353e",
)
fig.subplots_adjust(top=0.914, bottom=0.065, wspace=0.05, hspace=0.32)
fig.savefig(model / "preview.png", facecolor="white")
