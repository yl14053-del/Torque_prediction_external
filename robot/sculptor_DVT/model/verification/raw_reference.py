"""Prepare an offline FCL oracle for the full source CAD and wheels at zero."""

from pathlib import Path
import argparse, xml.etree.ElementTree as E

p = argparse.ArgumentParser()
p.add_argument("destination", type=Path)
dest = p.parse_args().destination.resolve()
model = Path(__file__).resolve().parents[1]
(dest / "urdf").mkdir(parents=True, exist_ok=True)
root = E.parse(model / "urdf/sculptor_collision.urdf").getroot()
for link in root.findall("link"):
    for c in link.findall("collision"):
        geom = c.find("geometry")
        m = geom.find("mesh")
        n = c.get("name")
        if n.endswith("_all_angles"):
            geom.clear()
            m = E.SubElement(geom, "mesh")
            c.find("origin").set("xyz", "0 0 0")
            n = n.removesuffix("_all_angles")
        if n in ("flange_Link", "solenoid_valve_Link"):
            m.set("filename", str(model / "meshes" / (n + ".STL")))
        elif m is None:
            assert "_sliver_" in n
            link.remove(c)
        else:
            m.set("filename", str(model / "source_meshes" / (n + ".STL")))
E.ElementTree(root).write(dest / "urdf/sculptor_collision.urdf", encoding="utf-8")
