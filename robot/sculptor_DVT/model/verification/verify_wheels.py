from pathlib import Path
import json, xml.etree.ElementTree as E, subprocess, copy
import argparse, tempfile

args = argparse.ArgumentParser()
args.add_argument("--raw-dir", type=Path, required=True)
args.add_argument("--raw-pair-probe", type=Path, required=True)
opts = args.parse_args()
p = Path(__file__).resolve().parents[1]
original = opts.raw_dir.resolve() / "urdf/sculptor_collision.urdf"

r = json.load(open(p / "verification/fcl_report.json"))
runtime = E.parse(p / "urdf/sculptor_collision.urdf")
raw = E.parse(original)
for l in raw.findall("link"):
    n = l.get("name")
    if not n.startswith("wheel_"):
        continue
    for c in list(l.findall("collision")):
        l.remove(c)
    for c in runtime.find(f"link[@name='{n}']").findall("collision"):
        l.append(copy.deepcopy(c))
tmp = tempfile.TemporaryDirectory()
path = Path(tmp.name) / "wheel-envelopes.urdf"
raw.write(path)
rows = r["raw_runtime_disagreements"]


def run(file):
    payload = "".join(
        f"{d['name']} {d['mesh']['link']} {d['mesh']['other']} "
        + " ".join(map(str, d["q"]))
        + "\n"
        for d in rows
    )
    z = subprocess.run(
        [str(opts.raw_pair_probe.resolve()), str(file)],
        capture_output=True,
        input=payload,
        text=True,
        check=True,
    )
    return [json.loads(l) for l in z.stdout.splitlines()]


for d, a, b in zip(rows, run(original), run(path)):
    d.update(raw_cad_at_zero_wheels=a, raw_cad_with_runtime_wheel_envelopes=b)
    assert not a["collision"] and b["collision"]
(p / "verification/wheel_differences.json").write_text(
    json.dumps(rows, indent=2) + "\n"
)
