"""Collect supplemental episodes in a new run, without writing to the source."""

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime
import fcntl
import hashlib
import multiprocessing
from pathlib import Path
import shutil

import numpy as np

from .. import cli as original
from .. import config as C
from ..cli import read_json, write_json
from . import LOADED, RICH, schedule
from .simulate import simulate


CONTEXT = "three_speed_28s"
INPUTS = ("robot_config.json", f"contexts/{CONTEXT}.json", f"contexts/{CONTEXT}.npz")


def fingerprint(base):
    digest = hashlib.sha256(base.encode())
    for path in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def configs(root, manifest, names=None):
    if (manifest.get("gain_profile") != "low-heavy" or manifest["layout"] != "horizontal"
            or manifest["contexts"] != {CONTEXT: C.CONTEXTS[CONTEXT]}
            or manifest["config"]["sim"]["sample_hz"] != C.SAMPLE_HZ
            or manifest["config"]["sim"]["dt"] != C.DT
            or manifest["config"]["robot"]["joints"] != list(C.RIGHT_JOINTS)):
        raise ValueError("expected a low-heavy horizontal Tianji run with three_speed_28s")
    selected = set(names or manifest["config_ids"])
    if not selected or not selected.issubset(manifest["config_ids"]):
        raise ValueError("empty or unknown configuration selection")
    result = {}
    for name in manifest["config_ids"]:
        if name not in selected:
            continue
        if not name.startswith("config_") or not name[7:].isdigit():
            raise ValueError(f"invalid configuration ID: {name}")
        folder = root / name
        config = read_json(folder / INPUTS[0])
        context = read_json(folder / INPUTS[1])
        if (config["config_id"] != name or config["gain_band"] not in C.GAIN_BANDS
                or not context.get("complete") or context.get("context") != CONTEXT
                or context["configuration"] != config["params"] or not (folder / INPUTS[2]).stat().st_size):
            raise ValueError(f"{name}: missing or incompatible calibration")
        C.RobotParams(**config["params"])
        with np.load(folder / INPUTS[2], allow_pickle=False) as data:
            if (data["q"].shape != (round(C.CONTEXTS[CONTEXT] * C.SAMPLE_HZ), len(C.RIGHT_JOINTS))
                    or np.any(data["task_phase"] != 0) or not data["valid"].all()
                    or any(data[key].any() for key in ("cube_in_hand", "ext_tool_active", "ext_link_active"))):
                raise ValueError(f"{name}: expected a complete unloaded calibration")
        result[name] = config
    return result


def input_hash(folder):
    digest = hashlib.sha256()
    for name in INPUTS:
        digest.update((folder / name).read_bytes())
    return digest.hexdigest()


def create(source, base, selected, output):
    if output.is_relative_to(source):
        raise ValueError("supplement output must be outside the source run")
    root = output / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    root.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for name in selected:
        folder = root / name
        (folder / "contexts").mkdir(parents=True)
        (folder / "episodes").mkdir()
        for item in INPUTS:
            shutil.copyfile(source / name / item, folder / item)
        hashes[name] = input_hash(folder)
    manifest = dict(base, config_ids=list(selected), fingerprint=fingerprint(base["fingerprint"]))
    manifest["supplement"] = dict(source=str(source), base_fingerprint=base["fingerprint"],
                                  input_hashes=hashes, rich=RICH, continuous=LOADED,
                                  rich_bands=["low", "medium_low"], guided_fraction=.7)
    manifest["config"] = dict(base["config"], task=dict(
        phases=base["config"]["task"]["phases"], cube_mass_range_kg=C.HORIZONTAL_CUBE_MASS_KG,
        obstacle_size_m=C.OBSTACLE_SIZE, cube_size_m=2 * C.CUBE_HALF))
    write_json(root / "parameters.json", manifest)
    return root


def compatible_fingerprint(saved, current):
    """Only accept exact old-to-fixed pairs for output-preserving fixes."""
    if saved == current:
        return True
    pairs = read_json(Path(__file__).with_name("compatible_fingerprints.json"))
    return pairs.get(saved) == current


def load(root):
    manifest = read_json(root / "parameters.json")
    base = original.fingerprint()
    if ("supplement" not in manifest or not compatible_fingerprint(manifest["fingerprint"], fingerprint(base))
            or manifest["supplement"]["base_fingerprint"] != base
            or manifest["mujoco_version"] != original.mujoco.__version__
            or manifest["numpy_version"] != np.__version__
            or manifest["scipy_version"] != original.scipy.__version__):
        raise ValueError("expected a supplemental run with matching code, assets and runtime")
    selected = configs(root, manifest)
    for name in selected:
        if input_hash(root / name) != manifest["supplement"]["input_hashes"][name]:
            raise ValueError(f"{name}: configuration or calibration changed")
    return selected


def jobs(root, selected):
    for name, config in selected.items():
        params = C.RobotParams(**config["params"])
        for slot in schedule(config):
            stem = root / name / "episodes" / f"episode_{slot.number:05d}"
            yield stem, params, slot


def committed(job):
    stem, params, slot = job
    if not stem.with_suffix(".npz").is_file() or not stem.with_suffix(".json").is_file():
        return False
    meta = read_json(stem.with_suffix(".json"))
    if not meta.get("complete"):
        return False
    if (meta.get("slot") != asdict(slot) or C.RobotParams(**meta["configuration"]) != params
            or not stem.with_suffix(".npz").stat().st_size):
        raise ValueError(f"mismatched supplemental record: {stem}")
    return True


def record(job):
    stem, params, slot = job
    failures = Counter()
    for attempt in range(24):
        try:
            arrays, metadata = simulate(params, slot, attempt)
        except ValueError as exc:
            failures[str(exc)] += 1
            continue
        temporary = stem.with_suffix(".npz.tmp")
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        temporary.replace(stem.with_suffix(".npz"))
        write_json(stem.with_suffix(".json"), dict(metadata, complete=True, retries=failures))
        return stem, None
    return stem, dict(failures)


def replay(path):
    root = path.parents[2]
    selected = load(root)
    job = next((job for job in jobs(root, selected) if job[0].with_suffix(".npz") == path), None)
    if job is None or not committed(job):
        raise ValueError("expected a complete supplemental episode")
    meta = read_json(path.with_suffix(".json"))
    arrays, _ = simulate(job[1], job[2], meta["attempt"])
    with np.load(path, allow_pickle=False) as expected:
        if set(arrays) != set(expected.files):
            raise ValueError("replay field names differ")
        for key, value in arrays.items():
            saved = expected[key]
            if saved.dtype != value.dtype or not np.array_equal(saved, value):
                raise ValueError(f"replay differs in {key}")
    print(f"Replay matched all {len(arrays)} arrays in {path}")


def collect(root, planned, queue, workers):
    summary = root / "summary.json"
    failed = read_json(summary)["failed"] if summary.exists() else {}

    def report(results):
        for number, (stem, errors) in enumerate(results, 1):
            name = str(stem.relative_to(root))
            if errors:
                failed[name] = errors
            else:
                failed.pop(name, None)
            print(f"{number}/{len(queue)} {name}: {errors or 'ok'}", flush=True)

    try:
        if workers > 1 and len(queue) > 1:
            with multiprocessing.get_context("spawn").Pool(min(workers, len(queue))) as pool:
                report(pool.imap_unordered(record, queue))
        else:
            report(map(record, queue))
    finally:
        counts = {}
        for job in planned:
            stem, _, slot = job
            row = counts.setdefault(stem.parents[1].name, dict(expected=0, episodes=0, kinds=Counter()))
            row["expected"] += 1
            if committed(job):
                row["episodes"] += 1
                row["kinds"][slot.kind] += 1
                failed.pop(str(stem.relative_to(root)), None)
        total = sum(row["episodes"] for row in counts.values())
        write_json(summary, dict(configs=counts, expected=len(planned), episodes=total, failed=failed))
        print(f"Supplement: {total}/{len(planned)} committed, {len(failed)} failed", flush=True)
    return int(bool(failed))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path, help="original low-heavy run")
    mode.add_argument("--run", type=Path, help="resume a supplemental run")
    mode.add_argument("--replay", type=Path, help="verify an episode by re-simulation")
    parser.add_argument("--output", type=Path, default=C.ROOT / "sim_data/tianji_supplement")
    parser.add_argument("--configs", nargs="+", help="only include these config IDs in a new run")
    parser.add_argument("--kinds", nargs="+", choices=[*RICH, *LOADED], help="only execute these kinds now")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true", help="validate and count only; write nothing")
    args = parser.parse_args(argv)
    if args.workers < 1 or (args.configs and not args.source):
        parser.error("workers must be positive; --configs only applies to --source")
    try:
        if args.replay:
            if args.dry_run or args.kinds:
                parser.error("replay cannot be filtered")
            replay(args.replay.resolve())
            return 0
        if args.source:
            source = args.source.resolve()
            base = original.load(source)
            selected = configs(source, base, args.configs)
            root = args.output.resolve()
            if not args.dry_run:
                root = create(source, base, selected, root)
        else:
            root = args.run.resolve()
            selected = load(root)
        planned = list(jobs(root, selected))
        loaded = sum(job[2].kind in LOADED for job in planned)
        print(f"Configs: {len(selected)}, planned: {len(planned)} (rich={len(planned)-loaded}, loaded={loaded})",
              dict(Counter(job[2].kind for job in planned)), flush=True)

        def pending():
            return [job for job in planned if (not args.kinds or job[2].kind in args.kinds)
                    and (args.source or not committed(job))]

        if args.dry_run:
            print(f"Pending: {len(pending())}")
            return 0
        print(f"Run: {root}", flush=True)
        with (root / ".collection.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return collect(root, planned, pending(), args.workers)
    except KeyboardInterrupt:
        print("Stopped. Resume with --run.")
        return 130
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")
