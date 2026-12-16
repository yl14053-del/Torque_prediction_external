"""Durable checkpoints for the single-process shared-context trainer."""

import json
import os
import random
from contextlib import contextmanager

import torch


@contextmanager
def atomic_output(path, mode):
    """Keep the previous file until the full replacement is on disk."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open(mode) as stream:
        yield stream
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def write_checkpoint(path, checkpoint):
    with atomic_output(path, "wb") as stream:
        torch.save(checkpoint, stream)


def has_context_report(path):
    try:
        report = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return isinstance(report, dict) and isinstance(report.get("scenes"), dict) and bool(report["scenes"])


def log_offsets(out):
    """Commit log data before committing the corresponding training state."""
    offsets = {}
    for name in ("metrics.jsonl", "debug.jsonl"):
        path = out / name
        if path.exists():
            with path.open("rb") as stream:
                os.fsync(stream.fileno())
                offsets[name] = path.stat().st_size
        else:
            offsets[name] = 0
    return offsets


def restore_logs(out, offsets):
    # A crash may leave partial JSON or records from updates we must redo.
    for name in ("metrics.jsonl", "debug.jsonl"):
        path = out / name
        size = offsets[name]
        if path.exists() and path.stat().st_size > size:
            with path.open("r+b") as stream:
                stream.truncate(size)


def training_state(out, argv, optimizer, scheduler, train, sampler_state, device, **progress):
    return dict(
        argv=argv, optimizer=optimizer.state_dict(),
        scheduler=scheduler.state_dict() if scheduler is not None else None,
        sampler_rng=sampler_state, crop_rng=train.rng.getstate(),
        python_rng=random.getstate(), torch_rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(device) if torch.device(device).type == "cuda" else None,
        log_offsets=log_offsets(out), **progress,
    )


def restore_training_state(state, optimizer, scheduler, train, sampler_rng, device):
    optimizer.load_state_dict(state["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(state["scheduler"])
    sampler_rng.set_state(state["sampler_rng"])
    train.rng.setstate(state["crop_rng"])
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    if state["cuda_rng"] is not None:
        torch.cuda.set_rng_state(state["cuda_rng"], device)
