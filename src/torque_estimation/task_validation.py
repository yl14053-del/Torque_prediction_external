"""Score predicted task states and torque around independently recorded events."""

import numpy as np

from .task_states import TASK_STATES, TASK_STATE_FIELDS, check_alignment


def first_positive(active):
    frames = np.flatnonzero(active)
    return int(frames[0]) if len(frames) else None


def sustained_events(phase, lifted, suction, source, hz):
    hold = max(1, round(0.05 * hz))
    lift = np.flatnonzero(lifted) if lifted is not None else ()
    takeoff = None
    if len(lift) and source is not None:
        lift_frames = np.flatnonzero(phase == 5)
        observation_end = (lift_frames[-1] if len(lift_frames) else lift[0]) + hold + 1
        # Ignore temporary separations before the last contact of the lift segment.
        contacts = np.flatnonzero(source[:observation_end])
        if len(contacts) and contacts[-1] + 1 + hold <= min(len(source), observation_end):
            takeoff = int(contacts[-1] + 1)
    release = None
    if suction is not None:
        candidates = np.flatnonzero(suction[:-1] & ~suction[1:]) + 1
        release = next((int(i) for i in candidates if phase[i] == 8 and len(suction) - i >= hold
                        and not suction[i:i + hold].any()), None)
    return takeoff, release


def timing(truth, prediction, event, hz):
    """Match the local change in joint torque to the true waveform around an event."""
    if event is None:
        return None
    radius, max_lag, delta = (max(1, round(seconds * hz)) for seconds in (0.15, 0.20, 0.02))
    start, end = event - radius, event + radius + 1
    if start - max_lag < 0 or end + max_lag + delta > len(truth):
        return None
    change = truth[start + delta:end + delta] - truth[start:end]
    if np.linalg.norm(change, axis=1).max() < 2.0:
        return None
    scale = np.linalg.norm(change)
    scores = []
    for lag in range(-max_lag, max_lag + 1):
        shifted = prediction[start + lag + delta:end + lag + delta] - prediction[start + lag:end + lag]
        scores.append(float(np.sum(change * shifted) / max(scale * np.linalg.norm(shifted), 1e-9)))
    best = int(np.argmax(scores))
    if scores[best] < 0.5 or best in (0, len(scores) - 1):
        return None
    return 1000 * (best - max_lag) / hz


def evaluate_states(source, frames, valid, predicted, hz):
    report = {}
    for index, (name, field) in enumerate(zip(TASK_STATES, TASK_STATE_FIELDS)):
        if field not in source:
            continue
        true = source[field][frames].astype(bool)
        estimate = predicted[:, index]
        truth_event = first_positive(true & valid)
        predicted_event = first_positive(estimate & valid)
        report[name] = dict(
            true_positive=int((estimate & true & valid).sum()), false_positive=int((estimate & ~true & valid).sum()),
            false_negative=int((~estimate & true & valid).sum()), true_negative=int((~estimate & ~true & valid).sum()),
            truth_first_frame=int(frames[truth_event]) if truth_event is not None else None,
            predicted_first_frame=int(frames[predicted_event]) if predicted_event is not None else None,
            first_event_error_ms=(predicted_event - truth_event) * 1000 / hz
            if truth_event is not None and predicted_event is not None else None,
        )
    return report


def evaluate_torque_events(source, trajectory, frames, valid, prediction, hz, takeoff_labels=None):
    phase = source["task_phase"][frames]
    flags = {name: source[name][frames].astype(bool) if name in source else None
             for name in ("lifted", "suction_active")}
    platform = None
    if takeoff_labels is not None and takeoff_labels.is_file():
        times = source["time_s"]
        with np.load(takeoff_labels, allow_pickle=False) as data:
            check_alignment(data, takeoff_labels, trajectory, times)
            platform = data["source_platform_contact"]
            if platform.shape != times.shape or platform.dtype != np.dtype(bool):
                raise ValueError(f"{takeoff_labels}: expected a boolean platform contact for every frame")
            platform = platform[frames]
    takeoff, release = sustained_events(phase, flags["lifted"], flags["suction_active"], platform, hz)
    truth = source["tau_ext_tool"][frames]
    report = dict(platform_takeoff_frame=int(frames[takeoff]) if takeoff is not None else None,
                  release_frame=int(frames[release]) if release is not None else None,
                  release_waveform_lag_ms=timing(truth, prediction, release, hz), pre_takeoff_peak_nm=None)
    if takeoff is not None:
        window = slice(max(0, takeoff - round(0.5 * hz)), takeoff)
        supported = (valid & platform)[window]
        if supported.any():
            error = np.abs(prediction[window][supported]) - np.abs(truth[window][supported])
            report["pre_takeoff_peak_nm"] = float(max(0.0, error.max()))
    return report


def state_metrics(records):
    summary = {}
    for name in TASK_STATES:
        rows = [record["task_state_metrics"][name] for record in records
                if name in record.get("task_state_metrics", {})]
        if not rows:
            continue
        counts = {key: sum(row[key] for row in rows)
                  for key in ("true_positive", "false_positive", "false_negative", "true_negative")}
        tp, fp, fn = (counts[k] for k in ("true_positive", "false_positive", "false_negative"))
        errors = [row["first_event_error_ms"] for row in rows if row["first_event_error_ms"] is not None]
        summary[name] = dict(
            **counts, precision=tp / (tp + fp) if tp + fp else None, recall=tp / (tp + fn) if tp + fn else None,
            paired_events=len(errors), mean_absolute_event_error_ms=float(np.mean(np.abs(errors))) if errors else None,
            missed_events=sum(row["truth_first_frame"] is not None and row["predicted_first_frame"] is None for row in rows),
            negative_trajectories=sum(row["truth_first_frame"] is None for row in rows),
            false_alarm_trajectories=sum(row["truth_first_frame"] is None and row["predicted_first_frame"] is not None
                                         for row in rows),
        )
    return summary


def torque_event_metrics(records):
    rows = [row["torque_events"] for row in records if "torque_events" in row]
    peaks = [row["pre_takeoff_peak_nm"] for row in rows if row["pre_takeoff_peak_nm"] is not None]
    lags = [row["release_waveform_lag_ms"] for row in rows if row["release_waveform_lag_ms"] is not None]
    return dict(pre_takeoff_trajectories=len(peaks), mean_pre_takeoff_peak_nm=float(np.mean(peaks)) if peaks else None,
                release_trajectories=sum(row["release_frame"] is not None for row in rows),
                measurable_release_waveforms=len(lags),
                mean_absolute_release_waveform_lag_ms=float(np.mean(np.abs(lags))) if lags else None)
