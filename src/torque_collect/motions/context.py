"""Contact-free context motion: multisine around a centre pose, faded in and out.

q(t) = q_c + w(t) * sum_k A_k sin(w_k t + phi_k). w(t) is a quintic smoothstep of a
0 -> 1 -> 0 ramp, so q, q' and q'' are continuous at both ends (starts and ends at
q_c at rest). Each joint must reverse its velocity CONTEXT['reversals'] times.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import config as C
from .collision import CollisionChecker


@dataclass
class ContextMotion:
    q_c: np.ndarray
    amp: np.ndarray  # (K, n)
    w: np.ndarray  # (K, n) rad/s
    phi: np.ndarray  # (K, n)
    duration: float
    fade: float

    def sample(self, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = np.asarray(t, float)[:, None, None]  # (T, 1, 1)
        lin = np.clip(np.minimum(np.minimum(t / self.fade, (self.duration - t) / self.fade), 1.0), 0.0, 1.0)
        dlin = np.where(t < self.fade, 1.0 / self.fade, np.where(t > self.duration - self.fade, -1.0 / self.fade, 0.0))
        dlin = np.where((lin > 0) & (lin < 1), dlin, 0.0)
        ws = 10 * lin**3 - 15 * lin**4 + 6 * lin**5
        dws = 30 * lin**2 * (1 - lin) ** 2 * dlin
        arg = self.w * t + self.phi
        s = (self.amp * np.sin(arg)).sum(1)  # (T, n)
        ds = (self.amp * self.w * np.cos(arg)).sum(1)
        ws, dws = ws[:, 0], dws[:, 0]
        return self.q_c + ws * s, ws * ds + dws * s

    def to_dict(self) -> dict:
        return {"q_c": self.q_c.tolist(), "amp": self.amp.tolist(), "w_rad_s": self.w.tolist(),
                "phi": self.phi.tolist(), "duration": self.duration, "fade": self.fade}


def count_reversals(qd: np.ndarray, rel_thresh: float = 0.02) -> np.ndarray:
    """Velocity sign changes per joint, ignoring samples below rel_thresh * max|qd|."""
    out = np.zeros(qd.shape[1], int)
    for j in range(qd.shape[1]):
        v = qd[:, j]
        sig = np.sign(v[np.abs(v) > rel_thresh * np.abs(v).max()])
        out[j] = int(np.count_nonzero(np.diff(sig)))
    return out


def sample_context(rng: np.random.Generator, q_c: np.ndarray, duration: float,
                   checker: CollisionChecker | None) -> tuple[ContextMotion, int]:
    P = C.CONTEXT
    n, K = len(q_c), P["n_sines"]
    qd_max = np.asarray(C.ROBOT["qd_max"])
    amp_max = np.asarray(P["amp_max"])
    t = np.linspace(0.0, duration, 600)
    lo_rev, hi_rev = P["reversals"]
    rejected = 0
    for _ in range(500):
        w = 2 * np.pi * rng.uniform(*P["freq_hz"], (K, n))
        phi = rng.uniform(0, 2 * np.pi, (K, n))
        a = rng.uniform(0.3, 1.0, (K, n))
        a *= rng.uniform(0.5, 1.0, n) * amp_max / a.sum(0)
        vmax = rng.uniform(*P["speed_frac"], n) * qd_max
        a *= np.minimum(1.0, vmax / (a * w).sum(0))
        motion = ContextMotion(np.asarray(q_c, float), a, w, phi, duration, P["fade_s"])
        qs, qds = motion.sample(t)
        rev = count_reversals(qds)
        if np.all((rev >= lo_rev) & (rev <= hi_rev)) and (checker is None or checker.path_free(qs[::8])):
            return motion, rejected
        rejected += 1
    raise RuntimeError("could not sample a context motion with the requested reversals")
