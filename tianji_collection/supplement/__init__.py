"""Additional Tianji v2 episodes, isolated from the original collector fingerprint."""

from dataclasses import dataclass

import numpy as np

from ..config import GAIN_BANDS


RICH = {"free": 10, "fast": 6, "carry": 8, "press": 8, "push": 6, "wrist": 6, "redundant": 6}
LOADED = {"loaded_curve": 3, "loaded_diagonal": 2, "loaded_lateral": 2,
          "loaded_rotate": 2, "loaded_reverse": 1}


@dataclass(frozen=True)
class Slot:
    number: int
    kind: str
    guided: bool
    seed: int

    def rng(self, attempt):
        return np.random.default_rng([self.seed, self.number, attempt, 9401])


def schedule(config):
    band = config["gain_band"]
    if band not in GAIN_BANDS:
        raise ValueError(f"unsupported gain band: {band}")
    seed = config["seed"]
    groups = [(100, LOADED)]
    if band in ("low", "medium_low"):
        groups.append((110, RICH))
    for start, counts in groups:
        kinds = [kind for kind, count in counts.items() for _ in range(count)]
        rng = np.random.default_rng([seed, start, 9400])
        order = rng.permutation(len(kinds))
        for offset, kind in enumerate(kinds):
            yield Slot(start + offset, kind, bool(order[offset] < len(kinds) * 7 // 10), seed)
