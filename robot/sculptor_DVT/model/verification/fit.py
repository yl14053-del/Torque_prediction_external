"""Finite triangle partitions. A ball encloses all three vertices of every
assigned triangle, which proves coverage of its entire convex interior."""

import numpy as np


def subdivide(tri, limit):
    done = []
    while len(tri):
        edges = np.roll(tri, -1, axis=1) - tri
        length = np.einsum("ijk,ijk->ij", edges, edges)
        split = length.max(1) > limit**2
        done.append(tri[~split])
        t = tri[split]
        i = length[split].argmax(1)
        k = np.arange(len(t))
        a, b, c = t[k, i], t[k, (i + 1) % 3], t[k, (i + 2) % 3]
        mid = (a + b) * 0.5
        tri = np.concatenate(
            [np.stack([a, mid, c], axis=1), np.stack([mid, b, c], axis=1)]
        )
    return np.concatenate(done)


def enclosing(t):
    p = t.reshape(-1, 3)
    center = (p.min(0) + p.max(0)) * 0.5
    return np.r_[
        center, np.sqrt(np.max(np.einsum("ij,ij->i", p - center, p - center))) + 1e-8
    ]


def partition(tri, target, maximum, score, fit=enclosing):
    pieces = [tri]
    values = [fit(tri)]
    scores = [score(values[0])]
    while True:
        if len(values) >= target and max(scores) <= 1:
            break
        if len(values) == maximum:
            raise ValueError(f"fit exceeds {maximum} balls, worst ratio {max(scores)}")
        i = int(np.argmax(scores))
        scores.pop(i)
        t = pieces.pop(i)
        values.pop(i)
        c = t.mean(1)
        axis = np.ptp(c, axis=0).argmax()
        mask = c[:, axis] < (c[:, axis].min() + c[:, axis].max()) * 0.5
        if mask.all() or not mask.any():
            raise ValueError("unsplittable cell")
        for part in [t[mask], t[~mask]]:
            pieces.append(part)
            values.append(fit(part))
            scores.append(score(values[-1]))
    return np.array(values)


def cover_slack(tri, balls, adjust):
    # Choose the ball with the smallest ADDITIONAL radius per face. Subdivide
    # faces near ball boundaries before expanding an inherited radius.
    result = balls.copy()
    pending = tri
    for depth in range(6):
        unresolved = []
        for start in range(0, len(pending), 1500):
            t = pending[start : start + 1500]
            miss = np.full((len(t), len(balls)), -np.inf)
            for vertex in range(3):
                v = t[:, None, vertex, :] - result[None, :, :3]
                miss = np.maximum(
                    miss, np.sqrt(np.einsum("ijk,ijk->ij", v, v)) - result[None, :, 3]
                )
            idx = miss.argmin(1)
            extra = miss[np.arange(len(t)), idx]
            bad = extra > 0
            if depth == 5 and bad.any():
                if not adjust:
                    raise ValueError("uncovered triangle")
                grow = np.zeros(len(balls))
                np.maximum.at(grow, idx[bad], extra[bad] + 1e-9)
                result[:, 3] += grow
            else:
                unresolved.append(t[bad])
        if depth == 5:
            break
        t = np.concatenate(unresolved)
        if not len(t):
            break
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        ab = (a + b) * 0.5
        ac = (a + c) * 0.5
        bc = (b + c) * 0.5
        pending = np.concatenate(
            [
                np.stack(v, axis=1)
                for v in [(a, ab, ac), (ab, b, bc), (ac, bc, c), (ab, bc, ac)]
            ]
        )
    return result
