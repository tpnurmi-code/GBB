"""Same area, equally many patches. Never split the three depths in an assignment."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist


def features(rec):
    a = np.asarray(rec["xyz"]).reshape(-1, 3, 3).mean(1)
    if rec["space"] == "native-RAS-centered":
        a = a - a.mean(0)
    f = np.array(rec["beta"], dtype=float, copy=True).reshape(len(a), 3, -1)
    f -= f.mean(-1, keepdims=True)
    f = f.reshape(len(a), -1)
    return a, f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-9)


def cost(x, y, w):
    a, f = features(x)
    b, g = features(y)
    return (1 - w) * np.minimum(cdist(a, b) / 15.0, 1.0) + w * (1 - np.clip(f @ g.T, -1, 1)) / 2


def match(recs, w=0.6, reference=None):
    if not 0 <= w <= 1 or len(recs) < 2:
        raise ValueError("Check weights or subjects")
    for key in ("space", "hemisphere", "conditions", "patches", "area", "localizer_contrast"):
        if any(x.get(key) != recs[0].get(key) for x in recs):
            raise ValueError("Incompatible " + key)
    if len({r["subject"] for r in recs}) != len(recs):
        raise ValueError("One entry per participant")

    def total(c):
        return c[linear_sum_assignment(c)].sum()

    if reference is None:
        scores = [sum(total(cost(r, q, w)) for q in recs) for r in recs]
        ref = recs[np.argmin(scores)]
    else:
        ref = next(r for r in recs if r["subject"] == reference)
    rows = []
    for r in recs:
        c = cost(r, ref, w)
        idx = np.arange(len(c))
        j = idx if r is ref else linear_sum_assignment(c)[1]
        for a, b in zip(idx, j):
            alt = c.copy()
            alt[a, b] = np.inf
            gap = float(total(alt) - total(c)) if len(c) > 1 else None
            flag = (
                "reference"
                if r is ref
                else ("review" if c[a, b] > 0.45 or gap is None or gap < 0.05 else "candidate")
            )
            for z in range(3):
                rows.append(
                    [
                        r["subject"],
                        int(a * 3 + z + 1),
                        int(b * 3 + z + 1),
                        ["superficial", "middle", "deep"][z],
                        float(c[a, b]),
                        gap,
                        flag,
                    ]
                )
    return ref["subject"], rows


def soft_rows(recs, ref, w, epsilon=0.08, penalty=0.35):
    """Entropic transport with KL penalties on both marginal masses.
    Uniform mass per parent. Raw transported mass is retained for rejection QC.
    """
    if not 0 <= w <= 1 or len(recs) < 2 or min(epsilon, penalty) <= 0:
        raise ValueError("Check settings")
    if len({r["subject"] for r in recs}) != len(recs):
        raise ValueError("Duplicate participant")
    for x in recs:
        for key in ("hemisphere", "area", "space", "conditions", "localizer_contrast"):
            if x.get(key) != ref.get(key):
                raise ValueError("Incompatible " + key)
        c = cost(x, ref, w)
        n, m = c.shape
        if x is ref:
            plan = np.eye(n) / n
        else:
            kernel = np.exp(-c / epsilon)
            v = np.ones(m)
            exponent = penalty / (penalty + epsilon)
            for _ in range(500):
                u = (1.0 / n / (kernel @ v)) ** exponent
                updated = (1.0 / m / (kernel.T @ u)) ** exponent
                if np.max(np.abs(updated / v - 1)) < 1e-9:
                    v = updated
                    break
                v = updated
            else:
                raise ValueError("Transport did not converge")
            plan = u[:, None] * kernel * v[None, :]
        for i in range(n):
            mass = plan[i].sum()
            for j in range(m):
                for z in range(3):
                    yield [
                        x["subject"],
                        3 * i + z + 1,
                        3 * j + z + 1,
                        plan[i, j],
                        plan[i, j] / mass,
                        mass * n,
                        c[i, j],
                    ]
