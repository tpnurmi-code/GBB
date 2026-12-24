"""Binary conditional Potts model and local volume-depth approximation."""

import numpy as np
from scipy import ndimage as nd
from scipy import sparse
from scipy.sparse.csgraph import breadth_first_order, dijkstra, maximum_flow
from scipy.sparse.linalg import cg

from gbb.laminar.spatial import graph


def cut(g, score, beta=0.22):
    n = len(score)
    pair = g.copy().astype(float)
    pair.data[:] = beta
    src = sparse.csr_matrix(np.maximum(score, 0)[None, :])
    sink = sparse.csr_matrix(np.maximum(-score, 0)[:, None])
    zero = sparse.csr_matrix((1, 1))
    cap = sparse.bmat([[pair, None, sink], [src, zero, None], [None, None, zero]], format="csr")
    cap = (cap * 1000).rint().astype(np.int32)
    res = cap - maximum_flow(cap, n, n + 1).flow
    res.eliminate_zeros()
    mask = np.zeros(n + 2, bool)
    mask[breadth_first_order(res, n, return_predecessors=False)] = True
    return mask[:n]


def select(seg, spacing, j, r=None, z=None, margin=3.0, threshold=0.2, min_mm3=1.0):
    if not (0 <= margin <= 10 and 0 < threshold < 1 and min_mm3 > 0):
        raise ValueError("Invalid spatial constraints")
    core = (seg == 2) & (j >= threshold)
    if not core.any():
        raise ValueError("No Julich GM overlap")
    region = nd.binary_dilation(core, iterations=max(1, int(np.ceil(margin / min(spacing)))))
    support = (seg == 2) & region
    g = graph(support, spacing)
    dist = dijkstra(g, indices=np.flatnonzero(core[support]), min_only=True, limit=margin)
    domain = np.zeros_like(core)
    domain[support] = np.isfinite(dist)
    d = dist[np.isfinite(dist)]
    p = np.clip(j[domain], 0.001, 0.999)
    score = np.where(d == 0, np.log(p / (1 - p)), -3.0 - d)
    if r is not None:
        score += np.clip(6 * r[domain] - 1.5, -1.5, 1.5)
    if z is not None:
        score += 3 * np.clip(z[domain], -8, 8) - 4.5
    candidate = np.zeros_like(core)
    candidate[domain] = cut(graph(domain, spacing), score)
    lab, n = nd.label(candidate)
    ids = np.arange(1, n + 1)
    if not n:
        raise ValueError("Abstain: empty MAP")
    evidence = candidate if z is None else candidate & (z >= 3)
    counts = np.bincount(lab[evidence], minlength=n + 1)[1:]
    inside = np.bincount(lab[evidence & core], minlength=n + 1)[1:]
    enough = counts * np.prod(spacing) >= min_mm3
    if not enough.any():
        raise ValueError("Abstain: insufficient evidence")
    good = inside * np.prod(spacing) >= min_mm3
    if z is None and not good.any():
        raise ValueError("Missing anatomical anchor")
    eligible = good if good.any() else enough
    rank = np.bincount(lab[domain], weights=score, minlength=n + 1)[1:]
    chosen = ids[eligible][rank[eligible].argmax()]
    roi = lab == chosen
    return roi, dict(
        mode="anatomy" if z is None else ("in_core" if good.any() else "border_review"),
        components=int(n),
        outside_core=int((roi & ~core).sum()),
        max_distance_mm=float(d[roi[domain]].max()),
    )


def depth(seg, roi, spacing):
    # Pad the selected component through GM, keeping artificial walls insulated.
    ribbon = nd.binary_dilation(roi, mask=seg == 2, iterations=int(np.ceil(4 / min(spacing))))
    g = graph(ribbon, spacing)
    g.data = 1.0 / g.data.astype(float) ** 2
    faces = np.zeros((2, g.shape[0]))
    xyz = np.argwhere(ribbon)
    for i, sp in enumerate(spacing):
        for sign in (-1, 1):
            q = xyz.copy()
            q[:, i] += sign
            typ = nd.map_coordinates(seg, q.T, order=0, mode="constant", cval=0)
            for k, code in enumerate((1, 3)):
                faces[k] += 2 * (typ == code) / sp**2
    if np.any(faces.sum(1) == 0):
        raise ValueError("Missing CSF/WM boundary")
    deg = np.asarray(g.sum(1)).ravel()
    h, info = cg(sparse.diags(deg + faces.sum(0)) - g, faces[1], rtol=1e-6, maxiter=1500)
    if info or not np.isfinite(h).all():
        raise ValueError("Laplace solve failed")
    # Pool local equal-volume voxel counts through GM. Midrank handles planar ties.
    ix = np.clip((np.round(h, 5) * 32).astype(int), 0, 31)
    hist = np.eye(32, dtype=np.float32)[ix]
    norm = deg.max() + 1 / min(spacing) ** 2
    step = ((g + sparse.diags(norm - deg)) / norm).astype(np.float32)
    for _ in range(int(np.ceil(36.0 / min(spacing) ** 2))):
        hist = step @ hist
    mass = hist.sum(1)
    if np.any(mass <= 0):
        raise ValueError("Unstable local volume estimate")
    v = (hist.cumsum(1) - 0.5 * hist)[np.arange(len(ix)), ix] / mass
    result = []
    for values in (h, v):
        x = np.full(seg.shape, -1, np.float32)
        x[ribbon] = np.clip(values, 0, 1)
        x[~roi] = -1
        result.append(x)
    return result
