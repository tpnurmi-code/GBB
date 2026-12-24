"""Ribbon graph, harmonic depth, joint parent patches, unique native sampling."""

import numpy as np
from nibabel.affines import apply_affine
from scipy import ndimage as ndi
from scipy import sparse
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import spsolve
from sklearn.cluster import AgglomerativeClustering


def graph(mask, spacing):
    ix = np.full(mask.shape, -1, np.int32)
    ix[mask] = np.arange(mask.sum())
    edges = []
    for i, sp in enumerate(spacing):
        a, b = np.moveaxis(ix, i, 0)[:-1], np.moveaxis(ix, i, 0)[1:]
        hit = (a >= 0) & (b >= 0)
        edges.append((a[hit], b[hit], np.full(hit.sum(), sp)))
    a, b, w = map(np.concatenate, zip(*edges))
    g = sparse.csr_matrix((w, (a, b)), shape=(mask.sum(),) * 2)
    return g + g.T


def harmonic(seg, roi, spacing):
    """Finite-volume Laplace solve. Half voxel to CSF/WM faces, insulated side walls."""
    g = graph(roi, spacing)
    g.data = 1 / g.data**2
    faces = np.zeros((2, roi.sum()))
    xyz = np.argwhere(roi)
    for i, sp in enumerate(spacing):
        for j in (-1, 1):
            q = xyz.copy()
            q[:, i] += j
            typ = ndi.map_coordinates(seg, q.T, order=0, mode="constant", cval=0)
            for k, code in enumerate((1, 3)):
                faces[k] += 2 * (typ == code) / sp**2
    if np.any(faces.sum(1) == 0):
        raise ValueError("Missing CSF or WM boundary")
    system = sparse.diags(np.asarray(g.sum(1)).ravel() + faces.sum(0)) - g
    depth = spsolve(system.tocsc(), faces[1])
    if not np.isfinite(depth).all():
        raise ValueError("Invalid ribbon")
    return depth


def select(seg, spacing, score, mask, radius):
    gm = seg == 2
    if mask is not None:
        gm &= mask > 0
    valid = gm & np.isfinite(score)
    if not valid.any():
        raise ValueError("No valid anatomy/EPI overlap")
    if mask is not None:
        lab, n = ndi.label(gm)
        if n != 1:
            raise ValueError(
                "Provide one connected S1 ribbon per manifest, or clean disconnected islands"
            )
        return gm
    # Candidate only. Restrict to covered GM and leave a margin at slab edges.
    gm = valid.copy()
    for i, sp in enumerate(spacing):
        m = int(np.ceil(1.5 / sp))
        a = np.moveaxis(gm, i, 0)
        a[:m] = False
        a[-m:] = False
    if not gm.any():
        raise ValueError("No interior GM")
    # Suppress isolated high-contrast artifacts at dropout boundaries.
    core = ndi.binary_erosion(np.isfinite(score), iterations=2)
    if np.any(core & gm):
        score = np.where(core, score, -np.inf)
    peak = np.unravel_index(np.argmax(np.where(gm, score, -np.inf)), gm.shape)
    r = np.ceil(radius / spacing).astype(int) + 1
    sl = tuple(slice(max(0, x - y), x + y + 1) for x, y in zip(peak, r))
    local = gm[sl]
    index = (
        local.ravel().cumsum()[
            np.ravel_multi_index(tuple(x - s.start for x, s in zip(peak, sl)), local.shape)
        ]
        - 1
    )
    dist = dijkstra(graph(local, spacing), indices=index, limit=radius)
    result = np.zeros_like(gm)
    result[sl][local] = dist <= radius
    return result


def partition(
    seg, aff, transform, beta, valid, k, radius=15, mask=None, depth_map=None, weight=0.6, min_vox=5
):
    """Assign each EPI centre once. Depth coordinate 0=pial, 1=WM."""
    if not 0 <= weight <= 1 or k < 1 or radius <= 0:
        raise ValueError("Invalid clustering settings")
    if weight == 0 and mask is None:
        raise ValueError("Anatomy-only baseline needs independent ROI")
    sp = np.linalg.norm(aff[:3, :3], axis=0)
    # Used only to propose the centre of a candidate ROI.
    sal = np.std(beta, axis=-1)
    if not valid.any():
        raise ValueError("No valid EPI signal")
    sal = np.minimum(sal, np.percentile(sal[valid], 99.5))
    sal = ndi.gaussian_filter(np.where(valid, sal, 0), 1.0)
    score = ndi.affine_transform(
        np.where(valid, sal, -1.0), transform, output_shape=seg.shape, order=1, cval=-1.0
    )
    score[score < 0] = np.nan
    roi = select(seg, sp, score, mask, radius + 5.0)
    xyz = np.argwhere(roi)
    if len(xyz) < k * min_vox * 3 or len(xyz) > 150000:
        raise ValueError("Check size of S1 ribbon (use a local hand mask)")
    d = harmonic(seg, roi, sp) if depth_map is None else depth_map[roi]
    if not np.all(np.isfinite(d) & (d >= 0) & (d <= 1)):
        raise ValueError("Invalid depth map")
    g = graph(roi, sp)
    # Anchor on one side of the harmonic 0.5 isosurface. Using a thick
    # middle band can yield two different "parents" on one radial path.
    edge = g.tocoo()
    seeds = np.unique(edge.row[(d[edge.row] <= 0.5) & (d[edge.col] > 0.5)])
    if len(seeds) < k:
        raise ValueError("Insufficient mid-surface support")
    _, _, sources = dijkstra(g, indices=seeds, min_only=True, return_predecessors=True)
    if (sources < 0).any():
        raise ValueError("Disconnected ribbon")
    if mask is None:
        # Restrict the *parent* territory, preserving full columns at the rim.
        centre = seeds[np.nanargmax(score[tuple(xyz[seeds].T)])]
        dist = dijkstra(g, indices=centre)
        use = dist[sources] <= radius
        subgraph = g[use][:, use]
        _, parts = connected_components(subgraph)
        use[use] = parts == parts[np.count_nonzero(use[:centre])]
        roi[roi] = use
        xyz, d, sources = xyz[use], d[use], sources[use]
        g = g[use][:, use]
    _, col = np.unique(sources, return_inverse=True)
    col = col.ravel()
    if col.max() + 1 < k:
        raise ValueError("Too few parent territories")
    # Contract depth columns into connected graph; no Euclidean jumps across banks.
    pool = sparse.csr_matrix((np.ones(len(col)), (col, np.arange(len(col)))))
    adj = (pool @ g @ pool.T).tocsr()
    adj.setdiag(0)
    adj.eliminate_zeros()
    if connected_components(adj)[0] != 1:
        raise ValueError("Disconnected graph")
    e = apply_affine(transform, xyz)
    f = np.array([ndi.map_coordinates(x, e.T, order=1) for x in np.moveaxis(beta, -1, 0)]).T
    good = ndi.map_coordinates(valid.astype(float), e.T, order=0) > 0
    if good.mean() < 0.85:
        raise ValueError("Less than 85% ribbon covered")
    fp = (pool @ (f * good[:, None])) / np.maximum(1, pool @ good)[:, None]
    fp -= fp.mean(1, keepdims=True)
    norm = np.linalg.norm(fp, axis=1)
    fp /= np.maximum(norm, np.median(norm) * 0.4 + 1e-8)[:, None]
    coords = (pool @ apply_affine(aff, xyz)) / np.asarray(pool.sum(1))
    features = np.c_[fp * np.sqrt(weight), (coords - coords.mean(0)) / radius * np.sqrt(1 - weight)]
    if k == 1:
        labels = np.zeros(len(fp), int)
    else:
        labels = AgglomerativeClustering(
            n_clusters=k, connectivity=adj, linkage="ward"
        ).fit_predict(features)
    parents = labels[col] + 1
    hi = np.zeros(seg.shape, np.int16)
    hi[roi] = parents
    depth = np.full(seg.shape, -1, np.float32)
    depth[roi] = d
    # Subvoxel voting maps high resolution GM into the original EPI grid.
    # Do not upsample EPI and count interpolated samples as independent.
    ijk = np.rint(e).astype(int)
    ok = (ijk >= 0).all(1) & (ijk < valid.shape).all(1) & (d >= 0.08) & (d <= 0.92)
    vox = np.ravel_multi_index(ijk[ok].T, valid.shape)
    ids = 3 * (parents[ok] - 1) + np.digitize(d[ok], [1 / 3, 2 / 3])
    unique, inv = np.unique(vox, return_inverse=True)
    votes = sparse.csr_matrix(
        (np.ones(len(ids)), (inv.ravel(), ids)), shape=(len(unique), 3 * k)
    ).toarray()
    best = votes.argmax(1)
    purity = votes.max(1) / votes.sum(1)
    coverage = votes.sum(1) * abs(np.linalg.det(transform[:3, :3]))
    keep = valid.ravel()[unique] & (purity >= 0.55) & (coverage >= 0.35)
    native = np.zeros(valid.shape, np.int16)
    native.ravel()[unique[keep]] = best[keep] + 1
    counts = np.bincount(native.ravel(), minlength=3 * k + 1)[1:]
    quality = np.zeros(valid.shape, np.float32)
    quality.ravel()[unique] = purity
    return hi, depth, native, quality, counts


def summaries(native, beta, aff, k):
    centers = []
    profiles = []
    for i in range(1, 3 * k + 1):
        m = native == i
        centers.append(apply_affine(aff, np.argwhere(m).mean(0)))
        profiles.append(beta[m].mean(0))
    return np.array(centers), np.array(profiles)
