"""Fill a small interior gap on an intact, regularly sampled surface chart."""

import numpy as np
from scipy import linalg


def plate_fill(xyz, gap):
    """Hold the surrounding coordinates fixed and minimize discrete bending energy."""
    xyz = np.asarray(xyz, dtype=np.float64)
    gap = np.asarray(gap, dtype=bool)
    if xyz.shape != (*gap.shape, 3) or not np.isfinite(xyz[~gap]).all():
        raise ValueError("Provide a rectangular XYZ chart with finite anchors.")
    if not gap.any():
        return xyz.copy()
    rr, cc = np.where(gap)
    if min(rr.min(), cc.min(), gap.shape[0]-1-rr.max(), gap.shape[1]-1-cc.max()) < 2:
        raise ValueError("An intact two-cell collar is required.")
    bounds = np.s_[rr.min()-2:rr.max()+3, cc.min()-2:cc.max()+3]
    mask = gap[bounds]
    chart = xyz[bounds]
    center = np.mean(chart[~mask], axis=0)
    anchored = np.where(mask[..., None], 0.0, chart - center).reshape(-1, 3)
    index = np.arange(mask.size).reshape(mask.shape)
    ids = np.full(mask.size, -1)
    ids[mask.ravel()] = np.arange(mask.sum())
    stencils = [
        ((index[:, :-2], index[:, 1:-1], index[:, 2:]), [1, -2, 1]),
        ((index[:-2], index[1:-1], index[2:]), [1, -2, 1]),
        ((index[:-1, :-1], index[:-1, 1:], index[1:, :-1], index[1:, 1:]),
         np.sqrt(2.0) * np.array([1, -1, -1, 1])),
    ]
    matrices, targets = [], []
    for nodes, weights in stencils:
        nodes = np.stack([a.ravel() for a in nodes], axis=1)
        nodes = nodes[(ids[nodes] >= 0).any(axis=1)]
        variables = ids[nodes]
        row, col = np.where(variables >= 0)
        matrix = np.zeros((len(nodes), mask.sum()))
        matrix[row, variables[row, col]] = np.asarray(weights)[col]
        matrices.append(matrix)
        targets.append(-np.einsum("j,ijk->ik", weights, anchored[nodes]))
    solution, _, rank, _ = linalg.lstsq(np.vstack(matrices), np.vstack(targets), lapack_driver="gelsy")
    if rank != mask.sum():
        raise ValueError("The known coordinates do not constrain a unique fill.")
    result = xyz.copy()
    result[gap] = solution + center
    return result
