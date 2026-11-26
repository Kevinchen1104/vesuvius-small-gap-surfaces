"""SciPy implementation of the pinned VC3D residuals, with the same fixed collar."""

import numpy as np
from scipy import ndimage, optimize, sparse


def shell_seed(coords, gap):
    valid = ~gap
    result = np.where(valid[..., None], coords, 0.)
    cross = np.array([[0,1,0], [1,0,1], [0,1,0]])
    for _ in range(64):
        if valid.all():
            return result
        n = ndimage.convolve(valid.astype(float), cross, mode="constant")
        fill = ~valid & (n > 0)
        means = ndimage.convolve(result, cross[..., None], mode="constant")
        result[fill] = means[fill] / n[fill, None]
        valid |= fill
    raise ValueError("Diffusion seed did not reach the hole.")


def build_problem(xyz, gap, unit):
    center = xyz[~gap].mean(axis=0)
    base = shell_seed((xyz-center)/unit, gap).reshape(-1, 3)
    grid = np.arange(gap.size).reshape(gap.shape)
    ids = np.full(gap.size, -1)
    ids[gap.ravel()] = np.arange(gap.sum())
    def collect(*sets):
        nodes = np.concatenate([np.stack([a.ravel() for a in family], axis=1) for family in sets])
        return nodes[(ids[nodes] >= 0).any(axis=1)]
    edges = collect((grid[:, :-1], grid[:, 1:]), (grid[:-1], grid[1:]))
    triples = collect((grid[:, :-2], grid[:, 1:-1], grid[:, 2:]), (grid[:-2], grid[1:-1], grid[2:]))
    edge_row, edge_col = np.where(ids[edges] >= 0)
    triple_row, triple_col = np.where(ids[triples] >= 0)
    columns = np.concatenate([ids[edges[edge_row, edge_col]], ids[triples[triple_row, triple_col]]])
    columns = (3 * columns[:, None] + np.arange(3)).ravel()
    rows = np.repeat(np.r_[edge_row, len(edges) + triple_row], 3)
    shape = (len(edges) + len(triples), 3 * gap.sum())
    def evaluate(vector, jac=False):
        points = base.copy()
        points[gap.ravel()] = vector.reshape(-1, 3)
        a, b = points[edges].transpose(1, 0, 2)
        delta = a-b
        length = np.linalg.norm(delta, axis=1)
        safe = np.where(length > 0, length, 1.)
        low = length < 1
        e = np.where(length == 0, -1, np.where(low, 1 / safe - 1, length - 1))
        a, b, c = points[triples].transpose(1, 0, 2)
        v, w = b-a, c-b
        lv, lw = np.linalg.norm(v, axis=1), np.linalg.norm(w, axis=1)
        ok = (lv * unit > 1e-12) & (lw * unit > 1e-12)
        lv = np.where(ok, lv, 1.)
        lw = np.where(ok, lw, 1.)
        v, w = v/lv[:, None], w/lw[:, None]
        dot = np.einsum("ij,ij->i", v, w)
        if not jac:
            return np.r_[e, np.where(ok, 1-dot, 0.)]
        de = (np.where(low, -1 / safe**2, 1.)/safe)[:, None] * delta
        dv = np.where(ok[:, None], (dot[:, None]*v-w)/lv[:, None], 0.)
        dw = np.where(ok[:, None], (dot[:, None]*w-v)/lw[:, None], 0.)
        je = np.stack((de, -de), axis=1)[edge_row, edge_col]
        jt = np.stack((-dv, dv-dw, dw), axis=1)[triple_row, triple_col]
        return sparse.csr_matrix((np.vstack((je,jt)).ravel(), (rows, columns)), shape=shape)
    return base[gap.ravel()].ravel(), evaluate, center


def reference_fill(xyz, gap, unit, budget=200):
    seed, evaluate, center = build_problem(xyz, gap, unit)
    fit = optimize.least_squares(evaluate, seed, jac=lambda v: evaluate(v, True),
                                 max_nfev=budget, ftol=1e-8, gtol=1e-8, xtol=1e-8,
                                 tr_options={"atol": 1e-10, "btol": 1e-10})
    result = xyz.copy()
    result[gap] = fit.x.reshape(-1, 3)*unit + center
    return result, dict(status=fit.status, nfev=fit.nfev, cost=float(fit.cost))
