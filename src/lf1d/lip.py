"""One-dimensional Lip-field operators, independent of the optimization solver."""
import numpy as np


def pi_lower(d, h_over_l):
    """Lower Lipschitz envelope on a uniform, spatially ordered mesh."""
    out = np.asarray(d, dtype=float).copy()
    for i in range(1, len(out)):
        out[i] = min(out[i], out[i-1] + h_over_l)
    for i in range(len(out)-2, -1, -1):
        out[i] = min(out[i], out[i+1] + h_over_l)
    return out


def pi_upper(d, h_over_l):
    """Upper Lipschitz envelope."""
    return -pi_lower(-np.asarray(d, dtype=float), h_over_l)


def free_dofs(lower, upper, h_over_l, atol=None):
    if atol is None:
        atol = max(1e-12, 1e-3*h_over_l)
    return np.flatnonzero(~np.isclose(lower, upper, rtol=1e-8, atol=atol))


def max_lipschitz_jump(d):
    return float(np.max(np.abs(np.diff(d)), initial=0.0))


def lip_constraints(d, idx, edges, h_over_l):
    """Sparse inequalities A*x + b >= 0, with fixed neighbours in b.

    Rows contain the two signs of the damage difference on each edge.
    """
    dof = np.full(len(d), -1, dtype=int)
    dof[idx] = np.arange(len(idx))
    offsets, cols, values, b = [0], [], [], []
    for i, j in edges:
        if dof[i] < 0 and dof[j] < 0:
            continue
        for sign in (-1.0, 1.0):
            bx = h_over_l
            row = []
            for k, a in ((i, sign), (j, -sign)):
                if dof[k] >= 0:
                    row.append((dof[k], a))
                else:
                    bx += a*d[k]
            for k, a in row:
                cols.append(k)
                values.append(a)
            b.append(bx)
            offsets.append(len(cols))
    return (np.asarray(offsets, dtype=np.int64), np.asarray(cols, dtype=np.int64),
            np.asarray(values, dtype=float)), np.asarray(b, dtype=float)
