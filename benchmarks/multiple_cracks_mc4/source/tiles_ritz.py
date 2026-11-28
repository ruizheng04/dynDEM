import numpy as np
from numpy.polynomial import chebyshev as C
from scipy import sparse
from scipy.sparse.linalg import splu


TILE_STRIDE = 3.5e-4
TILE_HALF = 2.5e-4
TILE_DEGREE = 5
ACT_DELTA = 0.05
ACT_ABS = 0.50
RING_THR = 0.60
EPS_TIKHONOV = 1e-12
CUTOFF_SCHUR = 1e-10
TILE_SVD_CUTOFF = 1e-8


def tile_centres(L, stride=TILE_STRIDE):

    n = int(round(L / stride))
    if n % 2 == 0:
        n += 1
    g = (np.arange(n) - (n - 1) / 2.0) * stride
    ix, iy = np.meshgrid(np.arange(n), np.arange(n), indexing='ij')
    return g, np.column_stack((ix.ravel(), iy.ravel())), np.column_stack((g[ix.ravel()], g[iy.ravel()]))


def tile_nodes(points, centre, half=TILE_HALF):
    return np.flatnonzero((np.abs(points[:, 0] - centre[0]) < half) & (np.abs(points[:, 1] - centre[1]) < half))


def tile_block(points, fixed, centre, half=TILE_HALF, p=TILE_DEGREE):

    N = len(points); nodes = tile_nodes(points, centre, half)
    a = (points[nodes, 0] - centre[0]) / half; b = (points[nodes, 1] - centre[1]) / half
    S = (C.chebvander(a, p - 1)[:, :, None] * C.chebvander(b, p - 1)[:, None, :]).reshape(len(nodes), -1)
    S *= ((1 - a * a) * (1 - b * b))[:, None]


    clamped = np.zeros(N, bool); clamped[np.asarray(fixed) // 2] = True
    S[clamped[nodes]] = 0.
    if S.size:
        U, sv, _ = np.linalg.svd(S, full_matrices=False)
        S = U[:, sv > TILE_SVD_CUTOFF * sv.max()] if sv.size and sv.max() > 0 else S[:, :0]
    m = S.shape[1]; rows = []; cols = []; vals = []
    for comp in (0, 1):
        rows.append(np.repeat(2 * nodes + comp, m)); cols.append(np.tile(np.arange(m) + comp * m, len(nodes)))
        vals.append(S.ravel())
    blk = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2 * N, 2 * m))
    keep = np.ones(2 * N); keep[np.asarray(fixed)] = 0.
    return sparse.diags(keep) @ blk


def activate(points, damage_parent, centres, grid_index, active_prev, half=TILE_HALF):

    dmean = float(damage_parent.mean()); n = len(centres)
    tmax = np.zeros(n)
    for k in range(n):
        nodes = tile_nodes(points, centres[k], half)
        tmax[k] = damage_parent[nodes].max() if len(nodes) else 0.
    new = (tmax >= dmean + ACT_DELTA) | (tmax >= ACT_ABS)
    ring_src = np.flatnonzero(tmax >= RING_THR)
    if len(ring_src):
        key = {tuple(g): k for k, g in enumerate(grid_index)}
        for k in ring_src:
            i, j = grid_index[k]
            for di in (-1, 0, 1):
                for dj in (-1, 0, 1):
                    q = key.get((i + di, j + dj))
                    if q is not None: new[q] = True
    active = np.asarray(active_prev, bool) | new
    events = dict(d_mean_parent=dmean, newly_active=np.flatnonzero(active & ~np.asarray(active_prev, bool)).tolist(),
                  n_active=int(active.sum()), rule=dict(delta=ACT_DELTA, abs=ACT_ABS, ring=RING_THR),
                  uses_reference_fields=False)
    return active, events


def assemble_tiles(points, fixed, centres, active, half=TILE_HALF, p=TILE_DEGREE):
    blocks = [tile_block(points, fixed, centres[k], half, p) for k in np.flatnonzero(active)]
    blocks = [b for b in blocks if b.shape[1] > 0]
    return sparse.hstack(blocks).tocsc() if blocks else None


def joint_ritz(A, r, Bd, T, free):

    Af = A[free][:, free].tocsr(); rf = r[free]; Bf = np.asarray(Bd)[free]
    AB = Af @ Bf; GBB = Bf.T @ AB; GBB = .5 * (GBB + GBB.T); gB = Bf.T @ rf
    cert = dict(nB=int(Bf.shape[1]), nT=0)
    if T is None:
        ev, V = np.linalg.eigh(GBB); keep = ev > CUTOFF_SCHUR * ev.max()
        cB = V[:, keep] @ ((V[:, keep].T @ gB) / ev[keep]); x_f = Bf @ cB
        cert.update(nB_kept=int(keep.sum()))
    else:
        Tf = T[free].tocsc(); AT = (Af @ Tf).tocsc()
        GTT = (Tf.T @ AT).tocsc(); GTT = .5 * (GTT + GTT.T)
        dg = GTT.diagonal()
        if np.any(dg <= 0): raise ValueError('EMPTY_OR_DEGENERATE_TILE_COLUMN')
        Dm = sparse.diags(1 / np.sqrt(dg))
        lu = splu((Dm @ GTT @ Dm + EPS_TIKHONOV * sparse.identity(len(dg))).tocsc())
        GTB = np.asarray(Tf.T @ AB)
        solveT = lambda Y: Dm @ lu.solve(np.asarray(Dm @ Y))
        X = solveT(GTB); gT = Tf.T @ rf; yT = solveT(gT)
        S = GBB - GTB.T @ X; S = .5 * (S + S.T)
        ev, V = np.linalg.eigh(S); keep = ev > CUTOFF_SCHUR * ev.max()
        cB = V[:, keep] @ ((V[:, keep].T @ (gB - GTB.T @ yT)) / ev[keep])
        cT = yT - X @ cB
        x_f = Bf @ cB + Tf @ cT
        cert.update(nT=int(Tf.shape[1]), nB_kept=int(keep.sum()), schur_min_over_max=float(ev[keep].min() / ev.max()))
    x = np.zeros(A.shape[0]); x[free] = x_f
    res = Af @ x_f - rf
    gal = [Bf.T @ res] + ([Tf.T @ res] if T is not None else [])
    gal_norm = np.sqrt(sum(float(v @ v) for v in gal)); ref = np.sqrt(float(gB @ gB) + (float(gT @ gT) if T is not None else 0.))
    cert.update(galerkin_residual_relative=float(gal_norm / max(ref, 1e-300)), energy_drop=float(.5 * x_f @ rf))
    return x, cert
