from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve


CONSISTENT_MASS_PATTERN = np.array([[2.0, 1.0, 1.0],
                                    [1.0, 2.0, 1.0],
                                    [1.0, 1.0, 2.0]])


LEGACY_RANK1_MASS_PATTERN = np.full((3, 3), 1.0 / 9.0)


TRI3_MIDEDGE_L = np.array([[0.5, 0.5, 0.0],
                           [0.0, 0.5, 0.5],
                           [0.5, 0.0, 0.5]])
TRI3_MIDEDGE_W = np.array([1.0, 1.0, 1.0]) / 3.0


@dataclass
class SolveCertificate:

    n_nodes: int = 0
    n_free: int = 0
    n_fixed: int = 0
    matrix_symmetry_absmax: float = 0.0
    matrix_symmetry_rel: float = 0.0
    linear_residual_abs: float = 0.0
    linear_residual_backward_error: float = 0.0
    bounds_min: float = 0.0
    bounds_max: float = 0.0
    bounds_violation: float = 0.0
    bounds_violated: bool = False
    irreversibility_min_delta: float = 0.0
    irreversibility_violation: float = 0.0
    irreversibility_violated: bool = False
    kkt_projected_residual_inf: float = 0.0
    kkt_projected_residual_2: float = 0.0
    n_active_lower: int = 0
    n_active_upper: int = 0
    energy: float = 0.0
    energy_prev: float = float('nan')
    energy_delta: float = float('nan')
    energy_increased: bool = False
    clipped_count: int = 0


    box_constrained: bool = False
    active_set_iters: int = 0
    n_active_lo: int = 0
    n_active_hi: int = 0
    bounds_min_delivered: float = 0.0
    bounds_max_delivered: float = 0.0
    bounds_violation_delivered: float = 0.0
    kkt_inf_post: float = 0.0

    bounds_vector: bool = False
    n_pinned_lo: int = 0
    n_pinned_hi: int = 0
    n_factorizations: int = 0
    max_active_set_iter: int = 0
    solve_wall_s: float = 0.0


    isotropic: bool = False
    notes: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def _tri_geometry(node_coords, tri_conn):
    coords = np.asarray(node_coords, dtype=np.float64)
    conn = np.asarray(tri_conn, dtype=np.int64)
    p0, p1, p2 = coords[conn[:, 0]], coords[conn[:, 1]], coords[conn[:, 2]]
    x0, y0 = p0[:, 0], p0[:, 1]
    x1, y1 = p1[:, 0], p1[:, 1]
    x2, y2 = p2[:, 0], p2[:, 1]
    area2 = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
    area = np.abs(area2) / 2.0
    if area.min() <= 0.0:
        raise ValueError('存在退化单元 (面积为 0)')
    denom = np.where(np.abs(area2) < 1e-300, 1e-300, area2)
    dNdx = np.stack([(y1 - y2) / denom, (y2 - y0) / denom, (y0 - y1) / denom], axis=1)
    dNdy = np.stack([(x2 - x1) / denom, (x0 - x2) / denom, (x1 - x0) / denom], axis=1)
    centroid = np.stack([(x0 + x1 + x2) / 3.0, (y0 + y1 + y2) / 3.0], axis=1)
    return coords, conn, area, dNdx, dNdy, centroid


def element_mass_matrices(area, coeff, consistent=True):

    area = np.asarray(area, dtype=np.float64)
    coeff = np.asarray(coeff, dtype=np.float64)
    pat = CONSISTENT_MASS_PATTERN / 12.0 if consistent else LEGACY_RANK1_MASS_PATTERN
    return (area * coeff)[:, None, None] * pat[None, :, :]


def analytic_mass_matrix(p0, p1, p2):

    a2 = ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]))
    A = abs(a2) / 2.0
    return A / 12.0 * CONSISTENT_MASS_PATTERN


def solve_reduced_symmetric(K, f, fixed_nodes=None, fixed_vals=None):

    K = csr_matrix(K)
    n = K.shape[0]
    f = np.asarray(f, dtype=np.float64).reshape(n)

    if fixed_nodes is None or len(np.atleast_1d(fixed_nodes)) == 0:
        free = np.arange(n)
        xc_idx = np.array([], dtype=np.int64)
        xc = np.array([])
    else:
        raw_idx = np.asarray(fixed_nodes, dtype=np.int64).reshape(-1)
        raw_val = np.asarray(fixed_vals, dtype=np.float64).reshape(-1)
        if raw_val.size == 1 and raw_idx.size > 1:
            raw_val = np.full(raw_idx.size, float(raw_val[0]))
        if raw_val.size != raw_idx.size:
            raise ValueError('fixed_nodes 与 fixed_vals 长度不一致')

        xc_idx, first = np.unique(raw_idx, return_index=True)
        xc = raw_val[first]
        mask = np.ones(n, dtype=bool)
        mask[xc_idx] = False
        free = np.nonzero(mask)[0]

    x = np.zeros(n)
    if xc_idx.size:
        x[xc_idx] = xc

    Kff = K[free][:, free].tocsr()
    rhs = f[free]
    if xc_idx.size:
        Kfc = K[free][:, xc_idx].tocsr()
        rhs = rhs - Kfc.dot(xc)

    sym_absmax = 0.0
    sym_rel = 0.0
    if Kff.shape[0] > 0:
        D = (Kff - Kff.T)
        sym_absmax = float(np.abs(D.data).max()) if D.nnz else 0.0
        kmax = float(np.abs(Kff.data).max()) if Kff.nnz else 1.0
        sym_rel = sym_absmax / max(kmax, 1e-300)
        xf = spsolve(Kff.tocsc(), rhs)
        xf = np.atleast_1d(xf)
        x[free] = xf
        r = Kff.dot(xf) - rhs
        res_abs = float(np.linalg.norm(r))
        knorm = float(np.abs(Kff).sum(axis=1).max()) if Kff.nnz else 1.0
        denom = knorm * float(np.linalg.norm(xf)) + float(np.linalg.norm(rhs))
        back_err = res_abs / max(denom, 1e-300)
    else:
        res_abs = 0.0
        back_err = 0.0

    info = {'free': free, 'fixed': xc_idx,
            'matrix_symmetry_absmax': sym_absmax,
            'matrix_symmetry_rel': sym_rel,
            'linear_residual_abs': res_abs,
            'linear_residual_backward_error': back_err,
            'Kff': Kff, 'rhs_free': rhs}
    return x, info


def _as_bound_vector(v, n, name):

    a = np.asarray(v, dtype=np.float64)
    if a.ndim == 0:
        return np.full(n, float(a)), True
    a = a.reshape(-1)
    if a.size == 1:
        return np.full(n, float(a[0])), True
    if a.size != n:
        raise ValueError(f'{name} 长度 {a.size} 与自由度数 {n} 不一致')
    return np.array(a, dtype=np.float64, copy=True), False


def projected_kkt_residual(K, f, d, lo=0.0, hi=1.0, tol=1e-12, free_mask=None):

    r = np.asarray(csr_matrix(K).dot(d)).reshape(-1) - np.asarray(f).reshape(-1)
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    at_lo = d <= lo + tol
    at_hi = d >= hi - tol
    pr = r.copy()
    pr[at_lo] = np.minimum(r[at_lo], 0.0)
    pr[at_hi] = np.maximum(r[at_hi], 0.0)
    pr[at_lo & at_hi] = 0.0
    if free_mask is not None:
        fm = np.asarray(free_mask, dtype=bool).reshape(-1)
        pr = pr[fm]
        at_lo = at_lo & fm
        at_hi = at_hi & fm
    return pr, int(at_lo.sum()), int(at_hi.sum())


class ActiveSetError(RuntimeError):
    pass


def solve_box_active_set(K, f, fixed_nodes=None, fixed_vals=None,
                         lo=0.0, hi=1.0, max_iter=50, mult_rtol=1e-14):

    Kc = csr_matrix(K)
    n = Kc.shape[0]
    f = np.asarray(f, dtype=np.float64).reshape(n)
    lo_v, lo_was_scalar = _as_bound_vector(lo, n, 'lo')
    hi_v, hi_was_scalar = _as_bound_vector(hi, n, 'hi')
    bad = np.nonzero(~(lo_v < hi_v))[0]
    if bad.size:
        i = int(bad[0])
        raise ValueError(f'需要逐节点 lo < hi, 首个违例在节点 {i}: '
                         f'lo={lo_v[i]!r}, hi={hi_v[i]!r} (共 {bad.size} 个违例)')

    if fixed_nodes is None or len(np.atleast_1d(fixed_nodes)) == 0:
        eq_idx = np.array([], dtype=np.int64)
        eq_val = np.array([], dtype=np.float64)
    else:
        raw_idx = np.asarray(fixed_nodes, dtype=np.int64).reshape(-1)
        raw_val = np.asarray(fixed_vals, dtype=np.float64).reshape(-1)
        if raw_val.size == 1 and raw_idx.size > 1:
            raw_val = np.full(raw_idx.size, float(raw_val[0]))
        eq_idx, first = np.unique(raw_idx, return_index=True)
        eq_val = raw_val[first]

    is_eq = np.zeros(n, dtype=bool)
    is_eq[eq_idx] = True

    state = np.zeros(n, dtype=np.int8)

    d_unconstrained = None
    last_info = None
    for it in range(1, int(max_iter) + 1):
        act_lo = np.nonzero((state == -1) & ~is_eq)[0]
        act_hi = np.nonzero((state == +1) & ~is_eq)[0]
        idx = np.concatenate([eq_idx, act_lo, act_hi]).astype(np.int64)
        val = np.concatenate([eq_val, lo_v[act_lo], hi_v[act_hi]])
        x, info = solve_reduced_symmetric(Kc, f, idx if idx.size else None,
                                          val if idx.size else None)
        last_info = info
        if it == 1:
            d_unconstrained = x.copy()

        free = (state == 0) & ~is_eq
        add_lo = free & (x < lo_v)
        add_hi = free & (x > hi_v)
        if add_lo.any() or add_hi.any():
            state[add_lo] = -1
            state[add_hi] = +1
            continue

        r = np.asarray(Kc.dot(x)).reshape(-1) - f
        scale = max(float(np.abs(r).max()), float(np.abs(f).max()), 1.0)
        mtol = float(mult_rtol) * scale
        rel_lo = (state == -1) & ~is_eq & (r < -mtol)
        rel_hi = (state == +1) & ~is_eq & (r > mtol)
        if rel_lo.any() or rel_hi.any():
            state[rel_lo | rel_hi] = 0
            continue

        out = dict(last_info)


        out.update({'d_unconstrained': d_unconstrained,
                    'active_set_iters': it,
                    'n_factorizations': it,
                    'bounds_lo': lo_v,
                    'bounds_hi': hi_v,
                    'bounds_vector': not (lo_was_scalar and hi_was_scalar),
                    'eq_fixed': eq_idx,
                    'eq_free': np.nonzero(~is_eq)[0],
                    'active_lo': np.nonzero(state == -1)[0],
                    'active_hi': np.nonzero(state == +1)[0],
                    'n_active_lo': int((state == -1).sum()),
                    'n_active_hi': int((state == +1).sum()),
                    'multiplier_tol': mtol,
                    'converged': True})
        return x, out

    raise ActiveSetError(
        f'主动集迭代 {max_iter} 次未稳定 (当前钳制 lo={int((state==-1).sum())}, '
        f'hi={int((state==+1).sum())})。按 WP-5 规定显式报错, 不回退到 np.clip。')


class AnisoPhaseFieldSolver:


    def __init__(self, node_coords, tri_conn, Gc, l, beta=0.0, theta_func=None,
                 tensor_type='A1', lm=None, use_effective_gc=False,
                 consistent_mass=True, verbose=True, box_constrained=True,
                 isotropic=False, max_active_set_iter=50,
                 active_set_multiplier_rtol=1e-14):
        (self.node_coords, self.tri_conn, self.area,
         self.dNdx, self.dNdy, self.centroid) = _tri_geometry(node_coords, tri_conn)
        self.Nn = self.node_coords.shape[0]
        self.Ne = self.tri_conn.shape[0]
        self.isotropic = bool(isotropic)
        if self.isotropic:


            overridden = []
            if float(beta) != 0.0:
                overridden.append(f'beta {float(beta):g} -> 0')
            if str(tensor_type).upper() != 'A1':
                overridden.append(f'tensor_type {tensor_type} -> A1 (未使用)')
            if use_effective_gc:
                overridden.append('use_effective_gc True -> False')
            beta = 0.0
            tensor_type = 'A1'
            use_effective_gc = False
        self.l = float(l)
        self.beta = float(beta)
        self.theta_func = theta_func
        self.tensor_type = str(tensor_type).upper()
        self.consistent_mass = bool(consistent_mass)
        self.box_constrained = bool(box_constrained)
        self.max_active_set_iter = int(max_active_set_iter)
        self.active_set_multiplier_rtol = float(active_set_multiplier_rtol)
        if not np.isfinite(self.active_set_multiplier_rtol) or self.active_set_multiplier_rtol <= 0.0:
            raise ValueError('active_set_multiplier_rtol 必须是有限正数')
        self.Gc_raw = float(Gc)

        if verbose:
            if self.isotropic:
                print('  各向同性模式 isotropic=True: B = I (无结构张量), beta = 0 '
                      '(无 beta 各向异性), 有效 Gc 修正 OFF, theta 不参与装配'
                      + (f'; 已覆盖: {", ".join(overridden)}' if overridden else ''))
            else:
                print(f'  各向异性模式: tensor_type={self.tensor_type}, '
                      f'beta={self.beta:g}, 有效 Gc 修正 '
                      f'{"ON" if use_effective_gc else "OFF"}')

        if use_effective_gc:
            if lm is None:
                lm = self.min_edge_length()
            self.lm = float(lm)
            f_beta = 1.0 - self.beta / 1000.0
            self.Gc = self.Gc_raw * (1.0 - (self.lm / self.l) * f_beta)
            if verbose:
                print(f'  有效 Gc: {self.Gc_raw:.6f} -> {self.Gc:.6f} N/mm '
                      f'(lm={self.lm:.6e}, l={self.l:.6e}, beta={self.beta:g})')
        else:
            self.lm = None if lm is None else float(lm)
            self.Gc = self.Gc_raw
            if verbose:
                print(f'  使用原始 Gc: {self.Gc:.6f} N/mm (未做有效 Gc 修正)')

        self._last_energy = None


    def min_edge_length(self):
        p0 = self.node_coords[self.tri_conn[:, 0]]
        p1 = self.node_coords[self.tri_conn[:, 1]]
        p2 = self.node_coords[self.tri_conn[:, 2]]
        e = np.concatenate([np.linalg.norm(p1 - p0, axis=1),
                            np.linalg.norm(p2 - p1, axis=1),
                            np.linalg.norm(p0 - p2, axis=1)])
        return float(e.min())

    def _theta(self, theta_gauss):
        if theta_gauss is None:
            if self.theta_func is None:
                raise ValueError('各向异性装配需要 theta: 请传 theta_gauss 或在构造时给 '
                                 'theta_func (各向同性算例请用 isotropic=True)')
            theta_gauss = self.theta_func(self.centroid[:, 0], self.centroid[:, 1])
        return np.asarray(theta_gauss, dtype=np.float64).reshape(self.Ne)


    def structure_tensor_stiffness(self, theta_gauss=None):

        dN = np.stack([self.dNdx, self.dNdy], axis=-1)
        grad = np.einsum('eik,ejk->eij', dN, dN)
        if self.isotropic:
            return self.Gc * self.l * self.area[:, None, None] * grad
        th = self._theta(theta_gauss)
        c, s = np.cos(th), np.sin(th)
        a = np.stack([c, s], axis=-1)
        dN_dot_a = np.einsum('eij,ej->ei', dN, a)
        aniso = dN_dot_a[:, :, None] * dN_dot_a[:, None, :]
        if self.tensor_type in ('A1', 'A2'):
            core = grad + self.beta * aniso
        elif self.tensor_type == 'A3':
            core = self.beta * grad + (1.0 - self.beta) * aniso
        else:
            raise ValueError(f'未知结构张量类型: {self.tensor_type}')
        return self.Gc * self.l * self.area[:, None, None] * core

    def assemble(self, H_gauss, theta_gauss=None, extra_source_nodal=None,
                 extra_source_elem=None):

        H = np.asarray(H_gauss, dtype=np.float64).reshape(self.Ne)
        Kg_e = self.structure_tensor_stiffness(theta_gauss)
        coeff = self.Gc / self.l + 2.0 * H
        M_e = element_mass_matrices(self.area, coeff, consistent=self.consistent_mass)
        f_e = (2.0 * H * self.area / 3.0)[:, None] * np.ones((1, 3))

        conn = self.tri_conn
        rows = np.repeat(conn.ravel(), 3)
        cols = np.tile(conn, (1, 3)).ravel()
        Kg = coo_matrix((Kg_e.reshape(-1), (rows, cols)),
                        shape=(self.Nn, self.Nn)).tocsr()
        M = coo_matrix((M_e.reshape(-1), (rows, cols)),
                       shape=(self.Nn, self.Nn)).tocsr()
        f = np.bincount(conn.ravel(), weights=f_e.ravel(), minlength=self.Nn)

        if extra_source_elem is not None:
            se = np.asarray(extra_source_elem, dtype=np.float64).reshape(self.Ne)
            fe = (se * self.area / 3.0)[:, None] * np.ones((1, 3))
            f = f + np.bincount(conn.ravel(), weights=fe.ravel(), minlength=self.Nn)
        if extra_source_nodal is not None:
            f = f + np.asarray(extra_source_nodal, dtype=np.float64).reshape(self.Nn)

        K = (Kg + M).tocsr()
        return K, f, {'K_grad': Kg, 'M': M, 'H': H}

    def integrate_source(self, func):

        coords, conn = self.node_coords, self.tri_conn
        p = np.stack([coords[conn[:, 0]], coords[conn[:, 1]], coords[conn[:, 2]]], axis=1)
        out = np.zeros(self.Nn)
        for L, w in zip(TRI3_MIDEDGE_L, TRI3_MIDEDGE_W):
            xq = np.einsum('k,ekd->ed', L, p)
            fq = np.asarray(func(xq[:, 0], xq[:, 1]), dtype=np.float64).reshape(self.Ne)
            contrib = (w * self.area * fq)[:, None] * L[None, :]
            out += np.bincount(conn.ravel(), weights=contrib.ravel(), minlength=self.Nn)
        return out


    def energy(self, d, H_gauss, theta_gauss=None):

        K, f, parts = self.assemble(H_gauss, theta_gauss)
        d = np.asarray(d, dtype=np.float64).reshape(self.Nn)
        H = parts['H']
        return float(0.5 * d.dot(K.dot(d)) - f.dot(d) + np.sum(H * self.area))


    def solve(self, H_gauss, theta_gauss=None, fixed_nodes=None, fixed_vals=None,
              d_prev=None, clip=True, extra_source_nodal=None, extra_source_elem=None,
              certificate=True, box_constrained=None, max_active_set_iter=None,
              lo=0.0, hi=1.0):

        K, f, parts = self.assemble(H_gauss, theta_gauss,
                                    extra_source_nodal=extra_source_nodal,
                                    extra_source_elem=extra_source_elem)
        if box_constrained is None:
            box_constrained = getattr(self, 'box_constrained', True)
        if max_active_set_iter is None:
            max_active_set_iter = getattr(self, 'max_active_set_iter', 50)
        use_box = bool(box_constrained) and bool(clip)
        lo_v, lo_scalar = _as_bound_vector(lo, self.Nn, 'lo')
        hi_v, hi_scalar = _as_bound_vector(hi, self.Nn, 'hi')

        cert = SolveCertificate()
        cert.bounds_vector = not (lo_scalar and hi_scalar)
        cert.isotropic = bool(self.isotropic)
        cert.max_active_set_iter = int(max_active_set_iter)
        t_solve = time.perf_counter()
        if use_box:
            d, info = solve_box_active_set(K, f, fixed_nodes, fixed_vals,
                                           lo=lo_v, hi=hi_v,
                                           max_iter=max_active_set_iter,
                                           mult_rtol=self.active_set_multiplier_rtol)
            d_raw = info['d_unconstrained']
            cert.box_constrained = True
            cert.active_set_iters = int(info['active_set_iters'])
            cert.n_factorizations = int(info['n_factorizations'])
            cert.n_active_lo = int(info['n_active_lo'])
            cert.n_active_hi = int(info['n_active_hi'])
            cert.clipped_count = cert.n_active_lo + cert.n_active_hi
        else:
            d_raw, info = solve_reduced_symmetric(K, f, fixed_nodes, fixed_vals)
            d = np.clip(d_raw, lo_v, hi_v) if clip else d_raw
            cert.box_constrained = False
            cert.active_set_iters = 1
            cert.n_factorizations = 1
            cert.clipped_count = int(np.sum(d != d_raw))
        cert.solve_wall_s = float(time.perf_counter() - t_solve)
        cert.n_pinned_lo = cert.n_active_lo
        cert.n_pinned_hi = cert.n_active_hi

        cert.n_nodes = self.Nn

        eq_fixed = info.get('eq_fixed', info['fixed'])
        cert.n_fixed = int(len(eq_fixed))
        cert.n_free = int(self.Nn - cert.n_fixed)
        cert.matrix_symmetry_absmax = info['matrix_symmetry_absmax']
        cert.matrix_symmetry_rel = info['matrix_symmetry_rel']
        cert.linear_residual_abs = info['linear_residual_abs']
        cert.linear_residual_backward_error = info['linear_residual_backward_error']


        cert.bounds_min = float(d_raw.min())
        cert.bounds_max = float(d_raw.max())
        cert.bounds_violation = float(max(0.0, float((lo_v - d_raw).max()),
                                          float((d_raw - hi_v).max())))
        cert.bounds_violated = bool(cert.bounds_violation > 1e-12)

        cert.bounds_min_delivered = float(d.min())
        cert.bounds_max_delivered = float(d.max())
        cert.bounds_violation_delivered = float(max(0.0, float((lo_v - d).max()),
                                                    float((d - hi_v).max()))) \
            if clip else 0.0

        if d_prev is not None:
            dp = np.asarray(d_prev, dtype=np.float64).reshape(self.Nn)
            delta = d - dp
            cert.irreversibility_min_delta = float(delta.min())
            cert.irreversibility_violation = float(max(0.0, -delta.min()))
            cert.irreversibility_violated = bool(cert.irreversibility_violation > 1e-12)

        pr, n_lo, n_hi = projected_kkt_residual(K, f, d, lo=lo_v, hi=hi_v)
        cert.kkt_projected_residual_inf = float(np.abs(pr).max()) if pr.size else 0.0
        cert.kkt_projected_residual_2 = float(np.linalg.norm(pr))
        cert.n_active_lower = n_lo
        cert.n_active_upper = n_hi


        free_mask = np.ones(self.Nn, dtype=bool)
        if len(eq_fixed):
            free_mask[np.asarray(eq_fixed, dtype=np.int64)] = False
        pr_post, _, _ = projected_kkt_residual(K, f, d, lo=lo_v, hi=hi_v,
                                               free_mask=free_mask)
        cert.kkt_inf_post = float(np.abs(pr_post).max()) if pr_post.size else 0.0

        H = parts['H']
        cert.energy = float(0.5 * d.dot(K.dot(d)) - f.dot(d) + np.sum(H * self.area))
        if self._last_energy is not None:
            cert.energy_prev = self._last_energy
            cert.energy_delta = cert.energy - self._last_energy
            cert.energy_increased = bool(cert.energy_delta > 1e-12)
        self._last_energy = cert.energy

        if not self.consistent_mass:
            cert.notes.append('consistent_mass=False (legacy rank-1 centroid quadrature)')
        if self.isotropic:
            cert.notes.append('isotropic=True (B = I, beta=0, no effective-Gc correction)')
        if cert.bounds_vector:
            cert.notes.append('vector box bounds (per-node lo/hi)')
        if use_box:
            cert.notes.append(f'box-constrained active set, {cert.active_set_iters} iter(s), '
                              f'{cert.n_active_lo} at lo / {cert.n_active_hi} at hi')
        elif clip:
            cert.notes.append('legacy path: unconstrained solve + np.clip (WP-3 behaviour)')
        return (d, cert) if certificate else d

    def reset_energy_history(self):
        self._last_energy = None


    def get_energy_state(self):
        return self._last_energy

    def set_energy_state(self, value):
        self._last_energy = None if value is None else float(value)
