from sent_runtime.paths import EXTERNAL as PORTABLE_EXTERNAL
from dataclasses import dataclass
from pathlib import Path
import hashlib, importlib.util, sys, contextlib
import numpy as np
from pure_physics_v1 import assemble_at2_phase_hessian, assemble_at2_phase_linear_term
from pure_phase_acceptance_v1 import assess_phase
import pure_runtime_guards_v1 as guards
SOURCE = Path(str(PORTABLE_EXTERNAL / 'phase_field/phase_fem.py'))
SOURCE_SHA = '50f479d72c74d3777528150d9c0041739d101da7702324c176e497209ed3c7f0'
loader = guards.PinnedSourceLoader('v24_revision1_bound_phase_fem', str(SOURCE), SOURCE_SHA)
spec = importlib.util.spec_from_file_location(loader.name, str(SOURCE), loader=loader)
phase_fem = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = phase_fem
loader.exec_module(phase_fem)
ActiveSetError = phase_fem.ActiveSetError
_issued = {}

def fingerprint(A, b, lo):
    h = hashlib.sha256()
    for x in (np.array(A.shape), A.indptr, A.indices, A.data, b, lo):
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()

@dataclass(frozen=True)
class PhaseProblem:
    matrix: object
    rhs: np.ndarray
    lower: np.ndarray

def assemble_phase_problem(points, triangles, history, lower, *, gc, ell):
    lower = np.array(lower, dtype=float, copy=True)
    if lower.shape != (len(points),) or not np.isfinite(lower).all() or np.any(lower < 0) or np.any(lower > 1):
        raise ValueError('invalid phase parent')
    if not np.isfinite(history).all() or np.any(history < 0) or gc <= 0 or (ell <= 0):
        raise ValueError('invalid phase physics')
    A = assemble_at2_phase_hessian(points=points, triangles=triangles, element_history=history, gc=gc, length_scale=ell)
    b = assemble_at2_phase_linear_term(points=points, triangles=triangles, element_history=history)
    p = PhaseProblem(A, b, lower)
    _issued[id(p)] = (p, fingerprint(A, b, lower))
    return p

def validate_problem(p):
    entry = _issued.get(id(p))
    if entry is None or entry[0] is not p or entry[1] != fingerprint(p.matrix, p.rhs, p.lower):
        raise ValueError('UNREGISTERED_OR_CHANGED_PHASE_OPERATOR')

@dataclass
class PhaseResult:
    damage: np.ndarray
    passed: bool
    certificate: dict
    visits: tuple = ()
    accepted_branch_states: dict = None

def solve_phase_fem(problem, *, fixed=(), fixed_values=(), accepted_branch_states=None):
    validate_problem(problem)
    (A, b, lower) = (problem.matrix, problem.rhs, problem.lower)
    n = len(lower)
    ids = np.asarray(fixed, dtype=np.int64)
    vals = np.asarray(fixed_values, dtype=float)
    if ids.ndim != 1 or vals.shape != ids.shape or len(np.unique(ids)) != len(ids) or np.any(ids < 0) or np.any(ids >= n):
        raise ValueError('invalid phase equality')
    if not np.isfinite(vals).all() or np.any(vals < lower[ids]) or np.any(vals > 1):
        raise ValueError('infeasible phase equality')
    pinned = lower == 1
    pinned[ids] = True
    values = np.ones(n)
    values[ids] = vals
    free = np.flatnonzero(~pinned)
    K = A[free][:, free].tocsr()
    f = b[free] - A[free][:, pinned] @ values[pinned]
    d = values.copy()
    info = dict(active_set_iters=0, n_factorizations=0, n_active_lo=0, n_active_hi=0)
    guard = guards.ACTIVE_GUARD
    context = guard.phase(problem, K, f, free, pinned, values) if guard is not None else contextlib.nullcontext()
    try:
        with context:
            if len(free):
                (candidate, info) = phase_fem.solve_box_active_set(K, f, lo=lower[free], hi=1.0, max_iter=200, mult_rtol=1e-14)
                d[free] = candidate
        gate = assess_phase(A, b, d, lower, fixed=ids, fixed_values=vals)
        cert = {k: int(info[k]) for k in ('active_set_iters', 'n_factorizations', 'n_active_lo', 'n_active_hi')}
        cert.update(gate, source_sha256=SOURCE_SHA, n_equalities=int(pinned.sum()), mult_rtol=1e-14)
        return PhaseResult(d, gate['passed'], cert, accepted_branch_states=dict(accepted_branch_states or {}))
    finally:
        _issued.pop(id(problem), None)
