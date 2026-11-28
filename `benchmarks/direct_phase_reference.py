from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve


@dataclass(frozen=True)
class PhaseReferenceSystem:
    matrix: csr_matrix
    rhs: np.ndarray
    constant: float
    element_areas: np.ndarray


@dataclass(frozen=True)
class PhaseReferenceSolve:
    solution: np.ndarray
    objective: float
    projected_kkt_inf: float
    iterations: int
    converged: bool
    initialization: str


@dataclass(frozen=True)
class PhaseReferenceAudit:
    direct_solution: np.ndarray
    direct_objective: float
    neural_objective: float
    neural_phase_total_energy_gap_relative: float
    neural_direct_relative_A_norm: float
    projected_KKT_inf: float
    multistart_relative_solution_difference: float
    starts: tuple[dict, ...]


def _validate_mesh(
    points: np.ndarray, triangles: np.ndarray, element_history: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = np.asarray(points, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    history = np.asarray(element_history, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points must have shape (N, 2)")
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("triangles must have shape (M, 3)")
    if history.shape != (triangles.shape[0],):
        raise ValueError("element_history must contain one value per triangle")
    if np.any(triangles < 0) or np.any(triangles >= points.shape[0]):
        raise ValueError("triangle connectivity is out of range")
    if not np.all(np.isfinite(points)) or not np.all(np.isfinite(history)):
        raise ValueError("mesh and history must be finite")
    if np.any(history < 0.0):
        raise ValueError("history must be non-negative")
    return points, triangles, history


def assemble_direct_phase_system(
    *,
    points: np.ndarray,
    triangles: np.ndarray,
    element_history: np.ndarray,
    gc: float,
    length_scale: float,
) -> PhaseReferenceSystem:


    if gc <= 0.0 or length_scale <= 0.0:
        raise ValueError("gc and length_scale must be positive")
    points, triangles, history = _validate_mesh(points, triangles, element_history)
    vertices = points[triangles]
    twice_area = (
        (vertices[:, 1, 0] - vertices[:, 0, 0])
        * (vertices[:, 2, 1] - vertices[:, 0, 1])
        - (vertices[:, 2, 0] - vertices[:, 0, 0])
        * (vertices[:, 1, 1] - vertices[:, 0, 1])
    )
    areas = 0.5 * np.abs(twice_area)
    if np.any(areas <= 0.0):
        raise ValueError("triangles must have positive area")


    signed_twice = twice_area
    grad = np.empty((triangles.shape[0], 3, 2), dtype=np.float64)
    grad[:, 0, 0] = (vertices[:, 1, 1] - vertices[:, 2, 1]) / signed_twice
    grad[:, 0, 1] = (vertices[:, 2, 0] - vertices[:, 1, 0]) / signed_twice
    grad[:, 1, 0] = (vertices[:, 2, 1] - vertices[:, 0, 1]) / signed_twice
    grad[:, 1, 1] = (vertices[:, 0, 0] - vertices[:, 2, 0]) / signed_twice
    grad[:, 2, 0] = (vertices[:, 0, 1] - vertices[:, 1, 1]) / signed_twice
    grad[:, 2, 1] = (vertices[:, 1, 0] - vertices[:, 0, 0]) / signed_twice

    local_stiffness = areas[:, None, None] * np.einsum("eik,ejk->eij", grad, grad)
    mass_template = np.asarray(
        [[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]],
        dtype=np.float64,
    )
    local_mass = areas[:, None, None] / 12.0 * mass_template[None, :, :]
    mass_coefficient = gc / length_scale + 2.0 * history
    local_matrix = (
        gc * length_scale * local_stiffness
        + mass_coefficient[:, None, None] * local_mass
    )
    rows = np.repeat(triangles[:, :, None], 3, axis=2).reshape(-1)
    columns = np.repeat(triangles[:, None, :], 3, axis=1).reshape(-1)
    matrix = coo_matrix(
        (local_matrix.reshape(-1), (rows, columns)),
        shape=(points.shape[0], points.shape[0]),
    ).tocsr()
    matrix.sum_duplicates()

    rhs = np.zeros(points.shape[0], dtype=np.float64)
    local_rhs = (2.0 * history * areas / 3.0)[:, None] * np.ones((1, 3))
    np.add.at(rhs, triangles.reshape(-1), local_rhs.reshape(-1))
    constant = float(np.sum(history * areas))
    return PhaseReferenceSystem(matrix, rhs, constant, areas)


def phase_quadratic_objective(
    system: PhaseReferenceSystem, damage: np.ndarray
) -> float:
    damage = np.asarray(damage, dtype=np.float64)
    if damage.shape != system.rhs.shape:
        raise ValueError("damage shape does not match the reference system")
    return float(
        0.5 * damage @ system.matrix.dot(damage)
        - system.rhs @ damage
        + system.constant
    )


def projected_kkt_residual(
    system: PhaseReferenceSystem,
    damage: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray | float = 1.0,
    *,
    bound_tolerance: float = 1.0e-10,
) -> np.ndarray:
    damage = np.asarray(damage, dtype=np.float64)
    lower = np.asarray(lower, dtype=np.float64)
    upper_array = np.broadcast_to(np.asarray(upper, dtype=np.float64), damage.shape)
    gradient = system.matrix.dot(damage) - system.rhs
    residual = gradient.copy()
    at_lower = damage <= lower + bound_tolerance
    at_upper = damage >= upper_array - bound_tolerance
    residual[at_lower] = np.minimum(gradient[at_lower], 0.0)
    residual[at_upper] = np.maximum(gradient[at_upper], 0.0)
    return residual


def _active_set_polish(
    system: PhaseReferenceSystem,
    initial: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    tolerance: float,
    maximum_iterations: int,
) -> tuple[np.ndarray, int]:
    x = np.clip(np.asarray(initial, dtype=np.float64), lower, upper)
    previous_active: tuple[bytes, bytes] | None = None
    for iteration in range(1, maximum_iterations + 1):
        gradient = system.matrix.dot(x) - system.rhs
        active_lower = (x <= lower + tolerance) & (gradient >= 0.0)
        active_upper = (x >= upper - tolerance) & (gradient <= 0.0)
        free = ~(active_lower | active_upper)
        active_key = (active_lower.tobytes(), active_upper.tobytes())
        candidate = x.copy()
        candidate[active_lower] = lower[active_lower]
        candidate[active_upper] = upper[active_upper]
        if np.any(free):
            fixed = ~free
            rhs_free = system.rhs[free]
            if np.any(fixed):
                rhs_free = rhs_free - system.matrix[free][:, fixed].dot(candidate[fixed])
            candidate[free] = np.asarray(
                spsolve(system.matrix[free][:, free], rhs_free), dtype=np.float64
            )
        candidate = np.clip(candidate, lower, upper)
        residual = projected_kkt_residual(
            system, candidate, lower, upper, bound_tolerance=tolerance
        )
        x = candidate
        if np.max(np.abs(residual), initial=0.0) <= tolerance:
            return x, iteration
        if active_key == previous_active:
            return x, iteration
        previous_active = active_key
    return x, maximum_iterations


def solve_direct_phase_reference(
    *,
    system: PhaseReferenceSystem,
    lower: np.ndarray,
    initial: np.ndarray,
    initialization: str,
    upper: float = 1.0,
    kkt_tolerance: float = 1.0e-10,
    maximum_iterations: int = 2000,
) -> PhaseReferenceSolve:
    lower = np.asarray(lower, dtype=np.float64)
    initial = np.asarray(initial, dtype=np.float64)
    upper_array = np.full_like(lower, float(upper))
    if lower.shape != system.rhs.shape or initial.shape != system.rhs.shape:
        raise ValueError("lower and initial must match the system size")
    if np.any(lower < 0.0) or np.any(lower > upper_array):
        raise ValueError("invalid phase bounds")
    x0 = np.clip(initial, lower, upper_array)

    def objective(x: np.ndarray) -> tuple[float, np.ndarray]:
        gradient = system.matrix.dot(x) - system.rhs
        value = 0.5 * x @ system.matrix.dot(x) - system.rhs @ x + system.constant
        return float(value), np.asarray(gradient, dtype=np.float64)

    result = minimize(
        objective,
        x0,
        method="L-BFGS-B",
        jac=True,
        bounds=list(zip(lower, upper_array)),
        options={
            "maxiter": int(maximum_iterations),
            "ftol": 1.0e-15,
            "gtol": min(float(kkt_tolerance), 1.0e-12),
            "maxcor": 20,
            "maxls": 50,
        },
    )
    polished, polish_iterations = _active_set_polish(
        system,
        np.asarray(result.x),
        lower,
        upper_array,
        tolerance=float(kkt_tolerance),
        maximum_iterations=100,
    )
    kkt = projected_kkt_residual(
        system, polished, lower, upper_array, bound_tolerance=kkt_tolerance
    )
    kkt_inf = float(np.max(np.abs(kkt), initial=0.0))
    return PhaseReferenceSolve(
        solution=polished,
        objective=phase_quadratic_objective(system, polished),
        projected_kkt_inf=kkt_inf,
        iterations=int(getattr(result, "nit", 0)) + polish_iterations,
        converged=bool(kkt_inf <= kkt_tolerance),
        initialization=str(initialization),
    )


def audit_neural_phase_against_direct_reference(
    *,
    points: np.ndarray,
    triangles: np.ndarray,
    element_history: np.ndarray,
    previous_damage: np.ndarray,
    neural_damage: np.ndarray,
    gc: float,
    length_scale: float,
    kkt_tolerance: float = 1.0e-10,
) -> PhaseReferenceAudit:
    system = assemble_direct_phase_system(
        points=points,
        triangles=triangles,
        element_history=element_history,
        gc=gc,
        length_scale=length_scale,
    )
    lower = np.asarray(previous_damage, dtype=np.float64)
    neural = np.clip(np.asarray(neural_damage, dtype=np.float64), lower, 1.0)
    starts: Iterable[tuple[str, np.ndarray]] = (
        ("previous_damage", lower),
        ("neural_damage", neural),
        ("previous_neural_midpoint", 0.5 * (lower + neural)),
    )
    solves = tuple(
        solve_direct_phase_reference(
            system=system,
            lower=lower,
            initial=value,
            initialization=name,
            kkt_tolerance=kkt_tolerance,
        )
        for name, value in starts
    )
    best = min(solves, key=lambda item: item.objective)
    denominator = max(np.linalg.norm(best.solution), 1.0e-300)
    multistart = max(
        np.linalg.norm(item.solution - best.solution) / denominator for item in solves
    )
    difference = neural - best.solution
    a_difference = max(float(difference @ system.matrix.dot(difference)), 0.0)
    a_reference = max(float(best.solution @ system.matrix.dot(best.solution)), 1.0e-300)
    neural_objective = phase_quadratic_objective(system, neural)
    energy_gap = (neural_objective - best.objective) / max(abs(best.objective), 1.0e-300)
    return PhaseReferenceAudit(
        direct_solution=best.solution,
        direct_objective=best.objective,
        neural_objective=neural_objective,
        neural_phase_total_energy_gap_relative=float(energy_gap),
        neural_direct_relative_A_norm=float(np.sqrt(a_difference / a_reference)),
        projected_KKT_inf=float(max(item.projected_kkt_inf for item in solves)),
        multistart_relative_solution_difference=float(multistart),
        starts=tuple(
            {
                **asdict(item),
                "solution": None,
            }
            for item in solves
        ),
    )


__all__ = [
    "PhaseReferenceSystem",
    "PhaseReferenceSolve",
    "PhaseReferenceAudit",
    "assemble_direct_phase_system",
    "phase_quadratic_objective",
    "projected_kkt_residual",
    "solve_direct_phase_reference",
    "audit_neural_phase_against_direct_reference",
]
