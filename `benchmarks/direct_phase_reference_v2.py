from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
from scipy.sparse.linalg import spsolve

from .direct_phase_reference import (
    PhaseReferenceSystem,
    assemble_direct_phase_system,
    phase_quadratic_objective,
    projected_kkt_residual,
)


@dataclass(frozen=True)
class PhaseReferenceSolveV2:
    solution: np.ndarray
    objective: float
    projected_kkt_inf: float
    projected_kkt_scaled: float
    residual_scale: float
    iterations: int
    converged: bool
    initialization: str
    active_set_counts: dict[str, int]
    termination_status: str


@dataclass(frozen=True)
class PhaseReferenceAuditV2:
    direct_solution: np.ndarray
    direct_objective: float
    neural_objective: float
    neural_phase_total_energy_gap_relative: float
    neural_direct_relative_A_norm: float
    projected_KKT_inf: float
    projected_KKT_scaled: float
    multistart_relative_solution_difference: float
    all_starts_converged: bool
    starts: tuple[dict, ...]


def kkt_acceptance(
    *,
    absolute_residual: float,
    residual_scale: float,
    absolute_max: float,
    scaled_max: float,
) -> bool:
    if absolute_max <= 0.0 or scaled_max <= 0.0 or residual_scale <= 0.0:
        raise ValueError("KKT limits and scale must be positive")
    if not np.all(np.isfinite([absolute_residual, residual_scale])):
        return False
    return bool(
        absolute_residual <= absolute_max
        and absolute_residual / residual_scale <= scaled_max
    )


def _residual_diagnostics(
    system: PhaseReferenceSystem,
    damage: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    bound_tolerance: float,
) -> tuple[float, float, float]:
    residual = projected_kkt_residual(
        system, damage, lower, upper, bound_tolerance=bound_tolerance
    )
    absolute = float(np.max(np.abs(residual), initial=0.0))
    scale = max(
        float(np.max(np.abs(system.rhs), initial=0.0)),
        float(np.max(np.abs(system.matrix.dot(damage)), initial=0.0)),
        np.finfo(np.float64).tiny,
    )
    return absolute, absolute / scale, scale


def _active_set_counts(
    system: PhaseReferenceSystem,
    damage: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    *,
    bound_tolerance: float,
) -> dict[str, int]:
    gradient = system.matrix.dot(damage) - system.rhs
    active_lower = (damage <= lower + bound_tolerance) & (gradient >= 0.0)
    active_upper = (damage >= upper - bound_tolerance) & (gradient <= 0.0)
    free = ~(active_lower | active_upper)
    return {
        "lower": int(np.count_nonzero(active_lower)),
        "upper": int(np.count_nonzero(active_upper)),
        "free": int(np.count_nonzero(free)),
    }


def solve_direct_phase_reference_v2(
    *,
    system: PhaseReferenceSystem,
    lower: np.ndarray,
    initial: np.ndarray,
    initialization: str,
    upper: float = 1.0,
    absolute_kkt_max: float = 1.0e-12,
    scaled_kkt_max: float = 1.0e-8,
    maximum_iterations: int = 200,
) -> PhaseReferenceSolveV2:
    lower = np.asarray(lower, dtype=np.float64)
    initial = np.asarray(initial, dtype=np.float64)
    upper_array = np.full_like(lower, float(upper))
    if lower.shape != system.rhs.shape or initial.shape != system.rhs.shape:
        raise ValueError("lower and initial must match the system size")
    if maximum_iterations <= 0:
        raise ValueError("maximum_iterations must be positive")
    if np.any(lower < 0.0) or np.any(lower > upper_array):
        raise ValueError("invalid phase bounds")
    x = np.clip(initial, lower, upper_array)
    bound_tolerance = min(float(absolute_kkt_max), 1.0e-12)
    previous_active: tuple[bytes, bytes] | None = None
    for iteration in range(1, int(maximum_iterations) + 1):
        gradient = system.matrix.dot(x) - system.rhs
        active_lower = (x <= lower + bound_tolerance) & (gradient >= 0.0)
        active_upper = (x >= upper_array - bound_tolerance) & (gradient <= 0.0)
        free = ~(active_lower | active_upper)
        candidate = x.copy()
        candidate[active_lower] = lower[active_lower]
        candidate[active_upper] = upper_array[active_upper]
        if np.any(free):
            fixed = ~free
            rhs_free = system.rhs[free]
            if np.any(fixed):
                rhs_free = rhs_free - system.matrix[free][:, fixed].dot(candidate[fixed])
            candidate[free] = np.asarray(
                spsolve(system.matrix[free][:, free], rhs_free), dtype=np.float64
            )
        candidate = np.clip(candidate, lower, upper_array)
        absolute, scaled, scale = _residual_diagnostics(
            system,
            candidate,
            lower,
            upper_array,
            bound_tolerance=bound_tolerance,
        )
        x = candidate
        if kkt_acceptance(
            absolute_residual=absolute,
            residual_scale=scale,
            absolute_max=absolute_kkt_max,
            scaled_max=scaled_kkt_max,
        ):
            return PhaseReferenceSolveV2(
                solution=x,
                objective=phase_quadratic_objective(system, x),
                projected_kkt_inf=absolute,
                projected_kkt_scaled=scaled,
                residual_scale=scale,
                iterations=iteration,
                converged=True,
                initialization=str(initialization),
                active_set_counts=_active_set_counts(
                    system,
                    x,
                    lower,
                    upper_array,
                    bound_tolerance=bound_tolerance,
                ),
                termination_status="PASS_DUAL_KKT",
            )
        active = (active_lower.tobytes(), active_upper.tobytes())
        if active == previous_active:
            break
        previous_active = active
    absolute, scaled, scale = _residual_diagnostics(
        system, x, lower, upper_array, bound_tolerance=bound_tolerance
    )
    return PhaseReferenceSolveV2(
        solution=x,
        objective=phase_quadratic_objective(system, x),
        projected_kkt_inf=absolute,
        projected_kkt_scaled=scaled,
        residual_scale=scale,
        iterations=iteration,
        converged=False,
        initialization=str(initialization),
        active_set_counts=_active_set_counts(
            system,
            x,
            lower,
            upper_array,
            bound_tolerance=bound_tolerance,
        ),
        termination_status="FAIL_NUMERICAL_PHASE_REFERENCE",
    )


def audit_neural_phase_against_direct_reference_v2(
    *,
    points: np.ndarray,
    triangles: np.ndarray,
    element_history: np.ndarray,
    previous_damage: np.ndarray,
    neural_damage: np.ndarray,
    gc: float,
    length_scale: float,
    absolute_kkt_max: float = 1.0e-12,
    scaled_kkt_max: float = 1.0e-8,
) -> PhaseReferenceAuditV2:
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
        solve_direct_phase_reference_v2(
            system=system,
            lower=lower,
            initial=value,
            initialization=name,
            absolute_kkt_max=absolute_kkt_max,
            scaled_kkt_max=scaled_kkt_max,
        )
        for name, value in starts
    )
    best = min(solves, key=lambda item: item.objective)
    denominator = max(float(np.linalg.norm(best.solution)), np.finfo(float).tiny)
    multistart = max(
        float(np.linalg.norm(item.solution - best.solution)) / denominator
        for item in solves
    )
    difference = neural - best.solution
    a_difference = max(float(difference @ system.matrix.dot(difference)), 0.0)
    a_reference = max(
        float(best.solution @ system.matrix.dot(best.solution)), np.finfo(float).tiny
    )
    neural_objective = phase_quadratic_objective(system, neural)
    energy_gap = (neural_objective - best.objective) / max(
        abs(best.objective), np.finfo(float).tiny
    )
    return PhaseReferenceAuditV2(
        direct_solution=best.solution,
        direct_objective=best.objective,
        neural_objective=neural_objective,
        neural_phase_total_energy_gap_relative=float(energy_gap),
        neural_direct_relative_A_norm=float(np.sqrt(a_difference / a_reference)),
        projected_KKT_inf=max(item.projected_kkt_inf for item in solves),
        projected_KKT_scaled=max(item.projected_kkt_scaled for item in solves),
        multistart_relative_solution_difference=float(multistart),
        all_starts_converged=all(item.converged for item in solves),
        starts=tuple({**asdict(item), "solution": None} for item in solves),
    )


__all__ = [
    "PhaseReferenceAuditV2",
    "PhaseReferenceSolveV2",
    "audit_neural_phase_against_direct_reference_v2",
    "kkt_acceptance",
    "solve_direct_phase_reference_v2",
]
