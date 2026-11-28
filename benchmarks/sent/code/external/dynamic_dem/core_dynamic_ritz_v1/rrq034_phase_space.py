from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve

from .component_taxonomy import (
    INTERIOR_DETACHED,
    TIP_ATTACHED,
    TaxonomyComponent,
    build_taxonomy_components,
    component_payload,
    event_state_from_taxonomy_components,
)
from .direct_phase_reference import assemble_direct_phase_system, phase_quadratic_objective
from .direct_phase_reference_v2 import solve_direct_phase_reference_v2


MORPHOLOGY_THRESHOLDS_V2 = (0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.05, 0.1)


@dataclass(frozen=True)
class NestedP1Mesh:
    points: np.ndarray
    triangles: np.ndarray
    boundary_edges: np.ndarray
    parent_cells: np.ndarray
    interpolation_nodes: np.ndarray
    interpolation_weights: np.ndarray
    red_marked_cells: np.ndarray


@dataclass(frozen=True)
class PhaseOnlyResult:
    damage: np.ndarray
    objective: float
    previous_objective: float
    objective_increase: float
    projected_kkt_inf: float
    projected_kkt_limit: float
    projected_kkt_abs: float
    projected_kkt_scaled: float
    projected_kkt_absolute_limit: float
    projected_kkt_scaled_limit: float
    problem_scale: float
    multistart_relative_difference: float
    all_starts_converged: bool
    damage_min: float
    damage_max: float
    irreversibility_violation_max: float
    starts: tuple[dict[str, Any], ...]
    solver_calls: int
    certificate_contract_id: str
    passed: bool


def _positive_oriented(triangle: Sequence[int], points: list[np.ndarray]) -> tuple[int, int, int]:
    a, b, c = (int(value) for value in triangle)
    pa, pb, pc = points[a], points[b], points[c]
    cross = float(np.cross(pb - pa, pc - pa))
    if abs(cross) <= np.finfo(np.float64).eps:
        raise ValueError("refinement produced a degenerate triangle")
    return (a, b, c) if cross > 0.0 else (a, c, b)


def _edge_key(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


def _edge_owners(triangles: np.ndarray) -> dict[tuple[int, int], list[int]]:
    owners: dict[tuple[int, int], list[int]] = {}
    for index, triangle in enumerate(np.asarray(triangles, dtype=np.int64)):
        for a, b in ((triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[2], triangle[0])):
            owners.setdefault(_edge_key(int(a), int(b)), []).append(index)
    if any(len(value) > 2 for value in owners.values()):
        raise ValueError("non-manifold triangle topology")
    return owners


def _expand_one_ring(triangles: np.ndarray, marked: np.ndarray) -> np.ndarray:
    expanded = np.asarray(marked, dtype=bool).copy()
    owners = _edge_owners(triangles)
    for adjacent in owners.values():
        if any(marked[index] for index in adjacent):
            expanded[np.asarray(adjacent, dtype=np.int64)] = True
    return expanded


def refine_p1_mesh(
    points: np.ndarray,
    triangles: np.ndarray,
    boundary_edges: np.ndarray,
    *,
    red_marked_cells: np.ndarray | None = None,
    add_one_red_conformity_ring: bool = False,
) -> NestedP1Mesh:


    pts = np.asarray(points, dtype=np.float64)
    tri = np.asarray(triangles, dtype=np.int64)
    bedges = np.asarray(boundary_edges, dtype=np.int64)
    if pts.ndim != 2 or pts.shape[1] != 2 or tri.ndim != 2 or tri.shape[1] != 3:
        raise ValueError("invalid P1 mesh arrays")
    if bedges.ndim != 2 or bedges.shape[1] != 3:
        raise ValueError("boundary_edges must have (node,node,label) rows")
    if red_marked_cells is None:
        marked = np.ones(len(tri), dtype=bool)
    else:
        marked = np.asarray(red_marked_cells, dtype=bool)
        if marked.shape != (len(tri),):
            raise ValueError("red_marked_cells shape mismatch")
    if add_one_red_conformity_ring:
        marked = _expand_one_ring(tri, marked)
    if not np.any(marked):
        interpolation_nodes = np.column_stack((np.arange(len(pts)), np.arange(len(pts))))
        return NestedP1Mesh(
            points=pts.copy(),
            triangles=tri.copy(),
            boundary_edges=bedges.copy(),
            parent_cells=np.arange(len(tri), dtype=np.int64),
            interpolation_nodes=interpolation_nodes,
            interpolation_weights=np.column_stack((np.ones(len(pts)), np.zeros(len(pts)))),
            red_marked_cells=marked,
        )

    split_edges: set[tuple[int, int]] = set()
    for triangle in tri[marked]:
        split_edges.update(
            (_edge_key(int(triangle[0]), int(triangle[1])),
             _edge_key(int(triangle[1]), int(triangle[2])),
             _edge_key(int(triangle[2]), int(triangle[0])))
        )
    ordered_edges = sorted(split_edges)
    point_list = [point.copy() for point in pts]
    interpolation_nodes = [[index, index] for index in range(len(pts))]
    interpolation_weights = [[1.0, 0.0] for _ in range(len(pts))]
    midpoint: dict[tuple[int, int], int] = {}
    for edge in ordered_edges:
        midpoint[edge] = len(point_list)
        point_list.append(0.5 * (pts[edge[0]] + pts[edge[1]]))
        interpolation_nodes.append([edge[0], edge[1]])
        interpolation_weights.append([0.5, 0.5])

    children: list[tuple[int, int, int]] = []
    parents: list[int] = []
    for parent, (a0, b0, c0) in enumerate(tri):
        a, b, c = int(a0), int(b0), int(c0)
        edge_order = ((_edge_key(a, b), a, b, c), (_edge_key(b, c), b, c, a), (_edge_key(c, a), c, a, b))
        active = [entry for entry in edge_order if entry[0] in midpoint]
        local: list[tuple[int, int, int]]
        if len(active) == 0:
            local = [(a, b, c)]
        elif len(active) == 1:
            edge, left, right, opposite = active[0]
            m = midpoint[edge]
            local = [(left, m, opposite), (m, right, opposite)]
        elif len(active) == 2:
            edge1, e1a, e1b, _ = active[0]
            edge2, e2a, e2b, _ = active[1]
            shared_candidates = {e1a, e1b}.intersection((e2a, e2b))
            if len(shared_candidates) != 1:
                raise ValueError("two-edge green split has no unique shared vertex")
            shared = next(iter(shared_candidates))
            other1 = e1b if e1a == shared else e1a
            other2 = e2b if e2a == shared else e2a
            m1, m2 = midpoint[edge1], midpoint[edge2]

            local = [(shared, m1, m2), (m1, other1, other2), (m1, other2, m2)]
        elif len(active) == 3:
            mab = midpoint[_edge_key(a, b)]
            mbc = midpoint[_edge_key(b, c)]
            mca = midpoint[_edge_key(c, a)]
            local = [(a, mab, mca), (mab, b, mbc), (mca, mbc, c), (mab, mbc, mca)]
        else:
            raise AssertionError
        for child in local:
            children.append(_positive_oriented(child, point_list))
            parents.append(parent)

    refined_boundary: list[tuple[int, int, int]] = []
    for a0, b0, label0 in bedges:
        a, b, label = int(a0), int(b0), int(label0)
        edge = _edge_key(a, b)
        if edge in midpoint:
            m = midpoint[edge]
            refined_boundary.extend(((a, m, label), (m, b, label)))
        else:
            refined_boundary.append((a, b, label))
    result = NestedP1Mesh(
        points=np.asarray(point_list, dtype=np.float64),
        triangles=np.asarray(children, dtype=np.int64),
        boundary_edges=np.asarray(refined_boundary, dtype=np.int64),
        parent_cells=np.asarray(parents, dtype=np.int64),
        interpolation_nodes=np.asarray(interpolation_nodes, dtype=np.int64),
        interpolation_weights=np.asarray(interpolation_weights, dtype=np.float64),
        red_marked_cells=marked,
    )
    audit_conforming_triangles(result.points, result.triangles)
    return result


def build_rrq034_phase_meshes(
    points: np.ndarray,
    triangles: np.ndarray,
    boundary_edges: np.ndarray,
    *,
    length_scale: float,
    tip: tuple[float, float] = (0.0, 0.0),
) -> dict[str, NestedP1Mesh]:
    if length_scale <= 0.0:
        raise ValueError("length_scale must be positive")
    s0 = NestedP1Mesh(
        points=np.asarray(points, dtype=np.float64).copy(),
        triangles=np.asarray(triangles, dtype=np.int64).copy(),
        boundary_edges=np.asarray(boundary_edges, dtype=np.int64).copy(),
        parent_cells=np.arange(len(triangles), dtype=np.int64),
        interpolation_nodes=np.column_stack((np.arange(len(points)), np.arange(len(points)))).astype(np.int64),
        interpolation_weights=np.column_stack((np.ones(len(points)), np.zeros(len(points)))),
        red_marked_cells=np.ones(len(triangles), dtype=bool),
    )
    s1 = refine_p1_mesh(points, triangles, boundary_edges)
    centroids = s1.points[s1.triangles].mean(axis=1)
    core = np.linalg.norm(centroids - np.asarray(tip, dtype=np.float64), axis=1) <= 8.0 * length_scale
    s2 = refine_p1_mesh(
        s1.points,
        s1.triangles,
        s1.boundary_edges,
        red_marked_cells=core,
        add_one_red_conformity_ring=True,
    )
    return {"S0": s0, "S1": s1, "S2": s2}


def audit_conforming_triangles(points: np.ndarray, triangles: np.ndarray) -> dict[str, float | int | str]:
    pts = np.asarray(points, dtype=np.float64)
    tri = np.asarray(triangles, dtype=np.int64)
    vertices = pts[tri]
    cross = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    if np.any(cross <= 0.0):
        raise ValueError("triangles must have positive orientation")
    owners = _edge_owners(tri)
    if any(len(value) not in (1, 2) for value in owners.values()):
        raise ValueError("invalid edge ownership")
    return {
        "status": "PASS",
        "points": int(len(pts)),
        "triangles": int(len(tri)),
        "boundary_topology_edges": int(sum(len(value) == 1 for value in owners.values())),
        "minimum_twice_area": float(np.min(cross)),
    }


def prolongate_nested_p1(values: np.ndarray, mesh: NestedP1Mesh) -> np.ndarray:
    coarse = np.asarray(values, dtype=np.float64)
    sources = mesh.interpolation_nodes
    if np.any(sources < 0) or np.any(sources >= len(coarse)):
        raise ValueError("interpolation source is outside the coarse field")
    return np.sum(coarse[sources] * mesh.interpolation_weights, axis=1)


def transfer_nested_p0(values: np.ndarray, mesh: NestedP1Mesh) -> np.ndarray:
    coarse = np.asarray(values, dtype=np.float64)
    if np.any(mesh.parent_cells < 0) or np.any(mesh.parent_cells >= len(coarse)):
        raise ValueError("parent cell is outside the coarse field")
    return coarse[mesh.parent_cells]


def p1_prolongation_matrix(mesh: NestedP1Mesh, coarse_node_count: int) -> csr_matrix:
    if coarse_node_count <= 0:
        raise ValueError("coarse_node_count must be positive")
    rows = np.repeat(np.arange(len(mesh.points), dtype=np.int64), 2)
    columns = mesh.interpolation_nodes.reshape(-1)
    data = mesh.interpolation_weights.reshape(-1)
    if np.any(columns < 0) or np.any(columns >= coarse_node_count):
        raise ValueError("prolongation source is outside the coarse space")
    matrix = coo_matrix(
        (data, (rows, columns)), shape=(len(mesh.points), coarse_node_count)
    ).tocsr()
    matrix.sum_duplicates()
    return matrix


def p1_mass_matrix(points: np.ndarray, triangles: np.ndarray) -> csr_matrix:
    pts = np.asarray(points, dtype=np.float64)
    tri = np.asarray(triangles, dtype=np.int64)
    vertices = pts[tri]
    first = vertices[:, 1] - vertices[:, 0]
    second = vertices[:, 2] - vertices[:, 0]
    areas = 0.5 * np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0])
    local = np.asarray([[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]]) / 12.0
    rows = np.repeat(tri, 3, axis=1).reshape(-1)
    columns = np.tile(tri, (1, 3)).reshape(-1)
    values = (areas[:, None, None] * local[None, :, :]).reshape(-1)
    matrix = coo_matrix((values, (rows, columns)), shape=(len(pts), len(pts))).tocsr()
    matrix.sum_duplicates()
    return matrix


def project_nested_p1_to_coarse(
    fine_values: np.ndarray,
    *,
    fine_points: np.ndarray,
    fine_triangles: np.ndarray,
    fine_to_coarse_prolongation: csr_matrix,
    coarse_points: np.ndarray,
    coarse_triangles: np.ndarray,
) -> tuple[np.ndarray, float]:


    values = np.asarray(fine_values, dtype=np.float64)
    if values.shape != (len(fine_points),):
        raise ValueError("fine_values shape mismatch")
    if fine_to_coarse_prolongation.shape != (len(fine_points), len(coarse_points)):
        raise ValueError("fine-to-coarse prolongation shape mismatch")
    fine_mass = p1_mass_matrix(fine_points, fine_triangles)
    coarse_mass = p1_mass_matrix(coarse_points, coarse_triangles)
    rhs = fine_to_coarse_prolongation.T @ (fine_mass @ values)
    projected = np.asarray(spsolve(coarse_mass, rhs), dtype=np.float64)
    residual = float(np.linalg.norm(coarse_mass @ projected - rhs)) / max(
        float(np.linalg.norm(rhs)), np.finfo(np.float64).tiny
    )
    return projected, residual


def solve_phase_only_given_history(
    *,
    points: np.ndarray,
    triangles: np.ndarray,
    element_history: np.ndarray,
    previous_damage: np.ndarray,
    gc: float,
    length_scale: float,
    kkt_absolute_floor: float = 1.0e-12,
    kkt_scale_factor: float = 1.0e-3,
    multistart_relative_difference_max: float = 0.001,
    start_names: Sequence[str] | None = None,
) -> PhaseOnlyResult:


    lower = np.asarray(previous_damage, dtype=np.float64)
    if lower.shape != (len(points),) or np.any(lower < 0.0) or np.any(lower > 1.0):
        raise ValueError("invalid previous damage")
    system = assemble_direct_phase_system(
        points=np.asarray(points, dtype=np.float64),
        triangles=np.asarray(triangles, dtype=np.int64),
        element_history=np.asarray(element_history, dtype=np.float64),
        gc=float(gc),
        length_scale=float(length_scale),
    )
    problem_scale = max(
        float(np.max(np.abs(system.rhs), initial=0.0)),
        float(np.max(np.abs(system.matrix.dot(lower)), initial=0.0)),
        np.finfo(np.float64).tiny,
    )
    kkt_limit = float(kkt_absolute_floor) + float(kkt_scale_factor) * problem_scale
    available_starts = {
        "previous_damage": lower,
        "lower_upper_midpoint": 0.5 * (lower + 1.0),
        "upper_bound": np.ones_like(lower),
    }
    selected_names = (
        tuple(available_starts)
        if start_names is None
        else tuple(str(name) for name in start_names)
    )
    if not selected_names:
        raise ValueError("at least one phase initialization is required")
    unknown = sorted(set(selected_names) - set(available_starts))
    if unknown:
        raise ValueError(f"unknown phase initializations: {unknown}")
    if len(set(selected_names)) != len(selected_names):
        raise ValueError("phase initializations must be unique")
    starts = tuple((name, available_starts[name]) for name in selected_names)
    solves = tuple(
        solve_direct_phase_reference_v2(
            system=system,
            lower=lower,
            initial=initial,
            initialization=name,
            absolute_kkt_max=kkt_limit,
            scaled_kkt_max=float(kkt_scale_factor),
            maximum_iterations=200,
        )
        for name, initial in starts
    )
    best = min(solves, key=lambda result: result.objective)
    denominator = max(float(np.linalg.norm(best.solution)), np.finfo(np.float64).tiny)
    multistart = max(float(np.linalg.norm(item.solution - best.solution)) / denominator for item in solves)
    projected = max(float(item.projected_kkt_inf) for item in solves)
    projected_scaled = max(float(item.projected_kkt_scaled) for item in solves)
    previous_objective = phase_quadratic_objective(system, lower)
    objective_increase = float(best.objective - previous_objective)
    irreversibility = float(np.max(np.maximum(lower - best.solution, 0.0), initial=0.0))
    damage_min, damage_max = float(np.min(best.solution)), float(np.max(best.solution))
    all_converged = all(item.converged for item in solves)
    objective_tolerance = 1.0e-12 * max(1.0, abs(previous_objective), abs(best.objective))
    passed = bool(
        all_converged
        and projected <= kkt_limit
        and projected_scaled <= float(kkt_scale_factor)
        and multistart <= multistart_relative_difference_max
        and irreversibility == 0.0
        and damage_min >= 0.0
        and damage_max <= 1.0
        and objective_increase <= objective_tolerance
    )
    return PhaseOnlyResult(
        damage=np.asarray(best.solution, dtype=np.float64),
        objective=float(best.objective),
        previous_objective=float(previous_objective),
        objective_increase=objective_increase,
        projected_kkt_inf=projected,
        projected_kkt_limit=kkt_limit,
        projected_kkt_abs=projected,
        projected_kkt_scaled=projected_scaled,
        projected_kkt_absolute_limit=kkt_limit,
        projected_kkt_scaled_limit=float(kkt_scale_factor),
        problem_scale=problem_scale,
        multistart_relative_difference=multistart,
        all_starts_converged=all_converged,
        damage_min=damage_min,
        damage_max=damage_max,
        irreversibility_violation_max=irreversibility,
        starts=tuple(
            {
                **{
                    key: value
                    for key, value in asdict(item).items()
                    if key != "solution"
                },
                "projected_kkt_abs": float(item.projected_kkt_inf),
                "projected_kkt_absolute_limit": float(kkt_limit),
                "projected_kkt_scaled_limit": float(kkt_scale_factor),
            }
            for item in solves
        ),
        solver_calls=len(solves),
        certificate_contract_id="RRQ035_NATIVE_PHASE_CERTIFICATE_V2",
        passed=passed,
    )


def evaluate_morphology_v2(
    *,
    points: np.ndarray,
    triangles: np.ndarray,
    damage: np.ndarray,
    length_scale: float,
    definitions: Mapping[str, Any],
    previous_components: Mapping[str, Sequence[TaxonomyComponent]] | None = None,
    thresholds: Sequence[float] = MORPHOLOGY_THRESHOLDS_V2,
) -> dict[str, Any]:


    import torch

    pts = torch.as_tensor(np.asarray(points, dtype=np.float64), dtype=torch.float64)
    tri = torch.as_tensor(np.asarray(triangles, dtype=np.int64), dtype=torch.long)
    field = torch.as_tensor(np.asarray(damage, dtype=np.float64), dtype=torch.float64)
    vertices = pts[tri]
    domain_area = float(torch.sum(0.5 * torch.abs(torch.linalg.det(vertices[:, 1:] - vertices[:, :1]))))
    minimum_area = 0.25 * float(length_scale) ** 2
    previous = previous_components or {}
    threshold_payload: dict[str, Any] = {}
    hard_failure = False
    warning = False
    current_for_next: dict[str, tuple[TaxonomyComponent, ...]] = {}
    for threshold in thresholds:
        key = str(float(threshold))
        components = build_taxonomy_components(
            pts,
            tri,
            field,
            float(threshold),
            definitions=definitions,
            minimum_elements=3,
            minimum_area=minimum_area,
        )
        current_for_next[key] = components
        event = event_state_from_taxonomy_components(
            previous_components=previous.get(key, ()),
            current_components=components,
            length_scale=float(length_scale),
        )
        significant = [component for component in components if component.significant]
        area = float(sum(component.active_area for component in components))
        persistent_remote = bool(
            float(threshold) >= 0.1
            and event["persistent_by_class"].get(INTERIOR_DETACHED, False)
            and any(component.significant and component.taxonomy == INTERIOR_DETACHED for component in components)
        )
        one_step_notch_moderate = bool(
            float(threshold) < 0.1
            and any(component.significant and component.taxonomy == TIP_ATTACHED for component in components)
            and not event["persistent_by_class"].get(TIP_ATTACHED, False)
        )
        hard_failure = hard_failure or persistent_remote
        warning = warning or one_step_notch_moderate
        threshold_payload[key] = {
            "threshold": float(threshold),
            "superlevel_area": area,
            "superlevel_area_fraction": area / max(domain_area, np.finfo(np.float64).tiny),
            "significant_component_count": len(significant),
            "components": component_payload(components),
            "events": event,
            "persistent_significant_interior_remote": persistent_remote,
            "one_step_notch_attached_moderate_warning": one_step_notch_moderate,
        }
    return {
        "contract_id": "RRQ034_SIGNIFICANCE_AWARE_DAMAGE_MORPHOLOGY_V2",
        "domain_area": domain_area,
        "minimum_significant_elements": 3,
        "minimum_significant_area": minimum_area,
        "minimum_significant_area_fraction": minimum_area / max(domain_area, np.finfo(np.float64).tiny),
        "raw_normalized_area_l1_role": "DIAGNOSTIC_ONLY",
        "thresholds": threshold_payload,
        "persistent_q_ge_0p1_interior_remote_hard_failure": hard_failure,
        "one_step_notch_attached_moderate_warning": warning,
        "passed": not hard_failure,
        "components_for_next_step": current_for_next,
    }


__all__ = [
    "MORPHOLOGY_THRESHOLDS_V2",
    "NestedP1Mesh",
    "PhaseOnlyResult",
    "audit_conforming_triangles",
    "build_rrq034_phase_meshes",
    "evaluate_morphology_v2",
    "prolongate_nested_p1",
    "p1_mass_matrix",
    "p1_prolongation_matrix",
    "project_nested_p1_to_coarse",
    "refine_p1_mesh",
    "solve_phase_only_given_history",
    "transfer_nested_p0",
]
