from __future__ import annotations
from sent_runtime.paths import EXTERNAL as PORTABLE_EXTERNAL
import hashlib
from pathlib import Path
import sys
import numpy as np
from work.kw_sent_pinn.cases import CASES, load_case
from work.kw_sent_pinn.mesh_adapt_v2 import boundary_edges, mesh_certificate, validate_mapping
ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / 'work/kw_sent_pinn/inputs_v4'
EXT = Path(str(PORTABLE_EXTERNAL / ''))

def array_hash(*arrays: np.ndarray) -> str:
    digest = hashlib.sha256()
    for value in arrays:
        value = np.ascontiguousarray(value)
        digest.update(str(value.dtype).encode())
        digest.update(str(value.shape).encode())
        digest.update(value.tobytes())
    return digest.hexdigest()

def _refiners():
    for path in (EXT, EXT / 'tools'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from dynamic_dem.core_dynamic_ritz_v1.rrq034_phase_space import refine_p1_mesh, p1_prolongation_matrix
    return (refine_p1_mesh, p1_prolongation_matrix)

def _geometry(points: np.ndarray, triangles: np.ndarray):
    vertices = points[triangles]
    lengths = np.stack([np.linalg.norm(vertices[:, i] - vertices[:, j], axis=1) for (i, j) in ((0, 1), (1, 2), (2, 0))], axis=1)
    return (vertices, lengths)

def _point_segment_distance(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    direction = b - a
    denominator = np.sum(direction * direction, axis=1)
    fraction = np.divide(np.sum((point - a) * direction, axis=1), denominator, out=np.zeros(len(a), dtype=np.float64), where=denominator > 0)
    closest = a + np.clip(fraction, 0.0, 1.0)[:, None] * direction
    return np.linalg.norm(closest - point, axis=1)

def target_zone(points: np.ndarray, triangles: np.ndarray, tip: np.ndarray, radius: float) -> np.ndarray:

    (vertices, _) = _geometry(points, triangles)
    vertex_distance = np.linalg.norm(vertices - tip[None, None, :], axis=2).min(axis=1)
    edge_distance = np.minimum.reduce([_point_segment_distance(tip, vertices[:, i], vertices[:, j]) for (i, j) in ((0, 1), (1, 2), (2, 0))])
    e1 = vertices[:, 1] - vertices[:, 0]
    e2 = vertices[:, 2] - vertices[:, 0]
    delta = tip - vertices[:, 0]
    determinant = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    a = np.divide(delta[:, 0] * e2[:, 1] - delta[:, 1] * e2[:, 0], determinant)
    b = np.divide(e1[:, 0] * delta[:, 1] - e1[:, 1] * delta[:, 0], determinant)
    inside = (a >= -1e-14) & (b >= -1e-14) & (a + b <= 1 + 1e-14)
    distance = np.where(inside, 0.0, np.minimum(vertex_distance, edge_distance))
    return distance <= radius * (1 + 1e-12)

def build_v4_mesh(case: str, *, max_passes: int=6, node_cap: int=300000):
    (_, source) = load_case(case)
    points = np.asarray(source['points'], dtype=np.float64)
    triangles = np.asarray(source['triangles'], dtype=np.int64)
    tip = np.asarray(CASES[case]['tip_m'], dtype=np.float64)
    ell = float(CASES[case]['ell_m'])
    radius = 4.0 * ell
    exterior = boundary_edges(triangles)
    labelled = np.column_stack((exterior, np.ones(len(exterior), dtype=np.int64)))
    (refine, prolong) = _refiners()
    passes = []
    for level in range(max_passes + 1):
        zone = target_zone(points, triangles, tip, radius)
        (_, lengths) = _geometry(points, triangles)
        h = lengths.max(axis=1)
        marked = zone & (h > 0.5 * ell * (1 + 1e-12))
        passes.append({'level': level, 'nodes': len(points), 'triangles': len(triangles), 'zone_cells': int(zone.sum()), 'marked': int(marked.sum()), 'zone_h_over_ell_max': float(np.max(h[zone], initial=0.0) / ell), 'zone_h_over_ell_median': float(np.median(h[zone]) / ell) if np.any(zone) else None})
        if not np.any(marked):
            break
        if level == max_passes:
            raise RuntimeError('V4_REFINEMENT_PASS_LIMIT')
        red = triangles[marked]
        split = np.unique(np.sort(np.concatenate((red[:, [0, 1]], red[:, [1, 2]], red[:, [2, 0]])), axis=1), axis=0)
        if len(points) + len(split) > node_cap:
            raise RuntimeError('V4_REFINEMENT_NODE_CAP')
        mesh = refine(points, triangles, labelled, red_marked_cells=marked)
        P = prolong(mesh, len(points))
        validate_mapping(points, triangles, mesh, P)
        mesh_certificate(mesh.points, mesh.triangles, mesh.boundary_edges)
        (points, triangles, labelled) = (mesh.points, mesh.triangles, mesh.boundary_edges)
    else:
        raise RuntimeError('V4_REFINEMENT_DID_NOT_TERMINATE')
    zone = target_zone(points, triangles, tip, radius)
    (_, lengths) = _geometry(points, triangles)
    h = lengths.max(axis=1)
    maximum = float(np.max(h[zone], initial=0.0) / ell)
    if not np.any(zone) or maximum > 0.5 * (1 + 1e-12):
        raise RuntimeError(f'V4_ZONE_TARGET_NOT_MET:{maximum}')
    certificate = {'schema': 'KW_SENT_V4_T0_REFINEMENT_V1', 'status': 'PASS', 'case': case.upper(), 'definition': 'closed triangle intersects closed disk r<=4ell about registered notch tip; every such triangle has longest edge h<=ell/2', 'tip_m': tip.tolist(), 'ell_m': ell, 'radius_m': radius, 'source_nodes': int(len(source['points'])), 'source_triangles': int(len(source['triangles'])), 'nodes': int(len(points)), 'triangles': int(len(triangles)), 'zone_cells': int(zone.sum()), 'zone_h_over_ell_max': maximum, 'zone_h_over_ell_median': float(np.median(h[zone]) / ell), 'mesh_identity_sha256': array_hash(points, triangles), 'passes': passes, 'node_cap': node_cap}
    return ({'points': points, 'triangles': triangles, 'boundary_edges': labelled}, certificate)

def save_v4_mesh(case: str):
    (data, certificate) = build_v4_mesh(case)
    INPUT.mkdir(parents=True, exist_ok=True)
    path = INPUT / f'{case}_mesh_v4.npz'
    np.savez_compressed(path, **data)
    return (path, certificate)

def load_v4_mesh(case: str):
    path = INPUT / f'{case}_mesh_v4.npz'
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key].copy() for key in archive.files}
