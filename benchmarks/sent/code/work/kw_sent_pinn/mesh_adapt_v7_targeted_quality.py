from __future__ import annotations
from sent_runtime.paths import EXTERNAL as PORTABLE_EXTERNAL
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
SOURCE_ROOT = Path(str(PORTABLE_EXTERNAL / ''))
H_SCALE = 1.0
NODAL_FIELDS = ('displacement', 'previous_displacement_1', 'previous_displacement_2', 'previous_displacement_3', 'velocity', 'acceleration', 'predictor', 'damage')
CELL_FIELDS = ('history', 'current_driving')
FIELDS = NODAL_FIELDS + CELL_FIELDS

class TransferError(ValueError):
    pass

class MeshResourceError(RuntimeError):
    pass

def _external(source_root):
    for path in (Path(source_root), Path(source_root) / 'tools'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    from dynamic_dem.core_dynamic_ritz_v1.rrq034_phase_space import refine_p1_mesh, p1_prolongation_matrix
    from pure_external_load_v22 import external_load_vector
    from pure_energy_v22 import EnergyAudit
    from pure_time_state_v1 import predictor
    return (refine_p1_mesh, p1_prolongation_matrix, external_load_vector, EnergyAudit, predictor)

def array_hash(*arrays):
    h = hashlib.sha256()
    for value in arrays:
        value = np.ascontiguousarray(value)
        h.update(str(value.dtype).encode())
        h.update(str(value.shape).encode())
        h.update(value.tobytes())
    return h.hexdigest()

def sparse_hash(P):
    P = sparse.csr_matrix(P, copy=True)
    P.sort_indices()
    P.eliminate_zeros()
    return array_hash(np.asarray(P.shape), P.indptr, P.indices, P.data)

def mesh_identity(data):
    return array_hash(data['points'], data['triangles'])

def boundary_edges(triangles):
    t = np.asarray(triangles)
    edges = np.sort(np.concatenate((t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]])), axis=1)
    (unique, counts) = np.unique(edges, axis=0, return_counts=True)
    if np.any(counts > 2):
        raise TransferError('nonmanifold mesh')
    return unique[counts == 1]

def fixed_dofs(points):

    p = np.asarray(points)
    horizontal = np.flatnonzero(np.isclose(abs(p[:, 1]), 0.2, atol=1e-10, rtol=0))
    right = np.flatnonzero(np.isclose(p[:, 0], 0.5, atol=1e-10, rtol=0) & (abs(p[:, 1]) <= 0.005 + 1e-10))
    return np.unique(np.concatenate((2 * horizontal, 2 * right + 1)))

def _geometry(points, triangles):
    v = points[triangles]
    (e1, e2) = (v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    twice = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    lengths = np.stack([np.linalg.norm(v[:, i] - v[:, j], axis=1) for (i, j) in ((0, 1), (1, 2), (2, 0))], axis=1)
    return (v, twice, lengths)

def mesh_certificate(points, triangles, labelled_boundary, *, min_angle_deg=1.0, max_aspect_ratio=1000.0):
    if not np.isfinite(points).all() or np.any(triangles < 0) or np.any(triangles >= len(points)):
        raise TransferError('invalid mesh indices or coordinates')
    (v, twice, lengths) = _geometry(points, triangles)
    if np.any(twice <= 0):
        raise TransferError('zero/negative triangle area')
    angles = []
    for i in range(3):
        (a, b, c) = (lengths[:, i], lengths[:, (i + 1) % 3], lengths[:, (i + 2) % 3])
        angles.append(np.degrees(np.arccos(np.clip((b * b + c * c - a * a) / (2 * b * c), -1.0, 1.0))))
    minimum = float(np.min(angles))
    aspect = float(np.max(lengths.max(axis=1) ** 2 / twice))
    actual = boundary_edges(triangles)
    expected = np.sort(np.asarray(labelled_boundary)[:, :2], axis=1)
    expected = expected[np.lexsort((expected[:, 1], expected[:, 0]))]
    if not np.array_equal(actual, expected):
        raise TransferError('hanging nodes or boundary topology changed')
    if minimum < min_angle_deg or aspect > max_aspect_ratio:
        raise MeshResourceError(f'mesh quality limit: minimum angle {minimum:g}, aspect {aspect:g}')
    return dict(nodes=len(points), cells=len(triangles), minimum_angle_deg=minimum, maximum_aspect_ratio=aspect, minimum_twice_area=float(twice.min()), boundary_edges=len(actual), hanging_edges=0, min_angle_limit_deg=min_angle_deg, max_aspect_limit=max_aspect_ratio)

def validate_mapping(old_points, old_triangles, mesh, P):
    P = sparse.csr_matrix(P)
    parents = np.asarray(mesh.parent_cells)
    if parents.shape != (len(mesh.triangles),) or not np.issubdtype(parents.dtype, np.integer) or np.any(parents < 0) or np.any(parents >= len(old_triangles)):
        raise TransferError('bad parent cell mapping')
    if P.shape != (len(mesh.points), len(old_points)) or not np.isfinite(P.data).all() or np.any(P.data < 0):
        raise TransferError('invalid interpolation map')
    if np.max(abs(np.asarray(P.sum(axis=1)).ravel() - 1)) > 1e-13 or np.max(abs(P @ old_points - mesh.points)) > 1e-13:
        raise TransferError('interpolation does not preserve affine coordinates')
    (_, old_area, _) = _geometry(old_points, old_triangles)
    (child_v, child_area, _) = _geometry(mesh.points, mesh.triangles)
    if np.any(child_area <= 0):
        raise TransferError('nonpositive child area')
    old_v = old_points[old_triangles[parents]]
    (e1, e2) = (old_v[:, 1] - old_v[:, 0], old_v[:, 2] - old_v[:, 0])
    dx = child_v - old_v[:, :1]
    a = (dx[:, :, 0] * e2[:, None, 1] - dx[:, :, 1] * e2[:, None, 0]) / old_area[parents, None]
    b = (e1[:, None, 0] * dx[:, :, 1] - e1[:, None, 1] * dx[:, :, 0]) / old_area[parents, None]
    if np.min(a) < -1e-10 or np.min(b) < -1e-10 or np.max(a + b) > 1 + 1e-10:
        raise TransferError('child lies outside mapped parent')
    row = np.broadcast_to(mesh.triangles[:, :, None], (len(parents), 3, 3)).ravel()
    column = np.broadcast_to(old_triangles[parents, None, :], (len(parents), 3, 3)).ravel()
    observed = np.asarray(P[row, column]).reshape(len(parents), 3, 3)
    expected = np.stack((1 - a - b, a, b), axis=2)
    if np.max(abs(observed - expected)) > 1e-10:
        raise TransferError('P does not preserve parent P1 shape functions')
    summed = np.bincount(parents, weights=child_area, minlength=len(old_triangles))
    if np.max(abs(summed - old_area) / old_area) > 1e-10:
        raise TransferError('incomplete parent-cell partition')

def _marked(points, triangles, damage, ell):
    (vertices, _, lengths) = _geometry(points, triangles)
    h = lengths.max(axis=1)
    if not np.any(damage >= 0.15):
        return (np.zeros(len(triangles), bool), h, np.zeros(len(triangles), bool))
    d = damage[triangles]
    mixed = (d.max(axis=1) >= 0.15) & (d.min(axis=1) < 0.15)
    (mv, md) = (vertices[mixed], d[mixed])
    crossings = np.zeros((len(mv), 3, 2))
    flags = np.zeros((len(mv), 3), bool)
    for (k, (i, j)) in enumerate(((0, 1), (1, 2), (2, 0))):
        flags[:, k] = (md[:, i] >= 0.15) != (md[:, j] >= 0.15)
        fraction = np.divide(0.15 - md[:, i], md[:, j] - md[:, i], out=np.zeros(len(mv)), where=md[:, j] != md[:, i])
        crossings[:, k] = mv[:, i] + fraction[:, None] * (mv[:, j] - mv[:, i])
    segments = crossings[flags].reshape(-1, 2, 2)
    edge = boundary_edges(triangles)
    edge = edge[np.max(damage[edge], axis=1) >= 0.15]
    exterior = points[edge].copy()
    ed = damage[edge]
    for (i, j) in ((0, 1), (1, 0)):
        cut = ed[:, i] < 0.15
        f = (0.15 - ed[cut, i]) / (ed[cut, j] - ed[cut, i])
        exterior[cut, i] += f[:, None] * (exterior[cut, j] - exterior[cut, i])
    segments = np.concatenate((segments, exterior))
    centers = vertices.mean(axis=1)
    zone = d.max(axis=1) >= 0.15
    if len(segments):
        mids = segments.mean(axis=1)
        tree = cKDTree(mids)
        indices = np.flatnonzero(~zone)
        (nearest_distance, closest) = tree.query(centers[indices])
        starts = segments[:, 0]
        directions = segments[:, 1] - starts
        norm2 = np.sum(directions ** 2, axis=1)

        def point_segment_distance(q, a, b):
            (delta, direction) = (q - a, b - a)
            den = np.sum(direction ** 2, axis=-1)
            num = np.sum(delta * direction, axis=-1)
            t = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
            return np.linalg.norm(delta - np.clip(t, 0, 1)[..., None] * direction, axis=-1)

        def distances(v, ids):
            v = np.broadcast_to(v, (len(ids), 3, 2))
            s = segments[ids]
            vertex_dist = point_segment_distance(v, s[:, :1], s[:, 1:2]).min(axis=1)
            endpoint_dist = point_segment_distance(s[:, :, None, :], v[:, None, :, :], v[:, None, [1, 2, 0], :]).min(axis=(1, 2))
            return np.minimum(vertex_dist, endpoint_dist)
        near = distances(vertices[indices], closest) <= 6 * ell
        zone[indices[near]] = True
        max_half = float(np.sqrt(norm2).max() / 2)
        radii = np.linalg.norm(vertices - centers[:, None, :], axis=2).max(axis=1)
        uncertain = indices[~near & (nearest_distance <= 6 * ell + max_half + radii[indices])]
        for (index, ids) in zip(uncertain, tree.query_ball_point(centers[uncertain], 6 * ell + max_half + radii[uncertain])):
            zone[index] = bool(np.any(distances(vertices[index], np.asarray(ids, dtype=int)) <= 6 * ell))
    return (zone & (h > H_SCALE * ell / 2 * (1 + 1e-12)), h, zone)

def _force_moments(points, force):
    f = np.asarray(force).reshape(-1, 2)
    return np.r_[f.sum(axis=0), np.sum(points[:, 0] * f[:, 1] - points[:, 1] * f[:, 0])]

def _expand_marked_one_ring(triangles, marked):

    triangles = np.asarray(triangles, dtype=np.int64)
    marked = np.asarray(marked, dtype=bool)
    expanded = marked.copy()
    owners = {}
    for (index, triangle) in enumerate(triangles):
        for (a, b) in ((triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[2], triangle[0])):
            edge = (int(min(a, b)), int(max(a, b)))
            owners.setdefault(edge, []).append(index)
    for adjacent in owners.values():
        if any((marked[index] for index in adjacent)):
            expanded[np.asarray(adjacent, dtype=np.int64)] = True
    return expanded

def _quality_violating_parent_cells(candidate, *, min_angle_deg, max_aspect_ratio):

    (_, twice, lengths) = _geometry(candidate.points, candidate.triangles)
    angles = []
    for i in range(3):
        (a, b, c) = (lengths[:, i], lengths[:, (i + 1) % 3], lengths[:, (i + 2) % 3])
        angles.append(np.degrees(np.arccos(np.clip((b * b + c * c - a * a) / (2 * b * c), -1.0, 1.0))))
    minimum = np.min(np.stack(angles, axis=1), axis=1)
    aspect = lengths.max(axis=1) ** 2 / twice
    bad = (twice <= 0) | (minimum < min_angle_deg) | (aspect > max_aspect_ratio)
    return np.unique(np.asarray(candidate.parent_cells, dtype=np.int64)[bad])

def adapt_parent(data, physics, *, cumulative_P=None, cumulative_parent_cells=None, fixed_dofs_fn=None, force_fn=None, source_root=SOURCE_ROOT, node_cap=180000, max_passes=8, min_angle_deg=1.0, max_aspect_ratio=1000.0):

    (refine, prolong, load, EnergyAudit, predictor) = _external(source_root)
    support = fixed_dofs if fixed_dofs_fn is None else fixed_dofs_fn
    assemble_force = (lambda p, t: load(p, t, physics['traction_y'])) if force_fn is None else force_fn
    if physics['ell'] <= 0 or physics['dt'] <= 0 or max_passes < 0:
        raise TransferError('invalid length/time scale or refinement limit')
    old = data
    (n, m) = (len(old['points']), len(old['triangles']))
    if n > node_cap:
        raise MeshResourceError('parent exceeds node cap')
    for key in FIELDS:
        size = m if key in CELL_FIELDS else n
        if key not in old or len(old[key]) != size or (not np.isfinite(old[key]).all()):
            raise TransferError(f'invalid state field {key}')
    result = dict(old)
    points = np.asarray(old['points'], dtype=np.float64)
    triangles = np.asarray(old['triangles'], dtype=np.int64)
    be = np.asarray(old.get('boundary_edges', np.column_stack((boundary_edges(triangles), np.zeros(len(boundary_edges(triangles)), dtype=np.int64)))), dtype=np.int64)
    quality_before = mesh_certificate(points, triangles, be, min_angle_deg=min_angle_deg, max_aspect_ratio=max_aspect_ratio)
    old_fixed = np.sort(np.asarray(support(points), dtype=np.int64))
    if not np.array_equal(np.sort(old['fixed']), old_fixed):
        raise TransferError('parent support differs from registered support')
    total_P = sparse.eye(n, format='csr') if cumulative_P is None else sparse.csr_matrix(cumulative_P)
    if total_P.shape[0] != n or np.any(total_P.data < 0) or (not np.isfinite(total_P.data).all()) or (np.max(abs(np.asarray(total_P.sum(axis=1)).ravel() - 1)) > 1e-13):
        raise TransferError('invalid cumulative nodal map')
    cumulative_cells = np.arange(m) if cumulative_parent_cells is None else np.asarray(cumulative_parent_cells)
    if cumulative_cells.shape != (m,) or not np.issubdtype(cumulative_cells.dtype, np.integer) or np.any(cumulative_cells < 0):
        raise TransferError('invalid cumulative parent mapping')
    local_P = sparse.eye(n, format='csr')
    local_cells = np.arange(m)
    passes = []
    for level in range(max_passes + 1):
        (marked, h, zone) = _marked(points, triangles, result['damage'], physics['ell'])
        if not np.any(marked):
            break
        if level == max_passes:
            raise MeshResourceError('refinement pass limit')
        trial_marked = marked.copy()
        quality_failures = []
        mesh = quality = None
        quality_closure_rings = 0
        while True:
            red = triangles[trial_marked]
            split = np.unique(np.sort(np.concatenate((red[:, [0, 1]], red[:, [1, 2]], red[:, [2, 0]])), axis=1), axis=0)
            if len(points) + len(split) > node_cap:
                raise MeshResourceError('refinement would exceed node cap')
            candidate = refine(points, triangles, be, red_marked_cells=trial_marked)
            try:
                candidate_quality = mesh_certificate(candidate.points, candidate.triangles, candidate.boundary_edges, min_angle_deg=min_angle_deg, max_aspect_ratio=max_aspect_ratio)
            except MeshResourceError as exc:
                quality_failures.append(str(exc))
                bad_parents = _quality_violating_parent_cells(candidate, min_angle_deg=min_angle_deg, max_aspect_ratio=max_aspect_ratio)
                new_parents = bad_parents[~trial_marked[bad_parents]]
                if not len(new_parents):
                    raise MeshResourceError('targeted red refinement cannot close quality limit: ' + str(exc))
                trial_marked[new_parents] = True
                quality_closure_rings += 1
                continue
            (mesh, quality) = (candidate, candidate_quality)
            break
        P = prolong(mesh, len(points))
        validate_mapping(points, triangles, mesh, P)
        for key in NODAL_FIELDS:
            result[key] = P @ result[key]
        for key in CELL_FIELDS:
            result[key] = result[key][mesh.parent_cells]
        local_cells = local_cells[mesh.parent_cells]
        cumulative_cells = cumulative_cells[mesh.parent_cells]
        local_P = P @ local_P
        total_P = P @ total_P
        (points, triangles, be) = (mesh.points, mesh.triangles, mesh.boundary_edges)
        passes.append(dict(level=level, marked=int(marked.sum()), actual_red_marked=int(trial_marked.sum()), quality_closure_rings=quality_closure_rings, rejected_quality_candidates=quality_failures, **quality))
    new_fixed = np.sort(np.asarray(support(points), dtype=np.int64))
    result.update(points=points, triangles=triangles, boundary_edges=be, fixed=new_fixed, force=np.asarray(assemble_force(points, triangles), dtype=np.float64))
    fixed_set = set((int(i) for i in old_fixed))
    support_violations = []
    for dof in new_fixed:
        (node, component) = divmod(int(dof), 2)
        parents = local_P.getrow(node).indices
        if any((2 * int(parent) + component not in fixed_set for parent in parents)):
            support_violations.append(int(dof))
    if support_violations:
        raise TransferError(f'new support is not inherited from parent support: {support_violations[:8]}')
    bc = {key: float(np.max(abs(result[key].ravel()[new_fixed] - np.repeat(local_P @ old[key], 1, axis=0).ravel()[new_fixed]), initial=0)) for key in NODAL_FIELDS if key != 'damage'}
    if max(bc.values(), default=0.0) > 1e-13:
        raise TransferError(f'constrained state does not equal prolongated parent: {bc}')
    virtual_error = float(np.max(abs(local_P.T @ result['force'].reshape(-1, 2) - np.asarray(old['force']).reshape(-1, 2))))
    force_scale = max(float(np.max(abs(old['force']))), 1e-20)
    if virtual_error > 1e-10 * force_scale + 1e-15:
        raise TransferError('reassembled force does not preserve virtual work')
    (moments_before, moments_after) = (_force_moments(old['points'], old['force']), _force_moments(points, result['force']))
    if np.max(abs(moments_after - moments_before)) > 1e-12 * max(1.0, float(np.linalg.norm(old['force']))):
        raise TransferError('boundary force/moment changed')
    before = EnergyAudit(old, physics).components(old)
    after = EnergyAudit(result, physics).components(result)
    energy_scale = max(sum((abs(before[k]) for k in ('K', 'Psi', 'Gamma', 'W'))), 1e-20)
    absolute_tolerance = 1e-12 * energy_scale
    jumps = {k: abs(after[k] - before[k]) for k in ('K', 'Psi', 'Gamma', 'W')}
    relative = {k: jumps[k] / max(abs(before[k]), 1e-30) for k in jumps}
    if any((jumps[k] > 1e-08 * abs(before[k]) + absolute_tolerance for k in jumps)):
        raise TransferError(f'energy jumped during transfer: {relative}')
    time_error = float(np.max(abs(predictor(result) - local_P @ predictor(old))))
    if time_error > 1e-12:
        raise TransferError('P does not commute with Houbolt predictor')
    time_errors = {'next_predictor': time_error}
    names = ('displacement', 'previous_displacement_1', 'previous_displacement_2', 'previous_displacement_3')
    for (name, coefficients, divisor) in (('velocity', (3, -4, 1, 0), 2 * physics['dt']), ('acceleration', (2, -5, 4, -1), physics['dt'] ** 2)):
        coarse_numerator = sum((c * old[k] for (c, k) in zip(coefficients, names)))
        fine_numerator = sum((c * result[k] for (c, k) in zip(coefficients, names)))
        numerator_error = float(np.max(abs(local_P @ coarse_numerator - fine_numerator)))
        envelope = abs(local_P) @ sum((abs(c) * abs(old[k]) for (c, k) in zip(coefficients, names))) + sum((abs(c) * abs(result[k]) for (c, k) in zip(coefficients, names)))
        envelope_max = float(np.max(envelope, initial=0.0))
        forward_bound = 64 * np.finfo(np.float64).eps * envelope_max + np.finfo(np.float64).tiny
        if numerator_error > forward_bound:
            raise TransferError(f'P does not commute with Houbolt {name}')
        time_errors[name] = dict(numerator_max_abs_error=numerator_error, numerator_absolute_envelope=envelope_max, normalized_forward_error=numerator_error / max(envelope_max, np.finfo(np.float64).tiny), forward_error_bound=forward_bound, derivative_max_abs_error=numerator_error / divisor, divisor=float(divisor), semantics='same P applied to each history; condition-aware IEEE-754 forward-error certificate')
    certificate = dict(status='PASS', changed=bool(passes), parent_mesh_id=mesh_identity(old), mesh_id=mesh_identity(result), P_sha256=sparse_hash(total_P), local_P_sha256=sparse_hash(local_P), local_parent_cells=local_cells, cumulative_parent_cells=cumulative_cells, parent_cells_sha256=array_hash(cumulative_cells), passes=passes, quality_before=quality_before, quality_after=mesh_certificate(points, triangles, be, min_angle_deg=min_angle_deg, max_aspect_ratio=max_aspect_ratio), fields={key: dict(before_sha256=array_hash(old[key]), after_sha256=array_hash(result[key]), transfer='parent_cells' if key in CELL_FIELDS else 'P') for key in FIELDS}, energy_before=before, energy_after=after, energy_absolute_jump=jumps, energy_relative_jump=relative, energy_relative_tolerance=1e-08, energy_absolute_tolerance=absolute_tolerance, hard_boundary_max=bc, hard_boundary_tolerance=1e-12, force_virtual_work_max_error=virtual_error, force_moments_before=moments_before.tolist(), force_moments_after=moments_after.tolist(), time_predictor_commutation_max=time_error, time_combination_commutation_max=time_errors, predictor_semantics='archive interpolated; next-step predictor not substituted', zone_definition='triangle intersects closed 6ell neighborhood of exact committed P1 d>=0.15 region', zone_max_h_over_ell=float(np.max(h[zone], initial=0) / physics['ell']), node_cap=node_cap, max_passes=max_passes)
    return (result, certificate, total_P.tocsr())

def store_mesh_artifacts(root, data, certificate, cumulative_P):

    if mesh_identity(data) != certificate['mesh_id'] or sparse_hash(cumulative_P) != certificate['P_sha256']:
        raise TransferError('artifact inputs differ from transfer certificate')
    if array_hash(certificate['cumulative_parent_cells']) != certificate['parent_cells_sha256']:
        raise TransferError('artifact parent map differs from transfer certificate')
    root = Path(root)
    folder = root / certificate['mesh_id'][:16]
    folder.mkdir(parents=True, exist_ok=True)
    mesh_file = folder / 'MESH.npz'
    P_file = folder / ('P_' + certificate['P_sha256'][:16] + '.npz')
    if not mesh_file.exists():
        np.savez_compressed(mesh_file, **{k: data[k] for k in ('points', 'triangles', 'boundary_edges', 'force', 'fixed')})
    else:
        with np.load(mesh_file, allow_pickle=False) as z:
            if any((not np.array_equal(z[k], data[k]) for k in z.files)):
                raise TransferError('immutable mesh artifact collision')
    if not P_file.exists():
        sparse.save_npz(P_file, cumulative_P)
    elif sparse_hash(sparse.load_npz(P_file)) != certificate['P_sha256']:
        raise TransferError('stored P checksum mismatch')
    transfer_id = array_hash(np.frombuffer(json.dumps({k: v for (k, v) in certificate.items() if not isinstance(v, np.ndarray)}, sort_keys=True).encode(), dtype=np.uint8))
    transfer_dir = folder / 'transfers' / transfer_id[:16]
    transfer_dir.mkdir(parents=True, exist_ok=True)
    mapping_file = transfer_dir / 'PARENT_CELLS.npz'
    np.savez_compressed(mapping_file, local_parent_cells=certificate['local_parent_cells'], cumulative_parent_cells=certificate['cumulative_parent_cells'])
    manifest = dict(mesh_id=certificate['mesh_id'], mesh_path=str(mesh_file.resolve()), P_path=str(P_file.resolve()), parent_cells_path=str(mapping_file.resolve()), mesh_sha256=hashlib.sha256(mesh_file.read_bytes()).hexdigest(), P_sha256=certificate['P_sha256'], prolongation_path=str(P_file.resolve()), prolongation_sha256=hashlib.sha256(P_file.read_bytes()).hexdigest(), parent_cells_sha256=hashlib.sha256(mapping_file.read_bytes()).hexdigest())
    payload = {k: v for (k, v) in certificate.items() if not isinstance(v, np.ndarray)}
    payload.update(manifest)
    (transfer_dir / 'MESH_TRANSFER.json').write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')
    manifest['certificate_path'] = str((transfer_dir / 'MESH_TRANSFER.json').resolve())
    return manifest
