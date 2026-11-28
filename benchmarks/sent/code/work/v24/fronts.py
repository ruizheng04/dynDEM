from __future__ import annotations

import copy
import math

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from skimage.morphology import skeletonize


def _interpolator(points, tri, d):
    from matplotlib.tri import Triangulation, LinearTriInterpolator
    mesh = Triangulation(np.asarray(points)[:, 0], np.asarray(points)[:, 1], np.asarray(tri))
    return LinearTriInterpolator(mesh, np.asarray(d))


def _sample(interp, xy):
    return np.ma.filled(interp(xy[:, 0], xy[:, 1]), 0.).astype(float)


def p1_threshold_area(points, tri, damage, threshold=.5):

    p, t, d = np.asarray(points), np.asarray(tri), np.asarray(damage)
    q = p[t]
    area = np.abs(np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0])) / 2
    v = d[t]
    above = v >= threshold
    count = above.sum(axis=1)
    fractions = (count == 3).astype(float)
    for c in (1, 2):
        ids = np.flatnonzero(count == c)
        if not len(ids):
            continue

        pick = np.argmax(above[ids] if c == 1 else ~above[ids], axis=1)
        a = v[ids, pick]
        b = v[ids, (pick + 1) % 3]
        z = v[ids, (pick + 2) % 3]
        frac = ((threshold-a)/(b-a)) * ((threshold-a)/(z-a))
        fractions[ids] = frac if c == 1 else 1-frac
    return float(area @ fractions)


def _graph(mask, x, y):
    pix = np.argwhere(skeletonize(mask))
    index = np.full(mask.shape, -1, dtype=np.int64)
    if not len(pix):
        return np.empty((0, 2)), coo_matrix((0, 0)).tocsr()
    index[pix[:, 0], pix[:, 1]] = np.arange(len(pix))
    rows, cols, weights = [], [], []
    for dy, dx in [(0, 1), (1, -1), (1, 0), (1, 1)]:
        nb = pix + [dy, dx]
        ok = (nb[:, 0] >= 0) & (nb[:, 0] < mask.shape[0]) & (nb[:, 1] >= 0) & (nb[:, 1] < mask.shape[1])
        source = np.flatnonzero(ok)
        target = index[nb[ok, 0], nb[ok, 1]]
        keep = target >= 0
        source, target = source[keep], target[keep]

        if dx and dy:
            a = pix[source]
            axial = (index[a[:, 0], a[:, 1]+dx] >= 0) | (index[a[:, 0]+dy, a[:, 1]] >= 0)
            source, target = source[~axial], target[~axial]
        w = math.hypot(dx*(x[1]-x[0]), dy*(y[1]-y[0]))
        rows.extend([source, target]); cols.extend([target, source])
        weights.extend([np.full(len(source), w), np.full(len(source), w)])
    graph = coo_matrix((np.concatenate(weights), (np.concatenate(rows), np.concatenate(cols))), shape=(len(pix), len(pix))).tocsr()
    return np.column_stack((x[pix[:, 1]], y[pix[:, 0]])), graph


def _path(end, predecessor):
    result = [int(end)]
    while predecessor[result[-1]] >= 0:
        result.append(int(predecessor[result[-1]]))
    return result[::-1]


def _observe(values, threshold, x, y, seed, ell):
    labels, count = ndimage.label(values >= threshold, structure=np.ones((3, 3)))
    seed_col = int(np.argmin(abs(x-seed[0])))
    seed_row = int(np.argmin(abs(y-seed[1])))
    rr, cc = np.nonzero(labels)
    attached_label = 0
    if len(rr):
        distance = np.hypot(x[cc]-seed[0], y[rr]-seed[1])
        nearest = int(np.argmin(distance))
        if distance[nearest] <= 2*max(x[1]-x[0], y[1]-y[0]):
            attached_label = int(labels[rr[nearest], cc[nearest]])
    detached = []
    for i in range(1, count+1):
        if i == attached_label:
            continue
        yy, xx = np.nonzero(labels == i)
        detached.append(dict(kind='DETACHED_NUCLEATION_CANDIDATE', centre=[float(x[xx].mean()), float(y[yy].mean())],
                             bounds=[float(x[xx].min()), float(y[yy].min()), float(x[xx].max()), float(y[yy].max())]))
    if not attached_label:
        return [], [], detached, False, 0.
    xy, graph = _graph(labels == attached_label, x, y)
    if not len(xy):
        return [], [], detached, False, 0.
    root = int(np.argmin(np.linalg.norm(xy-np.asarray(seed), axis=1)))
    dist, pred = dijkstra(graph, directed=False, indices=root, return_predecessors=True)
    degree = np.diff(graph.indptr)
    terminals = np.flatnonzero((degree == 1) & (dist >= 3*ell) & np.isfinite(dist))
    paths = {int(i): _path(i, pred) for i in terminals}

    kept = []
    for end, path in paths.items():
        junctions = [j for j in path[:-1] if degree[j] >= 3]
        junction = junctions[-1] if junctions else root
        tail_length = float(dist[end]-dist[junction])
        if tail_length >= 3*ell:
            kept.append((end, path, tail_length))
    candidates = []
    for end, path, length in kept:
        back = [j for j in path if dist[end]-dist[j] >= 2*ell]
        tangent = xy[end]-xy[back[-1] if back else path[0]]
        angle = math.atan2(tangent[1], tangent[0])
        candidates.append(dict(position=xy[end].tolist(), raw_position=xy[end].tolist(),
                               angle=angle, angle_rad=angle, raw_angle=angle, terminal_length=length,
                               geodesic_length=float(dist[end]), path=xy[path].tolist(),
                               ambiguous=False, _path_indices=path))
    pairs = []
    for i, a in enumerate(candidates):
        for j in range(i+1, len(candidates)):
            b = candidates[j]
            common = []
            for aa, bb in zip(a['_path_indices'], b['_path_indices']):
                if aa != bb:
                    break
                common.append(aa)
            if common and dist[common[-1]] >= ell and min(a['geodesic_length'], b['geodesic_length'])-dist[common[-1]] >= 3*ell and np.linalg.norm(np.asarray(a['position'])-b['position']) >= 2*ell:
                pairs.append(dict(indices=[i, j], junction=xy[common[-1]].tolist(), shared_length=float(dist[common[-1]])))
    cyclic = graph.nnz//2 >= len(xy)
    for a in candidates:
        a.pop('_path_indices')
        a['ambiguous'] = bool(cyclic)
    return candidates, pairs, detached, bool(cyclic), float(graph.data.sum()/2)


def _extend_to_p1_front(interp, tracks, threshold, ell):

    for a in tracks:
        origin = np.asarray(a['position'])
        direction = np.array([math.cos(a['angle']), math.sin(a['angle'])])
        distances = np.linspace(0., 4*ell, 65)
        vals = _sample(interp, origin+distances[:, None]*direction)
        a['skeleton_position'] = origin.tolist()
        below = np.flatnonzero(vals < threshold)
        if not len(below) or below[0] == 0:
            a['ambiguous'] = True
            a['terminal_boundary_resolved'] = False
            continue
        k = int(below[0]); lo, hi = distances[k-1], distances[k]
        for _ in range(32):
            mid = .5*(lo+hi)
            if _sample(interp, (origin+mid*direction)[None, :])[0] >= threshold:
                lo = mid
            else:
                hi = mid
        extension = .5*(lo+hi)
        endpoint = origin+extension*direction
        a['position'] = endpoint.tolist(); a['raw_position'] = endpoint.tolist()
        a['path'].append(endpoint.tolist())
        a['terminal_length'] += extension; a['geodesic_length'] += extension
        a['terminal_boundary_resolved'] = True


def validate_patch_cuts(points, tri, damage, geometry, *, threshold=.5, ell=None):

    interp = _interpolator(points, tri, damage)
    result = copy.deepcopy(list(geometry))
    for p in result:
        angle = p.get('angle_rad', p.get('angle', 0.))
        axis = np.array([math.cos(angle), math.sin(angle)])

        ray = np.asarray(p['centre']) - np.linspace(.1, .95, 18)[:, None]*p['radius']*axis
        value = _sample(interp, ray)
        p['cut_min_damage'] = float(value.min())
        p['cut_safe'] = bool(np.all(value >= threshold))
        if not p['cut_safe'] or p.get('ambiguous'):
            p['mode'] = 'cartesian'
    return result


def update_tracks(points, tri, damage, previous=None, ell=.0025, *, step=None,
                  seed=None, spacing=None):

    previous = previous or {}
    if step is None:
        step = int(previous.get('step', -1))+1
    if previous and step == previous.get('step'):
        return copy.deepcopy(previous)
    if previous and step < previous.get('step', step):
        raise ValueError('observation time reversal')
    p = np.asarray(points, dtype=float)
    t = np.asarray(tri, dtype=np.int64)
    d = np.asarray(damage, dtype=float)
    if p.ndim != 2 or p.shape[1] != 2 or len(d) != len(p) or not np.isfinite(d).all() or ell <= 0:
        raise ValueError('invalid observation field')
    old_geometry = previous.get('observer_geometry')
    h = float(spacing or ell/4)
    if old_geometry:
        bounds, h, seed = old_geometry['bounds'], old_geometry['spacing'], old_geometry['seed']
    else:
        bounds = [float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())]


        seed = list(seed) if seed is not None else [0., 0.]
    x = np.arange(bounds[0], bounds[2]+h*.25, h)
    y = np.arange(bounds[1], bounds[3]+h*.25, h)
    if len(x)*len(y) > 12_000_000:
        raise ValueError('OBSERVER_RESOURCE_LIMIT')
    xx, yy = np.meshgrid(x, y)
    interp = _interpolator(p, t, d)
    values = _sample(interp, np.column_stack((xx.ravel(), yy.ravel()))).reshape(xx.shape)
    tracks, pairs, detached, ambiguous, length = _observe(values, .5, x, y, seed, ell)
    _extend_to_p1_front(interp, tracks, .5, ell)
    ambiguous = ambiguous or any(a['ambiguous'] for a in tracks)
    old_tracks = [a for a in previous.get('tracks', []) if a.get('status') == 'active']
    next_id = int(previous.get('next_track_id', 1))
    assigned, used = {}, set()
    if tracks and old_tracks:
        distances = np.array([[np.linalg.norm(np.asarray(a['position'])-b['position']) for b in tracks] for a in old_tracks])


        from scipy.spatial import cKDTree
        trees = [cKDTree(a['path']) for a in tracks]
        mismatch = np.array([[np.mean(tree.query(np.asarray(a['path']))[0]) for tree in trees] for a in old_tracks])
        cost = distances + 2*mismatch
        ii, jj = linear_sum_assignment(cost)
        for i, j in zip(ii, jj):
            if distances[i, j] <= 8*ell and mismatch[i, j] <= 3*ell:
                assigned[int(j)] = old_tracks[int(i)]
                used.add(old_tracks[int(i)]['track_id'])
    events = []
    retired = copy.deepcopy(previous.get('retired_tracks', []))
    for j, a in enumerate(tracks):
        old = assigned.get(j)
        if old:
            ident, parent_id, birth = old['track_id'], old.get('parent_id'), old['birth_step']
        else:
            ident = f'track_{next_id:06d}'; next_id += 1
            parent_id = None
            if old_tracks:
                distances = [float(np.min(np.linalg.norm(np.asarray(a['path'])-np.asarray(o['position']), axis=1))) for o in old_tracks]
                k = int(np.argmin(distances))
                if distances[k] <= 4*ell:
                    parent_id = old_tracks[k]['track_id']
            birth = step
            events.append(dict(event='TRACK_BIRTH', track_id=ident, parent_id=parent_id, step=step))
        smooth = np.asarray(a['position'])
        if old:
            origin = np.asarray(old.get('smooth_position', old['position']))
            delta = smooth-origin
            smooth = origin+delta*min(1., ell/max(np.linalg.norm(delta), 1e-300))
        a.update(track_id=ident, parent_id=parent_id, birth_step=birth, death_step=None,
                 status='active', smooth_position=smooth.tolist(), centre=a['position'])
    for old in old_tracks:
        if old['track_id'] not in used:
            near = [a['track_id'] for a in tracks if np.min(np.linalg.norm(np.asarray(a['path'])-old['position'], axis=1)) <= 2*ell]
            events.append(dict(event='TRACK_MERGE_CANDIDATE' if near else 'TRACK_DEATH', track_id=old['track_id'], into=near, step=step, ambiguous=bool(near)))
            retired.append(dict(old, status='merge_candidate' if near else 'dead', death_step=step, merge_into=near))
    persistent = {}
    confirmed = copy.deepcopy(previous.get('confirmed_branches', []))
    for pair in pairs:
        ids = sorted(tracks[i]['track_id'] for i in pair.pop('indices'))
        key = '|'.join(ids)
        prior = previous.get('branch_candidates', {}).get(key, {})
        streak = prior.get('streak', 0)+1 if previous.get('step') == step-1 else 1
        record = dict(track_ids=ids, streak=streak, first_step=prior.get('first_step', step), **pair)
        persistent[key] = record
        if streak >= 3 and not ambiguous and not any(q['key'] == key for q in confirmed):
            fact = dict(event='BRANCH_CONFIRMED', key=key, step=step, **record)
            confirmed.append(fact); events.append(fact)
    sensitivity = {}
    for threshold in (.15, .8):
        observed, pp, dd, aa, ll = _observe(values, threshold, x, y, seed, ell)
        _extend_to_p1_front(interp, observed, threshold, ell)
        sensitivity[str(threshold)] = dict(terminals=[a['position'] for a in observed], candidate_pairs=len(pp),
                                           detached_count=len(dd), ambiguous=aa, skeleton_length=ll,
                                           p1_area=p1_threshold_area(p, t, d, threshold))
    patches = [dict(track_id=a['track_id'], parent_id=a['parent_id'], centre=a['position'],
                    raw_position=a['position'], angle=a['angle'], angle_rad=a['angle'],
                    raw_angle=a['angle'], radius=4*ell, mode='polar', ambiguous=a['ambiguous']) for a in tracks]


    holds = [copy.deepcopy(a) for a in previous.get('parent_patch_holds', []) if a['expires_step'] >= step]
    held_parents = {a['parent_id'] for a in holds}
    for a in tracks:
        if a['birth_step'] != step or not a['parent_id'] or a['parent_id'] in held_parents:
            continue
        old = next((q for q in old_tracks if q['track_id'] == a['parent_id']), None)
        if old and any(q['track_id'] == old['track_id'] for q in tracks):
            holds.append(dict(track_id=f"hold_{old['track_id']}_{step}", parent_id=old['track_id'],
                              centre=old['position'], raw_position=old['position'], angle=old['angle'],
                              angle_rad=old['angle'], radius=4*ell, mode='polar', ambiguous=False,
                              expires_step=step+1, role='transient_parent'))
            held_parents.add(old['track_id'])
    available = max(0, 4-len(patches))
    patches.extend(holds[:available])
    patches = validate_patch_cuts(p, t, d, patches)
    uncovered = [a['track_id'] for a in patches[4:]]
    return dict(schema='v24-fronts-1', step=int(step), ell=float(ell), tracks=tracks, retired_tracks=retired,
                patches=patches[:4], parent_patch_holds=holds, omitted_parent_holds=[a['track_id'] for a in holds[available:]],
                uncovered_tracks=uncovered, coverage_status='COVERAGE_RESOURCE_LIMIT' if uncovered else 'COVERED',
                next_track_id=next_id, branch_candidates=persistent, confirmed_branches=confirmed,
                branch_status='CONFIRMED' if confirmed else ('AMBIGUOUS' if ambiguous or pairs else 'NOT_OBSERVED'),
                events=events, detached=detached, sensitivity=sensitivity,
                p1_area=p1_threshold_area(p, t, d), skeleton_length=length,
                observer_geometry=dict(bounds=bounds, spacing=h, seed=seed, length_method='uniform-physical-grid skeleton geodesic',
                                       positional_resolution=h, solver_refinement=False))
