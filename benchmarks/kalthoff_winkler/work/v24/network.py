from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

_SOURCE = Path(__file__).resolve().parents[2]
if str(_SOURCE) not in sys.path:
    sys.path.append(str(_SOURCE))
from pure_native_network_v1 import build_registered_feature_matrix, c1_compact_bump
from pure_native_network_arm_b6_v23_3 import build_b6


def _patches(geometry):
    if geometry is None:
        return [dict(track_id='track_000001', centre=[0., 0.], angle=0., mode='polar')]
    if isinstance(geometry, dict):
        return copy.deepcopy(geometry.get('patches', geometry.get('geometry', [])))
    return copy.deepcopy(list(geometry))


def freeze_geometry(geometry, previous_geometry=None, *, ell=.0025,
                    cartesian_qualified=False):

    patches = _patches(geometry)
    if len(patches) > 4:
        raise ValueError('COVERAGE_RESOURCE_LIMIT: more than four active patches')
    previous = {str(p['track_id']): p for p in _patches(previous_geometry)} if previous_geometry is not None else {}
    result = []
    for patch in patches:
        ident = str(patch['track_id'])
        if '.' in ident or not ident:
            raise ValueError('track_id must be a nonempty module-safe string')
        raw = np.asarray(patch.get('raw_position', patch.get('centre', patch.get('position'))), float)
        angle = float(patch.get('raw_angle', patch.get('angle_rad', patch.get('angle', 0.))))
        if raw.shape != (2,) or not np.isfinite(raw).all() or not math.isfinite(angle):
            raise ValueError('nonfinite patch geometry')
        centre, limited_angle = raw.copy(), angle
        old = previous.get(ident)
        if old:
            old_c = np.asarray(old['centre'], float)
            delta = raw - old_c
            length = np.linalg.norm(delta)
            centre = old_c + delta * min(1., ell / max(length, 1e-300))
            da = (angle - float(old['angle']) + math.pi) % (2 * math.pi) - math.pi
            limited_angle = float(old['angle']) + float(np.clip(da, -math.pi / 12, math.pi / 12))
        mode = patch.get('mode', 'polar')
        if patch.get('ambiguous') or patch.get('cut_safe') is False:
            mode = 'cartesian'
        if mode not in ('polar', 'cartesian'):
            raise ValueError('unknown local feature mode')
        if mode == 'cartesian' and not cartesian_qualified:
            raise ValueError('COVERAGE_UNQUALIFIED: Cartesian patch requires CPU and short-window qualification')


        result.append(dict(track_id=ident, parent_id=patch.get('parent_id'),
                           centre=centre.tolist(), angle=limited_angle, angle_rad=limited_angle,
                           raw_position=raw.tolist(), raw_angle=angle,
                           radius=float(patch.get('radius', 4 * ell)), mode=mode,
                           ambiguous=bool(patch.get('ambiguous', False)),
                           cut_safe=patch.get('cut_safe'),
                           capped=bool(np.linalg.norm(centre-raw) > 1e-14 or abs(limited_angle-angle) > 1e-14)))
    if len({p['track_id'] for p in result}) != len(result):
        raise ValueError('duplicate patch identity')

    return sorted(result, key=lambda p: p['track_id'])


def patch_inputs(points, geometry):
    centre = torch.as_tensor(geometry['centre'], dtype=points.dtype, device=points.device)
    rel = points - centre
    a = float(geometry['angle'])
    x = math.cos(a) * rel[:, 0] + math.sin(a) * rel[:, 1]
    y = -math.sin(a) * rel[:, 0] + math.cos(a) * rel[:, 1]
    r = torch.linalg.vector_norm(rel, dim=1)
    R = float(geometry['radius'])
    if geometry['mode'] == 'polar':
        theta = torch.atan2(y, x)
        inputs = torch.stack((torch.sqrt(r / R), theta / math.pi,
                              torch.sin(theta / 2), torch.cos(theta / 2)), dim=1)
    else:

        inputs = torch.stack((x / R, y / R, (x / R)**2, (y / R)**2), dim=1)
    return inputs, c1_compact_bump(r / R)


class MultiPatchNetwork(nn.Module):
    def __init__(self, base, prototype, geometry):
        super().__init__()
        self.base = base
        self._geometry = copy.deepcopy(tuple(geometry))
        self.patches = nn.ModuleDict({p['track_id']: copy.deepcopy(prototype) for p in geometry})

    @property
    def geometry(self):
        return self.geometry_payload()

    def geometry_payload(self):
        return copy.deepcopy(list(self._geometry))

    def forward(self, points):
        field = self.base(points)
        for g in self._geometry:
            inputs, bump = patch_inputs(points, g)
            field = field + bump[:, None] * self.patches[g['track_id']](inputs)
        return field


def prepare_model(oldstate=None, geometry=None, *, previous_geometry=None,
                  ell=.0025, device='cpu', seed=20260917,
                  cartesian_qualified=False, geometry_is_frozen=False):

    if isinstance(oldstate, nn.Module):
        if previous_geometry is None and hasattr(oldstate, 'geometry_payload'):
            previous_geometry = oldstate.geometry_payload()
        oldstate = oldstate.state_dict()
    g = _patches(geometry) if geometry_is_frozen else freeze_geometry(
        geometry, previous_geometry, ell=ell, cartesian_qualified=cartesian_qualified)
    if len(g) > 4 or len({p['track_id'] for p in g}) != len(g):
        raise ValueError('invalid frozen patch identity/count')
    if any(p['mode'] == 'cartesian' for p in g) and not cartesian_qualified:
        raise ValueError('COVERAGE_UNQUALIFIED')
    prototype = build_b6(seed=seed, device=device)
    oldstate = dict(oldstate or {})
    legacy = any(k.startswith('tip.') for k in oldstate)
    if legacy:
        prototype.load_state_dict(oldstate, strict=True)
    elif oldstate:
        prototype.base.load_state_dict({k[5:]: v for k, v in oldstate.items() if k.startswith('base.')}, strict=True)
    model = MultiPatchNetwork(prototype.base, prototype.tip, g).to(device=device, dtype=torch.float64)
    old_ids = sorted({k.split('.')[1] for k in oldstate if k.startswith('patches.')})
    for i, patch in enumerate(g):
        ident = patch['track_id']
        source = ident if ident in old_ids else patch.get('parent_id')
        if source not in old_ids:
            source = old_ids[0] if old_ids else None
        if source is not None:
            prefix = f'patches.{source}.'
            model.patches[ident].load_state_dict({k[len(prefix):]: v for k, v in oldstate.items() if k.startswith(prefix)}, strict=True)
        is_new = ident not in old_ids and not (legacy and i == 0)
        if is_new:
            nn.init.zeros_(model.patches[ident].layers[-1].weight)
            nn.init.zeros_(model.patches[ident].layers[-1].bias)
    return model


def feature_matrix(model, points, fixed=None):

    if not torch.is_tensor(points):
        parameter = next(model.parameters())
        points = torch.as_tensor(points, dtype=parameter.dtype, device=parameter.device)
    columns = [build_registered_feature_matrix(model.base, points)[0]]
    for g in model._geometry:
        inputs, bump = patch_inputs(points, g)
        hidden = model.patches[g['track_id']].layers[:-1](inputs) * bump[:, None]
        block = points.new_zeros((2 * len(points), 64))
        block[0::2, :32] = hidden
        block[1::2, 32:] = hidden
        columns.append(block)
    result = torch.cat(columns, dim=1)
    if fixed is not None:
        result[torch.as_tensor(fixed, dtype=torch.long, device=result.device)] = 0.
    return result
