import math
import torch
from torch import nn
from pure_native_network_v1 import build_registered_feature_matrix, c1_compact_bump
from pure_native_network_arm_b3_v23_1 import B3Network, TIP_R, TIP_COLUMNS, TIP_HIDDEN


def polar_tip_inputs_centered(points, centre, R=TIP_R):

    c = torch.as_tensor(centre, dtype=points.dtype, device=points.device).reshape(2)
    rel = points - c
    x = rel[:, 0]
    y = rel[:, 1]
    r = torch.linalg.vector_norm(rel, dim=1)
    theta = torch.atan2(y, x)
    return torch.stack((torch.sqrt(r / R), theta / math.pi, torch.sin(theta / 2.0), torch.cos(theta / 2.0)), dim=1), r


class B6Network(B3Network):
    def __init__(self, seed=20260917, device='cpu', force_tip_zero=False):
        super().__init__(seed=seed, device=device, force_tip_zero=force_tip_zero)
        self.centre = (0.0, 0.0)

    def set_centre(self, x, y):
        self.centre = (float(x), float(y))

    def tip_correction(self, points):
        inputs, r = polar_tip_inputs_centered(points, self.centre, self.R)
        bump = c1_compact_bump(r / self.R)
        return bump[:, None] * self.tip(inputs)


def b6_feature_matrix(model, points):

    old, names, slices = build_registered_feature_matrix(model.base, points)
    inputs, r = polar_tip_inputs_centered(points, model.centre, model.R)
    bump = c1_compact_bump(r / model.R)
    hidden = model.tip.layers[:-1](inputs)
    extra = torch.zeros((2 * points.shape[0], TIP_COLUMNS), dtype=points.dtype, device=points.device)
    extra[0::2, :TIP_HIDDEN] = bump[:, None] * hidden
    extra[1::2, TIP_HIDDEN:] = bump[:, None] * hidden
    matrix = torch.cat((old, extra), dim=1)
    if matrix.shape[1] != 1478 + TIP_COLUMNS:
        raise ValueError(f'B6 feature width {matrix.shape[1]} != {1478 + TIP_COLUMNS}')
    return matrix


def build_b6(*, seed=20260917, device='cpu', force_tip_zero=False):
    return B6Network(seed=seed, device=device, force_tip_zero=force_tip_zero)
