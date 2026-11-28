import math
import torch
from torch import nn
from pure_native_network_v1 import MLP, build_fresh_native, build_registered_feature_matrix, c1_compact_bump

TIP_R = 0.01
TIP_SEED_OFFSET = 702
TIP_HIDDEN = 32
TIP_COLUMNS = 64


def polar_tip_inputs(points, R=TIP_R):

    x = points[:, 0]
    y = points[:, 1]
    r = torch.linalg.vector_norm(points, dim=1)
    theta = torch.atan2(y, x)
    return torch.stack((torch.sqrt(r / R), theta / math.pi, torch.sin(theta / 2.0), torch.cos(theta / 2.0)), dim=1), r


class B3Network(nn.Module):
    def __init__(self, seed=20260917, device='cpu', force_tip_zero=False):
        super().__init__()
        self.base = build_fresh_native(seed=seed, device=device)
        self.force_tip_zero = bool(force_tip_zero)
        self.R = float(TIP_R)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed) + TIP_SEED_OFFSET)
            self.tip = MLP(4, 2, hidden_layers=3, width=TIP_HIDDEN, activation=nn.Tanh)
            nn.init.zeros_(self.tip.layers[-1].weight)
            nn.init.zeros_(self.tip.layers[-1].bias)
        self.to(device=device, dtype=torch.float64)
        if self.force_tip_zero:
            for parameter in self.tip.parameters():
                parameter.requires_grad_(False)

    def tip_correction(self, points):
        inputs, r = polar_tip_inputs(points, self.R)
        bump = c1_compact_bump(r / self.R)
        return bump[:, None] * self.tip(inputs)

    def forward(self, points):
        field = self.base(points)
        if self.force_tip_zero:
            return field
        return field + self.tip_correction(points)


def b3_feature_matrix(model, points):

    old, names, slices = build_registered_feature_matrix(model.base, points)
    inputs, r = polar_tip_inputs(points, model.R)
    bump = c1_compact_bump(r / model.R)
    hidden = model.tip.layers[:-1](inputs)
    extra = torch.zeros((2 * points.shape[0], TIP_COLUMNS), dtype=points.dtype, device=points.device)
    extra[0::2, :TIP_HIDDEN] = bump[:, None] * hidden
    extra[1::2, TIP_HIDDEN:] = bump[:, None] * hidden
    matrix = torch.cat((old, extra), dim=1)
    if matrix.shape[1] != 1478 + TIP_COLUMNS:
        raise ValueError(f'B3 feature width {matrix.shape[1]} != {1478 + TIP_COLUMNS}')
    return matrix


def build_b3(*, seed=20260917, device='cpu', force_tip_zero=False):
    return B3Network(seed=seed, device=device, force_tip_zero=force_tip_zero)


def build_b1(*, seed=20260917, device='cpu'):
    return build_fresh_native(seed=seed, device=device)
