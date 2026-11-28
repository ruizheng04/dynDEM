from __future__ import annotations
from sent_runtime.paths import EXTERNAL as PORTABLE_EXTERNAL
import math
import sys
from pathlib import Path
import torch
from torch import nn
SOURCE = Path(str(PORTABLE_EXTERNAL / 'tools'))
if str(SOURCE) not in sys.path:
    sys.path.insert(0, str(SOURCE))
from pure_native_network_v1 import MLP, c1_compact_bump
WIDTH_SCALE = 1.0

def scaled_mlp(*args, **kwargs):
    kwargs['width'] = max(2, round(kwargs['width'] * WIDTH_SCALE))
    return MLP(*args, **kwargs)

class CaseNetwork(nn.Module):


    def __init__(self, bounds, tip, ell, seed=20260928, output_scale=1.0):
        super().__init__()
        self.bounds = tuple((float(x) for x in bounds))
        self.tip = tuple((float(x) for x in tip))
        self.tip_radius = 4.0 * float(ell)
        if not math.isfinite(output_scale) or output_scale <= 0:
            raise ValueError('output_scale must be finite and positive')
        self.output_scale = float(output_scale)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.bulk = scaled_mlp(2, 2, hidden_layers=4, width=96, activation=nn.Tanh)
            self.top = scaled_mlp(5, 2, hidden_layers=3, width=48, activation=nn.Tanh)
            self.bottom = scaled_mlp(5, 2, hidden_layers=3, width=48, activation=nn.Tanh)
            self.coarse = scaled_mlp(2, 2, hidden_layers=3, width=48, activation=nn.Tanh)
            self.locals = nn.ModuleList((scaled_mlp(2, 2, hidden_layers=3, width=32, activation=nn.Tanh) for _ in range(15)))
            self.tip_net = scaled_mlp(4, 2, hidden_layers=3, width=32, activation=nn.Tanh)
        for net in self.networks():
            nn.init.zeros_(net.layers[-1].weight)
            nn.init.zeros_(net.layers[-1].bias)

    def networks(self):
        return (self.bulk, self.top, self.bottom, self.coarse, *self.locals, self.tip_net)

    def normalized(self, p):
        (xmin, xmax, ymin, ymax) = self.bounds
        return torch.stack((2 * (p[:, 0] - xmin) / (xmax - xmin) - 1, 2 * (p[:, 1] - ymin) / (ymax - ymin) - 1), dim=1)

    def branches(self, p):
        z = self.normalized(p)
        y = z[:, 1]
        wt = torch.exp(-(1 - y).clamp_min(0) / 0.35)
        wb = torch.exp(-(y + 1).clamp_min(0) / 0.35)
        wk = (1 - wt) * (1 - wb)
        den = (wk + wt + wb).clamp_min(1e-12)
        top_in = torch.stack((z[:, 0], 1 - y, z[:, 0] ** 2, torch.exp(-(1 - y).clamp_min(0)), z[:, 0] * (1 - y)), dim=1)
        bot_in = torch.stack((z[:, 0], y + 1, z[:, 0] ** 2, torch.exp(-(y + 1).clamp_min(0)), z[:, 0] * (y + 1)), dim=1)
        values = [(self.bulk, z, wk / den), (self.top, top_in, wt / den), (self.bottom, bot_in, wb / den), (self.coarse, z, torch.ones_like(y))]
        index = 0
        for ix in range(5):
            for iy in range(3):
                (cx, cy) = (-0.8 + 0.4 * ix, -2 / 3 + 2 / 3 * iy)
                (xi, eta) = ((z[:, 0] - cx) / 0.3, (z[:, 1] - cy) / 0.5)
                w = c1_compact_bump(xi.abs()) * c1_compact_bump(eta.abs())
                values.append((self.locals[index], torch.stack((xi, eta), dim=1), w))
                index += 1
        rel = p - p.new_tensor(self.tip)
        r = torch.linalg.vector_norm(rel, dim=1)
        theta = torch.atan2(rel[:, 1], rel[:, 0])
        tip_in = torch.stack((torch.sqrt((r / self.tip_radius).clamp_min(0)), theta / math.pi, torch.sin(theta / 2), torch.cos(theta / 2)), dim=1)
        values.append((self.tip_net, tip_in, c1_compact_bump(r / self.tip_radius)))
        return values

    def forward(self, p):
        result = p.new_zeros((len(p), 2))
        for (network, inputs, weight) in self.branches(p):
            result = result + self.output_scale * weight[:, None] * network(inputs)
        return result

def feature_matrix(model, points, fixed=()):
    if not torch.is_tensor(points):
        par = next(model.parameters())
        points = torch.as_tensor(points, dtype=par.dtype, device=par.device)
    columns = []
    with torch.no_grad():
        branches = model.branches(points)
        for (branch_index, (network, inputs, weight)) in enumerate(branches):
            hidden = network.layers[:-1](inputs) * (model.output_scale * weight)[:, None]
            include_bias = branch_index != len(branches) - 1
            block = points.new_zeros((2 * len(points), 2 * hidden.shape[1] + (2 if include_bias else 0)))
            block[0::2, :hidden.shape[1]] = hidden
            block[1::2, hidden.shape[1]:2 * hidden.shape[1]] = hidden
            if include_bias:
                block[0::2, -2] = model.output_scale * weight
                block[1::2, -1] = model.output_scale * weight
            columns.append(block)
        result = torch.cat(columns, dim=1)
        if len(fixed):
            result[torch.as_tensor(fixed, dtype=torch.long, device=result.device)] = 0
    if result.shape[1] != 1542:
        raise ValueError(f'CURRENT_REPRESENTATION_WIDTH_DRIFT:{result.shape[1]}')
    return result
