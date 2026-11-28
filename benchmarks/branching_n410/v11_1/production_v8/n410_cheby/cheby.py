# -*- coding: utf-8 -*-

import torch
from torch import nn


class ChebyLayer(nn.Module):
    def __init__(self, in_dim, out_dim, degree=5):
        super().__init__()
        self.in_dim, self.out_dim, self.degree = int(in_dim), int(out_dim), int(degree)
        self.coefficients = nn.Parameter(torch.zeros(out_dim, in_dim, degree))
        self.bias = nn.Parameter(torch.zeros(out_dim))
        with torch.no_grad():
            self.coefficients.normal_(0.0, 1.0 / max(1.0, in_dim) ** 0.5)

    def chebyshev(self, t):
        basis = [t]
        if self.degree > 1:
            basis.append(2.0 * t * t - 1.0)
        for _ in range(2, self.degree):
            basis.append(2.0 * t * basis[-1] - basis[-2])
        return torch.stack(basis, dim=-1)

    def forward(self, x):
        t = torch.tanh(x)
        T = self.chebyshev(t)
        return torch.einsum("...ik,oik->...o", T, self.coefficients) + self.bias


class TrueChebyNet(nn.Module):


    def __init__(self, in_dim=2, out_dim=2, width=64, hidden_layers=2, degree=5, zero_head=True):
        super().__init__()
        self.in_dim, self.out_dim, self.width, self.degree = in_dim, out_dim, width, degree
        self.hidden_layers = int(hidden_layers)
        layers, last = [], int(in_dim)
        for _ in range(self.hidden_layers):
            layers.append(ChebyLayer(last, width, degree))
            last = width
        self.hidden = nn.ModuleList(layers)
        self.head = nn.Linear(last, out_dim)
        if zero_head:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)
        else:
            with torch.no_grad():
                self.head.weight.normal_(0.0, 1.0 / max(1.0, last) ** 0.5)

    def features(self, x):
        for layer in self.hidden:
            x = layer(x)
        return x

    def forward(self, x):
        return self.head(self.features(x))

    @property
    def head_columns(self):
        return self.head.weight.numel() + self.head.bias.numel()

    def coefficients(self):
        return [layer.coefficients for layer in self.hidden]


def is_true_cheby(model, min_degree=5):

    if not isinstance(model, TrueChebyNet):
        return False
    if len(model.hidden) < 1:
        return False
    for layer in model.hidden:
        if not isinstance(layer, ChebyLayer) or layer.coefficients.shape[2] < min_degree:
            return False
    linears = [m for m in model.modules() if isinstance(m, nn.Linear)]
    return len(linears) == 1 and linears[0] is model.head


def upgrade_degree(model, new_degree):

    new = TrueChebyNet(model.in_dim, model.out_dim, model.width, model.hidden_layers,
                       new_degree, zero_head=False)
    new = new.to(dtype=model.head.weight.dtype)
    with torch.no_grad():
        for old, fresh in zip(model.hidden, new.hidden):
            fresh.coefficients.zero_()
            fresh.coefficients[:, :, :old.degree] = old.coefficients
            fresh.bias.copy_(old.bias)
        new.head.weight.copy_(model.head.weight)
        new.head.bias.copy_(model.head.bias)
    return new
