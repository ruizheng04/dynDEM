# -*- coding: utf-8 -*-

import torch
from torch import nn

from .cheby import TrueChebyNet


class N410Modules(nn.Module):
    def __init__(self, points, centre, ell, *, width_global=64, width_local=32, degree=5,
                 hidden_layers=2, seeds=(1, 2, 3, 4), scale_global=1.0e-3, scale_local=1.0e-3,
                 with_bulk=False):
        super().__init__()
        P = torch.tensor(points, dtype=torch.float64)
        self.register_buffer("points", P)
        self.register_buffer("centre", torch.tensor(centre, dtype=torch.float64))
        self.register_buffer("g_centre", P.mean(dim=0))
        self.register_buffer("g_half", (P.max(dim=0).values - P.min(dim=0).values).max() / 2.0)
        self.ell = float(ell)
        self.specs = {}
        self.mods = nn.ModuleDict()
        self._add("global", TrueChebyNet(2, 2, width_global, hidden_layers, degree), scale_global, None, None)
        self._add("local4", TrueChebyNet(2, 2, width_local, hidden_layers, degree), scale_local, 4 * self.ell, seeds[1])
        self._add("local8", TrueChebyNet(2, 2, width_local, hidden_layers, degree), scale_local, 8 * self.ell, seeds[2])
        if with_bulk:
            self._add("bulk", TrueChebyNet(2, 2, width_local, hidden_layers, degree), scale_local, 16 * self.ell, seeds[3])
        self._rebuild_slices()

    def _add(self, name, net, scale, radius, seed):
        self.mods[name] = net.double()
        self.specs[name] = {"kind": "global" if radius is None else ("bulk" if name == "bulk" else "local"),
                            "radius": radius, "scale": float(scale), "seed": seed,
                            "degree": net.degree, "width": net.width, "hidden_layers": net.hidden_layers}

    def _rebuild_slices(self):
        self.slices, off = {}, 0
        for name in self.mods:
            k = self.mods[name].head_columns
            self.slices[name] = (off, off + k)
            off += k
        self.head_columns = off


    def _weight(self, name, P):
        if name == "global":
            x = (P - self.g_centre) / self.g_half
            return x, torch.ones((P.shape[0], 1), dtype=P.dtype, device=P.device)
        r = self.specs[name]["radius"]
        x = (P - self.centre) / r
        w = (1.0 - (x * x).sum(dim=1)).clamp(min=0.0).square()
        return x, w[:, None]

    def features(self, name, P):
        x, w = self._weight(name, P)
        return self.mods[name].features(x) * (self.specs[name]["scale"] * w)

    def basis(self, P):

        n = P.shape[0]
        cols = []
        for name in self.mods:
            F = self.features(name, P)
            w = self._weight(name, P)[1] * self.specs[name]["scale"]
            for comp in range(2):
                B = torch.zeros((2 * n, F.shape[1]), dtype=P.dtype)
                B[comp::2, :] = F
                cols.append(B)
            for comp in range(2):
                B = torch.zeros((2 * n, 1), dtype=P.dtype)
                B[comp::2, 0] = w[:, 0]
                cols.append(B)
        return torch.cat(cols, dim=1)

    def forward_modules(self, name, P):
        x, w = self._weight(name, P)
        return self.mods[name](x) * (self.specs[name]["scale"] * w)

    def correction(self, P):
        out = torch.zeros((P.shape[0], 2), dtype=P.dtype)
        for name in self.mods:
            out = out + self.forward_modules(name, P)
        return out


    def head_vector(self):
        parts = []
        for name in self.mods:
            h = self.mods[name].head
            parts += [h.weight.detach().reshape(-1), h.bias.detach()]
        return torch.cat(parts)

    def set_head_vector(self, v):
        v = torch.as_tensor(v, dtype=self.points.dtype)
        assert v.numel() == self.head_columns, "HEAD_DIMENSION"
        for name in self.mods:
            a, b = self.slices[name]
            h = self.mods[name].head
            k = h.weight.numel()
            with torch.no_grad():
                h.weight.copy_(v[a:a + k].reshape(h.weight.shape))
                h.bias.copy_(v[a + k:b])

    def hidden_parameters(self):
        params = []
        for name in self.mods:
            params += [p for n, p in self.mods[name].named_parameters() if not n.startswith("head")]
        return params

    def head_parameters(self):
        params = []
        for name in self.mods:
            params += list(self.mods[name].head.parameters())
        return params

    def module_ids(self):
        return list(self.mods.keys())

    def validate_optimizer_coverage(self, params):

        ids = {id(p) for p in params}
        missing = [n for n, p in self.named_parameters()
                   if not n.endswith("head.weight") and not n.endswith("head.bias") and id(p) not in ids]
        if missing:
            raise AssertionError("MISSING_OPTIMIZER_PARAMS:" + ",".join(missing[:5]))
        return True
