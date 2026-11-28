# -*- coding: utf-8 -*-

import importlib.util as _ilu
from pathlib import Path

L0 = 0.1
U0 = 1.0e-3
T0 = 80.0e-6
V0 = U0 / T0
A0 = U0 / T0 ** 2
H0 = 2221000.0
F0 = 22210000.0
E0 = 22210.0
C = 22.21e9
SI_DENSITY = 2450.089336642191

OLD = dict(
    lame_lambda=0.39981990094552006,
    lame_mu=0.60018009905448,
    density=0.17236670817214872,
    residual_stiffness=5e-05,
    dt=0.00125,
    gc=1.3507429085997305e-05,
    ell=0.0025,
)

Gc_SI = OLD["gc"] * H0 * L0
ELL_SI = OLD["ell"] * L0
DT_SI = OLD["dt"] * T0


def to_si_physics():
    return dict(
        lame_lambda=OLD["lame_lambda"] * C,
        lame_mu=OLD["lame_mu"] * C,
        density=SI_DENSITY,
        dt=DT_SI,
        residual_stiffness=OLD["residual_stiffness"],
        gc=Gc_SI,
        ell=ELL_SI,
    )


def validate_units():
    si = to_si_physics()
    checks = {
        "Gc_SI_is_3": abs(Gc_SI - 3.0) < 1e-12,
        "ell_si": abs(si["ell"] - 2.5e-4) < 1e-15,
        "dt_si": abs(si["dt"] - 1e-7) < 1e-18,
        "density_si": abs(si["density"] - 2450.089336642191) < 1e-9,
        "residual_dimensionless": si["residual_stiffness"] == OLD["residual_stiffness"],
    }
    if not all(checks.values()):
        raise AssertionError("UNIT_INVARIANT_FAILED:" + ",".join(k for k, v in checks.items() if not v))
    return checks


def count_gc_definitions(src_root):

    hits = []
    for p in Path(src_root).rglob("*.py"):
        text = p.read_text(encoding="utf8", errors="ignore")
        for line in text.splitlines():
            s = line.strip()
            if s.startswith(("Gc_SI =", "GC_SI =", "Gc =", "GC =")):
                hits.append((str(p), s))
    return hits


class KernelLoader:


    def __init__(self, kernel_path):
        self.path = Path(kernel_path)
        self._mod = None

    def load(self):
        if self._mod is not None:
            return self._mod
        if not self.path.is_file():
            raise AssertionError("DEPENDENCY_MISSING:" + str(self.path))
        spec = _ilu.spec_from_file_location("n410_legacy_physics", self.path)
        mod = _ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not hasattr(mod, "displacement_matrices"):
            raise AssertionError("DEPENDENCY_INCOMPATIBLE:" + str(self.path))
        self._mod = mod
        return mod

    def assemble(self, points, triangles, damage, physics):
        fn = self.load().displacement_matrices
        return fn(points, triangles, damage,
                  lame_lambda=physics["lame_lambda"], lame_mu=physics["lame_mu"],
                  density=physics["density"], dt=physics["dt"],
                  residual_stiffness=physics["residual_stiffness"])
