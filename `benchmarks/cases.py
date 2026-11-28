from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "work/kw_sent_pinn/inputs"

CASES = {
    "sent": {


        "E_pa": 32_000.0e6, "nu": 0.2, "gc_n_m": 0.003e3, "ell_m": 0.5e-3,

        "density_kg_m3": 2.45e-9 * 1e12, "dt_s": 1.635282423944348e-08,
        "ramp_s": 20e-6, "amplitude_m": 0.002e-3, "tip_m": (0.020, 0.020),
    },
    "kw": {


        "E_pa": 190_000.0e6, "nu": 0.3, "gc_n_m": 22.13e3, "ell_m": 0.195e-3,
        "density_kg_m3": 8.0e-9 * 1e12, "dt_s": 8.492898290124968e-09,
        "ramp_s": 1e-6, "velocity_m_s": 16.5, "tip_m": (0.050, 0.025),
    },
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def physics(case):
    q = CASES[case]
    E, nu = q["E_pa"], q["nu"]
    return {
        "lame_lambda": E * nu / ((1 + nu) * (1 - 2 * nu)),
        "lame_mu": E / (2 * (1 + nu)),
        "density": q["density_kg_m3"], "dt": q["dt_s"],
        "residual_stiffness": 1e-7, "gc": q["gc_n_m"], "ell": q["ell_m"],
    }


def neural_output_scale(case):

    q = CASES[case]
    return float(q["amplitude_m"] if case == "sent" else q["velocity_m_s"] * q["ramp_s"])


def load_case(case):
    q = CASES[case]
    path = INPUT / f"{case}_mesh.npz"
    with np.load(path, allow_pickle=False) as z:
        data = {key: z[key].copy() for key in z.files}
    data["points"] = data["points_mm"] * 1e-3
    return q, data


def load_factor(case, time_s):
    q = CASES[case]
    if case == "sent":
        s = float(np.clip(time_s / q["ramp_s"], 0.0, 1.0))
        return s * s * (3.0 - 2.0 * s)
    if time_s < q["ramp_s"]:
        return q["velocity_m_s"] * time_s * time_s / (2.0 * q["ramp_s"])
    return q["velocity_m_s"] * (time_s - q["ramp_s"] / 2.0)


def lifting(case, points, groups, time_s):
    result = np.zeros((len(points), 2), dtype=np.float64)
    if case == "sent":
        amp = CASES[case]["amplitude_m"] * load_factor(case, time_s)
        ymin, ymax = float(points[:, 1].min()), float(points[:, 1].max())
        result[:, 1] = amp * (2.0 * (points[:, 1] - ymin) / (ymax - ymin) - 1.0)
    else:


        xmin, xmax = float(points[:, 0].min()), float(points[:, 0].max())
        result[:, 0] = load_factor(case, time_s) * (xmax - points[:, 0]) / (xmax - xmin)
    return result


def fixed_dofs(case, groups):
    pairs = []
    if case == "sent":
        pairs += [(n, 0) for name in ("left", "right") for n in groups[name]]
        pairs += [(n, 1) for name in ("top", "bottom") for n in groups[name]]
    else:
        pairs += [(n, 0) for n in groups["left_impact"]]
        pairs += [(n, 1) for n in groups["bottom"]]
    return np.asarray(sorted({2 * int(node) + component for node, component in pairs}), dtype=np.int64)


def fixed_dofs_from_points(case, points, atol=1e-12):

    points = np.asarray(points)
    xmin, xmax = float(points[:, 0].min()), float(points[:, 0].max())
    ymin, ymax = float(points[:, 1].min()), float(points[:, 1].max())
    pairs = []
    if case == "sent":
        lr = np.flatnonzero(np.isclose(points[:, 0], xmin, atol=atol, rtol=0) |
                            np.isclose(points[:, 0], xmax, atol=atol, rtol=0))
        tb = np.flatnonzero(np.isclose(points[:, 1], ymin, atol=atol, rtol=0) |
                            np.isclose(points[:, 1], ymax, atol=atol, rtol=0))
        pairs += [(n, 0) for n in lr]
        pairs += [(n, 1) for n in tb]
    else:
        bottom = np.flatnonzero(np.isclose(points[:, 1], ymin, atol=atol, rtol=0))
        impact_end = CASES[case]["tip_m"][1] - 0.125e-3
        impact = np.flatnonzero(np.isclose(points[:, 0], xmin, atol=atol, rtol=0) &
                                (points[:, 1] <= impact_end + atol))
        pairs += [(n, 0) for n in impact]
        pairs += [(n, 1) for n in bottom]
    return np.asarray(sorted({2 * int(node) + component for node, component in pairs}), dtype=np.int64)


def groups_from_data(data):
    return {name[len("group_"):]: data[name].astype(np.int64) for name in data if name.startswith("group_")}


def geometry_tip_from_groups(case, data):

    groups = groups_from_data(data)
    points = data["points"]
    names = ("notch",) if case == "kw" else ("notch_upper", "notch_lower")
    nodes = np.unique(np.concatenate([groups[name] for name in names]))
    xmax = float(points[nodes, 0].max())
    end = nodes[np.isclose(points[nodes, 0], xmax, atol=1e-12, rtol=0)]
    return (xmax, float(0.5 * (points[end, 1].min() + points[end, 1].max())))


def validate_case_geometry(case, data, atol=1e-12):
    derived = geometry_tip_from_groups(case, data)
    configured = tuple(float(x) for x in CASES[case]["tip_m"])
    error = float(np.linalg.norm(np.asarray(derived) - configured))
    if error > atol:
        raise ValueError(f"{case.upper()}_TIP_GEOMETRY_MISMATCH:{configured}!={derived}")
    return {"case": case, "configured_tip_m": configured, "derived_tip_m": derived,
            "error_m": error, "tolerance_m": atol, "passed": True}


METHOD_DIFFERENCES = {
    "neural_method": "existing linear-degraded isotropic displacement operator, neural physical-energy training, final-feature Galerkin/Ritz, Houbolt-derived history, Hlag phase solve",
    "FEM_reference": "PhAST spectral tensile/compressive stress and energy split, velocity-Verlet/central-difference explicit dynamics, current-H and its registered damage timing",
    "interpretation": "same geometry/material numbers/loading case under different methods; comparison is whole-method error, not pure network error and not an identical-discretization claim",
    "reference_fields_in_training": False,
}
