from __future__ import annotations

import numpy as np

from work.kw_sent_pinn.cases import CASES, load_factor


def loading_coordinate(case: str, time_s: float) -> float:
    if case == "sent":
        return float(CASES[case]["amplitude_m"] * load_factor(case, time_s))
    if case == "kw":
        return float(load_factor(case, time_s))
    raise ValueError(f"UNKNOWN_CASE:{case}")


def boundary_shape(case: str, points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    result = np.zeros((len(points), 2), dtype=np.float64)
    if case == "sent":
        ymin, ymax = float(points[:, 1].min()), float(points[:, 1].max())
        result[:, 1] = 2.0 * (points[:, 1] - ymin) / (ymax - ymin) - 1.0
    elif case == "kw":
        xmin, xmax = float(points[:, 0].min()), float(points[:, 0].max())
        result[:, 0] = (xmax - points[:, 0]) / (xmax - xmin)
    else:
        raise ValueError(f"UNKNOWN_CASE:{case}")
    return result


def generalized_boundary_reaction(
    case: str, points: np.ndarray, fixed: np.ndarray, reaction: np.ndarray
) -> float:
    shape = boundary_shape(case, points).reshape(-1)
    fixed = np.asarray(fixed, dtype=np.int64)
    reaction = np.asarray(reaction, dtype=np.float64).reshape(-1)
    return float(reaction[fixed] @ shape[fixed])


def work_increment(
    *, parent_generalized_reaction: float, current_generalized_reaction: float,
    parent_loading_coordinate: float, current_loading_coordinate: float,
) -> float:
    values = np.asarray([
        parent_generalized_reaction, current_generalized_reaction,
        parent_loading_coordinate, current_loading_coordinate,
    ], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("NONFINITE_WORK_LEDGER_INPUT")
    return float(0.5 * (values[0] + values[1]) * (values[3] - values[2]))


def committed_ledger_fields(
    case: str, points: np.ndarray, fixed: np.ndarray, reaction: np.ndarray,
    time_s: float,
) -> dict[str, np.ndarray]:
    return {
        "boundary_generalized_reaction": np.asarray(
            generalized_boundary_reaction(case, points, fixed, reaction), dtype=np.float64
        ),
        "loading_coordinate": np.asarray(loading_coordinate(case, time_s), dtype=np.float64),
    }


def increment_from_committed_parent(
    case: str, parent: dict, *, current_points: np.ndarray,
    current_fixed: np.ndarray, current_reaction: np.ndarray, current_time_s: float,
) -> tuple[float, dict[str, np.ndarray]]:
    if "boundary_generalized_reaction" not in parent or "loading_coordinate" not in parent:
        raise ValueError("MISSING_COMMITTED_WORK_LEDGER_ENDPOINT")
    current = committed_ledger_fields(
        case, current_points, current_fixed, current_reaction, current_time_s
    )
    dW = work_increment(
        parent_generalized_reaction=float(parent["boundary_generalized_reaction"]),
        current_generalized_reaction=float(current["boundary_generalized_reaction"]),
        parent_loading_coordinate=float(parent["loading_coordinate"]),
        current_loading_coordinate=float(current["loading_coordinate"]),
    )
    return dW, current
