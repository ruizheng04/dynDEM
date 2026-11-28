"""Plane-strain spectral driving energy used in the supplied KW implementation."""
from __future__ import annotations
import numpy as np

def _as_strain(strain: np.ndarray) -> np.ndarray:
    value = np.asarray(strain)
    if value.shape[-2:] != (2, 2):
        raise ValueError("strain must have trailing shape (2,2)")
    if not np.issubdtype(value.dtype, np.floating):
        value = value.astype(np.float64)
    if not np.all(np.isfinite(value)):
        raise ValueError("nonfinite strain")
    return 0.5 * (value + np.swapaxes(value, -1, -2))


def spectral_from_strain(strain: np.ndarray, lame_lambda: float, lame_mu: float) -> np.ndarray:
    """Unsmoothed plane-strain spectral positive energy with epsilon_zz=0."""
    eps = _as_strain(strain)
    principal_2d = np.linalg.eigvalsh(eps)
    positive = np.maximum(principal_2d, 0.0)
    trace = np.trace(eps, axis1=-2, axis2=-1)
    result = (0.5 * lame_lambda * np.maximum(trace, 0.0) ** 2
              + lame_mu * np.sum(positive ** 2, axis=-1))
    return np.asarray(result)


def p1_element_strain(points: np.ndarray, triangles: np.ndarray, displacement: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    displacement = np.asarray(displacement)
    if displacement.shape != (len(points), 2):
        raise ValueError("displacement shape mismatch")
    vertices = points[triangles]
    edge1, edge2 = vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0]
    det = edge1[:, 0] * edge2[:, 1] - edge1[:, 1] * edge2[:, 0]
    if np.any(det == 0.0):
        raise ValueError("degenerate mesh")
    du1 = displacement[triangles[:, 1]] - displacement[triangles[:, 0]]
    du2 = displacement[triangles[:, 2]] - displacement[triangles[:, 0]]
    dx = (du1 * edge2[:, 1, None] - du2 * edge1[:, 1, None]) / det[:, None]
    dy = (-du1 * edge2[:, 0, None] + du2 * edge1[:, 0, None]) / det[:, None]
    strain = np.empty((len(triangles), 2, 2), dtype=np.result_type(displacement, np.float64))
    strain[:, 0, 0] = dx[:, 0]
    strain[:, 1, 1] = dy[:, 1]
    strain[:, 0, 1] = strain[:, 1, 0] = 0.5 * (dy[:, 0] + dx[:, 1])
    return strain


def spectral_driver(points, triangles, displacement, lame_lambda, lame_mu):
    return spectral_from_strain(p1_element_strain(points, triangles, displacement), lame_lambda, lame_mu)

