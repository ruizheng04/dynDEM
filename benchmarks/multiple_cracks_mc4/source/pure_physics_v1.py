from __future__ import annotations
import numpy as np
from scipy.sparse import coo_matrix,csr_matrix


def displacement_matrices(
    points: np.ndarray,
    triangles: np.ndarray,
    damage: np.ndarray,
    *,
    lame_lambda: float,
    lame_mu: float,
    density: float,
    dt: float,
    residual_stiffness: float,
) -> tuple[csr_matrix, csr_matrix, csr_matrix]:


    pts = np.asarray(points, dtype=float)
    tri = np.asarray(triangles, dtype=np.int64)
    d = np.asarray(damage, dtype=float)
    vertices = pts[tri]
    twice_area = (
        (vertices[:, 1, 0] - vertices[:, 0, 0])
        * (vertices[:, 2, 1] - vertices[:, 0, 1])
        - (vertices[:, 2, 0] - vertices[:, 0, 0])
        * (vertices[:, 1, 1] - vertices[:, 0, 1])
    )
    if np.any(np.abs(twice_area) <= np.finfo(float).eps):
        raise ValueError("degenerate common P1 triangle")
    area = 0.5 * np.abs(twice_area)
    grad_x = np.column_stack(
        (
            vertices[:, 1, 1] - vertices[:, 2, 1],
            vertices[:, 2, 1] - vertices[:, 0, 1],
            vertices[:, 0, 1] - vertices[:, 1, 1],
        )
    ) / twice_area[:, None]
    grad_y = np.column_stack(
        (
            vertices[:, 2, 0] - vertices[:, 1, 0],
            vertices[:, 0, 0] - vertices[:, 2, 0],
            vertices[:, 1, 0] - vertices[:, 0, 0],
        )
    ) / twice_area[:, None]
    bmat = np.zeros((len(tri), 3, 6), dtype=float)
    for local in range(3):
        bmat[:, 0, 2 * local] = grad_x[:, local]
        bmat[:, 1, 2 * local + 1] = grad_y[:, local]
        bmat[:, 2, 2 * local] = grad_y[:, local]
        bmat[:, 2, 2 * local + 1] = grad_x[:, local]
    constitutive = np.array(
        [
            [lame_lambda + 2.0 * lame_mu, lame_lambda, 0.0],
            [lame_lambda, lame_lambda + 2.0 * lame_mu, 0.0],
            [0.0, 0.0, lame_mu],
        ],
        dtype=float,
    )
    intact = 1.0 - d[tri]
    mean_intact_square = (
        np.sum(intact**2, axis=1)
        + intact[:, 0] * intact[:, 1]
        + intact[:, 1] * intact[:, 2]
        + intact[:, 2] * intact[:, 0]
    ) / 6.0
    integrated_degradation = area * (mean_intact_square + residual_stiffness)
    elastic_local = integrated_degradation[:, None, None] * np.einsum(
        "eia,ij,ejb->eab", bmat, constitutive, bmat, optimize=True
    )
    scalar_template = np.array(
        [[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]],
        dtype=float,
    )
    mass_local = np.zeros_like(elastic_local)
    scalar_mass = area[:, None, None] / 12.0 * scalar_template[None, :, :]
    for first in range(3):
        for second in range(3):
            mass_local[:, 2 * first, 2 * second] = scalar_mass[:, first, second]
            mass_local[:, 2 * first + 1, 2 * second + 1] = scalar_mass[:, first, second]
    dofs = np.stack((2 * tri, 2 * tri + 1), axis=-1).reshape(len(tri), 6)
    rows = np.repeat(dofs, 6, axis=1).reshape(-1)
    cols = np.tile(dofs, (1, 6)).reshape(-1)
    shape = (2 * len(pts), 2 * len(pts))
    elastic = coo_matrix((elastic_local.reshape(-1), (rows, cols)), shape=shape).tocsr()
    mass = coo_matrix((mass_local.reshape(-1), (rows, cols)), shape=shape).tocsr()
    hessian = elastic + (2.0 * density / dt**2) * mass
    return elastic, mass, hessian

def assemble_at2_phase_hessian(
    *,
    points: np.ndarray,
    triangles: np.ndarray,
    element_history: np.ndarray,
    gc: float,
    length_scale: float,
) -> csr_matrix:


    points = np.asarray(points, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    history = np.asarray(element_history, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points must have shape (N, 2)")
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("triangles must have shape (M, 3)")
    if history.shape != (triangles.shape[0],):
        raise ValueError("element_history must contain one value per triangle")
    gc = np.broadcast_to(np.asarray(gc,dtype=np.float64),history.shape)
    if not np.isfinite(gc).all() or np.any(gc <= 0.0) or length_scale <= 0.0 or np.any(history < 0.0):
        raise ValueError("invalid AT2 Hessian coefficients")
    vertices = points[triangles]
    twice_area = (
        (vertices[:, 1, 0] - vertices[:, 0, 0])
        * (vertices[:, 2, 1] - vertices[:, 0, 1])
        - (vertices[:, 2, 0] - vertices[:, 0, 0])
        * (vertices[:, 1, 1] - vertices[:, 0, 1])
    )
    areas = 0.5 * np.abs(twice_area)
    if np.any(areas <= 0.0):
        raise ValueError("triangles must have positive area")
    gradients = np.empty((triangles.shape[0], 3, 2), dtype=np.float64)
    gradients[:, 0, 0] = (vertices[:, 1, 1] - vertices[:, 2, 1]) / twice_area
    gradients[:, 0, 1] = (vertices[:, 2, 0] - vertices[:, 1, 0]) / twice_area
    gradients[:, 1, 0] = (vertices[:, 2, 1] - vertices[:, 0, 1]) / twice_area
    gradients[:, 1, 1] = (vertices[:, 0, 0] - vertices[:, 2, 0]) / twice_area
    gradients[:, 2, 0] = (vertices[:, 0, 1] - vertices[:, 1, 1]) / twice_area
    gradients[:, 2, 1] = (vertices[:, 1, 0] - vertices[:, 0, 0]) / twice_area
    stiffness = areas[:, None, None] * np.einsum(
        "eik,ejk->eij", gradients, gradients
    )
    mass_template = np.asarray(
        [[2.0, 1.0, 1.0], [1.0, 2.0, 1.0], [1.0, 1.0, 2.0]],
        dtype=np.float64,
    )
    mass = areas[:, None, None] / 12.0 * mass_template[None, :, :]
    local = (
        (gc * length_scale)[:, None, None] * stiffness
        + (gc / length_scale + 2.0 * history)[:, None, None] * mass
    )
    rows = np.repeat(triangles[:, :, None], 3, axis=2).reshape(-1)
    columns = np.repeat(triangles[:, None, :], 3, axis=1).reshape(-1)
    matrix = coo_matrix(
        (local.reshape(-1), (rows, columns)),
        shape=(points.shape[0], points.shape[0]),
    ).tocsr()
    matrix.sum_duplicates()
    return matrix

def assemble_at2_phase_linear_term(
    *, points: np.ndarray, triangles: np.ndarray, element_history: np.ndarray
) -> np.ndarray:


    points = np.asarray(points, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    history = np.asarray(element_history, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points must have shape (N, 2)")
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("triangles must have shape (M, 3)")
    if history.shape != (triangles.shape[0],):
        raise ValueError("element_history must contain one value per triangle")
    if np.any(history < 0.0) or not np.all(np.isfinite(history)):
        raise ValueError("element_history must be finite and non-negative")
    vertices = points[triangles]
    twice_area = (
        (vertices[:, 1, 0] - vertices[:, 0, 0])
        * (vertices[:, 2, 1] - vertices[:, 0, 1])
        - (vertices[:, 2, 0] - vertices[:, 0, 0])
        * (vertices[:, 1, 1] - vertices[:, 0, 1])
    )
    areas = 0.5 * np.abs(twice_area)
    if np.any(areas <= 0.0):
        raise ValueError("triangles must have positive area")
    rhs = np.zeros(points.shape[0], dtype=np.float64)
    local = np.repeat((2.0 * history * areas / 3.0)[:, None], 3, axis=1)
    np.add.at(rhs, triangles.reshape(-1), local.reshape(-1))
    return rhs
