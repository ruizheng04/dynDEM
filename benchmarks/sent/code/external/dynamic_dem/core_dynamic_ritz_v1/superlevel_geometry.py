from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable, Sequence, Union

import torch


TensorLike = Union[torch.Tensor, Sequence[Sequence[float]]]


@dataclass(frozen=True)
class BatchedSuperlevelResult:


    polygons: tuple[torch.Tensor, ...]
    areas: torch.Tensor
    active_mask: torch.Tensor
    centroids: torch.Tensor
    threshold: float


def _as_vertices(vertices: TensorLike, *, minimum_count: int = 3) -> torch.Tensor:
    value = vertices if torch.is_tensor(vertices) else torch.as_tensor(vertices)
    if value.ndim != 2 or value.shape[-1] != 2 or value.shape[0] < minimum_count:
        raise ValueError(
            f"vertices must have shape (n, 2) with n >= {minimum_count}"
        )
    if not torch.is_floating_point(value):
        value = value.to(dtype=torch.float64)
    if not bool(torch.all(torch.isfinite(value))):
        raise ValueError("vertices must be finite")
    return value


def _as_values(values: torch.Tensor | Sequence[float], *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    value = values if torch.is_tensor(values) else torch.as_tensor(values)
    value = value.to(dtype=dtype, device=device)
    if value.ndim != 1:
        value = value.reshape(-1)
    if not bool(torch.all(torch.isfinite(value))):
        raise ValueError("nodal values must be finite")
    return value


def _append_unique(points: list[torch.Tensor], point: torch.Tensor, *, tolerance: float) -> None:
    if points and bool(torch.linalg.vector_norm(points[-1] - point) <= tolerance):
        return
    points.append(point)


def polygon_signed_area(polygon: TensorLike) -> torch.Tensor:


    vertices = _as_vertices(polygon)
    x = vertices[:, 0]
    y = vertices[:, 1]
    return 0.5 * torch.sum(x * torch.roll(y, shifts=-1) - y * torch.roll(x, shifts=-1))


def polygon_area(polygon: TensorLike) -> float:


    if (torch.as_tensor(polygon).ndim == 2) and torch.as_tensor(polygon).shape[0] < 3:
        return 0.0
    return float(torch.abs(polygon_signed_area(polygon)).detach().cpu())


def polygon_centroid(polygon: TensorLike) -> tuple[float, float] | None:


    vertices = _as_vertices(polygon)
    signed = polygon_signed_area(vertices)
    if float(torch.abs(signed).detach().cpu()) <= 1.0e-300:
        return None
    nxt = torch.roll(vertices, shifts=-1, dims=0)
    cross = vertices[:, 0] * nxt[:, 1] - nxt[:, 0] * vertices[:, 1]
    centroid = torch.sum((vertices + nxt) * cross[:, None], dim=0) / (6.0 * signed)
    return (float(centroid[0].detach().cpu()), float(centroid[1].detach().cpu()))


def clip_polygon_superlevel(
    vertices: TensorLike,
    nodal_values: torch.Tensor | Sequence[float],
    threshold: float,
    *,
    dedup_tolerance: float = 1.0e-14,
) -> torch.Tensor:


    points = _as_vertices(vertices)
    values = _as_values(nodal_values, dtype=points.dtype, device=points.device)
    if values.shape[0] != points.shape[0]:
        raise ValueError("nodal_values must contain one value per polygon vertex")
    q = float(threshold)
    if not math.isfinite(q):
        raise ValueError("threshold must be finite")

    clipped: list[torch.Tensor] = []
    for index in range(points.shape[0]):
        next_index = (index + 1) % points.shape[0]
        start = points[index]
        end = points[next_index]
        start_value = values[index]
        end_value = values[next_index]
        start_inside = bool(start_value >= q)
        end_inside = bool(end_value >= q)
        if start_inside and end_inside:
            _append_unique(clipped, end, tolerance=dedup_tolerance)
            continue
        if start_inside and not end_inside:
            denominator = end_value - start_value
            if bool(torch.abs(denominator) > 0.0):
                fraction = torch.clamp((torch.as_tensor(q, dtype=points.dtype, device=points.device) - start_value) / denominator, 0.0, 1.0)
                _append_unique(clipped, start + fraction * (end - start), tolerance=dedup_tolerance)
            continue
        if (not start_inside) and end_inside:
            denominator = end_value - start_value
            if bool(torch.abs(denominator) > 0.0):
                fraction = torch.clamp((torch.as_tensor(q, dtype=points.dtype, device=points.device) - start_value) / denominator, 0.0, 1.0)
                _append_unique(clipped, start + fraction * (end - start), tolerance=dedup_tolerance)
            _append_unique(clipped, end, tolerance=dedup_tolerance)

    if len(clipped) > 1 and bool(torch.linalg.vector_norm(clipped[0] - clipped[-1]) <= dedup_tolerance):
        clipped.pop()
    if len(clipped) < 3:
        return torch.empty((0, 2), dtype=points.dtype, device=points.device)
    return torch.stack(clipped, dim=0)


def clip_triangle_superlevel(
    vertices: TensorLike,
    nodal_values: torch.Tensor | Sequence[float],
    threshold: float,
    *,
    dedup_tolerance: float = 1.0e-14,
) -> torch.Tensor:


    points = _as_vertices(vertices)
    if points.shape[0] != 3:
        raise ValueError("triangle vertices must have shape (3, 2)")
    return clip_polygon_superlevel(
        points,
        nodal_values,
        threshold,
        dedup_tolerance=dedup_tolerance,
    )


def clipped_triangle_area(
    vertices: TensorLike,
    nodal_values: torch.Tensor | Sequence[float],
    threshold: float,
) -> float:


    polygon = clip_triangle_superlevel(vertices, nodal_values, threshold)
    return polygon_area(polygon) if polygon.numel() else 0.0


def clipped_triangle_centroid(
    vertices: TensorLike,
    nodal_values: torch.Tensor | Sequence[float],
    threshold: float,
) -> tuple[float, float] | None:


    polygon = clip_triangle_superlevel(vertices, nodal_values, threshold)
    return polygon_centroid(polygon) if polygon.numel() else None


def _vectorized_triangle_areas(
    points: torch.Tensor,
    triangles: torch.Tensor,
    damage: torch.Tensor,
    threshold: float,
    *,
    area_tolerance: float,
) -> tuple[torch.Tensor, torch.Tensor]:


    vertices = points[triangles]
    values = damage[triangles]
    q = torch.as_tensor(float(threshold), dtype=points.dtype, device=points.device)
    edge_a = vertices[:, 1] - vertices[:, 0]
    edge_b = vertices[:, 2] - vertices[:, 0]
    full_area = 0.5 * torch.abs(edge_a[:, 0] * edge_b[:, 1] - edge_a[:, 1] * edge_b[:, 0])
    inside = values >= q
    inside_count = torch.sum(inside, dim=1)
    areas = torch.zeros_like(full_area)
    areas = torch.where(inside_count == 3, full_area, areas)

    for pivot in range(3):
        other_a = (pivot + 1) % 3
        other_b = (pivot + 2) % 3

        one_mask = (inside_count == 1) & inside[:, pivot]
        high = values[:, pivot]
        low_a = values[:, other_a]
        low_b = values[:, other_b]
        one_scale_a = ((high - q) / (high - low_a)).clamp(0.0, 1.0)
        one_scale_b = ((high - q) / (high - low_b)).clamp(0.0, 1.0)
        one_area = full_area * one_scale_a * one_scale_b
        areas = torch.where(one_mask, one_area, areas)

        two_mask = (inside_count == 2) & (~inside[:, pivot])
        low = values[:, pivot]
        high_a = values[:, other_a]
        high_b = values[:, other_b]
        inactive_scale_a = ((q - low) / (high_a - low)).clamp(0.0, 1.0)
        inactive_scale_b = ((q - low) / (high_b - low)).clamp(0.0, 1.0)
        two_area = full_area * (1.0 - inactive_scale_a * inactive_scale_b)
        areas = torch.where(two_mask, two_area, areas)

    active = areas > float(area_tolerance)
    return areas, active


def clip_triangles_superlevel(
    points: torch.Tensor,
    triangles: torch.Tensor,
    damage: torch.Tensor,
    threshold: float,
    *,
    area_tolerance: float = 1.0e-300,
) -> BatchedSuperlevelResult:


    if points.ndim != 2 or points.shape[-1] != 2:
        raise ValueError("points must have shape (n, 2)")
    if triangles.ndim != 2 or triangles.shape[-1] != 3:
        raise ValueError("triangles must have shape (m, 3)")
    if damage.ndim != 1 or damage.shape[0] != points.shape[0]:
        raise ValueError("damage must contain one value per point")
    if triangles.numel() and (int(torch.min(triangles)) < 0 or int(torch.max(triangles)) >= points.shape[0]):
        raise ValueError("triangle node index is outside points")

    area_tensor, active_tensor = _vectorized_triangle_areas(
        points,
        triangles,
        damage,
        threshold,
        area_tolerance=area_tolerance,
    )
    polygons: list[torch.Tensor] = []
    centroids: list[tuple[float, float]] = []
    active_indices = set(torch.nonzero(active_tensor, as_tuple=False).flatten().detach().cpu().tolist())
    for index, triangle in enumerate(triangles):
        if index in active_indices:
            polygon = clip_triangle_superlevel(points[triangle], damage[triangle], threshold)
            centroid = polygon_centroid(polygon)
        else:
            polygon = torch.empty((0, 2), dtype=points.dtype, device=points.device)
            centroid = None
        polygons.append(polygon)
        centroids.append(centroid or (0.0, 0.0))
    centroid_tensor = torch.as_tensor(centroids, dtype=points.dtype, device=points.device)
    return BatchedSuperlevelResult(
        polygons=tuple(polygons),
        areas=area_tensor,
        active_mask=active_tensor,
        centroids=centroid_tensor,
        threshold=float(threshold),
    )


def active_interval_on_edge(
    edge_points: TensorLike,
    edge_values: torch.Tensor | Sequence[float],
    threshold: float,
) -> tuple[float, float] | None:


    points = _as_vertices(edge_points, minimum_count=2)
    if points.shape[0] != 2:
        raise ValueError("edge_points must have shape (2, 2)")
    values = _as_values(edge_values, dtype=points.dtype, device=points.device)
    if values.shape[0] != 2:
        raise ValueError("edge_values must contain two values")
    q = float(threshold)
    f0 = float(values[0].detach().cpu()) - q
    f1 = float(values[1].detach().cpu()) - q
    inside0 = f0 >= 0.0
    inside1 = f1 >= 0.0
    if inside0 and inside1:
        return (0.0, 1.0)
    if not inside0 and not inside1:
        return None
    fraction = -f0 / (f1 - f0)
    fraction = min(max(fraction, 0.0), 1.0)
    return (0.0, fraction) if inside0 else (fraction, 1.0)


def shared_edge_active_interval(
    points: torch.Tensor,
    edge_nodes: Sequence[int],
    damage: torch.Tensor,
    threshold: float,
) -> tuple[float, float, float] | None:


    if len(edge_nodes) != 2:
        raise ValueError("edge_nodes must contain two node indices")
    node_tensor = torch.as_tensor(edge_nodes, dtype=torch.long, device=points.device)
    interval = active_interval_on_edge(points[node_tensor], damage[node_tensor], threshold)
    if interval is None:
        return None
    edge_length = float(torch.linalg.vector_norm(points[node_tensor[1]] - points[node_tensor[0]]).detach().cpu())
    return interval[0], interval[1], (interval[1] - interval[0]) * edge_length


def positive_length_shared_edge_neighbors(
    points: torch.Tensor,
    triangles: torch.Tensor,
    damage: torch.Tensor,
    threshold: float,
    *,
    length_tolerance: float = 1.0e-14,
) -> tuple[tuple[int, ...], ...]:


    if triangles.ndim != 2 or triangles.shape[-1] != 3:
        raise ValueError("triangles must have shape (m, 3)")
    edge_map: dict[tuple[int, int], list[int]] = {}
    triangle_nodes = triangles.detach().cpu().tolist()
    for element_index, triangle in enumerate(triangle_nodes):
        for first, second in ((triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[2], triangle[0])):
            edge_map.setdefault(tuple(sorted((int(first), int(second)))), []).append(element_index)
    neighbors = [set() for _ in triangle_nodes]
    for edge, owners in edge_map.items():
        if len(owners) != 2:
            continue
        interval = shared_edge_active_interval(points, edge, damage, threshold)
        if interval is None or interval[2] <= float(length_tolerance):
            continue
        first, second = owners
        neighbors[first].add(second)
        neighbors[second].add(first)
    return tuple(tuple(sorted(row)) for row in neighbors)


def _point_in_polygon(point: torch.Tensor, polygon: torch.Tensor, *, tolerance: float) -> bool:


    x, y = float(point[0]), float(point[1])
    inside = False
    for index in range(polygon.shape[0]):
        a = polygon[index]
        b = polygon[(index + 1) % polygon.shape[0]]
        ax, ay = float(a[0]), float(a[1])
        bx, by = float(b[0]), float(b[1])
        cross = (bx - ax) * (y - ay) - (by - ay) * (x - ax)
        if abs(cross) <= tolerance and min(ax, bx) - tolerance <= x <= max(ax, bx) + tolerance and min(ay, by) - tolerance <= y <= max(ay, by) + tolerance:
            return True
        if (ay > y) != (by > y):
            crossing_x = ax + (y - ay) * (bx - ax) / (by - ay)
            if x < crossing_x:
                inside = not inside
    return inside


def _point_segment_distance(point: torch.Tensor, start: torch.Tensor, end: torch.Tensor) -> float:
    segment = end - start
    denominator = float(torch.dot(segment, segment).detach().cpu())
    if denominator <= 0.0:
        return float(torch.linalg.vector_norm(point - start).detach().cpu())
    fraction = float(torch.dot(point - start, segment).detach().cpu()) / denominator
    fraction = min(max(fraction, 0.0), 1.0)
    projection = start + fraction * segment
    return float(torch.linalg.vector_norm(point - projection).detach().cpu())


def clipped_polygon_intersects_disk(
    polygon: TensorLike,
    *,
    tip: Sequence[float] = (0.0, 0.0),
    radius: float,
    tolerance: float = 1.0e-14,
) -> bool:


    if radius <= 0.0 or not math.isfinite(float(radius)):
        raise ValueError("radius must be a positive finite value")
    vertices = _as_vertices(polygon)
    if vertices.shape[0] < 3 or polygon_area(vertices) <= tolerance * tolerance:
        return False
    center = torch.as_tensor(tip, dtype=vertices.dtype, device=vertices.device)
    if center.shape != (2,):
        raise ValueError("tip must contain exactly two coordinates")
    strict_radius = float(radius) - float(tolerance)
    if strict_radius <= 0.0:
        strict_radius = float(radius)
    if _point_in_polygon(center, vertices, tolerance=tolerance):
        return True
    for index in range(vertices.shape[0]):
        start = vertices[index]
        end = vertices[(index + 1) % vertices.shape[0]]
        if _point_segment_distance(center, start, end) < strict_radius:
            return True
    return False


def clipped_triangle_tip_intersects(
    vertices: TensorLike,
    nodal_values: torch.Tensor | Sequence[float],
    threshold: float,
    *,
    tip: Sequence[float] = (0.0, 0.0),
    radius: float,
    tolerance: float = 1.0e-14,
) -> bool:


    polygon = clip_triangle_superlevel(vertices, nodal_values, threshold)
    if polygon.numel() == 0:
        return False
    return clipped_polygon_intersects_disk(
        polygon, tip=tip, radius=radius, tolerance=tolerance
    )


__all__ = [
    "BatchedSuperlevelResult",
    "polygon_signed_area",
    "polygon_area",
    "polygon_centroid",
    "clip_polygon_superlevel",
    "clip_triangle_superlevel",
    "clipped_triangle_area",
    "clipped_triangle_centroid",
    "clip_triangles_superlevel",
    "active_interval_on_edge",
    "shared_edge_active_interval",
    "positive_length_shared_edge_neighbors",
    "clipped_polygon_intersects_disk",
    "clipped_triangle_tip_intersects",
]
