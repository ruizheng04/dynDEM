from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Iterable, Mapping, Sequence

import torch

from .superlevel_geometry import (
    BatchedSuperlevelResult,
    clip_triangles_superlevel,
    clipped_polygon_intersects_disk,
    positive_length_shared_edge_neighbors,
)


TIP_ATTACHED = "TIP_ATTACHED"
INITIAL_CRACK_PROCESS = "INITIAL_CRACK_PROCESS"
EXTERNAL_BOUNDARY_BAND = "EXTERNAL_BOUNDARY_BAND"
INTERIOR_DETACHED = "INTERIOR_DETACHED"

TAXONOMY_PRIORITY = (
    TIP_ATTACHED,
    INITIAL_CRACK_PROCESS,
    EXTERNAL_BOUNDARY_BAND,
    INTERIOR_DETACHED,
)

EVENT_CLASS_BY_TAXONOMY = {
    TIP_ATTACHED: "TIP_ATTACHED_INITIATION_CANDIDATE",
    INITIAL_CRACK_PROCESS: "INITIAL_CRACK_PROCESS_ACTIVITY",
    EXTERNAL_BOUNDARY_BAND: "EXTERNAL_BOUNDARY_LOCALIZATION_CANDIDATE",
    INTERIOR_DETACHED: "INTERIOR_DETACHED_LOCALIZATION_CANDIDATE",
}


@dataclass(frozen=True)
class TaxonomyComponent:


    component_id: int
    element_indices: tuple[int, ...]
    active_area: float
    centroid: tuple[float, float]
    taxonomy: str
    significant: bool = True
    polygons: tuple[torch.Tensor, ...] = ()

    @property
    def event_class(self) -> str:
        return EVENT_CLASS_BY_TAXONOMY[self.taxonomy]

    @property
    def tip_attached(self) -> bool:
        return self.taxonomy == TIP_ATTACHED

    @property
    def centroid_x(self) -> float:
        return self.centroid[0]

    @property
    def centroid_y(self) -> float:
        return self.centroid[1]


def _as_polygon(polygon: torch.Tensor | Sequence[Sequence[float]]) -> torch.Tensor:
    value = polygon if torch.is_tensor(polygon) else torch.as_tensor(polygon)
    if value.ndim != 2 or value.shape[-1] != 2 or value.shape[0] < 3:
        raise ValueError("polygon must have shape (n, 2) with n >= 3")
    if not torch.is_floating_point(value):
        value = value.to(dtype=torch.float64)
    if not bool(torch.all(torch.isfinite(value))):
        raise ValueError("polygon coordinates must be finite")
    return value


def _definition_value(definitions: Mapping[str, Any], *names: str, default: Any = None) -> Any:
    for name in names:
        if name in definitions:
            return definitions[name]
    if default is not None:
        return default
    raise KeyError(f"missing taxonomy definition; expected one of {names}")


def _resolved_definitions(definitions: Mapping[str, Any]) -> dict[str, Any]:
    tip = tuple(float(x) for x in _definition_value(definitions, "tip", default=(0.0, 0.0)))
    if len(tip) != 2:
        raise ValueError("tip must contain exactly two coordinates")
    bounds = definitions.get("bounds")
    if bounds is None:
        raise ValueError("taxonomy definitions require domain bounds")
    required_bounds = ("x_min", "x_max", "y_min", "y_max")
    if any(name not in bounds for name in required_bounds):
        raise ValueError("taxonomy bounds require x_min/x_max/y_min/y_max")
    resolved = {
        "tip": tip,
        "tip_radius": float(_definition_value(definitions, "tip_radius", "tip_core_radius")),
        "initial_crack_distance": float(
            _definition_value(
                definitions,
                "initial_crack_distance",
                "initial_crack_process_distance",
            )
        ),
        "external_boundary_band": float(
            _definition_value(
                definitions,
                "external_boundary_band",
                "boundary_band_width",
                "external_boundary_band_width",
            )
        ),
        "bounds": {name: float(bounds[name]) for name in required_bounds},
    }
    if resolved["tip_radius"] <= 0.0:
        raise ValueError("tip_radius must be positive")
    if resolved["initial_crack_distance"] <= 0.0:
        raise ValueError("initial_crack_distance must be positive")
    if resolved["external_boundary_band"] <= 0.0:
        raise ValueError("external_boundary_band must be positive")
    if resolved["bounds"]["x_min"] >= resolved["bounds"]["x_max"] or resolved["bounds"]["y_min"] >= resolved["bounds"]["y_max"]:
        raise ValueError("taxonomy bounds must have positive width and height")
    return resolved


def _point_segment_distance(point: torch.Tensor, start: torch.Tensor, end: torch.Tensor) -> float:
    segment = end - start
    denominator = float(torch.dot(segment, segment).detach().cpu())
    if denominator <= 0.0:
        return float(torch.linalg.vector_norm(point - start).detach().cpu())
    fraction = float(torch.dot(point - start, segment).detach().cpu()) / denominator
    fraction = min(max(fraction, 0.0), 1.0)
    projection = start + fraction * segment
    return float(torch.linalg.vector_norm(point - projection).detach().cpu())


def _distance_to_initial_crack(point: torch.Tensor, *, tip: tuple[float, float], x_min: float) -> float:
    x = float(point[0])
    y = float(point[1])
    if x <= tip[0]:
        return abs(y - tip[1])
    return math.hypot(x - tip[0], y - tip[1])


def polygon_min_distance_to_initial_crack(
    polygon: torch.Tensor | Sequence[Sequence[float]],
    *,
    tip: Sequence[float] = (0.0, 0.0),
    x_min: float = -math.inf,
) -> float:


    vertices = _as_polygon(polygon)
    tip_tuple = (float(tip[0]), float(tip[1]))
    minimum = min(
        _distance_to_initial_crack(vertex, tip=tip_tuple, x_min=float(x_min))
        for vertex in vertices
    )
    tip_tensor = torch.as_tensor(tip_tuple, dtype=vertices.dtype, device=vertices.device)
    for index in range(vertices.shape[0]):
        start = vertices[index]
        end = vertices[(index + 1) % vertices.shape[0]]


        y0 = float(start[1]) - tip_tuple[1]
        y1 = float(end[1]) - tip_tuple[1]
        if y0 == 0.0:
            x_cross = float(start[0])
        elif y1 == 0.0:
            x_cross = float(end[0])
        elif y0 * y1 < 0.0:
            fraction = -y0 / (y1 - y0)
            x_cross = float(start[0] + fraction * (end[0] - start[0]))
        else:
            x_cross = None
        if x_cross is not None and float(x_min) <= x_cross <= tip_tuple[0]:
            minimum = 0.0
        minimum = min(minimum, _point_segment_distance(tip_tensor, start, end))
    return float(minimum)


def polygon_min_distance_to_external_boundary(
    polygon: torch.Tensor | Sequence[Sequence[float]],
    bounds: Mapping[str, float],
) -> float:


    vertices = _as_polygon(polygon)
    x_min, x_max = float(bounds["x_min"]), float(bounds["x_max"])
    y_min, y_max = float(bounds["y_min"]), float(bounds["y_max"])
    distances = []
    for point in vertices:
        x, y = float(point[0]), float(point[1])
        distances.append(min(abs(x - x_min), abs(x_max - x), abs(y - y_min), abs(y_max - y)))
    return float(min(distances))


def classify_polygon(
    polygon: torch.Tensor | Sequence[Sequence[float]],
    definitions: Mapping[str, Any],
) -> str:


    vertices = _as_polygon(polygon)
    resolved = _resolved_definitions(definitions)
    if clipped_polygon_intersects_disk(
        vertices,
        tip=resolved["tip"],
        radius=resolved["tip_radius"],
    ):
        return TIP_ATTACHED
    crack_distance = polygon_min_distance_to_initial_crack(
        vertices,
        tip=resolved["tip"],
        x_min=resolved["bounds"]["x_min"],
    )
    if crack_distance <= resolved["initial_crack_distance"]:
        return INITIAL_CRACK_PROCESS
    boundary_distance = polygon_min_distance_to_external_boundary(
        vertices, resolved["bounds"]
    )
    if boundary_distance <= resolved["external_boundary_band"]:
        return EXTERNAL_BOUNDARY_BAND
    return INTERIOR_DETACHED


def event_class_for_taxonomy(taxonomy: str) -> str:
    try:
        return EVENT_CLASS_BY_TAXONOMY[str(taxonomy)]
    except KeyError as exc:
        raise ValueError(f"unknown component taxonomy: {taxonomy!r}") from exc


def taxonomy_components_match(
    previous: TaxonomyComponent,
    current: TaxonomyComponent,
    *,
    length_scale: float,
    jaccard_min: float = 0.10,
    centroid_distance_max_factor: float = 2.0,
) -> bool:


    if previous.taxonomy != current.taxonomy:
        return False
    if length_scale <= 0.0:
        raise ValueError("length_scale must be positive")
    if not (0.0 <= jaccard_min <= 1.0):
        raise ValueError("jaccard_min must lie in [0, 1]")
    old = set(previous.element_indices)
    new = set(current.element_indices)
    union = old | new
    jaccard = len(old & new) / max(len(union), 1)
    dx = current.centroid_x - previous.centroid_x
    dy = current.centroid_y - previous.centroid_y
    distance = math.hypot(dx, dy)
    return jaccard >= jaccard_min or distance <= centroid_distance_max_factor * length_scale


def _connected_components(active_mask: torch.Tensor, neighbors: tuple[tuple[int, ...], ...]) -> tuple[tuple[int, ...], ...]:
    active = {
        int(index)
        for index in torch.nonzero(active_mask, as_tuple=False).flatten().detach().cpu().tolist()
    }
    components: list[tuple[int, ...]] = []
    while active:
        seed = min(active)
        active.remove(seed)
        stack = [seed]
        component: list[int] = []
        while stack:
            current = stack.pop()
            component.append(current)
            for candidate in neighbors[current]:
                if candidate in active:
                    active.remove(candidate)
                    stack.append(candidate)
        components.append(tuple(sorted(component)))
    return tuple(components)


def _priority_taxonomy(labels: Iterable[str]) -> str:
    labels_set = set(labels)
    for name in TAXONOMY_PRIORITY:
        if name in labels_set:
            return name
    return INTERIOR_DETACHED


def _area_weighted_centroid(
    polygons: Sequence[torch.Tensor], areas: Sequence[float], fallback: torch.Tensor
) -> tuple[float, float]:
    total = sum(float(area) for area in areas)
    if total <= 0.0:
        value = torch.mean(fallback, dim=0)
        return float(value[0]), float(value[1])
    weighted = torch.zeros(2, dtype=fallback.dtype, device=fallback.device)
    for polygon, area in zip(polygons, areas):
        if polygon.numel() == 0:
            continue
        vertices = polygon
        nxt = torch.roll(vertices, shifts=-1, dims=0)
        cross = vertices[:, 0] * nxt[:, 1] - nxt[:, 0] * vertices[:, 1]
        signed = torch.sum(cross) * 0.5
        if bool(torch.abs(signed) <= 1.0e-300):
            center = torch.mean(vertices, dim=0)
        else:
            center = torch.sum((vertices + nxt) * cross[:, None], dim=0) / (6.0 * signed)
        weighted = weighted + float(area) * center
    centroid = weighted / total
    return float(centroid[0]), float(centroid[1])


def build_taxonomy_components(
    points: torch.Tensor,
    triangles: torch.Tensor,
    damage: torch.Tensor,
    threshold: float,
    *,
    definitions: Mapping[str, Any],
    minimum_elements: int = 1,
    minimum_area: float = 0.0,
    neighbors: tuple[tuple[int, ...], ...] | None = None,
    geometry: BatchedSuperlevelResult | None = None,
) -> tuple[TaxonomyComponent, ...]:


    if minimum_elements <= 0:
        raise ValueError("minimum_elements must be positive")
    if minimum_area < 0.0:
        raise ValueError("minimum_area must be non-negative")
    if geometry is None:
        geometry = clip_triangles_superlevel(points, triangles, damage, threshold)
    if neighbors is None:
        neighbors = positive_length_shared_edge_neighbors(
            points, triangles, damage, threshold
        )
    components = _connected_components(geometry.active_mask, neighbors)
    result: list[TaxonomyComponent] = []
    for component_id, indices in enumerate(components):
        polygons = tuple(geometry.polygons[index] for index in indices)
        areas = tuple(float(geometry.areas[index].detach().cpu()) for index in indices)
        active_area = float(sum(areas))
        labels = [classify_polygon(polygon, definitions) for polygon in polygons if polygon.numel()]
        fallback = points[triangles[torch.as_tensor(indices, dtype=torch.long, device=triangles.device)]]
        centroid = _area_weighted_centroid(polygons, areas, fallback.reshape(-1, 2))
        result.append(
            TaxonomyComponent(
                component_id=component_id,
                element_indices=indices,
                active_area=active_area,
                centroid=centroid,
                taxonomy=_priority_taxonomy(labels),
                significant=len(indices) >= minimum_elements and active_area >= minimum_area,
                polygons=polygons,
            )
        )
    return tuple(result)


def component_payload(components: Iterable[TaxonomyComponent]) -> list[dict[str, Any]]:


    return [
        {
            "component_id": component.component_id,
            "element_indices": list(component.element_indices),
            "element_count": len(component.element_indices),
            "active_area": component.active_area,
            "centroid": [component.centroid_x, component.centroid_y],
            "taxonomy": component.taxonomy,
            "event_class": component.event_class,
            "tip_attached": component.tip_attached,
            "significant": component.significant,
        }
        for component in components
    ]


def event_state_from_taxonomy_components(
    *,
    previous_components: Iterable[TaxonomyComponent],
    current_components: Iterable[TaxonomyComponent],
    length_scale: float,
    jaccard_min: float = 0.10,
    centroid_distance_max_factor: float = 2.0,
) -> dict[str, Any]:


    previous = [component for component in previous_components if component.significant]
    current = [component for component in current_components if component.significant]
    records: list[dict[str, Any]] = []
    persistent_by_class: dict[str, bool] = {name: False for name in TAXONOMY_PRIORITY}
    for component in current:
        matched = any(
            taxonomy_components_match(
                old,
                component,
                length_scale=length_scale,
                jaccard_min=jaccard_min,
                centroid_distance_max_factor=centroid_distance_max_factor,
            )
            for old in previous
        )
        persistent_by_class[component.taxonomy] = persistent_by_class[component.taxonomy] or matched
        records.append(
            {
                "component_id": component.component_id,
                "taxonomy": component.taxonomy,
                "event_class": component.event_class,
                "persistent": bool(matched),
                "active_area": component.active_area,
                "centroid": [component.centroid_x, component.centroid_y],
            }
        )
    observed = {component.taxonomy for component in current}
    return {
        "component_event_is_hard_failure": False,
        "component_events": records,
        "event_classes_observed": [event_class_for_taxonomy(name) for name in TAXONOMY_PRIORITY if name in observed],
        "taxonomy_observed": [name for name in TAXONOMY_PRIORITY if name in observed],
        "persistent_by_class": persistent_by_class,
        "tip_attached_initiation_candidate": TIP_ATTACHED in observed,
        "initial_crack_process_activity": INITIAL_CRACK_PROCESS in observed,
        "external_boundary_localization_candidate": EXTERNAL_BOUNDARY_BAND in observed,
        "interior_detached_localization_candidate": INTERIOR_DETACHED in observed,
    }


__all__ = [
    "TIP_ATTACHED",
    "INITIAL_CRACK_PROCESS",
    "EXTERNAL_BOUNDARY_BAND",
    "INTERIOR_DETACHED",
    "TAXONOMY_PRIORITY",
    "EVENT_CLASS_BY_TAXONOMY",
    "TaxonomyComponent",
    "classify_polygon",
    "polygon_min_distance_to_initial_crack",
    "polygon_min_distance_to_external_boundary",
    "event_class_for_taxonomy",
    "taxonomy_components_match",
    "build_taxonomy_components",
    "component_payload",
    "event_state_from_taxonomy_components",
]
