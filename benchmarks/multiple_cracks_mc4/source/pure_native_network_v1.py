from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable
import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, in_features: int, out_features: int, hidden_layers: int = 3, width: int = 32, activation=nn.Tanh):
        super().__init__()
        layers = [nn.Linear(in_features, width), activation()]
        for _ in range(hidden_layers - 1):
            layers.extend((nn.Linear(width, width), activation()))
        layers.append(nn.Linear(width, out_features))
        self.layers = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)

class GalvisLocalizedWavefrontDisplacementMLP(nn.Module):


    def __init__(
        self,
        output_scale: float,
        longitudinal_scale: float,
        shear_scale: float,
        hidden_layers: int = 4,
        width: int = 96,
        local_width: int = 48,
        local_distance_cap: float = 8.0,
        right_localization_scale: float | None = None,
        right_localization_strength: float = 1.0,
        right_support_half_height: float = 0.005,
    ):
        nn.Module.__init__(self)
        self.output_scale = float(output_scale)
        self.longitudinal_scale = float(longitudinal_scale)
        self.shear_scale = float(shear_scale)
        self.local_distance_cap = float(local_distance_cap)
        self.right_localization_scale = (
            None
            if right_localization_scale is None
            else float(right_localization_scale)
        )
        self.right_localization_strength = float(right_localization_strength)
        self.right_support_half_height = float(right_support_half_height)
        self.bulk = MLP(2, 2, hidden_layers=hidden_layers, width=width, activation=nn.Tanh)
        self.top = MLP(
            5, 2, hidden_layers=hidden_layers, width=local_width, activation=nn.Tanh
        )
        self.bottom = MLP(
            5, 2, hidden_layers=hidden_layers, width=local_width, activation=nn.Tanh
        )

    def _local_coordinates(
        self, points: torch.Tensor, distance: torch.Tensor
    ) -> torch.Tensor:
        tangential = 2.0 * points[:, 0]
        if (
            self.right_localization_scale is not None
            and self.right_localization_scale > 0.0
        ):
            right_distance = (0.5 - points[:, 0]).clamp_min(0.0)
            tangential = tangential + self.right_localization_strength * torch.exp(
                -right_distance / self.right_localization_scale
            )
        return torch.stack(
            (
                tangential,
                (distance / self.longitudinal_scale).clamp_max(
                    self.local_distance_cap
                ),
                (distance / self.shear_scale).clamp_max(self.local_distance_cap),
                torch.exp(-distance / self.longitudinal_scale),
                torch.exp(-distance / self.shear_scale),
            ),
            dim=1,
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        top_distance = (0.2 - points[:, 1]).clamp_min(0.0)
        bottom_distance = (points[:, 1] + 0.2).clamp_min(0.0)
        bulk_raw = self.bulk(torch.stack((2.0 * points[:, 0], 5.0 * points[:, 1]), dim=1))
        top_raw = self.top(self._local_coordinates(points, top_distance))
        bottom_raw = self.bottom(self._local_coordinates(points, bottom_distance))
        overlap_scale = 4.0 * self.longitudinal_scale
        top_weight = torch.exp(-top_distance / overlap_scale)
        bottom_weight = torch.exp(-bottom_distance / overlap_scale)
        bulk_weight = (1.0 - top_weight) * (1.0 - bottom_weight)
        denominator = (bulk_weight + top_weight + bottom_weight).clamp_min(1.0e-12)
        raw = (
            bulk_weight[:, None] * bulk_raw
            + top_weight[:, None] * top_raw
            + bottom_weight[:, None] * bottom_raw
        ) / denominator[:, None]
        ux_factor = (0.2**2 - points[:, 1] ** 2) / 0.2**2
        uy_factor = (
            (0.5 - points[:, 0])
            + torch.relu(torch.abs(points[:, 1]) - self.right_support_half_height)
        )
        return torch.stack(
            (
                self.output_scale * ux_factor * raw[:, 0],
                self.output_scale * uy_factor * raw[:, 1],
            ),
            dim=1,
        )

@dataclass(frozen=True)
class RectangularSubdomain:
    index: int
    ix: int
    iy: int
    center_x: float
    center_y: float
    half_support_x: float
    half_support_y: float

def c1_compact_bump(distance_over_support: torch.Tensor) -> torch.Tensor:


    s = torch.clamp(distance_over_support, 0.0, 1.0)
    value = 1.0 - 3.0 * s**2 + 2.0 * s**3
    return torch.where(distance_over_support < 1.0, value, torch.zeros_like(value))

def rectangular_subdomains(
    *,
    x_bounds: tuple[float, float] = (-0.5, 0.5),
    y_bounds: tuple[float, float] = (-0.2, 0.2),
    grid: tuple[int, int] = (5, 3),
    overlap_fraction: float = 0.5,
) -> tuple[RectangularSubdomain, ...]:


    if not (x_bounds[0] < x_bounds[1] and y_bounds[0] < y_bounds[1]):
        raise ValueError("invalid domain bounds")
    if grid != (5, 3):
        raise ValueError("The network uses the fine decomposition to 5x3")
    if overlap_fraction != 0.5:
        raise ValueError("The network uses overlap to 0.5")
    cell_x = (x_bounds[1] - x_bounds[0]) / grid[0]
    cell_y = (y_bounds[1] - y_bounds[0]) / grid[1]
    half_x = 0.5 * cell_x * (1.0 + overlap_fraction)
    half_y = 0.5 * cell_y * (1.0 + overlap_fraction)
    result = []
    index = 0
    for ix in range(grid[0]):
        center_x = x_bounds[0] + (ix + 0.5) * cell_x
        for iy in range(grid[1]):
            center_y = y_bounds[0] + (iy + 0.5) * cell_y
            result.append(
                RectangularSubdomain(
                    index=index,
                    ix=ix,
                    iy=iy,
                    center_x=center_x,
                    center_y=center_y,
                    half_support_x=half_x,
                    half_support_y=half_y,
                )
            )
            index += 1
    return tuple(result)

class TwoLevelPoUDisplacement(nn.Module):


    def __init__(
        self,
        base_model: nn.Module,
        *,
        seed: int,
        x_bounds: tuple[float, float] = (-0.5, 0.5),
        y_bounds: tuple[float, float] = (-0.2, 0.2),
        grid: tuple[int, int] = (5, 3),
        overlap_fraction: float = 0.5,
        coarse_hidden_layers: int = 3,
        coarse_width: int = 48,
        local_hidden_layers: int = 3,
        local_width: int = 32,
    ) -> None:
        super().__init__()
        if (coarse_hidden_layers, coarse_width) != (3, 48):
            raise ValueError("The network uses the coarse network to 3x48")
        if (local_hidden_layers, local_width) != (3, 32):
            raise ValueError("The network uses local networks to 3x32")
        self.base_model = base_model
        self.seed = int(seed)
        self.x_bounds = tuple(float(v) for v in x_bounds)
        self.y_bounds = tuple(float(v) for v in y_bounds)
        self.subdomains = rectangular_subdomains(
            x_bounds=self.x_bounds,
            y_bounds=self.y_bounds,
            grid=grid,
            overlap_fraction=overlap_fraction,
        )
        self.output_scale = float(base_model.output_scale)
        self.right_support_half_height = float(base_model.right_support_half_height)

        devices = []
        try:
            first = next(base_model.parameters())
            if first.is_cuda:
                devices = [first.device]
        except StopIteration:
            pass
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(self.seed)
            if devices:
                torch.cuda.manual_seed_all(self.seed)
            self.coarse = MLP(2, 2, hidden_layers=3, width=48, activation=nn.Tanh)
            self.locals = nn.ModuleList(
                MLP(2, 2, hidden_layers=3, width=32, activation=nn.Tanh)
                for _ in self.subdomains
            )
        self._zero_outputs()
        self.activate_stage("coarse")

    def _zero_outputs(self) -> None:
        networks: Iterable[nn.Module] = (self.coarse, *self.locals)
        for network in networks:
            nn.init.zeros_(network.layers[-1].weight)
            nn.init.zeros_(network.layers[-1].bias)

    def normalized_global_coordinates(self, points: torch.Tensor) -> torch.Tensor:
        x = 2.0 * (points[:, 0] - self.x_bounds[0]) / (self.x_bounds[1] - self.x_bounds[0]) - 1.0
        y = 2.0 * (points[:, 1] - self.y_bounds[0]) / (self.y_bounds[1] - self.y_bounds[0]) - 1.0
        return torch.stack((x, y), dim=1)

    def raw_windows_and_local_coordinates(
        self, points: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw = []
        local = []
        for domain in self.subdomains:
            xi = (points[:, 0] - domain.center_x) / domain.half_support_x
            eta = (points[:, 1] - domain.center_y) / domain.half_support_y
            raw.append(c1_compact_bump(torch.abs(xi)) * c1_compact_bump(torch.abs(eta)))
            local.append(torch.stack((xi, eta), dim=1))
        return torch.stack(raw, dim=1), torch.stack(local, dim=1)

    def partition_weights(self, points: torch.Tensor) -> torch.Tensor:
        raw, _ = self.raw_windows_and_local_coordinates(points)
        denominator = torch.sum(raw, dim=1, keepdim=True)
        if bool(torch.any(denominator <= 0.0)):
            raise RuntimeError("PoU decomposition does not cover all supplied points")
        return raw / denominator

    def unscaled_correction(self, points: torch.Tensor) -> torch.Tensor:
        coarse = self.coarse(self.normalized_global_coordinates(points))
        weights = self.partition_weights(points)
        _, coordinates = self.raw_windows_and_local_coordinates(points)
        fine = torch.zeros_like(coarse)
        for index, network in enumerate(self.locals):
            fine = fine + weights[:, index : index + 1] * network(coordinates[:, index, :])
        return coarse + fine

    def correction(self, points: torch.Tensor) -> torch.Tensor:
        raw = self.unscaled_correction(points)
        ux_factor = (0.2**2 - points[:, 1] ** 2) / 0.2**2
        uy_factor = (
            (0.5 - points[:, 0])
            + torch.relu(torch.abs(points[:, 1]) - self.right_support_half_height)
        )
        return torch.stack(
            (
                self.output_scale * ux_factor * raw[:, 0],
                self.output_scale * uy_factor * raw[:, 1],
            ),
            dim=1,
        )

    def forward(self, points: torch.Tensor) -> torch.Tensor:
        return self.base_model(points) + self.correction(points)

    def activate_stage(self, stage: str) -> None:
        if stage not in {"coarse", "fine", "correction_joint", "full_joint"}:
            raise ValueError(f"unknown network stage: {stage}")
        base_trainable = stage == "full_joint"
        coarse_trainable = stage in {"coarse", "correction_joint", "full_joint"}
        fine_trainable = stage in {"fine", "correction_joint", "full_joint"}
        for parameter in self.base_model.parameters():
            parameter.requires_grad_(base_trainable)
        for parameter in self.coarse.parameters():
            parameter.requires_grad_(coarse_trainable)
        for network in self.locals:
            for parameter in network.parameters():
                parameter.requires_grad_(fine_trainable)

    def trainable_named_parameters(self):
        return ((name, parameter) for name, parameter in self.named_parameters() if parameter.requires_grad)

def _registered_networks(model: TwoLevelPoUDisplacement) -> tuple[tuple[str, nn.Module], ...]:
    base = model.base_model
    for name in ("bulk", "top", "bottom"):
        if not hasattr(base, name):
            raise TypeError("requires the frozen localized three-branch base model")
    return (
        ("base_model.bulk", base.bulk),
        ("base_model.top", base.top),
        ("base_model.bottom", base.bottom),
        ("coarse", model.coarse),
        *((f"locals.{index}", network) for index, network in enumerate(model.locals)),
    )

def _final_layer(prefix: str, network: nn.Module) -> tuple[str, nn.Linear]:
    if not hasattr(network, "layers") or not isinstance(network.layers, nn.Sequential):
        raise TypeError(f"registered G0 branch is not an MLP: {prefix}")
    indices = [index for index, layer in enumerate(network.layers) if isinstance(layer, nn.Linear)]
    if not indices:
        raise TypeError(f"registered G0 branch contains no affine layer: {prefix}")
    index = indices[-1]
    layer = network.layers[index]
    if layer.out_features != 2:
        raise ValueError(f"registered G0 output must have two components: {prefix}")
    return f"{prefix}.layers.{index}", layer

def registered_output_parameter_names(model: TwoLevelPoUDisplacement) -> tuple[str, ...]:
    names: list[str] = []
    for prefix, network in _registered_networks(model):
        layer_name, _ = _final_layer(prefix, network)
        names.extend((f"{layer_name}.weight", f"{layer_name}.bias"))
    existing = dict(model.named_parameters())
    missing = [name for name in names if name not in existing]
    if missing:
        raise ValueError(f"registered G0 output parameters are missing: {missing}")
    return tuple(names)

def build_registered_feature_matrix(
    model: TwoLevelPoUDisplacement,
    points: torch.Tensor,
) -> tuple[torch.Tensor, tuple[str, ...], tuple[tuple[int, int], ...]]:


    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points must have shape (n, 2)")
    base = model.base_model
    top_distance = (0.2 - points[:, 1]).clamp_min(0.0)
    bottom_distance = (points[:, 1] + 0.2).clamp_min(0.0)
    top_weight = torch.exp(-top_distance / (4.0 * float(base.longitudinal_scale)))
    bottom_weight = torch.exp(-bottom_distance / (4.0 * float(base.longitudinal_scale)))
    bulk_weight = (1.0 - top_weight) * (1.0 - bottom_weight)
    denominator = (bulk_weight + top_weight + bottom_weight).clamp_min(1.0e-12)
    base_inputs = (
        torch.stack((2.0 * points[:, 0], 5.0 * points[:, 1]), dim=1),
        base._local_coordinates(points, top_distance),
        base._local_coordinates(points, bottom_distance),
    )
    base_factors = (bulk_weight / denominator, top_weight / denominator, bottom_weight / denominator)
    weights = model.partition_weights(points)
    _, local_coordinates = model.raw_windows_and_local_coordinates(points)

    branches: list[tuple[str, nn.Module, torch.Tensor, torch.Tensor]] = []
    base_networks = (("base_model.bulk", base.bulk), ("base_model.top", base.top), ("base_model.bottom", base.bottom))
    for (prefix, network), branch_input, factor in zip(base_networks, base_inputs, base_factors):
        branches.append((prefix, network, branch_input, factor))
    branches.append(("coarse", model.coarse, model.normalized_global_coordinates(points), torch.ones_like(top_weight)))
    for index, network in enumerate(model.locals):
        branches.append((f"locals.{index}", network, local_coordinates[:, index, :], weights[:, index]))

    names = registered_output_parameter_names(model)
    parameters = dict(model.named_parameters())
    slices: list[tuple[int, int]] = []
    offset = 0
    for name in names:
        count = parameters[name].numel()
        slices.append((offset, offset + count))
        offset += count
    if offset != 1478:
        raise ValueError(f"coefficient dimension changed: {offset} != 1478")
    phi = torch.zeros((2 * points.shape[0], offset), dtype=points.dtype, device=points.device)
    ux_factor = float(model.output_scale) * (0.2**2 - points[:, 1] ** 2) / 0.2**2
    uy_factor = float(model.output_scale) * (
        (0.5 - points[:, 0]) + torch.relu(torch.abs(points[:, 1]) - float(model.right_support_half_height))
    )

    name_index = 0
    with torch.no_grad():
        for prefix, network, branch_input, factor in branches:
            _, final = _final_layer(prefix, network)
            hidden = network.layers[:-1](branch_input)
            if hidden.shape[1] != final.in_features:
                raise RuntimeError(f"hidden feature width mismatch for {prefix}")
            weight_first, weight_last = slices[name_index]
            bias_first, bias_last = slices[name_index + 1]
            width = final.in_features
            if weight_last - weight_first != 2 * width or bias_last - bias_first != 2:
                raise RuntimeError(f"registered output layout mismatch for {prefix}")
            scaled_x = (ux_factor * factor)[:, None] * hidden
            scaled_y = (uy_factor * factor)[:, None] * hidden
            phi[0::2, weight_first : weight_first + width] = scaled_x
            phi[1::2, weight_first + width : weight_last] = scaled_y
            phi[0::2, bias_first] = ux_factor * factor
            phi[1::2, bias_first + 1] = uy_factor * factor
            name_index += 2
    return phi, names, tuple(slices)

def build_fresh_native(*,seed=20260917,device="cpu",dt=.00125,lame_lambda=.39981990094552005,lame_mu=.60018009905448,density=.17236670817214872):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        base=GalvisLocalizedWavefrontDisplacementMLP(2e-5,dt*((lame_lambda+2*lame_mu)/(2*density))**.5,dt*(lame_mu/(2*density))**.5,4,96,48,8.)
        for module in base.modules():
            if isinstance(module,MLP):
                nn.init.zeros_(module.layers[-1].weight); nn.init.zeros_(module.layers[-1].bias)
        model=TwoLevelPoUDisplacement(base,seed=seed)
    model=model.to(device=device,dtype=torch.float64)
    model.activate_stage("full_joint")
    return model
