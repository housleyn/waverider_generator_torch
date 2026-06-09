"""Differentiable, fixed-topology waverider geometry for PyTorch optimization.

This module intentionally excludes CAD, STL, plotting, NumPy, and SciPy. It
returns structured surface coordinates plus panel centers and oriented area
vectors suitable for differentiable pressure-force integration.
"""

from __future__ import annotations

from typing import Callable, Dict, Optional, Tuple

import torch


Tensor = torch.Tensor


def as_tensor_like(value, ref: Tensor) -> Tensor:
    """Return ``value`` on the same device and with the same dtype as ``ref``."""
    if torch.is_tensor(value):
        return value.to(dtype=ref.dtype, device=ref.device)
    return torch.as_tensor(value, dtype=ref.dtype, device=ref.device)


def bezier_eval(control_points: Tensor, t: Tensor) -> Tensor:
    """Evaluate a Bezier curve.

    Parameters
    ----------
    control_points:
        Tensor with shape ``[degree + 1, dim]``.
    t:
        Scalar or tensor of curve parameters.
    """
    if control_points.ndim != 2 or control_points.shape[0] < 2:
        raise ValueError("control_points must have shape [degree + 1, dim]")
    t = as_tensor_like(t, control_points)
    points = control_points.expand(t.shape + control_points.shape)
    weight = t.unsqueeze(-1).unsqueeze(-1)
    for level in range(control_points.shape[0] - 1, 0, -1):
        points = (
            (1.0 - weight) * points[..., :level, :]
            + weight * points[..., 1 : level + 1, :]
        )
    return points[..., 0, :]


def bezier_first_derivative(control_points: Tensor, t: Tensor) -> Tensor:
    """Evaluate the first derivative of a Bezier curve."""
    degree = control_points.shape[0] - 1
    if control_points.ndim != 2 or degree < 1:
        raise ValueError("control_points must contain at least two points")
    derivative_points = degree * (control_points[1:] - control_points[:-1])
    if degree == 1:
        t = as_tensor_like(t, control_points)
        return derivative_points[0].expand(t.shape + derivative_points.shape[1:])
    return bezier_eval(derivative_points, t)


def bezier_second_derivative(control_points: Tensor, t: Tensor) -> Tensor:
    """Evaluate the second derivative of a Bezier curve."""
    degree = control_points.shape[0] - 1
    if control_points.ndim != 2 or degree < 2:
        raise ValueError("control_points must contain at least three points")
    derivative_points = degree * (degree - 1) * (
        control_points[2:] - 2.0 * control_points[1:-1] + control_points[:-2]
    )
    if degree == 2:
        t = as_tensor_like(t, control_points)
        return derivative_points[0].expand(t.shape + derivative_points.shape[1:])
    return bezier_eval(derivative_points, t)


def newton_solve_torch(
    residual_fn: Callable[[Tensor], Tensor],
    t0: Tensor,
    *,
    n_iter: int = 20,
    damping: float = 1.0,
    eps: float = 1e-12,
    clamp: Optional[Tuple[float, float]] = (0.0, 1.0),
) -> Tensor:
    """Solve a scalar residual with fixed differentiable Newton iterations.

    Clamping gives predictable behavior but yields zero gradients while an
    iterate is pinned to a bound. Optimization tests should avoid such cases.
    """
    if n_iter < 1:
        raise ValueError("n_iter must be positive")

    t = t0.clone()
    if not t.requires_grad:
        t.requires_grad_(True)
    eps_t = as_tensor_like(eps, t)

    for _ in range(n_iter):
        residual = residual_fn(t)
        derivative = torch.autograd.grad(
            residual,
            t,
            grad_outputs=torch.ones_like(residual),
            create_graph=True,
            retain_graph=True,
        )[0]
        derivative = torch.where(
            derivative.abs() < eps_t,
            torch.where(derivative < 0.0, -eps_t, eps_t),
            derivative,
        )
        t = t - damping * residual / derivative
        if clamp is not None:
            t = torch.clamp(t, clamp[0], clamp[1])
    return t


def rk4_integrate(
    rhs_fn: Callable[[Tensor, Tensor], Tensor],
    y0: Tensor,
    t_grid: Tensor,
) -> Tensor:
    """Integrate an ODE on a fixed grid using classical fourth-order RK."""
    if t_grid.ndim != 1 or t_grid.shape[0] < 2:
        raise ValueError("t_grid must be one-dimensional with at least two points")

    states = [y0]
    y = y0
    for i in range(t_grid.shape[0] - 1):
        t = t_grid[i]
        dt = t_grid[i + 1] - t
        k1 = rhs_fn(t, y)
        k2 = rhs_fn(t + 0.5 * dt, y + 0.5 * dt * k1)
        k3 = rhs_fn(t + 0.5 * dt, y + 0.5 * dt * k2)
        k4 = rhs_fn(t + dt, y + dt * k3)
        y = y + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        states.append(y)
    return torch.stack(states, dim=0)


def structured_surface_panels(surface_grid: Tensor) -> Tuple[Tensor, Tensor]:
    """Return quadrilateral centers and oriented area vectors.

    The grid axes are spanwise station then leading-edge-to-base streamline
    position. The resulting orientation follows ``span x streamwise``.
    """
    if surface_grid.ndim != 3 or surface_grid.shape[-1] != 3:
        raise ValueError("surface_grid must have shape [n_planes, n_points, 3]")
    if surface_grid.shape[0] < 2 or surface_grid.shape[1] < 2:
        raise ValueError("surface_grid must have at least two points per axis")

    p00 = surface_grid[:-1, :-1, :]
    p10 = surface_grid[1:, :-1, :]
    p01 = surface_grid[:-1, 1:, :]
    p11 = surface_grid[1:, 1:, :]

    centers = 0.25 * (p00 + p10 + p01 + p11)
    area_1 = 0.5 * torch.cross(p10 - p00, p01 - p00, dim=-1)
    area_2 = 0.5 * torch.cross(p11 - p10, p01 - p10, dim=-1)
    area_vectors = area_1 + area_2
    return centers.reshape(-1, 3), area_vectors.reshape(-1, 3)


def _safe_denominator(value: Tensor, eps: Tensor) -> Tensor:
    return torch.where(
        value.abs() < eps,
        torch.where(value < 0.0, -eps, eps),
        value,
    )


def _taylor_maccoll_rhs(gamma: Tensor) -> Callable[[Tensor, Tensor], Tensor]:
    def rhs(theta: Tensor, velocity: Tensor) -> Tensor:
        vr = velocity[..., 0]
        vt = velocity[..., 1]
        a = 0.5 * (gamma - 1.0) * (1.0 - vr.square() - vt.square())
        eps = torch.finfo(velocity.dtype).eps * 100.0
        denominator = _safe_denominator(a - vt.square(), as_tensor_like(eps, velocity))
        dvr = vt
        dvt = (
            vt * vr * vt
            - a * (2.0 * vr + vt / torch.tan(theta))
        ) / denominator
        return torch.stack((dvr, dvt), dim=-1)

    return rhs


def _cone_velocity_table(
    mach: Tensor,
    beta: Tensor,
    gamma: Tensor,
    *,
    n_samples: int = 160,
) -> Tuple[Tensor, Tensor]:
    """Build a differentiable fixed-grid Taylor-Maccoll velocity table."""
    deflection = torch.atan(
        2.0
        / torch.tan(beta)
        * (mach.square() * torch.sin(beta).square() - 1.0)
        / (mach.square() * (gamma + torch.cos(2.0 * beta)) + 2.0)
    )
    post_shock_mach = (
        torch.sqrt(
            (
                1.0
                + 0.5 * (gamma - 1.0) * mach.square() * torch.sin(beta).square()
            )
            / (
                gamma * mach.square() * torch.sin(beta).square()
                - 0.5 * (gamma - 1.0)
            )
        )
        / torch.sin(beta - deflection)
    )
    speed = 1.0 / torch.sqrt(
        2.0 / ((gamma - 1.0) * post_shock_mach.square()) + 1.0
    )
    initial = torch.stack(
        (
            speed * torch.cos(beta - deflection),
            -speed * torch.sin(beta - deflection),
        )
    )

    fraction = torch.linspace(0.0, 1.0, n_samples, dtype=beta.dtype, device=beta.device)
    theta_min = 0.03 * beta
    theta_grid = beta + fraction * (theta_min - beta)
    velocity = rk4_integrate(_taylor_maccoll_rhs(gamma), initial, theta_grid)
    return theta_grid, velocity


def _interpolate_cone_velocity(
    theta: Tensor,
    theta_grid: Tensor,
    velocity_table: Tensor,
) -> Tuple[Tensor, Tensor]:
    theta_ascending = torch.flip(theta_grid, dims=(0,))
    velocity_ascending = torch.flip(velocity_table, dims=(0,))
    query = torch.clamp(theta, theta_ascending[0], theta_ascending[-1])
    indices = torch.searchsorted(theta_ascending, query.contiguous())
    indices = torch.clamp(indices, 1, theta_ascending.shape[0] - 1)
    lower = indices - 1
    upper = indices
    theta_lower = theta_ascending[lower]
    theta_upper = theta_ascending[upper]
    weight = (query - theta_lower) / (theta_upper - theta_lower)
    velocity = (
        velocity_ascending[lower]
        + weight.unsqueeze(-1)
        * (velocity_ascending[upper] - velocity_ascending[lower])
    )
    return velocity[..., 0], velocity[..., 1]


def _exp_spacing(n: int, ref: Tensor, strength: float = 2.0) -> Tensor:
    u = torch.linspace(0.0, 1.0, n, dtype=ref.dtype, device=ref.device)
    k = as_tensor_like(strength, ref)
    return 1.0 - (torch.exp(k * (1.0 - u)) - 1.0) / (torch.exp(k) - 1.0)


def generate_waverider_surface_torch(
    x_design: Tensor,
    *,
    w,
    h,
    M_design,
    beta_deg,
    gamma=1.4,
    n_planes: int = 50,
    n_streamline_pts: int = 50,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
    return_debug: bool = False,
) -> Dict[str, Tensor]:
    """Generate a differentiable half-waverider surface with fixed topology.

    ``x_design`` contains ``[X1, X2, X3, X4]``. Valid designs follow the same
    parameter ranges as :class:`GeometricParameters`; tensor value validation
    is intentionally left to the optimizer to avoid graph-breaking scalar
    conversions. The returned combined panel arrays contain upper panels first
    and lower panels second. Lower area vectors are reversed so both sets point
    outward from the enclosed volume.

    Example
    -------
    >>> x = torch.tensor([0.2, 0.6, 0.2, 0.1], dtype=torch.float64,
    ...                  requires_grad=True)
    >>> geom = generate_waverider_surface_torch(
    ...     x, w=4.2, h=1.876, M_design=5.561, beta_deg=15.0,
    ...     n_planes=12, n_streamline_pts=16)
    >>> loss = geom["panel_centers"].square().mean()
    >>> loss.backward()
    """
    if not torch.is_tensor(x_design):
        raise TypeError("x_design must be a torch.Tensor")
    if x_design.shape != (4,):
        raise ValueError("x_design must have shape [4]")
    if not x_design.is_floating_point():
        raise TypeError("x_design must use a floating-point dtype")
    if n_planes < 3:
        raise ValueError("n_planes must be at least 3")
    if n_streamline_pts < 3:
        raise ValueError("n_streamline_pts must be at least 3")

    target_device = x_design.device if device is None else device
    target_dtype = x_design.dtype if dtype is None else dtype
    x = x_design.to(device=target_device, dtype=target_dtype)
    width = as_tensor_like(w, x)
    height = as_tensor_like(h, x)
    mach = as_tensor_like(M_design, x)
    beta = torch.deg2rad(as_tensor_like(beta_deg, x))
    gamma_t = as_tensor_like(gamma, x)
    eps = as_tensor_like(torch.finfo(x.dtype).eps * 1000.0, x)

    x1, x2, x3, x4 = x.unbind()
    length = height / torch.tan(beta)
    z_critical = width * x1

    shock_control_points = torch.stack(
        (
            torch.stack((length, -height, z_critical)),
            torch.stack((length, -height, z_critical + 0.25 * (width - z_critical))),
            torch.stack((length, -height, z_critical + 0.50 * (width - z_critical))),
            torch.stack((length, -height, z_critical + 0.75 * (width - z_critical))),
            torch.stack((length, -(1.0 - x2) * height, width)),
        )
    )
    upper_control_points = torch.stack(
        (
            torch.stack((length, as_tensor_like(0.0, x), as_tensor_like(0.0, x))),
            torch.stack((length, -(1.0 - x2) * x3 * height, width / 3.0)),
            torch.stack((length, -(1.0 - x2) * x4 * height, 2.0 * width / 3.0)),
            shock_control_points[-1],
        )
    )

    z_base = width * _exp_spacing(n_planes, x)
    flat_mask = z_base <= z_critical
    tip_mask = torch.arange(n_planes, device=x.device) == n_planes - 1

    shock_t = torch.clamp(
        (z_base - z_critical) / _safe_denominator(width - z_critical, eps),
        0.0,
        1.0,
    )
    shock_points = bezier_eval(shock_control_points, shock_t)
    shock_first = bezier_first_derivative(shock_control_points, shock_t)
    shock_second = bezier_second_derivative(shock_control_points, shock_t)

    upper_t_flat = torch.clamp(z_base / _safe_denominator(width, eps), 0.0, 1.0)
    upper_points_flat = bezier_eval(upper_control_points, upper_t_flat)

    dy_dt = shock_first[:, 1]
    dz_dt = shock_first[:, 2]
    line_slope = -dz_dt / _safe_denominator(dy_dt, eps)

    def intersection_residual(upper_t: Tensor) -> Tensor:
        upper_point = bezier_eval(upper_control_points, upper_t)
        line_y = shock_points[:, 1] + line_slope * (
            upper_point[:, 2] - shock_points[:, 2]
        )
        return upper_point[:, 1] - line_y

    upper_t_curved = newton_solve_torch(
        intersection_residual,
        upper_t_flat,
        n_iter=12,
        damping=0.7,
        eps=float(torch.finfo(x.dtype).eps * 1000.0),
    )
    upper_points_curved = bezier_eval(upper_control_points, upper_t_curved)
    upper_points = torch.where(
        flat_mask.unsqueeze(-1),
        upper_points_flat,
        upper_points_curved,
    )

    curvature_cross = (
        shock_first[:, 2] * shock_second[:, 1]
        - shock_first[:, 1] * shock_second[:, 2]
    ).abs()
    radius = (
        shock_first[:, 2].square() + shock_first[:, 1].square()
    ).pow(1.5) / _safe_denominator(curvature_cross, eps)
    alpha = torch.atan2(shock_first[:, 1], shock_first[:, 2])
    cone_z = shock_points[:, 2] - torch.sin(alpha) * radius
    cone_y = shock_points[:, 1] + torch.cos(alpha) * radius
    radial_distance = torch.sqrt(
        (shock_points[:, 1] - cone_y).square()
        + (shock_points[:, 2] - cone_z).square()
    )
    cone_x = length - radial_distance / torch.tan(beta)
    cone_points_curved = torch.stack((cone_x, cone_y, cone_z), dim=-1)

    cone_x_flat = length - (
        upper_points_flat[:, 1] + height
    ) / torch.tan(beta)
    cone_points_flat = torch.stack(
        (cone_x_flat, upper_points_flat[:, 1], z_base),
        dim=-1,
    )
    cone_points = torch.where(
        flat_mask.unsqueeze(-1),
        cone_points_flat,
        cone_points_curved,
    )

    le_fraction = (
        upper_points[:, 1] - shock_points[:, 1]
    ) / _safe_denominator(cone_points[:, 1] - shock_points[:, 1], eps)
    leading_edge_curved = shock_points + le_fraction.unsqueeze(-1) * (
        cone_points - shock_points
    )
    leading_edge = torch.where(
        flat_mask.unsqueeze(-1),
        cone_points_flat,
        leading_edge_curved,
    )

    stream_fraction = torch.linspace(
        0.0, 1.0, n_streamline_pts, dtype=x.dtype, device=x.device
    )
    upper_grid = leading_edge[:, None, :] + stream_fraction[None, :, None] * (
        torch.stack(
            (
                length.expand_as(z_base),
                leading_edge[:, 1],
                leading_edge[:, 2],
            ),
            dim=-1,
        )
        - leading_edge
    )[:, None, :]

    tan_theta = (
        2.0
        / torch.tan(beta)
        * (mach.square() * torch.sin(beta).square() - 1.0)
        / (mach.square() * (gamma_t + torch.cos(2.0 * beta)) + 2.0)
    )
    deflection = torch.atan(tan_theta)
    lower_y_flat = leading_edge[:, 1] - torch.tan(deflection) * (
        length - leading_edge[:, 0]
    )
    lower_end_flat = torch.stack(
        (length.expand_as(z_base), lower_y_flat, leading_edge[:, 2]),
        dim=-1,
    )
    lower_grid_flat = leading_edge[:, None, :] + stream_fraction[None, :, None] * (
        lower_end_flat - leading_edge
    )[:, None, :]

    shock_to_upper = torch.linalg.vector_norm(shock_points - upper_points, dim=-1)
    eta_le = radius - shock_to_upper
    x_local_start = eta_le / torch.tan(beta)
    x_local_end = radius / torch.tan(beta)
    theta_table, velocity_table = _cone_velocity_table(mach, beta, gamma_t)

    def streamline_rhs(s: Tensor, eta: Tensor) -> Tensor:
        x_local = x_local_start + s * (x_local_end - x_local_start)
        theta = torch.atan2(eta[..., 0], x_local)
        vr, vt = _interpolate_cone_velocity(theta, theta_table, velocity_table)
        velocity_x = vr * torch.cos(theta) - vt * torch.sin(theta)
        velocity_eta = vr * torch.sin(theta) + vt * torch.cos(theta)
        slope = velocity_eta / _safe_denominator(velocity_x, eps)
        return ((x_local_end - x_local_start) * slope).unsqueeze(-1)

    eta_solution = rk4_integrate(
        streamline_rhs,
        eta_le.unsqueeze(-1),
        stream_fraction,
    )[..., 0].transpose(0, 1)
    x_local = x_local_start[:, None] + stream_fraction[None, :] * (
        x_local_end - x_local_start
    )[:, None]
    lower_grid_curved = torch.stack(
        (
            x_local + cone_points_curved[:, 0, None],
            -eta_solution * torch.cos(alpha)[:, None]
            + cone_points_curved[:, 1, None],
            eta_solution * torch.sin(alpha)[:, None]
            + cone_points_curved[:, 2, None],
        ),
        dim=-1,
    )
    lower_grid = torch.where(
        flat_mask[:, None, None],
        lower_grid_flat,
        lower_grid_curved,
    )

    lateral_tip = shock_control_points[-1]
    tip_grid = lateral_tip.expand(n_streamline_pts, 3)
    upper_grid = torch.where(tip_mask[:, None, None], tip_grid, upper_grid)
    lower_grid = torch.where(tip_mask[:, None, None], tip_grid, lower_grid)

    upper_centers, upper_areas = structured_surface_panels(upper_grid)
    lower_centers, lower_areas_inward = structured_surface_panels(lower_grid)
    panel_centers = torch.cat((upper_centers, lower_centers), dim=0)
    area_vectors = torch.cat((upper_areas, -lower_areas_inward), dim=0)

    result = {
        "upper_surface_grid": upper_grid,
        "lower_surface_grid": lower_grid,
        "surface_grid": torch.stack((upper_grid, lower_grid), dim=0),
        "panel_centers": panel_centers,
        "area_vectors": area_vectors,
    }
    if return_debug:
        result["debug"] = {
            "z_base": z_base,
            "shock_points": shock_points,
            "upper_curve_points": upper_points,
            "cone_centers": cone_points,
            "leading_edge": leading_edge,
            "flat_mask": flat_mask,
        }
    return result
