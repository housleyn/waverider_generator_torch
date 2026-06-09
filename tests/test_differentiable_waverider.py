import importlib.util
import sys

import pytest
import torch
from torch.autograd import gradcheck

from waverider_generator.differentiable import (
    bezier_eval,
    bezier_first_derivative,
    bezier_second_derivative,
    generate_waverider_surface_torch,
    newton_solve_torch,
    rk4_integrate,
    structured_surface_panels,
)


PARAMETERS = dict(
    w=4.2,
    h=1.876,
    M_design=5.561,
    beta_deg=15.0,
    gamma=1.4,
)


def make_design(requires_grad=True):
    return torch.tensor(
        [0.2, 0.6, 0.2, 0.1],
        dtype=torch.float64,
        requires_grad=requires_grad,
    )


def mock_pressure(panel_centers, x_design):
    return (
        1.0
        + 0.1 * panel_centers[:, 0]
        - 0.05 * panel_centers[:, 1]
        + 0.02 * panel_centers[:, 2].square()
        + 0.1 * x_design[0]
        - 0.07 * x_design[1]
    )


def mock_objective(x, n_planes=8, n_streamline_pts=10):
    out = generate_waverider_surface_torch(
        x,
        **PARAMETERS,
        n_planes=n_planes,
        n_streamline_pts=n_streamline_pts,
    )
    pressure = mock_pressure(out["panel_centers"], x)
    force = -pressure[:, None] * out["area_vectors"]
    drag = force[:, 0].sum()
    lift = force[:, 1].sum()
    return -(lift / (drag + 1e-8))


def test_bezier_utilities_are_differentiable():
    control_points = torch.tensor(
        [[0.0, 0.0], [0.5, 1.0], [1.0, 0.0]],
        dtype=torch.float64,
        requires_grad=True,
    )
    t = torch.tensor([0.2, 0.7], dtype=torch.float64, requires_grad=True)
    value = (
        bezier_eval(control_points, t).sum()
        + bezier_first_derivative(control_points, t).square().sum()
        + bezier_second_derivative(control_points, t).square().sum()
    )
    value.backward()
    assert control_points.grad is not None
    assert t.grad is not None
    assert torch.isfinite(control_points.grad).all()
    assert torch.isfinite(t.grad).all()


def test_newton_solver_preserves_parameter_gradient():
    parameter = torch.tensor(4.0, dtype=torch.float64, requires_grad=True)
    root = newton_solve_torch(
        lambda value: value.square() - parameter,
        torch.tensor(1.5, dtype=torch.float64),
        n_iter=8,
        clamp=None,
    )
    root.backward()
    assert torch.allclose(root, torch.tensor(2.0, dtype=root.dtype), atol=1e-10)
    assert torch.allclose(
        parameter.grad,
        torch.tensor(0.25, dtype=parameter.dtype),
        atol=1e-8,
    )


def test_rk4_integrator_is_differentiable():
    rate = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)
    grid = torch.linspace(0.0, 1.0, 20, dtype=torch.float64)
    solution = rk4_integrate(
        lambda _, state: rate * state,
        torch.ones(1, dtype=torch.float64),
        grid,
    )
    solution[-1].sum().backward()
    assert rate.grad is not None
    assert torch.isfinite(rate.grad)
    assert torch.allclose(solution[-1, 0], torch.exp(rate.detach()), atol=1e-6)


def test_structured_surface_panel_orientation():
    x = torch.linspace(0.0, 1.0, 4, dtype=torch.float64)
    z = torch.linspace(0.0, 2.0, 3, dtype=torch.float64)
    zz, xx = torch.meshgrid(z, x, indexing="ij")
    grid = torch.stack((xx, torch.zeros_like(xx), zz), dim=-1)
    centers, areas = structured_surface_panels(grid)
    assert centers.shape == (6, 3)
    assert areas.shape == (6, 3)
    assert torch.all(areas[:, 1] > 0.0)
    assert torch.allclose(areas[:, (0, 2)], torch.zeros_like(areas[:, (0, 2)]))


def test_generate_waverider_surface_torch_shapes():
    x = make_design()
    out = generate_waverider_surface_torch(
        x, **PARAMETERS, n_planes=12, n_streamline_pts=16
    )
    expected_panels = 2 * (12 - 1) * (16 - 1)
    assert out["lower_surface_grid"].shape == (12, 16, 3)
    assert out["upper_surface_grid"].shape == (12, 16, 3)
    assert out["surface_grid"].shape == (2, 12, 16, 3)
    assert out["panel_centers"].shape == (expected_panels, 3)
    assert out["area_vectors"].shape == (expected_panels, 3)
    assert torch.isfinite(out["panel_centers"]).all()
    assert torch.isfinite(out["area_vectors"]).all()


def test_geometry_outputs_are_differentiable_wrt_design_variables():
    x = make_design()
    out = generate_waverider_surface_torch(
        x, **PARAMETERS, n_planes=10, n_streamline_pts=12
    )
    loss = (
        out["panel_centers"].square().mean()
        + out["area_vectors"].square().mean()
    )
    loss.backward()
    assert out["panel_centers"].requires_grad
    assert out["area_vectors"].requires_grad
    assert x.grad is not None
    assert x.grad.shape == x.shape
    assert torch.isfinite(x.grad).all()
    assert torch.all(x.grad.abs() > 0.0)


def test_mock_pressure_ld_objective_is_differentiable():
    x = make_design()
    objective = mock_objective(x)
    objective.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    assert torch.all(x.grad.abs() > 0.0)


def test_autograd_matches_central_finite_difference():
    x = make_design()
    objective = mock_objective(x, n_planes=7, n_streamline_pts=8)
    objective.backward()
    gradient_ad = x.grad.clone()

    epsilon = 1e-5
    gradient_fd = torch.zeros_like(x)
    base = x.detach()
    for i in range(x.shape[0]):
        offset = torch.zeros_like(base)
        offset[i] = epsilon
        plus = mock_objective(base + offset, n_planes=7, n_streamline_pts=8)
        minus = mock_objective(base - offset, n_planes=7, n_streamline_pts=8)
        gradient_fd[i] = (plus - minus) / (2.0 * epsilon)

    assert torch.allclose(gradient_ad, gradient_fd, rtol=2e-2, atol=2e-3)


@pytest.mark.parametrize(
    "values",
    [
        [0.15, 0.3, 0.35, 0.35],
        [0.2, 0.6, 0.2, 0.1],
        [0.3, 0.5, 0.6, 0.4],
    ],
)
def test_fixed_output_size_across_designs(values):
    x = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    out = generate_waverider_surface_torch(
        x, **PARAMETERS, n_planes=9, n_streamline_pts=11
    )
    assert out["lower_surface_grid"].shape == (9, 11, 3)
    assert out["upper_surface_grid"].shape == (9, 11, 3)
    assert out["panel_centers"].shape == (2 * 8 * 10, 3)


@pytest.mark.slow
def test_small_geometry_gradcheck():
    x = make_design()

    def function(design):
        out = generate_waverider_surface_torch(
            design, **PARAMETERS, n_planes=5, n_streamline_pts=6
        )
        return (
            out["panel_centers"].square().mean()
            + out["area_vectors"].square().mean()
        )

    assert gradcheck(function, (x,), eps=1e-6, atol=2e-4, rtol=2e-3)


@pytest.mark.skipif(
    sys.version_info < (3, 10)
    or any(
        importlib.util.find_spec(package) is None
        for package in ("numpy", "scipy", "cadquery")
    ),
    reason="legacy generator requires Python 3.10+ and its optional dependencies",
)
def test_torch_generator_roughly_matches_existing_generator_bounds():
    from waverider_generator import FlowParameters, GeometricParameters, Waverider

    geometry = GeometricParameters(
        X1=0.2, X2=0.6, X3=0.2, X4=0.1, w=4.2, h=1.876
    )
    flow = FlowParameters(M_design=5.561, betaDeg=15.0, gamma=1.4)
    legacy_streams, _ = Waverider(geometry, flow).Build(
        n_planes=8, n_streamline_pts=10
    )
    legacy_points = torch.tensor(
        [
            point.toTuple()
            for stream in legacy_streams.US_Streams + legacy_streams.LS_Streams
            for point in stream
        ],
        dtype=torch.float64,
    )
    out = generate_waverider_surface_torch(
        make_design(False),
        **PARAMETERS,
        n_planes=8,
        n_streamline_pts=10,
    )
    torch_points = out["surface_grid"].reshape(-1, 3)

    assert torch.allclose(
        torch_points.amin(dim=0),
        legacy_points.amin(dim=0),
        rtol=0.2,
        atol=0.25,
    )
    assert torch.allclose(
        torch_points.amax(dim=0),
        legacy_points.amax(dim=0),
        rtol=0.2,
        atol=0.25,
    )
