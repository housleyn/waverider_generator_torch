"""Public package exports.

The legacy CAD generator is loaded lazily so the differentiable Torch path does
not require importing CadQuery, NumPy, or SciPy.
"""

from importlib import import_module


__all__ = [
    "Waverider",
    "Streams",
    "GeometricParameters",
    "FlowParameters",
    "generate_waverider_surface_torch",
    "structured_surface_panels",
]


def __getattr__(name):
    if name in {"Waverider", "Streams"}:
        module = import_module("waverider_generator.generator")
    elif name in {"GeometricParameters", "FlowParameters"}:
        module = import_module("waverider_generator.input_validation")
    elif name in {
        "generate_waverider_surface_torch",
        "structured_surface_panels",
    }:
        module = import_module("waverider_generator.differentiable")
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(module, name)
    globals()[name] = value
    return value
