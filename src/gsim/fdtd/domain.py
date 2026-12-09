"""Physical domain bounds and directional padding for GDSFactory FDTD."""

from __future__ import annotations

import warnings
from math import isfinite
from pathlib import Path

import pydantic

from gsim.common.materials import canonical_material_name
from gsim.common.pdk import ResolvedPassivePcell
from gsim.fdtd.mesh_geometry import GEOMETRY_TOLERANCE_NM, UM_TO_NM
from gsim.fdtd.models import FDTDGeometryError

Padding = float | tuple[float, float]


def warn_legacy_clipping() -> None:
    """Explain the replacement for the legacy clipping switch."""
    warnings.warn(
        "clip_geometry is deprecated. Its default remains False in 0.10.0: "
        "explicit bounds must contain the geometry unless clip_geometry=True. "
        "Automatic clipping and removal target 0.12.0 or later, and only after "
        "two feature releases and at least 12 months since the first released "
        "warning in 0.10.0. Keep the switch wherever clipping is required until then.",
        DeprecationWarning,
        stacklevel=2,
        skip_file_prefixes=(
            str(Path(__file__).resolve().parents[1]),
            str(Path(pydantic.__file__).resolve().parent),
        ),
    )


def padding_pair(value: Padding) -> tuple[float, float]:
    """Normalize finite, nonnegative padding to its negative/positive sides."""
    sides = value if isinstance(value, tuple) else (value, value)
    if any(not isfinite(side) or side < 0 for side in sides):
        raise ValueError("padding must be finite and nonnegative")
    return sides


def background_bounds_nm(
    resolved: ResolvedPassivePcell,
    background_material: str,
    padding: Padding,
    *,
    padding_x: Padding | None = None,
    padding_y: Padding | None = None,
    padding_z: Padding | None = None,
    x_bounds: tuple[float, float] | None = None,
    y_bounds: tuple[float, float] | None = None,
    z_bounds: tuple[float, float] | None = None,
    clip_geometry: bool | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Size the physical domain, keeping automatic guided-port alignment.

    Explicit axis padding expands the resolved geometry bounds. Automatic Z
    sizing follows the PDK background stack when present. Padding is in um;
    the returned lower/upper coordinates are in nm.
    """
    # Expanding blanket films must not apply automatic padding a second time.
    lower, upper = resolved.layout_bounds or resolved.bounds
    guided_ports = [port for port in resolved.ports.values() if not port.is_vertical]
    port_axes = {
        next(index for index, value in enumerate(port.normal) if value)
        for port in guided_ports
    }
    axis_padding = (padding_x, padding_y, padding_z)
    explicit_bounds = (x_bounds, y_bounds, z_bounds)
    try:
        fallback = padding_pair(padding)
        padding_sides = [
            padding_pair(value) if value is not None else fallback
            for value in axis_padding
        ]
    except ValueError as error:
        raise FDTDGeometryError(str(error)) from error

    for axis in (0, 1):
        if axis_padding[axis] is None and axis in port_axes:
            padding_sides[axis] = (0.0, 0.0)

    final_bounds = [
        *(lower[axis] - padding_sides[axis][0] for axis in range(3)),
        *(upper[axis] + padding_sides[axis][1] for axis in range(3)),
    ]
    stack = resolved.layer_stack.layers
    has_blankets = any(
        getattr(stack.get(key), "background", False) for key in resolved.layers
    )
    patterned_bounds = (
        [
            layer.geometry.bounds
            for key, layer in resolved.layers.items()
            if not getattr(stack.get(key), "background", False)
        ]
        if guided_ports and has_blankets
        else []
    )
    tolerance_um = GEOMETRY_TOLERANCE_NM / UM_TO_NM
    for port in guided_ports:
        axis = next(index for index, value in enumerate(port.normal) if value)
        normal = port.normal[axis]
        side = 0 if normal < 0 else 1
        if axis_padding[axis] is not None and padding_sides[axis][side] > 0:
            axis_name = "xyz"[axis]
            direction = "-" if side == 0 else "+"
            raise FDTDGeometryError(
                f"domain.padding_{axis_name} cannot pad the {direction}{axis_name} "
                f"side containing guided port {port.name!r}; waveguide extensions "
                "are not supported. Set that side's padding to 0."
            )
        face = axis + 3 * side
        coordinate = port.center[axis]
        if (
            patterned_bounds
            and axis_padding[axis] is None
            and explicit_bounds[axis] is None
            and normal * (final_bounds[face] - coordinate) > tolerance_um
        ):
            # Native blanket films initially fill the raw layout bounding box,
            # including annotation layers. Use the port plane only if all
            # patterned material already ends at or inside that plane.
            edge = (min, max)[side](
                bounds[axis + 2 * side] for bounds in patterned_bounds
            )
            if abs(edge - coordinate) <= tolerance_um:
                final_bounds[face] = coordinate

    if padding_z is None and z_bounds is None:
        if resolved.port_z_bounds is not None:
            final_bounds[2], final_bounds[5] = resolved.port_z_bounds
        else:
            background_z_bounds = []
            material_context = (
                resolved.pdk_module if resolved.pdk_module is not None else resolved.pdk
            )
            background = canonical_material_name(background_material, material_context)
            for key, level in resolved.layer_stack.layers.items():
                if (
                    canonical_material_name(level.material, material_context)
                    != background
                    or level.thickness == 0
                ):
                    continue
                # Air is already the fill material. An unused undercut declaration
                # must not expand the physical domain simply because it is named Air.
                if background == "Air" and key not in resolved.layers:
                    continue
                z_start = float(level.zmin)
                z_end = float(level.zmin + level.thickness)
                background_z_bounds.append((min(z_start, z_end), max(z_start, z_end)))
            if background_z_bounds:
                final_bounds[2] = min(lower[2], *(b[0] for b in background_z_bounds))
                final_bounds[5] = max(upper[2], *(b[1] for b in background_z_bounds))

    for axis, (axis_name, requested_bounds) in enumerate(
        zip(("x", "y", "z"), explicit_bounds, strict=True)
    ):
        if requested_bounds is None:
            continue
        if axis_padding[axis] is not None:
            raise FDTDGeometryError(
                f"Choose domain.{axis_name}_bounds or domain.padding_{axis_name}; "
                "they cannot be combined on the same axis."
            )
        requested_lower, requested_upper = requested_bounds
        if not isfinite(requested_lower) or not isfinite(requested_upper):
            raise FDTDGeometryError(f"domain.{axis_name}_bounds must be finite.")
        if requested_lower >= requested_upper:
            raise FDTDGeometryError(
                f"domain.{axis_name}_bounds lower bound must be smaller than "
                "its upper bound."
            )
        if not clip_geometry and (
            requested_lower > lower[axis] or requested_upper < upper[axis]
        ):
            raise FDTDGeometryError(
                f"domain.{axis_name}_bounds {requested_bounds} must contain "
                f"the geometry bounds ({lower[axis]}, {upper[axis]})."
            )
        final_bounds[axis] = requested_lower
        final_bounds[axis + 3] = requested_upper

    return (
        final_bounds[0] * UM_TO_NM,
        final_bounds[1] * UM_TO_NM,
        final_bounds[2] * UM_TO_NM,
        final_bounds[3] * UM_TO_NM,
        final_bounds[4] * UM_TO_NM,
        final_bounds[5] * UM_TO_NM,
    )
