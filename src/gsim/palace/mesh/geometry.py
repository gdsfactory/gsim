"""Geometry extraction and creation for Palace mesh generation.

This module handles extracting polygons from gdsfactory components
and creating 3D geometry in gmsh.
"""

from __future__ import annotations

import contextlib
import itertools
import logging
import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Literal

import klayout.db as kdb
from shapely import Polygon as ShapelyPolygon
from shapely import STRtree, buffer, make_valid
from shapely.ops import unary_union

from gsim.common.polygon import layer_level_region
from gsim.palace._margins import Margin, as_margin_pair
from gsim.palace.ports.config import PortType
from gsim.palace.ports.modes import same_face_pairs

from . import gmsh_utils
from .symmetry import DEFAULT_TOL as SYMMETRY_TOL
from .symmetry import (
    asymmetric_layers,
    check_plane_inside_domain,
    clamp_extent,
    clamp_xy_bounds,
    classify_interval,
    clip_polygon,
    plane_position_dbu,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from gsim.common.stack import Layer, LayerStack
    from gsim.palace.models.pec import PECBlockConfig
    from gsim.palace.models.symmetry import SymmetryPlaneConfig
    from gsim.palace.ports.config import PalacePort

logger = logging.getLogger(__name__)

# Merging vias warns when the merged area is more than this factor of the
# drawn area (the gaps between nearby vias get filled in)
VIA_MERGE_AREA_WARN_RATIO = 1.05

# Relative area change below which merged vias count as left as drawn
_VIA_UNCHANGED_TOL = 1e-6

# A via counts as touching a conductor when the z-ranges meet within this (um)
_VIA_PLANE_TOL_UM = 1e-6

# Landing pieces below this area (um^2) are numerical slivers and are not added
# to a clipped via; a drawn cut is kept whatever its size
_MIN_VIA_PIECE_UM2 = 1e-6


def _contains_air_token(name: str | None) -> bool:
    """Return True when *name* reads as an air/vacuum region name."""
    if not name:
        return False

    normalized = name.strip().lower().replace("-", "_")
    if normalized in {"air", "vacuum"}:
        return True

    tokens = [tok for tok in normalized.split("_") if tok]
    return "air" in tokens or "vacuum" in tokens


def is_air_like_material(
    stack: LayerStack,
    material_name: str,
    dielectric_name: str | None = None,
) -> bool:
    """Return True when a stack material behaves as air/vacuum.

    A material qualifies if it is a dielectric with permittivity 1, or if
    either the material or region name contains an ``air``/``vacuum`` token.
    """
    mat = stack.materials.get(material_name)
    if isinstance(mat, dict):
        mat_type = str(mat.get("type", "")).strip().lower()
        eps = mat.get("permittivity")
    else:
        mat_type = str(getattr(mat, "type", "")).strip().lower()
        eps = getattr(mat, "permittivity", None)

    if mat_type == "dielectric":
        try:
            if eps is not None and abs(float(eps) - 1.0) <= 1e-9:
                return True
        except (TypeError, ValueError):
            pass

    if _contains_air_token(material_name):
        return True

    return _contains_air_token(dielectric_name)


PolygonKey = int | tuple[int, int] | str
"""What ``GeometryData.polygons`` is keyed by; see :func:`polygon_keys`."""


@dataclass
class GeometryData:
    """Container for geometry data extracted from component."""

    polygons: list  # List of (polygon key, pts_x, pts_y, holes) tuples
    bbox: tuple[float, float, float, float]  # (xmin, ymin, xmax, ymax)
    layer_bboxes: dict  # polygon key -> (xmin, ymin, xmax, ymax)


@dataclass(frozen=True)
class DielectricRegion:
    """Resolved dielectric region used by mesh geometry builders.

    Attributes:
        name: Region name from stack.dielectrics (for diagnostics only).
        material: Material key used for Palace grouping.
        xmin/ymin/xmax/ymax: XY box extents in um.
        zmin/zmax: Z extents in um.
    """

    name: str
    material: str
    xmin: float
    ymin: float
    xmax: float
    ymax: float
    zmin: float
    zmax: float


def _resolve_stack_z_extent(
    stack: LayerStack,
    use_airbox: bool,
) -> tuple[float, float]:
    """Resolve the z-envelope of the meshed dielectric/airbox volumes.

    Mirrors :func:`resolve_dielectric_regions`: non-air-like dielectrics define
    the envelope (air-like ones are replaced by the explicit airbox), falling
    back to layer extents and finally ``stack.get_z_range()``. Sharing this
    keeps :func:`resolve_mesh_domain_bounds` (used to clip ``max_size`` ports)
    in exact agreement with the volumes actually created by
    :func:`add_dielectrics`.
    """
    z_min = math.inf
    z_max = -math.inf
    for dielectric in stack.dielectrics:
        dielectric_name = str(dielectric.get("name", "dielectric"))
        material = str(dielectric["material"])
        if use_airbox and is_air_like_material(
            stack, material, dielectric_name=dielectric_name
        ):
            continue
        d_zmin = float(dielectric["zmin"])
        d_zmax = float(dielectric["zmax"])
        if d_zmax <= d_zmin:
            continue
        z_min = min(z_min, d_zmin)
        z_max = max(z_max, d_zmax)

    if not (math.isfinite(z_min) and math.isfinite(z_max)):
        for layer in stack.layers.values():
            z_min = min(z_min, layer.zmin)
            z_max = max(z_max, layer.zmax)

    if not (math.isfinite(z_min) and math.isfinite(z_max)):
        z_min, z_max = stack.get_z_range()

    return z_min, z_max


def resolve_dielectric_regions(
    geometry: GeometryData,
    stack: LayerStack,
    margin_x: float,
    margin_y: float | None = None,
    air_margin: float = 0.0,
    airbox_margin_x: Margin | None = None,
    airbox_margin_y: Margin | None = None,
    airbox_z_above: float | None = None,
    airbox_z_below: float | None = None,
    symmetry_plane: SymmetryPlaneConfig | None = None,
) -> list[DielectricRegion]:
    """Resolve dielectric/airbox regions exactly as the 3D pipeline does.

    This is the source of truth for background dielectric boxes in Palace
    meshing. It is shared by both 3D and native 2D mesh builders so stack
    material selection stays consistent across solvers.

    ``airbox_margin_x`` / ``airbox_margin_y`` are a number (both sides) or a
    ``(low, high)`` pair: the airbox spans ``xmin - low`` to ``xmax + high``.

    With a *symmetry_plane*, the full-model regions are cut at the plane and
    regions that end up empty are dropped. A plane outside the domain raises
    ``ValueError``.
    """
    if margin_y is None:
        margin_y = margin_x

    if airbox_margin_x is None:
        airbox_margin_x = air_margin
    if airbox_margin_y is None:
        airbox_margin_y = air_margin
    if airbox_z_above is None:
        airbox_z_above = air_margin
    if airbox_z_below is None:
        airbox_z_below = air_margin
    ax_low, ax_high = as_margin_pair(airbox_margin_x)
    ay_low, ay_high = as_margin_pair(airbox_margin_y)

    xmin0, ymin0, xmax0, ymax0 = geometry.bbox
    xmin_air = xmin0 - margin_x
    ymin_air = ymin0 - margin_y
    xmax_air = xmax0 + margin_x
    ymax_air = ymax0 + margin_y

    use_airbox = any(
        m > 0.0
        for m in (
            ax_low,
            ax_high,
            ay_low,
            ay_high,
            airbox_z_above,
            airbox_z_below,
        )
    )

    z_min_all, z_max_all = _resolve_stack_z_extent(stack, use_airbox)

    regions: list[DielectricRegion] = []
    for dielectric in stack.dielectrics:
        dielectric_name = str(dielectric.get("name", "dielectric"))
        material = str(dielectric["material"])

        is_air_like = is_air_like_material(
            stack, material, dielectric_name=dielectric_name
        )
        if is_air_like and use_airbox:
            continue

        d_zmin = float(dielectric["zmin"])
        d_zmax = float(dielectric["zmax"])
        if d_zmax <= d_zmin:
            continue

        xmin = xmin_air if is_air_like else xmin0
        ymin = ymin_air if is_air_like else ymin0
        xmax = xmax_air if is_air_like else xmax0
        ymax = ymax_air if is_air_like else ymax0

        regions.append(
            DielectricRegion(
                name=dielectric_name,
                material=material,
                xmin=xmin,
                ymin=ymin,
                xmax=xmax,
                ymax=ymax,
                zmin=d_zmin,
                zmax=d_zmax,
            )
        )

    if use_airbox:
        if not (math.isfinite(z_min_all) and math.isfinite(z_max_all)):
            raise ValueError(
                "Cannot create airbox because stack z extents could not be resolved"
            )

        if (
            airbox_margin_x is None
            or airbox_margin_y is None
            or airbox_z_above is None
            or airbox_z_below is None
        ):
            raise ValueError("Explicit airbox margins must all be provided")

        regions.append(
            DielectricRegion(
                name="airbox",
                material="airbox",
                xmin=xmin_air - ax_low,
                ymin=ymin_air - ay_low,
                xmax=xmax_air + ax_high,
                ymax=ymax_air + ay_high,
                zmin=z_min_all - airbox_z_below,
                zmax=z_max_all + airbox_z_above,
            )
        )

    if symmetry_plane is not None:
        regions = _clamp_regions_to_plane(regions, symmetry_plane)

    return regions


def _clamp_regions_to_plane(
    regions: list[DielectricRegion], plane: SymmetryPlaneConfig
) -> list[DielectricRegion]:
    """Cut regions at the symmetry plane and drop those left empty."""
    if not regions:
        return regions
    lo_attr, hi_attr = (f"{plane.axis}min", f"{plane.axis}max")
    check_plane_inside_domain(
        min(getattr(r, lo_attr) for r in regions),
        max(getattr(r, hi_attr) for r in regions),
        plane,
    )
    clamped = []
    for region in regions:
        lo, hi = clamp_extent(getattr(region, lo_attr), getattr(region, hi_attr), plane)
        if hi - lo > SYMMETRY_TOL:
            clamped.append(replace(region, **{lo_attr: lo, hi_attr: hi}))
    return clamped


def _parse_klayout_polygon(poly, dbu: float) -> tuple[list, list, list] | None:
    """Convert a KLayout polygon to ``(pts_x, pts_y, holes)`` in um.

    Use the owning layout's database unit for hulls and holes.

    Returns None for degenerate polygons with fewer than three hull points.
    """
    points = list(poly.each_point_hull())
    if len(points) < 3:
        return None
    pts_x = [pt.x * dbu for pt in points]
    pts_y = [pt.y * dbu for pt in points]
    holes = []
    for hole_idx in range(poly.holes()):
        hole_pts = list(poly.each_point_hole(hole_idx))
        if len(hole_pts) >= 3:
            hx = [pt.x * dbu for pt in hole_pts]
            hy = [pt.y * dbu for pt in hole_pts]
            holes.append((hx, hy))
    return pts_x, pts_y, holes


def _verify_symmetry(regions: dict, plane: SymmetryPlaneConfig, dbu: float) -> None:
    """Raise ``ValueError`` if layers are not mirror-symmetric about the plane."""
    if not plane.verify_symmetry:
        return
    bad = asymmetric_layers(regions, plane, dbu=dbu)
    if bad:
        raise ValueError(
            f"Layers {bad} are not mirror-symmetric about "
            f"{plane.axis}={plane.position} (a layer on one side only counts "
            "as asymmetric); fix the layout, or pass verify_symmetry=False "
            "if you drew only the kept half"
        )


def polygon_keys(stack: LayerStack) -> dict[str, PolygonKey]:
    """Key under which ``extract_geometry`` files the polygons of each level.

    * A level whose layer is a boolean expression (``Layer.derived_source``,
      e.g. ``WG - DEEP_ETCH``) is keyed by its name: its polygons are the
      evaluated region, which no GDS layer holds.
    * A level drawn on a GDS layer number that another level uses with a
      different datatype is keyed by its ``(layer, datatype)`` tuple, so the
      two do not receive each other's polygons.
    * Any other level is keyed by its GDS layer number, as it always was; levels
      on the same tuple (e.g. a MIM dielectric and its top plate) share a key.
    """
    datatypes: dict[int, set[int]] = {}
    for layer in stack.layers.values():
        if layer.derived_source is None:
            number, datatype = layer.gds_layer
            datatypes.setdefault(number, set()).add(datatype)
    keys: dict[str, PolygonKey] = {}
    for name, layer in stack.layers.items():
        number, datatype = layer.gds_layer
        if layer.derived_source is not None:
            keys[name] = name
        elif len(datatypes[number]) > 1:
            keys[name] = (number, datatype)
        else:
            keys[name] = number
    return keys


def _boolean_level_polygons(component, level) -> list[kdb.Polygon]:
    """Merged polygons of the region a boolean stack level covers.

    Evaluated by :func:`gsim.common.polygon.layer_level_region`, as the FDTD
    route does, so both routes mesh the same region.
    """
    region = layer_level_region(component, level).dup()
    # KLayout's default merge can produce self-touching rings
    region.min_coherence = True
    return list(region.each_merged())


def extract_geometry(
    component,
    stack: LayerStack,
    *,
    decimate_tolerance: float | None = None,
    symmetry_plane: SymmetryPlaneConfig | None = None,
) -> GeometryData:
    """Extract polygon geometry from a gdsfactory component.

    Plain levels get the raw polygons of their GDS layer. A level whose layer
    is a boolean expression of the PDK stack (``Layer.derived_source``) gets
    the evaluated region instead, as the FDTD route resolves it. Polygons are
    keyed as :func:`polygon_keys` says.

    Args:
        component: gdsfactory Component
        stack: LayerStack for layer mapping
        decimate_tolerance: If set, simplify polygons with Douglas-Peucker
            using this relative tolerance (passed to ``decimate()``).
            Typical values: 0.001 (conservative) to 0.01 (aggressive).
        symmetry_plane: If set, each polygon is clipped to the kept side.
            ``bbox`` still describes the unclipped layout, because it sets
            the domain size that the plane then cuts. The layout is checked
            for mirror symmetry when ``plane.verify_symmetry`` is true.

    Returns:
        GeometryData with polygons and bounding boxes

    Raises:
        ValueError: If the layout is not mirror-symmetric or nothing is left
            on the kept side.
    """
    dbu = component.kcl.layout.dbu
    if symmetry_plane is not None:
        plane_position_dbu(symmetry_plane, dbu=dbu)
    # keyed by GDS tuple, or by level name for a boolean level
    full_regions: dict[tuple[int, int] | str, kdb.Region] = {}
    polygons = []
    global_bbox = [math.inf, math.inf, -math.inf, -math.inf]
    layer_bboxes = {}

    # Preserve named aliases: tuple-based lookup can select an empty duplicate.
    polygons_by_index = component.get_polygons(
        layers=list(component.kcl.layout.layer_indexes())
    )

    if decimate_tolerance is not None:
        from gsim.common.polygon_utils import decimate

        total_before = 0
        total_after = 0
        decimated_by_index = {}
        for layer_index, polys in polygons_by_index.items():
            total_before += sum(p.num_points_hull() for p in polys)
            decimated_by_index[layer_index] = decimate(
                polys, relative_tolerance=decimate_tolerance, verbose=True, dbu=dbu
            )
            total_after += sum(
                p.num_points_hull() for p in decimated_by_index[layer_index]
            )
        if total_before > 0:
            pct = (total_before - total_after) / total_before * 100
            logger.info(
                "Decimation: %d -> %d pts (%.1f%% removed)",
                total_before,
                total_after,
                pct,
            )
        polygons_by_index = decimated_by_index

    # Build layer_index -> GDS tuple mapping
    layout = component.kcl.layout
    index_to_gds = {}
    for layer_index in layout.layer_indexes():
        if layout.is_valid_layer(layer_index):
            info = layout.get_info(layer_index)
            index_to_gds[layer_index] = (info.layer, info.datatype)

    # GDS tuple -> polygon key of the stack levels drawn on a single GDS layer.
    # A level whose layer is a boolean expression has no tuple of its own: its
    # polygons come from the evaluated expression (same evaluation as the FDTD
    # route), keyed by level name. The raw polygons of its leaf tuple still
    # count for the layout bbox, which sets the domain size.
    keys = polygon_keys(stack)
    gds_to_key: dict[tuple[int, int], PolygonKey] = {}
    boolean_tuples: set[tuple[int, int]] = set()
    boolean_levels: dict[str, Any] = {}
    for name, layer_data in stack.layers.items():
        gds_tuple = tuple(layer_data.gds_layer)
        if layer_data.derived_source is None:
            gds_to_key[gds_tuple] = keys[name]
        else:
            boolean_tuples.add(gds_tuple)
            boolean_levels[name] = layer_data.derived_source

    # (key, symmetry-check key, kdb polygons, emitted to the mesher)
    sources: list[tuple[PolygonKey | None, tuple[int, int] | str, list, bool]] = []
    for layer_index, polys in polygons_by_index.items():
        gds_tuple = index_to_gds.get(layer_index)
        if gds_tuple is None:
            continue
        if gds_tuple in gds_to_key:
            sources.append((gds_to_key[gds_tuple], gds_tuple, polys, True))
        elif gds_tuple in boolean_tuples:
            sources.append((None, gds_tuple, polys, False))
    for name, level in boolean_levels.items():
        polys = _boolean_level_polygons(component, level)
        if decimate_tolerance is not None:
            from gsim.common.polygon_utils import decimate

            polys = decimate(
                polys, relative_tolerance=decimate_tolerance, verbose=True, dbu=dbu
            )
        sources.append((keys[name], name, polys, True))

    # Convert polygons
    for layernum, region_key, polys, emitted in sources:
        for poly in polys:
            parsed = _parse_klayout_polygon(poly, dbu)
            if parsed is None:
                continue

            # bbox stays that of the unclipped layout: it sets the domain size
            xmin, xmax = min(parsed[0]), max(parsed[0])
            ymin, ymax = min(parsed[1]), max(parsed[1])
            global_bbox[0] = min(global_bbox[0], xmin)
            global_bbox[1] = min(global_bbox[1], ymin)
            global_bbox[2] = max(global_bbox[2], xmax)
            global_bbox[3] = max(global_bbox[3], ymax)
            if not emitted:
                continue

            pieces = [parsed]
            if symmetry_plane is not None:
                full_regions.setdefault(region_key, kdb.Region()).insert(poly)
                pieces = [
                    p
                    for piece in clip_polygon(poly, symmetry_plane, dbu=dbu)
                    if (p := _parse_klayout_polygon(piece, dbu)) is not None
                ]

            for pts_x, pts_y, holes in pieces:
                polygons.append((layernum, pts_x, pts_y, holes))

                xmin, xmax = min(pts_x), max(pts_x)
                ymin, ymax = min(pts_y), max(pts_y)
                if layernum not in layer_bboxes:
                    layer_bboxes[layernum] = [xmin, ymin, xmax, ymax]
                else:
                    bbox = layer_bboxes[layernum]
                    bbox[0] = min(bbox[0], xmin)
                    bbox[1] = min(bbox[1], ymin)
                    bbox[2] = max(bbox[2], xmax)
                    bbox[3] = max(bbox[3], ymax)

    if symmetry_plane is not None:
        _verify_symmetry(full_regions, symmetry_plane, dbu)
        if not polygons:
            raise ValueError(
                f"Symmetry plane {symmetry_plane.axis}={symmetry_plane.position} "
                f"(keep={symmetry_plane.keep}) leaves no geometry on the kept side"
            )

    return GeometryData(
        polygons=polygons,
        bbox=(global_bbox[0], global_bbox[1], global_bbox[2], global_bbox[3]),
        layer_bboxes=layer_bboxes,
    )


def _snap_via_z_range(
    stack: LayerStack,
    via_name: str,
    zmin: float,
    zmax: float,
    tol: float = 0.05,
) -> tuple[float, float]:
    """Snap a via's z-range so it doesn't sliver into adjacent conductor layers.

    PDK stacks routinely model vias with z-ranges that overlap the metal layers
    they connect to (e.g. IHP `vmim` z=[5.58, 6.24] vs `topmetal1` z=[6.23, 8.23]
    — a 10 nm overlap to model fab interdiffusion). After mesh fragmentation,
    that overlap becomes a sliver volume too thin for gmsh to mesh, producing
    "No elements in volume N" warnings.

    If the via's zmax exceeds an adjacent conductor's zmin by less than *tol*,
    snap zmax down to that conductor's zmin (and symmetrically for zmin).
    """
    new_zmin, new_zmax = zmin, zmax
    for other_name, other in stack.layers.items():
        if other_name == via_name or other.layer_type != "conductor":
            continue
        # Via top extends slightly into the conductor above
        if zmin < other.zmin < zmax and (zmax - other.zmin) < tol:
            new_zmax = min(new_zmax, other.zmin)
        # Via bottom extends slightly into the conductor below
        if zmin < other.zmax < zmax and (other.zmax - zmin) < tol:
            new_zmin = max(new_zmin, other.zmax)
    if (new_zmin, new_zmax) != (zmin, zmax):
        logger.info(
            "Snapped via '%s' z-range [%.3f, %.3f] -> [%.3f, %.3f] "
            "to avoid sliver against adjacent conductor",
            via_name,
            zmin,
            zmax,
            new_zmin,
            new_zmax,
        )
    return new_zmin, new_zmax


def _shapes_to_via_polys(
    geom, min_area: float = 0.0
) -> list[tuple[list[float], list[float], list]]:
    """``(pts_x, pts_y, holes)`` tuples of the polygon parts of a shapely geometry.

    Accepts a Polygon, MultiPolygon or GeometryCollection. Points and lines
    (what two shapes touching along an edge intersect in) are left out, and so
    are polygons of *min_area* or less. The closing vertex is not repeated.

    Args:
        geom: Shapely geometry.
        min_area: Polygons with an area of at most this (um^2) are dropped.

    Returns:
        Polygon list in the format of the mesher.
    """
    if geom.is_empty:
        return []
    if not isinstance(geom, ShapelyPolygon):
        result: list[tuple[list[float], list[float], list]] = []
        for part in getattr(geom, "geoms", []):
            result.extend(_shapes_to_via_polys(part, min_area))
        return result
    if geom.area <= min_area:
        return []
    xs, ys = zip(*geom.exterior.coords[:-1], strict=True)  # drop closing duplicate
    holes = []
    for interior in geom.interiors:
        hx, hy = zip(*interior.coords[:-1], strict=True)
        holes.append((list(hx), list(hy)))
    return [(list(xs), list(ys), holes)]


def _via_neighbour_conductors(
    stack: LayerStack, via_name: str
) -> tuple[list[str], list[str]]:
    """Names of the conductor layers directly below and above a via layer.

    A conductor is *below* when its z-range touches or crosses the bottom
    plane of the via, *above* when it does so at the top plane. The same
    z-overlap test joins vias and conductors into nets.

    Args:
        stack: The layer stack.
        via_name: Name of the via layer.

    Returns:
        ``(below, above)``, each in stack order.
    """
    via = stack.layers[via_name]
    below: list[str] = []
    above: list[str] = []
    for name, layer in stack.layers.items():
        if name == via_name or layer.layer_type != "conductor":
            continue
        tol = _VIA_PLANE_TOL_UM
        if layer.zmin - tol <= via.zmin <= layer.zmax + tol:
            below.append(name)
        if layer.zmin - tol <= via.zmax <= layer.zmax + tol:
            above.append(name)
    return below, above


def _polygons_by_gds_layer(polygons: list) -> dict[PolygonKey, list[tuple]]:
    """Group ``(key, pts_x, pts_y, holes)`` polygons by their polygon key."""
    by_layer: dict[PolygonKey, list[tuple]] = {}
    for layernum, pts_x, pts_y, holes in polygons:
        by_layer.setdefault(layernum, []).append((pts_x, pts_y, holes))
    return by_layer


def _merge_via_polygons(
    polys: list[tuple[list[float], list[float], list]],
    merge_distance: float,
) -> list[tuple[list[float], list[float], list]]:
    """Merge nearby via polygons using oversize/union/undersize.

    Converts polygon coordinate lists to shapely, buffers outward by
    half the merge distance so nearby vias overlap, unions them, then
    buffers back inward to restore the original outline.

    Args:
        polys: List of (pts_x, pts_y, holes) tuples
        merge_distance: Max gap between vias to merge (um)

    Returns:
        Merged polygon list in the same format
    """
    if len(polys) <= 1 or merge_distance <= 0:
        return polys

    # Small epsilon ensures vias exactly at merge_distance still overlap after buffering
    _MERGE_EPSILON = 0.01  # um
    offset = merge_distance / 2 + _MERGE_EPSILON

    shapely_polys = []
    for pts_x, pts_y, _holes in polys:
        coords = list(zip(pts_x, pts_y, strict=False))
        if len(coords) >= 3:
            shapely_polys.append(ShapelyPolygon(coords))

    if not shapely_polys:
        return polys

    # Oversize -> union -> undersize
    buffered = [buffer(p, offset, join_style="mitre") for p in shapely_polys]
    merged = buffer(unary_union(buffered), -offset, join_style="mitre")

    # Convert back to coordinate lists
    result = _shapes_to_via_polys(merged)

    n_before = len(polys)
    n_after = len(result)
    if n_before != n_after:
        logger.info(
            "Via merging: %d polygons -> %d (distance=%.1f um)",
            n_before,
            n_after,
            merge_distance,
        )

    return result


def _via_shapes(
    polys: list[tuple[list[float], list[float], list]],
) -> list[ShapelyPolygon]:
    """Shapely polygons (holes included) of ``(pts_x, pts_y, holes)`` tuples."""
    shapes = []
    for pts_x, pts_y, holes in polys:
        if len(pts_x) < 3:
            continue
        shape = ShapelyPolygon(
            list(zip(pts_x, pts_y, strict=True)),
            [list(zip(hx, hy, strict=True)) for hx, hy in holes],
        )
        if not shape.is_valid:
            shape = make_valid(shape)
        shapes.append(shape)
    return shapes


def _smallest_via_gap(shapes: list[ShapelyPolygon]) -> float:
    """Smallest distance (um) from a via polygon to its nearest neighbour."""
    if len(shapes) < 2:
        return 0.0
    tree = STRtree(shapes)
    _, distances = tree.query_nearest(
        shapes, return_distance=True, all_matches=False, exclusive=True
    )
    return float(distances.min()) if len(distances) else 0.0


def _union_area(shapes: list[ShapelyPolygon]) -> float:
    """Area (um^2) covered by *shapes*, overlaps counted once, holes left out."""
    return float(unary_union(shapes).area) if shapes else 0.0


def _distance_keeps_vias_as_drawn(
    drawn: list[tuple[list[float], list[float], list]],
    distance: float,
    drawn_area: float,
) -> bool:
    """True when merging *drawn* at *distance* joins nothing and adds no area.

    Used to check a suggested ``merge_via_distance`` before recommending it.
    """
    kept = _merge_via_polygons(drawn, distance)
    if len(kept) != len(drawn):
        return False
    kept_area = _union_area(_via_shapes(kept))
    return kept_area <= drawn_area * VIA_MERGE_AREA_WARN_RATIO


def _side_footprint(
    polygons_by_gds: dict[PolygonKey, list[tuple]],
    stack: LayerStack,
    names: list[str],
):
    """Union of the polygons of the stack layers *names* (empty when none)."""
    shapes = []
    keys = polygon_keys(stack)
    for name in names:
        polys = polygons_by_gds.get(keys[name], [])
        shapes.extend(_via_shapes(polys))
    return unary_union(shapes) if shapes else ShapelyPolygon()


def _via_landing_area(
    polygons_by_gds: dict[PolygonKey, list[tuple]], stack: LayerStack, via_name: str
):
    """Overlap of the metal below and the metal above a via layer.

    Args:
        polygons_by_gds: Polygons grouped by polygon key (the GDS layer number
            unless :func:`polygon_keys` says otherwise).
        stack: The layer stack.
        via_name: Name of the via layer.

    Returns:
        Shapely geometry; empty when there is no conductor layer or no
        polygon on one of the two sides.
    """
    below, above = _via_neighbour_conductors(stack, via_name)
    if not below or not above:
        return ShapelyPolygon()
    lower = _side_footprint(polygons_by_gds, stack, below)
    if lower.is_empty:
        return ShapelyPolygon()
    upper = _side_footprint(polygons_by_gds, stack, above)
    if upper.is_empty:
        return ShapelyPolygon()
    return lower.intersection(upper)


def _polygons_of(geom) -> list[ShapelyPolygon]:
    """Polygon parts of any shapely geometry (lines and points dropped)."""
    if geom.is_empty:
        return []
    if isinstance(geom, ShapelyPolygon):
        return [geom]
    parts: list[ShapelyPolygon] = []
    for part in getattr(geom, "geoms", []):
        parts.extend(_polygons_of(part))
    return parts


def _clip_merged_vias(
    drawn: list[tuple[list[float], list[float], list]],
    merged: list[tuple[list[float], list[float], list]],
    landing,
) -> list[tuple[list[float], list[float], list]]:
    """Keep merged vias inside the landing area, never dropping a drawn cut.

    Each merged polygon already inside *landing* is returned as it is. For the
    others the result is the drawn via area plus the parts of the merged
    polygon inside *landing* that share area with a drawn via. Merging then
    never adds area outside the metal above and below, and a landing piece
    without a cut does not become a floating via chunk. Only added pieces of
    ``_MIN_VIA_PIECE_UM2`` or less are left out as slivers; a drawn cut is kept
    however small it is.

    Args:
        drawn: The via polygons as drawn.
        merged: What :func:`_merge_via_polygons` made of *drawn*.
        landing: Shapely geometry, the overlap of the metals around the via.

    Returns:
        Via polygons in the same format.
    """
    if merged is drawn:
        return drawn
    drawn_union = unary_union(_via_shapes(drawn))
    result: list[tuple[list[float], list[float], list]] = []
    for poly, shape in zip(merged, _via_shapes(merged), strict=True):
        outside = shape.difference(landing).area
        if outside <= _VIA_UNCHANGED_TOL * shape.area:
            result.append(poly)
            continue
        own = drawn_union.intersection(shape)
        pieces = [
            part
            for part in _polygons_of(shape.intersection(landing))
            if part.area > _MIN_VIA_PIECE_UM2 and part.intersection(own).area > 1e-9
        ]
        result.extend(_shapes_to_via_polys(unary_union([own, *pieces])))
    return result


def _merge_via_layer(
    polys: list[tuple[list[float], list[float], list]],
    merge_distance: float,
    landing=None,
    label: str = "via",
) -> list[tuple[list[float], list[float], list]]:
    """Merge nearby vias, then clip them to *landing* when it is given.

    Args:
        polys: The via polygons of one layer as drawn.
        merge_distance: Merge distance in um.
        landing: Overlap of the metals around the layer, or None to keep the
            plain merge.
        label: What to call the layer in the log line.

    Returns:
        Via polygons in the format of the mesher.
    """
    merged = _merge_via_polygons(polys, merge_distance)
    if landing is None:
        return merged
    clipped = _clip_merged_vias(polys, merged, landing)
    if clipped != merged:
        logger.info(
            "Via clipping of %s: %d merged polygons -> %d inside the metal "
            "above and below",
            label,
            len(merged),
            len(clipped),
        )
    return clipped


def _warn_if_via_merge_inflates_area(
    layer_name: str,
    drawn: list[tuple[list[float], list[float], list]],
    merged: list[tuple[list[float], list[float], list]],
    merge_distance: float,
    clip_merged_vias: bool = False,
) -> float | None:
    """Log one warning when merging made a via layer cover more area.

    Merging fills the gaps between vias that are closer than the merge
    distance, so a dense array of small cuts becomes one slab. It also fills
    the recesses and holes inside a single via (a U-shaped cut becomes a
    block) without changing the number of polygons, so the areas are compared
    whenever positive-distance merging ran, whatever the polygon count. The
    areas are compared with overlapping drawn vias counted once; holes of the
    merged polygons are subtracted.

    Args:
        layer_name: Name of the via layer, for the message.
        drawn: The via polygons as drawn, ``(pts_x, pts_y, holes)`` tuples.
        merged: What :func:`_merge_via_polygons` made of *drawn*.
        merge_distance: The merge distance used, in um.
        clip_merged_vias: Whether the merged vias were clipped to the metal
            around them. When they were not, the warning points to the option.

    Returns:
        merged area / drawn area, or None when merging did not run or left the
        geometry as drawn.
    """
    n_drawn, n_merged = len(drawn), len(merged)
    # _merge_via_polygons returns its input untouched for <= 1 via or distance 0
    if merge_distance <= 0 or n_drawn <= 1 or merged is drawn:
        return None
    drawn_shapes = _via_shapes(drawn)
    drawn_union = unary_union(drawn_shapes)
    drawn_area = float(drawn_union.area)
    if drawn_area <= 0:
        return None
    merged_union = unary_union(_via_shapes(merged))
    if (
        n_merged == n_drawn
        and drawn_union.symmetric_difference(merged_union).area
        <= _VIA_UNCHANGED_TOL * drawn_area
    ):
        return None  # every via came back as drawn
    merged_area = float(merged_union.area)
    ratio = merged_area / drawn_area
    if ratio <= VIA_MERGE_AREA_WARN_RATIO:
        logger.info(
            "Via layer '%s': merging changed the via area by a factor of %.3f "
            "(drawn %.4g um^2, merged %.4g um^2)",
            layer_name,
            ratio,
            drawn_area,
            merged_area,
        )
        return ratio

    if n_merged < n_drawn:
        # Vias were joined, so a smaller distance can keep them apart. It only
        # helps when it also stops the infill inside each polygon, so check it.
        gap = _smallest_via_gap(drawn_shapes)
        # Merging reaches a little further than merge_distance: the offset has
        # a 0.01 um margin on each side and mitre joins reach sqrt(2) times as
        # far at corners, so suggest a third of the gap.
        if gap <= 0.06:
            fix = "merge_via_distance=0 (some vias touch or are closer than 0.06 um)"
        elif _distance_keeps_vias_as_drawn(drawn, gap / 3, drawn_area):
            fix = (
                f"merge_via_distance={gap / 3:.2g} (below the smallest gap between "
                f"vias, {gap:.3g} um) or merge_via_distance=0"
            )
        else:
            fix = (
                "merge_via_distance=0 (a smaller distance would still fill in "
                "recesses within the vias)"
            )
        what = f"merged {n_drawn} via polygons into {n_merged} volume(s)"
        why = "the gaps between nearby vias are filled in"
    else:
        # Same polygon count: the growth is infill within the polygons (the
        # recess of a U, a hole), which no gap between vias can prevent.
        fix = "merge_via_distance=0"
        what = f"kept {n_drawn} via polygons but reshaped them"
        why = "recesses and holes within the vias are filled in"
    if clip_merged_vias:
        hint = ""
        why += "; clipping only keeps them inside the metal above and below"
    else:
        hint = (
            " Set clip_merged_vias=True to keep merged vias inside the metal "
            "above and below."
        )
    logger.warning(
        "Via layer '%s': merge_via_distance=%g um %s and grew the via area by a "
        "factor of %.2f (drawn %.4g um^2, merged %.4g um^2), because %s. "
        "Pass %s to keep the cuts as drawn.%s",
        layer_name,
        merge_distance,
        what,
        ratio,
        drawn_area,
        merged_area,
        why,
        fix,
        hint,
    )
    return ratio


def _is_covered_by_dielectric_box(layer, stack: LayerStack) -> bool:
    """Check if a layer is already represented as a bulk box in stack.dielectrics.

    When a dielectric layer's material and z-range are covered by a
    ``stack.dielectrics`` entry, the polygon geometry on that layer is
    just a placeholder for a full-domain bulk region (e.g. vacuum or
    cladding) and should NOT be polygon-extruded as a shaped volume.
    """
    from gsim.common.stack.materials import MATERIAL_ALIASES

    layer_mat = MATERIAL_ALIASES.get(layer.material, layer.material)
    for d in stack.dielectrics:
        d_mat_name = d.get("material", "")
        if (
            d_mat_name != layer.material
            and d_mat_name.lower() == layer.material.lower()
            and layer.material in stack.materials
            and d_mat_name in stack.materials
        ):
            continue
        d_mat = MATERIAL_ALIASES.get(d_mat_name, d_mat_name)
        if (
            d_mat == layer_mat
            and d["zmin"] <= layer.zmin + 1e-6
            and d["zmax"] >= layer.zmax - 1e-6
        ):
            return True
    return False


def _detect_shaped_dielectric_layers(
    geometry: GeometryData, stack: LayerStack
) -> set[str]:
    """Detect dielectric layers that should be polygon-extruded (shaped).

    A dielectric layer is shaped when it carries polygon geometry in the
    component AND is NOT already represented as a bulk box in
    ``stack.dielectrics``.  Bulk regions (vacuum, cladding) that have
    both a Layer entry and a dielectric box entry are treated as boxes.
    Waveguide cores only exist as Layer entries with polygon geometry —
    they have no corresponding dielectric box, so they must be
    polygon-extruded as shaped volumes.

    Returns:
        Set of layer names that should be treated as shaped dielectrics.
    """
    keys_with_polys = {layernum for layernum, *_ in geometry.polygons}
    keys = polygon_keys(stack)

    shaped: set[str] = set()
    for name, layer in stack.layers.items():
        if layer.layer_type != "dielectric":
            continue
        if keys[name] not in keys_with_polys:
            continue
        if _is_covered_by_dielectric_box(layer, stack):
            continue
        shaped.add(name)

    return shaped


def get_layer_info(stack: LayerStack, gds_layer: PolygonKey) -> dict | None:
    """Get layer info from stack by polygon key.

    Args:
        stack: LayerStack with layer definitions
        gds_layer: Polygon key as in ``GeometryData.polygons``: the GDS layer
            number, unless :func:`polygon_keys` gives the level a
            ``(layer, datatype)`` tuple or its name.

    Returns:
        Dict with layer info or None if not found
    """
    keys = polygon_keys(stack)
    for name, layer in stack.layers.items():
        if keys[name] == gds_layer:
            return {
                "name": name,
                "zmin": layer.zmin,
                "zmax": layer.zmax,
                "thickness": layer.zmax - layer.zmin,
                "material": layer.material,
                "type": layer.layer_type,
            }
    return None


def get_layer_infos(stack: LayerStack, gds_layer: PolygonKey) -> list[dict]:
    """Get ALL layer infos from stack matching a polygon key.

    A single GDS layer may back more than one stack ``LayerLevel`` (e.g. the
    IHP MIM capacitor: ``mim_diel`` dielectric + ``mim`` top-plate conductor
    both live on ``MIMdrawing``). Each must be meshed at its own z-height, so
    return every matching layer in stack order rather than only the first.

    Args:
        stack: LayerStack with layer definitions
        gds_layer: Polygon key as in ``GeometryData.polygons``: the GDS layer
            number, unless :func:`polygon_keys` gives the level a
            ``(layer, datatype)`` tuple or its name.

    Returns:
        List of layer-info dicts (possibly empty).
    """
    infos = []
    keys = polygon_keys(stack)
    for name, layer in stack.layers.items():
        if keys[name] == gds_layer:
            infos.append(
                {
                    "name": name,
                    "zmin": layer.zmin,
                    "zmax": layer.zmax,
                    "thickness": layer.zmax - layer.zmin,
                    "material": layer.material,
                    "type": layer.layer_type,
                }
            )
    return infos


def _face_on_plane(
    kernel, tag: int, plane: SymmetryPlaneConfig | None, tol: float = 1e-3
) -> bool:
    """True if the surface *tag* is flat on the symmetry plane."""
    if plane is None:
        return False
    bbox = kernel.getBoundingBox(2, tag)
    lo, hi = (bbox[0], bbox[3]) if plane.axis == "x" else (bbox[1], bbox[4])
    return classify_interval(lo, hi, plane, tol) == "in_plane"


def add_metals(
    kernel,
    geometry: GeometryData,
    stack: LayerStack,
    planar_conductors: bool = False,
    merge_via_distance: float = 2.0,
    curve_fit_mode: Literal["line", "spline", "bspline"] = "line",
    curve_fit_layers: list[str] | None = None,
    curve_fit_tolerance_um: float = 0.0,
    curve_fit_min_points: int = 8,
    curve_fit_corner_angle_deg: float = 45.0,
    symmetry_plane: SymmetryPlaneConfig | None = None,
    clip_merged_vias: bool = False,
) -> dict:
    """Add metal, via, and shaped-dielectric geometries to gmsh.

    Creates extruded volumes for vias and shells (surfaces) for conductors.
    Shaped dielectrics (auto-detected: dielectric layers with polygon
    geometry that are NOT already represented as bulk boxes in
    ``stack.dielectrics``) are extruded as 3D solid volumes, similar to
    vias, but are not hollowed out — they retain their full volume and
    carry dielectric permittivity in the Palace config.

    If planar_conductors is True, conductors are treated as 2D surfaces (PEC).

    Args:
        kernel: gmsh OCC kernel
        geometry: Extracted geometry data
        stack: LayerStack with layer definitions
        planar_conductors: If True, treat conductors as 2D PEC surfaces
        merge_via_distance: Max gap between vias to merge (um). Nearby
            via polygons within this distance are combined into a single
            polygon before meshing, drastically reducing mesh complexity.
        curve_fit_mode: Boundary curve mode (line/spline/bspline). Applied
            only to layers listed in ``curve_fit_layers``; other layers
            keep straight-line boundaries.
        curve_fit_layers: Layer names where spline/bspline fitting is
            allowed. This covers conductor, via and shaped-dielectric
            layers, so curved metal geometries (e.g. CPW bends) are
            represented with analytic curves before meshing.
        curve_fit_tolerance_um: Point merge tolerance before curve fitting.
        curve_fit_min_points: Minimum contour points to attempt curve fitting.
        curve_fit_corner_angle_deg: Turn-angle threshold for corner detection
            during spline/bspline segmentation.
        symmetry_plane: If set, conductor shell faces lying on the plane are
            dropped, so the cut face does not become a conductivity boundary.
            The polygons in *geometry* must already be clipped.
        clip_merged_vias: If True, merged via polygons are clipped to the
            overlap of the conductor layers directly below and above the via
            layer (the drawn cuts are always kept), so merging adds no via
            area outside the metal. With no metal on one side the cuts stay as
            drawn. A slab that lies entirely between two continuous metals is
            left as merged; only ``merge_via_distance=0`` keeps its cuts.

    Returns:
        Dict with layer_name -> {"volumes": [...], "surfaces_xy": [...],
        "surfaces_z": [...]} where volumes contains raw int tags for vias
        and shaped dielectrics, and (volumetag, surface_tags) tuples for
        conductors.
    """
    # layer_name -> {"volumes": [], "surfaces_xy": [], "surfaces_z": []}
    metal_tags: dict[str, dict[str, list]] = {}
    curve_layers = set(curve_fit_layers or [])
    # Detect shaped-dielectric layers once (replaces thickness heuristic)
    shaped_dielectric_names = _detect_shaped_dielectric_layers(geometry, stack)

    # Group polygons by layer
    polygons_by_layer = _polygons_by_gds_layer(geometry.polygons)

    # Track conductor volumes for deferred surface extraction.
    # Surface loop tags are only queried *after* removeAllDuplicates()
    # so that stale tags from merged sub-entities cannot cause crashes.
    _conductor_volumes: dict[str, list[int]] = {}

    # Process each layer
    for layernum, polys in polygons_by_layer.items():
        layer_infos = get_layer_infos(stack, layernum)
        if not layer_infos:
            continue
        for layer_info in layer_infos:
            # One GDS layer can back several stack layers. Each starts from the
            # drawn polygons, not from what a via level before it merged or clipped.
            polys = polygons_by_layer[layernum]
            layer_name = layer_info["name"]
            layer_type = layer_info["type"]
            zmin = layer_info["zmin"]
            thickness = layer_info["thickness"]
            is_shaped_dielectric = layer_name in shaped_dielectric_names

            if layer_type not in ("conductor", "via") and not is_shaped_dielectric:
                continue

            # Snap via z-range so it does not sliver into an adjacent conductor
            if layer_type == "via":
                zmin, zmax = _snap_via_z_range(
                    stack, layer_name, zmin, zmin + thickness
                )
                thickness = zmax - zmin

            if layer_name not in metal_tags:
                metal_tags[layer_name] = {
                    "volumes": [],
                    "surfaces_xy": [],
                    "surfaces_z": [],
                }

            if is_shaped_dielectric:
                shaped_dielectric_names.add(layer_name)

            # Merge nearby via polygons before creating gmsh surfaces
            if layer_type == "via":
                landing = None
                if clip_merged_vias and merge_via_distance > 0 and len(polys) > 1:
                    landing = _via_landing_area(polygons_by_layer, stack, layer_name)
                below, above = _via_neighbour_conductors(stack, layer_name)
                polys = _merge_via_layer(
                    polys,
                    merge_via_distance,
                    landing,
                    label=(
                        f"'{layer_name}' (below: {', '.join(below) or 'none'}; "
                        f"above: {', '.join(above) or 'none'})"
                    ),
                )
                _warn_if_via_merge_inflates_area(
                    layer_name,
                    polygons_by_layer[layernum],
                    polys,
                    merge_via_distance,
                    clip_merged_vias=clip_merged_vias,
                )

            # Create surfaces for all polygons on this layer. Conductor, via
            # and shaped-dielectric contours can be curve-fitted (spline /
            # bspline) when their layer is selected, so curved metal edges
            # (e.g. CPW bends) are represented analytically before meshing.
            surface_loop_mode = (
                curve_fit_mode
                if curve_fit_mode != "line" and layer_name in curve_layers
                else "line"
            )
            surfaces = []
            for pts_x, pts_y, holes in polys:
                surfacetag = gmsh_utils.create_polygon_surface(
                    kernel,
                    pts_x,
                    pts_y,
                    zmin,
                    holes=holes,
                    loop_mode=surface_loop_mode,
                    fit_tolerance_um=curve_fit_tolerance_um,
                    min_points_for_curve_fit=curve_fit_min_points,
                    corner_turn_threshold_deg=curve_fit_corner_angle_deg,
                )
                if surfacetag is not None:
                    surfaces.append(surfacetag)

            if not surfaces:
                continue

            # um — thinner volumes can't mesh as 3D. Lowered from 0.05 so the
            # IHP MIM 40 nm (0.04 um) high-k dielectric is meshed as a solid
            # volume rather than being dropped (see gdsfactory/IHP#188).
            min_volume_thickness = 0.02
            is_planar = (
                planar_conductors or thickness == 0 or thickness < min_volume_thickness
            )

            if is_shaped_dielectric:
                # Shaped dielectric: extrude as solid 3D volume (like a via)
                # but keep the full volume (no shell extraction). The volume
                # carries dielectric permittivity in the Palace config.
                if thickness == 0 or thickness < min_volume_thickness:
                    logger.warning(
                        "Shaped dielectric layer '%s' too thin for 3D meshing "
                        "(%.3f um < %.3f um), skipping shaped extrusion",
                        layer_name,
                        thickness,
                        min_volume_thickness,
                    )
                    continue
                # Fuse overlapping same-layer surfaces before extrusion
                if len(surfaces) > 1:
                    dimtags = [(2, s) for s in surfaces]
                    fused, _ = kernel.fuse(
                        [dimtags[0]],
                        dimtags[1:],
                        removeObject=True,
                        removeTool=True,
                    )
                    kernel.synchronize()
                    surfaces = [t for d, t in fused if d == 2]

                logger.info(
                    "Shaped dielectric layer '%s': 3D volume "
                    "(material=%s, thickness=%.3f um)",
                    layer_name,
                    layer_info["material"],
                    thickness,
                )
                for surfacetag in surfaces:
                    result = kernel.extrude([(2, surfacetag)], 0, 0, thickness)
                    volumetag = result[1][1]
                    metal_tags[layer_name]["volumes"].append(volumetag)
            elif layer_type == "conductor" and is_planar:
                # Zero/thin-thickness or explicitly planar -> 2D PEC surface
                metal_tags[layer_name]["surfaces_xy"].extend(surfaces)
                # Also create explicit wire loops for mesh refinement.  Embedded
                # planar surfaces lose their boundary curves after boolean
                # fragmentation, so the conductor edges cannot drive refinement.
                # Adding independent line loops at the conductor z-height gives
                # gmsh explicit curves to refine around the metal perimeter.
                for pts_x, pts_y, holes in polys:
                    loop_tag = gmsh_utils._create_wire_loop(  # noqa: SLF001
                        kernel,
                        list(pts_x),
                        list(pts_y),
                        zmin,
                        loop_mode=surface_loop_mode,
                        point_merge_tol=curve_fit_tolerance_um,
                        corner_turn_threshold_deg=curve_fit_corner_angle_deg,
                    )
                    if loop_tag is not None:
                        metal_tags[layer_name].setdefault(
                            "refinement_lines", []
                        ).append(loop_tag)
                    for hx, hy in holes:
                        hole_loop = gmsh_utils._create_wire_loop(  # noqa: SLF001
                            kernel,
                            list(hx),
                            list(hy),
                            zmin,
                            loop_mode=surface_loop_mode,
                            point_merge_tol=curve_fit_tolerance_um,
                            corner_turn_threshold_deg=curve_fit_corner_angle_deg,
                        )
                        if hole_loop is not None:
                            metal_tags[layer_name].setdefault(
                                "refinement_lines", []
                            ).append(hole_loop)
            elif layer_type == "via":
                # Decide between 3D volume (with conductivity) and 2D PEC fallback
                material_name = layer_info["material"]
                mat_props = stack.materials.get(material_name, {})
                conductivity = mat_props.get("conductivity", 0.0)
                via_too_thin = thickness == 0 or thickness < min_volume_thickness

                if via_too_thin:
                    logger.warning(
                        "Via layer '%s' too thin for 3D meshing "
                        "(%.3f um < %.3f um), falling back to 2D PEC surface",
                        layer_name,
                        thickness,
                        min_volume_thickness,
                    )
                    metal_tags[layer_name]["surfaces_xy"].extend(surfaces)
                elif conductivity <= 0:
                    logger.warning(
                        "Via layer '%s' has no conductivity for material '%s', "
                        "falling back to 2D PEC surface",
                        layer_name,
                        material_name,
                    )
                    metal_tags[layer_name]["surfaces_xy"].extend(surfaces)
                else:
                    # Extrude via as 3D volume with finite conductivity
                    logger.info(
                        "Via layer '%s': 3D volume (material=%s, "
                        "\u03c3=%.2e S/m, thickness=%.3f um)",
                        layer_name,
                        material_name,
                        conductivity,
                        thickness,
                    )
                    for surfacetag in surfaces:
                        result = kernel.extrude([(2, surfacetag)], 0, 0, thickness)
                        volumetag = result[1][1]
                        metal_tags[layer_name]["volumes"].append(volumetag)
            elif thickness > 0:
                # Fuse overlapping same-layer surfaces before extrusion so that
                # overlapping polygons (e.g. ground planes and spines in a GSG
                # electrode) become a single merged surface per layer.
                if len(surfaces) > 1:
                    dimtags = [(2, s) for s in surfaces]
                    fused, _ = kernel.fuse(
                        [dimtags[0]],
                        dimtags[1:],
                        removeObject=True,
                        removeTool=True,
                    )
                    kernel.synchronize()
                    surfaces = [t for d, t in fused if d == 2]

                for surfacetag in surfaces:
                    result = kernel.extrude([(2, surfacetag)], 0, 0, thickness)
                    volumetag = result[1][1]

                    if layer_type == "via":
                        # Keep vias as volumes
                        metal_tags[layer_name]["volumes"].append(volumetag)
                    else:
                        # Defer shell extraction until after removeAllDuplicates
                        _conductor_volumes.setdefault(layer_name, []).append(volumetag)

    # Record bounding boxes of BOTH via and conductor volumes BEFORE
    # removeAllDuplicates. That call renumbers ALL entity tags globally —
    # not just the ones it merges — so original tags are never trustworthy
    # afterwards. We re-identify volumes by bbox after the call.
    _via_bboxes: dict[str, list[tuple[float, ...]]] = {}
    _conductor_bboxes: dict[str, list[tuple[float, ...]]] = {}
    # Also record surface bboxes for planar conductors — these survive as
    # dielectric boundary faces after boolean and are used to find the
    # conductor perimeter curves for mesh refinement.
    _pec_surface_bboxes: dict[str, list[tuple[float, ...]]] = {}
    kernel.synchronize()
    for layer_name, tag_info in metal_tags.items():
        for vtag in tag_info["volumes"]:
            if isinstance(vtag, int):
                bbox = kernel.getBoundingBox(3, vtag)
                _via_bboxes.setdefault(layer_name, []).append(bbox)

        for stag in tag_info.get("surfaces_xy", []):
            try:
                bbox = kernel.getBoundingBox(2, stag)
                _pec_surface_bboxes.setdefault(layer_name, []).append(bbox)
            except Exception:
                logger.debug(
                    "Could not get bbox for planar conductor surface %d, skipping", stag
                )

    for layer_name, vol_tags in _conductor_volumes.items():
        for vtag in vol_tags:
            try:
                bbox = kernel.getBoundingBox(3, vtag)
                _conductor_bboxes.setdefault(layer_name, []).append(bbox)
            except Exception:
                logger.debug(
                    "Could not get bbox for conductor volume %d, skipping", vtag
                )

    kernel.removeAllDuplicates()
    kernel.synchronize()

    # After removeAllDuplicates(), some independent curve-loop entities
    # (created for planar-conductor refinement) may be merged away.
    # Refresh the refinement line tags so downstream consumers see only
    # valid curves.
    for layer_name, tag_info in metal_tags.items():
        if layer_name == "__shaped_dielectrics__":
            continue
        old_line_tags = tag_info.get("refinement_lines", [])
        if not old_line_tags:
            continue
        valid_lines = []
        for ltag in old_line_tags:
            try:
                kernel.getBoundingBox(1, ltag)
                valid_lines.append(ltag)
            except Exception:
                pass  # Curve was merged away
        # Try to find the merged successor by looking at all remaining curves
        # that have the same z-coordinate and bounding box.
        if len(valid_lines) < len(old_line_tags):
            # Some curves were merged — find replacements by matching bboxes.
            # getEntities(1) returns curves that survived dedup.
            all_curves = list(kernel.getEntities(1))
            all_curve_bboxes: dict[int, tuple] = {}
            for _, ctag in all_curves:
                with contextlib.suppress(Exception):
                    all_curve_bboxes[ctag] = kernel.getBoundingBox(1, ctag)
            for ltag in old_line_tags:
                if ltag in valid_lines:
                    continue
                try:
                    old_bbox = kernel.getBoundingBox(1, ltag)
                except Exception:
                    continue
                for ctag, bbox in all_curve_bboxes.items():
                    if ctag in valid_lines:
                        continue
                    if all(
                        abs(a - b) < 0.01 for a, b in zip(bbox, old_bbox, strict=True)
                    ):
                        valid_lines.append(ctag)
                        break
        tag_info["refinement_lines"] = sorted(set(valid_lines))

    # Build a single bbox lookup for all post-dedup volumes (avoids O(n²) calls).
    all_vols = kernel.getEntities(3)
    all_vol_bboxes: dict[int, tuple] = {}
    for _, vtag in all_vols:
        try:
            all_vol_bboxes[vtag] = kernel.getBoundingBox(3, vtag)
        except Exception:
            logger.debug("Could not get bbox for volume %d after dedup", vtag)

    # Re-identify via volumes by matching bounding boxes.
    for layer_name, bboxes in _via_bboxes.items():
        metal_tags[layer_name]["volumes"] = []
        for target_bbox in bboxes:
            for vtag, bbox in all_vol_bboxes.items():
                if all(
                    abs(a - b) < 0.01 for a, b in zip(bbox, target_bbox, strict=True)
                ):
                    metal_tags[layer_name]["volumes"].append(vtag)
                    break

    # Re-identify conductor volumes by bbox and update _conductor_volumes.
    # Without this, removeAllDuplicates()'s global renumbering makes every
    # original tag appear missing, so all conductors are silently dropped.
    for layer_name, bboxes in _conductor_bboxes.items():
        new_vol_tags = []
        for target_bbox in bboxes:
            for vtag, bbox in all_vol_bboxes.items():
                if all(
                    abs(a - b) < 0.01 for a, b in zip(bbox, target_bbox, strict=True)
                ):
                    new_vol_tags.append(vtag)
                    break
            else:
                logger.warning(
                    "Conductor volume on %s lost during dedup (no bbox match)",
                    layer_name,
                )
        _conductor_volumes[layer_name] = new_vol_tags

    # Extract shell surfaces from conductor volumes (now with correct post-dedup tags).
    current_vols = {t for _, t in all_vols}
    for layer_name, vol_tags in _conductor_volumes.items():
        for volumetag in vol_tags:
            if volumetag not in current_vols:
                logger.warning(
                    "Conductor volume %d on %s missing after bbox re-identification",
                    volumetag,
                    layer_name,
                )
                continue
            _, surfaceloops = kernel.getSurfaceLoops(volumetag)
            if surfaceloops:
                shell = [
                    tag
                    for tag in surfaceloops[0]
                    if not _face_on_plane(kernel, tag, symmetry_plane)
                ]
                metal_tags[layer_name]["volumes"].append((volumetag, shell))
            kernel.remove([(3, volumetag)])

    if _conductor_volumes:
        kernel.synchronize()

    # Store shaped-dielectric layer names for downstream classification.
    # Uses a reserved key that is skipped by consumers iterating per-layer.
    # TODO: smuggling a set[str] into metal_tags under a reserved key forces a
    # type-ignore here. Cleaner to return shaped_dielectric_names separately and
    # update the consumer in classify_* (see metal_tags.get("__shaped_dielectrics__")).
    metal_tags["__shaped_dielectrics__"] = shaped_dielectric_names  # ty: ignore[invalid-assignment]

    # Store pre-dedup PEC surface bboxes so the boolean pipeline can re-identify
    # merged planar-conductor surfaces by their geometry.
    if _pec_surface_bboxes:
        metal_tags["__pec_surface_bboxes__"] = _pec_surface_bboxes  # type: ignore[invalid-assignment]

    return metal_tags


def add_dielectrics(
    kernel,
    geometry: GeometryData,
    stack: LayerStack,
    margin_x: float,
    margin_y: float | None = None,
    air_margin: float = 0.0,
    airbox_margin_x: Margin | None = None,
    airbox_margin_y: Margin | None = None,
    airbox_z_above: float | None = None,
    airbox_z_below: float | None = None,
    symmetry_plane: SymmetryPlaneConfig | None = None,
) -> dict:
    """Add dielectric volumes to gmsh.

    All boxes are created at their exact geometric bounds.  Coincident
    faces and overlapping volumes are resolved later by
    ``run_boolean_pipeline``, which performs priority-based cuts and
    conformal fragmentation — no artificial offsets needed.

    Args:
        kernel: gmsh OCC kernel
        geometry: Extracted geometry data
        stack: LayerStack with dielectric definitions
        margin_x: X margin around design (um). Also used as Y margin
            when *margin_y* is not provided (backward compat).
        margin_y: Y margin around design (um). Defaults to margin_x.
        air_margin: Legacy isotropic extra margin for the surrounding
            airbox (um). Used as a fallback for all airbox directions.
        airbox_margin_x: Extra x-margin for the enclosing airbox (um): a
            number, or ``(low, high)`` for the -x and +x sides.
            Falls back to *air_margin* when None.
        airbox_margin_y: Extra y-margin for the enclosing airbox (um): a
            number, or ``(low, high)`` for the -y and +y sides.
            Falls back to *air_margin* when None.
        airbox_z_above: Extra +z margin for the enclosing airbox (um).
            Falls back to *air_margin* when None.
        airbox_z_below: Extra -z margin for the enclosing airbox (um).
            Falls back to *air_margin* when None.
        symmetry_plane: If set, boxes are cut at the plane (kept side only).

    Returns:
        Dict with material_name -> list of volume_tags
    """
    dielectric_tags: dict[str, list[int]] = {}
    regions = resolve_dielectric_regions(
        geometry,
        stack,
        margin_x,
        margin_y,
        air_margin,
        airbox_margin_x=airbox_margin_x,
        airbox_margin_y=airbox_margin_y,
        airbox_z_above=airbox_z_above,
        airbox_z_below=airbox_z_below,
        symmetry_plane=symmetry_plane,
    )

    for region in regions:
        box_tag = gmsh_utils.create_box(
            kernel,
            region.xmin,
            region.ymin,
            region.zmin,
            region.xmax,
            region.ymax,
            region.zmax,
        )
        dielectric_tags.setdefault(region.material, []).append(box_tag)

    kernel.synchronize()

    return dielectric_tags


def resolve_mesh_domain_bounds(
    geometry: GeometryData,
    stack: LayerStack,
    *,
    margin_x: float,
    margin_y: float | None = None,
    air_margin: float = 0.0,
    airbox_margin_x: Margin | None = None,
    airbox_margin_y: Margin | None = None,
    airbox_z_above: float | None = None,
    airbox_z_below: float | None = None,
    symmetry_plane: SymmetryPlaneConfig | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Resolve outer mesh-domain bounds (including explicit airbox when used).

    With a *symmetry_plane*, the full-model bounds are cut at the plane. A
    plane outside the domain raises ``ValueError``.
    """
    bounds = _resolve_full_domain_bounds(
        geometry,
        stack,
        margin_x=margin_x,
        margin_y=margin_y,
        air_margin=air_margin,
        airbox_margin_x=airbox_margin_x,
        airbox_margin_y=airbox_margin_y,
        airbox_z_above=airbox_z_above,
        airbox_z_below=airbox_z_below,
    )
    if symmetry_plane is None:
        return bounds

    xmin, ymin, zmin, xmax, ymax, zmax = bounds
    if symmetry_plane.axis == "x":
        check_plane_inside_domain(xmin, xmax, symmetry_plane)
        xmin, xmax = clamp_extent(xmin, xmax, symmetry_plane)
    else:
        check_plane_inside_domain(ymin, ymax, symmetry_plane)
        ymin, ymax = clamp_extent(ymin, ymax, symmetry_plane)
    return (xmin, ymin, zmin, xmax, ymax, zmax)


def _resolve_full_domain_bounds(
    geometry: GeometryData,
    stack: LayerStack,
    *,
    margin_x: float,
    margin_y: float | None,
    air_margin: float,
    airbox_margin_x: Margin | None,
    airbox_margin_y: Margin | None,
    airbox_z_above: float | None,
    airbox_z_below: float | None,
) -> tuple[float, float, float, float, float, float]:
    """Resolve the uncut outer mesh-domain bounds."""
    if margin_y is None:
        margin_y = margin_x

    if airbox_margin_x is None:
        airbox_margin_x = air_margin
    if airbox_margin_y is None:
        airbox_margin_y = air_margin
    if airbox_z_above is None:
        airbox_z_above = air_margin
    if airbox_z_below is None:
        airbox_z_below = air_margin
    ax_low, ax_high = as_margin_pair(airbox_margin_x)
    ay_low, ay_high = as_margin_pair(airbox_margin_y)

    xmin0, ymin0, xmax0, ymax0 = geometry.bbox
    xmin_air = xmin0 - margin_x
    ymin_air = ymin0 - margin_y
    xmax_air = xmax0 + margin_x
    ymax_air = ymax0 + margin_y

    use_airbox = any(
        m > 0.0
        for m in (
            ax_low,
            ax_high,
            ay_low,
            ay_high,
            airbox_z_above,
            airbox_z_below,
        )
    )

    # Derive the stack z-envelope from the SAME rule used to build the mesh
    # volumes. Adding raw layer extents here can place a max_size port outside
    # the actual meshed domain when a layer extends beyond the dielectric
    # envelope (e.g. gpdk ``box``/``undercut`` at z=-3 vs ``oxide`` at z=-2).
    # The port surface then has orphan boundary faces and Palace aborts with
    # "MFEM abort: (r,c,f) = ...".
    z_min_all, z_max_all = _resolve_stack_z_extent(stack, use_airbox)

    if not (math.isfinite(z_min_all) and math.isfinite(z_max_all)):
        raise ValueError("Cannot resolve stack z extents for domain bounds")

    if use_airbox:
        return (
            xmin_air - ax_low,
            ymin_air - ay_low,
            z_min_all - airbox_z_below,
            xmax_air + ax_high,
            ymax_air + ay_high,
            z_max_all + airbox_z_above,
        )

    return (xmin_air, ymin_air, z_min_all, xmax_air, ymax_air, z_max_all)


def add_patterned_dielectrics(
    kernel,
    geometry: GeometryData,
    stack: LayerStack,
    min_volume_thickness: float = 0.05,
    curve_fit_mode: Literal["line", "spline", "bspline"] = "line",
    curve_fit_layers: list[str] | None = None,
    curve_fit_tolerance_um: float = 0.0,
    curve_fit_min_points: int = 8,
    curve_fit_corner_angle_deg: float = 45.0,
) -> dict[str, list[int]]:
    """Add patterned dielectric volumes from stack dielectric layers.

    This extrudes component polygons for stack layers classified as
    ``dielectric`` so patterned optical/routing cores become explicit
    3D dielectric regions in the boolean pipeline.

    Args:
        kernel: gmsh OCC kernel
        geometry: Extracted geometry data
        stack: LayerStack with layer definitions
        min_volume_thickness: Skip very thin dielectric layers that cannot
            be robustly meshed as 3D volumes.
        curve_fit_mode: Boundary curve mode for selected layers.
        curve_fit_layers: Layer names where spline/bspline fitting is allowed.
        curve_fit_tolerance_um: Point merge tolerance before curve fitting.
        curve_fit_min_points: Minimum contour points to attempt curve fitting.
        curve_fit_corner_angle_deg: Turn-angle threshold for corner detection
            during spline/bspline segmentation.

    Returns:
        Dict mapping dielectric layer name -> list of volume tags.
    """
    patterned_tags: dict[str, list[int]] = {}
    curve_layers = set(curve_fit_layers or [])

    # Shaped dielectric layers are already extruded by ``add_metals`` and
    # tracked via ``metal_tags["__shaped_dielectrics__"]``. Re-extruding them
    # here would create overlapping volumes with duplicate ``Entity`` names,
    # which collide in ``build_entities`` / ``assign_physical_groups`` and
    # cause the layer to drop out of ``groups["volumes"]``.
    shaped_dielectric_names = _detect_shaped_dielectric_layers(geometry, stack)

    polygons_by_layer: dict[int, list[tuple[list[float], list[float], list]]] = {}
    for layernum, pts_x, pts_y, holes in geometry.polygons:
        polygons_by_layer.setdefault(layernum, []).append((pts_x, pts_y, holes))

    for layernum, polys in polygons_by_layer.items():
        layer_info = get_layer_info(stack, layernum)
        if layer_info is None or layer_info["type"] != "dielectric":
            continue

        layer_name = layer_info["name"]
        if layer_name in shaped_dielectric_names:
            continue

        # Skip dielectric layers already covered by bulk dielectric boxes
        # from stack.dielectrics. Re-extruding them would create overlapping
        # volumes that get consumed in the boolean pipeline, causing the
        # intended bulk material groups to disappear.
        layer_obj = stack.layers.get(layer_name)
        if layer_obj is not None and _is_covered_by_dielectric_box(layer_obj, stack):
            continue

        zmin = layer_info["zmin"]
        thickness = layer_info["thickness"]

        if thickness <= 0 or thickness < min_volume_thickness:
            logger.debug(
                "Skipping patterned dielectric layer '%s' with thickness %.3f um",
                layer_name,
                thickness,
            )
            continue

        surfaces = []
        surface_loop_mode = (
            curve_fit_mode
            if curve_fit_mode != "line" and layer_name in curve_layers
            else "line"
        )
        for pts_x, pts_y, holes in polys:
            surfacetag = gmsh_utils.create_polygon_surface(
                kernel,
                pts_x,
                pts_y,
                zmin,
                holes=holes,
                loop_mode=surface_loop_mode,
                fit_tolerance_um=curve_fit_tolerance_um,
                min_points_for_curve_fit=curve_fit_min_points,
                corner_turn_threshold_deg=curve_fit_corner_angle_deg,
            )
            if surfacetag is not None:
                surfaces.append(surfacetag)

        if not surfaces:
            continue

        if len(surfaces) > 1:
            dimtags = [(2, s) for s in surfaces]
            fused, _ = kernel.fuse(
                [dimtags[0]],
                dimtags[1:],
                removeObject=True,
                removeTool=True,
            )
            kernel.synchronize()
            surfaces = [t for d, t in fused if d == 2]

        volumes = []
        for surfacetag in surfaces:
            result = kernel.extrude([(2, surfacetag)], 0, 0, thickness)
            volumes.append(result[1][1])

        if volumes:
            patterned_tags.setdefault(layer_name, []).extend(volumes)

    kernel.synchronize()
    return patterned_tags


def extract_pec_polygons(
    component,
    gds_layer: tuple[int, int],
    symmetry_plane: SymmetryPlaneConfig | None = None,
) -> list:
    """Extract polygons from an arbitrary GDS layer on a component.

    Uses the same klayout polygon parsing pattern as ``extract_geometry()``.

    Args:
        component: gdsfactory Component
        gds_layer: GDS layer tuple (layer, datatype) to extract polygons from
        symmetry_plane: If set, polygons are clipped to the kept side and the
            layer is checked for mirror symmetry.

    Returns:
        List of (pts_x, pts_y, holes) tuples in microns
    """
    layout = component.kcl.layout
    dbu = layout.dbu
    if symmetry_plane is not None:
        plane_position_dbu(symmetry_plane, dbu=dbu)
    polygons_by_index = component.get_polygons(layers=list(layout.layer_indexes()))

    index_to_gds = {}
    for layer_index in layout.layer_indexes():
        if layout.is_valid_layer(layer_index):
            info = layout.get_info(layer_index)
            index_to_gds[layer_index] = (info.layer, info.datatype)

    result = []
    full_region = kdb.Region()
    for layer_index, polys in polygons_by_index.items():
        if index_to_gds.get(layer_index) != gds_layer:
            continue
        for poly in polys:
            parsed = _parse_klayout_polygon(poly, dbu)
            if parsed is None:
                continue
            if symmetry_plane is None:
                result.append(parsed)
                continue
            full_region.insert(poly)
            result.extend(
                p
                for piece in clip_polygon(poly, symmetry_plane, dbu=dbu)
                if (p := _parse_klayout_polygon(piece, dbu)) is not None
            )

    if symmetry_plane is not None:
        _verify_symmetry({gds_layer: full_region}, symmetry_plane, dbu)

    return result


def add_pec_blocks(
    kernel,
    component,
    pec_configs: list[PECBlockConfig],
    stack: LayerStack,
    symmetry_plane: SymmetryPlaneConfig | None = None,
) -> dict:
    """Add PEC block geometries to gmsh.

    For each PEC config:
    1. Extract polygons from the specified GDS layer
    2. Create surfaces at ``from_layer.zmin``
    3. Fuse overlapping surfaces
    4. Extrude to ``to_layer.zmax - from_layer.zmin``
    5. Remove volumes but keep shell surfaces
    6. Classify shells as xy/z using ``is_vertical_surface()``

    Args:
        kernel: gmsh OCC kernel
        component: gdsfactory Component
        pec_configs: List of PECBlockConfig objects
        stack: LayerStack with layer definitions
        symmetry_plane: If set, polygons are clipped to the kept side and
            shell faces lying on the plane are not returned.

    Returns:
        Dict: ``{"pec_block_0": {"surfaces_xy": [...], "surfaces_z": [...]}, ...}``
    """
    pec_block_tags: dict[str, dict[str, list[int]]] = {}

    for idx, cfg in enumerate(pec_configs):
        block_name = f"pec_block_{idx}"
        from_layer = stack.layers.get(cfg.from_layer)
        to_layer = stack.layers.get(cfg.to_layer)
        if from_layer is None or to_layer is None:
            continue

        polys = extract_pec_polygons(component, cfg.gds_layer, symmetry_plane)
        if not polys:
            continue

        zmin = from_layer.zmin
        height = to_layer.zmax - from_layer.zmin

        # Create surfaces for each polygon
        surfaces = []
        for pts_x, pts_y, holes in polys:
            surfacetag = gmsh_utils.create_polygon_surface(
                kernel, pts_x, pts_y, zmin, holes=holes
            )
            if surfacetag is not None:
                surfaces.append(surfacetag)

        if not surfaces:
            continue

        # Fuse overlapping surfaces
        if len(surfaces) > 1:
            dimtags = [(2, s) for s in surfaces]
            fused, _ = kernel.fuse(
                [dimtags[0]],
                dimtags[1:],
                removeObject=True,
                removeTool=True,
            )
            kernel.synchronize()
            surfaces = [t for d, t in fused if d == 2]

        # Extrude to create volumes
        volumes = []
        for surfacetag in surfaces:
            result = kernel.extrude([(2, surfacetag)], 0, 0, height)
            volumetag = result[1][1]
            volumes.append(volumetag)

        kernel.removeAllDuplicates()
        kernel.synchronize()

        # Extract shell surfaces and classify as xy/z
        xy_tags: list[int] = []
        z_tags: list[int] = []
        for volumetag in volumes:
            _, surfaceloops = kernel.getSurfaceLoops(volumetag)
            if surfaceloops:
                for tag in surfaceloops[0]:
                    if _face_on_plane(kernel, tag, symmetry_plane):
                        continue
                    if gmsh_utils.is_vertical_surface(tag):
                        z_tags.append(tag)
                    else:
                        xy_tags.append(tag)
            kernel.remove([(3, volumetag)])

        kernel.synchronize()

        pec_block_tags[block_name] = {
            "surfaces_xy": xy_tags,
            "surfaces_z": z_tags,
        }

    return pec_block_tags


def build_entities(
    metal_tags: dict,
    dielectric_tags: dict,
    patterned_dielectric_tags: dict | None,
    port_tags: dict,
    port_info: list,
    pec_block_tags: dict | None = None,
    stack: LayerStack | None = None,
) -> list[gmsh_utils.Entity]:
    """Convert geometry tag dicts into Entity objects for the boolean pipeline.

    Mesh-order convention (lower = higher priority, gets cut first):
        0  - conductor (2D PEC) surfaces and PEC block surfaces
        1  - via volumes (3D, higher priority than dielectrics) and port surfaces
        2  - patterned dielectric volumes from stack layers
        3  - background dielectric boxes (non-airbox volumes)
        4  - airbox volume (lowest priority, carved by everything else)

    Args:
        metal_tags: from ``add_metals()``
        dielectric_tags: from ``add_dielectrics()``
        patterned_dielectric_tags: from ``add_patterned_dielectrics()``
        port_tags: from ``add_ports()``
        port_info: metadata list from ``add_ports()``
        pec_block_tags: from ``add_pec_blocks()``, optional
        stack: LayerStack for distinguishing via vs conductor vs shaped
            dielectric layers

    Returns:
        List of Entity objects ready for ``run_boolean_pipeline()``.
    """
    Entity = gmsh_utils.Entity
    entities: list[gmsh_utils.Entity] = []

    # Build set of via and shaped-dielectric layer names for quick lookup
    via_layers: set[str] = set()
    shaped_dielectric_layers: set[str] = set()
    if stack:
        via_layers = {
            n for n, layer in stack.layers.items() if layer.layer_type == "via"
        }
    _shaped_meta = metal_tags.get("__shaped_dielectrics__")
    if isinstance(_shaped_meta, set):
        shaped_dielectric_layers = _shaped_meta

    # --- Conductors, vias, and shaped dielectrics ---
    for layer_name, tag_info in metal_tags.items():
        if layer_name.startswith("__") and layer_name.endswith("__"):
            continue

        is_via = layer_name in via_layers
        is_shaped_dielectric = layer_name in shaped_dielectric_layers

        # PEC / zero-thickness surfaces
        if tag_info.get("surfaces_xy"):
            # Via PEC surfaces get higher priority (lower mesh_order) so they
            # are processed first and survive boolean cuts against conductor
            # shell surfaces that sit at the same z-height.
            pec_mesh_order = -1 if is_via else 0
            entities.append(
                Entity(
                    name=f"{layer_name}_pec",
                    dim=2,
                    mesh_order=pec_mesh_order,
                    tags=tag_info["surfaces_xy"],
                )
            )

        if tag_info.get("volumes"):
            if is_via:
                # Via volumes: 3D entities, higher priority than dielectrics
                via_vol_tags = [
                    item for item in tag_info["volumes"] if isinstance(item, int)
                ]
                if via_vol_tags:
                    entities.append(
                        Entity(
                            name=layer_name,
                            dim=3,
                            mesh_order=1,
                            tags=via_vol_tags,
                        )
                    )
            elif is_shaped_dielectric:
                # Shaped dielectric volumes: 3D entities with same priority as
                # vias so they carve out of surrounding dielectric boxes.
                shaped_vol_tags = [
                    item for item in tag_info["volumes"] if isinstance(item, int)
                ]
                if shaped_vol_tags:
                    entities.append(
                        Entity(
                            name=layer_name,
                            dim=3,
                            mesh_order=1,
                            tags=shaped_vol_tags,
                        )
                    )
            else:
                # Volumetric conductors: shell surfaces (volume already removed)
                xy_tags = []
                z_tags = []
                for item in tag_info["volumes"]:
                    if isinstance(item, tuple):
                        _volumetag, surface_tags = item
                        for tag in surface_tags:
                            if gmsh_utils.is_vertical_surface(tag):
                                z_tags.append(tag)
                            else:
                                xy_tags.append(tag)
                if xy_tags:
                    entities.append(
                        Entity(
                            name=f"{layer_name}_xy",
                            dim=2,
                            mesh_order=0,
                            tags=xy_tags,
                        )
                    )
                if z_tags:
                    entities.append(
                        Entity(
                            name=f"{layer_name}_z",
                            dim=2,
                            mesh_order=0,
                            tags=z_tags,
                        )
                    )

    # --- PEC block surfaces (dim=2, highest priority) ---
    if pec_block_tags:
        for block_name, tag_info in pec_block_tags.items():
            if tag_info["surfaces_xy"]:
                entities.append(
                    Entity(
                        name=f"{block_name}_xy",
                        dim=2,
                        mesh_order=0,
                        tags=tag_info["surfaces_xy"],
                    )
                )
            if tag_info["surfaces_z"]:
                entities.append(
                    Entity(
                        name=f"{block_name}_z",
                        dim=2,
                        mesh_order=0,
                        tags=tag_info["surfaces_z"],
                    )
                )

    # --- Port surfaces (dim=2) ---
    for port_name, surf_tags in port_tags.items():
        port_num = int(port_name[1:])
        info = next(
            (p for p in port_info if p["portnumber"] == port_num),
            None,
        )
        if info and info.get("type") == "cpw":
            # One entity per CPW element
            for i, tag in enumerate(surf_tags):
                entities.append(
                    Entity(
                        name=f"{port_name}_E{i}",
                        dim=2,
                        mesh_order=-1,
                        tags=[tag],
                    )
                )
        else:
            entities.append(
                Entity(
                    name=port_name,
                    dim=2,
                    mesh_order=-1,
                    tags=surf_tags,
                )
            )

    # --- Dielectric volumes (dim=3) ---
    if patterned_dielectric_tags:
        for layer_name, vol_tags in patterned_dielectric_tags.items():
            entities.append(
                Entity(
                    name=layer_name,
                    dim=3,
                    mesh_order=2,
                    tags=vol_tags,
                )
            )

    patterned_names = set(patterned_dielectric_tags or {})
    for material, vol_tags in dielectric_tags.items():
        # If a patterned dielectric entity already uses this name, prefer the
        # patterned volume entity to avoid name collisions in group assignment.
        entity_name = "air" if material == "airbox" else str(material)
        if entity_name in patterned_names:
            continue
        order = 4 if entity_name == "air" else 3
        entities.append(
            Entity(
                name=entity_name,
                dim=3,
                mesh_order=order,
                tags=vol_tags,
            )
        )

    return entities


_CPW_HINT = (
    "Use a single-element lumped port on the kept gap instead (the equivalent "
    "resistance is 2*R_cpw; verify Palace's multi-element convention first)."
)


def _check_port_extent(
    port: PalacePort,
    plane: SymmetryPlaneConfig | None,
    xrange: tuple[float, float],
    yrange: tuple[float, float],
    *,
    allow_clip: bool = False,
    hint: str = "",
) -> str | None:
    """Classify a port element against the symmetry plane.

    Args:
        port: Port being built (for error messages).
        plane: Symmetry plane, or None.
        xrange: ``(xmin, xmax)`` of the element in um.
        yrange: ``(ymin, ymax)`` of the element in um.
        allow_clip: Allow a straddling element (it is clipped by the caller).
        hint: Extra text appended to the straddle error.

    Returns:
        None without a plane, else the interval class (``"kept"``,
        ``"touches"`` or ``"straddles"`` when *allow_clip* is set).

    Raises:
        ValueError: For elements in the removed half, in the plane, or
            straddling it when *allow_clip* is false.
    """
    if plane is None:
        return None
    lo, hi = xrange if plane.axis == "x" else yrange
    cls = classify_interval(lo, hi, plane, SYMMETRY_TOL)
    where = f"{plane.axis}={plane.position}"
    if cls in ("removed", "in_plane"):
        raise ValueError(
            f"Port '{port.name}' lies in the removed half of the symmetry plane "
            f"{where} (or in the plane); configure only kept-side ports"
        )
    if cls == "straddles" and not allow_clip:
        raise ValueError(
            f"Port '{port.name}' straddles the symmetry plane {where}. {hint}".rstrip()
        )
    if cls == "touches" and not allow_clip:
        logger.warning("Port '%s' touches the symmetry plane %s", port.name, where)
    return cls


WavePortFace = tuple[float, float, float, float, float, float]
"""``(xmin, ymin, zmin, xmax, ymax, zmax)`` of a wave-port face in um."""

UNBOUNDED_DOMAIN: WavePortFace = (
    -math.inf,
    -math.inf,
    -math.inf,
    math.inf,
    math.inf,
    math.inf,
)
"""Domain bounds for building wave-port faces before the margins are known: a
``max_size`` port then spans the whole side, which is what it does in any
domain."""

WAVE_PORT_FACE_TOL_UM = 1e-6
"""Two wave-port faces closer than this are in one plane, and an overlap has to
be longer than this in both directions of the plane to count."""


def wave_port_face(
    port: PalacePort,
    stack: LayerStack,
    target_layer: Layer,
    *,
    domain_bbox: tuple[float, float, float, float] | None = None,
    domain_bounds: WavePortFace | None = None,
    symmetry_plane: SymmetryPlaneConfig | None = None,
) -> tuple[WavePortFace, bool, bool]:
    """Build the rectangle :func:`add_ports` meshes for one wave port.

    This is the single place that sizes a wave-port face (z envelope, lateral
    extent, ``max_size``, margins, symmetry-plane clipping), so validation and
    meshing agree on what the face is.

    Args:
        port: The wave port.
        stack: Layer stack.
        target_layer: The stack layer of ``port.layer``.
        domain_bbox: ``(xmin, ymin, xmax, ymax)`` of the domain; used by a
            ``max_size`` port when ``domain_bounds`` is not given.
        domain_bounds: ``(xmin, ymin, zmin, xmax, ymax, zmax)`` of the domain.
        symmetry_plane: Symmetry plane the face is clipped to, or None.

    Returns:
        ``((xmin, ymin, zmin, xmax, ymax, zmax), is_y_axis, cut_by_plane)``:
        the face in um, whether it lies across the y axis (a sheet of constant
        y), and whether the symmetry plane cut it.

    Raises:
        ValueError: For a ``max_size`` port without domain bounds, or a face in
            the removed half of the symmetry plane.
    """
    x, y = port.center
    hw = port.width / 2
    zmin = target_layer.zmin
    zmax = target_layer.zmax

    # Build a robust z-envelope for waveports. When synthetic
    # dielectric boxes are disabled, stack.get_z_range() can miss
    # patterned core levels; include layer extents as well.
    layer_zmin, layer_zmax = stack.get_z_range()
    if stack.layers:
        zmin_layers = min(layer.zmin for layer in stack.layers.values())
        zmax_layers = max(layer.zmax for layer in stack.layers.values())
        layer_zmin = min(layer_zmin, zmin_layers)
        layer_zmax = max(layer_zmax, zmax_layers)

    if port.max_size and domain_bounds is not None:
        # Fill the full 3D simulation domain.
        _, _, zmin, _, _, zmax = domain_bounds
    elif port.max_size:
        # Backward-compatible fallback when 3D bounds are unavailable.
        zmin = layer_zmin
        zmax = layer_zmax
    else:
        zmin = zmin - port.z_margin
        zmax = zmax + port.z_margin
        zmin = max(zmin, layer_zmin)
        zmax = min(zmax, layer_zmax)
        # Stack layers can reach past the meshed domain; a port
        # face outside it has no volume to attach to.
        if domain_bounds is not None:
            zmin = max(zmin, domain_bounds[2])
            zmax = min(zmax, domain_bounds[5])

    # Guard against inverted/degenerate z extents.
    if zmax <= zmin:
        z_center = target_layer.zmin + 0.5 * target_layer.thickness
        z_half = max(port.z_margin, 0.01)
        zmin = z_center - z_half
        zmax = z_center + z_half

    angle = port.orientation % 360
    is_y_axis = 45 <= angle < 135 or 225 <= angle < 315

    if port.max_size:
        if domain_bounds is not None:
            dom_xmin, dom_ymin, _, dom_xmax, dom_ymax, _ = domain_bounds
        elif domain_bbox is not None:
            dom_xmin, dom_ymin, dom_xmax, dom_ymax = domain_bbox
        else:
            raise ValueError(
                f"Port '{port.name}' has max_size=True but "
                "domain bounds were not provided to add_ports()"
            )
        if is_y_axis:
            xmin = dom_xmin
            xmax = dom_xmax
            ymin = y
            ymax = y
        else:
            xmin = x
            xmax = x
            ymin = dom_ymin
            ymax = dom_ymax
    elif is_y_axis:
        xmin = x - hw - port.lateral_margin
        xmax = x + hw + port.lateral_margin
        ymin = y
        ymax = y
    else:
        xmin = x
        xmax = x
        ymin = y - hw - port.lateral_margin
        ymax = y + hw + port.lateral_margin

    cut_by_plane = False
    if symmetry_plane is not None:
        cls = _check_port_extent(
            port,
            symmetry_plane,
            (xmin, xmax),
            (ymin, ymax),
            allow_clip=True,
        )
        cut_by_plane = cls == "straddles"
        xmin, ymin, xmax, ymax = clamp_xy_bounds(
            (xmin, ymin, xmax, ymax), symmetry_plane
        )

    return (xmin, ymin, zmin, xmax, ymax, zmax), is_y_axis, cut_by_plane


def _flat_axis(face: WavePortFace, tol: float) -> int | None:
    """0 for a sheet of constant x, 1 for constant y, None for anything else."""
    dx = face[3] - face[0]
    dy = face[4] - face[1]
    if dx <= tol < dy:
        return 0
    if dy <= tol < dx:
        return 1
    return None


def wave_port_faces_overlap(
    first: WavePortFace,
    second: WavePortFace,
    tol: float = WAVE_PORT_FACE_TOL_UM,
) -> bool:
    """Whether two wave-port faces share area.

    Faces are vertical sheets. They overlap when they lie in one plane and
    overlap by more than ``tol`` both along the plane and in z. Faces that only
    touch along an edge, or that cross in perpendicular planes, do not overlap.
    """
    axis = _flat_axis(first, tol)
    if axis is None or axis != _flat_axis(second, tol):
        return False
    if abs(first[axis] - second[axis]) > tol:
        return False
    along = 1 - axis  # the other horizontal axis: y for a sheet of constant x
    for low, high in ((along, along + 3), (2, 5)):
        if min(first[high], second[high]) - max(first[low], second[low]) <= tol:
            return False
    return True


def overlapping_wave_ports(
    ports: Iterable[PalacePort],
    stack: LayerStack,
    *,
    domain_bbox: tuple[float, float, float, float] | None = None,
    domain_bounds: WavePortFace | None = None,
    symmetry_plane: SymmetryPlaneConfig | None = None,
) -> list[tuple[str, str]]:
    """Return the pairs of wave ports whose generated faces overlap.

    Each wave port gets the face :func:`add_ports` would mesh for it. Where
    two faces overlap, the boolean pass merges them into one surface, one of
    the two ports ends up without a surface and ``write_config()`` emits no
    ``WavePort`` entry for it.

    Args:
        ports: The ports of the simulation; only single-element wave ports on
            a layer of the stack are looked at, as in :func:`add_ports`.
        stack: Layer stack.
        domain_bbox: See :func:`wave_port_face`.
        domain_bounds: See :func:`wave_port_face`; ``UNBOUNDED_DOMAIN`` when
            the domain is not known yet.
        symmetry_plane: See :func:`wave_port_face`.

    Returns:
        ``(name, name)`` pairs in port order.
    """
    faces: list[tuple[str, WavePortFace]] = []
    for port in ports:
        if port.port_type != PortType.WAVEPORT or port.multi_element:
            continue
        target_layer = stack.layers.get(port.layer) if port.layer else None
        if target_layer is None:
            continue
        face, _, _ = wave_port_face(
            port,
            stack,
            target_layer,
            domain_bbox=domain_bbox,
            domain_bounds=domain_bounds,
            symmetry_plane=symmetry_plane,
        )
        faces.append((port.name, face))
    return [
        (first_name, second_name)
        for (first_name, first), (second_name, second) in itertools.combinations(
            faces, 2
        )
        if wave_port_faces_overlap(first, second)
    ]


def wave_port_overlap_message(first: str, second: str) -> str:
    """The error text for two wave ports with overlapping faces."""
    return (
        f"Wave ports {first!r} and {second!r} generate overlapping faces (a "
        "max_size port spans the whole domain side, and margins widen a face). "
        "Palace needs a separate surface per wave port; with overlapping faces "
        "meshing leaves one port without a surface and writes no WavePort entry "
        "for it. Move the ports apart or drop max_size / lateral_margin / "
        "z_margin so the faces do not overlap; to follow several modes on one "
        "face use add_multimode_wave_port()."
    )


def same_surface_pairs(
    ports: Iterable[PalacePort],
    stack: LayerStack,
) -> list[tuple[str, str]]:
    """Return the pairs of wave ports that would share one surface.

    :func:`same_face_pairs` looks at the centre and the orientation only. Two
    ports there on layers that do not overlap in z still get two rectangles
    (see :func:`wave_port_face`, which sizes the z extent from the layer, the
    margins and ``max_size``), so they are two surfaces and not a conflict.

    The candidates from the face rule lie in one plane around one centre, so
    their rectangles differ in their z extent; a candidate is dropped when the
    two z extents overlap by no more than ``WAVE_PORT_FACE_TOL_UM``, which is
    the z test of :func:`wave_port_faces_overlap`. The faces are built with an
    unbounded domain, as :func:`overlapping_wave_ports` is used before the
    margins of the domain are known. A candidate the mesher cannot size (a
    multi-element port, or a layer that is not in the stack) is kept, so the
    face rule alone decides for it.

    Args:
        ports: The ports of the simulation; only wave ports are looked at.
        stack: Layer stack.

    Returns:
        ``(name, name)`` pairs in port order.
    """
    wave = [port for port in ports if port.port_type == PortType.WAVEPORT]
    candidates = same_face_pairs(
        (
            port.name,
            (float(port.center[0]), float(port.center[1])),
            float(port.orientation or 0.0),
        )
        for port in wave
    )
    if not candidates:
        return []
    z_extent: dict[str, tuple[float, float]] = {}
    for port in wave:
        target_layer = stack.layers.get(port.layer) if port.layer else None
        if port.multi_element or target_layer is None:
            continue
        face, _, _ = wave_port_face(
            port, stack, target_layer, domain_bounds=UNBOUNDED_DOMAIN
        )
        z_extent[port.name] = (face[2], face[5])

    def separate(first: str, second: str) -> bool:
        if first not in z_extent or second not in z_extent:
            return False
        (low_a, high_a), (low_b, high_b) = z_extent[first], z_extent[second]
        return min(high_a, high_b) - max(low_a, low_b) <= WAVE_PORT_FACE_TOL_UM

    return [pair for pair in candidates if not separate(*pair)]


def add_ports(
    kernel,
    ports: list[PalacePort],
    stack: LayerStack,
    domain_bbox: tuple[float, float, float, float] | None = None,
    domain_bounds: tuple[float, float, float, float, float, float] | None = None,
    symmetry_plane: SymmetryPlaneConfig | None = None,
) -> tuple[dict, list]:
    """Add port surfaces to gmsh.

    Args:
        kernel: gmsh OCC kernel
        ports: List of PalacePort objects (single or multi-element)
        stack: Layer stack
        domain_bbox: (xmin, ymin, xmax, ymax) of the simulation domain
            (geometry bbox with margin applied). Required when any port
            has ``max_size=True``.
        domain_bounds: (xmin, ymin, zmin, xmax, ymax, zmax) of the outer
            simulation domain. When provided, ``max_size=True`` waveports
            are clipped to this exact 3D domain envelope.

    Returns:
        (port_tags dict, port_info list)

    For single-element ports: port_tags["P{num}"] = [surface_tag]
    For multi-element ports: port_tags["P{num}"] = [surface_tag, surface_tag, ...]
    """
    from gsim.palace.ports.config import PortGeometry

    port_tags = {}  # "P{num}" -> [surface_tag(s)]
    port_info = []
    port_num = 1

    if overlaps := overlapping_wave_ports(
        ports,
        stack,
        domain_bbox=domain_bbox,
        domain_bounds=domain_bounds,
        symmetry_plane=symmetry_plane,
    ):
        raise ValueError(
            "\n".join(
                wave_port_overlap_message(first, second) for first, second in overlaps
            )
        )

    for port in ports:
        if port.multi_element:
            if port.centers is None or port.directions is None:
                continue

            if port.geometry == PortGeometry.EDGE:
                # Two-terminal EDGE port: one vertical surface per conductor face
                if port.layer is None:
                    continue
                target_layer = stack.layers.get(port.layer)
                if target_layer is None:
                    continue

                zmin = port.zmin
                zmax = port.zmax
                hw = port.width / 2

                surfaces = []
                for i, (cx, cy) in enumerate(port.centers):
                    # "+X"/"-X" -> sheet at constant x; "+Y"/"-Y" -> constant y
                    d = port.directions[i].lstrip("+").lower()
                    is_x = d in ("x", "-x")
                    _check_port_extent(
                        port,
                        symmetry_plane,
                        (cx, cx) if is_x else (cx - hw, cx + hw),
                        (cy - hw, cy + hw) if is_x else (cy, cy),
                        hint=_CPW_HINT,
                    )
                    if is_x:
                        surf = gmsh_utils.create_port_rectangle(
                            kernel, cx, cy - hw, zmin, cx, cy + hw, zmax
                        )
                    else:
                        surf = gmsh_utils.create_port_rectangle(
                            kernel, cx - hw, cy, zmin, cx + hw, cy, zmax
                        )
                    surfaces.append(surf)

                port_tags[f"P{port_num}"] = surfaces
                port_info.append(
                    {
                        "portnumber": port_num,
                        "name": port.name,
                        "Z0": port.impedance,
                        "type": "two_terminal",
                        "elements": [
                            {"surface_idx": i, "direction": port.directions[i]}
                            for i in range(len(port.centers))
                        ],
                        "width": port.width,
                        "zmin": zmin,
                        "zmax": zmax,
                    }
                )

            else:
                # Multi-element inplane port (CPW)
                if port.layer is None:
                    continue
                target_layer = stack.layers.get(port.layer)
                if target_layer is None:
                    continue

                zmin = target_layer.zmin
                hw = port.width / 2
                hl = (port.length or port.width) / 2

                # Determine axis from orientation
                angle = port.orientation % 360
                is_y_axis = 45 <= angle < 135 or 225 <= angle < 315

                surfaces = []
                for cx, cy in port.centers:
                    hx, hy = (hw, hl) if is_y_axis else (hl, hw)
                    _check_port_extent(
                        port,
                        symmetry_plane,
                        (cx - hx, cx + hx),
                        (cy - hy, cy + hy),
                        hint=_CPW_HINT,
                    )
                    if is_y_axis:
                        surf = gmsh_utils.create_port_rectangle(
                            kernel, cx - hw, cy - hl, zmin, cx + hw, cy + hl, zmin
                        )
                    else:
                        surf = gmsh_utils.create_port_rectangle(
                            kernel, cx - hl, cy - hw, zmin, cx + hl, cy + hw, zmin
                        )
                    surfaces.append(surf)

                port_tags[f"P{port_num}"] = surfaces
                port_info.append(
                    {
                        "portnumber": port_num,
                        "name": port.name,
                        "Z0": port.impedance,
                        "type": "cpw",
                        "elements": [
                            {"surface_idx": i, "direction": port.directions[i]}
                            for i in range(len(port.centers))
                        ],
                        "width": port.width,
                        "length": port.length or port.width,
                        "zmin": zmin,
                        "zmax": zmin,
                    }
                )

        elif port.geometry == PortGeometry.GAP:
            x, y = port.center
            half_gap = port.width / 2
            along_x = port.direction in ("x", "-x")
            xmin, xmax = (x - half_gap, x + half_gap) if along_x else (x, x)
            ymin, ymax = (y, y) if along_x else (y - half_gap, y + half_gap)
            _check_port_extent(port, symmetry_plane, (xmin, xmax), (ymin, ymax))
            surface = gmsh_utils.create_port_rectangle(
                kernel, xmin, ymin, port.zmin, xmax, ymax, port.zmax
            )
            port_tags[f"P{port_num}"] = [surface]
            # A current source has no reference impedance.
            identity: dict[str, Any] = (
                {"type": "surface_current"}
                if port.port_type == PortType.SURFACE_CURRENT
                else {"Z0": port.impedance, "type": "lumped"}
            )
            port_info.append(
                {
                    "portnumber": port_num,
                    "name": port.name,
                    **identity,
                    "direction": port.direction.upper(),
                    "length": port.width,
                    "width": port.zmax - port.zmin,
                    "xmin": xmin,
                    "xmax": xmax,
                    "ymin": ymin,
                    "ymax": ymax,
                    "zmin": port.zmin,
                    "zmax": port.zmax,
                }
            )

        elif port.geometry in (PortGeometry.INTERLAYER, PortGeometry.VIA):
            # Interlayer port: vertical between two layers
            if port.from_layer is None or port.to_layer is None:
                continue
            from_layer = stack.layers.get(port.from_layer)
            to_layer = stack.layers.get(port.to_layer)
            if from_layer is None or to_layer is None:
                continue

            x, y = port.center
            hw = port.width / 2

            if from_layer.zmin < to_layer.zmin:
                zmin = from_layer.zmax
                zmax = to_layer.zmin
            else:
                zmin = to_layer.zmax
                zmax = from_layer.zmin

            along_x = port.direction in ("x", "-x")
            _check_port_extent(
                port,
                symmetry_plane,
                (x, x) if along_x else (x - hw, x + hw),
                (y - hw, y + hw) if along_x else (y, y),
            )

            # Create vertical port surface
            if port.direction in ("x", "-x"):
                surfacetag = gmsh_utils.create_port_rectangle(
                    kernel, x, y - hw, zmin, x, y + hw, zmax
                )
            else:
                surfacetag = gmsh_utils.create_port_rectangle(
                    kernel, x - hw, y, zmin, x + hw, y, zmax
                )

            port_tags[f"P{port_num}"] = [surfacetag]
            port_info.append(
                {
                    "portnumber": port_num,
                    "name": port.name,
                    "Z0": port.impedance,
                    "type": "via",
                    "direction": "Z",
                    "length": zmax - zmin,
                    "width": port.width,
                    "xmin": x - hw if port.direction in ("y", "-y") else x,
                    "xmax": x + hw if port.direction in ("y", "-y") else x,
                    "ymin": y - hw if port.direction in ("x", "-x") else y,
                    "ymax": y + hw if port.direction in ("x", "-x") else y,
                    "zmin": zmin,
                    "zmax": zmax,
                }
            )

        else:
            # Inplane port: horizontal on single layer
            if port.layer is None:
                continue
            target_layer = stack.layers.get(port.layer)
            if target_layer is None:
                continue

            x, y = port.center
            hw = port.width / 2
            zmin = target_layer.zmin
            zmax = target_layer.zmax

            if port.port_type == PortType.LUMPED:
                hl = (port.length or port.width) / 2
                hx, hy = (hl, hw) if port.direction in ("x", "-x") else (hw, hl)
                _check_port_extent(
                    port, symmetry_plane, (x - hx, x + hx), (y - hy, y + hy)
                )
                if port.direction in ("x", "-x"):
                    surfacetag = gmsh_utils.create_port_rectangle(
                        kernel, x - hl, y - hw, zmin, x + hl, y + hw, zmin
                    )
                    length = 2 * hl
                    width = port.width
                else:
                    surfacetag = gmsh_utils.create_port_rectangle(
                        kernel, x - hw, y - hl, zmin, x + hw, y + hl, zmin
                    )
                    length = port.width
                    width = 2 * hl

                port_tags[f"P{port_num}"] = [surfacetag]
                port_info.append(
                    {
                        "portnumber": port_num,
                        "name": port.name,
                        "Z0": port.impedance,
                        "type": "lumped",
                        "direction": port.direction.upper(),
                        "length": length,
                        "width": width,
                        "xmin": x - hl if port.direction in ("x", "-x") else x - hw,
                        "xmax": x + hl if port.direction in ("x", "-x") else x + hw,
                        "ymin": y - hw if port.direction in ("x", "-x") else y - hl,
                        "ymax": y + hw if port.direction in ("x", "-x") else y + hl,
                        "zmin": zmin,
                        "zmax": zmin,
                    }
                )
            else:
                (xmin, ymin, zmin, xmax, ymax, zmax), is_y_axis, cut_by_plane = (
                    wave_port_face(
                        port,
                        stack,
                        target_layer,
                        domain_bbox=domain_bbox,
                        domain_bounds=domain_bounds,
                        symmetry_plane=symmetry_plane,
                    )
                )
                surfacetag = gmsh_utils.create_port_rectangle(
                    kernel, xmin, ymin, zmin, xmax, ymax, zmax
                )
                port_tags[f"P{port_num}"] = [surfacetag]

                effective_width = xmax - xmin if is_y_axis else ymax - ymin

                port_info.append(
                    {
                        "portnumber": port_num,
                        "type": "waveport",
                        "width": effective_width,
                        "xmin": xmin,
                        "xmax": xmax,
                        "ymin": ymin,
                        "ymax": ymax,
                        "zmin": zmin,
                        "zmax": zmax,
                    }
                )
                if cut_by_plane:
                    port_info[-1]["cut_by_symmetry_plane"] = True
        port_num += 1

    kernel.synchronize()

    return port_tags, port_info


__all__ = [
    "UNBOUNDED_DOMAIN",
    "GeometryData",
    "WavePortFace",
    "add_dielectrics",
    "add_metals",
    "add_pec_blocks",
    "add_ports",
    "build_entities",
    "extract_geometry",
    "extract_pec_polygons",
    "get_layer_info",
    "get_layer_infos",
    "overlapping_wave_ports",
    "polygon_keys",
    "same_surface_pairs",
    "wave_port_face",
    "wave_port_faces_overlap",
    "wave_port_overlap_message",
]
