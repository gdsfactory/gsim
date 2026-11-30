"""femwell adapter on the shared native-2D cross-section mesh.

Loads the exact msh v2.2 mesh the BoundaryMode pipeline generates into
skfem/femwell, with two epsilon paths:

- **piecewise-constant**: every named 2D physical group gets the complex
  relative permittivity of its stack material at the target wavelength or
  frequency (:func:`epsilon_by_region`) — the configuration Palace can
  also express, used for cross-solver validation.
- **continuous**: carrier-derived eps(x, y) node values (e.g. from a
  :class:`gsim.tcad.results.CarrierMap` through
  :func:`gsim.common.carriers.permittivity_perturbation`) projected onto a
  piecewise-element basis (:func:`elementwise_epsilon`) — the configuration
  Palace cannot express.

Both epsilon paths are pure meshio/scipy functions testable without the
femwell runtime; only :func:`solve_modes` needs femwell/skfem installed
(``pip install 'gsim[femwell]'``).

What comes back from a solve is read here too: how much of a Mode's
field is left at the Window boundary (:func:`boundary_field_ratio`) or
outside a band of the Cross-section (:func:`field_fraction_outside`),
the current one conductor carries (:func:`electrode_current`) and the
Marks-Williams power-current impedance it implies
(:func:`z0_power_current`), the power-voltage and voltage-current
impedances that read the voltage along a path instead
(:func:`path_voltage`, :func:`z0_power_voltage`,
:func:`z0_voltage_current`), and — for an RF line — the one reading of a
selected Mode an RF line solve asks for: index, impedance and whether it is
the wall Mode (:func:`line_reading`). :func:`conductor_index_bound` reads, from the
permittivity a solve was given, the index above which a Mode lives inside a
conductor rather than on the line. A conductor is named to every
current integral the same way, as a
:class:`~gsim.common.modes.Conductor`.

The sign convention is ``exp(+i omega t)``: lossy media have
``Im(eps) < 0``.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import meshio
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.constants import epsilon_0 as EPS0  # noqa: N812
from scipy.constants import speed_of_light as C0  # noqa: N812

from gsim.common.interpolate import sample_at
from gsim.common.mesh_regions import (
    cell_blocks,
    group_names,
    group_tags,
    region_elements,
)
from gsim.common.modes import (
    Conductor,
    LineReading,
    wall_mode_from_currents,
)
from gsim.common.modes import z0_power_current as common_z0
from gsim.common.modes import z0_power_voltage as common_z0_pv
from gsim.common.modes import z0_voltage_current as common_z0_vi
from gsim.common.stack.materials import (
    MaterialProperties,
    ResolvedMaterial,
    _normalize_material_keys,
    region_material_map,
    resolve_stack_material,
)
from gsim.femwell.runtime import require_femwell, require_skfem

if TYPE_CHECKING:
    from gsim.common.stack.extractor import LayerStack

__all__ = [
    "boundary_facets_within",
    "boundary_field_ratio",
    "electrode_current",
    "elementwise_epsilon",
    "epsilon_by_region",
    "field_fraction_outside",
    "line_reading",
    "path_voltage",
    "solve_modes",
    "z0_power_current",
    "z0_power_voltage",
    "z0_voltage_current",
]


def _require_isotropic(
    resolved: ResolvedMaterial, *, region: str, material: str
) -> None:
    """Reject a material whose tensor components differ.

    The femwell adapter assigns one complex permittivity per region. A
    tensor with unequal components has no single value, and its axes are
    in the layout frame, not the cross-section frame, so picking one
    component would give a wrong result without warning.
    """
    for name in ("permittivity", "loss_tangent", "conductivity"):
        value = getattr(resolved, name)
        if isinstance(value, list) and len(set(value)) > 1:
            raise ValueError(
                f"Region '{region}' maps to material '{material}' with "
                f"anisotropic {name} {value}. The femwell adapter supports "
                "isotropic materials only: give a scalar value through "
                "`overrides` or the stack materials."
            )


def _complex_permittivity(
    resolved: ResolvedMaterial, *, frequency_hz: float
) -> complex:
    """Complex relative permittivity in the exp(+i omega t) convention."""
    eps_re = resolved.permittivity_scalar
    if eps_re is None:
        eps_re = 1.0
    loss_tangent = (
        resolved.loss_tangent_scalar
        if resolved.loss_tangent_scalar is not None
        else 0.0
    )
    sigma = (
        resolved.conductivity_scalar
        if resolved.conductivity_scalar is not None
        else 0.0
    )
    omega = 2.0 * np.pi * frequency_hz
    return complex(eps_re * (1.0 - 1j * loss_tangent) - 1j * sigma / (omega * EPS0))


def epsilon_by_region(
    mesh: meshio.Mesh | str | Path,
    stack: LayerStack,
    *,
    wavelength_um: float | None = None,
    frequency_hz: float | None = None,
    overrides: dict[str, MaterialProperties] | None = None,
) -> dict[str, complex]:
    """Resolve the complex permittivity of every 2D mesh region.

    Materials come from the stack's materials (the same database the
    Palace config generator uses), evaluated at the target wavelength or
    frequency, so both solvers see identical piecewise-constant epsilon.

    Args:
        mesh: The shared msh v2.2 mesh (path or loaded meshio mesh).
        stack: Layer stack the mesh was generated from (region-to-material
            mapping and material property source).
        wavelength_um: Target vacuum wavelength in um (optical).
        frequency_hz: Target frequency in Hz (RF). Exactly one of
            ``wavelength_um`` / ``frequency_hz`` must be given.
        overrides: Optional material-property overrides by material name.
            Names match the stack's materials ignoring case; if two
            overrides differ only in case the last one wins. A name that
            matches no region's material warns once, listing the names
            in use.

    Returns:
        ``{region_name: complex_relative_permittivity}`` for every dim-2
        physical group (``exp(+i omega t)``: lossy means ``Im < 0``).
    """
    if (wavelength_um is None) == (frequency_hz is None):
        raise ValueError("Give exactly one of wavelength_um or frequency_hz.")
    if wavelength_um is not None:
        frequency = C0 / (wavelength_um * 1e-6)
        wavelength = wavelength_um
    else:
        assert frequency_hz is not None  # noqa: S101 - guarded above
        frequency = float(frequency_hz)
        wavelength = C0 / frequency * 1e6

    if not isinstance(mesh, meshio.Mesh):
        mesh = meshio.read(str(mesh), file_format="gmsh")
    regions = list(group_tags(mesh, dim=2))
    if not regions:
        raise ValueError("Mesh has no 2D physical groups.")

    materials = region_material_map(stack, regions)

    # Material names match ignoring case and surrounding whitespace, as in the
    # Palace and meep paths: an override spelled "aluminum" reaches a stack
    # material named "Aluminum". Two overrides differing only in case: the
    # last one wins (with a warning); an override naming no region material
    # warns once, listing the names in use.
    overrides_by_name = _normalize_material_keys(
        dict(overrides or {}),
        used_names=set(materials.values()),
        label="overrides",
    )
    stack_materials = dict(stack.materials or {})
    stack_by_name = {
        str(name).lower().strip(): entry for name, entry in stack_materials.items()
    }

    result: dict[str, complex] = {}
    for region in regions:
        material = materials[region]
        key = material.lower().strip()
        # Precedence: override > exact stack key > case-folded stack key. The
        # exact key comes first so that stack entries differing only in case
        # keep their own values (as Palace's _lookup_material does). Explicit
        # membership tests, since an entry may be falsy.
        if key in overrides_by_name:
            entry = overrides_by_name[key]
        elif material in stack_materials:
            entry = stack_materials[material]
        else:
            entry = stack_by_name.get(key)
        resolved = resolve_stack_material(material, entry, wavelength)
        if resolved is None:
            raise ValueError(
                f"Region '{region}' maps to material '{material}' which is "
                "not resolvable from the stack materials or the built-in "
                "database."
            )
        _require_isotropic(resolved, region=region, material=material)
        result[region] = _complex_permittivity(resolved, frequency_hz=frequency)
    return result


def elementwise_epsilon(
    mesh: meshio.Mesh | str | Path,
    x_um: ArrayLike,
    y_um: ArrayLike,
    eps_values: ArrayLike,
    *,
    fill: complex | None = None,
) -> NDArray[np.complex128]:
    """Project scattered eps(x, y) samples onto per-element (P0) values.

    Each triangle of the mesh gets the value of the linear interpolant of
    the samples at its centroid — the continuous-epsilon path Palace
    cannot express. Centroids outside the convex hull of the samples fall
    back to nearest-neighbour (or ``fill`` when given).

    Args:
        mesh: The shared msh v2.2 mesh (path or loaded meshio mesh).
        x_um: Sample x coordinates in um (e.g. charge-solve nodes).
        y_um: Sample y coordinates in um.
        eps_values: Complex permittivity samples at those points.
        fill: Value for centroids outside the sample hull; defaults to
            nearest-neighbour extrapolation.

    Returns:
        Complex epsilon per triangle, in the mesh's triangle order.
    """
    if not isinstance(mesh, meshio.Mesh):
        mesh = meshio.read(str(mesh), file_format="gmsh")
    tris, _tags = cell_blocks(mesh, "triangle")
    centroids = mesh.points[tris][:, :, :2].mean(axis=1)

    points = np.column_stack(
        [
            np.asarray(x_um, dtype=np.float64).ravel(),
            np.asarray(y_um, dtype=np.float64).ravel(),
        ]
    )
    values = np.asarray(eps_values, dtype=np.complex128).ravel()
    if points.shape[0] != values.size:
        raise ValueError("x_um, y_um and eps_values must have the same length.")
    if points.shape[0] < 3:
        raise ValueError("At least three sample points are required.")

    sampled, _missing = sample_at(
        points, values, centroids, fill="nearest" if fill is None else fill
    )
    return np.asarray(sampled, dtype=np.complex128)


def conductor_index_bound(
    epsilon: dict[str, complex] | ArrayLike,
    *,
    fraction: float = 0.1,
    margin: float = 10.0,
) -> float | None:
    """Upper bound on ``|n_eff|`` that rejects Modes living inside a conductor.

    A mode solve asked for more than a few Modes around a lossy
    conductor also returns Modes confined to the metal, with ``|n_eff|``
    close to ``|sqrt(eps_metal)|`` (about 2.6e4 for aluminium at 1 GHz).
    Some lose less per unit length than they advance, so the loss bound
    keeps them, and the slowest-Mode rule of
    :func:`~gsim.common.modes.select_line_mode` picks one over the line
    Mode. The line Mode's index is orders of magnitude lower: over a good
    conductor ``n_line**2 / eps_metal`` is about
    ``eps_d R' eps0 / (L' sigma)``, independent of frequency and of
    order 1e-7 for an aluminium strip in oxide. Pass the bound returned
    here as ``max_index`` to ``select_line_mode``.

    A region or element is a conductor when conduction dominates its
    permittivity, ``|Im(eps)| > |Re(eps)|``. That alone does not make
    it a safe source for the bound: a weak conductor, such as moderately
    doped silicon, has ``|sqrt(eps)|`` close to the indices a line Mode
    can reach. A conductor sets the bound only when
    ``fraction * |sqrt(eps)|`` is at least *margin* times the largest
    ``|sqrt(eps)|`` of the other regions (and above the light line).
    A slow-wave line Mode can sit several times above the dielectric
    index (3.5 times on an aluminium strip in oxide at 1 GHz), hence the
    default margin of 10.

    When any conductor falls short, no bound is returned, even if a
    strong conductor is present. A Mode confined to the weak conductor
    has ``|n_eff|`` near its ``|sqrt(eps)|``, below a strong conductor's
    bound and possibly above the line Mode's index, so a bound from the
    strong conductor alone would not reject it; no cap derived from the
    permittivity alone separates such a Mode from the line Mode. Select
    the line Mode another way in that case, for example with
    :func:`field_fraction_outside` or an explicit ``max_index``.

    Args:
        epsilon: The permittivity given to :func:`solve_modes`: either
            ``{region_name: eps}`` or per-element values.
        fraction: Bound as a fraction of a conductor's ``|sqrt(eps)|``
            (default 0.1; spurious metal Modes have been seen from 0.9
            times that value up).
        margin: Smallest ratio between a conductor's bound and the
            largest non-conductor index for the conductor to count
            (default 10).

    Returns:
        The smallest bound over the conductors, or ``None`` when there is
        no conductor or when any conductor falls short of *margin*.

    Raises:
        ValueError: If *fraction* or *margin* is not positive.

    Warns:
        UserWarning: When ``None`` is returned because a conductor's
            bound would not clear the dielectric index by *margin*.
    """
    if fraction <= 0.0:
        raise ValueError(f"fraction must be positive, got {fraction}.")
    if margin <= 0.0:
        raise ValueError(f"margin must be positive, got {margin}.")
    values = (
        np.fromiter(epsilon.values(), dtype=np.complex128)
        if isinstance(epsilon, dict)
        else np.asarray(epsilon, dtype=np.complex128).ravel()
    )
    is_conductor = np.abs(values.imag) > np.abs(values.real)
    if not is_conductor.any():
        return None
    dielectric = values[~is_conductor]
    dielectric_index = (
        float(np.sqrt(np.abs(dielectric)).max()) if dielectric.size else 1.0
    )
    floor = max(margin * dielectric_index, 1.0)
    bounds = fraction * np.sqrt(np.abs(values[is_conductor]))
    usable = bounds >= floor
    if not usable.all():
        weak = np.unique(values[is_conductor][~usable])
        shown = ", ".join(f"{eps:.4g}" for eps in weak[:3])
        more = f" and {weak.size - 3} more" if weak.size > 3 else ""
        warnings.warn(
            f"conductor_index_bound returns no bound: for conductor permittivity "
            f"{shown}{more}, {fraction:g} * |sqrt(eps)| does not reach "
            f"{margin:g} times the largest dielectric index "
            f"({dielectric_index:.4g}), so no index bound tells a Mode inside "
            "that conductor from the line Mode.",
            stacklevel=2,
        )
        return None
    return float(bounds.min())


def solve_modes(
    msh_path: str | Path,
    *,
    epsilon: dict[str, complex] | ArrayLike,
    wavelength_um: float,
    num_modes: int = 1,
    order: int = 2,
    metallic_boundaries: bool = False,
    n_guess: float | None = None,
) -> Any:
    """Solve waveguide modes with femwell on the shared mesh.

    Requires the femwell runtime (``pip install 'gsim[femwell]'``).

    Args:
        msh_path: Path of the shared msh v2.2 mesh (um coordinates).
        epsilon: Either ``{region_name: eps}`` (piecewise-constant, from
            :func:`epsilon_by_region`) or per-triangle values (continuous,
            from :func:`elementwise_epsilon`).
        wavelength_um: Vacuum wavelength in um. For RF, pass the free-space
            wavelength of the target frequency (``c0 / f`` in um).
        num_modes: Number of modes to compute.
        order: Finite element order of the mode solve. Order 2, the
            default, converges faster under mesh refinement than order 1
            on optical and RF modes alike. Where the mesh is coarse away
            from the structure, refining the structure itself does not
            fix order 1: the series impedance of a lossy metal line
            (``gamma * Z0``) comes out percent low that way, and order 2
            brings it to a few 1e-3 or better. Order 2 does not remove
            the error left by the coarse far mesh; cap the element size
            there as well when the series impedance must be accurate to
            1e-4. Order 2 costs more per solve, from about 2.5 times on
            a mesh of a hundred elements to about 10 times above a
            thousand; pass ``order=1`` for a cheaper solve where that
            accuracy is not needed.
        metallic_boundaries: Enforce PEC on the outer boundary.
        n_guess: Effective-index guess centering the eigenvalue search.
            femwell's default guess tracks the largest permittivity, which
            for RF materials with big conductive ``|Im(eps)|`` can put the
            shift far from the physical quasi-TEM mode; pass an explicit
            guess (e.g. the expected slow-wave index) there.
            Asked for more than a few Modes around a lossy conductor,
            the solve also returns Modes confined to the metal; select
            the line Mode with ``max_index=conductor_index_bound(epsilon)``.

    Returns:
        The femwell ``Modes`` result (each mode carries ``n_eff``).

    Raises:
        ValueError: If the mesh has no triangles, if a region in ``epsilon``
            is not on the mesh, if a 2D region on the mesh is missing from
            ``epsilon``, or if per-element values do not match the element
            count.
    """
    require_femwell()
    skfem = require_skfem()
    from femwell.maxwell.waveguide import compute_modes

    # Build the skfem mesh and the region-to-element mapping directly from
    # meshio: skfem's own msh subdomain parsing is version-fragile, and the
    # explicit construction keeps the meshio triangle order == skfem element
    # order (which the per-element epsilon path relies on).
    mio = meshio.read(str(msh_path), file_format="gmsh")
    tris, phys_tags = cell_blocks(mio, "triangle")

    # Drop points no triangle references (e.g. nodes only line/contact
    # groups use): they would become zero rows in the eigenproblem and make
    # the shift-invert factorization exactly singular.
    points = mio.points
    used = np.unique(tris)
    if used.size != points.shape[0]:
        remap = np.full(points.shape[0], -1, dtype=np.int64)
        remap[used] = np.arange(used.size)
        tris = remap[tris]
        points = points[used]

    mesh = skfem.MeshTri(
        np.ascontiguousarray(points[:, :2].T, dtype=np.float64),
        np.ascontiguousarray(tris.T, dtype=np.int64),
    )
    basis0 = skfem.Basis(mesh, skfem.ElementTriP0())

    if isinstance(epsilon, dict):
        tags_by_name = group_tags(mio, dim=2)
        eps = basis0.zeros(dtype=complex)
        # cast: ty cannot narrow the dict half of the union on its own.
        eps_map = cast("dict[str, complex]", epsilon)  # type: ignore[redundant-cast]
        for region, value in eps_map.items():
            if region not in tags_by_name:
                raise ValueError(
                    f"Region '{region}' not found on the mesh. "
                    f"Available Regions: {sorted(tags_by_name)}"
                )
            # ElementTriP0: one dof per element, in element order.
            eps[phys_tags == tags_by_name[region]] = value
        # Every element must get a permittivity: a region left out of the map
        # keeps eps = 0, which is not a material at all -- it either makes the
        # shift-invert factorization singular or returns modes of a structure
        # the caller never described.
        mapped = {tags_by_name[region] for region in eps_map}
        present = {int(tag) for tag in np.unique(phys_tags)}
        missing = sorted(present - mapped)
        if missing:
            tag_names = group_names(mio, dim=2)
            named = [
                f"'{tag_names[tag]}'" if tag in tag_names else f"tag {tag}"
                for tag in missing
            ]
            raise ValueError(
                f"No permittivity given for mesh region(s) {', '.join(named)}. "
                "Every 2D region on the mesh must appear in the epsilon map."
            )
    else:
        eps = np.asarray(epsilon, dtype=np.complex128)
        if eps.size != basis0.N:
            raise ValueError(
                f"Per-element epsilon has {eps.size} values but the mesh "
                f"has {basis0.N} elements."
            )

    return compute_modes(
        basis0,
        eps,
        wavelength=wavelength_um,
        num_modes=num_modes,
        order=order,
        metallic_boundaries=metallic_boundaries,
        n_guess=n_guess,
    )


def boundary_field_ratio(mode: Any) -> float:
    """How much of a solved Mode's field is left at the Window boundary.

    A mode solve is only as trustworthy as the box it was solved in: a
    domain too small for the Mode truncates the evanescent tail and
    returns a confident effective index for a field that was never
    allowed to decay. The ratio is the peak electric-field magnitude over
    the elements touching the outer boundary of the meshed domain,
    divided by the peak over the whole cross-section — a well-contained
    Mode gives a number orders of magnitude below one.

    Only the outer boundary counts. Cut-outs inside the domain (a metal
    electrode is meshed as a void) are boundaries too, and the field
    peaks at their corners, but they are the structure rather than the
    edge of the Window.

    Args:
        mode: A femwell ``Mode`` from :func:`solve_modes`.

    Returns:
        Peak boundary field over peak field, in ``[0, 1]``.

    Raises:
        ValueError: When the Mode carries no field, or when no facet of
            the mesh lies on the domain's bounding box.
    """
    require_skfem()
    mesh = mode.basis.mesh
    facets = mesh.boundary_facets()
    midpoints = mesh.p[:, mesh.facets[:, facets]].mean(axis=1)
    lows = mesh.p.min(axis=1)
    highs = mesh.p.max(axis=1)
    tol = 1e-6 * float(np.max(highs - lows))
    on_window = np.zeros(facets.size, dtype=bool)
    for axis in range(mesh.p.shape[0]):
        on_window |= np.abs(midpoints[axis] - lows[axis]) <= tol
        on_window |= np.abs(midpoints[axis] - highs[axis]) <= tol
    if not on_window.any():
        raise ValueError(
            "No mesh facet lies on the domain's bounding box, so its outer "
            "boundary could not be identified."
        )

    (e_x, e_y), e_z = mode.basis.interpolate(mode.E)
    magnitude = np.abs(e_x) ** 2 + np.abs(e_y) ** 2 + np.abs(e_z) ** 2
    peak = float(magnitude.max())
    if peak <= 0.0:
        raise ValueError("The mode carries no field; nothing to compare.")
    elements = np.unique(mesh.f2t[0, facets[on_window]])
    return float(np.sqrt(float(magnitude[elements].max()) / peak))


def field_fraction_outside(
    mode: Any,
    span: tuple[float, float],
    *,
    axis: int = 0,
) -> float:
    """How much of a solved Mode's power sits outside an interval.

    A Staircase carries the carrier response only where its Strips are;
    a Mode that mostly lives elsewhere is being solved on a
    representation that cannot answer for it, however finely the Strips
    are binned. The fraction here is the Mode's power — ``|E|^2``
    integrated over the elements — outside *span* along one axis, over
    the power everywhere.

    Args:
        mode: A femwell ``Mode`` from :func:`solve_modes`.
        span: ``(min, max)`` interval in mesh units (um).
        axis: Mesh axis the interval is on; ``0`` is the in-plane one on
            a cross-section mesh, ``1`` the vertical one.

    Returns:
        The fraction in ``[0, 1]``; ``0`` when every element centroid
        falls inside the interval.

    Raises:
        ValueError: When the interval is not ascending, or the Mode
            carries no field.
    """
    require_skfem()
    low, high = float(span[0]), float(span[1])
    if high <= low:
        raise ValueError(f"span must be an ascending (min, max) interval, got {span}.")

    basis = mode.basis
    (e_x, e_y), e_z = basis.interpolate(mode.E)
    intensity = np.abs(e_x) ** 2 + np.abs(e_y) ** 2 + np.abs(e_z) ** 2
    power = np.asarray((intensity * basis.dx).sum(axis=1), dtype=np.float64)
    total = float(power.sum())
    if total <= 0.0:
        raise ValueError("The mode carries no field; nothing to compare.")

    mesh = basis.mesh
    centroids = mesh.p[axis, mesh.t].mean(axis=0)
    outside = (centroids < low) | (centroids > high)
    return float(power[outside].sum() / total)


def boundary_facets_within(
    mesh: Any,
    *,
    h_span: tuple[float, float],
    v_span: tuple[float, float],
    tol_um: float = 1e-4,
) -> NDArray[np.int64]:
    """Facets of the domain boundary lying within one axis-aligned rectangle.

    A conductor the mesh leaves out of its meshed domain — a Staircase
    electrode under the ``"pec"`` conductor model — is a hole, and its
    outline is part of the domain boundary. This finds that outline from
    the rectangle the conductor occupies, which is what
    :func:`electrode_current` integrates the line current around. The
    outline need not be the rectangle itself: any hole inside it counts,
    so a round conductor is found by its bounding box.

    Args:
        mesh: The skfem mesh a Mode was solved on
            (``mode.basis.mesh``).
        h_span: ``(min, max)`` of the rectangle along the first
            coordinate (um).
        v_span: ``(min, max)`` along the second coordinate (um).
        tol_um: How far a facet midpoint may sit outside the rectangle
            and still count as inside it (um). Loose enough to absorb
            the rounding a mesh file's own coordinate precision leaves,
            and far tighter than any drawn feature.

    Returns:
        The facet indices, ascending.

    Raises:
        ValueError: When no boundary facet lies within the rectangle,
            which means the conductor was meshed as a domain rather than
            left out of one.
    """
    facets = mesh.boundary_facets()
    midpoints = mesh.p[:, mesh.facets[:, facets]].mean(axis=1)
    h, v = midpoints[0], midpoints[1]
    inside_h = (h >= h_span[0] - tol_um) & (h <= h_span[1] + tol_um)
    inside_v = (v >= v_span[0] - tol_um) & (v <= v_span[1] + tol_um)
    selected = facets[inside_h & inside_v]
    if selected.size == 0:
        raise ValueError(
            f"No boundary facet lies within the rectangle h={h_span}, v={v_span}, "
            "so that conductor is not a hole in the meshed domain. Its "
            "current is a conduction integral over its elements rather than "
            "a contour integral around it."
        )
    return np.asarray(np.sort(selected), dtype=np.int64)


def z0_power_current(
    mode: Any,
    *,
    frequency_hz: float,
    conductor: Conductor,
    mesh: meshio.Mesh | str | Path,
) -> complex:
    """Marks-Williams power-current characteristic impedance of an RF mode.

    This Backend's two integrals — the complex Poynting flux
    ``P = (1/2) integral (E_t x H_t*) . z dA`` over the whole
    cross-section, and the longitudinal current ``I`` on the signal
    conductor (:func:`electrode_current`) — divided through the shared
    definition :func:`gsim.common.modes.z0_power_current`, which owns
    ``Z_0 = 2 P / |I|^2`` and the zero-current refusal. The ratio is
    invariant to the mode's field normalization; the mesh coordinates
    are in um and the unit conversion is internal.

    Args:
        mode: A femwell ``Mode`` from :func:`solve_modes` (fields solved
            with the complex permittivity that encodes the conductivity,
            ``exp(+i omega t)``: ``Im(eps) < 0``).
        frequency_hz: RF frequency of the solve in Hz.
        conductor: The signal conductor, named the way its current is
            read.
        mesh: The shared msh v2.2 mesh the Mode was solved on (path or
            loaded meshio mesh), whose Region names a ``"volume"``
            conductor's elements are found by.

    Returns:
        Complex characteristic impedance in ohms.

    Raises:
        ValueError: When the conductor has nothing to integrate over
            (from :func:`electrode_current`), or the current comes out
            zero.
    """
    power = _poynting_power(mode)
    current = electrode_current(
        mode, frequency_hz=frequency_hz, conductor=conductor, mesh=mesh
    )
    return common_z0(power, current)


def _poynting_power(mode: Any) -> Any:
    """Complex Poynting flux ``(1/2) integral (E_t x H_t*) . z dA`` of a Mode.

    The one power integral every impedance definition here divides by:
    :func:`z0_power_current` and :func:`z0_power_voltage` both read it
    through this helper. Mesh coordinates are um, so the integral is
    ``1e12`` times SI for SI fields; the ratios the definitions take
    cancel that.
    """
    skfem = require_skfem()
    from skfem.helpers import cross

    basis = mode.basis

    @skfem.Functional(dtype=np.complex128)  # type: ignore[untyped-decorator]
    def _power_form(w: Any) -> Any:
        return cross(w["E"][0], np.conj(w["H"][0]))

    return 0.5 * _power_form.assemble(
        basis,
        E=basis.interpolate(mode.E),
        H=basis.interpolate(mode.H),
    )


#: A straight voltage path ``((h0, v0), (h1, v1))`` in mesh coordinates
#: (um), from the signal conductor to the return.
VoltagePath = tuple[tuple[float, float], tuple[float, float]]

#: Relative slack of the point-in-triangle test (barycentric coordinates)
#: and of the path-edge crossing test. Tight enough to be a rounding
#: allowance only, loose enough that a path running along a mesh edge is
#: still inside the mesh.
_PATH_TOL = 1e-9


def _path_pieces(
    mesh: Any, start: tuple[float, float], end: tuple[float, float]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
    """Cut a straight path at every mesh edge it crosses.

    Between two consecutive crossings the path lies inside one element,
    so the finite-element field along it is one polynomial piece. Each
    piece is located by brute force against every element, independently
    of skfem's own point finder, which makes "the path is on the mesh" a
    fact this function establishes rather than assumes: a piece whose
    midpoint is in no element is in a hole, or outside the domain.

    Args:
        mesh: The skfem mesh the Mode was solved on.
        start: Path start ``(h, v)`` in um.
        end: Path end ``(h, v)`` in um.

    Returns:
        ``(t_start, t_end, cells)``: each piece's parameter interval on
        the path (``0`` at *start*, ``1`` at *end*) and the element that
        contains it.

    Raises:
        ValueError: When the path has no length, or a piece of it is in
            no element.
    """
    a = np.asarray(start, dtype=np.float64)
    b = np.asarray(end, dtype=np.float64)
    if (
        a.shape != (2,)
        or b.shape != (2,)
        or not (np.isfinite(a).all() and np.isfinite(b).all())
    ):
        raise ValueError(
            f"start and end must be finite (h, v) points, got {start}, {end}."
        )
    d = b - a
    length = float(np.hypot(d[0], d[1]))
    if length == 0.0:
        raise ValueError("The voltage path has zero length: start equals end.")

    points = mesh.p
    # Parameter values where the path crosses an edge of the mesh.
    q0 = points[:, mesh.facets[0]]
    edge = points[:, mesh.facets[1]] - q0
    w = q0 - a[:, None]
    denom = d[0] * edge[1] - d[1] * edge[0]
    usable = np.abs(denom) > 1e-12 * length * np.hypot(edge[0], edge[1])
    safe = np.where(usable, denom, 1.0)
    t_cross = (w[0] * edge[1] - w[1] * edge[0]) / safe
    u_cross = (w[0] * d[1] - w[1] * d[0]) / safe
    hit = (
        usable
        & (u_cross >= -_PATH_TOL)
        & (u_cross <= 1.0 + _PATH_TOL)
        & (t_cross > 0.0)
        & (t_cross < 1.0)
    )
    cuts = np.concatenate(([0.0], np.sort(t_cross[hit]), [1.0]))
    t_lo, t_hi = cuts[:-1], cuts[1:]
    long_enough = (t_hi - t_lo) > 1e-12
    t_lo, t_hi = t_lo[long_enough], t_hi[long_enough]

    # Locate the midpoint of every piece among the elements whose bounding
    # box touches the path's own.
    mids = a[:, None] + 0.5 * (t_lo + t_hi)[None, :] * d[:, None]
    corners = points[:, mesh.t]  # (2, 3, n_elements)
    margin = _PATH_TOL * length
    near = np.flatnonzero(
        (corners[0].max(axis=0) >= min(a[0], b[0]) - margin)
        & (corners[0].min(axis=0) <= max(a[0], b[0]) + margin)
        & (corners[1].max(axis=0) >= min(a[1], b[1]) - margin)
        & (corners[1].min(axis=0) <= max(a[1], b[1]) + margin)
    )
    cells = np.full(t_lo.size, -1, dtype=np.int64)
    if near.size:
        origin = corners[:, 0, near]
        e1 = corners[:, 1, near] - origin
        e2 = corners[:, 2, near] - origin
        det = e1[0] * e2[1] - e1[1] * e2[0]
        nondegenerate = det != 0.0
        det = np.where(nondegenerate, det, 1.0)
        for index in range(t_lo.size):
            r = mids[:, index, None] - origin
            l1 = (r[0] * e2[1] - r[1] * e2[0]) / det
            l2 = (e1[0] * r[1] - e1[1] * r[0]) / det
            inside = (
                nondegenerate
                & (l1 >= -_PATH_TOL)
                & (l2 >= -_PATH_TOL)
                & (1.0 - l1 - l2 >= -_PATH_TOL)
            )
            found = np.flatnonzero(inside)
            if found.size:
                cells[index] = near[found[0]]
    missing = np.flatnonzero(cells < 0)
    if missing.size:
        first = int(missing[0])
        raise ValueError(
            f"The voltage path leaves the mesh: {missing.size} of its "
            f"{cells.size} pieces lie in no element, the first around "
            f"({mids[0, first]:.4g}, {mids[1, first]:.4g}) um. It starts or ends "
            "outside the meshed domain, or crosses a hole in it (a conductor "
            "left out of the mesh as a perfect conductor)."
        )
    return t_lo, t_hi, cells


def path_voltage(
    mode: Any,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    points_per_element: int = 3,
) -> complex:
    """Voltage of a Mode along a straight path, ``V = integral E_t . dl``.

    The path runs from *start*, on the signal conductor, to *end*, on the
    return. With the integral taken in that direction the voltage is the
    signal's potential relative to the return's; the sign follows the
    path direction and the mode's phase, and
    :func:`z0_power_voltage` is independent of it.

    The path is cut at every mesh edge it crosses, so each piece lies
    inside one element where the finite-element field is a polynomial:
    ``E_t . dl`` along a straight piece of a Nedelec element of order
    one or two is a polynomial of degree at most two. Each piece is
    integrated with a Gauss-Legendre rule of *points_per_element*
    points, exact up to degree ``2 * points_per_element - 1``, so the
    default of three integrates the discrete field exactly and the
    only error left is the solve's own. Cutting at the edges also keeps
    the quadrature points off the element interfaces, where the normal
    field component (the part of ``E_t`` along a path crossing a
    dielectric interface) jumps.

    Mesh coordinates are um, so the path integral is in the same
    um-coordinate scale as :func:`electrode_current`: with SI fields
    ``1e6`` times the voltage in volts, the scale that makes
    ``V / I`` come out in ohms. The Mode's fields are normalized
    arbitrarily, and so is the voltage.

    Args:
        mode: A femwell ``Mode`` from :func:`solve_modes`.
        start: ``(h, v)`` of the path start in um.
        end: ``(h, v)`` of the path end in um.
        points_per_element: Gauss-Legendre points on each piece of the
            path between two mesh edges (default 3, at least 1).

    Returns:
        The complex voltage, in the scale :func:`electrode_current`
        returns its current in.

    Raises:
        ValueError: When the path has zero length, when any part of it
            is outside the meshed domain or inside a hole of it (a
            conductor left out of the mesh as a perfect conductor), or
            when *points_per_element* is below one.
    """
    require_skfem()
    if points_per_element < 1:
        raise ValueError(
            f"points_per_element must be at least 1, got {points_per_element}."
        )

    t_lo, t_hi, cells = _path_pieces(mode.basis.mesh, start, end)
    a = np.asarray(start, dtype=np.float64)
    d = np.asarray(end, dtype=np.float64) - a

    nodes, weights = np.polynomial.legendre.leggauss(points_per_element)
    half = 0.5 * (t_hi - t_lo)
    t_points = (0.5 * (t_hi + t_lo))[:, None] + half[:, None] * nodes[None, :]
    t_weights = half[:, None] * weights[None, :]
    point_cells = np.repeat(cells, points_per_element)
    positions = a[:, None] + t_points.ravel()[None, :] * d[:, None]

    (e_t, basis_t), _e_z = mode.basis.split(mode.E)
    local = basis_t.mapping.invF(positions[:, :, None], tind=point_cells)
    field = np.zeros((2, positions.shape[1]), dtype=np.complex128)
    for k in range(basis_t.Nbfun):
        shape_k = basis_t.elem.gbasis(basis_t.mapping, local, k, tind=point_cells)[0]
        field += e_t[basis_t.element_dofs[k, point_cells]][None, :] * shape_k[:, :, 0]
    along = d[0] * field[0] + d[1] * field[1]
    return complex(np.sum(t_weights.ravel() * along))


def z0_power_voltage(mode: Any, *, voltage_path: VoltagePath) -> complex:
    """Power-voltage characteristic impedance of an RF mode.

    ``Z_PV = |V|^2 / (2 P*)`` — the convention Palace and gfem report —
    with the complex Poynting flux ``P`` over the whole cross-section
    (the integral :func:`z0_power_current` uses too) and the voltage
    ``V`` along *voltage_path* (:func:`path_voltage`), divided through
    the shared definition :func:`gsim.common.modes.z0_power_voltage`.
    The ratio is invariant to the mode's field normalization and to the
    direction of the path. No conductor is named: the definition reads
    no current.

    On a lossy line the power-voltage and power-current impedances
    differ, and the voltage depends on the path: pick one that joins the
    two conductors across the gap where the field is a clean
    line-to-line field. Both give ``Im(Z) < 0`` for a lossy line in the
    ``exp(+i omega t)`` convention.

    Args:
        mode: A femwell ``Mode`` from :func:`solve_modes`.
        voltage_path: ``((h0, v0), (h1, v1))`` in um: the straight path
            from the signal conductor to the return.

    Returns:
        Complex characteristic impedance in ohms.

    Raises:
        ValueError: When the path leaves the mesh (from
            :func:`path_voltage`), or the voltage or power is zero.
    """
    start, end = voltage_path
    voltage = path_voltage(mode, start, end)
    return common_z0_pv(_poynting_power(mode), voltage)


def z0_voltage_current(
    mode: Any,
    *,
    frequency_hz: float,
    conductor: Conductor,
    mesh: meshio.Mesh | str | Path,
    voltage_path: VoltagePath,
) -> complex:
    """Voltage-current characteristic impedance of an RF mode.

    ``Z_VI = V / I`` with the voltage ``V`` along *voltage_path*
    (:func:`path_voltage`) and the current ``I`` on the signal conductor
    (:func:`electrode_current`), divided through the shared definition
    :func:`gsim.common.modes.z0_voltage_current`. Both integrals are in
    the same um-coordinate scale, so the ratio is in ohms, and the
    result is returned with a positive real part.

    Args:
        mode: A femwell ``Mode`` from :func:`solve_modes`.
        frequency_hz: RF frequency of the solve in Hz.
        conductor: The signal conductor, named the way its current is
            read.
        mesh: The shared msh v2.2 mesh the Mode was solved on.
        voltage_path: ``((h0, v0), (h1, v1))`` in um: the straight path
            from the signal conductor to the return.

    Returns:
        Complex characteristic impedance in ohms.

    Raises:
        ValueError: When the path leaves the mesh, the conductor has
            nothing to integrate over, or the voltage or current is
            zero.
    """
    start, end = voltage_path
    voltage = path_voltage(mode, start, end)
    current = electrode_current(
        mode, frequency_hz=frequency_hz, conductor=conductor, mesh=mesh
    )
    return common_z0_vi(voltage, current)


def electrode_current(
    mode: Any,
    *,
    frequency_hz: float,
    conductor: Conductor,
    mesh: meshio.Mesh | str | Path,
) -> complex:
    """Longitudinal current one conductor of a Mode carries.

    The current definition :func:`z0_power_current` divides the power
    by, on its own, so that a second conductor's current can be read the
    same way and compared with the first's: the line Mode's signal and
    return electrodes carry equal and opposite currents, the Mode
    between both electrodes together and the shielding wall has them
    alike (:func:`gsim.common.modes.common_mode_fraction`).

    A ``"volume"`` conductor carries the conduction current
    ``integral sigma E_z dA`` over the elements of its Region, with
    ``sigma`` implied by the Mode's own epsilon; a ``"pec"`` conductor
    left out of the meshed domain carries Ampere's contour integral of
    ``H`` around the outline its extent locates
    (:func:`boundary_facets_within`). Both land in the same scale, and
    both sign conventions are consistent from one conductor to the
    next — the conduction integral through ``E_z``, the contour through
    the boundary normal that points into every conductor alike — so two
    conductors' currents read the same way are comparable.

    Args:
        mode: A femwell ``Mode`` from :func:`solve_modes`.
        frequency_hz: RF frequency of the solve in Hz.
        conductor: The conductor, named the way its current is read.
        mesh: The shared msh v2.2 mesh the Mode was solved on (path or
            loaded meshio mesh).

    Returns:
        The complex current, in the um-coordinate scale
        :func:`z0_power_current` divides out.

    Raises:
        ValueError: When there is nothing to integrate over: a
            ``"volume"`` conductor with no Region on the mesh, or a
            ``"pec"`` conductor that is not a hole in it.
    """
    if conductor.model == "pec":
        h_span, v_span = conductor.extent
        facets = boundary_facets_within(mode.basis.mesh, h_span=h_span, v_span=v_span)
        return _contour_current(mode, facets)
    return _conduction_current(
        mode,
        frequency_hz=frequency_hz,
        current_elements=region_elements(mesh, conductor.name),
    )


def line_reading(
    mode: Any,
    *,
    frequency_hz: float,
    mesh: meshio.Mesh | str | Path,
    signal: Conductor,
    return_: Conductor | None = None,
) -> LineReading:
    """What an RF line solve asks of one selected Mode, in one reading.

    The index off the Mode, the impedance off its fields over the signal
    conductor, and — given the return electrode — whether the Mode is
    the wall Mode, from the balance of the two electrodes' currents
    (:func:`gsim.common.modes.wall_mode_from_currents`). A line with no
    single return electrode has no pair to compare, and is not checked.

    Args:
        mode: A femwell ``Mode`` from :func:`solve_modes`.
        frequency_hz: RF frequency of the solve in Hz.
        mesh: The shared msh v2.2 mesh the Mode was solved on.
        signal: The signal conductor.
        return_: The return conductor, or ``None`` when there is not
            exactly one.

    Returns:
        The reading.
    """
    z0 = z0_power_current(mode, frequency_hz=frequency_hz, conductor=signal, mesh=mesh)
    if return_ is None:
        return LineReading(
            n_eff=complex(mode.n_eff),
            z0_ohm=z0,
            wall_mode=None,
            diagnostic="the line has no single return electrode to compare "
            "the signal current against",
        )
    wall_mode, diagnostic = wall_mode_from_currents(
        electrode_current(mode, frequency_hz=frequency_hz, conductor=signal, mesh=mesh),
        electrode_current(
            mode, frequency_hz=frequency_hz, conductor=return_, mesh=mesh
        ),
    )
    return LineReading(
        n_eff=complex(mode.n_eff), z0_ohm=z0, wall_mode=wall_mode, diagnostic=diagnostic
    )


def _conduction_current(
    mode: Any,
    *,
    frequency_hz: float,
    current_elements: ArrayLike,
) -> complex:
    """Longitudinal conduction current over a conductor's own elements.

    The conductivity is the one the Mode was solved with: ``sigma =
    -Im(eps_r) omega eps_0`` where the imaginary part is negative.
    """
    skfem = require_skfem()

    omega = 2.0 * np.pi * float(frequency_hz)
    eps = np.asarray(mode.epsilon_r, dtype=np.complex128)
    sigma = np.where(eps.imag < 0.0, -eps.imag, 0.0) * omega * EPS0

    elements = np.atleast_1d(np.asarray(current_elements))
    if elements.dtype == bool:
        elements = np.flatnonzero(elements)
    if elements.size == 0:
        raise ValueError("The conductor has no elements to integrate the current over.")

    @skfem.Functional(dtype=np.complex128)  # type: ignore[untyped-decorator]
    def _current_form(w: Any) -> Any:
        return w["sigma"] * w["E"][1]

    sub = mode.basis.with_elements(elements)
    sub_sigma = mode.basis_epsilon_r.with_elements(elements)
    # Mesh coordinates are um: S/m -> S/um so the um^2 area integral is in A.
    return complex(
        1e-6
        * _current_form.assemble(
            sub,
            E=sub.interpolate(mode.E),
            sigma=sub_sigma.interpolate(np.asarray(sigma, dtype=np.float64)),
        )
    )


def _contour_current(mode: Any, facets: ArrayLike) -> complex:
    """Ampere's contour integral of ``H`` around a closed set of facets.

    The facets bound the conductor, so the enclosed current is
    ``I = contour integral of H . dl``, written with the facet normal as
    ``(n x H) . z``. The normal a boundary facet carries points out of
    the meshed domain and so consistently into the conductor, which sets
    the sign of the whole contour and leaves ``|I|`` — the only part
    ``Z_0`` reads — right either way.

    Args:
        mode: The solved Mode.
        facets: Facet indices of the closed contour
            (:func:`boundary_facets_within`).

    Returns:
        The enclosed current, in the same scale as the conduction
        integral (um-coordinate mesh, SI fields).
    """
    skfem = require_skfem()

    selected = np.atleast_1d(np.asarray(facets, dtype=np.int64))
    facet_basis = skfem.FacetBasis(mode.basis.mesh, mode.basis.elem, facets=selected)

    @skfem.Functional(dtype=np.complex128)  # type: ignore[untyped-decorator]
    def _ampere_form(w: Any) -> Any:
        (h_x, h_y), _h_z = w["H"]
        return w.n[0] * h_y - w.n[1] * h_x

    # Mesh coordinates are um and H is in A/m, so the um line integral is
    # 1e6 times the current in A -- the same scale the conduction integral
    # above lands in, which is what makes 2 P / |I|^2 come out in ohms.
    return complex(
        _ampere_form.assemble(facet_basis, H=facet_basis.interpolate(mode.H))
    )
