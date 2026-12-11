"""Material resolution for MEEP simulation.

Resolves material names from the common materials database to optical
properties needed for photonic FDTD simulation. Supports three-tier
resolution: user override > PDK overlay > built-in database.

Tensor fields on ResolvedMaterial (permittivity, conductivity, loss_tangent,
permeability) accept scalar (isotropic) or list-of-3 (anisotropic). This
module maps them to MEEP-specific MaterialData fields:

    - ``permittivity`` scalar/list -> ``epsilon_diag``
    - ``permeability`` scalar/list -> ``mu_diag``
    - ``conductivity`` scalar/list -> ``D_conductivity`` / ``D_conductivity_diag``
    - ``loss_tangent`` scalar/list -> ``D_conductivity`` (converted at sim freq)
    - ``material_axes`` -> ``epsilon_offdiag`` (rotation of the tensor)

Dispersion rendering (RFC: dispersion flag on the Simulation):
    - ``dispersion="auto"``: evaluate deps/eps across source bandwidth; enable
      susceptibility poles per material when > threshold (default 0.5%).
    - ``dispersion="true"``: force full dispersion for all materials.
    - ``dispersion="false"``: force constant-epsilon for speed.

Cauchy models (``DispersionModel(type="cauchy")``, e.g. silicon from Li 1980)
cannot be represented exactly by Lorentzian poles and no poles are fitted here.
When dispersive rendering is requested for a material whose selected model is
``cauchy``:

    - if the material also has an isotropic ``sellmeier`` model whose validity
      covers the simulation wavelength, that model supplies the poles;
    - otherwise the material is rendered non-dispersive, with the permittivity
      evaluated from the Cauchy model at the simulation centre wavelength, and a
      ``UserWarning`` says so.
"""

from __future__ import annotations

import math
import warnings

from scipy.constants import c as C0  # noqa: N812

from gsim.common.stack.materials import (
    DispersionModel,
    MaterialProperties,
    ResolvedMaterial,
    _as_list,
    _is_tensor,
    _resolve_material_overrides,
    get_material_properties,
    resolve_material_at_wavelength,
    should_enable_dispersion,
)
from gsim.meep.models.config import LorentzianPoleConfig, MaterialData

_EPS0_SI = 8.854187817e-12


def loss_tangent_to_conductivity(
    loss_tangent: float,
    permittivity: float,
    freq_hz: float,
) -> float:
    """Convert loss tangent to MEEP D_conductivity at a given frequency.

    sigma = 2*pi*f * eps0 * eps_r * tan(delta)

    This conversion is exact at the center frequency and approximate
    elsewhere, which is appropriate for narrowband simulations.

    Args:
        loss_tangent: Loss tangent tan(delta)
        permittivity: Relative permittivity eps_r
        freq_hz: Frequency in Hz

    Returns:
        Conductivity in S/m
    """
    return 2.0 * math.pi * freq_hz * _EPS0_SI * permittivity * loss_tangent


def sellmeier_to_lorentzian_poles(
    model: DispersionModel,
) -> list[LorentzianPoleConfig]:
    """Convert a Sellmeier dispersion model to MEEP Lorentzian susceptibility poles.

    The Sellmeier equation n^2(lambda) = eps_inf + sum(Bi*lam^2/(lam^2-Ci))
    maps to the Lorentzian form eps(w) = eps_inf + sum(sigma_i/(w0i^2 - w^2))
    with gamma=0 (lossless poles) via:

    - w0_i = 1/sqrt(C_i)  (resonance frequency in 1/um, since C is in um^2)
    - sigma_i = B_i * w0_i^2  (oscillator strength)

    Args:
        model: A DispersionModel of type "sellmeier" with sellmeier_terms.

    Returns:
        List of LorentzianPoleConfig for MEEP epsilon_susceptibilities.
    """
    if model.type != "sellmeier" or not model.sellmeier_terms:
        return []

    poles: list[LorentzianPoleConfig] = []
    for term in model.sellmeier_terms:
        if term.C <= 0:
            continue
        w0 = 1.0 / math.sqrt(term.C)
        sigma = term.B * w0**2
        pole = LorentzianPoleConfig(
            frequency=w0,
            gamma=0.0,
            sigma=sigma,
            sigma_diagonal=term.sigma_diagonal,
        )
        poles.append(pole)

    return poles


def lorentzian_to_meep_poles(
    model: DispersionModel,
) -> list[LorentzianPoleConfig]:
    """Convert a Lorentzian dispersion model to MEEP LorentzianPoleConfig.

    Direct mapping: frequency, gamma, sigma, sigma_diagonal transfer as-is.

    Args:
        model: A DispersionModel of type "lorentzian" with lorentzian_terms.

    Returns:
        List of LorentzianPoleConfig for MEEP epsilon_susceptibilities.
    """
    if model.type != "lorentzian" or not model.lorentzian_terms:
        return []

    poles: list[LorentzianPoleConfig] = []
    for term in model.lorentzian_terms:
        pole = LorentzianPoleConfig(
            frequency=term.frequency,
            gamma=term.gamma,
            sigma=term.sigma,
            sigma_diagonal=term.sigma_diagonal,
        )
        poles.append(pole)

    return poles


def dispersion_model_to_meep_poles(
    model: DispersionModel,
) -> list[LorentzianPoleConfig]:
    """Convert any DispersionModel to MEEP Lorentzian susceptibility poles.

    Dispatches to the appropriate converter based on model type.
    Returns empty list for constant-type models (no dispersive poles) and for
    ``cauchy`` models, which have no exact Lorentzian representation (see
    :func:`_resolved_to_material_data` for how they are handled).

    Args:
        model: A DispersionModel (sellmeier, lorentzian, cauchy, or constant).

    Returns:
        List of LorentzianPoleConfig for MEEP epsilon_susceptibilities.
    """
    if model.type == "sellmeier":
        return sellmeier_to_lorentzian_poles(model)
    if model.type == "lorentzian":
        return lorentzian_to_meep_poles(model)
    return []


def _validity_to_freq_range(
    model: DispersionModel,
) -> list[float] | None:
    """Extract validity range as [f_min, f_max] in MEEP units (1/um).

    Args:
        model: DispersionModel with a validity range.

    Returns:
        [f_min, f_max] in 1/um, or None if unspecified.
    """
    v = model.validity
    if v.valid_wavelength is not None:
        wl_min, wl_max = v.valid_wavelength
        if wl_min > 0 and wl_max > 0:
            return [1.0 / wl_max, 1.0 / wl_min]
    if v.valid_frequency is not None:
        f_min_hz, f_max_hz = v.valid_frequency
        f_min = f_min_hz * 1e-6 / C0
        f_max = f_max_hz * 1e-6 / C0
        return [f_min, f_max]
    return None


def _is_identity_axes(material_axes: list[list[float]] | None) -> bool:
    """Check if material_axes represents the identity rotation."""
    if material_axes is None:
        return True
    identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    for row, ref in zip(material_axes, identity, strict=False):
        for v, r in zip(row, ref, strict=False):
            if abs(v - r) > 1e-10:
                return False
    return True


def _rotate_diagonal_tensor(
    diag: list[float],
    material_axes: list[list[float]],
) -> list[float]:
    """Rotate a diagonal tensor by material_axes, returning off-diagonal components.

    Given a diagonal tensor T = diag(d1, d2, d3) and rotation matrix R,
    the rotated tensor is T' = R T R^T. Returns the [u, v, w] off-diagonal
    components in MEEP convention: epsilon_offdiag = [T'01, T'02, T'12].

    Args:
        diag: Diagonal components [d1, d2, d3]
        material_axes: 3x3 rotation matrix (rows = new axis vectors)

    Returns:
        Off-diagonal components [T'01, T'02, T'12]
    """
    rotated = [[0.0] * 3 for _ in range(3)]
    for i in range(3):
        for j in range(3):
            for k in range(3):
                rotated[i][j] += material_axes[i][k] * diag[k] * material_axes[j][k]

    return [rotated[0][1], rotated[0][2], rotated[1][2]]


def _rotated_diagonal(
    diag: list[float],
    material_axes: list[list[float]],
) -> list[float]:
    """Diagonal components [T'00, T'11, T'22] of the rotated tensor R diag(d) R^T.

    Args:
        diag: Diagonal components [d1, d2, d3] in the material frame
        material_axes: 3x3 rotation matrix (rows = new axis vectors)

    Returns:
        Diagonal components of the rotated tensor in the simulation frame
    """
    return [sum(material_axes[i][k] ** 2 * diag[k] for k in range(3)) for i in range(3)]


def _resolved_to_material_data(
    resolved: ResolvedMaterial,
    wavelength_um: float,
    dispersive_model: DispersionModel | None = None,
) -> MaterialData:
    """Convert a ResolvedMaterial to a MaterialData with full tensor support.

    When ``dispersive_model`` is provided, populates
    ``epsilon_susceptibilities`` with Lorentzian poles and ``valid_freq_range``
    from the model's validity bounds. The epsilon_inf field is derived from
    the model's epsilon_inf, and epsilon_diag is set to [eps_inf]*3.

    A ``cauchy`` ``dispersive_model`` is not rendered dispersively: there is no
    exact pole representation and none is fitted.  The material gets the
    constant permittivity ``resolved.permittivity`` (evaluated from the model at
    ``wavelength_um`` by the caller) and a ``UserWarning`` is emitted.

    Args:
        resolved: Evaluated material properties from the dispersion resolver
        wavelength_um: Simulation wavelength in um (for loss tangent conversion)
        dispersive_model: Optional DispersionModel for dispersive rendering

    Returns:
        MaterialData suitable for the MEEP config JSON
    """
    if resolved.permittivity is None:
        raise ValueError("ResolvedMaterial has no permittivity")

    data = MaterialData()

    if dispersive_model is not None and dispersive_model.type == "cauchy":
        eps_const = resolved.permittivity_scalar
        n_const = math.sqrt(eps_const) if eps_const is not None else float("nan")
        warnings.warn(
            f"MEEP cannot represent the Cauchy permittivity model "
            f"'{dispersive_model.source or 'unnamed'}' with Lorentzian poles "
            f"(none are fitted) and no Sellmeier model covers "
            f"wavelength={wavelength_um} um; rendering it non-dispersive with "
            f"eps={eps_const} (n={n_const:.5f}) evaluated at the simulation "
            f"centre wavelength. The index error grows away from "
            f"{wavelength_um} um.",
            stacklevel=3,
        )
        dispersive_model = None

    if dispersive_model is not None:
        poles = dispersion_model_to_meep_poles(dispersive_model)
        if poles:
            data.epsilon_susceptibilities = poles
        freq_range = _validity_to_freq_range(dispersive_model)
        if freq_range is not None:
            data.valid_freq_range = freq_range
        eps_inf = dispersive_model.epsilon_inf
        data.epsilon_diag = [eps_inf] * 3
    else:
        data.epsilon_diag = _as_list(resolved.permittivity, 3)

    if resolved.permeability is not None:
        data.mu_diag = _as_list(resolved.permeability, 3)

    freq_hz = C0 / (wavelength_um * 1e-6)

    cond_scalar = resolved.conductivity_scalar
    if cond_scalar is not None and cond_scalar > 0:
        if _is_tensor(resolved.conductivity):
            data.D_conductivity_diag = _as_list(resolved.conductivity, 3)
        else:
            data.D_conductivity = cond_scalar

    lt_scalar = resolved.loss_tangent_scalar
    has_cond = data.D_conductivity is not None or data.D_conductivity_diag is not None
    if lt_scalar is not None and lt_scalar > 0 and not has_cond:
        if _is_tensor(resolved.loss_tangent):
            eps_diag = _as_list(resolved.permittivity, 3) or [1.0] * 3
            lt_list = _as_list(resolved.loss_tangent, 3)
            data.D_conductivity_diag = [
                loss_tangent_to_conductivity(lt, eps, freq_hz)
                for lt, eps in zip(
                    lt_list or [],
                    eps_diag,
                    strict=False,
                )
            ]
        else:
            eps_r = resolved.permittivity_scalar or 1.0
            data.D_conductivity = loss_tangent_to_conductivity(
                lt_scalar, eps_r, freq_hz
            )

    if (
        resolved.material_axes is not None
        and not _is_identity_axes(resolved.material_axes)
        and data.epsilon_diag is not None
    ):
        principal = data.epsilon_diag
        data.epsilon_offdiag = _rotate_diagonal_tensor(
            principal, resolved.material_axes
        )
        data.epsilon_diag = _rotated_diagonal(principal, resolved.material_axes)

    return data


def _find_dispersion_model(
    props: MaterialProperties,
    wavelength_um: float,
) -> DispersionModel | None:
    """Find the best dispersion model for a material at a given wavelength.

    Scans dispersion_models for one whose validity covers the wavelength.
    Falls back to models with unspecified validity. Returns None if no
    model covers the wavelength.

    Args:
        props: MaterialProperties with optional dispersion_models
        wavelength_um: Target wavelength in um

    Returns:
        DispersionModel if found, else None
    """
    for model in props.dispersion_models:
        if model.validity.covers_wavelength(wavelength_um):
            return model
    for model in props.dispersion_models:
        if model.validity.is_unspecified:
            return model
    return None


def _substitute_cauchy_with_sellmeier(
    props: MaterialProperties,
    model: DispersionModel,
    wavelength_um: float,
) -> DispersionModel:
    """Replace a ``cauchy`` model by a covering isotropic Sellmeier one, if any.

    MEEP can only render Lorentzian poles, which a Sellmeier model maps onto
    exactly. If the material has no isotropic Sellmeier model whose validity
    covers ``wavelength_um``, the Cauchy model is returned unchanged and
    :func:`_resolved_to_material_data` renders it non-dispersive with a warning.
    """
    if model.type != "cauchy":
        return model
    for candidate in props.dispersion_models:
        if (
            candidate.type == "sellmeier"
            and candidate.axis is None
            and candidate.validity.covers_wavelength(wavelength_um)
        ):
            return candidate
    return model


def resolve_materials(
    used_material_names: set[str],
    overrides: dict[str, MaterialProperties] | None = None,
    wavelength_um: float | None = None,
    overlay: dict[str, MaterialProperties] | None = None,
) -> dict[str, MaterialData]:
    """Resolve material names to optical properties for MEEP.

    Only resolves materials that actually have geometry (i.e., polygons
    extracted from the component). Materials present in the GDS but
    missing optical data emit a warning and are excluded from the config.

    When ``wavelength_um`` is provided, uses the frequency-aware dispersion
    resolver to evaluate Sellmeier/Lorentzian models at the target wavelength
    and populates anisotropic tensor fields (epsilon_diag, mu_diag,
    D_conductivity, epsilon_offdiag) from the resolved material.

    Args:
        used_material_names: Material names that appear in extracted geometry
        overrides: User-supplied material property overrides (from set_material())
        wavelength_um: Target wavelength in um. None = use legacy scalar lookup.
        overlay: PDK overlay dict (foundry-specific values).

    Returns:
        Dict mapping material name to MaterialData
    """
    bound_overrides = _resolve_material_overrides(overrides or {}, used_material_names)
    materials: dict[str, MaterialData] = {}

    for name in sorted(used_material_names):
        if name in bound_overrides:
            props = bound_overrides[name]
            if wavelength_um is not None:
                resolved = props.evaluate_at_wavelength(wavelength_um)
                if resolved.behavior == "conductive":
                    continue
                if resolved.permittivity is not None:
                    materials[name] = _resolved_to_material_data(
                        resolved, wavelength_um
                    )
                    continue
            else:
                cond = props.conductivity
                if isinstance(cond, list):
                    cond = cond[0]
                if cond is not None and cond >= ResolvedMaterial.CONDUCTIVITY_THRESHOLD:
                    continue
            if props.permittivity is None:
                warnings.warn(
                    f"Material override '{name}' has no permittivity -- "
                    f"skipping. Use set_material('{name}', permittivity=...)",
                    stacklevel=2,
                )
                continue
            materials[name] = MaterialData(
                epsilon_diag=_as_list(props.permittivity, 3),
            )
            continue

        db_props = get_material_properties(name)

        if wavelength_um is not None:
            resolved = resolve_material_at_wavelength(
                name, wavelength_um, overlay=overlay
            )
            if resolved is not None and resolved.behavior == "conductive":
                continue
            if resolved is not None and resolved.permittivity is not None:
                materials[name] = _resolved_to_material_data(resolved, wavelength_um)
                continue
        else:
            if db_props is not None and db_props.permittivity is not None:
                materials[name] = MaterialData(
                    epsilon_diag=_as_list(db_props.permittivity, 3),
                )
                continue

        if db_props is None:
            warnings.warn(
                f"Material '{name}' not found in database. "
                f"Use sim.set_material('{name}', permittivity=...) to add it.",
                stacklevel=2,
            )
        else:
            warnings.warn(
                f"Material '{name}' has no permittivity data "
                f"-- layer will be omitted from simulation. "
                f"Use sim.set_material('{name}', permittivity=...) to include it.",
                stacklevel=2,
            )

    return materials


def resolve_materials_with_dispersion(
    used_material_names: set[str],
    overrides: dict[str, MaterialProperties] | None = None,
    wavelength_um: float = 1.55,
    bandwidth_um: float = 0.1,
    dispersion: str = "auto",
    overlay: dict[str, MaterialProperties] | None = None,
    threshold: float = 0.005,
) -> dict[str, MaterialData]:
    """Resolve materials with dispersion-aware evaluation.

    Uses the frequency-aware resolver and the ``dispersion`` flag to decide
    whether each material should use constant or dispersive rendering.

    ``dispersion="auto"``: For each material, evaluate deps/eps across the
    source bandwidth. If > threshold, populate epsilon_susceptibilities with
    Lorentzian poles from the Sellmeier/Lorentzian model. Otherwise, use
    constant-epsilon rendering.

    ``cauchy`` models (e.g. silicon, Li 1980) have no exact pole representation.
    When dispersion would be enabled for such a material, a covering isotropic
    Sellmeier model of the same material supplies the poles if there is one;
    otherwise the material is rendered non-dispersive at the permittivity
    evaluated at ``wavelength_um`` and a ``UserWarning`` is emitted. No poles
    are fitted.

    ``dispersion="true"``: Force full dispersion for all materials that have
    dispersive models in the database.

    ``dispersion="false"``: Force constant-epsilon for all materials.

    Args:
        used_material_names: Material names that appear in extracted geometry
        overrides: User-supplied material property overrides
        wavelength_um: Center wavelength in um
        bandwidth_um: Source bandwidth in um
        dispersion: "auto", "true", or "false"
        overlay: PDK overlay dict (foundry-specific values)
        threshold: deps/eps threshold for auto-dispersion (default 0.5%)

    Returns:
        Dict mapping material name to MaterialData
    """
    bound_overrides = _resolve_material_overrides(overrides or {}, used_material_names)
    materials: dict[str, MaterialData] = {}
    force_dispersion = dispersion == "true"
    force_nodispersion = dispersion == "false"

    for name in sorted(used_material_names):
        resolved: ResolvedMaterial | None
        props: MaterialProperties | None = None

        if name in bound_overrides:
            override_props = bound_overrides[name]
            resolved = override_props.evaluate_at_wavelength(wavelength_um)
            props = override_props
        else:
            resolved = resolve_material_at_wavelength(
                name, wavelength_um, overlay=overlay
            )
            from gsim.common.stack.materials import _resolve_with_overlay

            props = _resolve_with_overlay(name, overlay)

        if resolved is not None and resolved.behavior == "conductive":
            continue

        if resolved is None or resolved.permittivity is None:
            warnings.warn(
                f"Material '{name}' has no permittivity data -- "
                f"layer will be omitted from simulation.",
                stacklevel=2,
            )
            continue

        if force_nodispersion:
            materials[name] = _resolved_to_material_data(resolved, wavelength_um)
            continue

        dispersive_model: DispersionModel | None = None
        if props is not None:
            dispersive_model = _find_dispersion_model(props, wavelength_um)
            if dispersive_model is not None:
                dispersive_model = _substitute_cauchy_with_sellmeier(
                    props, dispersive_model, wavelength_um
                )

        if dispersive_model is None or dispersive_model.type == "constant":
            materials[name] = _resolved_to_material_data(resolved, wavelength_um)
            continue

        if force_dispersion:
            materials[name] = _resolved_to_material_data(
                resolved, wavelength_um, dispersive_model=dispersive_model
            )
            continue

        need_disp = (
            props is not None
            and props.index_variation(wavelength_um, bandwidth_um) > threshold
        )
        if need_disp:
            materials[name] = _resolved_to_material_data(
                resolved, wavelength_um, dispersive_model=dispersive_model
            )
        else:
            materials[name] = _resolved_to_material_data(resolved, wavelength_um)

    return materials


def check_dispersion_needs(
    used_material_names: set[str],
    overrides: dict[str, MaterialProperties] | None = None,
    wavelength_um: float = 1.55,
    bandwidth_um: float = 0.1,
    threshold: float = 0.005,
    overlay: dict[str, MaterialProperties] | None = None,
) -> dict[str, bool]:
    """Check which materials need dispersion for the given bandwidth.

    Args:
        used_material_names: Material names that appear in extracted geometry
        overrides: User-supplied material property overrides
        wavelength_um: Center wavelength in um
        bandwidth_um: Source bandwidth in um
        threshold: Fractional index variation threshold (default 0.5%)
        overlay: PDK overlay dict (foundry-specific values)

    Returns:
        Dict mapping material name to whether dispersion is needed
    """
    bound_overrides = _resolve_material_overrides(overrides or {}, used_material_names)
    result: dict[str, bool] = {}

    for name in sorted(used_material_names):
        override = bound_overrides.get(name)
        if override is not None:
            result[name] = (
                override.index_variation(wavelength_um, bandwidth_um) > threshold
            )
        else:
            result[name] = should_enable_dispersion(
                name, wavelength_um, bandwidth_um, threshold, overlay=overlay
            )

    return result
