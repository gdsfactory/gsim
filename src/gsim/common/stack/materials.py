"""Material properties database for EM simulation.

PDK LayerStack typically only has material names (e.g., "aluminum", "tungsten").
This database provides the EM properties needed for Palace and MEEP simulation.

Dispersion models:
    Each material can store one or more dispersion models (Sellmeier, Cauchy,
    Lorentzian, or constant-epsilon), each annotated with a domain of validity
    and citation.  A material can have multiple models covering different
    frequency regimes (e.g. SiO2: Sellmeier for optical, constant epsilon for
    RF).

    When several models cover the requested wavelength the first one in the
    ``dispersion_models`` list wins, so list order is the precedence order.
    When no model covers it, the base ``permittivity`` / ``conductivity`` are
    returned flagged with ``within_validity=False``; at optical and infrared
    wavelengths (up to 100 um) :class:`DispersionCoverageWarning` is also emitted.

Unified tensor fields:
    ``permittivity``, ``conductivity``, ``loss_tangent``, and ``permeability``
    each accept either a scalar (isotropic) or a list of 3 floats (anisotropic).
    This replaces the old separate ``permittivity_diagonal`` etc. fields.

Resolution priority:
    1. dispersion_models evaluated at target frequency (-> permittivity)
    2. PDK overlay (constant-eps)
    3. ``permittivity`` scalar or tensor (directly specified)

Thermal properties:
    ``thermal_conductivity`` (W/m/K), ``specific_heat`` (J/kg/K),
    ``mass_density`` (kg/m^3) and ``dn_dT`` (1/K at 1550 nm) are optional
    scalar fields read by the thermal solver through
    :func:`thermal_properties`. The EM backends ignore them.
"""

from __future__ import annotations

import contextlib
import math
import warnings
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from scipy.constants import c as C0  # noqa: N812

if TYPE_CHECKING:
    from gsim.common.stack.extractor import LayerStack

from gsim.common.materials.si_li_293k import li_coefficients

# Dispersion model types that are defined in the wavelength/optical domain.
# When one of them is selected the base (RF) conductivity is dropped.
_OPTICAL_MODEL_TYPES = ("sellmeier", "cauchy", "lorentzian")

# Prefix of ``ResolvedMaterial.validity_note`` when no model covers the request
# (lets ``resolve_material_at_wavelength`` avoid warning a second time).
_NO_COVERAGE_NOTE = "no dispersion model covers"


# Relative slack on validity-range edges when a frequency is converted to a
# wavelength or back (floating-point round trip), far below any physical scale.
_EDGE_RTOL = 1e-9

# The no-coverage warning is limited to the optical/infrared domain (wavelengths
# up to 100 um, i.e. above 3 THz). At RF the built-in constant models carry
# PDK ranges that are narrower than typical sweeps, and a warning there would
# fire on every RF run; the result is still flagged ``within_validity=False``.
_COVERAGE_WARNING_MAX_WAVELENGTH_UM = 100.0


# Thermal properties carried by ``MaterialProperties``. They are read by the
# thermal solver only; the EM backends (Palace, MEEP, femwell) ignore them.
THERMAL_FIELDS = ("thermal_conductivity", "specific_heat", "mass_density", "dn_dT")


class DispersionCoverageWarning(UserWarning):
    """No dispersion model of a material covers the requested wavelength.

    The base ``permittivity`` / ``conductivity`` of the material are returned
    instead and are not validated at that wavelength.
    """


class ValidityRange(BaseModel):
    """Frequency or wavelength range over which a dispersion model is valid.

    Either ``valid_frequency`` or ``valid_wavelength`` should be provided
    (not both). If both are None the validity is unspecified (unknown).
    """

    model_config = ConfigDict(validate_assignment=True)

    valid_frequency: tuple[float, float] | None = Field(
        default=None,
        description="Frequency range in Hz: (f_min, f_max). None = unspecified.",
    )
    valid_wavelength: tuple[float, float] | None = Field(
        default=None,
        description="Wavelength range in um: (wl_min, wl_max). None = unspecified.",
    )

    @property
    def is_unspecified(self) -> bool:
        """Check if neither frequency nor wavelength range is specified."""
        return self.valid_frequency is None and self.valid_wavelength is None

    def covers_frequency(self, freq_hz: float) -> bool:
        """Check if a frequency in Hz falls within this validity range."""
        if self.valid_frequency is not None:
            return self.valid_frequency[0] <= freq_hz <= self.valid_frequency[1]
        if self.valid_wavelength is not None:
            wl_um = C0 / freq_hz * 1e6
            lo, hi = self.valid_wavelength
            return lo * (1 - _EDGE_RTOL) <= wl_um <= hi * (1 + _EDGE_RTOL)
        return False

    def covers_wavelength(self, wl_um: float) -> bool:
        """Check if a wavelength in um falls within this validity range."""
        if self.valid_wavelength is not None:
            return self.valid_wavelength[0] <= wl_um <= self.valid_wavelength[1]
        if self.valid_frequency is not None:
            freq_hz = C0 / (wl_um * 1e-6)
            lo, hi = self.valid_frequency
            # A frequency range converted from a wavelength (or vice versa) can
            # miss its own edge by one rounding error (10 GHz -> 29979.2458 um
            # -> 1.0000000000000002e10 Hz); accept that.
            return lo * (1 - _EDGE_RTOL) <= freq_hz <= hi * (1 + _EDGE_RTOL)
        return False


class SellmeierTerm(BaseModel):
    """One term of the Sellmeier equation: n^2-1 = B*lam^2/(lam^2-C).

    C is stored as C (in um^2), i.e. already squared.
    """

    model_config = ConfigDict(validate_assignment=True)

    B: float
    C: float

    sigma_diagonal: list[float] | None = Field(
        default=None,
        description="Anisotropic oscillator strength [sx, sy, sz]. None = isotropic.",
    )

    def n_squared_contribution(self, wavelength_um: float) -> float:
        """Compute the Sellmeier term's contribution to n^2 at a given wavelength."""
        lam_sq = wavelength_um**2
        return self.B * lam_sq / (lam_sq - self.C)


class LorentzianTerm(BaseModel):
    """One Lorentzian susceptibility pole.

    eps(w) = eps_inf + sigma / (w0^2 - w^2 - i*gamma*w)

    All frequencies in MEEP normalized units (1/um).
    """

    model_config = ConfigDict(validate_assignment=True)

    frequency: float = Field(gt=0, description="Resonance frequency w0 (1/um)")
    gamma: float = Field(ge=0, description="Damping rate gamma (1/um)")
    sigma: float = Field(gt=0, description="Oscillator strength sigma")

    sigma_diagonal: list[float] | None = Field(
        default=None,
        description="Anisotropic strength [sx, sy, sz]. None = isotropic.",
    )


class DispersionModel(BaseModel):
    """A single dispersion model with validity range and citation.

    Supports four model types:
    - ``sellmeier``: Sellmeier equation with B, C terms (optical)
    - ``cauchy``: permittivity series in inverse even powers of wavelength,
      ``eps = epsilon_inf + sum_k A_k / lambda^(2k)`` (k = 1, 2, ...) with
      ``cauchy_terms = [A_1, A_2, ...]`` in um^(2k)
    - ``lorentzian``: Lorentzian susceptibility poles (general dispersive)
    - ``constant``: Constant permittivity (single-frequency)

    Per-axis anisotropic models:
        Set ``axis`` to ``"xx"``, ``"yy"``, or ``"zz"`` to restrict a model
        to one dielectric-tensor component.  When a material has per-axis
        models covering the target wavelength,
        :meth:`MaterialProperties.evaluate_at_wavelength` combines them
        into a tensor permittivity ``[eps_xx, eps_yy, eps_zz]``.
        Models with ``axis=None`` are isotropic (apply to all axes) and
        serve as fallback for axes without a dedicated model.
    """

    model_config = ConfigDict(validate_assignment=True)

    type: Literal["sellmeier", "cauchy", "lorentzian", "constant"]
    axis: Literal["xx", "yy", "zz"] | None = Field(
        default=None,
        description=(
            "Dielectric-tensor component this model applies to. "
            "None = isotropic (all axes)."
        ),
    )

    sellmeier_terms: list[SellmeierTerm] | None = Field(
        default=None,
        description="Sellmeier B, C terms. Required when type='sellmeier'.",
    )
    cauchy_terms: list[float] | None = Field(
        default=None,
        description=(
            "Coefficients [A_1, A_2, ...] of eps = epsilon_inf + sum_k "
            "A_k / lambda^(2k), A_k in um^(2k). Required when type='cauchy'."
        ),
    )
    lorentzian_terms: list[LorentzianTerm] | None = Field(
        default=None,
        description="Lorentzian poles. Required when type='lorentzian'.",
    )
    permittivity: float | None = Field(
        default=None,
        ge=1.0,
        description="Constant relative permittivity. For type='constant'.",
    )

    epsilon_inf: float = Field(
        default=1.0,
        ge=1.0,
        description="High-frequency permittivity eps_inf for Lorentzian/Sellmeier.",
    )

    validity: ValidityRange = Field(
        default_factory=ValidityRange,
        description="Validity range of this model.",
    )
    source: str = Field(
        default="",
        description="Citation string (paper, PDK, etc.).",
    )

    @model_validator(mode="after")
    def _check_cauchy_terms(self) -> DispersionModel:
        """A ``cauchy`` model must carry at least one coefficient."""
        if self.type == "cauchy" and not self.cauchy_terms:
            raise ValueError("Cauchy model requires non-empty cauchy_terms")
        return self

    def _cauchy_permittivity(self, wavelength_um: float) -> float:
        """Evaluate eps = epsilon_inf + sum_k A_k / lambda^(2k)."""
        if not self.cauchy_terms:
            raise ValueError("Cauchy model has no terms")
        eps = self.epsilon_inf
        for k, coefficient in enumerate(self.cauchy_terms, start=1):
            eps += coefficient / wavelength_um ** (2 * k)
        return eps

    def evaluate_n(self, wavelength_um: float) -> float:
        """Evaluate the refractive index at a given wavelength in um."""
        if self.type == "cauchy":
            eps = self._cauchy_permittivity(wavelength_um)
            if eps < 0:
                raise ValueError(
                    f"Cauchy model gives n^2<0 at wavelength={wavelength_um} um "
                    f"(likely outside validity range)"
                )
            return math.sqrt(eps)

        if self.type == "sellmeier":
            if not self.sellmeier_terms:
                raise ValueError("Sellmeier model has no terms")
            n_sq = self.epsilon_inf
            for term in self.sellmeier_terms:
                n_sq += term.n_squared_contribution(wavelength_um)
            if n_sq < 0:
                raise ValueError(
                    f"Sellmeier model gives n^2<0 at wavelength={wavelength_um} um "
                    f"(likely outside validity range)"
                )
            return math.sqrt(n_sq)

        if self.type == "constant":
            if self.permittivity is not None:
                return math.sqrt(self.permittivity)
            raise ValueError("Constant model has no permittivity")

        if self.type == "lorentzian":
            if self.lorentzian_terms is None:
                raise ValueError("Lorentzian model has no terms")
            freq = 1.0 / wavelength_um
            eps_real = self.epsilon_inf
            for pole in self.lorentzian_terms:
                w0_sq = pole.frequency**2
                w_sq = freq**2
                denom_real = w0_sq - w_sq
                denom_mag_sq = denom_real**2 + (pole.gamma * freq) ** 2
                if denom_mag_sq == 0:
                    continue
                eps_real += pole.sigma * denom_real / denom_mag_sq
            if eps_real < 1.0:
                raise ValueError(
                    f"Lorentzian model gives eps<1 at lambda={wavelength_um} um"
                )
            return math.sqrt(eps_real)

        raise ValueError(f"Unknown dispersion model type: {self.type}")

    def evaluate_permittivity(self, wavelength_um: float) -> float:
        """Evaluate the relative permittivity at a given wavelength in um."""
        if self.type == "constant" and self.permittivity is not None:
            return self.permittivity
        if self.type == "cauchy":
            eps = self._cauchy_permittivity(wavelength_um)
            if eps < 0:
                raise ValueError(
                    f"Cauchy model gives n^2<0 at wavelength={wavelength_um} um "
                    f"(likely outside validity range)"
                )
            return eps
        n = self.evaluate_n(wavelength_um)
        return n**2


def _as_list(val: float | list[float] | None, n: int = 3) -> list[float] | None:
    """Expand a scalar to a list of n identical values, or pass list through."""
    if val is None:
        return None
    if isinstance(val, list):
        return val
    return [val] * n


def _is_tensor(val: float | list[float] | None) -> bool:
    """Check if a value is an anisotropic tensor (list of 3)."""
    return isinstance(val, list)


_AXES: tuple[Literal["xx", "yy", "zz"], ...] = ("xx", "yy", "zz")


def _find_best_covering_model(
    models: list[DispersionModel],
    wavelength_um: float,
) -> DispersionModel | None:
    """Find the best model covering a wavelength from a list of candidates.

    Priority: covering model > unspecified-validity model > None.
    """
    covered: list[DispersionModel] = []
    unspecified: list[DispersionModel] = []
    for m in models:
        if m.validity.is_unspecified:
            unspecified.append(m)
        elif m.validity.covers_wavelength(wavelength_um):
            covered.append(m)
    if covered:
        return covered[0]
    if unspecified:
        return unspecified[0]
    return None


def _describe_validity(model: DispersionModel) -> str:
    """One-line description of a model's type and validity, for messages."""
    v = model.validity
    if v.valid_wavelength is not None:
        domain = f"{v.valid_wavelength[0]:g}-{v.valid_wavelength[1]:g} um"
    elif v.valid_frequency is not None:
        domain = f"{v.valid_frequency[0]:g}-{v.valid_frequency[1]:g} Hz"
    else:
        domain = "unspecified"
    return f"{model.type} ({domain})"


class ResolvedMaterial(BaseModel):
    """Result of evaluating a material's dispersion model at a specific frequency.

    Contains the scalar/tensor properties needed by solvers, plus metadata about
    which model was used and whether the evaluation frequency is within
    the model's validity range.

    Tensor fields (permittivity, conductivity, loss_tangent, permeability)
    accept a scalar (isotropic) or list of 3 floats (anisotropic).

    The ``behavior`` property returns "conductive" or "dielectric" based on
    the resolved properties at the evaluation frequency — a material can be
    conductive at RF and dielectric at optical wavelengths.
    """

    model_config = ConfigDict(validate_assignment=True, arbitrary_types_allowed=True)

    permittivity: float | list[float] | None = Field(
        default=None,
        description="Relative permittivity. Scalar (isotropic) or [ex, ey, ez].",
    )
    conductivity: float | list[float] | None = Field(
        default=None, description="Conductivity S/m. Scalar or [sx, sy, sz]."
    )
    loss_tangent: float | list[float] | None = Field(
        default=None,
        description="Loss tangent. Scalar or [tx, ty, tz].",
    )
    permeability: float | list[float] | None = Field(
        default=None,
        description="Relative permeability. Scalar or [mx, my, mz].",
    )
    material_axes: list[list[float]] | None = None

    model_type: str = Field(default="", description="Type of dispersion model used")
    model_source: str = Field(default="", description="Citation of the model used")
    within_validity: bool = Field(
        default=True,
        description=(
            "Whether the evaluation frequency is within the model's validity range"
        ),
    )
    validity_note: str = Field(
        default="",
        description="Human-readable note about validity status",
    )

    CONDUCTIVITY_THRESHOLD: float = 1e4

    @property
    def behavior(self) -> Literal["conductive", "dielectric"]:
        """Frequency-aware classification.

        Conductive if significant conductivity
        and no dispersive permittivity model active, else dielectric.
        """
        cond = self.conductivity_scalar
        if (
            cond is not None
            and cond >= self.CONDUCTIVITY_THRESHOLD
            and self.model_type not in _OPTICAL_MODEL_TYPES
        ):
            return "conductive"
        return "dielectric"

    @property
    def permittivity_scalar(self) -> float | None:
        """Return scalar permittivity, or first element of tensor."""
        if self.permittivity is None:
            return None
        if isinstance(self.permittivity, list):
            return self.permittivity[0]
        return self.permittivity

    @property
    def conductivity_scalar(self) -> float | None:
        """Return scalar conductivity, or first element of tensor."""
        if self.conductivity is None:
            return None
        if isinstance(self.conductivity, list):
            return self.conductivity[0]
        return self.conductivity

    @property
    def loss_tangent_scalar(self) -> float | None:
        """Return scalar loss tangent, or first element of tensor."""
        if self.loss_tangent is None:
            return None
        if isinstance(self.loss_tangent, list):
            return self.loss_tangent[0]
        return self.loss_tangent


class MaterialProperties(BaseModel):
    """EM and thermal properties for a material.

    Supports both legacy scalar properties and frequency-dependent dispersion
    models with validity ranges. Tensor fields (permittivity, conductivity,
    loss_tangent, permeability) accept a scalar (isotropic) or list of 3
    floats (anisotropic).

    The static ``type`` classification (conductor/dielectric/semiconductor)
    has been removed in favor of frequency-aware ``ResolvedMaterial.behavior``
    which correctly handles materials that are conductive at RF but dielectric
    at optical wavelengths.

    Resolution priority:
    1. dispersion_models evaluated at target frequency (-> permittivity)
        2. permittivity scalar or tensor (directly specified)

    The optional thermal fields (``thermal_conductivity``,
    ``specific_heat``, ``mass_density``, ``dn_dT``) are scalars in SI
    units; see :func:`thermal_properties`. Electrical resistivity for Joule
    heating is ``1 / conductivity``.
    """

    model_config = ConfigDict(validate_assignment=True, arbitrary_types_allowed=True)

    conductivity: float | list[float] | None = Field(
        default=None, description="Conductivity S/m. Scalar or [sx, sy, sz]."
    )
    permittivity: float | list[float] | None = Field(
        default=None,
        description="Relative permittivity. Scalar (isotropic) or [ex, ey, ez].",
    )
    loss_tangent: float | list[float] | None = Field(
        default=None,
        description="Loss tangent. Scalar or [tx, ty, tz].",
    )
    permeability: float | list[float] | None = Field(
        default=None,
        description="Relative permeability. Scalar or [mx, my, mz].",
    )
    material_axes: list[list[float]] | None = None

    dispersion_models: list[DispersionModel] = Field(
        default_factory=list,
        description="Frequency-dependent dispersion models with validity ranges.",
    )

    thermal_conductivity: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="Thermal conductivity k in W/m/K.",
    )
    specific_heat: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="Specific heat capacity c_p in J/kg/K.",
    )
    mass_density: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description="Mass density rho in kg/m^3.",
    )
    dn_dT: float | None = Field(  # noqa: N815 - physics symbol
        default=None,
        allow_inf_nan=False,
        description="Thermo-optic coefficient dn/dT in 1/K at 1550 nm.",
    )

    def to_dict(self) -> dict[str, object]:
        """Convert to dictionary for YAML/JSON output."""
        d: dict[str, object] = {}
        if self.conductivity is not None:
            d["conductivity"] = self.conductivity
        if self.permittivity is not None:
            d["permittivity"] = self.permittivity
        if self.loss_tangent is not None:
            d["loss_tangent"] = self.loss_tangent
        if self.permeability is not None:
            d["permeability"] = self.permeability
        if self.material_axes is not None:
            d["material_axes"] = self.material_axes
        if self.dispersion_models:
            d["dispersion_models"] = [m.model_dump() for m in self.dispersion_models]
        for key in THERMAL_FIELDS:
            value = getattr(self, key)
            if value is not None:
                d[key] = value
        return d

    def evaluate_at_wavelength(self, wavelength_um: float) -> ResolvedMaterial:
        """Evaluate material properties at a specific wavelength.

        Resolution strategy:
        1. Group dispersion_models by ``axis`` (None = isotropic).
        2. If any per-axis models exist, evaluate each axis independently,
           falling back to isotropic models for uncovered axes.  The
           result is a tensor permittivity [eps_xx, eps_yy, eps_zz].
        3. If only isotropic models, pick the best covering one (scalar).
        4. If no dispersion models, fall back to the permittivity field.

        If dispersion models exist but none covers the wavelength (and the
        material is not a conductor), the base values are returned with
        ``within_validity=False``, and :class:`DispersionCoverageWarning` is
        emitted for wavelengths up to 100 um (not at RF).
        When a wavelength-domain model (Sellmeier, Cauchy, Lorentzian) is
        selected, the base ``conductivity`` is dropped.
        """
        axis_models: dict[str | None, list[DispersionModel]] = {
            None: [],
            "xx": [],
            "yy": [],
            "zz": [],
        }
        for model in self.dispersion_models:
            axis_models[model.axis].append(model)

        has_anisotropic = any(
            axis_models[ax]
            for ax in _AXES  # type: ignore[arg-type]
        )

        base = ResolvedMaterial(
            permittivity=self.permittivity,
            conductivity=self.conductivity,
            loss_tangent=self.loss_tangent,
            permeability=self.permeability,
            material_axes=self.material_axes,
        )

        if has_anisotropic:
            eps_components: list[float] = []
            model_types: set[str] = set()
            model_sources: list[str] = []
            all_within_validity = True
            validity_notes: list[str] = []

            for ax in _AXES:
                model = _find_best_covering_model(
                    axis_models[ax],
                    wavelength_um,  # type: ignore[arg-type]
                )
                if model is None:
                    model = _find_best_covering_model(axis_models[None], wavelength_um)
                if model is None:
                    eps_components.append(1.0)
                    validity_notes.append(f"{ax}: no model found, using eps=1.0")
                    all_within_validity = False
                    continue

                eps_components.append(model.evaluate_permittivity(wavelength_um))
                model_types.add(model.type)
                if model.source:
                    model_sources.append(f"{ax}({model.source})")
                if model.validity.is_unspecified:
                    validity_notes.append(
                        f"{ax}: validity unspecified ({model.source or 'unknown'})"
                    )

            base.permittivity = eps_components
            if any(t in _OPTICAL_MODEL_TYPES for t in model_types):
                base.conductivity = None
            base.model_type = "/".join(sorted(model_types)) if model_types else ""
            base.model_source = "; ".join(model_sources) if model_sources else ""
            base.within_validity = all_within_validity
            base.validity_note = "; ".join(validity_notes) if validity_notes else ""
            return base

        if self.dispersion_models:
            selected = _find_best_covering_model(self.dispersion_models, wavelength_um)
        else:
            selected = None

        within_validity = True
        validity_note = ""

        if selected is not None and selected.validity.is_unspecified:
            validity_note = (
                f"validity range unspecified (source: {selected.source or 'unknown'})"
            )
            warnings.warn(
                f"Material model for evaluation at wavelength={wavelength_um} um "
                f"has unspecified validity range. {validity_note}",
                stacklevel=3,
            )

        if selected is not None:
            eps = selected.evaluate_permittivity(wavelength_um)
            base.permittivity = (
                self.permittivity if _is_tensor(self.permittivity) else eps
            )
            if selected.type in _OPTICAL_MODEL_TYPES:
                base.conductivity = None
            base.model_type = selected.type
            base.model_source = selected.source
            base.within_validity = within_validity
            base.validity_note = validity_note
            return base

        cond = self.conductivity
        if isinstance(cond, list):
            cond = cond[0]
        is_conductor = cond is not None and cond >= 1e4

        # Dispersion models exist but none covers this wavelength: the base
        # values are not validated here. Say so, loudly and in the result.
        # Conductors are exempt (they never need a permittivity model).
        if self.dispersion_models and not is_conductor:
            ranges = "; ".join(_describe_validity(m) for m in self.dispersion_models)
            freq_text = (
                f" (frequency={C0 / (wavelength_um * 1e-6):.6g} Hz)"
                if wavelength_um > 0
                else ""
            )
            validity_note = (
                f"{_NO_COVERAGE_NOTE} wavelength={wavelength_um:.6g} um{freq_text}; "
                f"models: {ranges}. Base permittivity/conductivity are not "
                f"validated at this wavelength"
            )
            if 0 < wavelength_um <= _COVERAGE_WARNING_MAX_WAVELENGTH_UM:
                warnings.warn(validity_note, DispersionCoverageWarning, stacklevel=3)
            base.within_validity = False
            base.validity_note = validity_note
            return base

        if self.permittivity is not None:
            base.within_validity = True
            base.validity_note = "constant permittivity (no dispersion models)"
            return base

        base.within_validity = False
        if is_conductor:
            base.validity_note = "conductive material (no permittivity needed)"
        else:
            base.validity_note = "no permittivity data available"
        return base

    def evaluate_at_frequency(self, freq_hz: float) -> ResolvedMaterial:
        """Evaluate material properties at a specific frequency in Hz."""
        wavelength_um = C0 / freq_hz * 1e6
        return self.evaluate_at_wavelength(wavelength_um)

    def index_variation(self, wavelength_um: float, bandwidth_um: float) -> float:
        """Compute fractional permittivity variation deps/eps across a bandwidth.

        Returns 0.0 if the material has no dispersive model or constant eps.
        """
        if not self.dispersion_models:
            return 0.0

        wl_min = wavelength_um - bandwidth_um / 2
        wl_max = wavelength_um + bandwidth_um / 2

        # This is a probe at three wavelengths; the caller has already resolved
        # (and been warned about) the centre wavelength, so do not repeat the
        # coverage warning here.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DispersionCoverageWarning)

            resolved_center = self.evaluate_at_wavelength(wavelength_um)
            eps_center = resolved_center.permittivity_scalar
            if eps_center is None or eps_center == 0:
                return 0.0

            try:
                eps_min = (
                    self.evaluate_at_wavelength(wl_min).permittivity_scalar
                    or eps_center
                )
                eps_max = (
                    self.evaluate_at_wavelength(wl_max).permittivity_scalar
                    or eps_center
                )
            except (ValueError, ZeroDivisionError):
                return 0.0

        delta_eps = max(abs(eps_max - eps_center), abs(eps_min - eps_center))
        return delta_eps / eps_center

    @classmethod
    def conductor(cls, conductivity: float = 5.8e7) -> MaterialProperties:
        """Create a conductor material with the given conductivity in S/m."""
        return cls(conductivity=conductivity)

    @classmethod
    def dielectric(
        cls, permittivity: float, loss_tangent: float = 0.0
    ) -> MaterialProperties:
        """Create a dielectric material with permittivity and loss tangent."""
        return cls(permittivity=permittivity, loss_tangent=loss_tangent)


def make_doped_material(
    name: str,
    conductivity: float,
    *,
    permittivity: float = 11.9,
    fmax: float = 200e9,
    source: str | None = None,
) -> MaterialProperties:
    """Create ``MaterialProperties`` for a doped semiconductor.

    Doped silicon (and similar semiconductors) are modelled with a finite
    Drude conductivity ``sigma`` and a constant relative permittivity that
    is valid up to ``fmax`` (in Hz).  This is the building block used by
    :func:`make_doped_materials` and the doping-profile helpers.

    Args:
        name: Material name (used to label the dispersion-model source).
        conductivity: DC conductivity in S/m (e.g. from ``sigma = q*mu*N``).
        permittivity: Relative permittivity (default: 11.9 for silicon).
        fmax: Upper frequency of the validity range in Hz.
        source: Optional citation/source string.  Defaults to
            ``"doped Si ({name}) -- Drude sigma"``.

    Returns:
        A ``MaterialProperties`` instance with a constant dispersion model.
    """
    source = source or f"doped Si ({name}) -- Drude sigma"
    return MaterialProperties(
        permittivity=permittivity,
        conductivity=conductivity,
        dispersion_models=[
            DispersionModel(
                type="constant",
                permittivity=permittivity,
                validity=ValidityRange(valid_frequency=(0, fmax)),
                source=source,
            )
        ],
    )


def make_doped_materials(
    entries: (
        dict[str, float]
        | Iterable[tuple[str, float]]
        | Iterable[tuple[str, float, float, str]]
    ),
    *,
    permittivity: float = 11.9,
    fmax: float = 200e9,
    source_prefix: str = "doped Si",
) -> dict[str, MaterialProperties]:
    """Create a dict of doped-material ``MaterialProperties``.

    Each entry describes one doping region and is either a ``(name, sigma)``
    pair (using the shared *permittivity* / *fmax*) or a 4-tuple
    ``(name, permittivity, sigma, source)`` for full control.

    Args:
        entries: ``{name: sigma}`` dict, ``[(name, sigma), ...]`` list, or
            ``[(name, permittivity, sigma, source), ...]`` list.
        permittivity: Relative permittivity for 2-tuple entries.
        fmax: Upper validity frequency in Hz for 2-tuple entries.
        source_prefix: Source label prefix for 2-tuple entries.

    Returns:
        Dict mapping each name to a ``MaterialProperties`` instance.

    Examples:
        >>> make_doped_materials({"pp_slab_0": 2e4, "pp_slab_1": 8e4})
        >>> make_doped_materials([("p_rib", 11.9, 1.6e3, "junction")])
    """
    items: list[tuple[str, float, float, str]] = []

    if isinstance(entries, dict):
        for name, sigma in cast(dict[str, float], entries).items():
            items.append(
                (name, permittivity, sigma, f"{source_prefix} ({name}) -- Drude sigma")
            )
    else:
        for entry in entries:
            if len(entry) == 2:
                name, sigma = entry
                items.append(
                    (
                        name,
                        permittivity,
                        sigma,
                        f"{source_prefix} ({name}) -- Drude sigma",
                    )
                )
            elif len(entry) == 4:
                items.append(entry)
            else:
                msg = (
                    "Entries must be (name, sigma) or (name, permittivity, "
                    f"sigma, source) tuples, got {entry!r}"
                )
                raise ValueError(msg)

    materials: dict[str, MaterialProperties] = {}
    for name, eps, sigma, source in items:
        materials[name] = make_doped_material(
            name,
            sigma,
            permittivity=eps,
            fmax=fmax,
            source=source,
        )

    return materials


# Silicon, Li 1980 at the 293 K reference temperature: n^2 = eps + A / lambda^2.
# The numbers are computed from the same function that backs the
# ``Si-Li-293K`` material card, so there is one source for them.
_SI_LI_293K_EPS, _SI_LI_293K_A = li_coefficients(293.0)

MATERIALS_DB: dict[str, MaterialProperties] = {
    "aluminum": MaterialProperties(
        conductivity=3.77e7,
        # Thermal: Incropera, Fundamentals of Heat and Mass Transfer, Table A.1.
        thermal_conductivity=237.0,
        specific_heat=903.0,
        mass_density=2702.0,
        dispersion_models=[
            DispersionModel(
                type="constant",
                permittivity=1.0,
                validity=ValidityRange(valid_frequency=(0, 100e9)),
                source="conductivity: standard value",
            ),
        ],
    ),
    "copper": MaterialProperties(
        conductivity=5.8e7,
        # Thermal: Incropera, Fundamentals of Heat and Mass Transfer, Table A.1.
        thermal_conductivity=401.0,
        specific_heat=385.0,
        mass_density=8933.0,
        dispersion_models=[
            DispersionModel(
                type="constant",
                permittivity=1.0,
                validity=ValidityRange(valid_frequency=(0, 100e9)),
                source="conductivity: standard value",
            ),
        ],
    ),
    "tungsten": MaterialProperties(
        conductivity=1.82e7,
        # Thermal: bulk handbook values (Incropera, Table A.1).
        thermal_conductivity=174.0,
        specific_heat=132.0,
        mass_density=19300.0,
        dispersion_models=[
            DispersionModel(
                type="constant",
                permittivity=1.0,
                validity=ValidityRange(valid_frequency=(0, 100e9)),
                source="conductivity: standard value",
            ),
        ],
    ),
    "gold": MaterialProperties(
        conductivity=4.1e7,
        # Thermal: Incropera, Fundamentals of Heat and Mass Transfer, Table A.1.
        thermal_conductivity=317.0,
        specific_heat=129.0,
        mass_density=19300.0,
        dispersion_models=[
            DispersionModel(
                type="constant",
                permittivity=1.0,
                validity=ValidityRange(valid_frequency=(0, 100e9)),
                source="conductivity: standard value",
            ),
        ],
    ),
    "TiN": MaterialProperties(
        conductivity=5.0e6,
        # Thermal: Jacques et al. heater model (Table 3, via Tidy3D). Thin
        # films vary ~10-30 W/m/K; override with the foundry value.
        thermal_conductivity=28.0,
        specific_heat=598.0,
        mass_density=5240.0,
        dispersion_models=[
            DispersionModel(
                type="constant",
                permittivity=1.0,
                validity=ValidityRange(valid_frequency=(0, 100e9)),
                source="conductivity: IHP SG13G2",
            ),
        ],
    ),
    "poly_si": MaterialProperties(
        conductivity=1.0e5,
        dispersion_models=[
            DispersionModel(
                type="constant",
                permittivity=1.0,
                validity=ValidityRange(valid_frequency=(0, 100e9)),
                source="conductivity: IHP SG13G2 (heavily doped polysilicon)",
            ),
        ],
    ),
    "SiO2": MaterialProperties(
        permittivity=4.1,
        loss_tangent=0.0,
        # Thermal: Jacques/Tidy3D (fused silica 1.38 / 709 / 2203); deposited
        # oxide is ~10 % lower (Lee & Cahill, J. Appl. Phys. 81, 2590 (1997)).
        # dn/dT: deposited SiOx, Arbabi & Goddard, Opt. Lett. 38, 3878 (2013);
        # fused silica is 8.45e-6 (Leviton & Frey, arXiv 0805.0091).
        thermal_conductivity=1.38,
        specific_heat=709.0,
        mass_density=2203.0,
        dn_dT=0.95e-5,
        dispersion_models=[
            DispersionModel(
                type="sellmeier",
                sellmeier_terms=[
                    SellmeierTerm(B=0.6961663, C=0.0684043**2),
                    SellmeierTerm(B=0.4079426, C=0.1162414**2),
                    SellmeierTerm(B=0.8974794, C=9.896161**2),
                ],
                validity=ValidityRange(valid_wavelength=(0.21, 6.7)),
                source="Malitson 1965 (meep: fused_quartz)",
            ),
            DispersionModel(
                type="constant",
                permittivity=4.1,
                validity=ValidityRange(valid_frequency=(0, 10e9)),
                source="IHP SG13G2 PDK",
            ),
        ],
    ),
    "passive": MaterialProperties(
        permittivity=6.6,
        loss_tangent=0.0,
        dispersion_models=[
            DispersionModel(
                type="constant",
                permittivity=6.6,
                validity=ValidityRange(valid_frequency=(0, 10e9)),
                source="IHP SG13G2 passivation layer",
            ),
        ],
    ),
    "Si3N4": MaterialProperties(
        permittivity=7.5,
        loss_tangent=0.001,
        # Thermal: amorphous LPCVD film, low confidence (film k ~2-3 W/m/K,
        # bulk ceramic 16-30); override with the foundry value.
        # dn/dT: Arbabi & Goddard, Opt. Lett. 38, 3878 (2013).
        thermal_conductivity=2.5,
        specific_heat=700.0,
        mass_density=3100.0,
        dn_dT=2.45e-5,
        dispersion_models=[
            DispersionModel(
                type="sellmeier",
                sellmeier_terms=[
                    SellmeierTerm(B=3.0249, C=0.1353406**2),
                    SellmeierTerm(B=40314, C=1239.842**2),
                ],
                validity=ValidityRange(valid_wavelength=(0.31, 5.504)),
                source="Luke et al. 2015 (meep: Si3N4_NIR)",
            ),
            DispersionModel(
                type="constant",
                permittivity=7.5,
                validity=ValidityRange(valid_frequency=(0, 10e9)),
                source="IHP SG13G2 PDK",
            ),
        ],
    ),
    "polyimide": MaterialProperties(
        permittivity=3.4,
        loss_tangent=0.002,
        dispersion_models=[
            DispersionModel(
                type="constant",
                permittivity=3.4,
                validity=ValidityRange(valid_frequency=(0, 10e9)),
                source="IHP SG13G2 PDK",
            ),
        ],
    ),
    "air": MaterialProperties(
        permittivity=1.0,
        loss_tangent=0.0,
        # Thermal: 300 K, 1 atm (Jacques et al., via Tidy3D).
        thermal_conductivity=0.026,
        specific_heat=1007.0,
        mass_density=1.177,
    ),
    "vacuum": MaterialProperties(
        permittivity=1.0,
        loss_tangent=0.0,
    ),
    "silicon": MaterialProperties(
        permittivity=11.9,
        conductivity=2.0,
        # Thermal: bulk Si (Incropera Table A.1; Jacques/Tidy3D). A 220 nm
        # SOI film is ~90 W/m/K (Asheghi et al. 1998); override for thin films.
        # dn/dT: Frey, Leviton & Madison, Proc. SPIE 6273 (2006), at 1.55 um.
        thermal_conductivity=148.0,
        specific_heat=711.0,
        mass_density=2330.0,
        dn_dT=1.86e-4,
        # Precedence = list order (first covering model wins). Li 1980 is
        # listed first: it covers the O-band (1.2-14 um, which the Salzberg &
        # Villa range 1.36-11 um does not) and is the reference already used
        # by the ``Si-Li-293K`` material card. Where both apply (1.36-11 um)
        # Li therefore wins; Salzberg & Villa is kept as a reference model and
        # is what MEEP uses for Lorentzian poles over 1.36-11 um.
        dispersion_models=[
            DispersionModel(
                type="cauchy",
                cauchy_terms=[_SI_LI_293K_A],
                epsilon_inf=_SI_LI_293K_EPS,
                validity=ValidityRange(valid_wavelength=(1.2, 14)),
                source="Li 1980, J. Phys. Chem. Ref. Data 9, 561 (293 K)",
            ),
            DispersionModel(
                type="sellmeier",
                sellmeier_terms=[
                    SellmeierTerm(B=10.6684293, C=0.301516485**2),
                    SellmeierTerm(B=0.0030434748, C=1.13475115**2),
                    SellmeierTerm(B=1.54133408, C=1104**2),
                ],
                validity=ValidityRange(valid_wavelength=(1.36, 11)),
                source="Salzberg & Villa 1957 (meep: Si)",
            ),
            DispersionModel(
                type="constant",
                permittivity=11.9,
                validity=ValidityRange(valid_frequency=(0, 10e9)),
                source="IHP SG13G2 PDK",
            ),
        ],
    ),
    "sapphire": MaterialProperties(
        permittivity=[9.3, 9.3, 11.5],
        loss_tangent=[3e-5, 3e-5, 8.6e-5],
        permeability=[0.99999975, 0.99999975, 0.99999979],
        material_axes=[[0.8, 0.6, 0.0], [-0.6, 0.8, 0.0], [0.0, 0.0, 1.0]],
        dispersion_models=[
            DispersionModel(
                type="sellmeier",
                sellmeier_terms=[
                    SellmeierTerm(B=1.4313493, C=0.0726631**2),
                    SellmeierTerm(B=0.65054713, C=0.1193242**2),
                    SellmeierTerm(B=5.3414021, C=18.02825**2),
                ],
                validity=ValidityRange(valid_wavelength=(0.2, 5.0)),
                source="Malitson & Dodge 1972 (meep: Al2O3 ordinary)",
            ),
            DispersionModel(
                type="constant",
                permittivity=9.3,
                validity=ValidityRange(valid_frequency=(0, 10e9)),
                source="RF handbook value",
            ),
        ],
    ),
    "quartz": MaterialProperties(
        permittivity=4.5,
        dispersion_models=[
            DispersionModel(
                type="constant",
                permittivity=4.5,
                source="unspecified",
            ),
        ],
    ),
    "germanium": MaterialProperties(
        permittivity=16.0,
        dispersion_models=[
            DispersionModel(
                type="sellmeier",
                sellmeier_terms=[
                    SellmeierTerm(B=6.7288, C=0.6641159**2),
                    SellmeierTerm(B=0.21307, C=62.210127**2),
                ],
                epsilon_inf=9.28156,
                validity=ValidityRange(valid_wavelength=(2.5, 12)),
                source="Icenogle 1979 (meep: Ge, Barnes & Piltch)",
            ),
        ],
    ),
    "linbo3": MaterialProperties(
        dispersion_models=[
            DispersionModel(
                type="sellmeier",
                axis="xx",
                sellmeier_terms=[
                    SellmeierTerm(B=2.6734, C=0.01764),
                    SellmeierTerm(B=1.2290, C=0.05914),
                    SellmeierTerm(B=12.614, C=474.60),
                ],
                epsilon_inf=1.0,
                validity=ValidityRange(valid_wavelength=(0.4, 5.0)),
                source="Zelmon et al. 1997 (LiNbO3 ordinary, o-polarized)",
            ),
            DispersionModel(
                type="sellmeier",
                axis="yy",
                sellmeier_terms=[
                    SellmeierTerm(B=2.6734, C=0.01764),
                    SellmeierTerm(B=1.2290, C=0.05914),
                    SellmeierTerm(B=12.614, C=474.60),
                ],
                epsilon_inf=1.0,
                validity=ValidityRange(valid_wavelength=(0.4, 5.0)),
                source="Zelmon et al. 1997 (LiNbO3 ordinary, o-polarized)",
            ),
            DispersionModel(
                type="sellmeier",
                axis="zz",
                sellmeier_terms=[
                    SellmeierTerm(B=2.9804, C=0.02047),
                    SellmeierTerm(B=0.5981, C=0.0666),
                    SellmeierTerm(B=8.9543, C=416.08),
                ],
                epsilon_inf=1.0,
                validity=ValidityRange(valid_wavelength=(0.4, 5.0)),
                source="Zelmon et al. 1997 (LiNbO3 extraordinary, e-polarized)",
            ),
        ],
    ),
}

MATERIAL_ALIASES: dict[str, str] = {
    "Air": "air",
    "Al": "aluminum",
    "Aluminum": "aluminum",
    "Cu": "copper",
    "W": "tungsten",
    "Au": "gold",
    "Si": "silicon",
    "Ge": "germanium",
    "SiN": "Si3N4",
    "al": "aluminum",
    "cu": "copper",
    "w": "tungsten",
    "au": "gold",
    "tin": "TiN",
    "polysilicon": "poly_si",
    "poly": "poly_si",
    "oxide": "SiO2",
    "sio2": "SiO2",
    "nitride": "Si3N4",
    "sin": "Si3N4",
    "si3n4": "Si3N4",
    "si": "silicon",
    "ge": "germanium",
    "tfln": "linbo3",
    "lithium_niobate": "linbo3",
    # IHP SG13G2 >= 2.0 prefixes its process materials with the PDK name and
    # the alloy (e.g. ``alcu_sg13g2_metal1``).  Resolve those tokens to the
    # same bulk properties as their unprefixed counterparts so the stack
    # resolver stays strict without rejecting the PDK's own vocabulary.
    "sg13g2_cont": "tungsten",
    "sg13g2_vmim": "tungsten",
    "sg13g2_mim": "TiN",
    "alcu_sg13g2_metal1": "aluminum",
    "alcu_sg13g2_metal2": "aluminum",
    "alcu_sg13g2_metal3": "aluminum",
    "alcu_sg13g2_metal4": "aluminum",
    "alcu_sg13g2_metal5": "aluminum",
    "alcu_sg13g2_topmetal1": "aluminum",
    "alcu_sg13g2_topmetal2": "aluminum",
    "tungsten_sg13g2_via1": "tungsten",
    "tungsten_sg13g2_via2": "tungsten",
    "tungsten_sg13g2_via3": "tungsten",
    "tungsten_sg13g2_via4": "tungsten",
    "tungsten_sg13g2_topvia1": "tungsten",
    "tungsten_sg13g2_topvia2": "tungsten",
}


def _warn_material_spelling(name: str, registered: str) -> None:
    """Deprecate a match that required normalizing its spelling."""
    warnings.warn(
        f"Matching material {name!r} to {registered!r} by case or whitespace is "
        f"deprecated. Use the exact name {registered!r} or a declared alias.",
        DeprecationWarning,
        stacklevel=4,
    )


def _material_key(
    name: str, names: Collection[str], *, reserved: Collection[str] = ()
) -> str | None:
    """Match an exact name, a declared alias, or an unambiguous legacy spelling."""
    if name in names:
        return name
    canonical = MATERIAL_ALIASES.get(name, name)
    if canonical in names:
        return canonical if canonical not in reserved else None
    declared = [key for key in names if MATERIAL_ALIASES.get(key, key) == canonical]
    if declared:
        return (
            declared[0] if len(declared) == 1 and declared[0] not in reserved else None
        )
    folded = name.lower().strip()
    matches = [key for key in names if key.lower().strip() == folded]
    if len(matches) != 1 or matches[0] in reserved:
        return None
    (key,) = matches
    _warn_material_spelling(name, key)
    return key


def _resolve_material_overrides[T](
    overrides: Mapping[str, T],
    used_names: set[str],
    *,
    declared_names: Collection[str] = (),
) -> dict[str, T]:
    """Bind overrides to the actual names in a stack or mesh."""
    resolved: dict[str, T] = {}
    seen: set[str] = set()
    unmatched: list[str] = []
    collisions: list[str] = []
    names = used_names.union(declared_names)

    for name, value in overrides.items():
        key = _material_key(name, names)
        if key is None or key not in used_names:
            unmatched.append(name)
            continue
        if key in seen:
            collisions.append(name)
        seen.add(key)
        if name == key or key not in overrides:
            resolved[key] = value

    if collisions:
        warnings.warn(
            f"Duplicate material entries in overrides: {collisions}. Exact keys "
            "take precedence, otherwise the last legacy match is used.",
            stacklevel=3,
        )

    if unmatched:
        warnings.warn(
            f"Material overrides {sorted(unmatched)} do not match any "
            f"material in the geometry ({sorted(used_names)}). "
            "Check spelling/case.",
            stacklevel=3,
        )

    return resolved


def get_material_properties(material_name: str) -> MaterialProperties | None:
    """Look up a material by its exact name or a declared database alias."""
    if material_name in MATERIALS_DB:
        return MATERIALS_DB[material_name]
    if material_name in MATERIAL_ALIASES:
        return MATERIALS_DB[MATERIAL_ALIASES[material_name]]
    folded = material_name.lower().strip()
    if folded in MATERIAL_ALIASES:
        key = MATERIAL_ALIASES[folded]
        _warn_material_spelling(material_name, key)
        return MATERIALS_DB[key]
    key = _material_key(material_name, MATERIALS_DB)
    return MATERIALS_DB[key] if key is not None else None


def _resolve_with_overlay(
    material_name: str,
    overlay: dict[str, MaterialProperties] | None = None,
) -> MaterialProperties | None:
    """Look up material properties with optional PDK overlay.

    Priority: overlay entry > built-in database.
    Within the overlay, the exact spelling and declared database aliases
    take precedence over a legacy spelling.

    Args:
        material_name: Material name from PDK
        overlay: PDK overlay dict (merged into MATERIALS_DB for lookup)

    Returns:
        MaterialProperties if found, else None
    """
    if overlay:
        key = _material_key(material_name, overlay)
        if key is not None:
            return overlay[key]

    return get_material_properties(material_name)


def resolve_material_at_wavelength(
    material_name: str,
    wavelength_um: float,
    overrides: dict[str, MaterialProperties] | None = None,
    overlay: dict[str, MaterialProperties] | None = None,
) -> ResolvedMaterial | None:
    """Resolve a material's properties at a specific wavelength.

    Priority:
    1. User override (if provided)
    2. PDK overlay (if provided)
    3. Built-in database
    4. None + warning

    Args:
        material_name: Material name from PDK
        wavelength_um: Target wavelength in um
        overrides: User-supplied material property overrides
        overlay: PDK overlay dict (foundry-specific values)

    Returns:
        ResolvedMaterial with evaluated properties, or None if not found
    """
    override = _get_material_entry(overrides, material_name)
    if override is not None:
        return override.evaluate_at_wavelength(wavelength_um)

    props = _resolve_with_overlay(material_name, overlay)
    if props is not None:
        resolved = props.evaluate_at_wavelength(wavelength_um)
        if (
            not resolved.within_validity
            and resolved.validity_note
            and not resolved.validity_note.startswith(_NO_COVERAGE_NOTE)
            and resolved.behavior != "conductive"
        ):
            warnings.warn(
                f"Material '{material_name}' at wavelength={wavelength_um} um: "
                f"{resolved.validity_note}",
                stacklevel=2,
            )
        return resolved

    warnings.warn(
        f"Material '{material_name}' not found in database. "
        f"Available: {list(MATERIALS_DB.keys())}",
        stacklevel=2,
    )
    return None


def region_material_map(stack: LayerStack, regions: list[str]) -> dict[str, str]:
    """Map mesh region (physical-group) names to stack material names.

    A meshed region either is a layer of the stack, in which case it
    carries that layer's material, or it is not — a background medium
    like ``sio2`` or ``air``, or a generated Strip region — and then its
    own name is the material name. That fallback is the same
    stack-entry-wins-then-fall-back shape as
    :func:`resolve_stack_material` below, one level up: a region names a
    material, then the material names its properties.

    Args:
        stack: The layer stack the mesh was generated from.
        regions: 2D physical-group names on the mesh.

    Returns:
        ``{region_name: material_name}``.
    """
    mapping: dict[str, str] = {}
    for region in regions:
        layer = stack.layers.get(region)
        mapping[region] = layer.material if layer is not None else region
    return mapping


def _stack_material_names(stack: LayerStack) -> set[str]:
    """Names used by stack layers and bulk dielectric regions."""
    return {layer.material for layer in stack.layers.values()} | {
        region["material"] for region in stack.dielectrics if "material" in region
    }


def resolve_stack_material(
    name: str,
    entry: MaterialProperties | Mapping[str, Any] | None,
    wavelength_um: float,
) -> ResolvedMaterial | None:
    """Resolve one stack material, its own entry taking precedence.

    The rule both Backends read a meshed region's material by. The stack
    entry is authoritative: it either carries a full database record —
    dispersion models included — or the plain scalars a user supplied,
    and evaluating it as an override is what keeps those intact. The
    database is the fallback, for a material the stack names without
    describing, and for an entry that is no valid
    :class:`MaterialProperties` record at all.

    What each Backend does with the answer stays its own: femwell raises
    naming the region, Palace skips a conductive material and leaves an
    unresolvable entry as it was.

    Args:
        name: Material name, as the stack and the database know it.
        entry: The stack's entry for it — a record, a mapping of
            properties, or ``None`` when the stack only names it.
        wavelength_um: Wavelength to evaluate the properties at.

    Returns:
        The evaluated properties, or ``None`` when neither the entry nor
        the database resolves the material.
    """
    overrides: dict[str, MaterialProperties] | None = None
    if isinstance(entry, MaterialProperties):
        overrides = {name: entry}
    elif entry is not None:
        try:
            overrides = {name: MaterialProperties.model_validate(entry)}
        except ValidationError:
            overrides = None
    if overrides is None and get_material_properties(name) is None:
        return None
    return resolve_material_at_wavelength(name, wavelength_um, overrides=overrides)


@dataclass(frozen=True)
class ThermalProperties:
    """Thermal and thermo-optic properties of one material, in SI units.

    Attributes:
        thermal_conductivity: k in W/m/K.
        specific_heat: c_p in J/kg/K.
        mass_density: rho in kg/m^3.
        dn_dT: Thermo-optic coefficient in 1/K at 1550 nm.
        electrical_conductivity: sigma in S/m (Joule heating), taken from
            :attr:`MaterialProperties.conductivity`.
    """

    thermal_conductivity: float | None = None
    specific_heat: float | None = None
    mass_density: float | None = None
    dn_dT: float | None = None  # noqa: N815 - physics symbol
    electrical_conductivity: float | None = None


_THERMAL_PROPERTY_NAMES = (*THERMAL_FIELDS, "electrical_conductivity")


def _get_material_entry[T](
    mapping: Mapping[str, T] | None, name: str, *, reserved: Collection[str] = ()
) -> T | None:
    """Read an entry while protecting other known material names."""
    if mapping:
        key = _material_key(name, mapping, reserved=reserved)
        if key is not None:
            return mapping[key]
    return None


def _scalar_conductivity(
    value: float | list[float] | None, label: str, *, required: bool
) -> float | None:
    """Return an isotropic conductivity as a scalar.

    An anisotropic one has no scalar value: it is an error when the
    caller needs the conductivity, and left out (``None``) otherwise.
    """
    if value is None or not isinstance(value, list):
        return value
    if len(set(value)) == 1:
        return value[0]
    if not required:
        return None
    msg = (
        f"Material {label} has an anisotropic conductivity {value}; the "
        "thermal solver needs a scalar electrical conductivity."
    )
    raise ValueError(msg)


def thermal_properties(
    material: str | MaterialProperties,
    stack: LayerStack | None = None,
    overrides: Mapping[str, MaterialProperties | Mapping[str, Any]] | None = None,
    *,
    required: Iterable[str] = (),
) -> ThermalProperties:
    """Resolve a material's thermal properties.

    Each property is taken field by field from, highest priority first:
    *overrides*, the stack's entry for the material, then the built-in
    database. A stack entry that is no valid :class:`MaterialProperties`
    record is skipped, as in :func:`resolve_stack_material`.

    Args:
        material: Material name, or a :class:`MaterialProperties` record
            used as it stands.
        stack: Layer stack whose ``materials`` entry for the name applies.
        overrides: Per-run overrides keyed by material name, as records or
            plain property mappings. Use the stack's exact spelling.
        required: Field names of :class:`ThermalProperties` that must
            resolve to a value.

    Returns:
        The resolved :class:`ThermalProperties`.

    Raises:
        ValueError: If the material is unknown, a required field is
            unknown or unset, or the electrical conductivity is required
            and anisotropic (an anisotropic one that is not required
            resolves to ``None``).
    """
    required = tuple(required)
    unknown = [f for f in required if f not in _THERMAL_PROPERTY_NAMES]
    if unknown:
        msg = (
            f"Unknown thermal property name(s) {unknown}; "
            f"expected any of {list(_THERMAL_PROPERTY_NAMES)}."
        )
        raise ValueError(msg)

    # Lowest priority first; later sources overwrite set fields.
    sources: list[MaterialProperties] = []
    if isinstance(material, MaterialProperties):
        label = "(given record)"
        sources.append(material)
    else:
        label = f"'{material}'"
        db_entry = get_material_properties(material)
        if db_entry is not None:
            sources.append(db_entry)
        stack_entries = stack.materials if stack else {}
        declared_names = _stack_material_names(stack) if stack else set()
        stack_entry = _get_material_entry(
            stack_entries, material, reserved=declared_names
        )
        if isinstance(stack_entry, MaterialProperties):
            sources.append(stack_entry)
        elif stack_entry is not None:
            with contextlib.suppress(ValidationError):
                sources.append(MaterialProperties.model_validate(stack_entry))
        override = _get_material_entry(
            overrides, material, reserved=declared_names.union(stack_entries)
        )
        if override is not None:
            sources.append(
                override
                if isinstance(override, MaterialProperties)
                else MaterialProperties.model_validate(override)
            )
        if not sources:
            msg = (
                f"Material {label} is not in the overrides, the stack "
                "materials or the built-in database."
            )
            raise ValueError(msg)

    values: dict[str, float | list[float] | None] = dict.fromkeys(
        _THERMAL_PROPERTY_NAMES
    )
    for src in sources:
        for key in THERMAL_FIELDS:
            if (value := getattr(src, key)) is not None:
                values[key] = value
        if src.conductivity is not None:
            values["electrical_conductivity"] = src.conductivity
    values["electrical_conductivity"] = _scalar_conductivity(
        values["electrical_conductivity"],
        label,
        required="electrical_conductivity" in required,
    )

    missing = [f for f in required if values[f] is None]
    if missing:
        msg = (
            f"Material {label} has no {', '.join(missing)}; set it in the "
            "stack materials or pass it as an override."
        )
        raise ValueError(msg)
    return ThermalProperties(**values)  # ty: ignore[invalid-argument-type]


def should_enable_dispersion(
    material_name: str,
    wavelength_um: float,
    bandwidth_um: float,
    threshold: float = 0.005,
    overrides: dict[str, MaterialProperties] | None = None,
    overlay: dict[str, MaterialProperties] | None = None,
) -> bool:
    """Determine if dispersion should be enabled for a material.

    Compares deps/eps across the bandwidth against a threshold.

    Args:
        material_name: Material name
        wavelength_um: Center wavelength in um
        bandwidth_um: Source bandwidth in um
        threshold: Fractional index variation threshold (default 0.5%)
        overrides: User-supplied material property overrides
        overlay: PDK overlay dict (foundry-specific values)

    Returns:
        True if dispersion should be enabled
    """
    override = _get_material_entry(overrides, material_name)
    if override is not None:
        return override.index_variation(wavelength_um, bandwidth_um) > threshold

    props = _resolve_with_overlay(material_name, overlay)
    if props is not None:
        return props.index_variation(wavelength_um, bandwidth_um) > threshold

    return False
