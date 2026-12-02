"""Validation record support: a content digest identifying a reference curve."""

# Every construction check raises ValueError, also for a wrong type.
# ruff: noqa: TRY004

from __future__ import annotations

import hashlib
import math
import re
import struct
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from gsim.common.convergence import ConvergenceStudy
from gsim.common.fsv import (
    CONFIDENCE_CATEGORIES,
    FSVComparison,
    _check_array,
)

__all__ = [
    "VALIDATION_RECORD_FORMAT",
    "VALIDATION_RECORD_VERSION",
    "AcceptanceCriterion",
    "AssertedCriterion",
    "Comparison",
    "ConvergenceCriterion",
    "ConvergenceEntry",
    "CriterionOutcome",
    "FSVCriterion",
    "OutputQuantity",
    "RangeAxis",
    "Reference",
    "SolverInfo",
    "ValidationRecord",
    # Defined with the record file functions.
    "read_validation_record",  # noqa: F822
    "reference_digest",
    "write_validation_record",  # noqa: F822
]

#: Value of the ``format`` key in a saved validation record.
VALIDATION_RECORD_FORMAT = "gsim-validation-record"

#: Version of the saved validation-record layout.
VALIDATION_RECORD_VERSION = 1

_DIGEST_PREFIX = b"gsim-reference-v1\0"


def _feed(h: hashlib._Hash, name: str, a: np.ndarray) -> None:
    """Add one named array (name, length, little-endian float64 values) to ``h``."""
    h.update(name.encode("ascii") + b"\0" + str(len(a)).encode("ascii") + b"\0")
    # ``+ 0.0`` turns -0.0 into 0.0 so both hash identically.
    h.update(struct.pack(f"<{len(a)}d", *(a + 0.0)))


def reference_digest(y: ArrayLike, *, x: ArrayLike | None = None) -> str:
    """Return the SHA-256 digest identifying a reference curve.

    The digest covers ``x`` (if given) then ``y`` as little-endian float64
    values, so ``-0.0`` equals ``0.0``, integers equal floats and lists equal
    arrays. Each array is checked on its own (1-D, non-empty, real, finite);
    ``x`` need not be uniform or ascending and is hashed as given.

    Parameters:
        y: Reference values.
        x: Optional abscissa, the same length as ``y``.

    Returns:
        Lowercase hexadecimal SHA-256 string.

    Raises:
        ValueError: If an array is not real, finite, 1-D and non-empty, or the
            lengths differ.

    Example:
        >>> reference_digest([1.0, -0.0, 2.5])[:8]
        'ca5a3a97'
    """
    ya = _check_array("y", y, is_y=True)
    xa = None if x is None else _check_array("x", x, is_y=False)
    if xa is not None and len(xa) != len(ya):
        raise ValueError(f"x has {len(xa)} samples but y has {len(ya)}")
    h = hashlib.sha256(_DIGEST_PREFIX)
    if xa is not None:
        _feed(h, "x", xa)
    _feed(h, "y", ya)
    return h.hexdigest()


# --- checks shared by the record types ------------------------------------------------

_CATEGORIES = ("verification", "validation", "uncertainty")
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")


def _set(obj: object, name: str, value: object) -> None:
    """Assign a field of a frozen dataclass (used to store normalised values)."""
    object.__setattr__(obj, name, value)


def _text(where: str, value: object) -> str:
    """Check a required string is non-empty and return it."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be a non-empty string, got {value!r}")
    return value


def _opt_text(where: str, value: object) -> str | None:
    """Check an optional string is ``None`` or non-empty."""
    return None if value is None else _text(where, value)


def _choice(where: str, value: Any, options: tuple[str, ...]) -> str:
    """Check ``value`` is one of ``options`` and return it."""
    if value not in options:
        raise ValueError(f"{where} must be one of {list(options)}, got {value!r}")
    return value


def _is_real(value: object) -> bool:
    """Whether ``value`` is a real number that is not a bool."""
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
        value, (bool, np.bool_)
    )


def _number(where: str, value: Any) -> int | float:
    """Check a finite real number (not a bool); store it as a Python number."""
    if not _is_real(value) or not math.isfinite(float(value)):
        raise ValueError(f"{where} must be a finite real number, got {value!r}")
    if isinstance(value, (int, np.integer)):
        return int(value)
    return float(value)


def _digest(where: str, value: object) -> str | None:
    """Check an optional digest is 64 lowercase hexadecimal characters."""
    if value is None:
        return None
    if not isinstance(value, str) or not _DIGEST_RE.fullmatch(value):
        raise ValueError(
            f"{where} must be 64 lowercase hexadecimal characters (a bare SHA-256 "
            f"digest, no prefix), got {value!r}"
        )
    return value


def _items(where: str, value: object, kind: type | tuple[type, ...]) -> tuple:
    """Return ``value`` as a tuple whose items are instances of ``kind``."""
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        raise ValueError(f"{where} must be a sequence, got {type(value).__name__}")
    out = tuple(value)
    for i, item in enumerate(out):
        if not isinstance(item, kind):
            raise ValueError(f"{where}[{i}] has the wrong type {type(item).__name__}")
    return out


def _unique(where: str, names: Iterable[object]) -> None:
    """Raise if a name occurs twice."""
    seen: set[object] = set()
    for n in names:
        if n in seen:
            raise ValueError(f"{where}: duplicate {n!r}")
        seen.add(n)


def _known(where: str, name: object, what: str, known: Sequence[str]) -> None:
    """Raise if ``name`` is not among ``known``; list the known names."""
    if name not in known:
        listed = ", ".join(repr(k) for k in known)
        raise ValueError(f"{where} names unknown {what} {name!r}; known: {listed}")


def _gsim_version() -> str:
    """Return ``gsim.__version__``, read when a record is built."""
    import gsim

    return gsim.__version__


# --- nested types ---------------------------------------------------------------------


@dataclass(frozen=True, kw_only=True)
class OutputQuantity:
    """An output quantity that is compared or converged.

    Attributes:
        name: Key used by criteria, comparisons and convergence entries.
        unit: Unit and scale as compared, for example ``"dB"`` or ``"1"``.
        definition: Formula, normalisation and reference planes.
    """

    name: str
    unit: str
    definition: str | None = None

    def __post_init__(self) -> None:
        """Check the fields."""
        _text("OutputQuantity.name", self.name)
        _text("OutputQuantity.unit", self.unit)
        _opt_text("OutputQuantity.definition", self.definition)


@dataclass(frozen=True, kw_only=True)
class RangeAxis:
    """One input axis of the validated range, a closed interval.

    Attributes:
        name: Axis name, for example ``"wavelength"``.
        unit: Unit of the axis.
        low: Lower end.
        high: Upper end, not below ``low``.
        points: The discrete values actually validated, when the axis was
            sampled and not swept; each lies in ``[low, high]``.
    """

    name: str
    unit: str
    low: float
    high: float
    points: Sequence[float] | None = None

    def __post_init__(self) -> None:
        """Check the fields and store plain Python numbers."""
        _text("RangeAxis.name", self.name)
        _text("RangeAxis.unit", self.unit)
        low = _number("RangeAxis.low", self.low)
        high = _number("RangeAxis.high", self.high)
        if low > high:
            raise ValueError(f"RangeAxis.low {low} must not exceed high {high}")
        _set(self, "low", low)
        _set(self, "high", high)
        if self.points is not None:
            if isinstance(self.points, (str, bytes)) or not isinstance(
                self.points, Iterable
            ):
                raise ValueError("RangeAxis.points must be a sequence or None")
            pts = tuple(float(_number("RangeAxis.points item", p)) for p in self.points)
            if not pts:
                raise ValueError("RangeAxis.points must not be empty")
            if any(not low <= p <= high for p in pts):
                raise ValueError(
                    f"RangeAxis.points must lie within [{low}, {high}], got {pts}"
                )
            if len(set(pts)) != len(pts):
                raise ValueError(f"RangeAxis.points has duplicates: {pts}")
            _set(self, "points", pts)


@dataclass(frozen=True, kw_only=True)
class Reference:
    """Reference data a model is compared against.

    Attributes:
        label: Key used by comparisons and criteria.
        kind: ``"measurement"``, ``"simulation"`` or ``"analytic"``.
        source: Citation: DOI and figure, dataset id, or lab and run id.
        uncertainty: Uncertainty of the reference and how it was obtained.
        digest: :func:`reference_digest` of the data as compared.
    """

    label: str
    kind: Literal["measurement", "simulation", "analytic"]
    source: str
    uncertainty: str | None = None
    digest: str | None = None

    def __post_init__(self) -> None:
        """Check the fields."""
        _text("Reference.label", self.label)
        _choice("Reference.kind", self.kind, ("measurement", "simulation", "analytic"))
        _text("Reference.source", self.source)
        _opt_text("Reference.uncertainty", self.uncertainty)
        _digest("Reference.digest", self.digest)


@dataclass(frozen=True, kw_only=True)
class Comparison:
    """FSV of one quantity against one reference.

    This is the pairing; ``fsv`` holds the :class:`~gsim.common.fsv.FSVComparison`.

    Attributes:
        quantity: Name in the record's quantities.
        reference: Label in the record's references.
        axis: Name of the validated-range axis that ``fsv.x`` lies on. When
            given, the ends of ``fsv.x`` must equal that axis's ``low`` and
            ``high`` within half the mean step of ``fsv.x``; slice the curves
            before :func:`~gsim.common.fsv.fsv_comparison` otherwise.
        fsv: The FSV result.
    """

    quantity: str
    reference: str
    axis: str | None = None
    fsv: FSVComparison

    def __post_init__(self) -> None:
        """Check the fields."""
        _text("Comparison.quantity", self.quantity)
        _text("Comparison.reference", self.reference)
        _opt_text("Comparison.axis", self.axis)
        if not isinstance(self.fsv, FSVComparison):
            raise ValueError(
                "Comparison.fsv must be an FSVComparison, got "
                f"{type(self.fsv).__name__}"
            )


@dataclass(frozen=True, kw_only=True)
class ConvergenceEntry:
    """A convergence study of one quantity against one refined parameter.

    Attributes:
        quantity: Name in the record's quantities.
        parameter: The refined knob, for example ``"resolution"``.
        parameter_unit: Unit of the knob.
        study: The study; its ``uncertainty`` is in the unit of its ``change``.
    """

    quantity: str
    parameter: str
    parameter_unit: str | None = None
    study: ConvergenceStudy

    def __post_init__(self) -> None:
        """Check the fields."""
        _text("ConvergenceEntry.quantity", self.quantity)
        _text("ConvergenceEntry.parameter", self.parameter)
        _opt_text("ConvergenceEntry.parameter_unit", self.parameter_unit)
        if not isinstance(self.study, ConvergenceStudy):
            raise ValueError(
                "ConvergenceEntry.study must be a ConvergenceStudy, got "
                f"{type(self.study).__name__}"
            )


@dataclass(frozen=True, kw_only=True)
class SolverInfo:
    """What produced the simulated curves.

    Attributes:
        name: Solver name, for example ``"Meep"``.
        version: Solver version string, verbatim (a Palace cloud value may be
            a commit SHA).
        gsim_version: gsim version; defaults to ``gsim.__version__``.
        input_digest: Bare SHA-256 of the input directory, from
            ``gsim.hashing.compute_dir_digest``.
        settings: Run settings that matter; values are ``str``, ``int``,
            ``float`` (finite) or ``bool``. Stored read-only.
    """

    name: str
    version: str | None = None
    gsim_version: str = field(default_factory=_gsim_version)
    input_digest: str | None = None
    settings: Mapping[str, str | int | float | bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Check the fields and freeze ``settings``."""
        _text("SolverInfo.name", self.name)
        _opt_text("SolverInfo.version", self.version)
        _text("SolverInfo.gsim_version", self.gsim_version)
        _digest("SolverInfo.input_digest", self.input_digest)
        if not isinstance(self.settings, Mapping):
            raise ValueError("SolverInfo.settings must be a mapping")
        clean: dict[str, str | int | float | bool] = {}
        for key, value in self.settings.items():
            where = f"SolverInfo.settings[{key!r}]"
            if not isinstance(key, str) or not key:
                raise ValueError(f"{where}: keys must be non-empty strings")
            if isinstance(value, (bool, np.bool_)):
                clean[key] = bool(value)
            elif isinstance(value, str):
                clean[key] = value
            elif _is_real(value):
                clean[key] = _number(where, value)
            else:
                raise ValueError(
                    f"{where} must be a str, int, finite float or bool, got {value!r}"
                )
        _set(self, "settings", MappingProxyType(clean))


# --- acceptance criteria --------------------------------------------------------------

_MEASURES = ("adm", "fdm", "gdm")
_STATISTICS = ("grade", "spread", "mean_category")


@dataclass(frozen=True, kw_only=True)
class FSVCriterion:
    """A limit on an FSV statistic, evaluated by the record.

    Met when every matching comparison is at least as good as ``limit``
    (inclusive). With no ``reference`` it applies to every comparison of the
    quantity. Grade and Spread use each comparison's own threshold.

    Attributes:
        quantity: Name in the record's quantities.
        reference: Label in the record's references; ``None`` for all.
        measure: ``"adm"``, ``"fdm"`` or ``"gdm"``.
        statistic: ``"grade"``, ``"spread"`` or ``"mean_category"``.
        limit: Worst acceptable value: an integer from 1 to 6 for grade and
            spread, a confidence category label for ``mean_category``.
        statement: Text shown for the criterion; generated when ``None``.
    """

    quantity: str
    reference: str | None = None
    measure: Literal["adm", "fdm", "gdm"]
    statistic: Literal["grade", "spread", "mean_category"]
    limit: int | str
    statement: str | None = None

    def __post_init__(self) -> None:
        """Check the fields."""
        _text("FSVCriterion.quantity", self.quantity)
        _opt_text("FSVCriterion.reference", self.reference)
        _choice("FSVCriterion.measure", self.measure, _MEASURES)
        _choice("FSVCriterion.statistic", self.statistic, _STATISTICS)
        _opt_text("FSVCriterion.statement", self.statement)
        limit = self.limit
        if self.statistic == "mean_category":
            if not isinstance(limit, str) or limit not in CONFIDENCE_CATEGORIES:
                raise ValueError(
                    f"FSVCriterion.limit for mean_category must be one of "
                    f"{list(CONFIDENCE_CATEGORIES)}, got {limit!r}"
                )
        else:
            ok = isinstance(limit, (int, np.integer)) and not isinstance(
                limit, (bool, np.bool_)
            )
            if not ok or not 1 <= int(limit) <= 6:
                raise ValueError(
                    f"FSVCriterion.limit for {self.statistic} must be an integer "
                    f"from 1 to 6, got {limit!r}"
                )
            _set(self, "limit", int(limit))


@dataclass(frozen=True, kw_only=True)
class ConvergenceCriterion:
    """A condition on the convergence studies of a quantity, evaluated by the record.

    ``"converged"`` (verification) is met when every matching study reached a
    converged level against its own ``tol``. ``"uncertainty"`` is met when
    every matching study has ``uncertainty <= bound``; it needs ``bound`` and
    ``change``, which must equal each matching study's ``change``.

    Attributes:
        quantity: Name in the record's quantities.
        parameter: Refined parameter; ``None`` for every entry of the quantity.
        condition: ``"converged"`` or ``"uncertainty"``.
        bound: Largest acceptable uncertainty, finite and positive, only with
            ``"uncertainty"``.
        change: Mode of ``bound``, only with ``"uncertainty"``.
        statement: Text shown for the criterion; generated when ``None``.
    """

    quantity: str
    parameter: str | None = None
    condition: Literal["converged", "uncertainty"]
    bound: float | None = None
    change: Literal["absolute", "relative"] | None = None
    statement: str | None = None

    def __post_init__(self) -> None:
        """Check the fields."""
        _text("ConvergenceCriterion.quantity", self.quantity)
        _opt_text("ConvergenceCriterion.parameter", self.parameter)
        _choice(
            "ConvergenceCriterion.condition",
            self.condition,
            ("converged", "uncertainty"),
        )
        _opt_text("ConvergenceCriterion.statement", self.statement)
        if self.condition == "converged":
            if self.bound is not None:
                raise ValueError(
                    "ConvergenceCriterion.bound is only for condition='uncertainty'; "
                    "'converged' uses each study's own tol"
                )
            if self.change is not None:
                raise ValueError(
                    "ConvergenceCriterion.change is only for condition='uncertainty'"
                )
            return
        if self.bound is None:
            raise ValueError(
                "ConvergenceCriterion.bound is required for condition='uncertainty'"
            )
        bound = float(_number("ConvergenceCriterion.bound", self.bound))
        if not bound > 0.0:
            raise ValueError(
                f"ConvergenceCriterion.bound must be positive, got {self.bound!r}"
            )
        _set(self, "bound", bound)
        if self.change is None:
            raise ValueError(
                "ConvergenceCriterion.change is required for condition='uncertainty'"
            )
        _choice("ConvergenceCriterion.change", self.change, ("absolute", "relative"))


@dataclass(frozen=True, kw_only=True)
class AssertedCriterion:
    """A check the record cannot recompute, with the caller's stated outcome.

    Examples are interval overlap, a pointwise tolerance or a statistical
    test. The outcome is the caller's claim and is always labelled asserted.

    Attributes:
        quantity: Name in the record's quantities, if the criterion has one.
        category: ``"verification"``, ``"validation"`` or ``"uncertainty"``.
        statement: The criterion in words.
        met: ``True``, ``False``, or ``None`` when no outcome is stated.
        evidence: Where the outcome comes from.
    """

    quantity: str | None = None
    category: Literal["verification", "validation", "uncertainty"]
    statement: str
    met: bool | None = None
    evidence: str | None = None

    def __post_init__(self) -> None:
        """Check the fields."""
        _opt_text("AssertedCriterion.quantity", self.quantity)
        _choice("AssertedCriterion.category", self.category, _CATEGORIES)
        _text("AssertedCriterion.statement", self.statement)
        _opt_text("AssertedCriterion.evidence", self.evidence)
        if isinstance(self.met, np.bool_):
            _set(self, "met", bool(self.met))
        elif self.met is not None and not isinstance(self.met, bool):
            raise ValueError(
                f"AssertedCriterion.met must be True, False or None, got {self.met!r}"
            )


#: Any acceptance criterion; works with ``isinstance``.
AcceptanceCriterion = FSVCriterion | ConvergenceCriterion | AssertedCriterion


@dataclass(frozen=True, kw_only=True)
class CriterionOutcome:
    """The evaluation of one criterion, from :attr:`ValidationRecord.outcomes`.

    Attributes:
        criterion: The criterion as declared.
        status: ``"met"``, ``"not_met"``, or ``"not_evaluated"`` (no matching
            evidence, or an asserted criterion with no stated outcome).
        category: ``"verification"``, ``"validation"`` or ``"uncertainty"``.
        statement: The caller's statement, or the generated one.
        asserted: ``True`` when the outcome is the caller's claim.
        details: One line per matched item, naming the reference or parameter,
            the observed statistic and the threshold or bound.
    """

    criterion: AcceptanceCriterion
    status: Literal["met", "not_met", "not_evaluated"]
    category: Literal["verification", "validation", "uncertainty"]
    statement: str
    asserted: bool
    details: tuple[str, ...]

    def __post_init__(self) -> None:
        """Store ``details`` as a tuple."""
        _set(self, "details", tuple(self.details))


# --- the record -----------------------------------------------------------------------


def _fsv_statement(c: FSVCriterion) -> str:
    """Generated statement of an FSV criterion."""
    measure = c.measure.upper()
    if c.statistic == "mean_category":
        text = f"{measure} mean category no worse than {c.limit!r}"
    else:
        text = f"{measure} {c.statistic} \u2264 {c.limit}"
    if c.reference is None:
        return f"{text} against every reference of {c.quantity!r}"
    return f"{text} against {c.reference!r}"


def _convergence_statement(c: ConvergenceCriterion) -> str:
    """Generated statement of a convergence criterion."""
    if c.condition == "converged":
        text = f"{c.quantity!r} converged within each study's tol"
    else:
        text = f"{c.quantity!r} numerical uncertainty \u2264 {c.bound:g} ({c.change})"
    if c.parameter is not None:
        text += f" for {c.parameter!r}"
    return text


def _status(met: bool) -> Literal["met", "not_met"]:
    """Map a boolean to a status."""
    return "met" if met else "not_met"


@dataclass(frozen=True, kw_only=True)
class ValidationRecord:
    """What one validation exercise showed, and on what evidence.

    One record covers one model of one device against one or more references,
    over one validated range. It reports the outcome of each criterion
    (:attr:`outcomes`), those not met or not evaluated (:attr:`caveats`) and
    gaps (:attr:`notes`). It gives no overall verdict and emits no warnings:
    ``if record.caveats:`` is the caller's gate.

    Attributes:
        name: Short identifier of the exercise.
        intended_use: What the model computes, for which aspects and domain,
            and which decision it informs.
        assumptions: Assumptions and abstractions, as short strings.
        quantities: Output quantities that are compared or converged.
        criteria: Acceptance criteria, fixed before comparing.
        validated_range: Input axes the comparisons span.
        not_validated: What was explicitly not validated.
        references: The reference data.
        comparisons: FSV results per quantity and reference.
        convergence: Convergence studies; empty means numerical uncertainty
            was not characterised.
        solver: What produced the simulated curves.
    """

    name: str
    intended_use: str
    assumptions: Sequence[str] = ()
    quantities: Sequence[OutputQuantity]
    criteria: Sequence[AcceptanceCriterion]
    validated_range: Sequence[RangeAxis]
    not_validated: str | None = None
    references: Sequence[Reference]
    comparisons: Sequence[Comparison]
    convergence: Sequence[ConvergenceEntry] = ()
    solver: SolverInfo

    def __post_init__(self) -> None:
        """Check the fields, the cross-references and the range axes."""
        _text("ValidationRecord.name", self.name)
        _text("ValidationRecord.intended_use", self.intended_use)
        _opt_text("ValidationRecord.not_validated", self.not_validated)
        assumptions = _items("assumptions", self.assumptions, str)
        for i, a in enumerate(assumptions):
            _text(f"assumptions[{i}]", a)
        quantities = _items("quantities", self.quantities, OutputQuantity)
        criteria = _items(
            "criteria",
            self.criteria,
            (FSVCriterion, ConvergenceCriterion, AssertedCriterion),
        )
        axes = _items("validated_range", self.validated_range, RangeAxis)
        references = _items("references", self.references, Reference)
        comparisons = _items("comparisons", self.comparisons, Comparison)
        convergence = _items("convergence", self.convergence, ConvergenceEntry)
        for field_name, value in (
            ("quantities", quantities),
            ("criteria", criteria),
            ("validated_range", axes),
            ("references", references),
            ("comparisons", comparisons),
        ):
            if not value:
                raise ValueError(f"{field_name} must not be empty")
        if not isinstance(self.solver, SolverInfo):
            raise ValueError(
                f"solver must be a SolverInfo, got {type(self.solver).__name__}"
            )
        for name, value in (
            ("quantities", quantities),
            ("criteria", criteria),
            ("validated_range", axes),
            ("references", references),
            ("comparisons", comparisons),
            ("convergence", convergence),
            ("assumptions", assumptions),
        ):
            _set(self, name, value)

        q_names = [q.name for q in quantities]
        ref_labels = [r.label for r in references]
        axis_names = [a.name for a in axes]
        _unique("quantities", q_names)
        _unique("references", ref_labels)
        _unique("validated_range", axis_names)
        _unique("comparisons", [(c.quantity, c.reference) for c in comparisons])
        _unique("convergence", [(e.quantity, e.parameter) for e in convergence])

        for i, crit in enumerate(criteria):
            where = f"criteria[{i}]"
            if crit.quantity is not None:
                _known(where, crit.quantity, "quantity", q_names)
            if isinstance(crit, FSVCriterion) and crit.reference is not None:
                _known(where, crit.reference, "reference", ref_labels)
            if (
                isinstance(crit, ConvergenceCriterion)
                and crit.condition == "uncertainty"
            ):
                for e in self._entries(crit):
                    if e.study.change != crit.change:
                        raise ValueError(
                            f"{where}: bound is {crit.change!r} but the study of "
                            f"{e.quantity!r} for {e.parameter!r} is "
                            f"{e.study.change!r}; the modes cannot be compared"
                        )
        for i, c in enumerate(comparisons):
            where = f"comparisons[{i}]"
            _known(where, c.quantity, "quantity", q_names)
            _known(where, c.reference, "reference", ref_labels)
            if c.axis is not None:
                _known(where, c.axis, "axis", axis_names)
                self._check_axis(where, c, axes[axis_names.index(c.axis)])
        for i, e in enumerate(convergence):
            _known(f"convergence[{i}]", e.quantity, "quantity", q_names)

    @staticmethod
    def _check_axis(where: str, c: Comparison, axis: RangeAxis) -> None:
        """Check the ends of ``c.fsv.x`` equal the axis ends within half a step."""
        if axis.points is not None:
            raise ValueError(
                f"{where}: axis {axis.name!r} has points; a swept comparison cannot "
                "be tied to a sampled axis"
            )
        x = c.fsv.x
        lo, hi = float(x[0]), float(x[-1])
        half_step = 0.5 * (hi - lo) / max(len(x) - 1, 1)
        if abs(lo - axis.low) > half_step or abs(hi - axis.high) > half_step:
            raise ValueError(
                f"{where}: x spans [{lo:g}, {hi:g}] but axis {axis.name!r} spans "
                f"[{axis.low:g}, {axis.high:g}] (allowed difference: half a step, "
                f"{half_step:g}); slice the curves to the validated range before "
                "fsv_comparison, or declare the range that was compared"
            )

    def _entries(self, crit: ConvergenceCriterion) -> list[ConvergenceEntry]:
        """Convergence entries matching a criterion."""
        return [
            e
            for e in self.convergence
            if e.quantity == crit.quantity
            and (crit.parameter is None or e.parameter == crit.parameter)
        ]

    def _evaluate(self, crit: AcceptanceCriterion) -> CriterionOutcome:
        """Evaluate one criterion against the record's evidence."""
        if isinstance(crit, AssertedCriterion):
            if crit.met is None:
                line = "outcome not stated by the author"
                if crit.evidence:
                    line += f" (evidence: {crit.evidence})"
                details: tuple[str, ...] = (line,)
                status: Literal["met", "not_met", "not_evaluated"] = "not_evaluated"
            else:
                details = (crit.evidence,) if crit.evidence else ()
                status = _status(crit.met)
            return CriterionOutcome(
                criterion=crit,
                status=status,
                category=crit.category,
                statement=crit.statement,
                asserted=True,
                details=details,
            )
        if isinstance(crit, FSVCriterion):
            return self._evaluate_fsv(crit)
        return self._evaluate_convergence(crit)

    def _evaluate_fsv(self, crit: FSVCriterion) -> CriterionOutcome:
        """Evaluate an FSV criterion; every matching comparison must meet it."""
        kinds = {r.label: r.kind for r in self.references}
        matches = [
            c
            for c in self.comparisons
            if c.quantity == crit.quantity
            and (crit.reference is None or c.reference == crit.reference)
        ]
        if crit.reference is not None:
            analytic = kinds[crit.reference] == "analytic"
        else:
            analytic = bool(matches) and all(
                kinds[c.reference] == "analytic" for c in matches
            )
        category = "verification" if analytic else "validation"
        details: list[str] = []
        oks: list[bool] = []
        for c in matches:
            m = getattr(c.fsv, crit.measure)
            if crit.statistic == "mean_category":
                ok = CONFIDENCE_CATEGORIES.index(
                    m.mean_category
                ) <= CONFIDENCE_CATEGORIES.index(str(crit.limit))
                details.append(
                    f"{c.reference}: {crit.measure.upper()} mean {m.mean:.4g} is "
                    f"{m.mean_category!r}, limit {crit.limit!r}"
                )
            else:
                value = getattr(m, crit.statistic)
                ok = value <= int(crit.limit)
                details.append(
                    f"{c.reference}: {crit.measure.upper()} {crit.statistic} {value}, "
                    f"limit {crit.limit}, threshold {c.fsv.threshold:g}"
                )
            oks.append(ok)
        return CriterionOutcome(
            criterion=crit,
            status=_status(all(oks)) if oks else "not_evaluated",
            category=category,
            statement=crit.statement or _fsv_statement(crit),
            asserted=False,
            details=tuple(details),
        )

    def _evaluate_convergence(self, crit: ConvergenceCriterion) -> CriterionOutcome:
        """Evaluate a convergence criterion; every matching study must meet it."""
        details: list[str] = []
        oks: list[bool] = []
        for e in self._entries(crit):
            s = e.study
            if crit.condition == "converged":
                ok = s.converged
                level = f"level {s.converged_level}" if ok else "no converged level"
                details.append(f"{e.parameter}: {level}, tol {s.tol:g} ({s.change})")
            else:
                ok = s.uncertainty <= float(crit.bound or 0.0)
                details.append(
                    f"{e.parameter}: uncertainty {s.uncertainty:.6g}, "
                    f"bound {crit.bound:g} ({s.change})"
                )
            oks.append(ok)
        return CriterionOutcome(
            criterion=crit,
            status=_status(all(oks)) if oks else "not_evaluated",
            category="verification" if crit.condition == "converged" else "uncertainty",
            statement=crit.statement or _convergence_statement(crit),
            asserted=False,
            details=tuple(details),
        )

    @property
    def outcomes(self) -> tuple[CriterionOutcome, ...]:
        """One outcome per criterion, in ``criteria`` order, recomputed on access."""
        return tuple(self._evaluate(c) for c in self.criteria)

    @property
    def caveats(self) -> tuple[CriterionOutcome, ...]:
        """The outcomes whose status is not ``"met"``, in ``criteria`` order."""
        return tuple(o for o in self.outcomes if o.status != "met")

    @property
    def notes(self) -> tuple[str, ...]:
        """Gaps worth reading: missing criterion categories, ungridded comparisons.

        One note each for a category with no criterion, a comparison not tied
        to a range axis, and an empty ``convergence``.
        """
        present = {o.category for o in self.outcomes}
        labels = {
            "verification": "43a",
            "validation": "43b",
            "uncertainty": "43c",
        }
        notes = [
            f"no {cat} criterion (M&S {labels[cat]})"
            for cat in _CATEGORIES
            if cat not in present
        ]
        notes.extend(
            f"comparison of {c.quantity!r} against {c.reference!r} is not tied to a "
            "range axis"
            for c in self.comparisons
            if c.axis is None
        )
        if not self.convergence:
            notes.append(
                "numerical uncertainty not characterised: no convergence study"
            )
        return tuple(notes)
