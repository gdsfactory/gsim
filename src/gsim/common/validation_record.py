"""A validation record: what one validation exercise showed, and on what evidence.

A :class:`ValidationRecord` stores the account of one validation exercise in one
file: the intended use, the acceptance criteria declared before comparing, the
validated range, the reference data with its source and digest, the FSV
comparisons and convergence studies, and the solver and its inputs. It is
evidence for a credibility assessment, not the assessment. Import it by module
path, ``from gsim.common.validation_record import ValidationRecord``; the names
are not part of ``gsim.common``.

What each field records:
    The fields follow the model and simulation requirements ("M&S" numbers) of
    NASA-STD-7009B (2024), *Standard for Models and Simulations*
    (https://standards.nasa.gov/standard/nasa/nasa-std-7009). The paraphrases
    below are gsim's own words; "STD" cites a clause number, a recommendation
    rather than a requirement. Criticality and the credibility factors of the
    standard are not recorded: scoring them is left to the reader.

    - ``name``: a short identifier of the exercise (no requirement number).
    - ``intended_use``: what the model computes, for which aspects of the
      device, over which domain, and which decision it informs (M&S 40).
    - ``quantities``: each compared or converged output with its unit and
      definition, so a score is read on the scale it was computed on (M&S 40
      for the expected results, M&S 46 for units and conventions).
    - ``criteria``: the acceptance criteria, stated before the comparison, for
      verification, validation and numerical uncertainty (M&S 43a to 43c).
    - ``validated_range``: the input axes over which the comparisons hold, and
      so the domain the validation does not reach beyond (M&S 18).
    - ``not_validated``: what was left out on purpose, such as other gaps or
      polarisations (STD 4.2.6d).
    - ``references``: the data the model is compared against, its kind, source
      and uncertainty, with ``None`` read as "not stated by the source"
      (M&S 10 and 19).
    - ``Reference.digest``: a content digest of the reference data as compared,
      from :func:`reference_digest`, so the data itself stays with its owner
      while a score can still be tied to it (M&S 45).
    - ``comparisons``: the FSV result for each quantity and reference, with the
      range axis it is taken over (M&S 17 and 18).
    - ``convergence``: the convergence studies that back the numerical
      uncertainty; an empty tuple reads as "numerical uncertainty not
      characterised" (M&S 15 and 33).
    - ``solver``: the solver name, its version, the gsim version, a digest of
      the inputs and the run settings (STD 4.3.2b, M&S 24 and 25).
    - ``assumptions``: assumptions and abstractions of the model, such as 2D
      against 3D, the material model or the absorbing layer (M&S 11).
    - caveats, the criteria not met or not evaluated, are listed by
      :attr:`ValidationRecord.caveats` (M&S 32a).

Outcomes, caveats and notes:
    :attr:`ValidationRecord.outcomes` evaluates each criterion to one of
    three statuses: ``"met"``, ``"not_met"`` or ``"not_evaluated"`` (no
    matching evidence, or an asserted outcome left unstated). A limit is
    inclusive: a value equal to it meets the criterion. When a criterion
    matches several comparisons or studies, all of them must meet it. The
    category (verification, validation or uncertainty) follows from the
    evidence: an FSV criterion checked only against analytic references is
    verification, any other FSV criterion is validation, a ``"converged"``
    criterion is verification and an ``"uncertainty"`` criterion is
    uncertainty. An :class:`AssertedCriterion` is the author's claim: the
    record cannot recompute it, and its outcome is labelled ``asserted``.
    :attr:`ValidationRecord.caveats` are the outcomes not ``"met"``;
    :attr:`ValidationRecord.notes` list gaps that are not caveats. There is no
    overall verdict and no warning is emitted: ``if record.caveats:`` is the
    caller's gate.

Solver version and inputs:
    The record never looks a version up, because a local lookup can describe a
    different install than the one that ran, so the caller passes what the run
    reports. The recipe depends on the backend:

    - Palace: ``results.json_data["palace.json"]["GitTag"]``, a release tag
      locally and a commit hash on the cloud, recorded as is.
    - FDTD and Meep (cloud): ``gdsfactoryplus.sim.get_job(job_id)``, then
      ``getattr(job, "solver_version", None) or job.container_image``; the
      ``getattr`` is for older SDK versions. An FDTD job id is
      ``Simulation.job_id``.
    - femwell, gfem, tcad and thermal (in process):
      ``importlib.metadata.version("femwell")``, ``"gfem"``, ``"devsim"`` or
      ``"scikit-fem"``, which does not import the backend.
    - Input digest: ``gsim.hashing.compute_dir_digest(<input directory>)`` of
      the bundle that was run, not ``compute_input_hash``, which is a cache key
      that also depends on the job type and the gsim version.
    - In-process backends write no bundle: put
      ``gsim.common.config.component_digest(component)`` in
      ``SolverInfo.settings["geometry_sha256"]`` instead.
    - After a cloud cache hit the results, and so the version, are those of an
      earlier job with identical inputs, not of a fresh run.

Examples:
    Build a small record from synthetic data, write it, read it back and
    list the outcome of each criterion:

    >>> import tempfile
    >>> from pathlib import Path
    >>> from gsim.common.convergence import convergence_study
    >>> from gsim.common.fsv import fsv_comparison
    >>> x = np.linspace(1.5, 1.6, 64)
    >>> cmp = fsv_comparison(2 * np.ones(64), np.ones(64), x1=x, x2=x)
    >>> h = np.array([1.0, 0.5, 0.25, 0.125])
    >>> study = convergence_study(h, 1 + 0.2 * h**2, tol=0.1)
    >>> record = ValidationRecord(
    ...     name="constant curves",
    ...     intended_use="Exercise the record on synthetic data.",
    ...     quantities=[OutputQuantity(name="t", unit="1")],
    ...     criteria=[
    ...         FSVCriterion(quantity="t", measure="gdm", statistic="grade", limit=4),
    ...         ConvergenceCriterion(quantity="t", condition="converged"),
    ...         ConvergenceCriterion(
    ...             quantity="t", condition="uncertainty", bound=0.01, change="absolute"
    ...         ),
    ...     ],
    ...     validated_range=[
    ...         RangeAxis(name="wavelength", unit="um", low=1.5, high=1.6)
    ...     ],
    ...     references=[
    ...         Reference(label="exact", kind="analytic", source="closed form")
    ...     ],
    ...     comparisons=[
    ...         Comparison(quantity="t", reference="exact", axis="wavelength", fsv=cmp)
    ...     ],
    ...     convergence=[
    ...         ConvergenceEntry(quantity="t", parameter="resolution", study=study)
    ...     ],
    ...     solver=SolverInfo(name="synthetic"),
    ... )
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     path = write_validation_record(Path(folder) / "record", record)
    ...     r = read_validation_record(path)
    >>> r == record
    True
    >>> [o.status for o in r.outcomes]
    ['met', 'met', 'not_met']
    >>> reference_digest([1.0, -0.0, 2.5])
    'ca5a3a978905d40788658b3d105cc7cfadfe28f648e8dff96733d30079b90675'
"""

# Every construction check raises ValueError, also for a wrong type.
# ruff: noqa: TRY004

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path
from types import MappingProxyType
from typing import Any, ClassVar, Literal, NoReturn

import numpy as np
from numpy.typing import ArrayLike

from gsim.common.convergence import ConvergenceStudy, _converged_level
from gsim.common.fsv import (
    CONFIDENCE_CATEGORIES,
    FSVComparison,
    FSVMeasure,
    _check_array,
    _check_threshold,
    _measure,
    _read_only,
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
    "read_validation_record",
    "reference_digest",
    "write_validation_record",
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
    try:
        finite = _is_real(value) and math.isfinite(float(value))
    except OverflowError:  # an int too large for a float
        finite = False
    if not finite:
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
            items = _items("RangeAxis.points", self.points, (int, float, np.number))
            pts = tuple(float(_number("RangeAxis.points item", p)) for p in items)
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

    kind: ClassVar[str] = "fsv"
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

    kind: ClassVar[str] = "convergence"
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

    kind: ClassVar[str] = "asserted"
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
        text = f"{c.quantity!r} numerical uncertainty \u2264 {c.bound!r} ({c.change})"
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
            if not value and name not in ("convergence", "assumptions"):
                raise ValueError(f"{name} must not be empty")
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
                details.append(f"{e.parameter}: {level}, tol {s.tol!r} ({s.change})")
            else:
                ok = s.uncertainty <= float(crit.bound or 0.0)
                details.append(
                    f"{e.parameter}: uncertainty {float(s.uncertainty)!r}, "
                    f"bound {crit.bound!r} ({s.change})"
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

    def to_dict(self) -> dict[str, Any]:
        """Return the JSON-ready document of the record, header first.

        The layout is described in :func:`write_validation_record`. The
        document shares no memory with the record.

        Returns:
            The document that :func:`write_validation_record` serialises.

        Raises:
            ValueError: If an embedded array holds a non-finite value (other
                than NaN in ``pointwise_step_change``).
        """
        return {
            "format": VALIDATION_RECORD_FORMAT,
            "version": VALIDATION_RECORD_VERSION,
            "name": self.name,
            "intended_use": self.intended_use,
            "assumptions": list(self.assumptions),
            "quantities": [_flat_dict(q) for q in self.quantities],
            "criteria": [_criterion_dict(c) for c in self.criteria],
            "validated_range": [_axis_dict(a) for a in self.validated_range],
            "not_validated": self.not_validated,
            "references": [_flat_dict(r) for r in self.references],
            "comparisons": [
                {**_flat_dict(c), "fsv": _fsv_dict(f"comparisons[{i}].fsv", c.fsv)}
                for i, c in enumerate(self.comparisons)
            ],
            "convergence": [
                {
                    **_flat_dict(e),
                    "study": _study_dict(f"convergence[{i}].study", e.study),
                }
                for i, e in enumerate(self.convergence)
            ],
            "solver": {
                **_flat_dict(self.solver),
                "settings": dict(self.solver.settings),
            },
        }

    @classmethod
    def from_dict(cls, document: Mapping[str, Any]) -> ValidationRecord:
        """Rebuild a record from the document of :meth:`to_dict`.

        The checks and the layout are described in
        :func:`write_validation_record`.

        Args:
            document: The parsed JSON document, header included.

        Returns:
            The record. Nothing is returned for a document that fails a check.

        Raises:
            ValueError: If the header, a key, a type, a derived field or a
                construction check fails. The message starts with the JSON
                path of the offending item, for example
                ``comparisons[0].fsv.gdm.grade``.
        """
        return _record_from_document(document)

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


# The results inside a record are arrays, so a record cannot be hashed; the
# dataclass would otherwise generate a __hash__ that fails only when called.
ValidationRecord.__hash__ = None  # ty: ignore[invalid-assignment]


# --- record file ----------------------------------------------------------------------

_CRITERIA = {c.kind: c for c in (FSVCriterion, ConvergenceCriterion, AssertedCriterion)}
# The six histogram fractions sum to 1 within a few rounding errors of 1.1e-16 each;
# 1e-12 refuses a hand edit without refusing a rounded sum. The exact match with
# the recomputed histogram is checked as well.
_HISTOGRAM_SUM_TOL = 1e-12


def _join(where: str, key: object) -> str:
    """JSON path of ``key`` inside the object at ``where``."""
    return f"{where}.{key}" if where else str(key)


def _fail(where: str, message: str) -> NoReturn:
    """Raise ``ValueError`` whose message starts with the JSON path."""
    raise ValueError(f"{where}: {message}" if where else message)


def _flat_dict(obj: object) -> dict[str, Any]:
    """Constructor fields of a flat dataclass, in declared order."""
    return {f.name: getattr(obj, f.name) for f in fields(obj)}  # ty: ignore[invalid-argument-type]


def _axis_dict(axis: RangeAxis) -> dict[str, Any]:
    """Document of a range axis."""
    doc = _flat_dict(axis)
    if axis.points is not None:
        doc["points"] = list(axis.points)
    return doc


def _criterion_dict(crit: AcceptanceCriterion) -> dict[str, Any]:
    """Document of a criterion: ``kind`` first, then its fields."""
    return {"kind": crit.kind, **_flat_dict(crit)}


def _finite_list(where: str, a: np.ndarray) -> list:
    """Nested list of a finite array; raise naming ``where`` otherwise."""
    a = np.asarray(a, dtype=float)
    if not np.isfinite(a).all():
        first = np.unravel_index(int(np.argmax(~np.isfinite(a))), a.shape)
        _fail(where, f"holds a non-finite value at index {list(first)}")
    return a.tolist()


def _measure_dict(where: str, m: FSVMeasure) -> dict[str, Any]:
    """Document of one FSV measure."""
    return {
        "mean": float(_number(f"{where}.mean", m.mean)),
        "grade": int(m.grade),
        "spread": int(m.spread),
        "histogram": _finite_list(f"{where}.histogram", m.histogram),
        "pointwise": _finite_list(f"{where}.pointwise", m.pointwise),
    }


def _fsv_dict(where: str, c: FSVComparison) -> dict[str, Any]:
    """Document of an FSV comparison."""
    return {
        "threshold": float(_number(f"{where}.threshold", c.threshold)),
        "breakpoint": int(c.breakpoint),
        "gdm": _measure_dict(f"{where}.gdm", c.gdm),
        "adm": _measure_dict(f"{where}.adm", c.adm),
        "fdm": _measure_dict(f"{where}.fdm", c.fdm),
        "x": _finite_list(f"{where}.x", c.x),
    }


def _study_dict(where: str, s: ConvergenceStudy) -> dict[str, Any]:
    """Document of a convergence study; NaN becomes ``None`` in the pointwise array."""
    pointwise = np.asarray(s.pointwise_step_change, dtype=float)
    if np.isinf(pointwise).any():
        _fail(f"{where}.pointwise_step_change", "holds an infinite value")
    nullable = pointwise.astype(object)
    nullable[np.isnan(pointwise)] = None
    return {
        "tol": float(_number(f"{where}.tol", s.tol)),
        "change": s.change,
        "converged_level": None
        if s.converged_level is None
        else int(s.converged_level),
        "refinement": _finite_list(f"{where}.refinement", s.refinement),
        "step_change": _finite_list(f"{where}.step_change", s.step_change),
        "change_from_finest": _finite_list(
            f"{where}.change_from_finest", s.change_from_finest
        ),
        "pointwise_step_change": nullable.tolist(),
    }


def _take(
    doc: object, where: str, required: Sequence[str], optional: Sequence[str] = ()
) -> Mapping[str, Any]:
    """Check ``doc`` is an object with no unknown key and every required key."""
    if not isinstance(doc, Mapping):
        _fail(where or "document", f"must be a JSON object, got {type(doc).__name__}")
    known = (*required, *optional)
    for key in doc:
        if key not in known:
            _fail(
                _join(where, key),
                f"unknown key; the keys here are {', '.join(map(repr, known))}",
            )
    for key in required:
        if key not in doc:
            _fail(_join(where, key), "required key is missing")
    return doc


def _list(where: str, value: object) -> list:
    """Check ``value`` is a JSON array."""
    if not isinstance(value, (list, tuple)):
        _fail(where, f"must be a list, got {type(value).__name__}")
    return list(value)  # ty: ignore[invalid-argument-type]


def _each(where: str, value: object, build: Any) -> list:
    """Build one object per item of a JSON array."""
    return [build(f"{where}[{i}]", item) for i, item in enumerate(_list(where, value))]


def _build(where: str, factory: Any, **kwargs: Any) -> Any:
    """Call a constructor; its errors gain the JSON path."""
    try:
        return factory(**kwargs)
    except (ValueError, TypeError) as exc:
        message = f"{where}: {exc}" if where else str(exc)
        raise ValueError(message) from exc


def _fields(
    where: str, doc: object, cls: type, extra_required: Sequence[str] = ()
) -> dict[str, Any]:
    """Check the keys of ``doc`` against the fields of ``cls``; return a copy.

    A field without a default is required, and so is each of ``extra_required``
    (a written file always holds every field).
    """
    flds = fields(cls)  # ty: ignore[invalid-argument-type]
    required = [
        f.name for f in flds if f.default is MISSING and f.default_factory is MISSING
    ]
    required += [k for k in extra_required if k not in required]
    optional = [f.name for f in flds if f.name not in required]
    return dict(_take(doc, where, required, optional))


def _object(
    where: str, doc: object, factory: Any, extra_required: Sequence[str] = ()
) -> Any:
    """Check the keys of ``doc`` and build ``factory(**doc)``."""
    return _build(where, factory, **_fields(where, doc, factory, extra_required))


def _int(where: str, value: object) -> int:
    """Check ``value`` is a JSON integer (not a bool)."""
    if not isinstance(value, int) or isinstance(value, bool):
        _fail(where, f"must be an integer, got {value!r}")
    return value


def _array(where: str, value: object, *, allow_null: bool = False) -> np.ndarray:
    """Convert nested JSON lists of numbers to a float array.

    ``null`` becomes NaN when ``allow_null`` is set and is refused otherwise;
    non-finite numbers, booleans, strings and ragged lists are refused.
    """
    if not isinstance(value, (list, tuple)):
        _fail(where, f"must be a list of numbers, got {type(value).__name__}")
    try:
        raw = np.array(value, dtype=object)
    except ValueError as exc:
        raise ValueError(f"{where}: must be a rectangular list of numbers") from exc
    out = np.empty(raw.shape, dtype=float)
    for idx, item in np.ndenumerate(raw):
        at = where + "".join(f"[{i}]" for i in idx)
        if item is None and allow_null:
            out[idx] = np.nan
            continue
        if item is None or isinstance(item, bool) or not isinstance(item, (int, float)):
            _fail(at, f"must be a finite number, got {item!r}")
        try:
            number = float(item)
        except OverflowError:
            number = math.inf
        if not math.isfinite(number):
            _fail(at, f"must be a finite number, got {item!r}")
        out[idx] = number
    return out


def _vector(where: str, value: object, *, length: int | None = None) -> np.ndarray:
    """Finite 1-D float array, of ``length`` if given."""
    a = _array(where, value)
    if a.ndim != 1 or (length is not None and len(a) != length):
        want = "a 1-D list" if length is None else f"a 1-D list of {length} numbers"
        _fail(where, f"must be {want}, got shape {a.shape}")
    return a


def _fsv_measure_from(
    where: str, doc: object, x: np.ndarray, x_where: str, threshold: float
) -> FSVMeasure:
    """Rebuild one FSV measure and check its summaries against ``pointwise``."""
    d = _take(doc, where, ("mean", "grade", "spread", "histogram", "pointwise"))
    pointwise = _vector(_join(where, "pointwise"), d["pointwise"])
    if len(pointwise) != len(x):
        _fail(
            x_where,
            f"has {len(x)} samples but {_join(where, 'pointwise')} has "
            f"{len(pointwise)}",
        )
    if (pointwise < 0.0).any():
        _fail(_join(where, "pointwise"), "must be non-negative")
    mean = float(_number(_join(where, "mean"), d["mean"]))
    ints: dict[str, int] = {}
    for key in ("grade", "spread"):
        value = _int(_join(where, key), d[key])
        if not 1 <= value <= 6:
            _fail(_join(where, key), f"must be an integer from 1 to 6, got {value}")
        ints[key] = value
    histogram = _array(_join(where, "histogram"), d["histogram"])
    if histogram.shape != (6,):
        _fail(
            _join(where, "histogram"),
            f"must hold 6 fractions, one per category, got shape {histogram.shape}",
        )
    if abs(float(histogram.sum()) - 1.0) > _HISTOGRAM_SUM_TOL:
        _fail(
            _join(where, "histogram"),
            f"fractions must sum to 1, got a sum of {float(histogram.sum())!r}",
        )
    expected = _measure(pointwise.copy(), threshold)
    mismatches = [
        ("mean", mean == expected.mean, expected.mean),
        ("histogram", np.array_equal(histogram, expected.histogram), None),
        ("grade", ints["grade"] == expected.grade, expected.grade),
        ("spread", ints["spread"] == expected.spread, expected.spread),
    ]
    for key, same, value in mismatches:
        if not same:
            shown = "" if value is None else f" ({value!r})"
            _fail(
                _join(where, key),
                f"differs from the value recomputed from pointwise{shown}; "
                "the file was edited or is corrupt",
            )
    return FSVMeasure(
        pointwise=_read_only(pointwise),
        mean=mean,
        histogram=_read_only(histogram),
        grade=ints["grade"],
        spread=ints["spread"],
    )


def _fsv_from(where: str, doc: object) -> FSVComparison:
    """Rebuild an FSV comparison."""
    d = _take(doc, where, ("threshold", "breakpoint", "gdm", "adm", "fdm", "x"))
    x_where = _join(where, "x")
    x = _vector(x_where, d["x"])
    if len(x) == 0 or not np.all(np.diff(x) > 0.0):
        _fail(x_where, "must be a non-empty, strictly ascending list")
    t_where = _join(where, "threshold")
    try:
        threshold = _check_threshold(d["threshold"])
    except ValueError as exc:
        raise ValueError(f"{t_where}: {exc}") from exc
    b_where = _join(where, "breakpoint")
    breakpoint_ = _int(b_where, d["breakpoint"])
    if not 0 <= breakpoint_ < len(x):
        _fail(b_where, f"must be a bin of the {len(x)}-point grid, got {breakpoint_}")
    measures = {
        name: _fsv_measure_from(_join(where, name), d[name], x, x_where, threshold)
        for name in ("gdm", "adm", "fdm")
    }
    expected_gdm = np.hypot(measures["adm"].pointwise, measures["fdm"].pointwise)
    if not np.array_equal(measures["gdm"].pointwise, expected_gdm):
        _fail(
            _join(_join(where, "gdm"), "pointwise"),
            "differs from hypot(adm.pointwise, fdm.pointwise); the file was "
            "edited or is corrupt",
        )
    return FSVComparison(
        x=_read_only(x),
        adm=measures["adm"],
        fdm=measures["fdm"],
        gdm=measures["gdm"],
        breakpoint=breakpoint_,
        threshold=threshold,
    )


def _check_triangle(
    where: str, from_finest: np.ndarray, step_change: np.ndarray
) -> None:
    """Check the triangle inequality between consecutive levels and the finest.

    Holds for the max norm when every sample is valid at every level; masked
    samples can break it, so the caller skips this check for masked studies.
    """
    a, b, c = from_finest[:-1], from_finest[1:], step_change
    slack = 1e-12 * float(max(from_finest.max(), step_change.max()))
    for i in range(len(c)):
        if (
            a[i] > b[i] + c[i] + slack
            or b[i] > a[i] + c[i] + slack
            or c[i] > a[i] + b[i] + slack
        ):
            _fail(
                where,
                f"entries {i} and {i + 1} ({a[i]!r}, {b[i]!r}) and step change "
                f"{c[i]!r} break the triangle inequality; the file was edited "
                "or is corrupt",
            )


def _check_chain_bound(where: str, from_finest: np.ndarray, flat: np.ndarray) -> None:
    """Check each change from the finest against a bound from the step changes.

    A sample valid at every level from k to the finest moves by the step
    changes ``p_k, ..., p_{n-2}`` on its way to the finest level, so by the
    reverse triangle inequality its change from the finest is at least
    ``2 max_j p_j - sum_j p_j``. ``change_from_finest[k]`` is a maximum over a
    superset of those samples, so it must reach the largest bound. Unlike
    :func:`_check_triangle` this holds with masked samples.
    """
    n_steps = flat.shape[0]
    slack = 1e-12 * float(max(from_finest.max(), n_steps * np.nanmax(flat)))
    for k in range(n_steps - 1):
        chain = flat[k:]
        complete = ~np.isnan(chain).any(axis=0)
        if not complete.any():
            continue
        c = chain[:, complete]
        bound = float(np.max(2.0 * c.max(axis=0) - c.sum(axis=0)))
        if from_finest[k] < bound - slack:
            _fail(
                where,
                f"entry {k} ({float(from_finest[k])!r}) is below {bound!r}, the least "
                "change from the finest implied by pointwise_step_change; the "
                "file was edited or is corrupt",
            )


def _study_from(where: str, doc: object) -> ConvergenceStudy:
    """Rebuild a convergence study and check its derived fields."""
    d = _take(
        doc,
        where,
        (
            "tol",
            "change",
            "converged_level",
            "refinement",
            "step_change",
            "change_from_finest",
            "pointwise_step_change",
        ),
    )
    tol = float(_number(_join(where, "tol"), d["tol"]))
    if not tol > 0.0:
        _fail(_join(where, "tol"), f"must be positive, got {tol!r}")
    change = d["change"]
    if change not in ("absolute", "relative"):
        _fail(
            _join(where, "change"),
            f"must be 'absolute' or 'relative', got {change!r}",
        )
    refinement = _vector(_join(where, "refinement"), d["refinement"])
    n = len(refinement)
    steps = np.diff(refinement)
    if n < 3 or not (np.all(steps > 0) or np.all(steps < 0)):
        _fail(
            _join(where, "refinement"),
            "must hold at least 3 strictly monotonic levels",
        )
    step_change = _vector(_join(where, "step_change"), d["step_change"], length=n - 1)
    from_finest_where = _join(where, "change_from_finest")
    from_finest = _vector(from_finest_where, d["change_from_finest"], length=n)
    if from_finest[-1] != 0.0:
        _fail(
            from_finest_where,
            f"last entry (the finest level against itself) must be 0, got "
            f"{from_finest[-1]!r}",
        )
    p_where = _join(where, "pointwise_step_change")
    pointwise = _array(p_where, d["pointwise_step_change"], allow_null=True)
    if pointwise.ndim < 1 or pointwise.shape[0] != n - 1 or pointwise[0].size == 0:
        _fail(
            p_where,
            f"must have shape (n-1, ...) with n-1 = {n - 1} and at least one "
            f"sample, got {pointwise.shape}",
        )
    flat = pointwise.reshape(n - 1, -1)
    if np.isnan(flat).all(axis=1).any():
        _fail(p_where, "has a step with no valid sample")
    if (flat < 0.0).any():
        _fail(p_where, "must be non-negative")
    expected = np.nanmax(flat, axis=1)
    if not np.array_equal(step_change, expected):
        bad = int(np.argmax(step_change != expected))
        _fail(
            _join(where, f"step_change[{bad}]"),
            f"{step_change[bad]!r} differs from the value recomputed from "
            f"pointwise_step_change ({expected[bad]!r}); the file was edited or "
            "is corrupt",
        )
    if (from_finest < 0.0).any():
        _fail(from_finest_where, "must be non-negative")
    if from_finest[-2] != step_change[-1]:
        _fail(
            from_finest_where,
            f"entry {n - 2} ({from_finest[-2]!r}) must equal the last step "
            f"change ({step_change[-1]!r}); the file was edited or is corrupt",
        )
    if not np.isnan(flat).any():
        _check_triangle(from_finest_where, from_finest, step_change)
    _check_chain_bound(from_finest_where, from_finest, flat)
    level_where = _join(where, "converged_level")
    stored = d["converged_level"]
    if stored is not None:
        stored = _int(level_where, stored)
        if not 0 <= stored <= n - 2:
            _fail(
                level_where, f"must be None or a level from 0 to {n - 2}, got {stored}"
            )
    level = _converged_level(from_finest, tol)
    if stored != level:
        _fail(
            level_where,
            f"{stored!r} differs from the level recomputed from "
            f"change_from_finest and tol ({level!r}); the file was edited or "
            "is corrupt",
        )
    return ConvergenceStudy(
        refinement=_read_only(refinement),
        tol=tol,
        change=change,
        step_change=_read_only(step_change),
        change_from_finest=_read_only(from_finest),
        pointwise_step_change=_read_only(pointwise),
        converged_level=level,
    )


def _criterion_from(where: str, doc: object) -> AcceptanceCriterion:
    """Rebuild a criterion from its tagged object."""
    if not isinstance(doc, Mapping):
        _fail(where, f"must be a JSON object, got {type(doc).__name__}")
    kind_where = _join(where, "kind")
    if "kind" not in doc:
        _fail(kind_where, "required key is missing")
    kind = doc["kind"]
    if kind not in _CRITERIA:
        known = ", ".join(_CRITERIA)
        _fail(kind_where, f"unknown kind {kind!r}; known kinds: {known}")
    cls = _CRITERIA[kind]
    body = _fields(where, {k: v for k, v in doc.items() if k != "kind"}, cls)
    if kind == "fsv":
        # Name the limit's own path; the constructor reports the criterion only.
        limit_where = _join(where, "limit")
        limit = body["limit"]
        if body["statistic"] == "mean_category":
            if not isinstance(limit, str):
                _fail(limit_where, f"must be a category label, got {limit!r}")
        elif not isinstance(limit, int) or isinstance(limit, bool):
            _fail(limit_where, f"must be an integer from 1 to 6, got {limit!r}")
    return _build(where, cls, **body)


def _comparison_from(where: str, doc: object) -> Comparison:
    """Rebuild a comparison with its FSV result."""
    d = _fields(where, doc, Comparison)
    d["fsv"] = _fsv_from(_join(where, "fsv"), d["fsv"])
    return _build(where, Comparison, **d)


def _entry_from(where: str, doc: object) -> ConvergenceEntry:
    """Rebuild a convergence entry with its study."""
    d = _fields(where, doc, ConvergenceEntry)
    d["study"] = _study_from(_join(where, "study"), d["study"])
    return _build(where, ConvergenceEntry, **d)


def _record_from_document(document: object) -> ValidationRecord:
    """Check the header and rebuild the record from a parsed document."""
    if not isinstance(document, Mapping):
        _fail("document", f"must be a JSON object, got {type(document).__name__}")
    found = document.get("format")
    if found != VALIDATION_RECORD_FORMAT:
        _fail(
            "format",
            f"is {found!r}, not a {VALIDATION_RECORD_FORMAT} document",
        )
    if "version" not in document:
        _fail("version", "required key is missing")
    version = document["version"]
    if (
        not isinstance(version, int)
        or isinstance(version, bool)
        or not 1 <= version <= VALIDATION_RECORD_VERSION
    ):
        _fail(
            "version",
            f"{version!r} is not supported; this reader understands integer "
            f"versions 1 to {VALIDATION_RECORD_VERSION}",
        )
    d = _fields("", document, ValidationRecord, ("format", "version"))
    del d["format"], d["version"]
    builders = {
        "quantities": lambda w, v: _object(w, v, OutputQuantity),
        "criteria": _criterion_from,
        "validated_range": lambda w, v: _object(w, v, RangeAxis),
        "references": lambda w, v: _object(w, v, Reference),
        "comparisons": _comparison_from,
        "convergence": _entry_from,
    }
    kwargs = {
        key: _each(key, value, builders[key]) if key in builders else value
        for key, value in d.items()
    }
    kwargs["solver"] = _object("solver", d["solver"], SolverInfo, ("gsim_version",))
    if "assumptions" in d:
        kwargs["assumptions"] = _list("assumptions", d["assumptions"])
    return _build("", ValidationRecord, **kwargs)


def write_validation_record(
    path: str | os.PathLike[str], record: ValidationRecord
) -> Path:
    """Write a validation record as one JSON file.

    This docstring is the format reference: a consumer needs nothing beyond a
    JSON parser to read the file.

    **Layout.** One UTF-8 JSON object, indented by 2 spaces, with a trailing
    newline, written with ``ensure_ascii=False`` (so text such as ``\u03ba``
    stays readable) and ``allow_nan=False``. There is no timestamp, so the same
    record always gives the same bytes. The keys come in a fixed order, not
    sorted:

    - ``format``: the literal ``"gsim-validation-record"``
      (:data:`VALIDATION_RECORD_FORMAT`);
    - ``version``: integer layout version, currently ``1``
      (:data:`VALIDATION_RECORD_VERSION`);
    - then the fields of :class:`ValidationRecord` in declared order:
      ``name``, ``intended_use``, ``assumptions``, ``quantities``,
      ``criteria``, ``validated_range``, ``not_validated``, ``references``,
      ``comparisons``, ``convergence``, ``solver``.

    Every key of every object is always written, with ``null`` or ``[]`` for
    an absent optional value. Nested objects list the fields of their type in
    declared order. Each criterion starts with ``"kind"`` (``"fsv"``,
    ``"convergence"`` or ``"asserted"``) followed by its fields; an asserted
    criterion's stated outcome is the key ``"met"`` (``true``, ``false`` or
    ``null``). An FSV ``limit`` is an integer for ``grade`` and ``spread`` and
    a category label for ``mean_category``.

    **Embedded results** are written in full, as nested lists of float64
    numbers that read back exactly:

    - an FSV comparison as ``threshold``, ``breakpoint``, ``gdm``, ``adm``,
      ``fdm``, ``x``, and each measure as ``mean``, ``grade``, ``spread``,
      ``histogram``, ``pointwise``;
    - a convergence study as ``tol``, ``change``, ``converged_level``,
      ``refinement``, ``step_change``, ``change_from_finest``,
      ``pointwise_step_change``.

    A NaN is written as ``null`` in ``pointwise_step_change`` only (a sample
    invalid at one of two levels); any other non-finite value is refused on
    writing and on reading.

    **Outcomes are not stored.** The file holds constructor fields only:
    ``outcomes``, ``caveats``, ``notes`` and the properties of the embedded
    results are recomputed from the evidence whenever they are read, so they
    cannot disagree with it. On reading, the stored summaries that can be
    derived must equal a recomputation exactly, or the read fails: ``mean``,
    ``histogram``, ``grade`` and ``spread`` of each measure from ``pointwise``
    and ``threshold``; the GDM ``pointwise`` from ``hypot`` of the ADM and FDM
    ``pointwise``; ``step_change`` from ``pointwise_step_change``; and
    ``converged_level`` from ``change_from_finest`` and ``tol``. Entries of
    ``change_from_finest`` must be non-negative, the next to last must equal
    the last ``step_change``, and, when no sample is masked, each level, the
    next one and the finest must satisfy the triangle inequality. With or
    without masked samples, each entry must be at least the change implied by
    the step changes of the samples valid from that level to the finest.

    **A record is self-attested.** These checks catch edits that make a file
    disagree with itself, not a consistent set of invented numbers. Only the
    reference digest ties a record to data: recompute it with
    :func:`reference_digest` from the reference data you hold.

    **Suffix.** ``.json`` is appended when the path does not end in it, so a
    dotted stem such as ``run.2026-12`` is kept whole.

    **Versions.** The reader accepts integer versions from 1 up to
    :data:`VALIDATION_RECORD_VERSION`, refuses a missing, newer, non-integer or
    boolean version, a different ``format`` and any unknown key. Optional keys
    missing from a hand-written file load as their defaults (an empty tuple,
    ``None`` or an empty mapping). Any later change of the keys raises the
    version.

    Args:
        path: Output file, a ``str`` or path-like; ``.json`` is added when
            missing.
        record: The record to write.

    Returns:
        The written path, with the suffix.

    Raises:
        TypeError: If ``record`` is not a :class:`ValidationRecord` or ``path``
            is not a ``str`` or path-like (a swapped call).
        ValueError: If an embedded array holds a non-finite value that the
            format does not allow.
    """
    if not isinstance(record, ValidationRecord):
        raise TypeError(
            "record must be a ValidationRecord, got "
            f"{type(record).__name__}; the call is "
            "write_validation_record(path, record)"
        )
    if not isinstance(path, (str, os.PathLike)):
        raise TypeError(
            f"path must be a str or path-like, got {type(path).__name__}; "
            "the call is write_validation_record(path, record)"
        )
    target = Path(path)
    if target.suffix.lower() != ".json":
        # Append rather than with_suffix: a dotted stem like "run.2026-12" must keep it.
        target = target.with_name(target.name + ".json")
    text = json.dumps(record.to_dict(), indent=2, ensure_ascii=False, allow_nan=False)
    target.write_text(text + "\n", encoding="utf-8", newline="\n")
    return target


def _no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build an object, refusing a key that occurs twice."""
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate key {key!r}")
        out[key] = value
    return out


def _refuse_constant(token: str) -> NoReturn:
    """Refuse the non-standard tokens NaN, Infinity and -Infinity."""
    raise ValueError(
        f"non-finite token {token}; the format stores NaN only as null in "
        "pointwise_step_change"
    )


def read_validation_record(path: str | os.PathLike[str]) -> ValidationRecord:
    """Read a validation record written by :func:`write_validation_record`.

    The layout and the checks are described in :func:`write_validation_record`.

    Args:
        path: The record file.

    Returns:
        The record, rebuilt through its constructors, with read-only arrays.

    Raises:
        ValueError: If the file is not valid UTF-8 JSON, is not a
            ``gsim-validation-record`` file of a supported version, or fails
            a check. The message starts with the file path, then the JSON path
            of the offending item, for example
            ``comparisons[0].fsv.gdm.grade``. Nothing partial is returned.
        OSError: If the file cannot be read.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
        document = json.loads(
            text, object_pairs_hook=_no_duplicates, parse_constant=_refuse_constant
        )
        return ValidationRecord.from_dict(document)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
