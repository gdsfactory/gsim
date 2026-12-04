"""Has an output stopped changing as one numerical knob is refined?

A convergence study analyses runs that are already finished: the caller
runs three or more refinement levels (cell size, resolution, mesh, simulation
duration), coarsest first, declares a tolerance before looking at the
results, and stacks the sampled outputs. :func:`convergence_study` never
imports a backend and never starts a solver.

The change between two levels is the largest modulus of the difference over
the samples valid at both. The numerical uncertainty is that measured
change between the converged level and the finest one. It is not an
extrapolated error: no Richardson extrapolation or grid convergence index is
applied, so the result does not depend on a constant refinement ratio and
stays sound at a noise floor.

Every level must be sampled at the same points; nothing is interpolated. Do
not mix time conventions (Meep's raw exp(-iwt) values and exp(+jwt)
:class:`~gsim.common.s_matrix.SMatrix` values) inside one study. Refine one
knob at a time.

This module is imported by module path; nothing joins ``gsim.common.__all__``.
"""

from __future__ import annotations

import dataclasses
import math
import numbers
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["ConvergenceStudy", "convergence_study"]

_MIN_LEVELS = 3
# remaining_change_estimate is None when 1 - r is at most this: the estimate
# would exceed a million step changes and rests on rounding in r.
_R_NEAR_ONE = 1e-6


def _same_fields(a: Any, b: Any) -> bool:
    """Whether every dataclass field of ``a`` and ``b`` is equal.

    Arrays compare with ``np.array_equal(equal_nan=True)``: exact, shape-sensitive,
    NaN equals NaN, ``0.0`` equals ``-0.0``. Other fields compare with ``==``.
    """
    for f in dataclasses.fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            if not np.array_equal(x, y, equal_nan=True):
                return False
        elif x != y:
            return False
    return True


def _readonly(a: np.ndarray) -> np.ndarray:
    """Return a read-only copy of ``a``."""
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


@dataclass(frozen=True, eq=False, repr=False)
class ConvergenceStudy:
    """The outcome of :func:`convergence_study`.

    Instances compare equal when every field is equal, arrays exactly (NaN equals
    NaN); they are not hashable.

    Attributes:
        refinement: Value of the refined knob per level, as given.
        tol: The declared tolerance, in the unit of ``change``.
        change: ``"absolute"`` or ``"relative"``.
        step_change: ``step_change[k-1]`` is the change between levels k-1 and k.
        change_from_finest: Change between each level and the finest; the last
            entry is 0.
        pointwise_step_change: Per-sample step changes, shape
            ``(n-1, *sample_shape)``, NaN where a sample is invalid at either
            level.
        converged_level: Index of the coarsest level whose change from the
            finest, and that of every level after it up to the second finest,
            is within ``tol``; ``None`` if there is none.
    """

    refinement: np.ndarray
    tol: float
    change: Literal["absolute", "relative"]
    step_change: np.ndarray
    change_from_finest: np.ndarray
    pointwise_step_change: np.ndarray
    converged_level: int | None

    __hash__ = None  # type: ignore[assignment]

    def __eq__(self, other: object) -> bool:
        """Field-by-field equality; arrays exactly, NaN equal to NaN."""
        if type(other) is not type(self):
            return NotImplemented
        return _same_fields(self, other)

    def __repr__(self) -> str:
        """Short summary without the pointwise array."""
        return (
            f"ConvergenceStudy(n={len(self.refinement)}, "
            f"refinement={self.refinement.tolist()}, "
            f"step_change={self.step_change.tolist()}, "
            f"converged_level={self.converged_level}, "
            f"uncertainty={self.uncertainty:.6g})"
        )

    @property
    def converged(self) -> bool:
        """Whether some level is usable (the last step change is within ``tol``).

        This does not imply that the change shrinks with refinement: a steady
        drift whose steps stay within ``tol`` counts as converged. Check
        :attr:`contraction` when that matters.
        """
        return self.converged_level is not None

    @property
    def uncertainty(self) -> float:
        """Numerical uncertainty, in the unit of ``change``.

        The change between the converged level and the finest level; when not
        converged, the change left at the finest step.
        """
        if self.converged_level is not None:
            return float(self.change_from_finest[self.converged_level])
        return float(self.step_change[-1])

    @property
    def contraction(self) -> float:
        """Last step change over the one before; ``inf`` or NaN if that is 0."""
        last, prev = float(self.step_change[-1]), float(self.step_change[-2])
        if prev == 0.0:
            return math.nan if last == 0.0 else math.inf
        return last / prev

    @property
    def remaining_change_estimate(self) -> float | None:
        """``step_change[-1] * r / (1 - r)`` if 0 <= r < 1 - 1e-6, else ``None``.

        Estimates the error left in the finest level; exact for geometric
        changes only. A change is not an error; no extrapolation is applied and
        this is not folded into :attr:`uncertainty`. As r approaches 1 the
        estimate grows without bound; a value much larger than the step changes
        means the changes are not decaying. Within 1e-6 of 1, as for a steady
        drift, the estimate is ``None``.
        """
        r = self.contraction
        if r >= 0.0 and 1.0 - r > _R_NEAR_ONE:
            return float(self.step_change[-1]) * r / (1.0 - r)
        return None


def _converged_level(change_from_finest: np.ndarray, tol: float) -> int | None:
    """Coarsest level from which every level is within ``tol`` of the finest.

    The finest level itself is excluded; ``None`` when even the next to finest
    is not within ``tol``.
    """
    level = None
    for i in range(len(change_from_finest) - 2, -1, -1):
        if change_from_finest[i] <= tol:
            level = i
        else:
            break
    return level


def _pair(
    a: np.ndarray, b: np.ndarray, valid_a: np.ndarray, valid_b: np.ndarray
) -> np.ndarray:
    """Per-sample ``|a - b|``, NaN where not valid at both levels."""
    return np.where(valid_a & valid_b, np.abs(a - b), np.nan)


def convergence_study(
    refinement: ArrayLike,
    values: ArrayLike,
    *,
    tol: float,
    change: Literal["absolute", "relative"] = "absolute",
    valid: ArrayLike | None = None,
) -> ConvergenceStudy:
    """Decide whether ``values`` stopped changing as ``refinement`` advances.

    Args:
        refinement: Shape ``(n,)``, value of the refined knob per level, coarsest
            first (any strictly monotonic order). Only used for labels.
        values: Shape ``(n, *sample_shape)``, real or complex, one row per level
            and the same sample points in every row. Choose the quantity
            yourself (complex value, magnitude, dB, a derived ratio).
        tol: Tolerance declared in advance, finite and > 0, in the unit of
            ``change``. A change equal to ``tol`` passes.
        change: ``"absolute"`` compares ``max |v_a - v_b|``; ``"relative"``
            divides that by ``max |v_finest|``, one scale for the whole study.
            This differs from ``gsim.palace.refinement_convergence``, which
            normalises a signed change by the coarser pass.
        valid: Optional bool array of the shape of ``values``; False excludes a
            sample at that level. A comparison uses samples valid at both levels.

    Returns:
        The :class:`ConvergenceStudy`.

    Raises:
        ValueError: On fewer than three levels, a bad ``refinement``, ``values``,
            ``valid``, ``tol`` or ``change``, a non-finite value at a valid
            sample, a comparison with no common valid sample, or ``relative``
            with an all-zero finest level.

    Examples:
        Second-order sequence 1 + 0.2 h^2 with h halved each level:

        >>> h = np.array([1.0, 0.5, 0.25, 0.125])
        >>> s = convergence_study(h, 1 + 0.2 * h**2, tol=0.05)
        >>> [round(float(c), 4) for c in s.step_change]
        [0.15, 0.0375, 0.0094]
        >>> s.converged_level, round(s.uncertainty, 4)
        (1, 0.0469)
        >>> round(s.contraction, 3), round(s.remaining_change_estimate, 4)
        (0.25, 0.0031)
    """
    try:
        ref = np.asarray(refinement, dtype=float)
    except (TypeError, ValueError) as exc:
        msg = f"refinement must be numeric, got {refinement!r}"
        raise ValueError(msg) from exc
    if ref.ndim != 1 or not np.all(np.isfinite(ref)):
        msg = f"refinement must be 1-D and finite, got {ref.tolist()}"
        raise ValueError(msg)
    ref_steps = np.diff(ref)
    if not (np.all(ref_steps > 0) or np.all(ref_steps < 0)):
        msg = f"refinement must be strictly monotonic, got {ref.tolist()}"
        raise ValueError(msg)
    n_levels = ref.size
    if n_levels < _MIN_LEVELS:
        msg = f"a convergence study needs at least three levels, got {n_levels}"
        raise ValueError(msg)

    data = np.asarray(values)
    if data.dtype.kind not in "iufc":
        msg = f"values must be numeric (int, float or complex), got dtype {data.dtype}"
        raise ValueError(msg)
    # Subtract in float64 or complex128: integer differences wrap or overflow.
    data = data.astype(np.complex128 if data.dtype.kind == "c" else np.float64)
    if data.ndim < 1 or data.shape[0] != n_levels:
        n_rows = data.shape[0] if data.ndim else 0
        msg = f"values has {n_rows} levels, refinement has {n_levels}"
        raise ValueError(msg)
    if valid is None:
        is_valid = np.ones(data.shape, dtype=bool)
    else:
        is_valid = np.asarray(valid, dtype=bool)
        if is_valid.shape != data.shape:
            msg = f"valid shape {is_valid.shape} differs from values shape {data.shape}"
            raise ValueError(msg)
    if not np.all(np.isfinite(data[is_valid])):
        msg = (
            "non-finite value at a sample marked valid; mask it with `valid=` "
            "(for dB with -inf, pass linear magnitude or mask the sample)."
        )
        raise ValueError(msg)

    if (
        isinstance(tol, bool)
        or not isinstance(tol, numbers.Real)
        or not math.isfinite(tol_value := float(tol))
        or tol_value <= 0.0
    ):
        msg = f"tol must be a finite real number > 0, got {tol!r}"
        raise ValueError(msg)
    if change not in ("absolute", "relative"):
        msg = f"change must be 'absolute' or 'relative', got {change!r}"
        raise ValueError(msg)

    data = np.where(is_valid, data, 0)  # invalid samples may hold anything, even NaN
    finest = n_levels - 1
    step_pairs = [(k - 1, k) for k in range(1, n_levels)]
    finest_pairs = [(k, finest) for k in range(finest)]
    for lo, hi in (*step_pairs, *finest_pairs):
        if not (is_valid[lo] & is_valid[hi]).any():
            msg = f"no sample valid at both levels {lo} and {hi}; widen `valid`."
            raise ValueError(msg)

    scale = 1.0
    if change == "relative":
        scale = float(np.max(np.abs(data[-1])[is_valid[-1]], initial=0.0))
        if scale == 0.0:
            msg = (
                "the finest level is 0 at every valid sample, so relative change "
                "is undefined; use change='absolute'."
            )
            raise ValueError(msg)

    def pointwise(pairs: list[tuple[int, int]]) -> list[np.ndarray]:
        return [
            _pair(data[lo], data[hi], is_valid[lo], is_valid[hi]) / scale
            for lo, hi in pairs
        ]

    steps = pointwise(step_pairs)
    from_finest = pointwise(finest_pairs)
    step_change = np.array([np.nanmax(p) for p in steps])
    finest_change = np.array([*(np.nanmax(p) for p in from_finest), 0.0])

    level = _converged_level(finest_change, tol_value)

    return ConvergenceStudy(
        refinement=_readonly(ref),
        tol=tol_value,
        change=change,
        step_change=_readonly(step_change),
        change_from_finest=_readonly(finest_change),
        pointwise_step_change=_readonly(np.stack(steps)),
        converged_level=level,
    )
