"""Feature Selective Validation (FSV): how well do two curves agree in shape?

:func:`fsv_comparison` scores two real curves over the same axis with the
amplitude, feature and global difference measures (ADM, FDM, GDM). Each measure
comes back point by point and as a mean, with a confidence histogram over six
categories and the Grade and Spread that summarise it. Lower is better
everywhere. FSV is a graded comparison, not a pass/fail test, and it is
symmetric: the order of the two curves does not matter.

Method and sources
------------------

gsim implements FSV as IEEE Std 1597.1-2008 clause 6 specifies, and takes the
steps that clause leaves open from IEEE Std 1597.2-2010 clause 7. Where both are
silent, gsim chooses and says so below ("gsim choice"). J. Bongiorno and
A. Mariscotti, *Electronics* 11(16), 2532 (2022),
`doi:10.3390/electronics11162532 <https://doi.org/10.3390/electronics11162532>`_,
and A. Duffy and A. Orlandi, *ACES Journal* 21(2), 164-172 (2006), are secondary
references. The method has not been checked against IEEE Std 1597.1-2022.

The step letters are those of 1597.1 clause 6.4:

- **a. Working data.** Overlap of the x ranges, no extrapolation (1597.2 7.2.1
  notes 1-2); the curve with fewer points there supplies the grid and the other
  is linearly interpolated onto it. Tie: the lexicographically smaller grid
  (gsim choice). The y values are compared as given, no dB conversion (7.2.1 note
  5). Grids must be uniform to 1 % (7.2.1 note 3 expects equal spacing; gsim
  enforces it) and at least 26 points are needed (gsim choice: the smallest
  breakpoint is bin 10 and its ramp reaches bin 13). Without x, the curves are
  compared by index. No zero padding, although 7.2.1 note 7 describes padding the
  example to 256 points: padding moves the Annex H forty-percent points to bins
  20 and 24, away from the published ones, which the unpadded data reproduces.
- **b. Transform.** Real FFT of both curves.
- **c. Breakpoint.** DC part: bins 0 to 4 (1597.2 7.2.3 note 3, both signs of
  frequency). The 40 % point of a curve is the first bin k >= 5 whose cumulative
  magnitude, summed from bin 5 to the end, reaches 40 % of that sum (c2-c3;
  1597.2 7.2.3 notes 2 and 5). The common breakpoint is b = min(i40) + 5 (c4;
  the lower of the two, 1597.2 7.2.3 note 5). Weights of the low-pass and
  high-pass filters: Tables 1 and 2, 1, 0.834, 0.667, 0.5, 0.334, 0.167, 0 over
  bins b-3 to b+3, and the mirror image for the high pass (c5, d1). Both
  filters are zero on the DC bins and act on both signs of frequency, so the
  inverse transforms (c6, d2) are exactly real. The table values sum to 1.001
  on bins b-2, b-1, b+1 and b+2, so DC + low + high reproduces a curve to about
  1e-3 of its spectrum on those bins.
- **e. ADM.** Eq. 2 of 1597.1: the normalised amplitude difference of the low
  parts plus the offset term |chi/delta| exp(|chi/delta|) of the DC parts, always
  present (1597.2 7.2.5 notes 2-4). Zero denominators: a term is set to 0 when
  its denominator is at most 1e-12 mean(|y1| + |y2|) (gsim choice).
- **f, j, m. Means.** The mean over the points (eq. 3), for ADM, FDM and GDM
  alike. The summary GDM is the mean of the pointwise GDM, not hypot(ADM, FDM).
- **g, k. Histograms.** Table 3 edges 0.1, 0.2, 0.4, 0.8, 1.6; a value on an
  edge goes to the better category (1597.2 7.2.7 note 2).
- **h. Derivatives.** Eqs. 4-6: D_h x[i] = x[i+h] - x[i-h] without dx, lo' =
  D_2(lo), hi' = D_2(hi), hi'' = D_3(D_2(hi)). Near the ends the offset shrinks to
  d = min(h, i, N-1-i) and the difference is rescaled by h/d, so a straight line
  gives 2h times its slope everywhere (gsim choice: neither standard states an
  edge rule).
- **i. FDM.** Eqs. 7-10: three normalised differences of |lo'|, |hi'| and |hi''|
  with the constants 2, 6 and 7.2, FDM = 2|FDM1 + FDM2 + FDM3|.
- **l. GDM.** Eq. 11, GDM = sqrt(ADM^2 + FDM^2), pointwise.
- **n. Visual scale.** Table 4, :func:`visual_scale`; :attr:`FSVMeasure.visual_scale`
  is V of the mean.
- **Grade and Spread (6.5).** Threshold t, default 0.85, 0 < t < 1. Grade counts
  categories from Excellent until the cumulative fraction exceeds t. Spread
  counts adjacent categories, starting from the most populated one and adding
  the larger neighbour each step, until their fraction exceeds t. A fraction
  within 1e-12 of t does not exceed it. Ties go to the better category, both for
  the starting category and for equal neighbours (gsim choice). The ADM/FDM
  weighting by Grade and Spread (6.5; 1597.2 7.3 eq. 41) and the colour classes
  are not implemented: the ADM includes the ODM and the GDM is unweighted,
  the default of 1597.2 eq. 40.

On the Annex H example of 1597.2 (the published data is used in the test suite),
gsim reproduces the forty-percent points and the breakpoint exactly and the
published ADM (0.63 against 0.62) and GDM (0.83 against 0.80), but not the FDM
(0.43 against 0.39). Among 2520 readings of the open steps, none closes the FDM
gap while keeping the ADM.
"""

from __future__ import annotations

import dataclasses
import warnings
from dataclasses import dataclass
from typing import Any, overload

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "CONFIDENCE_CATEGORIES",
    "FSVComparison",
    "FSVMeasure",
    "fsv_comparison",
    "visual_scale",
]

CONFIDENCE_CATEGORIES: tuple[str, ...] = (
    "Excellent",
    "Very good",
    "Good",
    "Fair",
    "Poor",
    "Very poor",
)
"""Confidence categories, best first, for the edges 0.1, 0.2, 0.4, 0.8, 1.6."""

_EDGES = np.array([0.1, 0.2, 0.4, 0.8, 1.6])
_N_DC = 5  # bins 0-4 form the DC band
_RAMP_HALF_WIDTH = 3
# IEEE Std 1597.1-2008 Table 1: low-pass weights at b-3 ... b+3 (Table 2 is the mirror).
_LOW_PASS_WEIGHTS = np.array([1.0, 0.834, 0.667, 0.5, 0.334, 0.167, 0.0])
_BREAKPOINT_OFFSET = 5
_MASS_FRACTION = 0.4
_MIN_POINTS = (
    26  # smallest breakpoint 10, its ramp reaches bin 13, so bin 13 must exist
)
_RELATIVE_ZERO = 1e-12
_COUNT_TOL = 1e-12
_SPACING_TOL = 1e-2
_OVERLAP_WARN_FRACTION = 0.9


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


@dataclass(frozen=True, eq=False, repr=False)
class FSVMeasure:
    """One FSV difference measure (ADM, FDM or GDM) on the working grid.

    Instances compare equal when every field is equal, arrays exactly (NaN equals
    NaN); they are not hashable.

    Attributes:
        pointwise: Measure at every point of the working grid, non-negative.
        mean: Mean of ``pointwise``: the summary value. For the GDM this is the
            mean of the pointwise GDM, not ``hypot(adm.mean, fdm.mean)``.
        histogram: Fraction of points in each of :data:`CONFIDENCE_CATEGORIES`,
            best first; sums to 1.
        grade: 1 to 6, lower is better: the number of leading categories, from
            Excellent, needed for their fraction of the points to exceed the
            threshold.
        spread: 1 to 6, lower is better: the number of adjacent categories,
            grown from the most populated one, needed for their fraction of the
            points to exceed the threshold.
    """

    pointwise: np.ndarray
    mean: float
    histogram: np.ndarray
    grade: int
    spread: int

    @property
    def mean_category(self) -> str:
        """Label of :attr:`mean`, with the histogram's edges and boundary rule."""
        return CONFIDENCE_CATEGORIES[
            int(np.searchsorted(_EDGES, self.mean, side="left"))
        ]

    @property
    def visual_scale(self) -> float:
        """Visual scale V of :attr:`mean`, about 1 to 6 (IEEE 1597.1 Table 4)."""
        return visual_scale(self.mean)

    __hash__ = None  # type: ignore[assignment]

    def __eq__(self, other: object) -> bool:
        """Field-by-field equality; arrays exactly, NaN equal to NaN."""
        if type(other) is not type(self):
            return NotImplemented
        return _same_fields(self, other)

    def __repr__(self) -> str:
        """One-line summary."""
        return (
            f"FSVMeasure(mean={self.mean:.3f} {self.mean_category}, "
            f"grade={self.grade}, spread={self.spread})"
        )


@dataclass(frozen=True, eq=False, repr=False)
class FSVComparison:
    """Feature Selective Validation of two curves, from :func:`fsv_comparison`.

    Instances compare equal when every field is equal, arrays exactly (NaN equals
    NaN); they are not hashable.

    Attributes:
        x: Ascending working grid; the sample index when no x was given.
        adm: Amplitude difference measure, offset term included.
        fdm: Feature difference measure.
        gdm: Global difference measure.
        breakpoint: Common breakpoint bin on the working grid, the first thing
            to check when a score looks odd.
        threshold: Fraction of points that Grade and Spread must exceed.
    """

    x: np.ndarray
    adm: FSVMeasure
    fdm: FSVMeasure
    gdm: FSVMeasure
    breakpoint: int
    threshold: float

    __hash__ = None  # type: ignore[assignment]

    def __eq__(self, other: object) -> bool:
        """Field-by-field equality; arrays exactly, NaN equal to NaN."""
        if type(other) is not type(self):
            return NotImplemented
        return _same_fields(self, other)

    def __repr__(self) -> str:
        """One-line summary of the three measures."""

        def part(label: str, m: FSVMeasure) -> str:
            return (
                f"{label} {m.mean:.3f} {m.mean_category} "
                f"(grade {m.grade}, spread {m.spread})"
            )

        return (
            f"FSVComparison(N={len(self.x)}, x=[{self.x[0]:.6g}, {self.x[-1]:.6g}], "
            f"breakpoint={self.breakpoint}, {part('ADM', self.adm)}, "
            f"{part('FDM', self.fdm)}, {part('GDM', self.gdm)})"
        )


@overload
def visual_scale(x: float | np.floating) -> float: ...
@overload
def visual_scale(x: ArrayLike) -> float | np.ndarray: ...
def visual_scale(x: ArrayLike) -> float | np.ndarray:
    """Map FSV values onto the six-point visual scale of IEEE 1597.1 Table 4.

    The scale runs from 1 to about 6 and lines up with the six confidence categories,
    so it can be set beside visual ratings by experts. It is piecewise linear in
    the segments (0, 0.1], (0.1, 0.2], (0.2, 0.4], (0.4, 0.8] and (0.8, 1.6],
    each including its upper edge, and 6 above 1.6. The offsets 0.099, 0.199,
    0.399 and 0.799 are those printed in the table, so V is not continuous: it
    rises by 0.01 just above 0.1, drops by 0.005, 0.0025 and 0.00125 just above
    0.2, 0.4 and 0.8, and peaks at 6.00125 at 1.6 before the constant 6.

    Args:
        x: ADM, FDM or GDM value, a mean or pointwise; scalar or array,
            non-negative.

    Returns:
        V, a float for a scalar or 0-d input and an array of the same shape
        otherwise.

    Raises:
        ValueError: If a value is negative or NaN.

    Examples:
    >>> visual_scale(0.05), visual_scale(0.15), visual_scale(2.0)
    (1.5, 2.51, 6.0)
    """
    a = np.asarray(x, dtype=float)
    if not np.all(a >= 0.0):  # NaN fails the comparison
        raise ValueError("visual_scale needs non-negative, non-NaN values")
    v = np.select(
        [a <= 0.1, a <= 0.2, a <= 0.4, a <= 0.8, a <= 1.6],
        [
            1 + 10 * a,
            2 + 10 * (a - 0.099),
            3 + 5 * (a - 0.199),
            4 + 2.5 * (a - 0.399),
            5 + 1.25 * (a - 0.799),
        ],
        default=6.0,
    )
    return float(v) if v.ndim == 0 else v


def _read_only(a: np.ndarray) -> np.ndarray:
    """Mark the array read-only and return it."""
    a.setflags(write=False)
    return a


# --- input checking -------------------------------------------------------------------


def _check_threshold(threshold: object) -> float:
    """Check that the threshold is a real number in (0, 1), not a bool."""
    ok = isinstance(
        threshold, (int, float, np.integer, np.floating)
    ) and not isinstance(threshold, bool)
    try:
        value = float(threshold) if ok else np.nan
    except OverflowError:  # an int too large for a float
        value = np.nan
    if not 0.0 < value < 1.0:  # NaN fails the comparison
        raise ValueError(
            f"threshold must be a real number in (0, 1), got {threshold!r}; "
            "a cumulative fraction can never exceed 1"
        )
    return value


def _check_array(name: str, value: ArrayLike, *, is_y: bool) -> np.ndarray:
    """Check one argument is a real, finite, non-empty 1-D array; return it as float."""
    a = np.asarray(value)
    if a.dtype.kind == "c" and is_y:
        raise ValueError(
            f"{name} is complex; FSV compares real curves, so choose the quantity "
            "yourself: "
            "np.abs(s), 20*np.log10(np.abs(s)) or np.unwrap(np.angle(s))"
        )
    if a.dtype.kind not in "iuf":
        raise ValueError(f"{name} must hold real numbers, got dtype {a.dtype}")
    if a.ndim != 1 or a.size == 0:
        raise ValueError(
            f"{name} must be a non-empty 1-D array, got shape {a.shape}; "
            "to compare S-matrices, compare one entry at a time"
        )
    a = a.astype(float)
    bad = np.flatnonzero(~np.isfinite(a))
    if bad.size:
        raise ValueError(
            f"{name} has {bad.size} non-finite value(s), the first at index "
            f"{bad[0]}; FSV "
            "needs a contiguous finite curve, so trim the range (for a -inf dB value, "
            "pass the linear magnitude instead)"
        )
    return a


_RESAMPLE_HINT = (
    "resample onto a uniform grid, e.g. "
    "np.interp(np.linspace(x[0], x[-1], len(x)), x, y); "
    "a grid uniform in wavelength is not uniform in frequency"
)


def _check_grid(
    xname: str, x: np.ndarray, yname: str, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Check one grid is monotonic and uniform; return it ascending with its curve."""
    if len(x) != len(y):
        raise ValueError(f"{xname} has {len(x)} samples but {yname} has {len(y)}")
    if len(x) < 2:
        return x, y
    step = np.diff(x)
    sign = np.sign(x[-1] - x[0])
    bad = np.flatnonzero(step * sign <= 0.0)
    if bad.size:
        raise ValueError(
            f"{xname} must be strictly monotonic; first violation at index {bad[0] + 1}"
        )
    mean_step = step.mean()
    spread = np.abs(step - mean_step).max()
    if spread > _SPACING_TOL * abs(mean_step):
        raise ValueError(
            f"{xname} is not uniformly spaced: steps deviate by "
            f"{100 * spread / abs(mean_step):.3g} % "
            f"of the mean step (limit 1 %); {_RESAMPLE_HINT}"
        )
    if sign < 0:
        return x[::-1], y[::-1]
    return x, y


def _working_data(
    y1: np.ndarray, y2: np.ndarray, x1: np.ndarray | None, x2: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pair the curves and return the working grid and both curves on it."""
    if x1 is None and x2 is None:
        if len(y1) != len(y2):
            raise ValueError(
                f"y1 has {len(y1)} samples and y2 has {len(y2)}; without x1 and x2 the "
                "curves "
                "are compared index by index and must match; pass x1 and x2 to align "
                "different grids"
            )
        n = len(y1)
        if n < _MIN_POINTS:
            _too_short(n)
        return np.arange(n, dtype=float), y1, y2
    if x1 is None or x2 is None:
        raise ValueError(
            "pass both x1 and x2, or neither; for a shared grid, pass the same array "
            "twice"
        )

    x1, y1 = _check_grid("x1", x1, "y1", y1)
    x2, y2 = _check_grid("x2", x2, "y2", y2)
    lo, hi = max(x1[0], x2[0]), min(x1[-1], x2[-1])
    if not hi > lo:
        raise ValueError(
            f"the x ranges [{x1[0]:.6g}, {x1[-1]:.6g}] and "
            f"[{x2[0]:.6g}, {x2[-1]:.6g}] have no "
            "overlap of more than one point; check that both use the same units "
            "(Hz against GHz, um against nm)"
        )
    g1 = x1[(x1 >= lo) & (x1 <= hi)]
    g2 = x2[(x2 >= lo) & (x2 <= hi)]
    n = min(len(g1), len(g2))
    if n < _MIN_POINTS:
        _too_short(n, overlap=(lo, hi), trimmed=n < min(len(x1), len(x2)))
    if len(g1) != len(g2):
        grid = g1 if len(g1) < len(g2) else g2
    elif np.array_equal(g1, g2):
        grid = g1
    else:
        first = np.flatnonzero(g1 != g2)[0]
        grid = g1 if g1[first] < g2[first] else g2

    kept1 = (hi - lo) / (x1[-1] - x1[0])
    kept2 = (hi - lo) / (x2[-1] - x2[0])
    if min(kept1, kept2) < _OVERLAP_WARN_FRACTION:
        warnings.warn(
            f"only the overlap [{lo:.6g}, {hi:.6g}] of the x ranges "
            f"[{x1[0]:.6g}, {x1[-1]:.6g}] "
            f"and [{x2[0]:.6g}, {x2[-1]:.6g}] is compared: it keeps "
            f"{100 * kept1:.3g} % and "
            f"{100 * kept2:.3g} % of the two ranges",
            UserWarning,
            stacklevel=3,
        )
    return grid, np.interp(grid, x1, y1), np.interp(grid, x2, y2)


def _too_short(
    n: int, *, overlap: tuple[float, float] | None = None, trimmed: bool = False
) -> None:
    """Raise for a working grid of fewer than 26 points."""
    where = ""
    if overlap is not None and trimmed:
        where = (
            f" in the overlap [{overlap[0]:.6g}, {overlap[1]:.6g}] of the two x ranges"
        )
    raise ValueError(
        f"FSV needs at least {_MIN_POINTS} samples, but the working grid has "
        f"N = {n}{where}; "
        "rerun on a denser sweep (for example num_points or num_freqs of at least 26). "
        "Interpolating up does not add information."
    )


# --- algorithm ------------------------------------------------------------------------


def _forty_percent_bin(magnitude: np.ndarray) -> int:
    """First bin at or above the DC band reaching 40 % of the magnitude above it."""
    tail = magnitude[_N_DC:]
    total = tail.sum()
    if total <= 0.0:
        return _N_DC
    return int(np.argmax(np.cumsum(tail) >= _MASS_FRACTION * total)) + _N_DC


def _filter_weights(b: int, n_bins: int) -> tuple[np.ndarray, np.ndarray]:
    """Low-pass and high-pass weights on bins 0 ... n_bins - 1 (1597.1 Tables 1, 2).

    The low-pass weight is 1 below b - 3, 0 above b + 3 and the Table 1 values in
    between; the high-pass weight is its mirror image about b (Table 2).
    """
    k = np.arange(n_bins)
    low = np.interp(
        k - b,
        np.arange(-_RAMP_HALF_WIDTH, _RAMP_HALF_WIDTH + 1),
        _LOW_PASS_WEIGHTS,
        left=1.0,
        right=0.0,
    )
    high = np.interp(
        b - k,
        np.arange(-_RAMP_HALF_WIDTH, _RAMP_HALF_WIDTH + 1),
        _LOW_PASS_WEIGHTS,
        left=1.0,
        right=0.0,
    )
    return low, high


def _band_split(
    y1: np.ndarray, y2: np.ndarray
) -> tuple[
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray, np.ndarray],
    tuple[int, int],
    int,
]:
    """Split both curves into DC, low and high bands.

    Returns (parts1, parts2, (i40_1, i40_2), b).
    """
    n = len(y1)
    spectra = (np.fft.rfft(y1), np.fft.rfft(y2))
    i40 = (
        _forty_percent_bin(np.abs(spectra[0])),
        _forty_percent_bin(np.abs(spectra[1])),
    )
    b = min(i40) + _BREAKPOINT_OFFSET
    low, high = _filter_weights(b, len(spectra[0]))
    above_dc = np.arange(len(spectra[0])) >= _N_DC
    masks = (
        (~above_dc).astype(float),
        np.where(above_dc, low, 0.0),
        np.where(above_dc, high, 0.0),
    )
    parts = tuple(tuple(np.fft.irfft(s * m, n) for m in masks) for s in spectra)
    return parts[0], parts[1], i40, b  # type: ignore[return-value]


def _common_power_of_two_scale(
    a: np.ndarray, b: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Scale both curves by one power of two so the larger peak lies in [0.5, 1).

    Every measure is a ratio of values or spectra of both curves, and every
    zero test is relative, so a common factor leaves the result unchanged. A
    power of two keeps the scaling exact, so ordinary curves give bit-identical
    results, while curves near the float limits no longer overflow in the sums,
    the FFT and the derivatives, or lose precision as subnormals. Two all-zero
    curves are returned unchanged.
    """
    peak = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))))
    if peak == 0.0:
        return a, b
    _, exponent = np.frexp(peak)
    return np.ldexp(a, -exponent), np.ldexp(b, -exponent)


def _derivative(x: np.ndarray, h: int) -> np.ndarray:
    """Plain +-h difference, rescaled by h/d where the window shrinks near the ends."""
    n = len(x)
    i = np.arange(n)
    d = np.minimum(np.minimum(i, n - 1 - i), h)
    out = np.empty(n)
    inner = d >= 1
    out[inner] = (h / d[inner]) * (x[i[inner] + d[inner]] - x[i[inner] - d[inner]])
    out[0] = 2 * h * (x[1] - x[0])
    out[-1] = 2 * h * (x[-1] - x[-2])
    return out


def _normalised_difference(
    a: np.ndarray, b: np.ndarray, c: float, scale: float
) -> np.ndarray:
    """(|a| - |b|) / (c mean(|a| + |b|)), or zeros when the denominator is round-off."""
    denominator = c * np.mean(np.abs(a) + np.abs(b))
    if denominator <= _RELATIVE_ZERO * scale:
        return np.zeros_like(a)
    return (np.abs(a) - np.abs(b)) / denominator


def _histogram(values: np.ndarray) -> np.ndarray:
    """Fraction of points in each confidence category."""
    categories = np.searchsorted(_EDGES, values, side="left")
    return np.bincount(categories, minlength=len(CONFIDENCE_CATEGORIES)) / len(values)


def _grade_spread(histogram: np.ndarray, threshold: float) -> tuple[int, int]:
    """Grade and Spread of a histogram: the cumulative fraction must exceed threshold.

    A fraction within ``_COUNT_TOL`` of the threshold does not exceed it, so 17 of
    20 points do not exceed 0.85. Spread starts from the most populated category
    (the better one on a tie) and adds the larger neighbour each step (the better
    side on a tie).
    """
    limit = threshold + _COUNT_TOL
    exceeds = np.cumsum(histogram) > limit
    # A threshold within _COUNT_TOL of 1 is exceeded by no prefix: every category.
    grade = int(np.argmax(exceeds)) + 1 if exceeds.any() else len(histogram)
    n = len(histogram)
    lo = hi = int(np.argmax(histogram))  # argmax returns the first, the better one
    total = float(histogram[lo])
    while total <= limit and hi - lo + 1 < n:
        left = histogram[lo - 1] if lo > 0 else -1.0
        right = histogram[hi + 1] if hi < n - 1 else -1.0
        if left >= right:
            lo -= 1
            total += left
        else:
            hi += 1
            total += right
    return grade, hi - lo + 1


def _measure(pointwise: np.ndarray, threshold: float) -> FSVMeasure:
    """Build the result for one measure from its pointwise values."""
    histogram = _histogram(pointwise)
    grade, spread = _grade_spread(histogram, threshold)
    return FSVMeasure(
        pointwise=_read_only(pointwise),
        mean=float(pointwise.mean()),
        histogram=_read_only(histogram),
        grade=grade,
        spread=spread,
    )


def fsv_comparison(
    y1: ArrayLike,
    y2: ArrayLike,
    *,
    x1: ArrayLike | None = None,
    x2: ArrayLike | None = None,
    threshold: float = 0.85,
) -> FSVComparison:
    """Score how well the shapes of two real curves agree (FSV).

    The comparison is symmetric: the order of the curves does not matter. It
    compares the curves as given, so choose the quantity and scale yourself
    (``np.abs(s)``, ``20 * np.log10(np.abs(s))``, ``np.unwrap(np.angle(s))``);
    scores differ between scales. The method, which follows IEEE Std
    1597.1-2008 clause 6, and gsim's choices for the steps the standards leave
    open are in the :mod:`gsim.common.fsv` module docstring.

    Args:
        y1: Real, finite 1-D curve. Integers are accepted and cast to float.
        y2: Real, finite 1-D curve, like ``y1``.
        x1: Sample positions of ``y1``; pass both ``x1`` and ``x2`` or neither.
            Each must be strictly monotonic (descending is reordered) and
            uniformly spaced to 1 % of the step; resample first otherwise, for
            example ``np.interp(np.linspace(x[0], x[-1], len(x)), x, y)``. Mind
            that a grid uniform in wavelength is not uniform in frequency, and
            pass ``log10(f)`` for a logarithmic sweep. Only the overlap of the
            two ranges is compared, and a ``UserWarning`` says so when it keeps
            less than 90 % of either range. Without x, the curves must have
            equal lengths and are compared index by index (equal lengths say
            nothing about equal grids); the result's ``x`` is then the sample
            index.
        x2: Sample positions of ``y2``, as for ``x1``.
        threshold: Fraction of points that Grade and Spread must reach,
            ``0 < threshold < 1``.

    Returns:
        ADM, FDM and GDM, each with pointwise values, mean, histogram, Grade
        and Spread; the working grid and the breakpoint bin.

    Raises:
        ValueError: For a bad ``threshold``, a dtype that is not real numbers,
            complex curves, arrays that are not 1-D, non-finite values, unequal
            lengths, one x without the other, an x that is non-monotonic or not
            uniformly spaced, ranges that do not overlap, or a working grid of
            fewer than 26 points. The smallest breakpoint is bin 10 and its
            ramp reaches bin 13, so a shorter grid leaves the high band empty.

    Examples:
    >>> import numpy as np
    >>> n = np.arange(64)
    >>> a = 1 + 0.2 * np.cos(2 * np.pi * 8 * n / 64)
    >>> b = 1 + 0.1 * np.cos(2 * np.pi * 8 * n / 64)
    >>> cmp = fsv_comparison(a, b)
    >>> round(cmp.adm.mean, 3), round(cmp.fdm.mean, 3)
    (0.333, 0.333)
    >>> cmp.adm.mean_category, cmp.adm.grade, cmp.adm.spread
    ('Good', 4, 4)
    >>> fsv_comparison(a, a).gdm.mean
    0.0
    """
    threshold = _check_threshold(threshold)
    arrays = {
        "y1": _check_array("y1", y1, is_y=True),
        "y2": _check_array("y2", y2, is_y=True),
    }
    if x1 is not None:
        arrays["x1"] = _check_array("x1", x1, is_y=False)
    if x2 is not None:
        arrays["x2"] = _check_array("x2", x2, is_y=False)

    x, a, b = _working_data(
        arrays["y1"], arrays["y2"], arrays.get("x1"), arrays.get("x2")
    )

    a, b = _common_power_of_two_scale(a, b)
    scale = float(np.mean(np.abs(a) + np.abs(b)))
    (dc_a, lo_a, hi_a), (dc_b, lo_b, hi_b), _, breakpoint_bin = _band_split(a, b)

    def ratio(p: np.ndarray, q: np.ndarray, c: float) -> np.ndarray:
        return _normalised_difference(p, q, c, scale)

    odm = np.abs(ratio(dc_a, dc_b, 1.0))
    adm = np.abs(ratio(lo_a, lo_b, 1.0)) + odm * np.exp(odm)

    d_lo_a, d_lo_b = _derivative(lo_a, 2), _derivative(lo_b, 2)
    d_hi_a, d_hi_b = _derivative(hi_a, 2), _derivative(hi_b, 2)
    dd_hi_a, dd_hi_b = _derivative(d_hi_a, 3), _derivative(d_hi_b, 3)
    fdm = 2.0 * np.abs(
        ratio(d_lo_a, d_lo_b, 2.0)
        + ratio(d_hi_a, d_hi_b, 6.0)
        + ratio(dd_hi_a, dd_hi_b, 7.2)
    )
    gdm = np.hypot(adm, fdm)

    return FSVComparison(
        x=_read_only(np.array(x, dtype=float)),
        adm=_measure(adm, threshold),
        fdm=_measure(fdm, threshold),
        gdm=_measure(gdm, threshold),
        breakpoint=breakpoint_bin,
        threshold=threshold,
    )
