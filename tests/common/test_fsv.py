"""Feature Selective Validation of two curves.

Expected values come from three independent sources: hand derivations from the
algorithm in the ``gsim.common.fsv`` module docstring (constant curves, pure
tones, a known amplitude ratio), the tables of IEEE Std 1597.1-2008 clause 6
(Tables 1 to 4), and the worked example of IEEE Std 1597.2-2010 Annex H, whose
data is in ``tests/data/fsv_annex_h.txt``. None is a re-run of the implementation.
"""

from __future__ import annotations

import ast
import dataclasses
import doctest
import inspect
import warnings
from pathlib import Path

import numpy as np
import pytest
import scipy.constants

import gsim.common.fsv as fsv_module
from gsim.common.fsv import (
    _EDGES,
    CONFIDENCE_CATEGORIES,
    FSVComparison,
    FSVMeasure,
    _band_split,
    _derivative,
    _filter_weights,
    _grade_spread,
    fsv_comparison,
    visual_scale,
)


def curves(n: int = 201) -> tuple[np.ndarray, np.ndarray]:
    """Two different, non-trivial positive curves of n points."""
    t = np.linspace(0.0, 1.0, n)
    y1 = 1.0 + 0.5 * np.sin(2 * np.pi * 3 * t) + 0.2 * np.sin(2 * np.pi * 17 * t)
    y2 = (
        1.1
        + 0.4 * np.sin(2 * np.pi * 3.3 * t)
        + 0.25 * np.sin(2 * np.pi * 15 * t + 0.3)
    )
    return y1, y2


def measures(cmp: FSVComparison) -> tuple[FSVMeasure, FSVMeasure, FSVMeasure]:
    return cmp.adm, cmp.fdm, cmp.gdm


class TestIdenticalCurves:
    def test_identical_curves_score_zero(self):
        y, _ = curves()
        cmp = fsv_comparison(y, y.copy())
        for m in measures(cmp):
            assert np.all(m.pointwise == 0.0)
            assert m.mean == 0.0
            np.testing.assert_array_equal(m.histogram, [1, 0, 0, 0, 0, 0])
            assert (m.grade, m.spread) == (1, 1)
            assert m.mean_category == "Excellent"

    @pytest.mark.parametrize(
        "value",
        [0.0, 1.0, 1e308, -np.finfo(float).max, 1e-300, 5e-324],
        ids=["zero", "one", "1e308", "-max", "1e-300", "smallest-subnormal"],
    )
    def test_identical_constant_curves_score_zero_at_any_magnitude(self, value):
        # Near the float limits the sums, FFT and derivatives would overflow (NaN)
        # or lose all precision without the common rescaling of both curves.
        y = np.full(64, value)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cmp = fsv_comparison(y, y.copy())
        for m in measures(cmp):
            assert np.all(m.pointwise == 0.0)
            np.testing.assert_array_equal(m.histogram, [1, 0, 0, 0, 0, 0])
            assert (m.grade, m.spread) == (1, 1)

    def test_identical_shaped_curves_at_the_float_maximum_score_zero(self):
        y, _ = curves()
        y = y * (np.finfo(float).max / np.max(np.abs(y)))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cmp = fsv_comparison(y, y.copy())
        for m in measures(cmp):
            assert np.all(m.pointwise == 0.0)


class TestSymmetryAndInvariance:
    def test_swapping_the_curves_changes_nothing(self):
        y1, y2 = curves()
        a, b = fsv_comparison(y1, y2), fsv_comparison(y2, y1)
        for ma, mb in zip(measures(a), measures(b), strict=True):
            np.testing.assert_array_equal(ma.pointwise, mb.pointwise)
        assert a.breakpoint == b.breakpoint

    def test_swapping_curves_on_different_grids_with_equal_counts_changes_nothing(self):
        # Both grids keep 200 points in the overlap, so the tie rule picks the grid.
        y1, y2 = curves()
        x1 = np.linspace(0.0, 1.0, 201)
        x2 = np.linspace(0.001, 1.001, 201)
        a = fsv_comparison(y1, y2, x1=x1, x2=x2)
        b = fsv_comparison(y2, y1, x1=x2, x2=x1)
        np.testing.assert_array_equal(a.x, b.x)
        for ma, mb in zip(measures(a), measures(b), strict=True):
            np.testing.assert_array_equal(ma.pointwise, mb.pointwise)

    @pytest.mark.parametrize("factor", [7.3, -2.0])
    def test_scaling_both_curves_changes_nothing(self, factor):
        # Every term is a ratio of quantities that scale together; the residual is
        # round-off in the FFT (about 1e-14 absolute at x7.3, measured), below 1e-12.
        y1, y2 = curves()
        ref = fsv_comparison(y1, y2)
        scaled = fsv_comparison(factor * y1, factor * y2)
        for mr, ms in zip(measures(ref), measures(scaled), strict=True):
            np.testing.assert_allclose(
                ms.pointwise, mr.pointwise, rtol=1e-12, atol=1e-12
            )

    @pytest.mark.parametrize(
        "factor", [1e300, 1e-300, 1e308 / 1.75], ids=["1e300", "1e-300", "near-max"]
    )
    def test_scaling_to_the_float_limits_changes_nothing(self, factor):
        # 1e308 / 1.75 brings the larger peak (about 1.71) close to the float
        # maximum, where the sum over 201 points overflows unless rescaled.
        y1, y2 = curves()
        ref = fsv_comparison(y1, y2)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            scaled = fsv_comparison(factor * y1, factor * y2)
        assert scaled.breakpoint == ref.breakpoint
        for mr, ms in zip(measures(ref), measures(scaled), strict=True):
            np.testing.assert_allclose(
                ms.pointwise, mr.pointwise, rtol=1e-12, atol=1e-12
            )
            assert (ms.grade, ms.spread) == (mr.grade, mr.spread)

    @pytest.mark.parametrize("exponent", [-1000, -10, 10, 1000])
    def test_a_power_of_two_scaling_gives_bit_identical_scores(self, exponent):
        # Both curves are rescaled internally by a common power of two, which is
        # exact, so a power-of-two input scaling changes no bit of the result.
        y1, y2 = curves()
        ref = fsv_comparison(y1, y2)
        scaled = fsv_comparison(np.ldexp(y1, exponent), np.ldexp(y2, exponent))
        for mr, ms in zip(measures(ref), measures(scaled), strict=True):
            np.testing.assert_array_equal(ms.pointwise, mr.pointwise)


class TestBandSplit:
    def test_the_bands_sum_back_to_the_curve_up_to_the_table_ramp(self):
        # Tables 1 and 2 of IEEE 1597.1 give weights that sum to 1.001 on bins
        # b -+ 1 and b -+ 2 (0.834 + 0.167, 0.667 + 0.334) and to 1 elsewhere, so the
        # residual y - (dc + lo + hi) is -0.001 times the spectrum on those four bins
        # and their mirror images, nothing else. Its size is bounded by 0.001 times
        # the sum of |Y_k| over the 8 bins, divided by N; 1e-14 covers FFT round-off.
        y1, y2 = curves()
        parts1, parts2, _, b = _band_split(y1, y2)
        k = np.r_[b - 2 : b, b + 1 : b + 3]
        for y, parts in ((y1, parts1), (y2, parts2)):
            n = len(y)
            spectrum = np.fft.fft(y)
            residual = y - sum(parts)
            bins = np.r_[k, n - k]
            bound = 1e-3 * np.abs(spectrum[bins]).sum() / n
            assert np.abs(residual).max() <= bound + 1e-14
            # Off the ramp the split is exact: the residual spectrum vanishes there.
            off = np.setdiff1d(np.arange(n), bins)
            np.testing.assert_allclose(np.fft.fft(residual)[off], 0.0, atol=1e-11)

    def test_a_two_tone_curve_splits_into_its_tones(self):
        n = np.arange(64)
        lo_tone = np.cos(2 * np.pi * 6 * n / 64)
        hi_tone = np.cos(2 * np.pi * 20 * n / 64)
        y = lo_tone + hi_tone
        (dc, lo, hi), _, i40, b = _band_split(y, y)
        assert i40 == (6, 6)
        assert b == 11
        np.testing.assert_allclose(dc, 0.0, atol=1e-13)
        np.testing.assert_allclose(lo, lo_tone, atol=1e-13)
        np.testing.assert_allclose(hi, hi_tone, atol=1e-13)

    def test_the_common_breakpoint_is_the_smaller_forty_percent_bin_plus_five(self):
        n = np.arange(64)
        y1 = 1 + np.cos(2 * np.pi * 8 * n / 64)
        y2 = 1 + np.cos(2 * np.pi * 12 * n / 64)
        _, _, i40, b = _band_split(y1, y2)
        assert i40 == (8, 12)
        assert b == 13

    def test_a_curve_without_content_above_dc_has_its_forty_percent_point_on_bin_five(
        self,
    ):
        y = np.zeros(64)
        _, _, i40, b = _band_split(y, y)
        assert i40 == (5, 5)
        assert b == 10


class TestFilterWeights:
    """IEEE 1597.1-2008 Tables 1 (low-pass) and 2 (high-pass)."""

    def test_the_low_pass_weights_run_from_one_to_zero_over_the_breakpoint_pm_3(self):
        lo, _ = _filter_weights(12, 30)
        np.testing.assert_array_equal(lo[:9], 1.0)
        np.testing.assert_array_equal(
            lo[9:16], [1.0, 0.834, 0.667, 0.5, 0.334, 0.167, 0.0]
        )
        np.testing.assert_array_equal(lo[16:], 0.0)

    def test_the_high_pass_weights_are_the_mirror_image(self):
        lo, hi = _filter_weights(12, 30)
        np.testing.assert_array_equal(hi[:9], 0.0)
        np.testing.assert_array_equal(
            hi[9:16], [0.0, 0.167, 0.334, 0.5, 0.667, 0.834, 1.0]
        )
        np.testing.assert_array_equal(hi[16:], 1.0)
        # Table 2 is Table 1 reflected about the breakpoint.
        for j in range(-3, 4):
            assert hi[12 + j] == lo[12 - j]


class TestConstantCurves:
    def test_three_against_one(self):
        cmp = fsv_comparison(np.full(64, 3.0), np.full(64, 1.0))
        expected = 0.5 * np.exp(0.5)  # ODM = |3-1|/mean(3+1) = 1/2, ADM = ODM exp(ODM)
        np.testing.assert_allclose(cmp.adm.pointwise, expected, rtol=1e-12)
        assert expected == pytest.approx(0.8243606353500641, rel=1e-15)
        np.testing.assert_allclose(cmp.fdm.pointwise, 0.0, atol=1e-12)
        np.testing.assert_allclose(cmp.gdm.pointwise, expected, rtol=1e-12)
        assert cmp.adm.mean_category == "Poor"
        np.testing.assert_array_equal(cmp.adm.histogram, [0, 0, 0, 0, 1, 0])
        assert (cmp.adm.grade, cmp.adm.spread) == (5, 1)

    def test_two_against_one(self):
        cmp = fsv_comparison(np.full(64, 2.0), np.full(64, 1.0))
        expected = np.exp(1 / 3) / 3  # ODM = 1/3
        np.testing.assert_allclose(cmp.adm.pointwise, expected, rtol=1e-12)
        assert expected == pytest.approx(0.4652041416953632, rel=1e-15)
        assert cmp.adm.mean_category == "Fair"
        np.testing.assert_array_equal(cmp.adm.histogram, [0, 0, 0, 1, 0, 0])
        assert (cmp.adm.grade, cmp.adm.spread) == (4, 1)


class TestLowBandAmplitude:
    @pytest.mark.parametrize("offset", [1.0, 0.0], ids=["with-dc", "zero-mean"])
    def test_an_amplitude_ratio_of_two_scores_one_third(self, offset):
        # |A-B|/(A+B) = 0.1/0.3 for ADM and FDM, whatever the shape of the tone. The
        # zero-mean case has a numerically zero DC band: it tests the zero-denominator
        # guard.
        n = np.arange(64)
        tone = np.cos(2 * np.pi * 8 * n / 64)
        cmp = fsv_comparison(offset + 0.2 * tone, offset + 0.1 * tone)
        assert cmp.adm.mean == pytest.approx(1 / 3, abs=1e-12)
        assert cmp.fdm.mean == pytest.approx(1 / 3, abs=1e-12)
        assert (
            max(cmp.adm.mean, cmp.fdm.mean)
            <= cmp.gdm.mean
            <= cmp.adm.mean + cmp.fdm.mean
        )


class TestDerivative:
    def test_the_two_sample_difference_of_a_line_is_four_slopes_everywhere(self):
        x = 0.37 * np.arange(40) + 1.0
        np.testing.assert_allclose(_derivative(x, 2), 4 * 0.37, rtol=1e-13)

    def test_the_three_sample_difference_of_a_constant_derivative_vanishes(self):
        x = 0.37 * np.arange(40) + 1.0
        np.testing.assert_allclose(_derivative(_derivative(x, 2), 3), 0.0, atol=1e-13)


def _difference(x: np.ndarray, h: int) -> np.ndarray:
    """Scalar-loop reference of the module's end-corrected +-h difference."""
    n = len(x)
    out = np.zeros(n)
    for i in range(n):
        d = min(h, i, n - 1 - i)
        if d == 0:
            out[i] = 2 * h * (x[1] - x[0] if i == 0 else x[-1] - x[-2])
        else:
            out[i] = (h / d) * (x[i + d] - x[i - d])
    return out


class TestHighBandFeatureDifference:
    """FDM of two curves that differ only above the breakpoint ramp.

    Curves a = 1 + cos(5t) + A cos(24t) and b = 1 + cos(5t) + B cos(24t), where
    t = 2 pi n / 64 and A = 0.2, B = 0.1. Bin 5 holds 1 / (1 + A) >= 40 % of the
    magnitude above the DC band for both, so each i40 is 5 and the breakpoint
    is 10: the ramp is 1 up to bin 7 and 0 from bin 13. Bin 5 is therefore wholly
    low band and bin 24 wholly high band, and the DC and low bands are the same
    in a and b. ADM is 0 and only the high-band terms of the FDM remain.

    The high band is A cos(theta n), B cos(theta n). The two differences are
    linear operators, so hi' = A g1 and hi'' = A g2 for b with B in place of A,
    with the same vectors g1 = D_2 cos(theta n) and g2 = D_3 g1. The term
    (|a| - |b|) / (c mean(|a| + |b|)) becomes
    ((A - B) / (A + B)) |g| / (c mean|g|), so the discrete operator only enters
    through the shapes |g1| / mean|g1| and |g2| / mean|g2|, which have mean 1.
    With k = (A - B) / (A + B) = 1/3:

    - FDM[i] = 2 k (|g1[i]| / (6 mean|g1|) + |g2[i]| / (7.2 mean|g2|));
    - mean FDM = 2 k (1 / 6 + 1 / 7.2) = 0.2037..., whatever the operator.

    The mean cannot tell the constants 6 and 7.2 apart, so the pointwise value is
    checked too, with g1 and g2 from a plain scalar loop of the end-corrected
    difference written in the module docstring (not the module's own function).
    """

    n = 64
    amp_a, amp_b = 0.2, 0.1

    @pytest.fixture
    def result(self):
        t = 2 * np.pi * np.arange(self.n) / self.n
        common = 1.0 + np.cos(5 * t)
        return fsv_comparison(
            common + self.amp_a * np.cos(24 * t), common + self.amp_b * np.cos(24 * t)
        )

    def test_the_breakpoint_is_ten_and_the_other_measures_are_the_expected_ones(
        self, result
    ):
        assert result.breakpoint == 10
        # ADM: same DC and low band, so only round-off remains (about 1e-16 relative).
        np.testing.assert_allclose(result.adm.pointwise, 0.0, atol=1e-12)

    def test_the_mean_is_two_k_times_the_sum_of_the_inverse_constants(self, result):
        k = (self.amp_a - self.amp_b) / (self.amp_a + self.amp_b)
        expected = 2 * k * (1 / 6 + 1 / 7.2)
        # The low-band terms are round-off ratios (about 1e-15), well below 1e-10.
        assert result.fdm.mean == pytest.approx(expected, abs=1e-10)

    def test_each_point_weights_the_two_shapes_by_their_own_constant(self, result):
        theta = 2 * np.pi * 24 / self.n
        g1 = _difference(np.cos(theta * np.arange(self.n)), 2)
        g2 = _difference(g1, 3)
        k = (self.amp_a - self.amp_b) / (self.amp_a + self.amp_b)
        expected = (
            2
            * k
            * (
                np.abs(g1) / (6 * np.mean(np.abs(g1)))
                + np.abs(g2) / (7.2 * np.mean(np.abs(g2)))
            )
        )
        # Agreement to FFT round-off of the band split (about 1e-16 on values of
        # order 1); 1e-10 leaves margin for the amplified second difference.
        np.testing.assert_allclose(result.fdm.pointwise, expected, atol=1e-10)
        # The shapes differ, so swapping 6 and 7.2 would change the pointwise values.
        swapped = (
            2
            * k
            * (
                np.abs(g1) / (7.2 * np.mean(np.abs(g1)))
                + np.abs(g2) / (6 * np.mean(np.abs(g2)))
            )
        )
        assert np.max(np.abs(swapped - expected)) > 1e-2


class TestCategories:
    @pytest.mark.parametrize(
        ("value", "label"),
        [
            (0.1, "Excellent"),
            (0.1 + 1e-12, "Very good"),
            (1.6, "Poor"),
            (1.6 + 1e-12, "Very poor"),
        ],
    )
    def test_a_value_on_an_edge_goes_to_the_better_category(self, value, label):
        m = FSVMeasure(np.array([value]), value, np.zeros(6), 1, 1)
        assert m.mean_category == label

    def test_the_labels_run_from_excellent_to_very_poor(self):
        assert CONFIDENCE_CATEGORIES == (
            "Excellent",
            "Very good",
            "Good",
            "Fair",
            "Poor",
            "Very poor",
        )

    def test_the_histogram_counts_points_in_each_category(self):
        # Constant curves: ADM is 0.824 at every point, all Poor.
        cmp = fsv_comparison(np.full(64, 3.0), np.full(64, 1.0))
        assert cmp.adm.histogram.sum() == pytest.approx(1.0)
        assert cmp.adm.histogram[4] == 1.0


class TestGradeAndSpread:
    @pytest.mark.parametrize(
        ("hist", "expected"),
        [
            ((0.1, 0, 0.3, 0.3, 0.3, 0), (5, 3)),
            ((0.5, 0, 0, 0, 0, 0.5), (6, 6)),
            ((0.5, 0.4, 0.1, 0, 0, 0), (2, 2)),
            ((0, 0, 0, 0, 0.5, 0.5), (6, 2)),
            # 17 of 20 equal the threshold; "exceed" (IEEE 1597.1 6.5) needs more.
            ((17 / 20, 0, 0, 0, 0, 3 / 20), (6, 6)),
            ((0.9, 0.1, 0, 0, 0, 0), (1, 1)),
        ],
    )
    def test_constructed_histograms(self, hist, expected):
        assert _grade_spread(np.array(hist), 0.85) == expected

    def test_spread_grows_from_the_largest_category_not_the_shortest_window(self):
        # Largest category is the third (0.31). Growing outward (larger neighbour
        # first): {3}=0.31, {3,4}=0.60, {3,4,5}=0.70, then the empty 2 and 6 tie and
        # the better side goes first: {2..5}=0.70, {1..5}=1.00 -> 5 categories. The
        # shortest window anywhere, {1..4} = 0.90, would give 4.
        hist = np.array([0.30, 0, 0.31, 0.29, 0.10, 0])
        assert _grade_spread(hist, 0.85) == (4, 5)

    def test_a_tie_for_the_largest_category_starts_from_the_better_one(self):
        # Categories 1 and 6 hold 0.4 each. From category 1: {1}=0.4, {1,2}=0.6 > 0.5.
        # From category 6 it would take six categories.
        hist = np.array([0.4, 0.2, 0, 0, 0, 0.4])
        assert _grade_spread(hist, 0.5) == (2, 2)

    def test_equal_neighbours_are_added_better_side_first(self):
        # Largest is category 3 (0.4); 2 and 4 are both empty. Better side first:
        # {2,3}=0.4, {1..3}=0.7, {1..4}=0.7, {1..5}=0.9 > 0.85 -> 5. Worse side first
        # would end at 6.
        hist = np.array([0.3, 0, 0.4, 0, 0.2, 0.1])
        assert _grade_spread(hist, 0.85) == (5, 5)

    def test_a_threshold_within_tolerance_of_one_counts_every_category(self):
        # No cumulative fraction can exceed 1 - 1e-12 + 1e-12, so Grade is all six
        # categories, not the first one.
        hist = np.array([0, 0, 0, 0, 0, 1.0])
        assert _grade_spread(hist, 1 - 1e-12) == (6, 6)
        hist = np.array([0.06, 0, 0, 0, 0, 0.94])
        assert _grade_spread(hist, 1 - 1e-13) == (6, 6)

    def test_a_lower_threshold_needs_fewer_categories(self):
        assert _grade_spread(np.array([0.1, 0, 0.3, 0.3, 0.3, 0]), 0.5) == (4, 2)

    def test_the_threshold_is_stored_on_the_result(self):
        y1, y2 = curves()
        assert fsv_comparison(y1, y2, threshold=0.5).threshold == 0.5
        assert fsv_comparison(y1, y2).threshold == 0.85


class TestVisualScale:
    """IEEE 1597.1-2008 Table 4, offsets as printed (0.099, 0.199, ...)."""

    @pytest.mark.parametrize(
        ("x", "v"),
        [
            (0.0, 1.0),
            (0.05, 1.5),
            (0.1, 2.0),
            (0.15, 2.51),
            (0.2, 3.01),
            (0.3, 3.505),
            (0.4, 4.005),
            (0.6, 4.5025),
            (0.8, 5.0025),
            (1.2, 5.50125),
            (1.6, 6.00125),
            (2.0, 6.0),
        ],
    )
    def test_the_table_values(self, x, v):
        # Each row is evaluated by hand from the table formula of its segment;
        # segments include their upper edge. Round-off of one or two operations is
        # below 1e-15 relative, so rtol 1e-12.
        assert visual_scale(x) == pytest.approx(v, rel=1e-12)

    def test_it_jumps_by_about_a_hundredth_just_above_each_edge(self):
        # The printed offsets make V discontinuous at the edges: V(0.1) = 2.0 but
        # V(0.1+) = 2.01; at 0.8, V = 5.0025 below and 5.00125 above.
        eps = 1e-9
        assert visual_scale(0.1 + eps) == pytest.approx(2.01, abs=1e-6)
        assert visual_scale(0.8 + eps) == pytest.approx(5.00125, abs=1e-6)
        assert visual_scale(1.6 + eps) == 6.0

    def test_an_array_in_gives_an_array_out(self):
        out = visual_scale(np.array([0.05, 0.15, 2.0]))
        np.testing.assert_allclose(out, [1.5, 2.51, 6.0], rtol=1e-12)
        assert isinstance(visual_scale(0.05), float)

    @pytest.mark.parametrize("bad", [-0.1, np.nan])
    def test_a_negative_or_nan_value_is_refused(self, bad):
        with pytest.raises(ValueError, match="visual_scale"):
            visual_scale(bad)

    def test_the_measure_property_is_the_scale_of_its_mean(self):
        cmp = fsv_comparison(np.full(64, 3.0), np.full(64, 1.0))
        assert cmp.adm.visual_scale == visual_scale(cmp.adm.mean)
        assert cmp.adm.visual_scale == pytest.approx(
            5 + 1.25 * (0.5 * np.exp(0.5) - 0.799), rel=1e-12
        )


class TestAnnexH:
    """The worked example of IEEE Std 1597.2-2010 Annex H.

    Published: forty-percent points at elements 18 and 24, breakpoint at element
    23 (0-based 17, 23 and 22), ADM 0.62, FDM 0.39, GDM 0.80, GDM visual scale 5.0.
    The ADM and GDM tolerances are the printed precision plus gsim's measured offset
    (+0.012 and +0.029). The FDM is off by +0.042: none of 2520 readings of the
    steps the standards leave open closes it while keeping the ADM, so its
    tolerance states the gap.
    """

    @pytest.fixture
    def data(self):
        path = Path(__file__).parents[1] / "data" / "fsv_annex_h.txt"
        if not path.is_file():
            pytest.skip(f"Annex H data file {path.name} is not present")
        d = np.loadtxt(path)
        assert d.shape == (201, 2)
        return d[:, 0], d[:, 1]

    def test_the_forty_percent_points_and_the_breakpoint_are_the_published_ones(
        self, data
    ):
        _, _, i40, b = _band_split(*data)
        assert i40 == (17, 23)
        assert b == 22
        assert fsv_comparison(*data).breakpoint == 22

    def test_the_means_agree_with_the_published_values(self, data):
        cmp = fsv_comparison(*data)
        assert abs(cmp.adm.mean - 0.62) <= 0.015
        assert abs(cmp.fdm.mean - 0.39) <= 0.05
        assert abs(cmp.gdm.mean - 0.80) <= 0.04

    def test_the_global_visual_scale_is_five(self, data):
        assert round(visual_scale(fsv_comparison(*data).gdm.mean), 1) == 5.0


class TestTable3:
    def test_the_edges_are_those_of_ieee_1597_1_table_3(self):
        np.testing.assert_array_equal(_EDGES, [0.1, 0.2, 0.4, 0.8, 1.6])

    @pytest.mark.parametrize(
        ("value", "label"),
        [
            (0.05, "Excellent"),
            (0.15, "Very good"),
            (0.3, "Good"),
            (0.6, "Fair"),
            (1.2, "Poor"),
            (2.0, "Very poor"),
            (0.2, "Very good"),
            (0.4, "Good"),
            (0.8, "Fair"),
        ],
    )
    def test_each_range_has_its_label_and_an_edge_goes_to_the_better_one(
        self, value, label
    ):
        m = FSVMeasure(np.array([value]), value, np.zeros(6), 1, 1)
        assert m.mean_category == label


class TestGrids:
    def test_a_descending_x_gives_the_same_scores_reversed(self):
        # Reversing a curve reverses every pointwise value; the residual is FFT
        # round-off
        # (1.5e-14 measured).
        y1, y2 = curves(101)
        x = np.linspace(1.0, 2.0, 101)
        asc = fsv_comparison(y1, y2, x1=x, x2=x)
        desc = fsv_comparison(y1[::-1], y2[::-1], x1=x[::-1], x2=x[::-1])
        assert np.all(np.diff(desc.x) > 0)
        np.testing.assert_array_equal(desc.x, asc.x)
        for ma, md in zip(measures(asc), measures(desc), strict=True):
            np.testing.assert_allclose(md.pointwise, ma.pointwise, atol=1e-13)

    def test_without_x_the_working_grid_is_the_sample_index(self):
        y1, y2 = curves(50)
        np.testing.assert_array_equal(fsv_comparison(y1, y2).x, np.arange(50.0))

    def test_only_the_overlap_is_compared(self):
        # Dyadic grids: the overlap is exact, 100 of 101 points on both sides, 4 %
        # trimmed.
        y1, y2 = curves(101)
        x1 = 0.25 * np.arange(101.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cmp = fsv_comparison(y1, y2, x1=x1, x2=x1 + 0.25)
        np.testing.assert_array_equal(cmp.x, 0.25 * np.arange(1.0, 101.0))

    def test_a_short_overlap_warns(self):
        y1, y2 = curves(201)
        x1 = np.linspace(0.0, 1.0, 201)
        with pytest.warns(UserWarning, match="overlap"):
            fsv_comparison(y1, y2, x1=x1, x2=x1 + 0.5)

    def test_an_overlap_of_exactly_ninety_percent_does_not_warn(self):
        y1, y2 = curves(101)
        x1 = np.arange(0.0, 101.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            cmp = fsv_comparison(y1, y2, x1=x1, x2=x1 + 10.0)
        assert cmp.x[0] == 10.0
        assert cmp.x[-1] == 100.0

    def test_the_other_curve_is_interpolated_onto_the_sparser_grid(self):
        # y2 is a line, so linear interpolation is exact: the result must equal the
        # comparison of y1 with the line sampled directly on the working grid.
        x1 = np.linspace(0.0, 1.0, 101)
        x2 = np.linspace(0.0, 1.0, 301)
        y1, _ = curves(101)

        def line(x):
            return 2.0 + 0.5 * x

        a = fsv_comparison(y1, line(x2), x1=x1, x2=x2)
        b = fsv_comparison(y1, line(x1), x1=x1, x2=x1)
        np.testing.assert_array_equal(a.x, x1)
        np.testing.assert_allclose(a.gdm.pointwise, b.gdm.pointwise, atol=1e-12)

    def test_the_documented_resampling_recipe_makes_a_wavelength_grid_usable(self):
        wl_um = np.linspace(1.45, 1.65, 101)
        f = scipy.constants.c / (wl_um * 1e-6)  # descending, 13 % non-uniform
        y = 1.0 + 0.3 * np.sin(2 * np.pi * 4 * np.linspace(0, 1, 101))
        with pytest.raises(ValueError, match="resampl"):
            fsv_comparison(y, y, x1=f, x2=f)
        f_uni = np.linspace(f.min(), f.max(), f.size)
        y_uni = np.interp(f_uni, f[::-1], y[::-1])
        cmp = fsv_comparison(y_uni, y_uni, x1=f_uni, x2=f_uni)
        assert cmp.gdm.mean == 0.0

    def test_integer_input_gives_the_float_result(self):
        n = np.arange(64)
        yi1 = (100 + 10 * np.round(np.cos(2 * np.pi * 8 * n / 64))).astype(int)
        yi2 = (100 + 5 * np.round(np.cos(2 * np.pi * 6 * n / 64))).astype(int)
        a = fsv_comparison(yi1, yi2)
        b = fsv_comparison(yi1.astype(float), yi2.astype(float))
        np.testing.assert_array_equal(a.gdm.pointwise, b.gdm.pointwise)


class TestErrors:
    @pytest.fixture
    def y(self):
        return curves(101)

    @pytest.mark.parametrize(
        "threshold", [0.0, -0.1, 1.0, 1.5, np.nan, np.inf, True, "0.5", None]
    )
    def test_a_bad_threshold_is_refused(self, y, threshold):
        # A cumulative fraction can never exceed 1, so 1 is refused (IEEE 1597.1 6.5).
        with pytest.raises(ValueError, match=r"threshold.*\(0, 1\)"):
            fsv_comparison(*y, threshold=threshold)

    def test_a_threshold_just_below_one_is_allowed(self, y):
        assert fsv_comparison(*y, threshold=0.999).threshold == 0.999

    @pytest.mark.parametrize(
        "bad",
        [np.ones(101, dtype=bool), np.array(["a"] * 101), np.ones(101, dtype=object)],
        ids=["bool", "str", "object"],
    )
    def test_a_non_numeric_dtype_is_refused(self, y, bad):
        with pytest.raises(ValueError, match=r"y2.*dtype"):
            fsv_comparison(y[0], bad)

    def test_a_non_numeric_x_is_refused(self, y):
        with pytest.raises(ValueError, match=r"x1.*dtype"):
            fsv_comparison(*y, x1=np.ones(101, dtype=bool), x2=np.arange(101.0))

    def test_complex_values_name_the_quantities_to_choose_from(self, y):
        with pytest.raises(ValueError, match=r"y1.*complex.*np\.abs.*np\.unwrap"):
            fsv_comparison(y[0] * (1 + 1j), y[1])

    def test_a_curve_that_is_not_one_dimensional_is_refused(self, y):
        with pytest.raises(ValueError, match=r"y1.*1-D.*\(101, 2\)"):
            fsv_comparison(np.ones((101, 2)), y[1])

    def test_a_non_finite_value_gives_its_count_and_first_index(self, y):
        bad = y[0].copy()
        bad[[7, 9]] = np.nan
        with pytest.raises(ValueError, match=r"y1.*2 non-finite.*index 7"):
            fsv_comparison(bad, y[1])

    def test_an_infinite_value_is_refused(self, y):
        bad = y[1].copy()
        bad[3] = -np.inf
        with pytest.raises(ValueError, match=r"y2.*non-finite"):
            fsv_comparison(y[0], bad)

    def test_a_non_finite_x_is_refused(self, y):
        x = np.arange(101.0)
        x[4] = np.nan
        with pytest.raises(ValueError, match=r"x2.*non-finite"):
            fsv_comparison(*y, x1=np.arange(101.0), x2=x)

    def test_unequal_lengths_without_x_are_refused(self, y):
        with pytest.raises(ValueError, match=r"101.*80.*x1 and x2"):
            fsv_comparison(y[0], y[1][:80])

    @pytest.mark.parametrize("which", ["x1", "x2"])
    def test_exactly_one_x_is_refused(self, y, which):
        with pytest.raises(ValueError, match=r"both x1 and x2"):
            fsv_comparison(*y, **{which: np.arange(101.0)})

    def test_an_x_of_the_wrong_length_is_refused(self, y):
        with pytest.raises(ValueError, match=r"x1.*100.*y1.*101"):
            fsv_comparison(*y, x1=np.arange(100.0), x2=np.arange(101.0))

    def test_a_non_monotonic_x_names_the_first_bad_index(self, y):
        x = np.arange(101.0)
        x[50] = 10.0
        with pytest.raises(ValueError, match=r"x2.*monotonic.*index 50"):
            fsv_comparison(*y, x1=np.arange(101.0), x2=x)

    def test_a_repeated_x_is_refused(self, y):
        x = np.arange(101.0)
        x[30] = x[29]
        with pytest.raises(ValueError, match=r"x1.*monotonic"):
            fsv_comparison(*y, x1=x, x2=np.arange(101.0))

    def test_a_non_uniform_x_is_refused_with_the_measured_spread(self, y):
        x = np.arange(101.0) ** 1.1
        with pytest.raises(ValueError, match=r"x1.*uniform.*limit 1 %.*resampl"):
            fsv_comparison(*y, x1=x, x2=np.arange(101.0))

    def test_a_one_percent_jitter_is_accepted(self, y):
        x = np.arange(101.0)
        x[50] += 0.004
        fsv_comparison(*y, x1=x, x2=np.arange(101.0))

    def test_ranges_that_do_not_meet_name_both_ranges_and_the_units(self, y):
        with pytest.raises(ValueError, match=r"overlap.*units"):
            fsv_comparison(*y, x1=np.arange(101.0), x2=np.arange(101.0) + 500.0)

    def test_ranges_that_meet_in_one_point_are_refused(self):
        y1, y2 = curves(101)
        with pytest.raises(ValueError, match=r"overlap"):
            fsv_comparison(y1, y2, x1=np.arange(101.0), x2=np.arange(101.0) + 100.0)

    def test_twenty_five_points_are_refused_and_twenty_six_are_accepted(self):
        with pytest.raises(ValueError, match=r"25.*at least 26"):
            fsv_comparison(*curves(25))
        fsv_comparison(*curves(26))

    def test_a_trimmed_working_grid_that_is_too_short_names_the_overlap(self):
        y1, y2 = curves(40)
        x = np.arange(40.0)
        with pytest.raises(ValueError, match=r"N = 20.*overlap.*at least 26"):
            fsv_comparison(y1, y2, x1=x, x2=x + 20.0)

    def test_the_earliest_cause_is_reported(self, y):
        # The threshold is checked before the dtype, and the dtype before the lengths.
        with pytest.raises(ValueError, match="threshold"):
            fsv_comparison(y[0] * 1j, y[1][:5], threshold=2.0)
        with pytest.raises(ValueError, match="complex"):
            fsv_comparison(y[0] * 1j, y[1][:5])


class TestResultObjects:
    def test_results_cannot_be_changed(self):
        cmp = fsv_comparison(*curves())
        for target, field in ((cmp, "adm"), (cmp.adm, "mean")):
            with pytest.raises(dataclasses.FrozenInstanceError):
                setattr(target, field, None)
        for array in (cmp.x, cmp.adm.pointwise, cmp.gdm.histogram):
            with pytest.raises(ValueError, match="read-only"):
                array[0] = 1.0

    def test_the_repr_is_one_short_line(self):
        cmp = fsv_comparison(*curves())
        text = repr(cmp)
        assert text.startswith("FSVComparison(N=201, ")
        assert "GDM" in text
        assert "grade" in text
        assert "\n" not in text
        assert len(text) < 400
        assert repr(cmp.adm).startswith("FSVMeasure(mean=")

    def test_the_summary_gdm_is_the_mean_of_the_pointwise_gdm(self):
        cmp = fsv_comparison(*curves())
        assert cmp.gdm.mean == cmp.gdm.pointwise.mean()
        assert cmp.gdm.mean != pytest.approx(
            np.hypot(cmp.adm.mean, cmp.fdm.mean), rel=1e-9
        )

    def test_the_histograms_sum_to_one_and_grades_are_in_range(self):
        cmp = fsv_comparison(*curves())
        for m in measures(cmp):
            assert m.histogram.sum() == pytest.approx(1.0, abs=1e-14)
            assert 1 <= m.grade <= 6
            assert 1 <= m.spread <= 6
            assert m.mean_category in CONFIDENCE_CATEGORIES


class TestValueEquality:
    def test_two_independent_computations_are_equal(self):
        a, b = fsv_comparison(*curves()), fsv_comparison(*curves())
        assert a is not b
        assert a == b
        assert a.gdm == b.gdm

    def test_any_field_difference_breaks_equality(self):
        cmp = fsv_comparison(*curves())
        bumped = cmp.adm.pointwise.copy()
        bumped[3] += 1e-15
        for changed in (
            dataclasses.replace(cmp, threshold=cmp.threshold + 0.01),
            dataclasses.replace(cmp, breakpoint=cmp.breakpoint + 1),
            dataclasses.replace(
                cmp, adm=dataclasses.replace(cmp.adm, pointwise=bumped)
            ),
            dataclasses.replace(cmp, x=cmp.x + 1.0),
        ):
            assert changed != cmp

    def test_arrays_of_different_shape_are_unequal(self):
        m = fsv_comparison(*curves()).adm
        n = m.pointwise.size
        flat = dataclasses.replace(m, pointwise=np.zeros(n))
        shaped = dataclasses.replace(m, pointwise=np.zeros((1, n)))
        assert flat != shaped

    def test_results_are_not_hashable(self):
        cmp = fsv_comparison(*curves())
        for obj in (cmp, cmp.adm):
            with pytest.raises(TypeError):
                hash(obj)

    def test_other_types_compare_unequal_without_error(self):
        cmp = fsv_comparison(*curves())
        assert (cmp == "cmp") is False
        assert cmp != "cmp"
        assert cmp.gdm != cmp.adm

    def test_signed_zero_equals_zero(self):
        m = fsv_comparison(*curves()).adm
        n = m.pointwise.size
        pos = dataclasses.replace(m, pointwise=np.zeros(n))
        neg = dataclasses.replace(m, pointwise=-np.zeros(n))
        assert pos == neg

    def test_docstrings_state_the_equality_rule(self):
        for cls in (FSVMeasure, FSVComparison):
            assert (
                "arrays exactly (NaN equals NaN); they are not hashable."
                in " ".join((inspect.getdoc(cls) or "").split())
            )


class TestModule:
    def test_the_docstring_examples_run(self):
        assert doctest.testmod(fsv_module).failed == 0

    def test_the_module_imports_only_numpy_and_the_standard_library(self):
        tree = ast.parse(Path(fsv_module.__file__).read_text())
        roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                roots.add(node.module.split(".")[0])
        assert roots <= {
            "__future__",
            "collections",
            "dataclasses",
            "typing",
            "warnings",
            "numpy",
        }
