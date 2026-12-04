"""Tests for gsim.common.convergence.

Reference sequence: v_k(x) = 1 + 0.2 * h_k**2 * (1 + x), h = 1, 1/2, 1/4, 1/8,
x on 7 points in [0, 1]. The known limit as h -> 0 is v = 1, so the error of
level k at x = 1 is 0.4 * h_k**2, an independent hand-computed reference.

Tolerances: the expected values are sums of a few binary-friendly floats, so
rtol 1e-12 (a few ulp of round-off) is far above the arithmetic error and far
below any real defect.
"""

from __future__ import annotations

import ast
import dataclasses
import doctest
import inspect
from pathlib import Path

import numpy as np
import pytest

import gsim.common.convergence as convergence_module
from gsim.common.convergence import ConvergenceStudy, convergence_study

H = np.array([1.0, 0.5, 0.25, 0.125])
X = np.linspace(0.0, 1.0, 7)
RTOL = 1e-12


def sequence() -> np.ndarray:
    return 1.0 + 0.2 * H[:, None] ** 2 * (1.0 + X[None, :])


def study(**kw):
    kw.setdefault("tol", 0.1)
    return convergence_study(H, sequence(), **kw)


class TestSecondOrderSequence:
    def test_step_changes(self):
        np.testing.assert_allclose(
            study().step_change, [0.3, 0.075, 0.01875], rtol=RTOL
        )

    def test_contraction_and_remaining_change_estimate(self):
        s = study()
        assert s.contraction == pytest.approx(0.25, rel=RTOL)
        # true error of the finest level at x = 1 against the h -> 0 limit
        assert s.remaining_change_estimate == pytest.approx(0.00625, rel=1e-10)

    def test_change_from_finest(self):
        np.testing.assert_allclose(
            study().change_from_finest,
            [0.39375, 0.09375, 0.01875, 0.0],
            rtol=RTOL,
            atol=0,
        )
        assert study().change_from_finest[-1] == 0.0


class TestVerdict:
    @pytest.mark.parametrize(
        ("tol", "level", "uncertainty"),
        [(0.1, 1, 0.09375), (0.02, 2, 0.01875), (0.01, None, 0.01875)],
    )
    def test_follows_the_declared_tolerance(self, tol, level, uncertainty):
        s = study(tol=tol)
        assert s.converged_level == level
        assert s.converged == (level is not None)
        assert s.converged == (s.step_change[-1] <= tol)
        assert s.uncertainty == pytest.approx(uncertainty, rel=RTOL)

    def test_a_change_equal_to_tol_passes(self):
        last = study().step_change[-1]
        s = study(tol=last)
        assert s.converged
        assert s.converged_level == 2

    def test_relative_mode_gives_the_absolute_verdict(self):
        scale = 1.00625  # max |v_finest| = 1 + 0.4/64
        a = study(tol=0.02)
        r = study(tol=0.02 / scale, change="relative")
        assert r.converged_level == a.converged_level
        np.testing.assert_allclose(r.step_change, a.step_change / scale, rtol=RTOL)
        np.testing.assert_allclose(
            r.pointwise_step_change,
            a.pointwise_step_change / scale,
            rtol=RTOL,
        )


class TestInputs:
    def test_complex_values_use_the_modulus(self):
        v = np.array([1.0, 1.0 + 0.1j, 1.0 + 0.11j])
        r = np.array([3.0, 2.0, 1.0])
        s = convergence_study(r, v, tol=0.2)
        np.testing.assert_allclose(s.step_change, [0.1, 0.01], atol=1e-15)
        for w in (np.conj(v), v * np.exp(0.7j)):
            t = convergence_study(r, w, tol=0.2)
            np.testing.assert_allclose(t.step_change, s.step_change, atol=1e-15)
            np.testing.assert_allclose(
                t.change_from_finest, s.change_from_finest, atol=1e-15
            )

    @pytest.mark.parametrize("bad", [1e6, np.nan])
    def test_the_valid_mask_excludes_per_pair(self, bad):
        clean = study()
        v = sequence()
        valid = np.ones(v.shape, dtype=bool)
        # sample 0 (x = 0) never carries the maximum change
        v[1, 0] = bad
        valid[1, 0] = False
        s = convergence_study(H, v, tol=0.1, valid=valid)
        np.testing.assert_allclose(s.step_change, clean.step_change, rtol=RTOL)
        np.testing.assert_allclose(
            s.change_from_finest, clean.change_from_finest, rtol=RTOL, atol=0
        )
        assert np.isnan(s.pointwise_step_change[0, 0])
        assert np.isnan(s.pointwise_step_change[1, 0])
        assert not np.isnan(s.pointwise_step_change[2, 0])

    def test_refinement_direction_is_free_and_kept_as_given(self):
        v = sequence()[:3]
        d = convergence_study([60.0, 40.0, 27.0], v, tol=0.1)
        a = convergence_study([20.0, 30.0, 45.0], v, tol=0.1)
        np.testing.assert_array_equal(d.step_change, a.step_change)
        assert d.converged_level == a.converged_level
        np.testing.assert_array_equal(d.refinement, [60.0, 40.0, 27.0])
        np.testing.assert_array_equal(a.refinement, [20.0, 30.0, 45.0])

    def test_trailing_shapes(self):
        base = sequence()
        ref = study().step_change
        # x = 1 carries the largest change, so the scalar series matches too
        for v in (
            1.0 + 0.4 * H**2,
            base,
            np.broadcast_to(base[:, :, None, None], (4, 7, 2, 2)),
        ):
            s = convergence_study(H, v, tol=0.1)
            np.testing.assert_allclose(s.step_change, ref, rtol=RTOL)
            assert s.pointwise_step_change.shape == (3, *v.shape[1:])

    def test_integer_values_are_accepted(self):
        s = convergence_study([1, 2, 3], [0, 4, 5], tol=2)
        np.testing.assert_array_equal(s.step_change, [4.0, 1.0])

    def test_unsigned_integers_do_not_wrap(self):
        # uint8 0 - 255 wraps to 1 if subtracted in the input dtype
        s = convergence_study([1, 2, 3], np.array([0, 0, 255], dtype=np.uint8), tol=2)
        np.testing.assert_array_equal(s.step_change, [0.0, 255.0])
        assert not s.converged
        assert s.uncertainty == 255.0

    def test_large_signed_integers_do_not_overflow(self):
        big = 2**62
        v = np.array([-big, big, big], dtype=np.int64)
        s = convergence_study([1, 2, 3], v, tol=1.0)
        np.testing.assert_array_equal(s.step_change, [2.0**63, 0.0])
        np.testing.assert_array_equal(s.change_from_finest, [2.0**63, 0.0, 0.0])
        assert s.converged_level == 1
        assert s.uncertainty == 0.0
        assert (s.change_from_finest >= 0).all()

    @pytest.mark.parametrize("dtype", [np.float16, np.float32, np.complex64])
    def test_narrow_floats_are_widened(self, dtype):
        v = np.array([1.0, 1.5, 1.75], dtype=dtype)
        s = convergence_study([1, 2, 3], v, tol=0.3)
        assert s.step_change.dtype == np.float64
        np.testing.assert_array_equal(s.step_change, [0.5, 0.25])

    def test_a_steady_drift_counts_as_converged_without_contracting(self):
        # Documented: converged does not imply a shrinking change.
        s = convergence_study([1, 2, 3, 4], [0.0, 0.009, 0.018, 0.027], tol=0.01)
        assert s.converged
        assert s.contraction == pytest.approx(1.0, rel=1e-12)
        assert s.remaining_change_estimate is None

    def test_drift_with_contraction_rounded_below_one_has_no_estimate(self):
        # Equal steps of 0.1 give r = 1 - 2e-16; r / (1 - r) would be ~4e15.
        s = convergence_study([1, 2, 3, 4], [0.0, 0.1, 0.2, 0.3], tol=0.2)
        assert 0.0 < 1.0 - s.contraction < 1e-15
        assert s.remaining_change_estimate is None

    @pytest.mark.parametrize(("gap", "has_estimate"), [(1e-7, False), (1e-5, True)])
    def test_estimate_cutoff_near_one(self, gap, has_estimate):
        s = convergence_study([1, 2, 3], [0.0, 1.0, 2.0 - gap], tol=2.0)
        estimate = s.remaining_change_estimate
        assert (estimate is not None) == has_estimate
        if has_estimate:
            r = s.contraction
            assert estimate == pytest.approx((1.0 - gap) * r / (1.0 - r))


class TestDegenerateRatios:
    def test_constant_values(self):
        s = convergence_study([1.0, 2.0, 3.0], [2.0, 2.0, 2.0], tol=0.1)
        assert np.isnan(s.contraction)
        assert s.remaining_change_estimate is None
        assert s.converged

    def test_nonzero_step_after_a_zero_step(self):
        s = convergence_study([1.0, 2.0, 3.0], [0.0, 0.0, 1.0], tol=0.1)
        assert s.contraction == np.inf
        assert s.remaining_change_estimate is None

    def test_growing_changes(self):
        s = convergence_study([1.0, 2.0, 3.0], [0.0, 1.0, 3.0], tol=0.1)
        assert s.contraction == 2.0
        assert s.remaining_change_estimate is None
        assert not s.converged
        assert s.uncertainty == 2.0


class TestErrors:
    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            (dict(refinement=[[1.0, 2.0, 3.0]]), "1-D"),
            (dict(refinement=[1.0, np.nan, 3.0]), "finite"),
            (dict(refinement=[1.0, 3.0, 2.0]), "monotonic"),
            (dict(refinement=[1.0, 1.0, 2.0]), "monotonic"),
            (dict(refinement=[1.0, 2.0], values=[1.0, 2.0]), "three"),
            (dict(values=[1.0, 2.0]), "levels"),
            (dict(values=[True, False, True]), "numeric"),
            (dict(values=["a", "b", "c"]), "numeric"),
            (dict(valid=[True, True]), "valid"),
            (dict(values=[1.0, np.nan, 2.0]), "valid="),
            (dict(values=[1.0, np.inf, 2.0]), "valid="),
            (dict(tol=0.0), "tol"),
            (dict(tol=-1.0), "tol"),
            (dict(tol=np.inf), "tol"),
            (dict(tol=np.nan), "tol.*nan"),
            (dict(tol=None), "tol.*None"),
            (dict(tol="0.1"), "tol.*0.1"),
            (dict(tol=True), "tol.*True"),
            (dict(tol=0.0), "tol.*0.0"),
            (dict(tol=-1.0), "tol.*-1.0"),
            (dict(tol=np.inf), "tol.*inf"),
            (dict(change="rms"), "change"),
        ],
    )
    def test_invalid_input_raises(self, kwargs, match):
        args = dict(refinement=[1.0, 2.0, 3.0], values=[1.0, 2.0, 2.5], tol=0.1)
        args.update(kwargs)
        with pytest.raises(ValueError, match=match):
            convergence_study(**args)

    def test_no_common_valid_sample_for_a_step(self):
        v = np.ones((3, 2))
        valid = np.array([[True, False], [False, True], [True, True]])
        with pytest.raises(ValueError, match="no sample valid at both"):
            convergence_study([1.0, 2.0, 3.0], v, tol=0.1, valid=valid)

    def test_no_common_valid_sample_against_the_finest(self):
        v = np.ones((3, 2))
        valid = np.array([[True, False], [True, True], [False, True]])
        # steps (0,1) and (1,2) overlap, but level 0 and the finest do not
        with pytest.raises(ValueError, match="no sample valid at both"):
            convergence_study([1.0, 2.0, 3.0], v, tol=0.1, valid=valid)

    def test_numpy_scalar_tol_is_accepted(self):
        for tol in (np.float32(0.5), np.float64(0.5), np.int64(1)):
            assert study(tol=tol).tol == float(tol)

    def test_relative_with_an_all_invalid_finest_level_reports_no_common_sample(self):
        v = np.ones((3, 2))
        valid = np.array([[True, True], [True, True], [False, False]])
        with pytest.raises(ValueError, match="no sample valid at both"):
            convergence_study(
                [1.0, 2.0, 3.0], v, tol=0.1, change="relative", valid=valid
            )

    def test_relative_with_an_all_zero_finest_level(self):
        with pytest.raises(ValueError, match="absolute"):
            convergence_study(
                [1.0, 2.0, 3.0], [1.0, 0.5, 0.0], tol=0.1, change="relative"
            )


class TestResultObject:
    def test_is_frozen_read_only_and_short(self):
        s = study()
        with pytest.raises(dataclasses.FrozenInstanceError):
            s.tol = 1.0  # type: ignore[misc]
        for arr in (
            s.refinement,
            s.step_change,
            s.change_from_finest,
            s.pointwise_step_change,
        ):
            assert not arr.flags.writeable
        text = repr(s)
        assert "converged_level" in text
        assert len(text) < 400
        assert "\n" not in text
        assert isinstance(s, ConvergenceStudy)


class TestValueEquality:
    @staticmethod
    def masked():
        valid = np.ones(sequence().shape, dtype=bool)
        valid[0, 2] = False
        return study(valid=valid)

    def test_two_independent_computations_are_equal(self):
        a, b = study(), study()
        assert a is not b
        assert a == b
        m1, m2 = self.masked(), self.masked()
        assert np.isnan(m1.pointwise_step_change).any()
        assert m1 is not m2
        assert m1 == m2

    def test_any_field_difference_breaks_equality(self):
        s = study()
        bumped = s.step_change.copy()
        bumped[0] += 1e-15
        for changed in (
            dataclasses.replace(s, tol=s.tol * 2),
            dataclasses.replace(s, change="relative"),
            dataclasses.replace(s, converged_level=None),
            dataclasses.replace(s, step_change=bumped),
            dataclasses.replace(s, refinement=s.refinement + 1.0),
        ):
            assert changed != s

    def test_arrays_of_different_shape_are_unequal(self):
        s = study()
        a = dataclasses.replace(s, pointwise_step_change=np.zeros((3, 7)))
        b = dataclasses.replace(s, pointwise_step_change=np.zeros((3, 1, 7)))
        assert a != b

    def test_results_are_not_hashable(self):
        with pytest.raises(TypeError):
            hash(study())

    def test_other_types_compare_unequal_without_error(self):
        s = study()
        assert (s == "study") is False
        assert s != 3

    def test_signed_zero_equals_zero(self):
        s = study()
        a = dataclasses.replace(s, pointwise_step_change=np.zeros((3, 7)))
        b = dataclasses.replace(s, pointwise_step_change=-np.zeros((3, 7)))
        assert a == b

    def test_docstring_states_the_equality_rule(self):
        assert "arrays exactly (NaN equals NaN); they are not hashable." in " ".join(
            (inspect.getdoc(ConvergenceStudy) or "").split()
        )


class TestModule:
    def test_docstring_examples_run(self):
        assert doctest.testmod(convergence_module).failed == 0

    def test_imports_only_numpy_and_stdlib(self):
        tree = ast.parse(Path(convergence_module.__file__).read_text())
        mods = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                mods |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                mods.add((node.module or "").split(".")[0])
        assert mods <= {
            "__future__",
            "dataclasses",
            "typing",
            "math",
            "numbers",
            "numpy",
        }
