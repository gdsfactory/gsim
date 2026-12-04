"""Tests for the reference digest of ``gsim.common.validation_record``."""

from __future__ import annotations

import hashlib
import math
import struct

import numpy as np
import pytest

from gsim.common.validation_record import (
    VALIDATION_RECORD_FORMAT,
    VALIDATION_RECORD_VERSION,
    reference_digest,
)

Y = [1.0, -0.0, 2.5]
X = [0.0, 0.5, 1.0]


def _expected(y, x=None) -> str:
    """Independent reimplementation: struct + hashlib only, no numpy."""
    h = hashlib.sha256(b"gsim-reference-v1\0")
    for name, values in (("x", x), ("y", y)):
        if values is None:
            continue
        values = [float(v) for v in values]
        h.update(name.encode() + b"\0" + str(len(values)).encode() + b"\0")
        for v in values:
            h.update(struct.pack("<d", v + 0.0))
    return h.hexdigest()


def test_constants():
    assert VALIDATION_RECORD_FORMAT == "gsim-validation-record"
    assert VALIDATION_RECORD_VERSION == 1


def test_pinned_digests():
    assert reference_digest(Y) == (
        "ca5a3a978905d40788658b3d105cc7cfadfe28f648e8dff96733d30079b90675"
    )
    assert reference_digest(Y, x=X) == (
        "b676e7c39d3ea35bcecebba383a11649a3de5c405fcd5b26996a95df7a7420e2"
    )
    assert reference_digest(Y[::-1]) == (
        "6f88ebfe8546ed1d7d1da3f12c8d9422c7b44d819145e37661291390432921cc"
    )


@pytest.mark.parametrize("with_x", [False, True])
def test_matches_reimplementation(with_x):
    y = [1e3 * math.sin(0.37 * i + 1.0) for i in range(40)]
    x = [1e3 * math.cos(0.91 * i) for i in range(40)] if with_x else None
    assert reference_digest(y, x=x) == _expected(y, x)


def test_canonicalisation():
    base = reference_digest(Y)
    assert reference_digest([1.0, 0.0, 2.5]) == base
    assert reference_digest([1, 0, 2.5]) == base
    assert reference_digest(np.array(Y)) == base
    y32 = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    assert reference_digest(y32) == reference_digest(y32.astype(np.float64))
    assert reference_digest(Y, x=[-0.0, 0.5, 1.0]) == reference_digest(Y, x=X)


def test_distinguishes_inputs():
    assert reference_digest(Y, x=X) != reference_digest(Y)
    assert reference_digest(Y[::-1]) != reference_digest(Y)
    assert reference_digest(X, x=Y) != reference_digest(Y, x=X)


def test_descending_x_accepted_and_hashed_as_given():
    d = reference_digest(Y, x=[1.0, 0.5, 0.0])
    assert d == _expected(Y, [1.0, 0.5, 0.0])
    assert d != reference_digest(Y, x=X)


def test_failures():
    with pytest.raises(ValueError, match="1-D"):
        reference_digest([[1.0, 2.0], [3.0, 4.0]])
    with pytest.raises(ValueError, match="non-empty"):
        reference_digest([])
    with pytest.raises(ValueError, match=r"np\.abs"):
        reference_digest([1 + 1j, 2.0])
    with pytest.raises(ValueError, match=r"2 non-finite.*index 1"):
        reference_digest([1.0, np.nan, np.inf])
    with pytest.raises(ValueError, match=r"1 non-finite.*index 0"):
        reference_digest([1.0, 2.0], x=[np.inf, 1.0])
    with pytest.raises(ValueError, match="real numbers"):
        reference_digest(["a", "b"])
    with pytest.raises(ValueError, match=r"x has 2 samples but y has 3"):
        reference_digest(Y, x=[0.0, 1.0])


# --- record types ---------------------------------------------------------------------

import ast  # noqa: E402
import importlib.metadata  # noqa: E402
import pathlib  # noqa: E402
import warnings  # noqa: E402

import gsim.common  # noqa: E402
import gsim.common.validation_record as vr  # noqa: E402
from gsim.common.convergence import convergence_study  # noqa: E402
from gsim.common.fsv import fsv_comparison  # noqa: E402
from gsim.common.validation_record import (  # noqa: E402
    AcceptanceCriterion,
    AssertedCriterion,
    Comparison,
    ConvergenceCriterion,
    ConvergenceEntry,
    FSVCriterion,
    OutputQuantity,
    RangeAxis,
    Reference,
    SolverInfo,
    ValidationRecord,
)

N = 64
XGRID = np.linspace(1.5, 1.6, N)
DIGEST = "ab" * 32


def _cmp(a: float, b: float, **kw):
    """FSV of the constant curves a and b on the standard grid."""
    return fsv_comparison(a * np.ones(N), b * np.ones(N), x1=XGRID, x2=XGRID, **kw)


def _study(tol: float = 0.1, change: str = "absolute"):
    """Second-order v_k = 1 + 0.2 h_k^2 (1 + x); sample 0 invalid at level 1."""
    h = np.array([1.0, 0.5, 0.25, 0.125])
    x = np.linspace(0.0, 1.0, 7)
    values = 1.0 + 0.2 * h[:, None] ** 2 * (1.0 + x)[None, :]
    valid = np.ones_like(values, dtype=bool)
    valid[1, 0] = False
    return convergence_study(h, values, tol=tol, change=change, valid=valid)


def make_record(**overrides):
    """Record with constant-curve FSV, a second-order study, one criterion per kind."""
    fields = {
        "name": "\u03ba of the coupler",
        "intended_use": "Cross-coupling \u03ba at 1.5 to 1.6 µm, to choose the gap.",
        "quantities": [
            OutputQuantity(
                name="t", unit="1", definition="\u03ba = P_cross/(P_cross+P_through)"
            )
        ],
        "criteria": [
            FSVCriterion(quantity="t", measure="gdm", statistic="grade", limit=4),
            ConvergenceCriterion(quantity="t", condition="converged"),
            AssertedCriterion(
                quantity="t",
                category="uncertainty",
                statement="Intervals overlap",
                met=True,
            ),
        ],
        "validated_range": [RangeAxis(name="wavelength", unit="um", low=1.5, high=1.6)],
        "references": [
            Reference(label="meas", kind="measurement", source="bench run 3"),
            Reference(label="exact", kind="analytic", source="closed form"),
        ],
        "comparisons": [
            Comparison(
                quantity="t", reference="meas", axis="wavelength", fsv=_cmp(2, 1)
            ),
            Comparison(
                quantity="t", reference="exact", axis="wavelength", fsv=_cmp(1, 1)
            ),
        ],
        "convergence": [
            ConvergenceEntry(quantity="t", parameter="resolution", study=_study())
        ],
        "solver": SolverInfo(name="Meep"),
    }
    fields.update(overrides)
    return ValidationRecord(**fields)


def test_fixture_matches_analytic_values():
    # Closed forms measured on the constant curves, see the FSV tests.
    assert _cmp(2, 1).gdm.grade == 4
    assert _cmp(2, 1).gdm.mean_category == "Fair"
    assert _cmp(1, 1).gdm.grade == 1
    study = _study()
    assert study.converged_level == 1
    assert study.uncertainty == pytest.approx(0.09375, rel=1e-12)


def test_record_builds_and_normalises_containers():
    r = make_record()
    assert isinstance(r.quantities, tuple)
    assert isinstance(r.criteria, tuple)
    assert r.assumptions == ()
    assert r.not_validated is None


def test_settings_read_only_and_typed():
    s = SolverInfo(name="x", settings={"n": 1, "dx": 1.0, "pml": True, "mode": "te"})
    with pytest.raises(TypeError):
        s.settings["n"] = 2  # ty: ignore[invalid-assignment]
    assert type(s.settings["n"]) is int
    assert type(s.settings["dx"]) is float
    assert type(s.settings["pml"]) is bool
    src = {"n": 1}
    s2 = SolverInfo(name="x", settings=src)
    src["n"] = 5
    assert s2.settings["n"] == 1
    s3 = SolverInfo(name="x", settings={"n": np.int64(3), "f": np.float32(0.5)})
    assert type(s3.settings["n"]) is int
    assert type(s3.settings["f"]) is float


def test_settings_refuse_non_finite_and_other_types():
    with pytest.raises(ValueError, match=r"settings\['dx'\]"):
        SolverInfo(name="x", settings={"dx": float("nan")})
    with pytest.raises(ValueError, match=r"settings\['dx'\]"):
        SolverInfo(name="x", settings={"dx": [1]})


def test_default_gsim_version_is_the_installed_one():
    assert SolverInfo(name="x").gsim_version == importlib.metadata.version("gsim")
    assert SolverInfo(name="x", gsim_version="0.0.1").gsim_version == "0.0.1"


@pytest.mark.parametrize(
    "build",
    [
        lambda d: Reference(label="a", kind="measurement", source="s", digest=d),
        lambda d: SolverInfo(name="x", input_digest=d),
    ],
)
def test_digest_format(build):
    assert build(DIGEST).__dict__  # accepted
    for bad in ("AB" * 32, "ab" * 31 + "a", "sha256:" + DIGEST, DIGEST + "0"):
        with pytest.raises(ValueError, match="digest"):
            build(bad)


def test_field_checks():
    with pytest.raises(ValueError, match="name"):
        OutputQuantity(name="", unit="1")
    with pytest.raises(ValueError, match="unit"):
        OutputQuantity(name="t", unit=" ")
    with pytest.raises(ValueError, match="low"):
        RangeAxis(name="w", unit="um", low=2.0, high=1.0)
    with pytest.raises(ValueError, match="low"):
        RangeAxis(name="w", unit="um", low=True, high=1.0)
    with pytest.raises(ValueError, match="high"):
        RangeAxis(name="w", unit="um", low=0.0, high=float("inf"))
    with pytest.raises(ValueError, match="source"):
        Reference(label="a", kind="measurement", source="")
    with pytest.raises(ValueError, match="kind"):
        Reference(label="a", kind="oracle", source="s")
    with pytest.raises(ValueError, match="statement"):
        AssertedCriterion(category="validation", statement="")
    with pytest.raises(ValueError, match="category"):
        AssertedCriterion(category="credibility", statement="s")
    with pytest.raises(ValueError, match="met"):
        AssertedCriterion(category="validation", statement="s", met=1)


def test_required_collections_not_empty():
    for field in (
        "quantities",
        "criteria",
        "validated_range",
        "references",
        "comparisons",
    ):
        with pytest.raises(ValueError, match=field):
            make_record(**{field: []})
    with pytest.raises(ValueError, match="intended_use"):
        make_record(intended_use="")
    with pytest.raises(ValueError, match="name"):
        make_record(name="")
    with pytest.raises(ValueError, match="assumptions"):
        make_record(assumptions="2D")


def test_criterion_field_checks():
    for limit in (0, 7):
        with pytest.raises(ValueError, match="limit"):
            FSVCriterion(quantity="t", measure="gdm", statistic="grade", limit=limit)
    with pytest.raises(ValueError, match="limit"):
        FSVCriterion(quantity="t", measure="gdm", statistic="grade", limit=2.0)
    with pytest.raises(ValueError, match="limit"):
        FSVCriterion(quantity="t", measure="gdm", statistic="grade", limit=True)
    with pytest.raises(ValueError, match="limit"):
        FSVCriterion(quantity="t", measure="gdm", statistic="grade", limit="Fair")
    with pytest.raises(ValueError, match="limit"):
        FSVCriterion(quantity="t", measure="gdm", statistic="mean_category", limit=2)
    with pytest.raises(ValueError, match="limit"):
        FSVCriterion(
            quantity="t", measure="gdm", statistic="mean_category", limit="Awful"
        )
    with pytest.raises(ValueError, match="measure"):
        FSVCriterion(quantity="t", measure="xdm", statistic="grade", limit=2)
    with pytest.raises(ValueError, match="statistic"):
        FSVCriterion(quantity="t", measure="gdm", statistic="mean", limit=2)
    c = FSVCriterion(quantity="t", measure="gdm", statistic="grade", limit=np.int64(3))
    assert type(c.limit) is int
    with pytest.raises(ValueError, match="bound"):
        ConvergenceCriterion(quantity="t", condition="uncertainty", change="absolute")
    with pytest.raises(ValueError, match="change"):
        ConvergenceCriterion(quantity="t", condition="uncertainty", bound=0.1)
    for bound in (float("nan"), float("inf"), 0.0, -1.0, True):
        with pytest.raises(ValueError, match="bound"):
            ConvergenceCriterion(
                quantity="t", condition="uncertainty", bound=bound, change="absolute"
            )
    with pytest.raises(ValueError, match="bound"):
        ConvergenceCriterion(quantity="t", condition="converged", bound=0.1)
    with pytest.raises(ValueError, match="change"):
        ConvergenceCriterion(quantity="t", condition="converged", change="absolute")
    with pytest.raises(ValueError, match="condition"):
        ConvergenceCriterion(quantity="t", condition="stable")


def test_range_axis_points():
    a = RangeAxis(
        name="gap", unit="nm", low=np.float64(100), high=300, points=[100, 200]
    )
    assert a.points == (100.0, 200.0)
    assert all(type(p) is float for p in a.points)
    assert type(a.low) is float
    for bad in ([], [50.0], [100.0, 100.0], [float("nan")]):
        with pytest.raises(ValueError, match="points"):
            RangeAxis(name="gap", unit="nm", low=100, high=300, points=bad)


def test_duplicates_refused():
    q = OutputQuantity(name="t", unit="1")
    with pytest.raises(ValueError, match=r"duplicate.*'t'"):
        make_record(quantities=[q, q])
    ref = Reference(label="meas", kind="measurement", source="s")
    with pytest.raises(ValueError, match=r"duplicate.*'meas'"):
        make_record(references=[ref, ref])
    base = make_record()
    c0 = base.comparisons[0]
    with pytest.raises(ValueError, match=r"duplicate.*'t'.*'meas'"):
        make_record(comparisons=[c0, c0, base.comparisons[1]])
    e0 = base.convergence[0]
    with pytest.raises(ValueError, match=r"duplicate.*'t'.*'resolution'"):
        make_record(convergence=[e0, e0])
    ax = RangeAxis(name="wavelength", unit="um", low=1.5, high=1.6)
    with pytest.raises(ValueError, match=r"duplicate.*'wavelength'"):
        make_record(validated_range=[ax, ax])


def test_unknown_cross_references_refused():
    base = make_record()
    bad_q = FSVCriterion(quantity="zz", measure="gdm", statistic="grade", limit=2)
    with pytest.raises(ValueError, match=r"'zz'.*known.*'t'"):
        make_record(criteria=[bad_q])
    with pytest.raises(ValueError, match=r"'zz'.*known.*'t'"):
        make_record(
            criteria=[
                AssertedCriterion(quantity="zz", category="validation", statement="s")
            ]
        )
    bad_ref = FSVCriterion(
        quantity="t", reference="zz", measure="gdm", statistic="grade", limit=2
    )
    with pytest.raises(ValueError, match=r"'zz'.*known.*'meas'.*'exact'"):
        make_record(criteria=[bad_ref])
    fsv = base.comparisons[0].fsv
    with pytest.raises(ValueError, match=r"'zz'.*known.*'t'"):
        make_record(comparisons=[Comparison(quantity="zz", reference="meas", fsv=fsv)])
    with pytest.raises(ValueError, match=r"'zz'.*known.*'meas'"):
        make_record(comparisons=[Comparison(quantity="t", reference="zz", fsv=fsv)])
    with pytest.raises(ValueError, match=r"'zz'.*known.*'wavelength'"):
        make_record(
            comparisons=[Comparison(quantity="t", reference="meas", axis="zz", fsv=fsv)]
        )
    with pytest.raises(ValueError, match=r"'zz'.*known.*'t'"):
        make_record(
            convergence=[ConvergenceEntry(quantity="zz", parameter="p", study=_study())]
        )


def test_change_mode_mismatch_refused():
    crit = ConvergenceCriterion(
        quantity="t", condition="uncertainty", bound=0.1, change="relative"
    )
    with pytest.raises(ValueError, match=r"relative.*absolute"):
        make_record(criteria=[crit])
    # No matching study (other parameter): no mismatch to report.
    ok = ConvergenceCriterion(
        quantity="t",
        parameter="decay_by",
        condition="uncertainty",
        bound=0.1,
        change="relative",
    )
    make_record(criteria=[ok])


def _record_with_x(x):
    fsv = fsv_comparison(np.ones(N), np.ones(N), x1=x, x2=x)
    return make_record(
        comparisons=[
            Comparison(quantity="t", reference="meas", axis="wavelength", fsv=fsv)
        ],
        references=[Reference(label="meas", kind="measurement", source="s")],
        criteria=[
            FSVCriterion(quantity="t", measure="gdm", statistic="grade", limit=4)
        ],
    )


def test_range_axis_equality_within_half_step():
    step = 0.1 / 63
    _record_with_x(XGRID)  # exact

    def grid(d_lo, d_hi):
        # Uniform grid whose ends are moved by d_lo and d_hi steps.
        return np.linspace(1.5 + d_lo * step, 1.6 + d_hi * step, N)

    for d_lo, d_hi in ((0.49, 0.0), (-0.49, 0.0), (0.0, 0.49), (0.0, -0.49)):
        _record_with_x(grid(d_lo, d_hi))
    for d_lo, d_hi in ((0.51, 0.0), (-0.51, 0.0)):
        with pytest.raises(ValueError, match=r"1\.5.*1\.6.*slice"):
            _record_with_x(grid(d_lo, d_hi))
    for d_lo, d_hi in ((0.0, 0.51), (0.0, -0.51)):
        with pytest.raises(ValueError, match="slice"):
            _record_with_x(grid(d_lo, d_hi))


def test_range_axis_wider_than_compared_refused():
    wide = RangeAxis(name="wavelength", unit="um", low=1.4, high=1.6)
    with pytest.raises(ValueError, match=r"1\.4.*1\.6.*slice"):
        make_record(validated_range=[wide])


def test_range_axis_with_points_refused():
    pts = RangeAxis(
        name="wavelength", unit="um", low=1.5, high=1.6, points=[1.5, 1.55, 1.6]
    )
    with pytest.raises(ValueError, match="points"):
        make_record(validated_range=[pts])


def test_comparison_without_axis_skips_the_check():
    base = make_record()
    wide = RangeAxis(name="wavelength", unit="um", low=1.0, high=2.0)
    c = Comparison(quantity="t", reference="meas", fsv=base.comparisons[0].fsv)
    make_record(validated_range=[wide], comparisons=[c])


def test_comparison_needs_fsv_comparison():
    with pytest.raises(ValueError, match="fsv"):
        Comparison(quantity="t", reference="meas", fsv="nope")
    with pytest.raises(ValueError, match="study"):
        ConvergenceEntry(quantity="t", parameter="p", study=1)


def test_union_works_with_isinstance():
    for c in (
        FSVCriterion(quantity="t", measure="gdm", statistic="grade", limit=2),
        ConvergenceCriterion(quantity="t", condition="converged"),
        AssertedCriterion(category="validation", statement="s"),
    ):
        assert isinstance(c, AcceptanceCriterion)
    assert not isinstance(
        Reference(label="a", kind="measurement", source="s"), AcceptanceCriterion
    )


def test_public_surface_and_imports():
    assert len(vr.__all__) == 17
    assert "ValidationRecord" not in gsim.common.__all__
    assert "validation_record" not in gsim.common.__all__
    allowed = {
        "__future__",
        "collections",
        "dataclasses",
        "hashlib",
        "json",
        "math",
        "os",
        "pathlib",
        "re",
        "struct",
        "types",
        "typing",
        "numpy",
        "gsim",
    }
    allowed_gsim = {"gsim", "gsim.common.fsv", "gsim.common.convergence"}
    tree = ast.parse(pathlib.Path(vr.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names = [node.module or ""]
        else:
            continue
        for name in names:
            assert name.split(".")[0] in allowed, name
            if name.split(".")[0] == "gsim":
                assert name in allowed_gsim, name


# --- outcomes, caveats, notes ---------------------------------------------------------


def _fsv(**kw):
    kw.setdefault("measure", "gdm")
    kw.setdefault("statistic", "grade")
    return FSVCriterion(quantity="t", **kw)


def _single(criterion, **overrides):
    """Outcome of one criterion in the fixture record."""
    r = make_record(criteria=[criterion], **overrides)
    (o,) = r.outcomes
    return o


def _meas_only(**overrides):
    """Fixture reduced to the 2-vs-1 comparison (Grade 4, Spread 1, Fair)."""
    base = make_record()
    return {
        "references": [base.references[0]],
        "comparisons": [base.comparisons[0]],
        **overrides,
    }


def test_fsv_met_at_the_inclusive_limit():
    kw = _meas_only()
    assert _single(_fsv(limit=4), **kw).status == "met"
    assert _single(_fsv(statistic="mean_category", limit="Fair"), **kw).status == "met"
    assert _single(_fsv(limit=5), **kw).status == "met"


def test_fsv_not_met_beyond_the_limit():
    kw = _meas_only()
    assert _single(_fsv(limit=3), **kw).status == "not_met"
    assert (
        _single(_fsv(statistic="mean_category", limit="Good"), **kw).status == "not_met"
    )
    assert _single(_fsv(statistic="spread", limit=1), **kw).status == "met"


def test_fsv_every_match_must_meet():
    o = _single(_fsv(limit=2))
    assert o.status == "not_met"
    assert len(o.details) == 2
    assert "meas" in o.details[0]
    assert "exact" in o.details[1]
    assert all("threshold 0.85" in d for d in o.details)
    assert o.category == "validation"
    o = _single(_fsv(limit=2, reference="exact"))
    assert o.status == "met"
    assert o.category == "verification"
    assert len(o.details) == 1


def test_fsv_threshold_is_the_comparisons_own():
    base = make_record()
    fsv = _cmp(2, 1, threshold=0.5)
    c = Comparison(quantity="t", reference="meas", axis="wavelength", fsv=fsv)
    o = _single(_fsv(limit=4), **{**_meas_only(), "comparisons": [c]})
    assert "threshold 0.5" in o.details[0]
    assert base.comparisons[0].fsv.threshold == 0.85


def test_fsv_not_evaluated_without_a_comparison():
    other = OutputQuantity(name="u", unit="1")
    base = make_record()
    crit = FSVCriterion(quantity="u", measure="gdm", statistic="grade", limit=2)
    r = make_record(
        quantities=[*base.quantities, other],
        criteria=[crit],
    )
    (o,) = r.outcomes
    assert o.status == "not_evaluated"
    assert o.details == ()


def test_derived_category():
    meas = _single(_fsv(limit=4, reference="meas"))
    exact = _single(_fsv(limit=4, reference="exact"))
    assert meas.category == "validation"
    assert exact.category == "verification"
    # Mixed referents count as validation; so does no matching comparison.
    assert _single(_fsv(limit=4)).category == "validation"
    only_exact = _single(
        _fsv(limit=4),
        references=[make_record().references[1]],
        comparisons=[make_record().comparisons[1]],
    )
    assert only_exact.category == "verification"
    conv = _single(ConvergenceCriterion(quantity="t", condition="converged"))
    unc = _single(
        ConvergenceCriterion(
            quantity="t", condition="uncertainty", bound=1.0, change="absolute"
        )
    )
    assert conv.category == "verification"
    assert unc.category == "uncertainty"


def test_fsv_category_with_no_match_is_validation():
    base = make_record()
    other = OutputQuantity(name="u", unit="1")
    crit = FSVCriterion(quantity="u", measure="gdm", statistic="grade", limit=2)
    r = make_record(quantities=[*base.quantities, other], criteria=[crit])
    assert r.outcomes[0].category == "validation"


@pytest.mark.parametrize(("tol", "status"), [(0.1, "met"), (0.01, "not_met")])
def test_convergence_converged(tol, status):
    entry = ConvergenceEntry(quantity="t", parameter="resolution", study=_study(tol))
    o = _single(
        ConvergenceCriterion(quantity="t", condition="converged"), convergence=[entry]
    )
    assert o.status == status


def test_convergence_uncertainty_at_the_boundary():
    study = _study(0.1)
    assert study.uncertainty == pytest.approx(0.09375, rel=1e-12)
    entry = ConvergenceEntry(quantity="t", parameter="resolution", study=study)

    def status(bound):
        crit = ConvergenceCriterion(
            quantity="t", condition="uncertainty", bound=bound, change="absolute"
        )
        return _single(crit, convergence=[entry]).status

    assert status(study.uncertainty) == "met"
    assert status(float(np.nextafter(study.uncertainty, 0))) == "not_met"
    assert status(0.1) == "met"


def test_convergence_parameter_filter_and_missing_evidence():
    ok = ConvergenceEntry(quantity="t", parameter="resolution", study=_study(0.1))
    bad = ConvergenceEntry(quantity="t", parameter="decay_by", study=_study(0.01))
    kw = {"convergence": [ok, bad]}
    conv = ConvergenceCriterion(quantity="t", condition="converged")
    assert _single(conv, **kw).status == "not_met"
    only_ok = ConvergenceCriterion(
        quantity="t", parameter="resolution", condition="converged"
    )
    o = _single(only_ok, **kw)
    assert o.status == "met"
    assert len(o.details) == 1
    assert "resolution" in o.details[0]
    only_bad = ConvergenceCriterion(
        quantity="t", parameter="decay_by", condition="converged"
    )
    assert _single(only_bad, **kw).status == "not_met"
    o = _single(conv, convergence=[])
    assert o.status == "not_evaluated"
    assert o.details == ()


@pytest.mark.parametrize(
    ("met", "status"), [(True, "met"), (False, "not_met"), (None, "not_evaluated")]
)
def test_asserted_outcomes_are_labelled(met, status):
    crit = AssertedCriterion(
        quantity="t", category="validation", statement="s", met=met
    )
    o = _single(crit)
    assert o.status == status
    assert o.asserted is True
    assert o.category == "validation"
    assert o.statement == "s"
    if met is None:
        assert len(o.details) == 1
        assert "not stated" in o.details[0]


def test_evaluated_outcomes_are_not_asserted():
    assert _single(_fsv(limit=4)).asserted is False


def test_statements():
    o = _single(_fsv(limit=2, reference="meas"))
    for part in ("GDM", "grade", "2", "meas"):
        assert part in o.statement
    assert "every reference" in _single(_fsv(limit=2)).statement
    assert "Fair" in _single(_fsv(statistic="mean_category", limit="Fair")).statement
    given = _single(_fsv(limit=2, statement="Grade at most 2, as agreed"))
    assert given.statement == "Grade at most 2, as agreed"
    conv = _single(
        ConvergenceCriterion(
            quantity="t",
            parameter="resolution",
            condition="uncertainty",
            bound=0.1,
            change="absolute",
        )
    )
    for part in ("'t'", "0.1", "absolute", "resolution"):
        assert part in conv.statement


def test_caveats_are_the_outcomes_not_met_in_order():
    crits = [
        _fsv(limit=4),  # met
        _fsv(limit=2),  # not met
        AssertedCriterion(category="validation", statement="open", met=None),
        ConvergenceCriterion(quantity="t", condition="converged"),  # met
    ]
    r = make_record(criteria=crits)
    assert [o.status for o in r.outcomes] == [
        "met",
        "not_met",
        "not_evaluated",
        "met",
    ]
    assert r.caveats == (r.outcomes[1], r.outcomes[2])
    assert [o.criterion for o in r.outcomes] == crits


def test_notes():
    assert make_record().notes == ()
    base = make_record()
    only_validation = make_record(criteria=[_fsv(limit=4)])
    assert only_validation.notes == (
        "no verification criterion (M&S 43a)",
        "no uncertainty criterion (M&S 43c)",
    )
    only_conv = make_record(
        criteria=[ConvergenceCriterion(quantity="t", condition="converged")]
    )
    assert only_conv.notes == (
        "no validation criterion (M&S 43b)",
        "no uncertainty criterion (M&S 43c)",
    )
    c = Comparison(quantity="t", reference="meas", fsv=base.comparisons[0].fsv)
    r = make_record(**_meas_only(comparisons=[c]))
    assert r.notes == ("comparison of 't' against 'meas' is not tied to a range axis",)
    r = make_record(convergence=[])
    assert r.notes == ("numerical uncertainty not characterised: no convergence study",)


def test_no_warnings_with_caveats():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = make_record(
            criteria=[
                _fsv(limit=2),
                AssertedCriterion(category="validation", statement="s", met=None),
            ],
            convergence=[],
        )
        assert len(r.caveats) == 2
        assert r.notes
        repr(r)


# --- record file ----------------------------------------------------------------------

import copy  # noqa: E402
import dataclasses  # noqa: E402
import doctest  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402

from gsim.common.validation_record import (  # noqa: E402
    read_validation_record,
    write_validation_record,
)

HEADER_AND_FIELDS = [
    "format",
    "version",
    "name",
    "intended_use",
    "assumptions",
    "quantities",
    "criteria",
    "validated_range",
    "not_validated",
    "references",
    "comparisons",
    "convergence",
    "solver",
]


def _minimal_record():
    """Record with every optional left out and no convergence study."""
    base = make_record()
    return ValidationRecord(
        name="m",
        intended_use="u",
        quantities=[OutputQuantity(name="t", unit="1")],
        criteria=[AssertedCriterion(category="validation", statement="s")],
        validated_range=[RangeAxis(name="w", unit="um", low=1, high=2)],
        references=[Reference(label="r", kind="analytic", source="s")],
        comparisons=[
            Comparison(quantity="t", reference="r", fsv=base.comparisons[0].fsv)
        ],
        solver=SolverInfo(name="x", gsim_version="1.2.3"),
    )


def _doc(**overrides):
    """JSON-ready document of the fixture record, deep-copied and edited."""
    doc = copy.deepcopy(make_record().to_dict())
    doc.update(overrides)
    return doc


def _fails(tmp_path, edit, *patterns):
    """Write the edited fixture document, read it, and check the error."""
    doc = _doc()
    edit(doc)
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError) as info:
        read_validation_record(path)
    message = str(info.value)
    assert "bad.json" in message
    for p in patterns:
        assert re.search(p, message), (p, message)
    # from_dict raises the same error without the file name.
    with pytest.raises(ValueError) as info2:
        ValidationRecord.from_dict(doc)
    for p in patterns:
        assert re.search(p, str(info2.value)), (p, str(info2.value))


@pytest.mark.parametrize("build", [make_record, _minimal_record])
def test_dict_round_trip(build):
    r = build()
    assert ValidationRecord.from_dict(r.to_dict()) == r


@pytest.mark.parametrize("build", [make_record, _minimal_record])
def test_file_round_trip(tmp_path, build):
    r = build()
    loaded = read_validation_record(write_validation_record(tmp_path / "r", r))
    assert loaded == r
    assert loaded.comparisons[0].fsv == r.comparisons[0].fsv
    if r.convergence:
        assert loaded.convergence[0].study == r.convergence[0].study
        assert loaded.convergence[0].study.converged_level == 1
        assert (
            loaded.convergence[0].study.pointwise_step_change.flags.writeable is False
        )
    assert loaded.comparisons[0].fsv.gdm.pointwise.flags.writeable is False
    assert loaded.comparisons[0].fsv.x.flags.writeable is False


def test_writes_are_byte_stable(tmp_path):
    r = make_record()
    p1 = write_validation_record(tmp_path / "a", r)
    p2 = write_validation_record(tmp_path / "b", r)
    p3 = write_validation_record(tmp_path / "c", read_validation_record(p1))
    assert p1.read_bytes() == p2.read_bytes() == p3.read_bytes()


def test_file_is_portable_json(tmp_path):
    path = write_validation_record(tmp_path / "r", make_record())
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    assert "\u03ba" in text  # literal character, not a six-character escape
    assert text.endswith("}\n")
    assert b"\r" not in raw
    assert not re.search(r"\b(NaN|Infinity)\b", text)

    def refuse(token):
        raise AssertionError(token)

    doc = json.loads(text, parse_constant=refuse)
    study = doc["convergence"][0]["study"]
    assert study["pointwise_step_change"][0][0] is None
    assert text.startswith('{\n  "format": "gsim-validation-record",\n  "version": 1,')


def test_header_and_key_order():
    doc = make_record().to_dict()
    assert list(doc) == HEADER_AND_FIELDS
    assert doc["format"] == VALIDATION_RECORD_FORMAT == "gsim-validation-record"
    assert doc["version"] == VALIDATION_RECORD_VERSION == 1
    assert [next(iter(c)) for c in doc["criteria"]] == ["kind"] * 3
    assert [c["kind"] for c in doc["criteria"]] == ["fsv", "convergence", "asserted"]
    assert list(doc["criteria"][0]) == [
        "kind",
        "quantity",
        "reference",
        "measure",
        "statistic",
        "limit",
        "statement",
    ]
    assert list(doc["criteria"][2]) == [
        "kind",
        "quantity",
        "category",
        "statement",
        "met",
        "evidence",
    ]
    assert list(doc["quantities"][0]) == ["name", "unit", "definition"]
    assert list(doc["validated_range"][0]) == ["name", "unit", "low", "high", "points"]
    assert list(doc["references"][0]) == [
        "label",
        "kind",
        "source",
        "uncertainty",
        "digest",
    ]
    assert list(doc["comparisons"][0]) == ["quantity", "reference", "axis", "fsv"]
    fsv = doc["comparisons"][0]["fsv"]
    assert list(fsv) == ["threshold", "breakpoint", "gdm", "adm", "fdm", "x"]
    assert list(fsv["gdm"]) == ["mean", "grade", "spread", "histogram", "pointwise"]
    entry = doc["convergence"][0]
    assert list(entry) == ["quantity", "parameter", "parameter_unit", "study"]
    assert list(entry["study"]) == [
        "tol",
        "change",
        "converged_level",
        "refinement",
        "step_change",
        "change_from_finest",
        "pointwise_step_change",
    ]
    assert list(doc["solver"]) == [
        "name",
        "version",
        "gsim_version",
        "input_digest",
        "settings",
    ]


def test_to_dict_is_json_ready_and_detached():
    r = make_record()
    doc = r.to_dict()
    assert json.loads(json.dumps(doc, allow_nan=False)) == doc
    doc["comparisons"][0]["fsv"]["x"][0] = 99.0
    assert r.comparisons[0].fsv.x[0] == 1.5


def test_outcomes_are_not_stored():
    r = make_record()
    text = json.dumps(r.to_dict())
    assert '"outcomes"' not in text
    assert '"caveats"' not in text
    assert '"notes"' not in text
    assert '"mean_category"' not in text
    assert ValidationRecord.from_dict(r.to_dict()).outcomes == r.outcomes


def test_suffix_and_return_value(tmp_path):
    r = make_record()
    assert write_validation_record(tmp_path / "rec", r) == tmp_path / "rec.json"
    assert (tmp_path / "rec.json").is_file()
    dotted = write_validation_record(str(tmp_path / "run.2026-12"), r)
    assert dotted == tmp_path / "run.2026-12.json"
    assert write_validation_record(tmp_path / "x.json", r) == tmp_path / "x.json"


def test_swapped_writer_arguments(tmp_path):
    r = make_record()
    with pytest.raises(TypeError, match="record"):
        write_validation_record(r, tmp_path / "x")  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="path"):
        write_validation_record(5, r)  # ty: ignore[invalid-argument-type]
    assert list(tmp_path.iterdir()) == []


def test_foreign_format_refused(tmp_path):
    path = tmp_path / "model.json"
    path.write_text(json.dumps({"format": "gsim-junction-model", "version": 1}))
    with pytest.raises(ValueError, match="gsim-validation-record") as info:
        read_validation_record(path)
    assert "model.json" in str(info.value)
    with pytest.raises(ValueError, match="gsim-validation-record"):
        ValidationRecord.from_dict({"version": 1})


@pytest.mark.parametrize("version", [2, 0, "1", True, 1.0, None])
def test_other_versions_refused(tmp_path, version):
    _fails(tmp_path, lambda d: d.update(version=version), r"version", r"\b1\b")


def test_missing_version_refused(tmp_path):
    _fails(tmp_path, lambda d: d.pop("version"), r"version")


def test_unknown_keys_refused(tmp_path):
    _fails(tmp_path, lambda d: d.update(extra=1), r"extra", "unknown")
    _fails(
        tmp_path,
        lambda d: d["criteria"][0].update(tolerance=1),
        r"criteria\[0\]\.tolerance",
        "unknown",
    )
    _fails(
        tmp_path,
        lambda d: d["comparisons"][0]["fsv"]["gdm"].update(median=1),
        r"comparisons\[0\]\.fsv\.gdm\.median",
    )


def test_missing_keys_refused_with_path(tmp_path):
    _fails(tmp_path, lambda d: d.pop("intended_use"), r"intended_use", "missing")
    _fails(
        tmp_path,
        lambda d: d["references"][1].pop("source"),
        r"references\[1\]\.source",
        "missing",
    )
    _fails(
        tmp_path,
        lambda d: d["comparisons"][0]["fsv"].pop("x"),
        r"comparisons\[0\]\.fsv\.x",
        "missing",
    )
    _fails(
        tmp_path,
        lambda d: d["solver"].pop("gsim_version"),
        r"solver\.gsim_version",
        "missing",
    )


def test_minimal_document_loads_with_defaults():
    doc = _doc()
    for key in ("assumptions", "not_validated", "convergence"):
        del doc[key]
    for q in doc["quantities"]:
        del q["definition"]
    optional = {
        "fsv": ("reference", "statement"),
        "convergence": ("parameter", "bound", "change", "statement"),
        "asserted": ("quantity", "met", "evidence"),
    }
    for c in doc["criteria"]:
        for key in optional[c["kind"]]:
            c.pop(key, None)
    doc["criteria"][1]["condition"] = "converged"
    for ref in doc["references"]:
        del ref["uncertainty"], ref["digest"]
    for c in doc["comparisons"]:
        del c["axis"]
    for ax in doc["validated_range"]:
        del ax["points"]
    del doc["solver"]["settings"]
    r = ValidationRecord.from_dict(doc)
    assert r.convergence == ()
    assert r.assumptions == ()
    assert r.not_validated is None
    assert r.solver.settings == {}
    assert isinstance(r.criteria[2], AssertedCriterion)
    assert r.criteria[2].met is None


def test_tagged_union_on_load(tmp_path):
    _fails(
        tmp_path,
        lambda d: d["criteria"][0].update(kind="tolerance"),
        r"criteria\[0\]\.kind",
        "tolerance",
    )
    _fails(
        tmp_path,
        lambda d: d["criteria"][0].pop("kind"),
        r"criteria\[0\]\.kind",
        "missing",
    )
    _fails(
        tmp_path,
        lambda d: d["criteria"][0].update(limit="Fair"),
        r"criteria\[0\]\.limit",
        "integer",
    )
    _fails(
        tmp_path,
        lambda d: d["criteria"][0].update(statistic="mean_category", limit=2),
        r"criteria\[0\]\.limit",
        "label",
    )
    _fails(
        tmp_path,
        lambda d: d["criteria"][0].update(limit=True),
        r"criteria\[0\]\.limit",
    )
    _fails(
        tmp_path,
        lambda d: d["criteria"][1].update(bound=0.1),
        r"criteria\[1\]",
        "bound",
    )
    _fails(
        tmp_path,
        lambda d: d["criteria"][0].update(limit=7),
        r"criteria\[0\]",
        "limit",
    )
    _fails(
        tmp_path,
        lambda d: d["criteria"][0].update(quantity="nope"),
        r"criteria\[0\]",
        "nope",
    )
    _fails(
        tmp_path,
        lambda d: d["criteria"][2].update(met=1),
        r"criteria\[2\]",
        "met",
    )


def test_non_finite_values_refused(tmp_path):
    _fails(
        tmp_path,
        lambda d: d["comparisons"][0]["fsv"]["gdm"]["pointwise"].__setitem__(3, None),
        r"comparisons\[0\]\.fsv\.gdm\.pointwise\[3\]",
        "finite",
    )
    _fails(
        tmp_path,
        lambda d: d["comparisons"][0]["fsv"].update(threshold=None),
        r"comparisons\[0\]\.fsv\.threshold",
    )
    _fails(
        tmp_path,
        lambda d: d["convergence"][0]["study"]["step_change"].__setitem__(0, None),
        r"convergence\[0\]\.study\.step_change\[0\]",
        "finite",
    )
    _fails(
        tmp_path,
        lambda d: d["solver"]["settings"].update(dx=None),
        r"solver",
        "dx",
    )


def test_non_finite_tokens_refused_in_a_file(tmp_path):
    text = json.dumps(make_record().to_dict(), indent=2)
    path = tmp_path / "nan.json"
    path.write_text(text.replace('"tol": 0.1', '"tol": NaN'), encoding="utf-8")
    with pytest.raises(ValueError, match="NaN") as info:
        read_validation_record(path)
    assert "nan.json" in str(info.value)


def test_write_refuses_non_finite_arrays(tmp_path):
    r = make_record()
    cmp = r.comparisons[0].fsv
    bad = np.array(cmp.gdm.pointwise)
    bad[2] = np.nan
    broken = dataclasses.replace(cmp, gdm=dataclasses.replace(cmp.gdm, pointwise=bad))
    comparisons = [dataclasses.replace(r.comparisons[0], fsv=broken), r.comparisons[1]]
    r2 = make_record(comparisons=comparisons)
    with pytest.raises(ValueError, match=r"comparisons\[0\]\.fsv\.gdm\.pointwise"):
        r2.to_dict()
    with pytest.raises(ValueError, match=r"comparisons\[0\]\.fsv\.gdm\.pointwise"):
        write_validation_record(tmp_path / "x", r2)
    assert list(tmp_path.iterdir()) == []


def test_derived_fields_checked_on_load(tmp_path):
    _fails(
        tmp_path,
        lambda d: d["comparisons"][0]["fsv"]["gdm"].update(grade=3),
        r"comparisons\[0\]\.fsv\.gdm\.grade",
        "recomputed|differs|match",
    )
    _fails(
        tmp_path,
        lambda d: d["comparisons"][0]["fsv"]["gdm"].update(grade=9),
        r"comparisons\[0\]\.fsv\.gdm\.grade",
        "1 to 6",
    )
    _fails(
        tmp_path,
        lambda d: d["comparisons"][0]["fsv"]["adm"].update(spread=0),
        r"comparisons\[0\]\.fsv\.adm\.spread",
        "1 to 6",
    )
    _fails(
        tmp_path,
        lambda d: d["comparisons"][0]["fsv"]["gdm"]["histogram"].pop(),
        r"comparisons\[0\]\.fsv\.gdm\.histogram",
        "6",
    )
    _fails(
        tmp_path,
        lambda d: d["comparisons"][0]["fsv"]["fdm"]["histogram"].__setitem__(0, 0.5),
        r"comparisons\[0\]\.fsv\.fdm\.histogram",
        "sum",
    )
    _fails(
        tmp_path,
        lambda d: d["comparisons"][1]["fsv"]["gdm"].update(mean=0.3),
        r"comparisons\[1\]\.fsv\.gdm\.mean",
    )
    _fails(
        tmp_path,
        lambda d: d["comparisons"][0]["fsv"]["x"].pop(),
        r"comparisons\[0\]\.fsv\.x",
        "length|samples",
    )
    _fails(
        tmp_path,
        lambda d: d["comparisons"][0]["fsv"].update(threshold=1.5),
        r"comparisons\[0\]\.fsv\.threshold",
        "threshold",
    )
    _fails(
        tmp_path,
        lambda d: d["convergence"][0]["study"]["step_change"].__setitem__(2, 0.5),
        r"convergence\[0\]\.study\.step_change",
    )
    _fails(
        tmp_path,
        lambda d: d["convergence"][0]["study"].update(converged_level=7),
        r"convergence\[0\]\.study\.converged_level",
    )
    _fails(
        tmp_path,
        lambda d: d["convergence"][0]["study"].update(converged_level=0),
        r"convergence\[0\]\.study\.converged_level",
        "recomputed|differs|match",
    )
    _fails(
        tmp_path,
        lambda d: d["convergence"][0]["study"].update(converged_level=None),
        r"convergence\[0\]\.study\.converged_level",
    )
    _fails(
        tmp_path,
        lambda d: d["convergence"][0]["study"]["change_from_finest"].__setitem__(
            3, 0.1
        ),
        r"convergence\[0\]\.study\.change_from_finest",
        "last",
    )
    _fails(
        tmp_path,
        lambda d: d["convergence"][0]["study"]["change_from_finest"].pop(),
        r"convergence\[0\]\.study\.change_from_finest",
        "list of 4",
    )
    _fails(
        tmp_path,
        lambda d: d["convergence"][0]["study"].update(tol=0.01),
        r"convergence\[0\]\.study\.converged_level",
    )


def _unmasked_doc():
    """Fixture document whose study has every sample valid at every level."""
    h = np.array([1.0, 0.5, 0.25, 0.125])
    x = np.linspace(0.0, 1.0, 7)
    values = 1.0 + 0.2 * h[:, None] ** 2 * (1.0 + x)[None, :]
    study = convergence_study(h, values, tol=0.1)
    entry = ConvergenceEntry(quantity="t", parameter="resolution", study=study)
    return make_record(convergence=[entry]).to_dict()


def _refused(doc, *patterns):
    with pytest.raises(ValueError) as info:
        ValidationRecord.from_dict(doc)
    for p in patterns:
        assert re.search(p, str(info.value)), (p, str(info.value))


def test_unmasked_study_round_trips():
    doc = _unmasked_doc()
    assert ValidationRecord.from_dict(doc).to_dict() == doc


@pytest.mark.parametrize("value", [-5.0, -1e-300])
def test_negative_change_from_finest_is_refused(tmp_path, value):
    # A negative uncertainty would make an uncertainty bound pass.
    _fails(
        tmp_path,
        lambda d: d["convergence"][0]["study"]["change_from_finest"].__setitem__(
            1, value
        ),
        r"convergence\[0\]\.study\.change_from_finest",
        "non-negative",
    )


def test_negative_pointwise_step_change_is_refused(tmp_path):
    def edit(d):
        study = d["convergence"][0]["study"]
        study["pointwise_step_change"][2] = [
            -v for v in study["pointwise_step_change"][2]
        ]
        study["step_change"][2] = max(study["pointwise_step_change"][2])

    _fails(tmp_path, edit, r"pointwise_step_change", "non-negative")


def test_next_to_finest_change_must_equal_the_last_step_change(tmp_path):
    _fails(
        tmp_path,
        lambda d: d["convergence"][0]["study"]["change_from_finest"].__setitem__(
            2, 0.001
        ),
        r"convergence\[0\]\.study\.change_from_finest",
        "last step change",
    )


def test_zero_uncertainty_breaks_the_triangle_inequality():
    # Setting the converged level's change to 0 claims no uncertainty; the
    # step changes on either side of it contradict that.
    doc = _unmasked_doc()
    study = doc["convergence"][0]["study"]
    assert study["converged_level"] == 1
    study["change_from_finest"][1] = 0.0
    _refused(doc, r"convergence\[0\]\.study\.change_from_finest", "triangle")


def test_zero_uncertainty_is_refused_with_masked_samples(tmp_path):
    # The fixture study masks sample 0 at level 1, so the triangle check is
    # skipped; the samples valid from level 1 to the finest still bound the
    # change from below (0.05625 here).
    doc = _doc()
    assert doc["convergence"][0]["study"]["converged_level"] == 1
    assert None in doc["convergence"][0]["study"]["pointwise_step_change"][0]
    _fails(
        tmp_path,
        lambda d: d["convergence"][0]["study"]["change_from_finest"].__setitem__(
            1, 0.0
        ),
        r"convergence\[0\]\.study\.change_from_finest",
        "entry 1",
        "least change from the finest",
    )


def test_masked_change_from_finest_is_only_bounded_below():
    # Masked samples allow a change from the finest anywhere above the bound;
    # the check must not refuse such a value.
    doc = _doc()
    doc["convergence"][0]["study"]["change_from_finest"][1] = 0.06
    assert ValidationRecord.from_dict(doc).to_dict() == doc


@pytest.mark.parametrize("index", [0, 1])
def test_inflated_change_from_finest_breaks_the_triangle_inequality(index):
    doc = _unmasked_doc()
    study = doc["convergence"][0]["study"]
    study["change_from_finest"][index] += 0.05
    _refused(doc, "triangle")


def test_gdm_must_be_hypot_of_adm_and_fdm():
    # Each replacement block is consistent with its own summaries.
    x = np.linspace(0.0, 1.0, N)
    fsv = fsv_comparison(np.sin(6 * x) + 2, np.cos(5 * x) + 2, x1=x, x2=x)
    assert fsv.fdm.mean > 0
    assert fsv.adm.mean > 0
    comparison = Comparison(quantity="t", reference="meas", fsv=fsv)
    base = make_record(comparisons=[comparison]).to_dict()
    assert ValidationRecord.from_dict(base).to_dict() == base
    for source in ("adm", "fdm"):
        doc = copy.deepcopy(base)
        doc["comparisons"][0]["fsv"]["gdm"] = copy.deepcopy(
            doc["comparisons"][0]["fsv"][source]
        )
        _refused(doc, r"comparisons\[0\]\.fsv\.gdm\.pointwise", "hypot")


def test_record_level_checks_rerun_on_load(tmp_path):
    _fails(
        tmp_path,
        lambda d: d["comparisons"][0].update(reference="ghost"),
        r"comparisons\[0\]",
        "ghost",
    )
    _fails(
        tmp_path,
        lambda d: d["validated_range"][0].update(high=1.9),
        r"comparisons\[0\]",
        "slice",
    )
    _fails(
        tmp_path,
        lambda d: d["quantities"][0].update(unit=""),
        r"quantities\[0\]",
        "unit",
    )
    _fails(
        tmp_path,
        lambda d: d["references"][0].update(digest="XYZ"),
        r"references\[0\]",
        "digest",
    )
    _fails(
        tmp_path,
        lambda d: d.update(criteria=[]),
        "criteria",
        "empty",
    )
    _fails(
        tmp_path,
        lambda d: d.update(quantities={"name": "t"}),
        r"quantities",
        "list",
    )


def test_malformed_files(tmp_path):
    path = tmp_path / "junk.json"
    path.write_text("not json {", encoding="utf-8")
    with pytest.raises(ValueError, match=r"junk\.json"):
        read_validation_record(path)
    path.write_bytes(b"\xff\xfe\x00bad")
    with pytest.raises(ValueError, match=r"junk\.json"):
        read_validation_record(path)
    path.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(ValueError, match=r"junk\.json"):
        read_validation_record(path)
    path.write_text('{"format": "gsim-validation-record", "version": 1, "version": 1}')
    with pytest.raises(ValueError, match=r"duplicate"):
        read_validation_record(path)
    with pytest.raises(FileNotFoundError):
        read_validation_record(tmp_path / "missing.json")


def test_failed_load_is_not_partial():
    doc = _doc()
    doc["comparisons"][1]["fsv"]["gdm"]["grade"] = 6
    with pytest.raises(ValueError, match=r"comparisons\[1\]"):
        ValidationRecord.from_dict(doc)


def test_types_survive_a_round_trip(tmp_path):
    r = make_record(
        solver=SolverInfo(
            name="Meep",
            version="1.30",
            input_digest=DIGEST,
            settings={"n": 1, "dx": 1.0, "pml": True, "mode": "te", "off": False},
        ),
        validated_range=[
            RangeAxis(name="wavelength", unit="um", low=1.5, high=1.6, points=None)
        ],
        assumptions=["a", "b"],
        not_validated="above 1.6 um",
    )
    loaded = read_validation_record(write_validation_record(tmp_path / "r", r))
    s = loaded.solver.settings
    assert type(s["n"]) is int
    assert type(s["dx"]) is float
    assert type(s["pml"]) is bool
    assert type(s["off"]) is bool
    assert s["mode"] == "te"
    with pytest.raises(TypeError):
        s["n"] = 2  # ty: ignore[invalid-assignment]
    assert loaded.assumptions == ("a", "b")
    assert isinstance(loaded.quantities, tuple)
    assert isinstance(loaded.criteria, tuple)
    assert isinstance(loaded.comparisons, tuple)
    assert isinstance(loaded.criteria[0], FSVCriterion)
    assert loaded.criteria[0].limit == 4
    assert type(loaded.criteria[0].limit) is int
    assert loaded.not_validated == "above 1.6 um"
    assert loaded == r
    assert list(s) == ["n", "dx", "pml", "mode", "off"]


def test_range_axis_points_round_trip(tmp_path):
    ax = RangeAxis(name="wavelength", unit="um", low=1.5, high=1.6, points=[1.6, 1.5])
    base = make_record()
    r = make_record(
        validated_range=[ax, RangeAxis(name="gap", unit="nm", low=100, high=200)],
        comparisons=[dataclasses.replace(c, axis=None) for c in base.comparisons],
    )
    loaded = read_validation_record(write_validation_record(tmp_path / "r", r))
    assert loaded.validated_range[0].points == (1.6, 1.5)
    assert type(loaded.validated_range[1].low) is int
    assert loaded == r


def test_stored_gsim_version_is_kept(tmp_path):
    doc = _doc()
    doc["solver"]["gsim_version"] = "0.0.1"
    path = tmp_path / "old.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    assert read_validation_record(path).solver.gsim_version == "0.0.1"
    assert ValidationRecord.from_dict(doc).solver.gsim_version == "0.0.1"


def test_module_doctests_run():
    result = doctest.testmod(vr)
    assert result.failed == 0
    assert result.attempted > 0


def test_study_with_multi_dimensional_samples_round_trips(tmp_path):
    h = np.array([1.0, 0.5, 0.25, 0.125])
    values = 1.0 + 0.2 * h[:, None, None] ** 2 * np.ones((4, 2, 3))
    valid = np.ones(values.shape, dtype=bool)
    valid[2, 1, 2] = False
    study = convergence_study(h, values, tol=0.1, valid=valid)
    assert study.pointwise_step_change.shape == (3, 2, 3)
    r = make_record(
        convergence=[ConvergenceEntry(quantity="t", parameter="p", study=study)]
    )
    loaded = read_validation_record(write_validation_record(tmp_path / "r", r))
    assert loaded.convergence[0].study == study
    assert loaded.convergence[0].study.pointwise_step_change.shape == (3, 2, 3)


def test_module_docstring_names_every_record_field():
    doc = vr.__doc__ or ""
    for f in dataclasses.fields(ValidationRecord):
        assert f"``{f.name}``" in doc, f.name
    assert "Reference.digest" in doc


# --- review fixes ---------------------------------------------------------------------

HUGE = 10**400  # float(HUGE) raises OverflowError


@pytest.mark.parametrize(
    "build",
    [
        lambda: RangeAxis(name="w", unit="um", low=HUGE, high=HUGE),
        lambda: RangeAxis(name="w", unit="um", low=0, high=1, points=[HUGE]),
        lambda: SolverInfo(name="x", settings={"n": HUGE}),
        lambda: ConvergenceCriterion(
            quantity="t", condition="uncertainty", bound=HUGE, change="absolute"
        ),
    ],
)
def test_huge_int_is_a_value_error(build):
    with pytest.raises(ValueError, match="finite"):
        build()


@pytest.mark.parametrize(
    ("edit", "path"),
    [
        (lambda d: d["validated_range"][0].update(low=HUGE), r"validated_range\[0\]"),
        (lambda d: d["solver"]["settings"].update(n=HUGE), r"solver.*settings"),
        (
            lambda d: d["comparisons"][0]["fsv"].update(threshold=HUGE),
            r"comparisons\[0\]\.fsv\.threshold",
        ),
        (
            lambda d: d["comparisons"][0]["fsv"]["gdm"].update(mean=HUGE),
            r"comparisons\[0\]\.fsv\.gdm\.mean",
        ),
        (
            lambda d: d["convergence"][0]["study"].update(tol=HUGE),
            r"convergence\[0\]\.study\.tol",
        ),
    ],
)
def test_huge_int_in_a_file_is_a_value_error_with_path(tmp_path, edit, path):
    _fails(tmp_path, edit, path)


def test_huge_int_in_a_json_text_number(tmp_path):
    text = write_validation_record(tmp_path / "r", make_record()).read_text("utf-8")
    text = text.replace('"low": 1.5', f'"low": {"9" * 400}', 1)
    p = tmp_path / "big.json"
    p.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=r"validated_range\[0\]"):
        read_validation_record(p)


def test_record_is_unhashable():
    with pytest.raises(TypeError):
        hash(make_record())


def test_close_bound_and_uncertainty_print_differently():
    study = _study(0.1)
    bound = float(np.nextafter(study.uncertainty, 0))
    entry = ConvergenceEntry(quantity="t", parameter="resolution", study=study)
    crit = ConvergenceCriterion(
        quantity="t", condition="uncertainty", bound=bound, change="absolute"
    )
    o = _single(crit, convergence=[entry])
    assert o.status == "not_met"
    assert repr(bound) in o.statement
    assert repr(study.uncertainty) in o.details[0]
    assert repr(bound) in o.details[0]
    assert repr(study.uncertainty) != repr(bound)


def test_close_tol_prints_in_full():
    entry = ConvergenceEntry(
        quantity="t", parameter="resolution", study=_study(0.1 + 1e-12)
    )
    o = _single(
        ConvergenceCriterion(quantity="t", condition="converged"), convergence=[entry]
    )
    assert repr(0.1 + 1e-12) in o.details[0]
