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


# R38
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


# R39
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


# R40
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


# R36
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


# R14 (construction half)
def test_settings_refuse_non_finite_and_other_types():
    with pytest.raises(ValueError, match=r"settings\['dx'\]"):
        SolverInfo(name="x", settings={"dx": float("nan")})
    with pytest.raises(ValueError, match=r"settings\['dx'\]"):
        SolverInfo(name="x", settings={"dx": [1]})


# R37
def test_default_gsim_version_is_the_installed_one():
    assert SolverInfo(name="x").gsim_version == importlib.metadata.version("gsim")
    assert SolverInfo(name="x", gsim_version="0.0.1").gsim_version == "0.0.1"


# R35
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


# R34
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


# R31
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


# R32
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


# R25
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


# R33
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


# R44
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


# R43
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


# R17
def test_fsv_met_at_the_inclusive_limit():
    kw = _meas_only()
    assert _single(_fsv(limit=4), **kw).status == "met"
    assert _single(_fsv(statistic="mean_category", limit="Fair"), **kw).status == "met"
    assert _single(_fsv(limit=5), **kw).status == "met"


# R18
def test_fsv_not_met_beyond_the_limit():
    kw = _meas_only()
    assert _single(_fsv(limit=3), **kw).status == "not_met"
    assert (
        _single(_fsv(statistic="mean_category", limit="Good"), **kw).status == "not_met"
    )
    assert _single(_fsv(statistic="spread", limit=1), **kw).status == "met"


# R19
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


# R20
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


# R21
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


# R22
@pytest.mark.parametrize(("tol", "status"), [(0.1, "met"), (0.01, "not_met")])
def test_convergence_converged(tol, status):
    entry = ConvergenceEntry(quantity="t", parameter="resolution", study=_study(tol))
    o = _single(
        ConvergenceCriterion(quantity="t", condition="converged"), convergence=[entry]
    )
    assert o.status == status


# R23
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


# R24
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


# R26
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


# R27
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


# R28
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


# R29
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


# R30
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
