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
