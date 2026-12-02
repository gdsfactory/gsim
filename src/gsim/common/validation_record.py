"""Validation record support: a content digest identifying a reference curve."""

from __future__ import annotations

import hashlib
import struct

import numpy as np
from numpy.typing import ArrayLike

from gsim.common.fsv import _check_array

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
