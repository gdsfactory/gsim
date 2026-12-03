"""Lateral airbox margins: one number, or a ``(low, high)`` pair per axis.

``set_airbox(margin_x=..., margin_y=...)`` takes a float (both sides equal) or a
``(low, high)`` tuple, the convention of ``gsim.meep``'s ``DomainConfig``:
``low`` is the -x (-y) side, ``high`` the +x (+y) side.
"""

from __future__ import annotations

from collections.abc import Sequence

Margin = float | tuple[float, float]
"""A margin in um: a number for both sides, or ``(low, high)``."""


def normalize_margin(value: float | Sequence[float], name: str) -> Margin:
    """Validate a margin and give it the form that is stored and hashed.

    A number is returned unchanged, so a float serializes exactly as it did
    before pairs existed. A pair is returned as a tuple, and collapses to its
    first value when the two sides are equal, so a pair only appears where the
    sides differ.

    Args:
        value: A number, or a ``(low, high)`` pair of numbers (um).
        name: Argument name for the error messages, e.g. ``"margin_x"``.

    Returns:
        The number, or the ``(low, high)`` tuple of two different numbers.

    Raises:
        ValueError: If a side is negative or ``value`` is neither a number nor
            a pair of numbers.
    """
    if isinstance(value, (int, float)):
        if value < 0:
            raise ValueError(f"{name} must be >= 0")
        return value
    try:
        low, high = (float(side) for side in value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number or a (low, high) pair") from None
    if low < 0 or high < 0:
        raise ValueError(f"{name} must be >= 0")
    if low == high:
        return low
    return (low, high)


def as_margin_pair(value: float | Sequence[float]) -> tuple[float, float]:
    """Return a margin as ``(low, high)``, a number standing for both sides."""
    if isinstance(value, (int, float)):
        return (float(value), float(value))
    low, high = tuple(value)
    return (float(low), float(high))
