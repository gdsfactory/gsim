"""Run the docstring examples of the validation modules."""

from __future__ import annotations

import doctest

import pytest

from gsim.common import convergence, fsv, validation_record


@pytest.mark.parametrize("module", [fsv, convergence, validation_record])
def test_docstring_examples_pass(module):
    result = doctest.testmod(module, optionflags=doctest.ELLIPSIS)
    assert result.attempted > 0
    assert result.failed == 0
