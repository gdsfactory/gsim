"""Backend APIs stay importable in an interpreter without solver extras."""

import subprocess
import sys


def test_backend_apis_import_without_optional_solvers():
    code = """
import sys

for name in ("devsim", "femwell", "gfem", "ngsolve", "skfem"):
    sys.modules[name] = None

import gsim

had_jax = "jax" in sys.modules
import gsim.femwell
import gsim.gfem
import gsim.tcad

assert ("jax" in sys.modules) == had_jax
"""
    subprocess.run(  # noqa: S603 - fixed interpreter and local test code.
        [sys.executable, "-c", code], check=True
    )
