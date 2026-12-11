"""GSIM - GDSFactory+ Simulation Tools.

This package provides APIs and client SDKs for accessing simulation tools
of gdsfactory+.

Currently includes:
    - palace: Palace EM simulation API
    - meep: MEEP photonic FDTD simulation API
    - fdtd: PDK-native GDSFactory FDTD artifact generation
"""

from __future__ import annotations

from gsim import fdtd as fdtd
from gsim.gcloud import JobOutcome, get_status, wait_for_outcomes, wait_for_results

__version__ = "0.12.0"

__all__ = [
    "JobOutcome",
    "__version__",
    "fdtd",
    "get_status",
    "wait_for_outcomes",
    "wait_for_results",
]
