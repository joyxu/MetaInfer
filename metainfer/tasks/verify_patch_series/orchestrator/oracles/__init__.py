"""Immutable oracles for verify-patch-series."""

from .gates import (
    CmdResult,
    GateInfraError,
    GateRunner,
    compute_verdict,
)

__all__ = [
    "CmdResult",
    "GateInfraError",
    "GateRunner",
    "compute_verdict",
]
