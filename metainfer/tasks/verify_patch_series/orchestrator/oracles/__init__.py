"""Immutable oracles for verify-patch-series."""

from .gates import (
    GateInfraError,
    GateRunner,
    compute_verdict,
)
from .transport import (
    CmdResult,
    LocalTransport,
    SshTransport,
    build_transport,
)

__all__ = [
    "CmdResult",
    "GateInfraError",
    "GateRunner",
    "LocalTransport",
    "SshTransport",
    "build_transport",
    "compute_verdict",
]
