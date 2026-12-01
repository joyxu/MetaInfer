"""Compatibility re-export: the transport moved to the shared layer.

MetaInfer's orchestrator common layer now owns LocalTransport/SshTransport
(they serve every task that runs gates on another host). This stub keeps
the old import path working for existing callers and tests.
"""

from metainfer.orchestrator.transport import (  # noqa: F401
    CmdResult,
    LocalTransport,
    SshTransport,
    build_transport,
    normalize_remote_mode,
)

__all__ = [
    "CmdResult",
    "LocalTransport",
    "SshTransport",
    "build_transport",
    "normalize_remote_mode",
]
