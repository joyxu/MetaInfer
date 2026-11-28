"""verify-patch-series task package.

Importing this package registers its orchestrator TaskPlugin and its
WebUI plugin.

Task semantics: the product is a VERIFICATION + ATTRIBUTION report for a
patch series against a frozen base — not a modified patch series.  The
oracle owns every mechanical gate (apply / build / schema / extra /
regression / claim); agents plan, derive reproducers, diagnose gate
failures, review the evidence chain, and explain where the original
problem came from.
"""

from .orchestrator import plugin as _task_plugin  # noqa: F401
from .server import plugin as _web_plugin  # noqa: F401
