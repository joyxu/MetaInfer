"""opt-cpu-infer task package.

Importing this package registers its orchestrator TaskPlugin and its
WebUI plugin.  Product: the best accepted optimization change set for a
frozen CPU-inference application + the full ratchet journey report.
"""

from .orchestrator import plugin as _task_plugin  # noqa: F401
from .server import plugin as _web_plugin  # noqa: F401
