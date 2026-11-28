"""Server package for verify-patch-series.

Importing :mod:`.plugin` performs the ``register(...)`` side effect
(the plugin module registers itself at import time, like every task
package's web plugin).
"""

from . import plugin  # noqa: F401
