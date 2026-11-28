"""Orchestrator plugin registration for verify-patch-series."""

from metainfer.orchestrator.tasks import register
from .plugin import PLUGIN

register(PLUGIN)
