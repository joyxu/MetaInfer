"""Orchestrator plugin registration for opt-cpu-infer."""

from metainfer.orchestrator.tasks import register
from .plugin import PLUGIN

register(PLUGIN)
