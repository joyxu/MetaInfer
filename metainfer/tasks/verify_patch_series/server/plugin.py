"""WebPlugin for verify-patch-series."""

from __future__ import annotations

from pathlib import Path

from metainfer.server.registry import WebPlugin, register

from ._qa import CONFIG as _QA_CONFIG
from .routes import build_router

PLUGIN_TYPE = "verify-patch-series"
_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "static"

plugin = WebPlugin(
    type=PLUGIN_TYPE,
    label="Verify kernel patch series",
    description=(
        "Verify a patch series against a frozen base: apply / build / "
        "function / regression / claim gates produce immutable evidence; "
        "agents derive the reproducer, review the evidence chain, and "
        "explain where the problem came from."
    ),
    build_router=build_router,
    detail_view_module="app/vps-detail",
    detail_view_export="default",
    qa_config=_QA_CONFIG,
    frontend_dir=_FRONTEND_DIR,
    importmap_entries={},
    extra_stylesheets=["vps.css"],
)

register(plugin)
