"""WebPlugin for opt-cpu-infer."""

from __future__ import annotations

from pathlib import Path

from metainfer.server.registry import WebPlugin, register

from .routes import build_router

PLUGIN_TYPE = "opt-cpu-infer"
_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "static"

plugin = WebPlugin(
    type=PLUGIN_TYPE,
    label="Optimize CPU LLM inference",
    description=(
        "Ratchet-optimize a frozen CPU LLM inference deployment "
        "(llama.cpp on aarch64): one mechanism-classified change per "
        "iteration, oracle-measured baseline, perplexity-corrected "
        "acceptance. KPBot skills feed the knowledge route."
    ),
    build_router=build_router,
    detail_view_module="app/oci-detail",
    detail_view_export="default",
    qa_config=None,
    frontend_dir=_FRONTEND_DIR,
    importmap_entries={},
    extra_stylesheets=["oci.css"],
)

register(plugin)
