"""Task-specific HTTP routes for verify-patch-series.

Mounted by the shell at ``/api/verify-patch-series/{task_id}``.
"""

from __future__ import annotations

from fastapi import APIRouter, Path as PathParam, HTTPException

from metainfer.server._helpers import state_dir_for, task_or_404

from ._state_readers import (
    read_gate_report,
    read_iterations,
    read_state_graph,
    read_verdict,
)


def build_router(plugin):
    router = APIRouter()

    @router.get("/iterations")
    def list_iterations(
        task_id: str = PathParam(..., description="Task ID"),
    ):
        entry = task_or_404(task_id)
        return read_iterations(state_dir_for(entry))

    @router.get("/state-graph")
    def state_graph(
        task_id: str = PathParam(..., description="Task ID"),
    ):
        entry = task_or_404(task_id)
        return read_state_graph(state_dir_for(entry))

    @router.get("/verdict")
    def verdict(
        task_id: str = PathParam(..., description="Task ID"),
    ):
        entry = task_or_404(task_id)
        data = read_verdict(state_dir_for(entry))
        if data.get("source") is None:
            raise HTTPException(404, "no verdict computed yet")
        return data

    @router.get("/gate-report")
    def gate_report(
        task_id: str = PathParam(..., description="Task ID"),
    ):
        entry = task_or_404(task_id)
        data = read_gate_report(state_dir_for(entry))
        if data.get("iteration") is None:
            raise HTTPException(404, "no gate report yet")
        return data

    from metainfer.server.qa_routes import register_qa_routes
    register_qa_routes(router, plugin, prefix="/qa")

    return router
