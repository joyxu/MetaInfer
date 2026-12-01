"""Task-specific HTTP routes for opt-cpu-infer."""

from __future__ import annotations

from fastapi import APIRouter, Path as PathParam, HTTPException

from metainfer.server._helpers import state_dir_for, task_or_404

from ._state_readers import (
    read_baseline,
    read_best_candidate,
    read_iterations,
    read_state_graph,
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

    @router.get("/baseline")
    def baseline(
        task_id: str = PathParam(..., description="Task ID"),
    ):
        entry = task_or_404(task_id)
        data = read_baseline(state_dir_for(entry))
        if not data:
            raise HTTPException(404, "baseline not measured yet")
        return data

    @router.get("/best")
    def best(
        task_id: str = PathParam(..., description="Task ID"),
    ):
        entry = task_or_404(task_id)
        data = read_best_candidate(state_dir_for(entry))
        if not data:
            raise HTTPException(404, "no accepted candidate yet")
        return data

    return router
