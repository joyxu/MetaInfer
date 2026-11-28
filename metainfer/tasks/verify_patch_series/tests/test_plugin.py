"""Plugin / form / yaml parity tests for verify_patch_series."""

from __future__ import annotations

from pathlib import Path

import yaml


PKG = Path(__file__).resolve().parent.parent
FORM = PKG / "form.yaml"
ROUTES = PKG / "failure_routes.yaml"
PLAYBOOK = PKG / "failure_playbook.yaml"
NOTEBOOKS = PKG / "notebooks"


def test_task_plugin_registered():
    from metainfer.orchestrator.tasks import all_tasks, get_task
    import metainfer.tasks  # noqa: F401  (auto-discovery side effect)

    plugin = get_task("verify-patch-series")
    assert plugin.cli_module == (
        "metainfer.tasks.verify_patch_series.orchestrator.cli"
    )
    assert plugin.phases_module == (
        "metainfer.tasks.verify_patch_series.orchestrator.phases"
    )
    assert plugin.diagnostic_globs, "diagnostic globs must not be empty"
    types = [p.task_type for p in all_tasks()]
    assert types.count("verify-patch-series") == 1


def test_web_plugin_registered():
    from metainfer.server.registry import all_plugins
    import metainfer.tasks  # noqa: F401

    plugins = {p.type: p for p in all_plugins()}
    assert "verify-patch-series" in plugins
    p = plugins["verify-patch-series"]
    assert p.label
    assert p.qa_config is not None
    assert p.build_router is not None


def test_form_yaml_loads_with_required_contract_fields():
    doc = yaml.safe_load(FORM.read_text(encoding="utf-8"))
    entries = doc if isinstance(doc, list) else doc.get("schema", [])
    keys = {e.get("key") for e in entries}
    assert {"patch_series_path", "kernel_source"} <= keys


def test_failure_routes_playbook_parity():
    """The two YAMLs are a pair: route ids must match exactly."""
    from metainfer.tasks.verify_patch_series.orchestrator import failure_routing

    router = failure_routing._FailureRouter()
    routes = set(router.routes)
    playbook = set(router.playbook)
    assert routes == playbook
    assert "unclassified" not in routes  # it's the fallback, not a route


def test_notebook_routing_registered_documents_exist():
    doc = yaml.safe_load(
        (NOTEBOOKS / "routing.yaml").read_text(encoding="utf-8")
    )
    documents = doc.get("documents", {})
    assert documents, "starter notebooks must be registered"
    for doc_id, info in documents.items():
        path = NOTEBOOKS / str(info.get("path", ""))
        assert path.is_file(), f"registered document {doc_id} missing: {path}"
    # every role route must reference known document ids
    for role, route in (doc.get("role_routes", {}) or {}).items():
        for key in ("required", "optional"):
            for doc_id in route.get(key, []) or []:
                assert doc_id in documents, (
                    f"role {role} references unknown document {doc_id}"
                )


def test_router_singleton_reload():
    from metainfer.tasks.verify_patch_series.orchestrator import failure_routing

    failure_routing.reset_router()
    route = failure_routing.classify_failure("patch failed to apply: does not apply")
    assert route["route_id"] == "apply_conflict"
    assert route["category"] == "artifact"
    assert route["signature"]
