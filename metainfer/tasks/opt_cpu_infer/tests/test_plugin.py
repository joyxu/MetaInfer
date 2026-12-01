"""Plugin / form / routing tests for opt_cpu_infer."""

from __future__ import annotations

from pathlib import Path

import yaml

PKG = Path(__file__).resolve().parent.parent
FORM = PKG / "form.yaml"
NOTEBOOKS = PKG / "notebooks"


def test_task_plugin_registered():
    from metainfer.orchestrator.tasks import all_tasks, get_task
    import metainfer.tasks  # noqa: F401

    plugin = get_task("opt-cpu-infer")
    assert plugin.cli_module == (
        "metainfer.tasks.opt_cpu_infer.orchestrator.cli")
    assert plugin.phases_module == (
        "metainfer.tasks.opt_cpu_infer.orchestrator.phases")
    assert plugin.diagnostic_globs
    assert [p.task_type for p in all_tasks()].count("opt-cpu-infer") == 1


def test_web_plugin_registered():
    from metainfer.server.registry import all_plugins
    import metainfer.tasks  # noqa: F401

    plugins = {p.type: p for p in all_plugins()}
    assert "opt-cpu-infer" in plugins
    assert plugins["opt-cpu-infer"].build_router is not None


def test_form_yaml_has_frozen_contract_fields():
    doc = yaml.safe_load(FORM.read_text(encoding="utf-8"))
    entries = doc if isinstance(doc, list) else doc.get("schema", [])
    keys = {e.get("key") for e in entries}
    assert {"app_root", "model_path", "corpus_file",
            "min_improvement_pct", "remote_mode"} <= keys


def test_notebook_routing_documents_exist():
    doc = yaml.safe_load(
        (NOTEBOOKS / "routing.yaml").read_text(encoding="utf-8"))
    documents = doc.get("documents", {})
    assert documents
    for doc_id, info in documents.items():
        path = NOTEBOOKS / str(info.get("path", ""))
        assert path.is_file(), f"registered document {doc_id} missing"
    for role, route in (doc.get("role_routes", {}) or {}).items():
        for key in ("required", "optional"):
            for doc_id in route.get(key, []) or []:
                assert doc_id in documents, (
                    f"role {role} references unknown {doc_id}")
