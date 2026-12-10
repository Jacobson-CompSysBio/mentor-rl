"""New corpus configurations retain the exact legacy evaluation population."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from scripts import world_model_comparison_eval as evaluation
from scripts import world_model_comparison_pipeline as pipeline


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))
    return {"path": str(path.name), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


@pytest.fixture
def generation_inputs(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    old_root = tmp_path / "legacy"
    old_root.mkdir()
    (old_root / "validation.jsonl").write_text("legacy source\n")
    source_hash = hashlib.sha256((old_root / "validation.jsonl").read_bytes()).hexdigest()
    manifest_pin = save(old_root / "manifest.json", {"files": {"validation.jsonl": {
        "sha256": source_hash, "row_count": 7}}, "contract_routes": {"old": "route"}})
    manifest_pin["path"] = "legacy/manifest.json"
    old = {"evaluation_contract": "frozen", "model": {"identity": "same"},
           "test_panel": {"identity": "sealed"}, "generation": {"max_total_tokens": 8192},
           "gate": {"minimum": .95}, "tracking": {"project": "same"},
           "corpus": {"root": "legacy", "manifest_sha256": manifest_pin["sha256"],
                      "validation_sha256": source_hash, "validation_rows": 7}}
    old_pin = save(tmp_path / "previous.json", old)
    new = {**deepcopy(old), "previous_evaluation_config": old_pin,
           "catalog_validation": {"generation_scoring": False}, "frozen_evaluator_files": {},
           "legacy_generation_validation": {"corpus_manifest": manifest_pin,
               "validation_file": {"path": "legacy/validation.jsonl", "sha256": source_hash, "row_count": 7},
               "new_catalog_generation_scoring": False}}
    pin = save(tmp_path / "new.json", new)
    return tmp_path, old, new, {"stage": "s2", "generation_evaluation_config": pin}


def test_new_generation_config_keeps_exact_historical_population(generation_inputs):
    root, old, new, matrix = generation_inputs
    path, actual, frozen = evaluation.generation_config(matrix, "s2")
    assert path == root / "new.json" and actual == new and frozen == old
    manifest, digest, data, pin, routes = evaluation.legacy_validation_source(actual, frozen)
    assert manifest == root / "legacy/manifest.json" and data == root / "legacy/validation.jsonl"
    assert routes == {"old": "route"} and pin["row_count"] == 7


@pytest.mark.parametrize("field", ["evaluation_contract", "model", "test_panel", "generation", "gate", "tracking"])
def test_generation_override_cannot_change_frozen_semantics(generation_inputs, field):
    root, old, new, matrix = generation_inputs
    new[field] = {"changed": True}
    matrix["generation_evaluation_config"] = save(root / "new.json", new)
    with pytest.raises(ValueError, match="Frozen generation configuration changed"):
        evaluation.generation_config(matrix, "s2")


def test_catalog_generation_cannot_be_enabled_by_checkpoint_config(generation_inputs):
    root, old, new, matrix = generation_inputs
    new["catalog_validation"]["generation_scoring"] = True
    matrix["generation_evaluation_config"] = save(root / "new.json", new)
    with pytest.raises(ValueError, match="teacher-forced"):
        evaluation.generation_config(matrix, "s2")


@pytest.mark.parametrize("key,value", [("row_count", 8), ("sha256", "0" * 64)])
def test_generation_validation_rejects_new_population(generation_inputs, key, value):
    root, old, new, matrix = generation_inputs
    new["legacy_generation_validation"]["validation_file"][key] = value
    with pytest.raises(ValueError, match="frozen legacy population"):
        evaluation.legacy_validation_source(new, old)


def test_generation_validation_cannot_redirect_to_fresh_catalog_file(generation_inputs):
    root, old, new, matrix = generation_inputs
    new["legacy_generation_validation"]["validation_file"]["path"] = "fresh/validation.jsonl"
    with pytest.raises(ValueError, match="source path changed"):
        evaluation.legacy_validation_source(new, old)


def test_stage_configs_are_pinned_and_old_plans_keep_their_default(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    assert pipeline.stage_config({}, "s2") == tmp_path / "config/world_model_s2_model_comparison.json"
    pin = save(tmp_path / "matrix.json", {"stage": "s2"})
    plan = {"stage_configs": {"s2": pin}}
    assert pipeline.stage_config(plan, "s2") == tmp_path / "matrix.json"
    (tmp_path / "matrix.json").write_text("changed")
    with pytest.raises(ValueError, match="changed"):
        pipeline.stage_config(plan, "s2")


def test_external_parent_binds_export_and_passing_gate_metadata(tmp_path):
    export = tmp_path / "parent"
    export_pin = save(export / "comparison_export.json", {"stage": "s1"})
    gate = tmp_path / "gate.json"
    gate_pin = save(gate, {"passed": True})
    plan = {"curriculum_parents": {"oss120b-s2-full": {
        "export": str(export), "export_sha256": export_pin["sha256"],
        "validation_report": str(gate), "validation_sha256": gate_pin["sha256"]}}}
    assert pipeline.curriculum_parent(plan, "oss120b-s0-full", "s2") == (export, gate)
    gate.write_text("changed")
    with pytest.raises(ValueError, match="parent changed"):
        pipeline.curriculum_parent(plan, "oss120b-s0-full", "s2")
