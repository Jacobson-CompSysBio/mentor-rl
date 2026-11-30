"""Fixed, type-balanced validation panels for inexpensive training alarms.

These diagnostic panels never replace the complete promotion gate. Selection
depends only on frozen validation IDs, a fixed seed, and the native task type.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

from scripts.world_model_comparison_eval import (
    EvaluationPanel, ROOT, file_sha256, load_panel, stable_sha256,
)

ALARM_SEED = 900913
ROWS_PER_TYPE = {"s0": 8, "s1": 1, "s2": 1}
EXPECTED_TYPES = {"s0": 7, "s1": 65, "s2": 393}


@dataclass
class AlarmPanel(EvaluationPanel):
    # S1 nonces use original full-panel coordinates, even on this small subset.
    source_questions: dict = field(default_factory=dict)
    selection: dict = field(default_factory=dict)


def native_type(stage, question, answer):
    value = (answer["scoring_metadata"]["catalog_case_id"] if stage == "s2"
             else question["metadata"]["source_trace"])
    if not isinstance(value, str) or not value:
        raise ValueError("An alarm question lacks its native task type")
    return value


def family_name(question):
    return question["metadata"]["question_family"]


def selection_rank(record_id, native_type_id, seed=ALARM_SEED):
    return hashlib.sha256(f"{seed}\0{native_type_id}\0{record_id}".encode()).hexdigest()


def select_alarm_panel(source, *, expected_types=None):
    """Select immutable IDs while preserving full-panel relative row order."""
    if source.split != "validation" or source.stage not in ROWS_PER_TYPE:
        raise ValueError("Generation alarms use S0/S1/S2 validation only")
    grouped = defaultdict(list)
    for record_id, question in source.questions.items():
        grouped[native_type(source.stage, question, source.answers[record_id])].append(record_id)
    selected = set()
    for type_id, record_ids in grouped.items():
        count = ROWS_PER_TYPE[source.stage]
        if len(record_ids) < count:
            raise ValueError(f"Alarm type {type_id} has fewer than {count} validation rows")
        selected.update(sorted(record_ids, key=lambda key: (selection_rank(key, type_id), key))[:count])
    questions = {key: row for key, row in source.questions.items() if key in selected}
    if not questions:
        raise ValueError("An alarm panel cannot be empty")
    families = Counter(family_name(row) for row in questions.values())
    if set(families) != {family_name(row) for row in source.questions.values()}:
        raise ValueError("Alarm selection lost a validation family")
    expected = set(grouped) if expected_types is None else set(expected_types)
    if not set(grouped).issubset(expected):
        raise ValueError("Validation contains an unrecognized task type")
    selection = {
        "schema_version": "mentor-rl-comparison-validation-alarm-selection-v1",
        "stage": source.stage, "split": "validation", "seed": ALARM_SEED,
        "ranking": "sha256(seed NUL native_type NUL record_id), ascending",
        "rows_per_type": ROWS_PER_TYPE[source.stage], "selected_record_ids": list(questions),
        "type_count": len(grouped), "type_counts": {key: ROWS_PER_TYPE[source.stage] for key in sorted(grouped)},
        "family_counts": dict(sorted(families.items())), "unavailable_types": sorted(expected - set(grouped)),
        "source_panel_id": source.panel_id, "source_row_count": len(source.questions),
        "source_identity_sha256": stable_sha256(source.identity),
        "selector_sha256": file_sha256(Path(__file__)), "diagnostic_only": True,
    }
    panel_id = stable_sha256(selection)
    identity = dict(source.identity, schema_version="mentor-rl-comparison-validation-alarm-panel-v1",
        panel_id=panel_id, row_count=len(questions), source_panel_id=source.panel_id,
        source_row_count=len(source.questions), alarm_selection=selection, diagnostic_only=True)
    answers = {key: source.answers[key] for key in questions}
    return AlarmPanel(source.stage, source.split, questions, answers, identity,
        dict(source.settings), dict(source.gates), source.contract,
        {key: source.fixtures[key] for key in questions if key in source.fixtures}, source.runtime,
        source.questions, selection)


def load_alarm_panel(matrix, stage=None, *, expected_panel_sha256=None):
    """Load only validation; S0=56, S1=65, corrected S2=393 examples."""
    stage = stage or matrix.get("stage", "s0")
    source = load_panel(matrix, stage, "validation")
    expected_types = None
    if stage == "s2":
        baseline_path = ROOT / matrix["baseline_config"]
        if file_sha256(baseline_path) != matrix["baseline_config_sha256"]:
            raise ValueError("The alarm's source baseline changed")
        baseline = json.loads(baseline_path.read_text())
        manifest_path = ROOT / baseline["corpus"]["root"] / "manifest.json"
        if file_sha256(manifest_path) != baseline["corpus"]["manifest_sha256"]:
            raise ValueError("The alarm's S2 task catalog changed")
        # Metadata only; no training or sealed test records are opened here.
        expected_types = set(json.loads(manifest_path.read_text())["case_training_rows"])
    panel = select_alarm_panel(source, expected_types=expected_types)
    if panel.selection["type_count"] != EXPECTED_TYPES[stage]:
        raise ValueError("The frozen alarm's expected type coverage changed")
    if stage == "s2" and panel.selection["unavailable_types"] != ["S2.7.14"]:
        raise ValueError("Corrected S2 validation's unavailable type changed")
    if expected_panel_sha256 is not None and panel.panel_id != expected_panel_sha256:
        raise ValueError("The fixed generation alarm panel changed")
    return panel
