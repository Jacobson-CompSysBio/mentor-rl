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
    EvaluationPanel, ROOT, file_sha256, generation_config, load_panel, stable_sha256,
)

ALARM_SEED = 900913
ROWS_PER_TYPE = {"s0": 8, "s1": 1, "s2": 1, "s3": 1, "s4": 1}
EXPECTED_TYPES = {"s0": 7, "s1": 65, "s2": 393}
# S1 v11 adds six S1.5 context-ID types and trains S1.3.6 only.
EXPECTED_S1_TYPES_BY_CORPUS = {"v11": 70}


@dataclass
class AlarmPanel(EvaluationPanel):
    # S1 nonces use original full-panel coordinates, even on this small subset.
    source_questions: dict = field(default_factory=dict)
    selection: dict = field(default_factory=dict)


def native_type(stage, question, answer):
    value = (answer["scoring_metadata"]["catalog_case_id"] if stage in {"s2", "s3", "s4"}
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
        raise ValueError("Generation alarms require a supported validation panel")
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


def frozen_s2_alarm_panel(matrix):
    """Reuse the explicitly pinned historical alarm without selecting new rows."""
    from runtime.world_model.contract import load_contract
    from runtime.world_model.s2_validation_alarm_v3 import load_panel as load_frozen_panel, load_answers

    config_path, config, frozen = generation_config(matrix, 's2')
    if frozen is None:
        raise ValueError('A frozen S2 alarm requires a pinned generation configuration')
    alarm = config['validation_alarm']
    pin = alarm['panel_manifest']
    if set(pin) != {'path', 'sha256'}:
        raise ValueError('The frozen alarm requires an exact manifest reference')
    path = (ROOT / pin['path']).resolve()
    if not path.is_relative_to(ROOT) or path.name != 'manifest.json' or file_sha256(path) != pin['sha256']:
        raise ValueError('The frozen alarm manifest changed')
    manifest, source_questions, fixtures = load_frozen_panel(path.parent)
    answers = load_answers(path.parent, manifest)
    if (file_sha256(path) != pin['sha256'] or manifest['panel_id'] != alarm['panel_id']
            or manifest['rows'] != alarm['rows'] or manifest['test_gate'] is not False
            or alarm['warnings_stop_training'] is not False):
        raise ValueError('The frozen diagnostic alarm identity changed')
    questions = {row['row_id']: row for row in source_questions}
    if list(questions) != list(answers) or list(questions) != list(fixtures):
        raise ValueError('Frozen alarm question, answer, or fixture order changed')
    type_counts = Counter(native_type('s2', question, answers[key]) for key, question in questions.items())
    if len(type_counts) != manifest['types'] or set(type_counts.values()) != {manifest['rows_per_type']}:
        raise ValueError('The frozen alarm type inventory changed')
    files = {name: {'path': str((path.parent / name).relative_to(ROOT)), **details}
             for name, details in manifest['files'].items()}
    selection = {'schema_version': 'mentor-rl-comparison-frozen-validation-alarm-v1',
        'stage': 's2', 'split': 'validation', 'seed': manifest['generation_settings']['seed'],
        'selection_applied': False, 'selected_record_ids': list(questions),
        'rows_per_type': manifest['rows_per_type'], 'type_count': len(type_counts),
        'type_counts': dict(sorted(type_counts.items())),
        'family_counts': dict(sorted(Counter(family_name(row) for row in questions.values()).items())),
        'unavailable_types': [], 'source_panel_id': manifest['panel_id'],
        'source_row_count': manifest['rows'], 'source_frozen_panel': dict(pin),
        'source_identity_sha256': stable_sha256(manifest), 'diagnostic_only': True}
    identity = {'schema_version': 'mentor-rl-comparison-validation-alarm-panel-v1',
        'stage': 's2', 'split': 'validation', 'panel_id': manifest['panel_id'],
        'row_count': len(questions), 'row_ids_sha256': manifest['row_ids_sha256'],
        'source_panel_id': manifest['panel_id'], 'source_row_count': manifest['rows'],
        'evaluator_manifest': str(path), 'evaluator_manifest_sha256': pin['sha256'],
        'evaluation_contract': config['evaluation_contract'], 'generation_config_sha256': file_sha256(config_path),
        'questions_sha256': manifest['files']['questions.jsonl']['sha256'],
        'answer_key_sha256': manifest['files']['answers.jsonl']['sha256'],
        'tool_fixtures_sha256': manifest['files']['tool_fixtures.jsonl']['sha256'],
        'files': files, 'alarm_selection': selection, 'diagnostic_only': True,
        'promotion_eligible': False, 'selector_sha256': file_sha256(Path(__file__))}
    return AlarmPanel('s2', 'validation', questions, answers, identity,
        dict(manifest['generation_settings']), dict(config['gate']), load_contract(), fixtures,
        None, questions, selection)


def load_alarm_panel(matrix, stage=None, *, expected_panel_sha256=None):
    """Load an explicitly frozen alarm or retain the original type selector."""
    stage = stage or matrix.get("stage", "s0")
    lattice = stage == 's2' and matrix.get('lattice_promotion') is not None
    if stage == 's2' and matrix.get('generation_evaluation_config') is not None and not lattice:
        panel = frozen_s2_alarm_panel(matrix)
        if expected_panel_sha256 is not None and panel.panel_id != expected_panel_sha256:
            raise ValueError('The fixed generation alarm panel changed')
        return panel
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
        catalog = json.loads(manifest_path.read_text())
        expected_types = (set(catalog["splits"]["validation"]["case_rows"]) if lattice
                          else set(catalog["case_training_rows"]))
    if stage == "s3":
        from runtime.world_model.s3.sampling import CASES
        expected_types = set(CASES)
    if stage == "s4":
        from runtime.world_model.s4.seeds import TYPES
        expected_types = set(TYPES)
    panel = select_alarm_panel(source, expected_types=expected_types)
    expected_count = len(expected_types) if lattice or stage in {"s3", "s4"} else EXPECTED_TYPES[stage]
    if stage == "s1" and matrix.get("stage") == "s1":
        expected_count = EXPECTED_S1_TYPES_BY_CORPUS.get(matrix.get("corpus_version"), expected_count)
    if panel.selection["type_count"] != expected_count:
        raise ValueError("The frozen alarm's expected type coverage changed")
    if stage == "s2" and panel.selection["unavailable_types"] != ([] if lattice else ["S2.7.14"]):
        raise ValueError("The S2 validation alarm's unavailable types changed")
    if expected_panel_sha256 is not None and panel.panel_id != expected_panel_sha256:
        raise ValueError("The fixed generation alarm panel changed")
    return panel
