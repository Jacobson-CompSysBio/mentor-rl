"""Minimal bounded requests beside byte-identical protected S2.2.1 anchors.

The source S2.2.9 trajectory must first pass its original source validator and
independent v2 plan. This additive contract changes only its literal user turn,
row identity, and explicit lineage marker. The protected counterpart is bound
to its frozen training inventory. No original validator or prompt bank changes.
"""

from copy import deepcopy
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from scripts.freeze_world_model_s2_baseline import Inputs
from .s2_case_specs_v2 import encoded, fingerprint, load_case_specs
from .s2_contrastive_v2 import validate_pair, validate_semantic_pair
from .s2_pair_requests_v2 import _bound_task, literal_task, row_wire
from .s2_production_identity import model_trace_sha256


ROOT = Path(__file__).resolve().parents[2]
VERSION = 'mentor-rl-s2-minimal-pair-request-v2'
MARKER = 'minimal_pair_request'
ANCHOR_CASE = 'S2.2.1'
PARTNER_CASE = 'S2.2.9'
PROPOSAL = {'dimension': 'complete_vs_bounded', 'selector': 'mode'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(raw):
    return hashlib.sha256(raw).hexdigest()


@lru_cache(maxsize=1)
def _frozen_anchors():
    """Load only pinned protected-training identity metadata, never answers."""
    inputs = Inputs(ROOT)
    bundle = load_case_specs()
    baseline, baseline_pin = inputs.json(bundle['baseline'])
    path = inputs.path(bundle['baseline']['path']).parent / 'protected_inventory.jsonl'
    pin = {'path': inputs.name(path), 'sha256': baseline['files']['protected_inventory.jsonl']['sha256']}
    inputs.verify(pin)
    anchors = {}
    with path.open() as stream:
        for line in stream:
            entry = json.loads(line)
            if entry['case_id'] == ANCHOR_CASE:
                require(entry['split'] == 'train' and entry['disposition'] == 'protected',
                        'minimal request anchor inventory has the wrong scope')
                require(entry['row_id'] not in anchors, 'duplicate protected anchor identity')
                anchors[entry['row_id']] = entry
    expected = next(case['baseline']['training_rows'] for case in bundle['cases'] if case['case_id'] == ANCHOR_CASE)
    require(len(anchors) == expected, 'protected anchor inventory is incomplete')
    inputs.assert_unchanged()
    return anchors, {'baseline': baseline_pin, 'protected_inventory': pin,
                     'baseline_id': baseline['baseline_id']}


def _anchor(anchor):
    require(isinstance(anchor, dict) and list(anchor) == ['row_id', 'messages', 'tools', 'metadata'],
            'protected anchor must be an ordinary ordered production row')
    meta = anchor['metadata']
    require(meta.get('catalog_case_id') == ANCHOR_CASE and meta.get('question_family') == 'S2.2'
            and meta.get('split') == 'train' and meta.get('mode') == 'complete'
            and meta.get('top_k') is None and meta.get('framing') == 'direct'
            and meta.get('request_template_index') == 2,
            'minimal request requires protected S2.2.1 complete template 2')
    inventory, proof = _frozen_anchors()
    frozen = inventory.get(anchor['row_id'])
    require(frozen is not None and _sha(row_wire(anchor)) == frozen['raw_row_sha256']
            and model_trace_sha256(anchor) == frozen['model_trace_sha256']
            and meta['split_unit'] == frozen['split_unit'], 'protected anchor differs from its exact frozen training bytes')
    return proof


def _inputs(source_row, plan_or_task, anchor):
    proof = _anchor(anchor)
    require(MARKER not in source_row['metadata'], 'minimal request overlays cannot be stacked')
    require(source_row['metadata'].get('catalog_case_id') == PARTNER_CASE,
            'minimal request partner must be editable S2.2.9')
    task = _bound_task(source_row, plan_or_task)
    request = task['request']
    bound = request.get('top_k')
    require(request.get('mode') == 'top_k' and type(bound) is int and bound > 0,
            'minimal bounded request needs its source-plan positive top_k')
    validate_semantic_pair(anchor, source_row, PROPOSAL, load_case_specs())
    return task, bound, proof


def minimal_user(anchor, bound):
    """Change two selection clauses; preserve every other literal character.

    The existing count sentence refers to the selected set. Explicitly qualify
    that count as bounded so it cannot request an unknown exhaustive total.
    ``top_k`` names the source contract's manifest-order prefix operation.
    """
    require(type(bound) is int and bound > 0, 'minimal request bound must be positive')
    user = anchor['messages'][2]['content']
    edits = [
        ('Find the full set of layers within ', f'Find the bounded set (top_k={bound}) of layers within '),
        ('Count those layers exactly and attach ', 'Count those layers exactly (bounded selection) and attach '),
    ]
    for before, after in edits:
        require(user.count(before) == 1, 'protected request lacks its unique frozen selection clause')
        user = user.replace(before, after, 1)
    return user, [{'before': before, 'after': after} for before, after in edits]


def _expected(source_row, task, anchor, bound):
    user, edits = minimal_user(anchor, bound)
    source_hash, anchor_hash = _sha(row_wire(source_row)), _sha(row_wire(anchor))
    task_hash = fingerprint(literal_task(task))
    marker = {'schema_version': VERSION, 'source_row_id': source_row['row_id'],
              'source_row_sha256': source_hash, 'anchor_row_id': anchor['row_id'],
              'anchor_row_sha256': anchor_hash, 'task_sha256': task_hash,
              'selector_edits_sha256': fingerprint(edits)}
    result = deepcopy(source_row)
    result['messages'][2]['content'] = user
    result['row_id'] = 's2pairmin_' + fingerprint([VERSION, source_hash, anchor_hash, task_hash, user])[:32]
    result['metadata'][MARKER] = marker
    return result, edits


def validate_request(actual, source_row, plan_task_or_plan, anchor):
    """Recheck source binding, frozen anchor, exact edits, and all other bytes."""
    task, bound, proof = _inputs(source_row, plan_task_or_plan, anchor)
    expected, edits = _expected(source_row, task, anchor, bound)
    require(row_wire(actual) == row_wire(expected),
            'minimal request changed fields beyond its exact selector edits, row ID, and lineage')
    pair = validate_pair(anchor, actual, PROPOSAL, load_case_specs())
    return {'schema_version': VERSION, 'valid': True, 'independent': True,
            'literal_task_verified': True, 'non_request_fields_unchanged': True,
            'protected_anchor_verified': True, 'protected_anchor_proof': proof,
            'source_row_sha256': _sha(row_wire(source_row)), 'anchor_row_sha256': _sha(row_wire(anchor)),
            'plan_task_sha256': fingerprint(task), 'task_sha256': fingerprint(literal_task(task)),
            'output_raw_sha256': _sha(row_wire(actual)), 'model_trace_sha256': model_trace_sha256(actual),
            'selector_edits': edits, 'pair_validation': pair,
            'source_row_json': row_wire(source_row).decode(), 'anchor_json': row_wire(anchor).decode(),
            'plan_task': deepcopy(task)}


def apply_request(source_adapted_partner, partner_plan, protected_anchor):
    """Author only the new editable partner; never mutate either input row."""
    task, bound, _ = _inputs(source_adapted_partner, partner_plan, protected_anchor)
    actual, _ = _expected(source_adapted_partner, task, protected_anchor, bound)
    return actual, validate_request(actual, source_adapted_partner, task, protected_anchor)
