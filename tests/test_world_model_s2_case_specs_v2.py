"""Structural case coverage, source pins, and rejection of misleading specs."""

from collections import Counter
from copy import deepcopy
import hashlib
import json

from jsonschema import Draft202012Validator
from jsonschema.exceptions import ValidationError
import pytest

from runtime.world_model import s2_case_specs_v2 as specs
from runtime.world_model.s2_conventions_v2 import CASE_IDS, VERSION as CONVENTIONS
from scripts.build_world_model_s2_case_specs import Observations, stream_profiles
from scripts.freeze_world_model_s2_baseline import Inputs


@pytest.fixture(scope='module')
def bundle():
    return json.loads(specs.SPEC_PATH.read_text())


def seal(document):
    document['bundle_id'] = specs.fingerprint({k: v for k, v in document.items() if k != 'bundle_id'})
    return document


def baseline_from(document):
    return {'cases': [deepcopy(c['baseline']) for c in document['cases']],
            'excluded_case_ids': [c['case_id'] for c in document['exclusions']],
            'baseline_id': document['baseline_id'], 'policy': document['release_policy'],
            'contract_routes': {key: value['contract_route'] for key, value in document['families'].items()}}


def test_all_approved_designs_are_accounted_for_with_protected_identity(bundle):
    specs.validate_case_specs(bundle, baseline=baseline_from(bundle), check_entrypoints=True)
    assert len(bundle['cases']) == 394
    assert Counter(c['disposition'] for c in bundle['cases']) == {'editable': 208, 'protected': 186}
    assert {c['case_id'] for c in bundle['exclusions']} == {
        'S2.4.25', 'S2.8.29', 'S2.8.30', 'S2.13.18', 'S2.13.21'}
    assert sum(c['baseline']['training_rows'] for c in bundle['cases'] if c['disposition'] == 'protected') == 95232
    assert {c['case_id'] for c in bundle['cases'] if c['convention_profile'] == CONVENTIONS} == set(CASE_IDS)
    for case in bundle['cases']:
        assert case['evidence']['requirements']
        assert case['execution']['reference_policy']
        assert case['execution']['production_adapter']
        assert case['execution']['observed_patterns_are_exhaustive'] is False
        assert len(case['baseline']['raw_rows_sha256']) == 64


def test_inferred_shapes_erase_values_and_cardinality_but_preserve_null_and_absence():
    first = {'gene_ids': ['ENSG00000000001'], 'weight': 0.25, 'rank': 1, 'optional': None}
    second = {'gene_ids': ['ENSG00000000009', 'ENSG00000000008'], 'weight': 0.8, 'rank': 900, 'optional': None}
    shape = specs.infer_shape(first)
    assert shape == specs.infer_shape(second)
    assert shape != specs.infer_shape({k: v for k, v in first.items() if k != 'optional'})
    text = json.dumps(shape)
    assert 'ENSG' not in text and 'const' not in text and 'enum' not in text
    assert 'minItems' not in text and 'maxItems' not in text
    Draft202012Validator(shape).validate(second)
    with pytest.raises(ValidationError):
        Draft202012Validator(shape).validate({**second, 'rank': '900'})
    shape['properties']['rank']['type'] = 'string'
    assert specs.infer_shape(first)['properties']['rank']['type'] == 'integer'


def test_dynamic_map_keys_and_empty_lists_do_not_invent_answer_members():
    first = {'ENSG00000000001': ['ENSG00000000002']}
    second = {'ENSG00000000003': ['ENSG00000000004', 'ENSG00000000005']}
    assert specs.infer_shape(first) == specs.infer_shape(second)
    assert 'ENSG' not in json.dumps(specs.infer_shape(first))
    empty = specs.infer_shape([])
    assert empty == {'type': 'array', 'items': {}, 'x-observed-empty-only': True}
    assert specs.infer_shape([True]) != specs.infer_shape([1])
    assert specs.infer_shape([None, 1, 'x']) == specs.infer_shape(['different', 4, None, 4])


@pytest.mark.parametrize('status,collection,expected', [
    ('error', {'complete': True}, 'failed'),
    ('ok', {'complete': True, 'mode': 'complete'}, 'complete'),
    ('ok', {'complete': False, 'mode': 'top_k'}, 'bounded'),
    ('ok', {'complete': False}, 'truncated'),
    ('ok', {}, 'not_declared'),
])
def test_evidence_flags_describe_visible_state_without_claiming_sufficiency(status, collection, expected):
    observation = {'operation': 'get_neighbors', 'status': status,
                   'arguments': {'cursor': 'previous'},
                   'result': {'collection': collection, 'present': None},
                   'provenance': {'graph': [{'graph_version': 'fixture'}]}}
    state = specs.evidence_state(observation, 'fixture')
    assert state['collection_state'] == expected
    assert state['graph_version_relation'] == 'matching'
    assert state['input_cursor_present'] is True
    assert state['visible_flags'] == {'present': None}
    observation['provenance']['graph'][0]['graph_version'] = 'stale'
    assert specs.evidence_state(observation, 'fixture')['graph_version_relation'] == 'different'


def test_contrast_candidates_stay_conditional_and_preserve_other_selectors():
    def case(case_id, mode, direction='out', framing='direct', decision='stop', variant='base'):
        return {'case_id': case_id, 'family': case_id.rsplit('.', 1)[0],
                'request': {'selector_values': {'mode': [mode], 'direction': [direction], 'framing': [framing]}},
                'completion': {'decision': decision}, 'binding': {'definition': {'variants': [variant]}}}
    cases = [case('S2.3.1', 'complete'), case('S2.3.2', 'top_k'), case('S2.4.1', 'top_k'),
             case('S2.3.3', 'top_k', direction='in'),
             case('S2.3.4', 'complete', framing='step', decision='continue'),
             case('S2.3.5', 'complete', framing='step', decision='defer'),
             case('S2.3.6', 'complete', framing='step', decision='continue', variant='different')]
    specs.contrastive_candidates(cases)
    bounded = next(c for c in cases[0]['contrastive_candidates'] if c['dimension'] == 'complete_vs_bounded')
    workflow = next(c for c in cases[0]['contrastive_candidates'] if c['dimension'] == 'standalone_vs_workflow')
    assert bounded['counterpart_case_ids'] == ['S2.3.2']
    assert workflow['counterpart_case_ids'] == ['S2.3.4']
    assert all(c['status'] == 'requires_fixture_validation' for c in cases[0]['contrastive_candidates'])


@pytest.mark.parametrize('mutation,message', [
    ('duplicate', 'duplicate retained'), ('classification', 'protected classification'),
    ('convention', 'convention profile'), ('variant', 'unreviewed generator variant'),
    ('completion', 'completion blocker'), ('result', 'result root fields'),
    ('counterpart', 'invalid contrast counterpart'), ('pin', 'missing baseline metadata pin'),
    ('tool', 'undeclared tool'), ('binding', 'legacy binding differs'),
])
def test_inconsistent_specs_fail_even_after_recomputing_bundle_identity(bundle, mutation, message):
    document = deepcopy(bundle)
    baseline = baseline_from(bundle)
    case = document['cases'][0]
    bindings = None
    if mutation == 'duplicate':
        document['cases'][-1] = deepcopy(case)
    elif mutation == 'classification':
        protected = next(c for c in document['cases'] if c['disposition'] == 'protected')
        editable = next(c for c in document['cases'] if c['disposition'] == 'editable')
        protected['disposition'], editable['disposition'] = 'editable', 'protected'
    elif mutation == 'convention':
        case['convention_profile'] = CONVENTIONS
    elif mutation == 'variant':
        case['request']['selector_values']['variant'] = ['unreviewed']
    elif mutation == 'completion':
        case['completion']['blocked_reason_required'] = not case['completion']['blocked_reason_required']
    elif mutation == 'result':
        case['result']['root_fields'].append('invented')
    elif mutation == 'counterpart':
        case = next(c for c in document['cases'] if c['contrastive_candidates'])
        case['contrastive_candidates'][0]['counterpart_case_ids'] = [document['exclusions'][0]['case_id']]
    elif mutation == 'pin':
        document['metadata_input_pins'] = [p for p in document['metadata_input_pins'] if p != document['baseline']]
    elif mutation == 'tool':
        case = next(c for c in document['cases'] if any(p['calls'] for p in c['execution']['patterns']))
        pattern = next(p for p in case['execution']['patterns'] if p['calls'])
        pattern['calls'][0]['tool'] = 'invented_tool'
        pattern['pattern_id'] = specs.fingerprint(pattern['calls'])
    elif mutation == 'binding':
        bindings = {c['case_id']: c['binding']['definition'] for c in bundle['cases']}
        case['binding']['definition']['generator'] = 'runtime.world_model.s2_3_corpus.build_row'
    with pytest.raises(specs.CaseSpecError, match=message):
        specs.validate_case_specs(seal(document), baseline=baseline, bindings=bindings)


def test_bundle_and_shape_content_hashes_are_enforced(bundle):
    document = deepcopy(bundle)
    document['cases'][0]['title'] += ' changed'
    with pytest.raises(specs.CaseSpecError, match='bundle identity'):
        specs.validate_case_specs(document)
    document = deepcopy(bundle)
    shape = next(iter(document['shape_definitions'].values()))
    shape['description'] = 'altered'
    with pytest.raises(specs.CaseSpecError, match='shape definition identity'):
        specs.validate_case_specs(seal(document))


def test_loader_checks_pins_without_opening_training_or_evaluator_bodies(bundle, tmp_path, monkeypatch):
    document = deepcopy(bundle)
    document['metadata_input_pins'] = []
    baseline = baseline_from(document)
    for name, value in [('baseline', baseline), ('convention_audit', {'audit': True}), ('release_policy', {'policy': True})]:
        path = tmp_path / (name + '.json')
        path.write_bytes(specs.encoded(value))
        pin = {'path': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        document[name] = pin
        document['metadata_input_pins'].append(pin)
    # Keep baseline policy identity consistent after replacing the fixture pins.
    baseline['policy'] = document['release_policy']
    path = tmp_path / document['baseline']['path']
    path.write_bytes(specs.encoded(baseline))
    document['baseline']['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    document['training_artifact']['path'] = 'nonexistent-train.jsonl'
    target = tmp_path / 'spec.json'
    target.write_bytes(specs.encoded(seal(document)))
    monkeypatch.setattr(specs, 'ROOT', tmp_path)
    loaded = specs.load_case_specs(target)
    assert loaded['bundle_id'] == document['bundle_id']
    (tmp_path / document['release_policy']['path']).write_text('altered')
    with pytest.raises(specs.CaseSpecError, match='input changed'):
        specs.load_case_specs(target)
    forbidden = tmp_path / 'data/world_model_v4/eval/answers.json'
    with pytest.raises(specs.CaseSpecError, match='evaluator path'):
        specs.load_case_specs(forbidden)


def test_case_lookup_returns_a_copy_and_refuses_excluded_designs(bundle):
    case_id = bundle['cases'][0]['case_id']
    case = specs.get_case_spec(bundle, case_id)
    case['request'].clear()
    assert specs.get_case_spec(bundle, case_id)['request']
    with pytest.raises(specs.CaseSpecError, match='excluded'):
        specs.get_case_spec(bundle, 'S2.4.25')
    with pytest.raises(specs.CaseSpecError, match='unknown'):
        specs.get_case_spec(bundle, 'S2.99.1')


def stream_fixture(tmp_path):
    row = {'row_id': 'fixture-protected', 'tools': [],
           'metadata': {'catalog_case_id': 'S2.1.1', 'question_family': 'S2.1', 'graph_version': 'fixture',
                        'tool_contract_version': 'fixture', 'system_prompt_sha256': 'a' * 64},
           'messages': [{'role': 'harness', 'content': '{"observations": []}'},
                        {'role': 'assistant', 'content': {'status': 'resolved', 'continuation_decision': 'stop',
                         'blocked_reason': None, 'result': {'count': 0}}}]}
    raws = [specs.encoded(row), b'opaque replay bytes are deliberately not JSON\n']
    inventory, offset = [], 0
    for index, raw in enumerate(raws):
        inventory.append({'line_number': index + 1, 'row_id': row['row_id'] if index == 0 else 'replay',
                          'case_id': 'S2.1.1' if index == 0 else 'S1', 'stage': 'S2' if index == 0 else 'S1',
                          'disposition': 'protected' if index == 0 else 'replay', 'byte_offset': offset,
                          'byte_length': len(raw), 'raw_row_sha256': hashlib.sha256(raw).hexdigest()})
        offset += len(raw)
    train = tmp_path / 'train.jsonl'
    train.write_bytes(b''.join(raws))
    path = tmp_path / 'inventory.jsonl'
    path.write_bytes(b''.join(specs.encoded(item) for item in inventory))
    from runtime.world_model.s2_production_adapter import tools_sha256
    baseline = {'contract_routes': {'S2.1': {'contract_version': 'fixture', 'system_prompt_sha256': 'a' * 64,
                                           'tools_sha256': tools_sha256([])}},
                'corpus_files': {'train.jsonl': {'sha256': hashlib.sha256(b''.join(raws)).hexdigest(),
                                               'row_count': 2, 'bytes': offset}},
                'counts': {'protected_rows': 1, 'replay_rows': 1},
                'cases': [{'case_id': 'S2.1.1', 'training_rows': 1,
                           'raw_rows_sha256': hashlib.sha256(hashlib.sha256(raws[0]).digest()).hexdigest()}]}
    return train, path, baseline


def test_stream_is_deterministic_and_verifies_protected_and_unparsed_replay(tmp_path):
    train, inventory, baseline = stream_fixture(tmp_path)
    outputs = []
    for name in ('first', 'second'):
        target = tmp_path / name
        target.mkdir()
        observed = Observations(['S2.1.1'])
        checks = stream_profiles(train, inventory, target, baseline, observed, Inputs(tmp_path), lambda message: None)
        assert checks['protected_rows_hash_verified'] == 1
        assert checks['replay_rows_hash_verified'] == 1
        outputs.append(((target / 'training_profiles.jsonl').read_bytes(), observed.cases))
    assert outputs[0] == outputs[1]


@pytest.mark.parametrize('alteration', ['training', 'inventory', 'case_hash'])
def test_stream_rejects_altered_inputs(tmp_path, alteration):
    train, inventory, baseline = stream_fixture(tmp_path)
    if alteration == 'training':
        train.write_bytes(train.read_bytes().replace(b'"count":0', b'"count":1'))
    elif alteration == 'inventory':
        inventory.write_bytes(inventory.read_bytes().replace(b'"byte_offset":0', b'"byte_offset":1'))
    else:
        baseline['cases'][0]['raw_rows_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='bytes differ|raw-row hashes differ'):
        stream_profiles(train, inventory, tmp_path, baseline, Observations(['S2.1.1']), Inputs(tmp_path), lambda message: None)
