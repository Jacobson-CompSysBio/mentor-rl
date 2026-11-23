"""Load and validate declarative S2 v2 case specifications.

Specifications describe reviewed case semantics and frozen training coverage.
Observed structures and call sequences do not replace source-backed family
validators or authorize new branches. This module does not generate traces.
"""

from collections import Counter
from collections.abc import Mapping
from copy import deepcopy
import hashlib
import importlib
import json
from functools import lru_cache
from pathlib import Path
import re

from .s2_conventions_v2 import CASE_IDS as CONVENTION_CASES, VERSION as CONVENTION_VERSION


ROOT = Path(__file__).resolve().parents[2]
VERSION = 'mentor-rl-s2-case-specs-v2'
SPEC_PATH = Path(__file__).with_suffix('.json')
SCHEMA_PATH = Path(__file__).with_name('s2_case_specs_v2.schema.json')
RENDERER_SLOTS = ['request', 'identities', 'evidence_inventory', 'missing_work', 'derivation', 'decision']
SELECTORS = ('mode', 'direction', 'edge_query', 'request_kind', 'question_kind', 'query_kind',
             'connectivity_kind', 'claim', 'truth_scope', 'graph_claim', 'graph_truth_scope',
             'require_all_in_layer', 'require_membership', 'membership_first', 'layer_family',
             'framing', 'variant', 'category', 'bucket', 'production_behavior')
REQUEST_FIELDS = ('request', 'gene_id', 'gene_ids', 'input_genes', 'layer_id', 'layer_scope',
                  'direction', 'edge_query', 'mode', 'top_k', 'cursor', 'request_kind',
                  'question_kind', 'query_kind', 'connectivity_kind', 'claim', 'subjects',
                  'truth_scope', 'statement', 'graph_claim', 'graph_truth_scope',
                  'require_all_in_layer', 'require_membership', 'membership_first', 'layer_family')
PLANNERS = {1: 'runtime.world_model.s2_1_production._proof',
            2: 'runtime.world_model.s2_2_corpus._remaining',
            **{n: f'runtime.world_model.s2_{n}_corpus._plan' for n in range(3, 14)}}
DERIVATIONS = dict(zip((f'S2.{n}' for n in range(1, 14)), (
    ['native_edge_copy', 'directionality_classification', 'boolean_quantifier'],
    ['native_edge_copy', 'supporting_layer_union', 'distinct_layer_count', 'coverage_partition'],
    ['native_neighbor_copy', 'page_union', 'list_length', 'rank_cutoff'],
    ['native_neighbor_copy', 'neighbor_union', 'support_regrouping', 'distinct_layer_count', 'page_union'],
    ['layer_membership_union', 'manifest_order_selection', 'page_union', 'list_length'],
    ['membership_partition', 'request_projection', 'page_union', 'list_length'],
    ['native_neighbor_copy', 'neighbor_intersection', 'page_union', 'list_length'],
    ['distinct_neighbor_union', 'degree_count', 'exact_rank', 'exact_threshold_comparison'],
    ['membership_partition', 'native_edge_projection', 'page_union', 'list_length'],
    ['membership_partition', 'induced_graph_proof', 'component_partition', 'list_length'],
    ['path_witness', 'path_length', 'search_coverage', 'scoped_claim_partition'],
    ['membership_classification', 'scoped_claim_partition'],
    ['native_edge_copy', 'ordered_subject_partition', 'scoped_claim_partition'],
)))
CONTRASTS = {
    'complete_vs_bounded': {'selectors': {'mode': ['complete', 'top_k']}},
    'existence_vs_exhaustive': {'selectors': {'mode': ['exists', 'complete'],
        'query_kind': ['any_direction', 'both_directions', 'directionality']}},
    'standalone_vs_workflow': {'selectors': {'framing': ['direct', 'step']}},
    'direction_and_representation': {'selectors': {
        'direction': ['in', 'out', 'undirected', 'incident', 'both', 'source_to_target'],
        'edge_query': ['any_direction', 'source_to_target', 'target_to_source', 'both_directions']}},
}
CONTRAST_VALIDATION = ['same_source_fixture_and_split', 'one_request_dimension_changes',
                       'both_reviewed_case_predicates', 'reference_policy_recomputes_targets',
                       'protected_partner_is_an_existing_unchanged_row']


class CaseSpecError(ValueError):
    """An incomplete, inconsistent, or changed case specification."""


def require(condition, message):
    if not condition:
        raise CaseSpecError(message)


def encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                       allow_nan=False) + '\n').encode()


def fingerprint(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def case_order(case):
    return tuple(map(int, case.split('.')[1:]))


def resolve_entrypoint(name):
    require(name.startswith(('runtime.world_model.', 'scripts.build_world_model_s2_production')),
            f'entrypoint is outside the S2 implementation: {name}')
    module, symbol = name.rsplit('.', 1)
    value = getattr(importlib.import_module(module), symbol, None)
    require(callable(value), f'unknown callable entrypoint: {name}')
    return value


def _shape_signature(value):
    if value is None:
        return ('null',)
    if isinstance(value, bool):
        return ('boolean',)
    if isinstance(value, int):
        return ('integer',)
    if isinstance(value, float):
        return ('number',)
    if isinstance(value, str):
        return ('string',)
    if isinstance(value, list):
        return ('array', frozenset(map(_shape_signature, value)))
    require(isinstance(value, Mapping), 'unsupported JSON value in shape inference')
    if value and any(not key.isidentifier() or re.fullmatch(r'ENSG[0-9]{11}', key) for key in value):
        return ('mapping', frozenset(map(_shape_signature, value.values())))
    return ('object', tuple((key, _shape_signature(value[key])) for key in sorted(value)))


@lru_cache(maxsize=8192)
def _shape_from_signature(signature):
    kind = signature[0]
    if kind not in ('array', 'mapping', 'object'):
        return {'type': kind}
    if kind == 'object':
        return {'type': 'object', 'properties': {key: _shape_from_signature(child) for key, child in signature[1]},
                'required': [key for key, _ in signature[1]], 'additionalProperties': False}
    items = sorted((_shape_from_signature(child) for child in signature[1]), key=encoded)
    if kind == 'array' and not items:
        return {'type': 'array', 'items': {}, 'x-observed-empty-only': True}
    child = items[0] if len(items) == 1 else {'anyOf': items}
    return {'type': 'array', 'items': child} if kind == 'array' else {
        'type': 'object', 'additionalProperties': child, 'propertyNames': {'type': 'string'}}


def infer_shape(value):
    """Infer structure only, without scalar values or sample-specific lengths."""
    return deepcopy(_shape_from_signature(_shape_signature(value)))


def request_view(row):
    """Project recorded metadata, preserving explicit nulls and missing fields."""
    return {key: row['metadata'][key] for key in REQUEST_FIELDS if key in row['metadata']}


def selector_values(row):
    meta, result = row['metadata'], row['messages'][-1]['content']['result']
    literal = meta.get('request') or result.get('request') or {}
    literal = literal if isinstance(literal, Mapping) else {}
    result_values = result if isinstance(result, Mapping) else {}
    values = {}
    for key in SELECTORS:
        value = meta.get(key, literal.get(key, result_values.get(key)))
        if value is None or isinstance(value, (bool, str)):
            if isinstance(value, str) and (':' in value or re.search(r'ENSG[0-9]{11}', value)):
                continue
            if key in meta or key in literal or key in result_values:
                values[key] = value
    scope = meta.get('layer_scope', literal.get('layer_scope'))
    if isinstance(scope, Mapping):
        values['scope_kind'] = scope.get('kind')
    directed = meta.get('directed', result_values.get('directed'))
    if isinstance(directed, bool):
        values['directed'] = directed
    return values


def evidence_state(observation, graph_version):
    """Describe visible transport/attribution flags, not evidence sufficiency."""
    result = observation.get('result') or {}
    collection = result.get('collection') or {}
    graph = observation.get('provenance', {}).get('graph') or []
    versions = {record.get('graph_version') for record in graph}
    state = ('failed' if observation['status'] == 'error' else
             'complete' if collection.get('complete') is True else
             'bounded' if collection.get('mode') == 'top_k' else
             'truncated' if collection.get('complete') is False else 'not_declared')
    return {'operation': observation['operation'], 'status': observation['status'],
            'collection_state': state, 'selection_mode': collection.get('mode'),
            'input_cursor_present': observation.get('arguments', {}).get('cursor') is not None,
            'next_cursor_present': collection.get('next_cursor') is not None,
            'total_count_known': collection.get('total_count') is not None,
            'graph_version_relation': 'unattributed' if not graph else 'matching' if versions == {graph_version} else 'different',
            'visible_flags': {key: result[key] for key in ('edge_exists', 'edge_exists_any_layer', 'path_found', 'present')
                              if key in result and (result[key] is None or isinstance(result[key], bool))}}


def contrastive_candidates(cases):
    """Find conservative selector-level candidates, never approved new answers."""
    preserved = {'mode', 'direction', 'edge_query', 'question_kind', 'request_kind', 'query_kind',
                 'claim', 'truth_scope', 'graph_claim', 'graph_truth_scope', 'scope_kind', 'directed'}
    for case in cases:
        candidates = []
        own = case['request']['selector_values']
        for axis, rule in CONTRASTS.items():
            if axis == 'standalone_vs_workflow' and case['completion']['decision'] == 'defer':
                continue
            for selector, vocabulary in rule['selectors'].items():
                own_values = {encoded(v) for v in own.get(selector, []) if v in vocabulary}
                if not own_values:
                    continue
                partners, alternatives = [], set()
                for other in cases:
                    if other['family'] != case['family'] or other['case_id'] == case['case_id']:
                        continue
                    if axis == 'standalone_vs_workflow' and other['completion']['decision'] == 'defer':
                        continue
                    theirs = other['request']['selector_values']
                    choices = {encoded(v) for v in theirs.get(selector, []) if v in vocabulary} - own_values
                    if not choices:
                        continue
                    compatible = all(not (key in own and key in theirs)
                                     or bool({encoded(v) for v in own[key]} & {encoded(v) for v in theirs[key]})
                                     for key in preserved - {selector})
                    if axis == 'standalone_vs_workflow':
                        compatible = compatible and bool(set(case['binding']['definition']['variants'])
                                                         & set(other['binding']['definition']['variants']))
                    if compatible:
                        partners.append(other['case_id'])
                        alternatives.update(choices)
                if partners:
                    candidates.append({'dimension': axis, 'selector': selector,
                        'alternative_values': [json.loads(v) for v in sorted(alternatives)],
                        'counterpart_case_ids': sorted(partners, key=case_order), 'status': 'requires_fixture_validation'})
        case['contrastive_candidates'] = candidates


@lru_cache(maxsize=1)
def _schema_validator():
    from jsonschema import Draft202012Validator
    schema = json.loads(SCHEMA_PATH.read_text())
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


@lru_cache(maxsize=8192)
def _check_shape(payload):
    from jsonschema import Draft202012Validator
    shape = json.loads(payload)

    def check_refs(value):
        if isinstance(value, dict):
            require(not {'$ref', '$dynamicRef'} & value.keys(), 'shape references are not permitted')
            for child in value.values():
                check_refs(child)
        elif isinstance(value, list):
            for child in value:
                check_refs(child)

    check_refs(shape)
    Draft202012Validator.check_schema(shape)


def validate_case_specs(document, *, baseline=None, catalog=None, bindings=None, check_entrypoints=False):
    errors = sorted(_schema_validator().iter_errors(document), key=lambda e: str(list(e.absolute_path)))
    require(not errors, f'case-spec schema: {errors[0].message}' if errors else '')
    require(fingerprint({k: v for k, v in document.items() if k != 'bundle_id'}) == document['bundle_id'],
            'case-spec bundle identity differs')
    cases = document['cases']
    by_id = {case['case_id']: case for case in cases}
    exclusions = {case['case_id']: case for case in document['exclusions']}
    require(len(by_id) == len(cases), 'duplicate retained case specification')
    require(len(exclusions) == len(document['exclusions']), 'duplicate exclusion record')
    require(not by_id.keys() & exclusions.keys(), 'excluded case also has a retained specification')
    require(len(cases) == 394 and len(exclusions) == 5, 'expected 394 retained specifications and five exclusions')
    require(Counter(c['disposition'] for c in cases) == {'editable': 208, 'protected': 186},
            'editable/protected specification counts differ')
    require(document['renderer_slots'] == RENDERER_SLOTS, 'renderer slots differ from v2 convention')
    require(document['derivation_profiles'] == DERIVATIONS, 'derivation profiles differ')
    require(document['contrastive_rules'] == {'dimensions': CONTRASTS, 'required_validation': CONTRAST_VALIDATION},
            'contrastive validation rules differ')
    pins = {pin['path']: pin for pin in document['metadata_input_pins']}
    require(len(pins) == len(document['metadata_input_pins']), 'duplicate metadata input pin')
    for name in ('baseline', 'convention_audit', 'release_policy'):
        require(pins.get(document[name]['path']) == document[name], f'missing {name} metadata pin')
    for shape_id, shape in document['shape_definitions'].items():
        require(shape_id.rsplit('_', 1)[1] == fingerprint(shape), 'shape definition identity differs')
        _check_shape(encoded(shape))
    for case in cases:
        case_id = case['case_id']
        require(case['family'] == case_id.rsplit('.', 1)[0], f'family differs: {case_id}')
        require(case['derivation_profile'] == case['family'], f'derivation profile differs: {case_id}')
        require(case['completion']['blocked_reason_required'] == (case['completion']['decision'] == 'defer'),
                f'completion blocker rule differs: {case_id}')
        require(case['completion']['framing'] == sorted(case['request']['selector_values'].get('framing', [])),
                f'completion framing differs: {case_id}')
        require(case['binding']['predicate'] == case['binding']['module'] + '.matches',
                f'case predicate binding differs: {case_id}')
        require(case['evidence']['requirements'] == case['binding']['definition']['requirements'],
                f'evidence requirements differ: {case_id}')
        expected_profile = CONVENTION_VERSION if case_id in CONVENTION_CASES else None
        require(case['convention_profile'] == expected_profile, f'convention profile differs: {case_id}')
        for variants in (case['request']['shape_variants'], case['result']['shape_variants']):
            require(sum(v['rows'] for v in variants) == case['baseline']['training_rows'], f'shape counts differ: {case_id}')
            require(len({v['shape_id'] for v in variants}) == len(variants), f'duplicate shape variant: {case_id}')
            require(all(v['shape_id'] in document['shape_definitions'] for v in variants), f'unknown shape: {case_id}')
        require(case['result']['catalog_shape_id'] in document['shape_definitions'], f'missing catalog result shape: {case_id}')
        for shape_id in [case['result']['catalog_shape_id'], *[v['shape_id'] for v in case['result']['shape_variants']]]:
            shape = document['shape_definitions'][shape_id]
            require(shape_id.startswith('result_') and shape.get('type') == 'object'
                    and sorted(shape.get('properties', {})) == case['result']['root_fields'],
                    f'result root fields differ: {case_id}')
        request_fields = set()
        for variant in case['request']['shape_variants']:
            shape = document['shape_definitions'][variant['shape_id']]
            require(variant['shape_id'].startswith('request_') and shape.get('type') == 'object',
                    f'request shape kind differs: {case_id}')
            request_fields.update(shape.get('properties', {}))
        require(sorted(request_fields) == case['request']['projection_fields'], f'request projection differs: {case_id}')
        for patterns, field in ((case['evidence']['patterns'], 'observations'), (case['execution']['patterns'], 'calls')):
            require(sum(p['rows'] for p in patterns) == case['baseline']['training_rows'], f'pattern counts differ: {case_id}')
            require(len({p['pattern_id'] for p in patterns}) == len(patterns), f'duplicate pattern: {case_id}')
            for pattern in patterns:
                require(pattern['pattern_id'] == fingerprint(pattern[field]), f'pattern identity differs: {case_id}')
        require(set(case['request']['selector_values'].get('variant', [])) <= set(case['binding']['definition']['variants']),
                f'unreviewed generator variant: {case_id}')
        for pattern in case['execution']['patterns']:
            for call in pattern['calls']:
                require(call['tool'] in document['families'][case['family']]['tool_names'], f'undeclared tool: {case_id}')
                require(call['argument_shape_id'].startswith('request_')
                        and call['argument_shape_id'] in document['shape_definitions'], f'unknown argument shape: {case_id}')
        for candidate in case['contrastive_candidates']:
            require(candidate['dimension'] in CONTRASTS, f'unknown contrast dimension: {case_id}')
            vocabulary = CONTRASTS[candidate['dimension']]['selectors'].get(candidate['selector'])
            require(vocabulary is not None and all(value in vocabulary for value in candidate['alternative_values']),
                    f'invalid contrast selector or values: {case_id}')
            require(not set(map(encoded, candidate['alternative_values']))
                    & set(map(encoded, case['request']['selector_values'].get(candidate['selector'], []))),
                    f'contrast does not change selector: {case_id}')
            require(all(partner in by_id and by_id[partner]['family'] == case['family'] and partner != case_id
                        for partner in candidate['counterpart_case_ids']), f'invalid contrast counterpart: {case_id}')
        if bindings is not None:
            require(case['binding']['definition'] == json.loads(json.dumps(bindings[case_id])), f'legacy binding differs: {case_id}')
        if check_entrypoints:
            for name in (case['binding']['definition']['generator'], case['binding']['predicate'],
                         case['execution']['reference_policy'], case['execution']['production_adapter'],
                         case['execution']['validator'], case['execution']['context_preparer']):
                if name is not None:
                    resolve_entrypoint(name)
    if baseline is not None:
        original = {case['case_id']: case for case in baseline['cases']}
        require(by_id.keys() == original.keys(), 'retained cases differ from frozen baseline')
        require(exclusions.keys() == set(baseline['excluded_case_ids']), 'exclusions differ from frozen baseline')
        require(document['baseline_id'] == baseline['baseline_id'], 'baseline identity differs')
        require(document['release_policy'] == baseline['policy'], 'release policy differs from baseline')
        require({family: value['contract_route'] for family, value in document['families'].items()}
                == baseline['contract_routes'], 'family contract routes differ from baseline')
        for case_id, spec in by_id.items():
            require(spec['baseline'] == original[case_id], f'baseline case identity differs: {case_id}')
            require(spec['disposition'] == original[case_id]['disposition'], f'protected classification differs: {case_id}')
    if catalog is not None:
        approved = {case.case_id: case for case in catalog}
        require(by_id.keys() | exclusions.keys() == approved.keys(), 'catalog coverage differs')
        for case_id, spec in by_id.items():
            case = approved[case_id]
            require(spec['title'] == case.title and spec['catalog_line'] == case.line
                    and spec['completion']['status'] == case.status
                    and spec['completion']['decision'] == case.continuation_decision,
                    f'approved catalog semantics differ: {case_id}')
    return document


def _safe_path(value):
    lexical = (ROOT / value).absolute()
    path = lexical.resolve()
    protected = ROOT / 'data/world_model_v4/eval'
    require(not lexical.is_relative_to(protected) and not path.is_relative_to(protected.resolve()),
            'protected evaluator path is forbidden')
    return path


def load_case_specs(path=SPEC_PATH, *, verify_inputs=True):
    """Load metadata only; full training scans belong to the build command."""
    document = json.loads(_safe_path(path).read_text())
    baseline = None
    if verify_inputs:
        for pin in document['metadata_input_pins']:
            require(hashlib.sha256(_safe_path(pin['path']).read_bytes()).hexdigest() == pin['sha256'],
                    f'case-spec input changed: {pin["path"]}')
        baseline = json.loads(_safe_path(document['baseline']['path']).read_text())
    return validate_case_specs(document, baseline=baseline)


def index_case_specs(document):
    return {case['case_id']: case for case in document['cases']}


def get_case_spec(document, case_id):
    by_id = index_case_specs(document)
    if case_id in by_id:
        return deepcopy(by_id[case_id])
    if any(case['case_id'] == case_id for case in document['exclusions']):
        raise CaseSpecError(f'{case_id} is excluded from this release')
    raise CaseSpecError(f'unknown case specification: {case_id}')
