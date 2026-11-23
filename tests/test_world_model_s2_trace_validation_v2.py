"""Independent source replay and rejection of self-consistent trace corruption."""

from copy import deepcopy
import ast
import hashlib
import importlib
import json
from pathlib import Path

import pytest

from runtime.world_model.s2_case_specs_v2 import SPEC_PATH
from runtime.world_model.s2_trace_fixtures_v2 import fixture_scenarios


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / 'data/world_model_v4/diagnostics/s2_v2_trace_plans'


def canonical(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False,
                       separators=(',', ':'), allow_nan=False) + '\n').encode()


def fingerprint(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def replace_string(value, old, new):
    if isinstance(value, dict):
        return {key: replace_string(child, old, new) for key, child in value.items()}
    if isinstance(value, list):
        return [replace_string(child, old, new) for child in value]
    return new if value == old else value


def seal(plan):
    """Reseal records/nodes as well as the envelope after coordinated mutations."""
    for index in range(len(plan['records'])):
        record = plan['records'][index]
        old, new = record['record_id'], fingerprint(record['observation'])
        if old != new:
            plan = replace_string(plan, old, new)
    for turn_index, turn in enumerate(plan['turns']):
        for node_index in range(len(turn['derivations'])):
            node = plan['turns'][turn_index]['derivations'][node_index]
            old = node['derivation_id']
            new = fingerprint({key: value for key, value in node.items() if key != 'derivation_id'})
            if old != new:
                plan = replace_string(plan, old, new)
    plan['plan_id'] = fingerprint({key: value for key, value in plan.items() if key != 'plan_id'})
    return plan


@pytest.fixture(scope='module')
def bundle():
    return json.loads(SPEC_PATH.read_text())


@pytest.fixture(scope='module')
def cases(bundle):
    with (EXAMPLES / 'plans.jsonl').open() as stream:
        plans = {row['fixture_name']: row['plan'] for row in map(json.loads, stream)}
    rendered = {name: [None] * len(plan['turns']) for name, plan in plans.items()}
    with (EXAMPLES / 'rendered_turns.jsonl').open() as stream:
        for row in map(json.loads, stream):
            assert rendered[row['fixture_name']][row['turn_index']] is None
            rendered[row['fixture_name']][row['turn_index']] = row['slots']
    sources = {row['name']: row['executor'] for row in fixture_scenarios(bundle)}
    assert set(plans) == set(sources)
    return {name: {'plan': plan, 'source': sources[name], 'rendered': rendered[name]} for name, plan in plans.items()}


@pytest.fixture(scope='module')
def validator():
    return importlib.import_module('runtime.world_model.s2_trace_validation_v2')


def validate(validator, case, bundle, *, plan=None, rendered=None):
    return validator.validate_plan(case['plan'] if plan is None else plan,
        bundle=bundle, source=case['source'], rendered_turns=case['rendered'] if rendered is None else rendered)


def rejected(validator, case, bundle, plan):
    with pytest.raises(validator.TraceValidationError) as caught:
        validator.validate_plan(seal(plan), bundle=bundle, source=case['source'])
    assert isinstance(caught.value.code, str) and caught.value.code
    assert str(caught.value).strip()
    return caught.value


def test_every_published_fixture_and_render_has_an_independent_source_proof(validator, cases, bundle):
    manifest = json.loads((EXAMPLES / 'manifest.json').read_text())
    assert len(cases) == manifest['example_count']
    turns = 0
    for name, case in cases.items():
        try:
            report = validate(validator, case, bundle)
        except ValueError as error:
            pytest.fail(f'{name}: {error}')
        assert report['valid'] is True and report['independent'] is True
        assert report['source_verified'] is True
        assert report['plan_id'] == case['plan']['plan_id']
        assert report['turn_count'] == len(case['plan']['turns'])
        turns += report['turn_count']
    assert turns == manifest['turn_count']
    assert {case['plan']['task']['family'] for case in cases.values()} == {f'S2.{n}' for n in range(1, 14)}


def test_validation_does_not_use_producer_policy_arithmetic_renderer_or_source_wrapper(validator, cases, bundle, monkeypatch):
    producer = importlib.import_module('runtime.world_model.s2_trace_plan_v2')
    policy = importlib.import_module('runtime.world_model.s2_trace_policy_v2')
    values = importlib.import_module('runtime.world_model.s2_trace_derivations_v2')
    tools = importlib.import_module('runtime.world_model.s2_trace_tools_v2')

    def forbidden(*args, **kwargs):
        raise AssertionError('independent validation called the Step 4 producer')

    for module, names in ((producer, ('build_trace_plan', 'validate_trace_plan', 'render_turn', 'decide', 'compute', 'derivations')),
                          (policy, ('decide',)), (values, ('compute', 'derivations')),
                          (tools.FixtureExecutor, ('execute', '_execute', 'verify_observation', 'observation'))):
        for name in names:
            monkeypatch.setattr(module, name, forbidden)
    for case in cases.values():
        assert validate(validator, case, bundle)['independent'] is True


def test_independent_validation_modules_do_not_capture_producer_function_aliases(validator):
    forbidden = {'s2_trace_plan_v2', 's2_trace_policy_v2', 's2_trace_derivations_v2', 's2_trace_tools_v2'}
    for path in Path(validator.__file__).parent.glob('s2_trace_validation*_v2.py'):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert (node.module or '').rsplit('.', 1)[-1] not in forbidden, path.name
            elif isinstance(node, ast.Import):
                assert not {alias.name.rsplit('.', 1)[-1] for alias in node.names} & forbidden, path.name


def test_a_matching_envelope_hash_does_not_replace_explicit_source_verification(validator, cases, bundle):
    with pytest.raises(validator.TraceValidationError) as caught:
        validator.validate_plan(cases['family_1_acquire']['plan'], bundle=bundle)
    assert caught.value.code == 'SOURCE_REQUIRED'


@pytest.mark.parametrize('mutation', ['future_visible', 'future_available', 'missing_visible', 'invented_evidence',
                                     'identity', 'scope', 'graph_version', 'call_direction', 'cursor',
                                     'result_variant', 'provenance', 'stop_early', 'policy_attribution', 'entrypoint'])
def test_independent_checks_reject_rehashed_visibility_scope_and_semantic_corruption(validator, cases, bundle, mutation):
    case = cases['symbol_context' if mutation == 'identity' else 'family_3_acquire']
    plan = deepcopy(case['plan'])
    terminal = plan['turns'][-1]
    if mutation == 'future_visible':
        plan['turns'][0]['visible_record_ids'].append(plan['records'][-1]['record_id'])
    elif mutation == 'future_available':
        plan['records'][-1]['available_at'] = 0
    elif mutation == 'missing_visible':
        terminal['visible_record_ids'].pop()
    elif mutation == 'invented_evidence':
        terminal['evidence_inventory'][0]['evidence_ids'] = ['ev_nonexistent']
    elif mutation == 'identity':
        terminal['identities'][0]['gene_id'] = 'ENSG00000000000'
    elif mutation == 'scope':
        terminal['request_interpretation']['scope']['layer_id'] = 'unregistered-layer'
    elif mutation == 'graph_version':
        plan['public_graph']['graph_version'] = fingerprint('an unrelated graph')
    elif mutation == 'call_direction':
        plan['tool_events'][0]['call']['arguments']['direction'] = 'out'
    elif mutation == 'cursor':
        plan['tool_events'][1]['call']['arguments']['cursor'] = 'invented-page-cursor'
    elif mutation == 'result_variant':
        del terminal['result']['neighbors']
    elif mutation == 'provenance':
        terminal['provenance']['graph'][0]['evidence_id'] = 'ev_nonexistent'
    elif mutation == 'stop_early':
        plan['turns'][0]['decision']['kind'] = 'stop'
    elif mutation == 'entrypoint':
        terminal['policy_entrypoint'] = 'unregistered.policy.that_did_not_execute'
    else:
        terminal['used_record_ids'] = []
    rejected(validator, case, bundle, plan)


def test_stale_source_observation_is_valid_context_but_cannot_justify_early_reuse(validator, cases, bundle):
    from runtime.world_model.s2_sources import GraphView
    from runtime.world_model.s2_trace_fixtures_v2 import source_fixture
    from runtime.world_model.s2_trace_plan_v2 import TraceTask, build_trace_plan, render_turn
    from runtime.world_model.s2_trace_tools_v2 import FixtureExecutor

    view, registry, _ = source_fixture()
    old = GraphView(view.multiplex_id, fingerprint(['old version', view.graph_version]), view.layers)
    source = FixtureExecutor(view, registry=registry, other_views=[old])
    literal = cases['family_1_acquire']['plan']['task']
    task = TraceTask(**{key: literal[key] for key in
                       ('case_id', 'request', 'options', 'framing', 'workflow_target', 'split')})
    saved = source.observation('get_edge', task.request, 'ev_old_trace_validation', graph_version=old.graph_version)
    plan = build_trace_plan(task, source, observations=[saved], bundle=bundle)
    assert len(plan['tool_events']) == 1
    assert plan['turns'][0]['evidence_inventory'][0]['graph_version_relation'] == 'different'
    assert plan['turns'][0]['evidence_inventory'][0]['used_by_policy'] is False
    rendered = [render_turn(plan, index) for index in range(len(plan['turns']))]
    assert validator.validate_plan(plan, bundle=bundle, source=source, rendered_turns=rendered)['valid'] is True

    forged = deepcopy(plan)
    early, terminal = forged['turns'][0], forged['turns'][-1]
    old_record = next(record for record in forged['records'] if record['origin'] == 'supplied')
    early['result'] = terminal['result']
    early['provenance'] = deepcopy(saved['provenance'])
    early['used_record_ids'] = [old_record['record_id']]
    early['evidence_inventory'][0]['retained_by_policy'] = True
    early['evidence_inventory'][0]['used_by_policy'] = True
    early['missing_work'] = terminal['missing_work']
    early['decision'] = terminal['decision']
    early['derivations'] = deepcopy(terminal['derivations'])
    for node in early['derivations']:
        node['inputs'] = [operand for operand in node['inputs']
                          if operand['source'] in {'task', 'public_graph', old_record['record_id']}]
    forged['records'], forged['tool_events'], forged['turns'] = [old_record], [], [early]
    with pytest.raises(validator.TraceValidationError) as caught:
        validator.validate_plan(seal(forged), bundle=bundle, source=source)
    assert caught.value.code


def test_self_consistent_bundle_and_plan_cannot_reclassify_a_pinned_question_type(validator, cases, bundle):
    case = cases['family_1_acquire']
    plan, altered = deepcopy(case['plan']), deepcopy(bundle)
    spec = next(spec for spec in altered['cases'] if spec['case_id'] == plan['case_id'])
    replacement = 'editable' if spec['disposition'] == 'protected' else 'protected'
    spec['disposition'] = plan['disposition'] = replacement
    altered['bundle_id'] = fingerprint({key: value for key, value in altered.items() if key != 'bundle_id'})
    plan['case_spec_bundle_id'] = altered['bundle_id']
    with pytest.raises(validator.TraceValidationError) as caught:
        validator.validate_plan(seal(plan), bundle=altered, source=case['source'])
    assert caught.value.code


@pytest.mark.parametrize('name,operation', [('native_degree_derivation', 'list_length'),
                                         ('family_7_acquire', 'set_intersection'),
                                         ('histogram_rank_derivation', 'rank_from_histogram'),
                                         ('histogram_rank_derivation', 'exact_percentile'),
                                         ('family_10_acquire', 'component_partition'),
                                         ('family_11_acquire', 'path_hop_count')])
def test_arithmetic_is_checked_from_operands_after_rehashing_derived_values(validator, cases, bundle, name, operation):
    case = cases[name]
    plan = deepcopy(case['plan'])
    node = next(node for node in plan['turns'][-1]['derivations'] if node['operation'] == operation)
    if isinstance(node['output'], bool):
        node['output'] = not node['output']
    elif isinstance(node['output'], (int, float)):
        node['output'] += 1
    elif isinstance(node['output'], list):
        node['output'] = [] if node['output'] else ['invented-member']
    else:
        node['output']['population_count'] += 1
    rejected(validator, case, bundle, plan)


@pytest.mark.parametrize('name', ['native_degree_derivation', 'family_7_acquire', 'family_10_acquire'])
def test_reference_policy_result_alone_cannot_certify_derived_counts(validator, cases, bundle, name):
    case = cases[name]
    plan = deepcopy(case['plan'])
    plan['turns'][-1]['derivations'] = [node for node in plan['turns'][-1]['derivations']
                                      if node['operation'] == 'reference_policy_execution']
    rejected(validator, case, bundle, plan)


def change_weights(value):
    if isinstance(value, dict):
        return {key: child + 1 if key == 'weight' and isinstance(child, (int, float))
                else change_weights(child) for key, child in value.items()}
    if isinstance(value, list):
        return [change_weights(child) for child in value]
    return value


def test_coordinated_source_result_inventory_and_derivation_forgery_fails_native_replay(validator, cases, bundle):
    case = cases['reuse_supplied_edge']
    plan = change_weights(deepcopy(case['plan']))
    assert plan != case['plan']
    # Every copy of the edge weight agrees; source tools are the independent witness.
    rejected(validator, case, bundle, plan)


def test_boolean_source_facts_cannot_be_relabelled_as_equal_integer_values(validator, cases, bundle):
    case = cases['reuse_supplied_edge']

    def relabel(value):
        if isinstance(value, dict):
            return {key: int(child) if key == 'edge_exists' and isinstance(child, bool)
                    else relabel(child) for key, child in value.items()}
        if isinstance(value, list):
            return [relabel(child) for child in value]
        return value

    plan = relabel(deepcopy(case['plan']))
    assert canonical(plan) != canonical(case['plan'])
    rejected(validator, case, bundle, plan)


@pytest.mark.parametrize('name,mutation', [('recovered_retry', 'retry_arguments'),
                                        ('recovered_retry', 'retry_allowance'),
                                        ('terminal_failure', 'failed_provenance'),
                                        ('workflow_continue', 'workflow_target'),
                                        ('missing_membership', 'missing_blocker')])
def test_transport_and_completion_reasons_require_their_actual_visible_prerequisites(validator, cases, bundle, name, mutation):
    case = cases[name]
    plan = deepcopy(case['plan'])
    if mutation == 'retry_arguments':
        plan['tool_events'][1]['call']['arguments']['gene_id'] = 'ENSG00000000000'
    elif mutation == 'retry_allowance':
        response = plan['tool_events'][0]['response']
        response['message'] = 'No retry was granted.'
    elif mutation == 'failed_provenance':
        plan['tool_events'][0]['response']['provenance']['graph'] = [{'evidence_id': 'ev_failed_support'}]
    elif mutation == 'workflow_target':
        plan['turns'][-1]['decision']['workflow_target'] = 'unrequested later step'
    else:
        plan['turns'][-1]['decision']['reason_code'] = 'STANDALONE_REQUEST_COMPLETE'
    rejected(validator, case, bundle, plan)


@pytest.mark.parametrize('slot', ['request', 'identities', 'evidence_inventory', 'missing_work', 'derivation', 'decision'])
def test_rendered_factual_slots_cannot_claim_values_absent_from_the_validated_record(validator, cases, bundle, slot):
    case = cases['native_degree_derivation']
    rendered = deepcopy(case['rendered'])
    rendered[-1][slot] += ' The invented evidence ev_future proves degree 987654321.'
    with pytest.raises(validator.TraceValidationError) as caught:
        validate(validator, case, bundle, rendered=rendered)
    assert caught.value.code


@pytest.mark.parametrize('split', ['validation', 'test', 'outer'])
def test_nontraining_plans_are_refused(validator, cases, bundle, split):
    case = cases['family_1_acquire']
    plan = deepcopy(case['plan'])
    plan['task']['split'] = split
    rejected(validator, case, bundle, plan)


def test_validation_opens_neither_corpus_bodies_nor_evaluator_artifacts(validator, cases, bundle, monkeypatch):
    original = Path.open

    def guarded(path, *args, **kwargs):
        resolved = str(path.resolve())
        assert '/data/world_model_v4/eval/' not in resolved
        assert not ('/data/world_model_v4/corpora/' in resolved and path.suffix == '.jsonl')
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', guarded)
    for case in cases.values():
        assert validate(validator, case, bundle)['valid'] is True


def directory_bytes(path):
    return {file.name: file.read_bytes() for file in path.iterdir() if file.is_file()}


def test_audit_publication_is_reproducible_rechecked_and_immutable(tmp_path):
    audit = importlib.import_module('scripts.audit_world_model_s2_trace_plans')
    first, second = tmp_path / 'first', tmp_path / 'second'
    report = audit.audit(input_dir=EXAMPLES, output_dir=first)
    assert report['valid'] is True and report['failure_count'] == 0
    assert audit.audit(input_dir=EXAMPLES, output_dir=second) == report
    assert audit.check(input_dir=EXAMPLES, output_dir=first) == report
    assert directory_bytes(first) == directory_bytes(second)
    manifest = first / 'manifest.json'
    original = manifest.read_bytes()
    altered = json.loads(original)
    altered['plan_count'] += 1
    altered['audit_id'] = fingerprint({key: value for key, value in altered.items() if key != 'audit_id'})
    manifest.write_bytes(canonical(altered))
    corrupted = manifest.read_bytes()
    with pytest.raises(ValueError):
        audit.check(input_dir=EXAMPLES, output_dir=first)
    with pytest.raises(ValueError):
        audit.audit(input_dir=EXAMPLES, output_dir=first)
    assert manifest.read_bytes() == corrupted


@pytest.mark.parametrize('which', ['input', 'output'])
def test_audit_rejects_protected_evaluator_aliases_before_opening_them(tmp_path, which):
    audit = importlib.import_module('scripts.audit_world_model_s2_trace_plans')
    alias = tmp_path / 'evaluator-alias'
    alias.symlink_to(ROOT / 'data/world_model_v4/eval', target_is_directory=True)
    arguments = {'input_dir': EXAMPLES, 'output_dir': tmp_path / 'output'}
    arguments['input_dir' if which == 'input' else 'output_dir'] = alias / 'forbidden'
    with pytest.raises(ValueError, match='protected|evaluator|forbidden'):
        audit.audit(**arguments)


@pytest.mark.parametrize('which', ['input', 'output'])
def test_audit_rejects_corpus_paths_and_prior_receipt_output(tmp_path, which):
    audit = importlib.import_module('scripts.audit_world_model_s2_trace_plans')
    arguments = {'input_dir': EXAMPLES, 'output_dir': tmp_path / 'output'}
    arguments['input_dir' if which == 'input' else 'output_dir'] = ROOT / 'data/world_model_v4/corpora'
    with pytest.raises(ValueError):
        audit.audit(**arguments)
    if which == 'output':
        with pytest.raises(ValueError):
            audit.audit(input_dir=EXAMPLES, output_dir=EXAMPLES)


@pytest.mark.parametrize('name', ['data/world_model_v4/eval_runs', 'dashboard', 'site_data', 'site'])
def test_audit_refuses_evaluator_and_dashboard_aliases_before_manifest_reads(tmp_path, name, monkeypatch):
    audit = importlib.import_module('scripts.audit_world_model_s2_trace_plans')
    alias = tmp_path / 'artifact-alias'
    alias.symlink_to(ROOT / name, target_is_directory=True)
    original = Path.open

    def guarded(path, *args, **kwargs):
        assert not path.resolve().is_relative_to((ROOT / name).resolve())
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', guarded)
    with pytest.raises(ValueError, match='forbidden'):
        audit.audit(input_dir=alias / 'missing', output_dir=tmp_path / 'output')
