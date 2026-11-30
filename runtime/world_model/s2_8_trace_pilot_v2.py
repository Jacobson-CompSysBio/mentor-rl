"""Bind the S2.8.16 training pilot to the frozen source and trace contracts.

Only current-turn assistant thinking changes. Sampling labels and structured
targets are checked for preservation, never supplied to the trace policy.
"""

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

from .s1_prompt_banks import load_s2_prompt_banks
from .s2_2_identity import load_registry_context
from .s2_8_corpus import load_build_contract
from .s2_audit_cases_7_10 import matches
from .s2_case_specs_v2 import RENDERER_SLOTS, encoded, fingerprint, get_case_spec
from .s2_production_context_7_10 import prepare_context as prepare_production_context
from .s2_production_context_7_10 import validate_row as validate_production_row
from .s2_sources import load_source_view
from .s2_subgraphs import SubgraphIndex
from .s2_trace_plan_v2 import TraceTask, build_trace_plan, render_turn
from .s2_trace_tools_v2 import FixtureExecutor
from .s2_trace_validation_v2 import validate_plan


ROOT = Path(__file__).resolve().parents[2]
CASE_ID = 'S2.8.16'
PILOT_VERSION = 'mentor-rl-s2-8-16-trace-pilot-v2'
_LITERAL_FIELDS = {'gene', 'multiplex_id', 'layer_scope', 'direction', 'request_kind', 'hub_policy'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def literal_task(row):
    """Extract only authored literal inputs and supplied observations.

    The metadata's degree, rank_support, membership, category, and source-group
    labels are deliberately absent from the task interface.
    """
    require(isinstance(row, dict) and set(row) == {'row_id', 'messages', 'tools', 'metadata'},
            'the pilot accepts an ordinary four-field production row')
    meta, messages = row['metadata'], row['messages']
    require(meta.get('catalog_case_id') == CASE_ID and meta.get('question_family') == 'S2.8',
            'the pilot is limited to S2.8.16')
    require(meta.get('split') == 'train', 'the pilot accepts frozen training rows only')
    require(len(messages) == 4 and [message['role'] for message in messages] == ['system', 'harness', 'user', 'assistant']
            and set(messages[-1]) == {'role', 'thinking', 'content'},
            'S2.8.16 requires its supplied-context standalone trajectory')
    request = deepcopy(meta['request'])
    require(set(request) == _LITERAL_FIELDS, 'literal request has missing or undeclared fields')
    require(request['request_kind'] == 'degree_only' and request['hub_policy'] is None,
            'S2.8.16 asks for degree alone')
    require(request['direction'] == 'incident', 'S2.8.16 retains its approved incident-union request')
    harness = json.loads(messages[1]['content'])
    require(set(harness) == {'active_graph', 'observations'} and isinstance(harness['observations'], list),
            'the pilot needs its explicit supplied evidence')
    arguments = {'gene_id': request.pop('gene'), **request}
    return TraceTask(CASE_ID, arguments, framing='direct', split='train'), deepcopy(harness['observations'])


def prepare_context(baseline, bundle):
    """Load the full pinned native view once; never generate held-out seeds."""
    from scripts.freeze_world_model_s2_baseline import Inputs
    inputs = Inputs(ROOT)
    spec = get_case_spec(bundle, CASE_ID)
    require(spec['disposition'] == 'editable' and spec['baseline']['training_rows'] == 512,
            'the pilot requires the frozen editable S2.8.16 baseline')
    pins = {pin['path']: pin for pin in bundle['metadata_input_pins']}
    contract_path = 'runtime/world_model/s2_8_v1.json'
    require(contract_path in pins, 'the frozen degree contract pin is missing')
    inputs.verify(pins[contract_path])
    contract = load_build_contract(ROOT / contract_path)
    source_pin = contract['source_manifest']
    inputs.verify(source_pin)
    source = next((entry for entry in baseline['source_views'] if entry['manifest']['path'] == source_pin['path']), None)
    require(source is not None and source['manifest']['sha256'] == source_pin['sha256'],
            'the pilot source view differs from the frozen baseline')
    view = load_source_view(inputs.path(source_pin['path']))
    require(view.graph_version == source['graph_version'], 'native graph version differs from the baseline')
    for pin in source['native_source_pins']:
        inputs.verify(pin)
    recipe, _ = inputs.json(baseline['recipe'])
    for key in ('prompt_bank', 'registry_index', 'request_bank'):
        pin = contract[key]
        if 'sha256' in pin:
            inputs.verify(pin)
    context = {'view': view, 'index': SubgraphIndex(view), 'contract': contract,
               'bank': load_s2_prompt_banks(contract['prompt_bank']),
               'registry': load_registry_context(contract['registry_index']), 'seed': recipe['seed']}
    # This prepares metadata/indices and wording banks only. Do not call
    # production_candidates: its historical seed loader scans every split.
    prepare_production_context(context, 'S2.8')
    context['_pilot_executor'] = FixtureExecutor(view, registry=context['registry'])
    context['_pilot_plan_cache'] = {}
    context['pilot_stats'] = {'rows_adapted': 0, 'producer_compilations': 0,
                              'independent_validations': 0, 'cache_hits': 0, 'row_validations': 0}
    context['_pilot_inputs'] = inputs
    inputs.assert_unchanged()
    return context


def _validate_source_row(row, context):
    """Use the unchanged effective production validator and approved predicate."""
    validate_production_row(row, context)
    classified = dict(row)
    classified['_audit_source'] = context['_features'].for_row(row)
    require(matches(CASE_ID, classified), 'row does not meet the approved S2.8.16 source predicate')
    context['pilot_stats']['row_validations'] += 1


def _bind_plan(plan, task, observations):
    expected_task = {**asdict(task), 'family': 'S2.8', 'answer_fields': plan['task']['answer_fields']}
    require(encoded(plan['task']) == encoded(expected_task), 'cached plan literal task differs from this row')
    supplied = [record['observation'] for record in plan['records'] if record['origin'] == 'supplied']
    require(encoded(supplied) == encoded(observations), 'cached plan supplied context differs from this row')
    require(len(plan['turns']) == 1 and not plan['tool_events'], 'S2.8.16 must answer its complete supplied union without a call')


def adapt_row(row, context, bundle, *, plan=None):
    """Render source-qualified current-turn thinking, with exact row preservation."""
    task, observations = literal_task(row)
    _validate_source_row(row, context)
    stats, cache = context['pilot_stats'], context['_pilot_plan_cache']
    key = fingerprint({'task': asdict(task), 'observations': observations})
    if key not in cache:
        if plan is None:
            plan = build_trace_plan(task, context['_pilot_executor'].fresh(), observations=observations, bundle=bundle)
            stats['producer_compilations'] += 1
        _bind_plan(plan, task, observations)
        slots = [render_turn(plan, index) for index in range(len(plan['turns']))]
        validation = validate_plan(plan, bundle=bundle, source=context['_pilot_executor'], rendered_turns=slots)
        stats['independent_validations'] += 1
        cache[key] = deepcopy({'plan': plan, 'slots': slots, 'validation': validation})
    else:
        stats['cache_hits'] += 1
        if plan is not None:
            require(encoded(plan) == encoded(cache[key]['plan']), 'supplied plan differs from the validated cached plan')
    cached = cache[key]
    _bind_plan(cached['plan'], task, observations)
    terminal = cached['plan']['turns'][-1]
    expected = row['messages'][-1]['content']
    # Targets participate only in this preservation assertion, after execution.
    require(encoded(terminal['result']) == encoded(expected['result'])
            and encoded(terminal['provenance']) == encoded(expected['provenance'])
            and terminal['decision']['status'] == expected['status']
            and terminal['decision']['kind'] == expected['continuation_decision']
            and expected['blocked_reason'] is None,
            'source execution changes the approved structured target or decision')
    revised = deepcopy(row)
    revised['messages'][-1]['thinking'] = '\n'.join(cached['slots'][0][slot] for slot in RENDERER_SLOTS if cached['slots'][0][slot])
    require(revised['messages'][-1]['thinking'].strip(), 'the renderer produced no current-turn reasoning')
    preserved = deepcopy(revised)
    preserved['messages'][-1]['thinking'] = row['messages'][-1]['thinking']
    require(encoded(preserved) == encoded(row), 'the pilot changed fields outside current-turn thinking')
    _validate_source_row(revised, context)
    stats['rows_adapted'] += 1
    return {'row': revised, **deepcopy(cached)}
