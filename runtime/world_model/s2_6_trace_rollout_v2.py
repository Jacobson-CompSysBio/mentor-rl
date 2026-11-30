"""Revise the three editable S2.6 reuse and local-prerequisite types.

Policies receive literal input roles and visible observations; all source
replay and target-preservation assertions stay outside that boundary.
"""

from copy import deepcopy
from dataclasses import asdict
import json

from pathlib import Path
from .s2_6_corpus import load_build_contract
from .s1_prompt_banks import load_s2_prompt_banks
from .s2_2_identity import load_registry_context
from .s2_production_cases_4_6 import prepare_context as prepare_production_context
from .s2_sources import load_source_view
from .s2_subgraphs import SubgraphIndex
from .s2_trace_policy_v2 import PublicGraph
from .s2_audit_cases_3_6 import matches
from .s2_case_specs_v2 import encoded, fingerprint, get_case_spec
from .s2_production_cases_4_6 import validate_row as validate_production_row
from .s2_trace_plan_v2 import (
    TraceTask, _interpretation, _identity_summary, _inventory, _outcome,
)
from .s2_trace_policy_v2 import decide
from .s2_trace_derivations_v2 import derivations
from .s2_trace_validation_source_v2 import SourceReplay, ValidationSource


VERSION = 'mentor-rl-s2-6-trace-rollout-plan-v2'
CASE_IDS = tuple(f'S2.6.{number}' for number in (9,18,20))
CONTINUATION_TARGET = 'user-requested continuation (later operation unspecified)'
ROOT = Path(__file__).resolve().parents[2]
LITERAL_FIELDS = {'multiplex_id','layer_id','gene_ids'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def literal_task(row):
    require(set(row)=={'row_id','messages','tools','metadata'},'ordinary production row required')
    meta,messages=row['metadata'],row['messages']
    require(meta.get('catalog_case_id') in CASE_IDS and meta.get('question_family')=='S2.6' and meta.get('split')=='train','only editable S2.6 training rows accepted')
    require([item['role'] for item in messages[:3]]==['system','harness','user'],'literal harness/user prefix required')
    harness=json.loads(messages[1]['content'])
    require(set(harness)=={'active_graph','observations'},'unexpected harness shape')
    layer=meta['layer_id']
    if meta['catalog_case_id']=='S2.6.18':
        require('TFs:missing_context' in messages[2]['content'],'unknown layer is not the literal user input')
        layer='TFs:missing_context'
    request={'multiplex_id':harness['active_graph']['multiplex_id'],'layer_id':layer,'gene_ids':deepcopy(meta['input_genes'])}
    framing=meta['framing'];require(framing in ('direct','step'),'unknown request framing')
    require(meta['batch_limit'] is None,'these approved types have no batch constraint')
    return TraceTask(meta['catalog_case_id'],request,options={'batch_limit':None},framing=framing,
                     workflow_target=CONTINUATION_TARGET if framing=='step' else None,split='train'),deepcopy(harness['observations'])

def prepare_context(baseline, bundle):
    """Load full pinned native sources and validators without seed generation."""
    from scripts.freeze_world_model_s2_baseline import Inputs
    inputs = Inputs(ROOT)
    require({case['case_id'] for case in bundle['cases'] if case['family']=='S2.6' and case['disposition']=='editable'} == set(CASE_IDS), 'editable scope differs')
    pins = {pin['path']:pin for pin in bundle['metadata_input_pins']}
    inputs.verify(pins['runtime/world_model/s2_6_v1.json'])
    contract = load_build_contract(ROOT/'runtime/world_model/s2_6_v1.json')
    source_pin = contract['source_manifest']
    inputs.verify(source_pin)
    source = next(item for item in baseline['source_views'] if item['manifest']['path']==source_pin['path'])
    require(source['manifest']['sha256']==source_pin['sha256'], 'source manifest differs')
    for pin in source['native_source_pins']:
        inputs.verify(pin)
    view = load_source_view(inputs.path(source_pin['path']))
    require(view.graph_version==source['graph_version'], 'native graph version differs')
    recipe,_ = inputs.json(baseline['recipe'])
    for key in ('prompt_bank','registry_index','request_bank'):
        if 'sha256' in contract[key]: inputs.verify(contract[key])
    context = {'view':view,'index':SubgraphIndex(view),'contract':contract,
               'bank':load_s2_prompt_banks(contract['prompt_bank']),
               'registry':load_registry_context(contract['registry_index']),'seed':recipe['seed']}
    prepare_production_context(context,'S2.6')
    context['_rollout_public'] = PublicGraph.from_view(view)
    context['_rollout_source_replay'] = SourceReplay(ValidationSource(view, context['registry']))
    context['_rollout_plan_cache'] = {}
    context['_rollout_runtimes'] = {}
    context['_rollout_inputs'] = inputs
    context['rollout_stats'] = {'rows_adapted':0,'producer_compilations':0,'independent_validations':0,'cache_hits':0,'row_validations':0}
    inputs.assert_unchanged()
    return context


def _transport(row):
    return {'page_size':None,'disclose_total':True,'overlap':0,'empty_page_at':None}

def _faults(case):
    return {}

def _validate_source_row(row, context):
    validate_production_row(row,context)
    require(matches(row['metadata']['catalog_case_id'],row),'row fails its approved S2.6 source predicate')
    context['rollout_stats']['row_validations']+=1

def _acquisition_labels(row):
    """Read acquisition names only; response facts never enter the policy."""
    labels = []
    for message in row['messages'][3:]:
        if message['role'] != 'tool':
            continue
        response = message['content']
        if response['status'] == 'error':
            labels.append(None)
            continue
        identities = [record['evidence_id'] for channel in ('registry', 'graph')
                      for record in response['provenance'][channel]]
        require(len(identities)<=1, 'atomic acquisition has multiple original evidence labels')
        labels.append(identities[0] if identities else None)
    return labels


def _policy(task,public,observations):
    return decide('S2.6',public,task['request'],task['options'],observations)

def _arithmetic(task,public,records,proof):
    return derivations(task,public,records,proof)

def _terminal(task,proof,decision,events):
    if proof.issue_code:
        literal=deepcopy(task['request']);literal['genes']=literal.pop('gene_ids')
        result={'issue_code':proof.issue_code,'request':literal,'rejected_arguments':None,'partial_results':list(deepcopy(proof.used))}
    else:result=deepcopy(proof.result)
    return {'status':decision['status'],'provenance':deepcopy(proof.provenance),'result':result,
            'continuation_decision':decision['kind'],'blocked_reason_required':decision['kind']=='defer'}

def compile_plan(task,observations,labels,context,bundle,*,transport):
    spec=get_case_spec(bundle,task.case_id)
    data={**asdict(task),'family':'S2.6','answer_fields':spec['result']['root_fields']}
    public=context['_rollout_public']
    records=list({fingerprint(observation):{'record_id':fingerprint(observation),'available_at':0,
                  'origin':'supplied','observation':deepcopy(observation)} for observation in observations}.values())
    proof=_policy(data,public,[record['observation'] for record in records])
    decision=_outcome(data,proof,None,0)
    require(proof.next_call is None and labels==[],'approved S2.6 reuse/diagnostic types cannot acquire new evidence')
    used=list(dict.fromkeys(fingerprint(observation) for observation in proof.used))
    turn={'index':0,'request_interpretation':_interpretation(data),'visible_record_ids':[record['record_id'] for record in records],
          'used_record_ids':used,'identities':_identity_summary(data,[record['observation'] for record in records]),
          'evidence_inventory':_inventory(records,used,public.graph_version),'policy_entrypoint':proof.entrypoint,
          'missing_work':{'next_call':None,'coverage':deepcopy(proof.coverage),'issue_code':proof.issue_code},
          'result':deepcopy(proof.result),'provenance':deepcopy(proof.provenance),
          'derivations':_arithmetic(data,public,records,proof),'decision':decision}
    plan={'schema_version':VERSION,'case_id':task.case_id,'case_spec_bundle_id':bundle['bundle_id'],
          'baseline_case_sha256':fingerprint(spec['baseline']),'task':data,'public_graph':public.to_dict(),
          'execution_source':deepcopy(context['_rollout_source_replay'].receipt),'records':records,'turns':[turn],
          'tool_events':[],'terminal':_terminal(data,proof,decision,[]),'acquisition_labels':[],
          'faults':{},'transport':deepcopy(transport),'supplied_record_ids':[fingerprint(observation) for observation in observations]}
    plan['plan_id']=fingerprint(plan)
    return plan

def _bind_plan(plan, task, observations, labels, bundle, transport):
    spec = get_case_spec(bundle, task.case_id)
    expected = {**asdict(task), 'family': 'S2.6', 'answer_fields': spec['result']['root_fields']}
    require(encoded(plan['task']) == encoded(expected), 'cached rollout task differs from this literal request')
    supplied = [record['observation'] for record in plan['records'] if record['origin'] == 'supplied']
    require(plan['supplied_record_ids'] == [fingerprint(o) for o in observations] and encoded(supplied) == encoded(list({fingerprint(o):o for o in observations}.values()))
            and plan['acquisition_labels'] == labels and encoded(plan['transport'])==encoded(transport),
            'cached rollout context or acquisition labels differ from this row')


def adapt_row(row, context, bundle, *, plan=None):
    """Render every current assistant segment, preserving the entire trajectory."""
    from .s2_6_trace_validation_v2 import validate_rollout_plan
    from .s2_6_trace_render_v2 import render_plan, validate_render_plan
    task, observations = literal_task(row)
    spec = get_case_spec(bundle, task.case_id)
    require(spec['disposition'] == 'editable', 'protected types cannot enter rollout authoring')
    _validate_source_row(row, context)
    labels = _acquisition_labels(row)
    transport = _transport(row)
    key = fingerprint({'task': asdict(task), 'observations': observations, 'acquisition_labels': labels, 'transport':transport})
    cache, stats = context['_rollout_plan_cache'], context['rollout_stats']
    if key not in cache:
        if plan is None:
            plan = compile_plan(task, observations, labels, context, bundle, transport=transport)
            stats['producer_compilations'] += 1
        _bind_plan(plan, task, observations, labels, bundle, transport)
        validation = validate_rollout_plan(plan, context, bundle)
        slots = render_plan(plan)
        validate_render_plan(plan, slots)
        stats['independent_validations'] += 1
        cache[key] = deepcopy({'plan': plan, 'slots': slots, 'validation': validation})
    else:
        stats['cache_hits'] += 1
        if plan is not None:
            require(encoded(plan) == encoded(cache[key]['plan']), 'caller plan differs from the independently validated cache')
    cached = cache[key]
    _bind_plan(cached['plan'], task, observations, labels, bundle, transport)
    terminal = cached['plan']['terminal']
    target = row['messages'][-1]['content']
    require(all(encoded(terminal[field]) == encoded(target[field]) for field in
                ('status', 'provenance', 'result', 'continuation_decision'))
            and terminal['blocked_reason_required'] == bool(target['blocked_reason']),
            'source execution changes an approved terminal target or blocker requirement')
    assistants = [index for index, message in enumerate(row['messages']) if message['role'] == 'assistant']
    require(len(assistants) == len(cached['slots']), 'rendered prefixes do not match current assistant segments')
    for event, index in zip(cached['plan']['tool_events'], assistants):
        require(encoded(row['messages'][index]['tool_call']) == encoded(event['call'])
                and encoded(row['messages'][index + 1]['content']) == encoded(event['response']),
                'source execution changes an original call or response')
    revised = deepcopy(row)
    for index, slots in zip(assistants, cached['slots']):
        require(isinstance(slots, dict) and all(isinstance(value, str) for value in slots.values()), 'renderer slots must be factual prose strings')
        revised['messages'][index]['thinking'] = '\n'.join(value for value in slots.values() if value)
        require(revised['messages'][index]['thinking'].strip(), 'renderer produced empty reasoning')
    preserved = deepcopy(revised)
    for index in assistants:
        preserved['messages'][index]['thinking'] = row['messages'][index]['thinking']
    require(encoded(preserved) == encoded(row), 'rollout changed a field outside current assistant thinking')
    _validate_source_row(revised, context)
    stats['rows_adapted'] += 1
    return {'row': revised, **deepcopy(cached)}
