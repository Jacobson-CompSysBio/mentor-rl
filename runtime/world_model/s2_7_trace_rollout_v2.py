"""Source-backed reasoning revisions for the twenty-three editable S2.7 types.

This additive family adapter retains approved diagnostic and exhausted-retry
result variants that differ from a successful shared-neighbor result. Targets are only
compared after execution; policies receive literal requests and visible evidence.
"""

from copy import deepcopy
from dataclasses import asdict
import json

from pathlib import Path
from .s2_7_corpus import load_build_contract
from .s1_prompt_banks import load_s2_prompt_banks
from .s2_2_identity import load_registry_context
from .s2_production_context_7_10 import prepare_context as prepare_production_context
from .s2_sources import load_source_view
from .s2_subgraphs import SubgraphIndex
from .s2_trace_policy_v2 import PublicGraph
from .s2_neighbors import NeighborRuntime
from .s2_audit_cases_7_10 import matches
from .s2_case_specs_v2 import encoded, fingerprint, get_case_spec
from .s2_production_context_7_10 import validate_row as validate_production_row
from .s2_trace_plan_v2 import (
    TraceTask, _interpretation, _identity_summary, _inventory, _outcome,
)
from .s2_trace_policy_v2 import decide
from .s2_trace_derivations_v2 import derivations
from .s2_trace_validation_source_v2 import SourceReplay, ValidationSource
from .s2_corpus import _failure


VERSION = 'mentor-rl-s2-7-trace-rollout-plan-v2'
CASE_IDS = tuple(f'S2.7.{number}' for number in (1,2,3,4,5,7,8,9,10,11,12,13,14,18,19,20,21,22,24,25,26,28,29))
CONTINUATION_TARGET = 'user-requested continuation (later operation unspecified)'
ROOT = Path(__file__).resolve().parents[2]
LITERAL_FIELDS = {'multiplex_id', 'layer_id', 'queries'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def literal_task(row):
    """Read only raw user roles, literal scope, and supplied observations."""
    require(isinstance(row, dict) and set(row) == {'row_id', 'messages', 'tools', 'metadata'}, 'ordinary production row required')
    meta, messages = row['metadata'], row['messages']
    require(meta.get('catalog_case_id') in CASE_IDS and meta.get('question_family') == 'S2.7'
            and meta.get('split') == 'train', 'only editable S2.7 training rows are accepted')
    require([item['role'] for item in messages[:3]] == ['system','harness','user'], 'literal harness/user prefix required')
    harness = json.loads(messages[1]['content'])
    require(set(harness) == {'active_graph','observations'}, 'unexpected harness shape')
    layer = meta['layer_id']
    if meta['variant'] == 'unknown_layer':
        # This exact raw input is present in every frozen diagnostic wording.
        require('TFs:missing_context' in messages[2]['content'], 'unknown layer is not a literal user input')
        layer = 'TFs:missing_context'
    genes, directions = meta['input_genes'], meta['directions']
    require(isinstance(genes,list) and len(genes) == len(directions) == 2, 'two literal roles required')
    request = {'multiplex_id': harness['active_graph']['multiplex_id'], 'layer_id': layer,
               'queries': [{'gene_id': gene, 'direction': direction} for gene,direction in zip(genes,directions)]}
    framing = meta['framing']
    require(framing in ('direct','step'), 'unknown request framing')
    return TraceTask(meta['catalog_case_id'], request, framing=framing,
                     workflow_target=CONTINUATION_TARGET if framing == 'step' else None, split='train'), deepcopy(harness['observations'])


def prepare_context(baseline, bundle):
    """Load full pinned native sources and validators without seed generation."""
    from scripts.freeze_world_model_s2_baseline import Inputs
    inputs = Inputs(ROOT)
    require({case['case_id'] for case in bundle['cases'] if case['family']=='S2.7' and case['disposition']=='editable'} == set(CASE_IDS), 'editable scope differs')
    pins = {pin['path']:pin for pin in bundle['metadata_input_pins']}
    inputs.verify(pins['runtime/world_model/s2_7_v1.json'])
    contract = load_build_contract(ROOT/'runtime/world_model/s2_7_v1.json')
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
    prepare_production_context(context,'S2.7')
    context['_rollout_public'] = PublicGraph.from_view(view)
    context['_rollout_source_replay'] = SourceReplay(ValidationSource(view, context['registry']))
    context['_rollout_plan_cache'] = {}
    context['_rollout_runtimes'] = {}
    context['_rollout_inputs'] = inputs
    context['rollout_stats'] = {'rows_adapted':0,'producer_compilations':0,'independent_validations':0,'cache_hits':0,'row_validations':0}
    inputs.assert_unchanged()
    return context


def _transport(row):
    return deepcopy(row['metadata']['transport'] or {'page_size':None,'disclose_total':True,'overlap':0,'empty_page_at':None})


def _faults(case):
    return {'get_neighbors': { 'S2.7.9':[None], 'S2.7.10':[1,False], 'S2.7.11':[1,0], 'S2.7.14':[None] }[case]} if case in ('S2.7.9','S2.7.10','S2.7.11','S2.7.14') else {}


def _runtime(context, transport):
    key = fingerprint(transport)
    if key not in context['_rollout_runtimes']:
        context['_rollout_runtimes'][key] = NeighborRuntime(context['view'], index=context['index'].native_index, **transport)
    return context['_rollout_runtimes'][key]


def _validate_source_row(row, context):
    validate_production_row(row, context)
    classified = dict(row)
    classified['_audit_source'] = context['_features'].for_row(row)
    require(matches(row['metadata']['catalog_case_id'], classified), 'row fails its approved S2.7 source predicate')
    context['rollout_stats']['row_validations'] += 1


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
        require(len(identities) == 1, 'a successful neighbor acquisition requires one original evidence label')
        labels.append(identities[0])
    return labels


def _arithmetic(task, public, records, proof):
    if proof.result is not None and proof.result['shared_neighbors']==[] and any(item['present_in_layer'] is False for item in proof.result['input_memberships']):
        # Authoritative layer absence checks every orientation even when only
        # one primitive acquisition is needed. The frozen arithmetic validator
        # explicitly accepts this empty-set basis; retain exact count operands.
        inputs=[{'source':'task','pointer':'','value':deepcopy(task)},
                {'source':'public_graph','pointer':'','value':public.to_dict()},
                *[{'source':record['record_id'],'pointer':'','value':deepcopy(record['observation'])} for record in records if record['observation']['status']!='error']]
        root={'operation':'reference_policy_execution','inputs':inputs,'parameters':{},'output':deepcopy(proof.result),'output_path':''}
        root['derivation_id']=fingerprint(root);nodes=[root]
        members=deepcopy(proof.result['shared_neighbors'])
        for path in ('/shared_neighbor_count','/collection/returned_count','/collection/total_count'):
            node={'operation':'list_length','inputs':[{'source':root['derivation_id'],'pointer':'/shared_neighbors','value':deepcopy(members)}],
                  'parameters':{},'output':len(members),'output_path':path}
            node['derivation_id']=fingerprint(node);nodes.append(node)
        return nodes
    nodes = list({node['derivation_id']:node for node in derivations(task, public, records, proof)}.values())
    # The frozen generic compiler selects native operands by raw query IDs.
    # Add explicit unions/intersection for registry-resolved literal symbols.
    if proof.result is None or any(node['operation']=='set_intersection' for node in nodes):
        return nodes
    if not any(binding['state']=='resolved' for binding in _identity_summary(task, [r['observation'] for r in records])):
        return nodes
    values = {node['derivation_id']:node['output'] for node in nodes}
    by_id = {record['record_id']:record['observation'] for record in records}
    native = []
    for node in nodes:
        if node['operation']!='unique_gene_ids': continue
        source = node['inputs'][0]['source']
        page = next((item for item in nodes if item['derivation_id']==source), None)
        record = by_id[page['inputs'][0]['source']] if page else by_id[source]
        native.append((record['arguments'],node['derivation_id']))
    def add(operation, sources):
        from .s2_trace_derivations_v2 import compute
        operands = [{'source':identity,'pointer':'','value':deepcopy(values[identity])} for identity in sources]
        node = {'operation':operation,'inputs':operands,'parameters':{},'output':compute(operation,[item['value'] for item in operands],{}),'output_path':None}
        node['derivation_id']=fingerprint(node);nodes.append(node);values[node['derivation_id']]=node['output']
        return node['derivation_id']
    roles=[]
    for query in proof.result['queries']:
        needed = ('in','out') if query['direction']=='both' else (query['direction'],)
        sources=[identity for args,identity in native if args['gene_id']==query['gene_id'] and args['direction'] in needed and args['layer_id']==proof.result['layer_id']]
        require(bool(sources), 'resolved role lacks native operands')
        roles.append(add('set_union',sources))
    intersection=add('set_intersection',roles)
    require(values[intersection]==proof.result['shared_neighbors'], 'native intersection differs from resolved result')
    return list({node['derivation_id']:node for node in nodes}.values())


def _union_containment(task,public,records,proof,nodes):
    if proof.result is None or any(item['present_in_layer'] is False for item in proof.result['input_memberships']):return nodes,None
    visible=[record['observation'] for record in records if record['observation']['status']!='error']
    checked={(q['gene_id'],q['direction']) for q in proof.result['coverage']['checked_queries']}
    for index,query in enumerate(proof.result['queries']):
        if query['direction']!='both' or all((query['gene_id'],direction) in checked for direction in ('in','out')):continue
        other=proof.result['queries'][1-index]
        needed=('in','out') if other['direction']=='both' else (other['direction'],)
        if not all((other['gene_id'],direction) in checked for direction in needed):continue
        for direction in ('in','out'):
            canonical=deepcopy(task);canonical['request']['queries'][index]['direction']=direction
            step=decide('S2.7',public,canonical['request'],canonical['options'],visible)
            if step.result is None or step.next_call is not None or step.issue_code or step.result['shared_neighbors']!=proof.result['shared_neighbors']:continue
            arithmetic=list({node['derivation_id']:node for node in derivations(canonical,public,records,step)}.values())
            intersection=next((node for node in arithmetic if node['operation']=='set_intersection'),None)
            if intersection is None:continue
            complete_members=intersection['inputs'][1-index]['value'];positive_members=intersection['inputs'][index]['value']
            if complete_members!=proof.result['shared_neighbors'] or not set(complete_members)<=set(positive_members):continue
            used=list(dict.fromkeys(fingerprint(o) for o in step.used))
            packet={'task':canonical,'result':deepcopy(step.result),'provenance':deepcopy(step.provenance),
                    'used_record_ids':used,'evidence_inventory':_inventory(records,used,public.graph_version),'derivations':arithmetic,
                    'basis':{'rule':'complete_set_contained_in_visible_subset_of_union','reduced_role':index,
                             'retained_direction':direction,'complete_other_members':deepcopy(complete_members),
                             'visible_retained_members':deepcopy(positive_members)}}
            return [],packet
    return nodes,None


def _empty_proof(task, public, records, proof, nodes):
    if proof.result is None or proof.result['shared_neighbors'] or any(item['present_in_layer'] is False for item in proof.result['input_memberships']) or any(node['operation']=='set_intersection' for node in nodes):
        return nodes,None
    # One complete empty role absorbs any defined second role. Prove the
    # empty native role separately; the original full semantics checks both
    # global prerequisites without acquiring an unnecessary other list.
    visible=[record['observation'] for record in records if record['observation']['status']!='error']
    for index,query in enumerate(proof.result['queries']):
        canonical=deepcopy(task);canonical['request']['queries']=[deepcopy(query),deepcopy(query)]
        step=decide('S2.7',public,canonical['request'],canonical['options'],visible)
        if step.result is None or step.next_call is not None or step.issue_code or step.result['shared_neighbors']:
            continue
        used=list(dict.fromkeys(fingerprint(o) for o in step.used))
        packet={'task':canonical,'result':deepcopy(step.result),'provenance':deepcopy(step.provenance),
                'used_record_ids':used,'evidence_inventory':_inventory(records,used,public.graph_version),
                'derivations':list({node['derivation_id']:node for node in derivations(canonical,public,records,step)}.values()),
                'basis':{'empty_role_index':index,'empty_query':deepcopy(query),
                         'rule':'empty_set_intersection_any_defined_set_is_empty',
                         'global_prerequisites':deepcopy(proof.result['input_memberships'])}}
        return [],packet
    return nodes,None


def _terminal(task, proof, decision, events):
    request = task['request']
    literal = {'genes':[q['gene_id'] for q in request['queries']], 'multiplex_id':request['multiplex_id'],
               'layer_id':request['layer_id'],'directions':[q['direction'] for q in request['queries']]}
    if decision['status']=='error':
        failure=events[-1]
        result={'failed_tool':failure['call']['name'],'error_code':failure['response']['error_code'],
                'arguments':deepcopy(failure['call']['arguments']),'partial_results':list(deepcopy(proof.used)),'coverage':deepcopy(proof.coverage)}
    elif proof.issue_code:
        result={'issue_code':proof.issue_code,'request':literal,'rejected_arguments':None,
                'partial_results':list(deepcopy(proof.used)),'coverage':deepcopy(proof.coverage)}
    else: result=deepcopy(proof.result)
    return {'status':decision['status'],'provenance':deepcopy(proof.provenance),'result':result,
            'continuation_decision':decision['kind'],'blocked_reason_required':decision['kind']=='defer'}


def compile_plan(task, observations, labels, context, bundle, *, transport):
    """Execute the source-blind reference policy with original acquisition IDs."""
    spec = get_case_spec(bundle, task.case_id)
    task_data = {**asdict(task), 'family': 'S2.7', 'answer_fields': spec['result']['root_fields']}
    public = context['_rollout_public']
    records = [{'record_id': fingerprint(observation), 'available_at': 0, 'origin': 'supplied',
                'observation': deepcopy(observation)} for observation in observations]
    supplied_record_ids = [record['record_id'] for record in records]
    records = list({record['record_id']:record for record in records}.values())
    events, turns, failures = [], [], 0
    faults = _faults(task.case_id)
    while True:
        visible = [record['observation'] for record in records if record['observation']['status'] != 'error']
        proof = decide('S2.7', public, task_data['request'], task_data['options'], visible)
        used = list(dict.fromkeys(fingerprint(observation) for observation in proof.used))
        decision = _outcome(task_data, proof, events[-1] if events else None, failures)
        call = proof.next_call if decision['kind'] in ('call', 'retry') else None
        index = len(turns)
        arithmetic = _arithmetic(task_data, public, records, proof)
        arithmetic,union_proof = _union_containment(task_data,public,records,proof,arithmetic)
        arithmetic,empty_proof = (arithmetic,None) if union_proof else _empty_proof(task_data,public,records,proof,arithmetic)
        turn = {'index': index, 'request_interpretation': _interpretation(task_data),
                'visible_record_ids': [record['record_id'] for record in records], 'used_record_ids': used,
                'identities': _identity_summary(task_data, visible),
                'evidence_inventory': _inventory(records, used, public.graph_version), 'policy_entrypoint': proof.entrypoint,
                'missing_work': {'next_call': deepcopy(call), 'coverage': deepcopy(proof.coverage),
                                 'issue_code': decision['reason_code'] if decision['status'] == 'error' else proof.issue_code},
                'result': deepcopy(proof.result), 'provenance': deepcopy(proof.provenance),
                'derivations': arithmetic, 'empty_set_proof':empty_proof, 'union_containment_proof':union_proof, 'decision': decision}
        turns.append(turn)
        if call is None:
            terminal = _terminal(task_data, proof, decision, events)
            break
        require(call['name']=='get_neighbors' and len(events)<len(labels), 'undeclared or unlabelled acquisition')
        identity=labels[len(events)]
        schedule=faults.get('get_neighbors',[])
        if len(events)<len(schedule) and schedule[len(events)] is not False:
            require(identity is None, 'failure cannot have acquisition evidence')
            response=_failure(schedule[len(events)])
        else:
            require(isinstance(identity,str) and identity.strip(), 'successful acquisition lacks original evidence label')
            response=_runtime(context,transport).get_neighbors(**call['arguments'],evidence_id=identity)
        observation = {'operation': call['name'], 'arguments': deepcopy(call['arguments']), **deepcopy(response)}
        record = {'record_id': fingerprint(observation), 'available_at': index + 1, 'origin': 'tool', 'observation': observation}
        records.append(record)
        events.append({'turn_index': index, 'call': deepcopy(call), 'response': deepcopy(response), 'record_id': record['record_id']})
        failures = failures + 1 if response['status'] == 'error' else 0
    require(len(events) == len(labels), 'source execution did not consume the declared acquisition labels')
    plan = {'schema_version': VERSION, 'case_id': task.case_id, 'case_spec_bundle_id': bundle['bundle_id'],
            'baseline_case_sha256': fingerprint(spec['baseline']), 'task': task_data,
            'public_graph': public.to_dict(), 'execution_source': deepcopy(context['_rollout_source_replay'].receipt),
            'records': records, 'turns': turns, 'tool_events': events, 'terminal': terminal,
            'acquisition_labels': deepcopy(labels), 'faults': faults, 'transport':deepcopy(transport), 'supplied_record_ids':supplied_record_ids}
    plan['plan_id'] = fingerprint(plan)
    return plan


def _bind_plan(plan, task, observations, labels, bundle, transport):
    spec = get_case_spec(bundle, task.case_id)
    expected = {**asdict(task), 'family': 'S2.7', 'answer_fields': spec['result']['root_fields']}
    require(encoded(plan['task']) == encoded(expected), 'cached rollout task differs from this literal request')
    supplied = [record['observation'] for record in plan['records'] if record['origin'] == 'supplied']
    require(plan['supplied_record_ids'] == [fingerprint(o) for o in observations] and encoded(supplied) == encoded(list({fingerprint(o):o for o in observations}.values()))
            and plan['acquisition_labels'] == labels and encoded(plan['transport'])==encoded(transport),
            'cached rollout context or acquisition labels differ from this row')


def adapt_row(row, context, bundle, *, plan=None):
    """Render every current assistant segment, preserving the entire trajectory."""
    from .s2_7_trace_validation_v2 import validate_rollout_plan
    from .s2_7_trace_render_v2 import render_plan, validate_render_plan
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
