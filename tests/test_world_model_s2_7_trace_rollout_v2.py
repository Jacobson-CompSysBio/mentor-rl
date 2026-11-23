"""Frozen S2.7 training rollout: source proofs, immutable targets, adversarial checks."""
from copy import deepcopy
from dataclasses import asdict
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import pytest

from runtime.world_model.s2_case_specs_v2 import load_case_specs, encoded, fingerprint
from runtime.world_model.s2_production_adapter import evaluation_target, tokenize_row
from runtime.world_model.s2_3_tokens import load_tokenizer, tokenize_trace
from scripts.freeze_world_model_s2_baseline import Inputs

ROOT=Path(__file__).resolve().parents[1]
BASELINE=ROOT/'data/world_model_v4/diagnostics/s2_v2_baseline/manifest.json'
CASES=tuple(f'S2.7.{n}' for n in (1,2,3,4,5,7,8,9,10,11,12,13,14,18,19,20,21,22,24,25,26,28,29))

@pytest.fixture(scope='module')
def adapter(): return importlib.import_module('runtime.world_model.s2_7_trace_rollout_v2')
@pytest.fixture(scope='module')
def validator(): return importlib.import_module('runtime.world_model.s2_7_trace_validation_v2')
@pytest.fixture(scope='module')
def renderer(): return importlib.import_module('runtime.world_model.s2_7_trace_render_v2')
@pytest.fixture(scope='module')
def baseline(): return json.loads(BASELINE.read_bytes())
@pytest.fixture(scope='module')
def bundle(): return load_case_specs()
@pytest.fixture(scope='module')
def inventory(baseline):
    inputs=Inputs(ROOT);path=BASELINE.parent/'train_inventory.jsonl'
    inputs.verify({'path':str(path),'sha256':baseline['files']['train_inventory.jsonl']['sha256']})
    rows=[x for line in path.open() if (x:=json.loads(line))['case_id'] in CASES]
    for case in baseline['cases']:
        if case['case_id'] not in CASES:continue
        selected=[x for x in rows if x['case_id']==case['case_id']]
        assert len(selected)==case['training_rows']==512
        assert hashlib.sha256(b''.join(bytes.fromhex(x['raw_row_sha256']) for x in selected)).hexdigest()==case['raw_rows_sha256']
    return rows
@pytest.fixture(scope='module')
def originals(adapter,baseline,inventory):
    result={}
    with ((ROOT/baseline['baseline_manifest']['path']).parent/'train.jsonl').open('rb') as stream:
        for record in inventory:
            stream.seek(record['byte_offset']);raw=stream.read(record['byte_length'])
            assert hashlib.sha256(raw).hexdigest()==record['raw_row_sha256']
            row=json.loads(raw);task,obs=adapter.literal_task(row)
            key=fingerprint({'task':asdict(task),'observations':obs,'acquisition_labels':adapter._acquisition_labels(row),'transport':adapter._transport(row)})
            result.setdefault(key,row)
    return result
@pytest.fixture(scope='module')
def context(adapter,baseline,bundle): return adapter.prepare_context(baseline,bundle)
@pytest.fixture(scope='module')
def adapted(adapter,originals,context,bundle): return {key:adapter.adapt_row(row,context,bundle) for key,row in originals.items()}
@pytest.fixture(scope='module')
def tokenizer(baseline): return load_tokenizer(baseline['tokenizer'])

def preserve(row):
    value=deepcopy(row)
    for message in value['messages']:
        if message['role']=='assistant':message.pop('thinking',None)
    return encoded(value)

def case_result(adapted,case): return next(x for x in adapted.values() if x['plan']['case_id']==case)
def reseal(plan): plan['plan_id']=fingerprint({k:v for k,v in plan.items() if k!='plan_id'});return plan


def test_exact_frozen_scope(inventory,bundle):
    assert len(inventory)==11776
    assert {x['case_id'] for x in inventory}==set(CASES)
    assert {x['case_id'] for x in bundle['cases'] if x['family']=='S2.7' and x['disposition']=='editable'}==set(CASES)
    assert len([x for x in bundle['cases'] if x['family']=='S2.7' and x['disposition']=='protected'])==6

def test_all_execution_groups_are_exercised(originals):
    assert len(originals)==225
    assert {row['metadata']['catalog_case_id'] for row in originals.values()}==set(CASES)

@pytest.mark.parametrize('case',CASES)
def test_each_case_preserves_all_non_thinking_fields(case,originals,adapted):
    for key,old in originals.items():
        if old['metadata']['catalog_case_id']!=case:continue
        result=adapted[key];new=result['row']
        assert preserve(new)==preserve(old)
        assert evaluation_target(old)==evaluation_target(new)
        assert result['validation']['valid'] and result['validation']['independent'] and result['validation']['source_verified']
        a=[m['thinking'] for m in old['messages'] if m['role']=='assistant'];b=[m['thinking'] for m in new['messages'] if m['role']=='assistant']
        assert len(a)==len(b) and all(x and x!=y for x,y in zip(b,a))

def test_every_complete_wire_fits_without_truncation(originals,adapted,baseline,tokenizer):
    sizes=[]
    for key,result in adapted.items():
        measured=tokenize_trace(result['row'],tokenizer)
        assert len(measured['input_ids'])<=8192, (result['row']['row_id'],result['plan']['case_id'],len(measured['input_ids']))
        wire=tokenize_row(result['row'],tokenizer,expected_split='train',contract_routes=baseline['contract_routes'])
        assert len(wire['input_ids'])<=8192 and sum(wire['completion_mask'])>0
        sizes.append(len(wire['input_ids']))
    assert min(sizes)>0

def test_literal_tasks_ignore_private_labels_and_targets(adapter,originals):
    for row in originals.values():
        task,obs=adapter.literal_task(row);other=deepcopy(row)
        for field in ('queries','neighbor_counts','shared_count','category','split_unit'):
            other['metadata'][field]={'private':'changed'}
        other['messages'][-1]['content']={'invented_target':True}
        after,observations=adapter.literal_task(other)
        assert asdict(task)==asdict(after) and observations==obs

def test_symbol_identities_have_native_intersection_operands(adapted):
    result=case_result(adapted,'S2.7.4');turn=result['plan']['turns'][-1]
    assert all(binding['state']=='resolved' and binding['registry_evidence_ids'] for binding in turn['identities'])
    assert any(node['operation']=='set_intersection' for node in turn['derivations'])

def test_stale_record_remains_visible_and_inapplicable(adapted):
    result=case_result(adapted,'S2.7.21');plan=result['plan']
    assert any(item['graph_version_relation']=='different' and not item['used_by_policy'] for item in plan['turns'][0]['evidence_inventory'])
    assert plan['tool_events']

def test_duplicate_context_is_retained_as_sequence(adapted):
    plans=[item['plan'] for item in adapted.values()]
    plan=next(p for p in plans if len(p['supplied_record_ids'])>len(set(p['supplied_record_ids'])))
    assert len(plan['records'])==len(set(plan['supplied_record_ids'])) and not plan['tool_events']

def test_bounded_containment_preserves_unchecked_queries(adapted):
    result=case_result(adapted,'S2.7.28');plan=result['plan'];turn=plan['turns'][-1]
    assert not plan['tool_events'] and turn['result']['shared_neighbors']
    assert turn['result']['coverage']['unchecked_queries']
    assert any(node['operation']=='set_intersection' for node in turn['derivations'])

def test_unknown_total_pages_are_exhausted(adapted):
    plan=next(x['plan'] for x in adapted.values() if x['plan']['case_id']=='S2.7.13' and x['plan']['transport']['disclose_total'] is False)
    assert any(event['call']['arguments']['cursor'] is not None for event in plan['tool_events'])
    assert all(event['response']['result']['collection']['total_count'] is None for event in plan['tool_events'])
    assert plan['terminal']['result']['collection']['complete'] is True

@pytest.mark.parametrize('case',('S2.7.9','S2.7.11','S2.7.14','S2.7.26'))
def test_unavailable_cases_defer_without_invented_empty_set(case,adapted):
    terminal=case_result(adapted,case)['plan']['terminal']
    assert terminal['continuation_decision']=='defer' and terminal['blocked_reason_required']
    assert 'shared_neighbors' not in terminal['result'] and 'shared_neighbor_count' not in terminal['result']

def test_retry_repeats_exact_call(adapted):
    plan=case_result(adapted,'S2.7.10')['plan']
    assert plan['tool_events'][0]['call']==plan['tool_events'][1]['call']
    assert plan['tool_events'][0]['response']['status']=='error'
    assert plan['tool_events'][1]['response']['status']=='resolved'
    assert plan['turns'][1]['decision']['kind']=='retry'

@pytest.mark.parametrize('mutation',('future','count','cursor','direction','evidence','decision','scope','retry','source','operand'))
def test_independent_checker_rejects_forged_prefixes(mutation,validator,context,bundle,adapted):
    case='S2.7.13' if mutation=='cursor' else 'S2.7.10' if mutation=='retry' else 'S2.7.1'
    plan=deepcopy(case_result(adapted,case)['plan'])
    if mutation=='future': plan['turns'][0]['visible_record_ids'].append(plan['records'][-1]['record_id'])
    elif mutation=='count':plan['turns'][-1]['result']['shared_neighbor_count']+=1
    elif mutation=='cursor':plan['tool_events'][1]['call']['arguments']['cursor']='forged'
    elif mutation=='direction':plan['task']['request']['queries'][0]['direction']='out'
    elif mutation=='evidence':plan['acquisition_labels'][0]='ev_forged'
    elif mutation=='decision':plan['turns'][-1]['decision']['kind']='continue'
    elif mutation=='scope':plan['task']['request']['layer_id']='TFs:brain'
    elif mutation=='retry':plan['faults']['get_neighbors']=[1,1]
    elif mutation=='source':plan['execution_source']['graphs'][0]['fixture_sha256']='0'*64
    else:
        node=next(node for node in plan['turns'][-1]['derivations'] if node['operation']=='set_intersection')
        node['inputs'][0]['value'].append('ENSG00000000000')
    with pytest.raises(ValueError):validator.validate_rollout_plan(reseal(plan),context,bundle)

@pytest.mark.parametrize('slot',('request','identities','evidence_inventory','missing_work','derivation','decision'))
def test_renderer_rejects_added_unchecked_prose(slot,renderer,adapted):
    result=case_result(adapted,'S2.7.1');slots=deepcopy(result['slots']);slots[-1][slot]+=' Invented claim.'
    with pytest.raises(ValueError):renderer.validate_render_plan(result['plan'],slots)

def test_validator_does_not_import_producer_or_renderer(validator):
    source=inspect.getsource(validator)
    assert 's2_7_trace_rollout_v2' not in source and 's2_7_trace_render_v2' not in source
    assert 's2_trace_policy_v2' not in source and 's2_trace_derivations_v2' not in source

def test_protected_or_heldout_rows_are_rejected(adapter,originals):
    row=deepcopy(next(iter(originals.values())));row['metadata']['catalog_case_id']='S2.7.6'
    with pytest.raises(ValueError):adapter.literal_task(row)
    row=deepcopy(next(iter(originals.values())));row['metadata']['split']='test'
    with pytest.raises(ValueError):adapter.literal_task(row)

def test_complete_empty_role_has_explicit_absorption_proof(adapted):
    packet=case_result(adapted,'S2.7.19')['plan']['turns'][-1]['empty_set_proof']
    assert packet is not None and packet['result']['shared_neighbors']==[]
    assert packet['basis']['rule']=='empty_set_intersection_any_defined_set_is_empty'
    assert all(item['present_in_multiplex'] is True for item in packet['basis']['global_prerequisites'])
    assert packet['derivations']

@pytest.mark.parametrize('mutation',('global_prerequisite','empty_query','canonical_task','canonical_count','missing_packet'))
def test_empty_set_equivalence_rejects_forged_or_missing_basis(mutation,validator,context,bundle,adapted):
    plan=deepcopy(case_result(adapted,'S2.7.19')['plan']);turn=plan['turns'][-1];packet=turn['empty_set_proof']
    if mutation=='global_prerequisite':packet['basis']['global_prerequisites'][0]['present_in_multiplex']=False
    elif mutation=='empty_query':packet['basis']['empty_query']['direction']='out'
    elif mutation=='canonical_task':packet['task']['request']['layer_id']='TFs:brain'
    elif mutation=='canonical_count':packet['result']['shared_neighbor_count']=1
    else:turn['empty_set_proof']=None
    with pytest.raises(ValueError):validator.validate_rollout_plan(reseal(plan),context,bundle)

def test_both_direction_containment_retains_unchecked_orientation(adapted):
    turn=next(turn for result in adapted.values() for turn in result['plan']['turns'] if turn['union_containment_proof'] is not None)
    packet=turn['union_containment_proof'];basis=packet['basis']
    assert set(basis['complete_other_members'])<=set(basis['visible_retained_members'])
    assert basis['complete_other_members']==turn['result']['shared_neighbors']
    assert turn['result']['coverage']['unchecked_queries']
    assert turn['result']['queries'][basis['reduced_role']]['direction']=='both'
    assert packet['task']['request']['queries'][basis['reduced_role']]['direction'] in ('in','out')

@pytest.mark.parametrize('mutation',('opposite_members','positive_members','role','direction','missing_packet'))
def test_union_containment_rejects_forged_or_missing_basis(mutation,validator,context,bundle,adapted):
    plan=deepcopy(next(result['plan'] for result in adapted.values() if any(turn['union_containment_proof'] is not None for turn in result['plan']['turns'])))
    turn=next(turn for turn in plan['turns'] if turn['union_containment_proof'] is not None);packet=turn['union_containment_proof']
    if mutation=='opposite_members':packet['basis']['complete_other_members'].append('ENSG00000000000')
    elif mutation=='positive_members':packet['basis']['visible_retained_members']=[]
    elif mutation=='role':packet['basis']['reduced_role']=1-packet['basis']['reduced_role']
    elif mutation=='direction':packet['basis']['retained_direction']='undirected'
    else:turn['union_containment_proof']=None
    with pytest.raises(ValueError):validator.validate_rollout_plan(reseal(plan),context,bundle)
