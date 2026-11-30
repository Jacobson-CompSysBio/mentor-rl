"""Frozen S2.10 training rollout: source proofs, immutable targets, adversarial checks."""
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
CASES=tuple(f'S2.10.{n}' for n in (2,4,5,6,8,13,14,18,19,20,21,22,25,26,27,28,31,32,33))

@pytest.fixture(scope='module')
def adapter(): return importlib.import_module('runtime.world_model.s2_10_trace_rollout_v2')
@pytest.fixture(scope='module')
def validator(): return importlib.import_module('runtime.world_model.s2_10_trace_validation_v2')
@pytest.fixture(scope='module')
def renderer(): return importlib.import_module('runtime.world_model.s2_10_trace_render_v2')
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


def test_frozen_scope(inventory,bundle):
    assert len(inventory)==19*512
    assert {x['case_id'] for x in inventory}==set(CASES)
    assert {x['case_id'] for x in bundle['cases'] if x['family']=='S2.10' and x['disposition']=='editable'}==set(CASES)
    assert len([x for x in bundle['cases'] if x['family']=='S2.10' and x['disposition']=='protected'])==15

def test_literal_groups_include_both_requested_question_kinds(originals):
    assert len(originals)>=140
    assert {r['metadata']['question_kind'] for r in originals.values()}=={'partition','single_component'}
    assert {r['metadata']['catalog_case_id'] for r in originals.values()}==set(CASES)

@pytest.mark.parametrize('case',CASES)
def test_revised_rows_preserve_every_non_thinking_field(case,originals,adapted):
    for key,old in originals.items():
        if old['metadata']['catalog_case_id']!=case:continue
        result=adapted[key];new=result['row']
        assert preserve(new)==preserve(old) and evaluation_target(new)==evaluation_target(old)
        assert result['validation']['valid'] and result['validation']['independent'] and result['validation']['source_verified']
        a=[m['thinking'] for m in old['messages'] if m['role']=='assistant'];b=[m['thinking'] for m in new['messages'] if m['role']=='assistant']
        assert len(a)==len(b) and all(x and x!=y for x,y in zip(b,a))

def test_complete_token_wires_fit_and_supervise_every_assistant(adapted,baseline,tokenizer):
    for result in adapted.values():
        measured=tokenize_trace(result['row'],tokenizer)
        assert len(measured['input_ids'])<=8192,(result['row']['row_id'],result['plan']['case_id'],len(measured['input_ids']))
        wire=tokenize_row(result['row'],tokenizer,expected_split='train',contract_routes=baseline['contract_routes'])
        assert len(wire['completion_mask'])==len(wire['input_ids']) and sum(wire['completion_mask'])>0

def test_literal_task_ignores_private_graph_labels_and_targets(adapter,originals):
    for row in originals.values():
        task,obs=adapter.literal_task(row);other=deepcopy(row)
        for field in ('gene_ids','connectivity_kind','category_counts','edge_count','components','component_count','component_sizes','single_component','isolated_count','loop_count','reciprocal_pairs','category','split_unit'):
            other['metadata'][field]={'private':'changed'}
        other['messages'][-1]['content']={'invented_target':True}
        actual,visible=adapter.literal_task(other)
        assert asdict(task)==asdict(actual) and obs==visible

def test_registry_context_is_bound_to_literal_symbols(adapted):
    plan=case_result(adapted,'S2.10.4')['plan']
    assert all(binding['state']=='resolved' and binding['registry_evidence_ids'] for binding in plan['turns'][0]['identities'])

def test_singleton_uses_membership_without_edge_call(adapted):
    plan=case_result(adapted,'S2.10.6')['plan']
    assert [event['call']['name'] for event in plan['tool_events']]==['get_nodes_by_layer']
    assert plan['terminal']['result']['layer_gene_count']<=1

def test_duplicate_inputs_keep_literal_order_and_deduplicate_only_domain(adapted):
    plan=case_result(adapted,'S2.10.8')['plan'];request=plan['task']['request']['gene_ids']
    assert len(request)>len(set(request))
    assert len(plan['terminal']['result']['coverage']['requested_gene_ids'])==len(set(request))

@pytest.mark.parametrize('case,kind',(('S2.10.13','weak'),('S2.10.14','strong')))
def test_connectivity_kind_stays_explicit(case,kind,adapted):
    plan=case_result(adapted,case)['plan']
    assert plan['terminal']['result']['connectivity_kind']==kind
    assert any(node['operation']=='component_partition' and node['parameters']['kind']==kind for node in plan['turns'][-1]['derivations'])

@pytest.mark.parametrize('case',('S2.10.18','S2.10.20'))
def test_partial_spanning_or_strong_witness_can_settle_partition(case,adapted):
    plan=case_result(adapted,case)['plan']
    assert not plan['tool_events'] and plan['terminal']['result']['component_count']==1
    assert any(r['observation']['result'].get('collection',{}).get('complete') is False for r in plan['records'])

def test_weak_witness_is_insufficient_for_requested_strong_partition(adapted):
    plan=case_result(adapted,'S2.10.21')['plan']
    assert plan['tool_events'] and plan['terminal']['result']['connectivity_kind']=='strong'

def test_external_bridge_is_removed_before_component_calculation(adapted):
    plan=case_result(adapted,'S2.10.22')['plan'];turn=plan['turns'][-1];members=set(turn['result']['layer_gene_ids'])
    node=next(n for n in turn['derivations'] if n['operation']=='visible_component_edges')
    assert all(set(pair)<=members for pair in node['output'])
    assert any(set(r['observation']['arguments'].get('gene_ids',[]))>members for r in plan['records'])

def test_negative_identity_acquisition_keeps_original_s1_envelope(adapted):
    plan=case_result(adapted,'S2.10.31')['plan'];event=plan['tool_events'][0]
    assert event['call']['name']=='lookup_human_gene_symbol' and event['response']['status']=='not_found'
    assert 'result' not in event['response'] and event['response']['candidate_gene_ids']==[]
    assert plan['terminal']['continuation_decision']=='defer' and 'components' not in plan['terminal']['result']

def test_stale_subgraph_is_preserved_but_not_reused(adapted):
    plan=case_result(adapted,'S2.10.32')['plan']
    assert any(item['graph_version_relation']=='different' and not item['used_by_policy'] for item in plan['turns'][0]['evidence_inventory'])
    assert plan['tool_events']

@pytest.mark.parametrize('case',('S2.10.26','S2.10.28','S2.10.33'))
def test_required_failures_and_membership_gate_defer(case,adapted):
    terminal=case_result(adapted,case)['plan']['terminal']
    assert terminal['continuation_decision']=='defer' and terminal['blocked_reason_required']
    assert 'components' not in terminal['result']

def test_projection_keeps_all_input_boolean_false_with_one_group(adapted):
    turn=next(turn for r in adapted.values() for turn in r['plan']['turns'] if turn['projection_proof'] is not None)
    assert len(turn['result']['components'])==1 and turn['result']['single_component'] is False
    assert turn['projection_proof']['result']['single_component'] is True
    assert turn['result']['components']==turn['projection_proof']['result']['components']
    assert turn['result']['not_in_layer_gene_ids'] or turn['result']['missing_gene_ids']

@pytest.mark.parametrize('mutation',('future','partition','count','kind','scope','evidence','retry','source','domain','single_component'))
def test_independent_checker_rejects_forged_plans(mutation,validator,context,bundle,adapted):
    case='S2.10.27' if mutation=='retry' else 'S2.10.13'
    plan=deepcopy(case_result(adapted,case)['plan']);turn=plan['turns'][-1]
    if mutation=='future':plan['turns'][0]['visible_record_ids'].append(plan['records'][-1]['record_id'])
    elif mutation=='partition':turn['result']['components']=[['ENSG00000000000']]
    elif mutation=='count':turn['result']['component_count']+=1
    elif mutation=='kind':plan['task']['request']['connectivity_kind']='strong'
    elif mutation=='scope':plan['task']['request']['layer_id']='TFs:cd4+t_cells'
    elif mutation=='evidence':plan['acquisition_labels'][0]='ev_forged'
    elif mutation=='retry':plan['faults']['induce_subgraph']=[1,1]
    elif mutation=='source':plan['execution_source']['graphs'][0]['fixture_sha256']='0'*64
    elif mutation=='domain':plan['task']['request']['gene_ids'].append('ENSG00000000000')
    else:turn['result']['single_component']=not turn['result']['single_component']
    with pytest.raises(ValueError):validator.validate_rollout_plan(reseal(plan),context,bundle)

@pytest.mark.parametrize('mutation',('domain','exclusions','partition','boolean','missing_packet'))
def test_projected_domain_proof_rejects_forgery(mutation,validator,context,bundle,adapted):
    plan=deepcopy(next(r['plan'] for r in adapted.values() if any(t['projection_proof'] is not None for t in r['plan']['turns'])))
    turn=next(t for t in plan['turns'] if t['projection_proof'] is not None);packet=turn['projection_proof']
    if mutation=='domain':packet['task']['request']['gene_ids'].append('ENSG00000000000')
    elif mutation=='exclusions':packet['basis']['excluded_layer_absent']=[]
    elif mutation=='partition':packet['result']['components']=[]
    elif mutation=='boolean':turn['result']['single_component']=True
    else:turn['projection_proof']=None
    with pytest.raises(ValueError):validator.validate_rollout_plan(reseal(plan),context,bundle)

@pytest.mark.parametrize('slot',('request','identities','evidence_inventory','missing_work','derivation','decision'))
def test_renderer_rejects_unchecked_prose(slot,renderer,adapted):
    result=case_result(adapted,'S2.10.13');slots=deepcopy(result['slots']);slots[-1][slot]+=' Unsupported extra claim.'
    with pytest.raises(ValueError):renderer.validate_render_plan(result['plan'],slots)

def test_independent_checker_has_no_producer_import(validator):
    source=inspect.getsource(validator)
    assert all(name not in source for name in ('s2_10_trace_rollout_v2','s2_10_trace_render_v2','s2_trace_policy_v2','s2_trace_derivations_v2'))
