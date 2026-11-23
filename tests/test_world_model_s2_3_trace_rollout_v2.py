"""Frozen S2.3 training rollout: source proofs, immutable targets, adversarial checks."""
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
CASES=tuple(f'S2.3.{n}' for n in (4,8,18,22,23))

@pytest.fixture(scope='module')
def adapter(): return importlib.import_module('runtime.world_model.s2_3_trace_rollout_v2')
@pytest.fixture(scope='module')
def validator(): return importlib.import_module('runtime.world_model.s2_3_trace_validation_v2')
@pytest.fixture(scope='module')
def renderer(): return importlib.import_module('runtime.world_model.s2_3_trace_render_v2')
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
    assert len(inventory)==5*512
    assert {x['case_id'] for x in inventory}==set(CASES)
    assert {x['case_id'] for x in bundle['cases'] if x['family']=='S2.3' and x['disposition']=='editable'}==set(CASES)
    assert len([x for x in bundle['cases'] if x['family']=='S2.3' and x['disposition']=='protected'])==20

@pytest.mark.parametrize('case',CASES)
def test_each_type_preserves_all_non_thinking_fields(case,originals,adapted):
    for key,old in originals.items():
        if old['metadata']['catalog_case_id']!=case:continue
        result=adapted[key];new=result['row']
        assert preserve(new)==preserve(old) and evaluation_target(new)==evaluation_target(old)
        assert result['validation']['valid'] and result['validation']['independent'] and result['validation']['source_verified']
        a=[m['thinking'] for m in old['messages'] if m['role']=='assistant'];b=[m['thinking'] for m in new['messages'] if m['role']=='assistant']
        assert len(a)==len(b) and all(x and x!=y for x,y in zip(b,a))

def test_all_model_wires_fit_without_truncation(adapted,baseline,tokenizer):
    for result in adapted.values():
        measured=tokenize_trace(result['row'],tokenizer)
        assert len(measured['input_ids'])<=8192,(result['row']['row_id'],result['plan']['case_id'],len(measured['input_ids']))
        wire=tokenize_row(result['row'],tokenizer,expected_split='train',contract_routes=baseline['contract_routes'])
        assert len(wire['completion_mask'])==len(wire['input_ids']) and sum(wire['completion_mask'])>0

def test_task_depends_only_on_literal_fields(adapter,originals):
    for row in originals.values():
        expected,obs=adapter.literal_task(row);other=deepcopy(row)
        for field in ('gene_id','category','neighbor_counts','split_unit'):
            other['metadata'][field]={'private':'changed'}
        other['messages'][-1]['content']={'invented_target':True}
        actual,visible=adapter.literal_task(other)
        assert asdict(expected)==asdict(actual) and obs==visible

def test_symbol_context_resolves_without_redundant_lookup(adapted):
    for result in adapted.values():
        plan=result['plan']
        if plan['case_id']!='S2.3.4':continue
        assert plan['turns'][0]['identities'][0]['state']=='resolved'
        assert plan['turns'][0]['identities'][0]['registry_evidence_ids']
        assert [event['call']['name'] for event in plan['tool_events']]==['get_neighbors']
        assert plan['tool_events'][0]['call']['arguments']['gene_id']==plan['terminal']['result']['gene_id']

def test_saved_native_context_is_reused(adapted):
    plan=case_result(adapted,'S2.3.8')['plan']
    assert not plan['tool_events'] and plan['turns'][0]['used_record_ids']
    assert all(record['origin']=='supplied' for record in plan['records'])

def test_bounded_tie_does_not_expand_or_become_exhaustive(adapted):
    for result in adapted.values():
        plan=result['plan']
        if plan['case_id']!='S2.3.18':continue
        answer=plan['terminal']['result'];request=plan['task']['request']
        assert len(answer['neighbors'])==request['top_k']
        assert answer['collection']['complete'] is False
        assert answer['collection']['total_count']>answer['collection']['returned_count']
        assert answer['neighbors']==sorted(answer['neighbors'],key=lambda row:(-row['weight'],row['gene_id']))

def test_compound_failure_preserves_incoming_and_unchecked_outgoing(adapted):
    for result in adapted.values():
        plan=result['plan']
        if plan['case_id']!='S2.3.22':continue
        events=plan['tool_events'];terminal=plan['terminal']
        assert [event['call']['arguments']['direction'] for event in events]==['in','out']
        assert events[0]['response']['status']=='resolved' and events[1]['response']['status']=='error'
        assert terminal['continuation_decision']=='defer' and terminal['status']=='error'
        assert terminal['result']['coverage']['checked_directions']==['in']
        assert terminal['result']['coverage']['unchecked_directions']==['out']
        assert len(terminal['result']['partial_results'])==1
        assert terminal['result']['partial_results'][0]['arguments']['direction']=='in'
        assert plan['turns'][-1]['result'] is None

def test_incompatible_direction_is_rejected_locally(adapted):
    for result in adapted.values():
        plan=result['plan']
        if plan['case_id']!='S2.3.23':continue
        assert not plan['tool_events'] and not plan['records']
        assert plan['terminal']['status']=='invalid_input' and plan['terminal']['continuation_decision']=='defer'
        assert plan['terminal']['result']['issue_code']=='DIRECTION_UNAVAILABLE'
        assert plan['terminal']['result']['request']['direction']=='in'
        assert 'neighbors' not in plan['terminal']['result']

@pytest.mark.parametrize('mutation',('future','direction','bound','weight','count','scope','evidence','decision','retry','source'))
def test_independent_checker_rejects_forged_plans(mutation,validator,context,bundle,adapted):
    case='S2.3.22' if mutation=='retry' else 'S2.3.18' if mutation=='bound' else 'S2.3.4'
    plan=deepcopy(case_result(adapted,case)['plan']);turn=plan['turns'][-1]
    if mutation=='future':plan['turns'][0]['visible_record_ids'].append(plan['records'][-1]['record_id'])
    elif mutation=='direction':plan['task']['request']['direction']='in'
    elif mutation=='bound':plan['task']['request']['top_k']+=1
    elif mutation=='weight':turn['result']['neighbors'][0]['weight']+=0.25
    elif mutation=='count':turn['result']['collection']['returned_count']+=1
    elif mutation=='scope':plan['task']['request']['layer_id']='TFs:cd4+t_cells'
    elif mutation=='evidence':plan['acquisition_labels'][0]='ev_forged'
    elif mutation=='decision':turn['decision']['kind']='continue'
    elif mutation=='retry':plan['faults']['get_neighbors']=[False,1]
    else:plan['execution_source']['graphs'][0]['fixture_sha256']='0'*64
    with pytest.raises(ValueError):validator.validate_rollout_plan(reseal(plan),context,bundle)

@pytest.mark.parametrize('slot',('request','identities','evidence_inventory','missing_work','derivation','decision'))
def test_renderer_rejects_unchecked_prose(slot,renderer,adapted):
    result=case_result(adapted,'S2.3.4');slots=deepcopy(result['slots']);slots[-1][slot]+=' Unsupported extra claim.'
    with pytest.raises(ValueError):renderer.validate_render_plan(result['plan'],slots)

def test_validator_imports_no_producer(validator):
    source=inspect.getsource(validator)
    assert all(name not in source for name in ('s2_3_trace_rollout_v2','s2_3_trace_render_v2','s2_trace_policy_v2','s2_trace_derivations_v2'))

def test_protected_or_heldout_cases_are_rejected(adapter,originals):
    row=deepcopy(next(iter(originals.values())));row['metadata']['catalog_case_id']='S2.3.1'
    with pytest.raises(ValueError):adapter.literal_task(row)
    row=deepcopy(next(iter(originals.values())));row['metadata']['split']='test'
    with pytest.raises(ValueError):adapter.literal_task(row)

def test_every_original_acquisition_identity_group_is_exercised(originals):
    from collections import Counter
    assert len(originals)==2064
    assert Counter(row['metadata']['catalog_case_id'] for row in originals.values())=={
        'S2.3.4':512,'S2.3.8':512,'S2.3.18':512,'S2.3.22':512,'S2.3.23':16}
