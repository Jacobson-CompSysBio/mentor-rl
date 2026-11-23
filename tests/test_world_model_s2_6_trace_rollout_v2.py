"""Full S2.6 training execution groups and adversarial proof mutations."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from runtime.world_model import s2_6_trace_rollout_v2 as adapter
from runtime.world_model.s2_6_trace_validation_v2 import validate_rollout_plan
from runtime.world_model.s2_6_trace_render_v2 import render_plan, validate_render_plan
from runtime.world_model.s2_case_specs_v2 import load_case_specs, fingerprint, encoded
from runtime.world_model.s2_production_adapter import tokenize_row
from runtime.world_model.s2_3_tokens import load_tokenizer
from scripts.build_world_model_s2_8_trace_pilot import without_thinking
from scripts.freeze_world_model_s2_baseline import Inputs

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def baseline():
    return json.loads((ROOT/'data/world_model_v4/diagnostics/s2_v2_baseline/manifest.json').read_bytes())


@pytest.fixture(scope='module')
def bundle():
    return load_case_specs()


@pytest.fixture(scope='module')
def context(baseline,bundle):
    return adapter.prepare_context(baseline,bundle)


@pytest.fixture(scope='module')
def rows(baseline):
    inputs=Inputs(ROOT)
    path=ROOT/'data/world_model_v4/diagnostics/s2_v2_baseline/train_inventory.jsonl'
    inputs.verify({'path':str(path),'sha256':baseline['files']['train_inventory.jsonl']['sha256']})
    selected={}
    train=(ROOT/baseline['baseline_manifest']['path']).parent/'train.jsonl'
    with path.open() as inventory,train.open('rb') as source:
        for line in inventory:
            record=json.loads(line)
            if record['case_id'] not in adapter.CASE_IDS:continue
            source.seek(record['byte_offset']);raw=source.read(record['byte_length'])
            assert hashlib.sha256(raw).hexdigest()==record['raw_row_sha256']
            row=json.loads(raw);meta=row['metadata']
            assert row['row_id']==record['row_id'] and meta['split']=='train'
            labels=[]
            for message in row['messages']:
                if message['role']=='tool':
                    response=message['content']
                    labels.append([item['evidence_id'] for channel in ('registry','graph')
                                   for item in response['provenance'][channel]])
            key=fingerprint([meta['catalog_case_id'],{key:meta.get(key) for key in ('input_genes','layer_id','batch_limit')},meta['framing'],
                             json.loads(row['messages'][1]['content']),meta.get('transport'),labels])
            selected.setdefault(key,row)
    return list(selected.values())


@pytest.fixture(scope='module')
def revised(rows,context,bundle):
    return [(row,adapter.adapt_row(row,context,bundle)) for row in rows]


def test_every_frozen_execution_group_preserves_targets_calls_and_metadata(revised):
    assert len(revised)==36
    assert {old['metadata']['catalog_case_id'] for old,_ in revised}==set(adapter.CASE_IDS)
    for old,result in revised:
        assert encoded(without_thinking(old))==encoded(without_thinking(result['row']))
        assert result['validation']['valid'] and result['validation']['independent']
        assert old['messages'][-1]['thinking']!=result['row']['messages'][-1]['thinking']


def test_every_execution_group_has_full_supervision_without_truncation(revised,baseline):
    tokenizer=load_tokenizer(baseline['tokenizer'])
    for _,result in revised:
        wire=tokenize_row(result['row'],tokenizer,expected_split='train',contract_routes=baseline['contract_routes'])
        assert len(wire['input_ids'])<=8192
        assert sum(wire['completion_mask'])>0


@pytest.mark.parametrize('field',['result','provenance','used_record_ids','missing_work','decision'])
def test_forged_terminal_fields_rejected_after_resealing(revised,context,bundle,field):
    plan=deepcopy(next(result['plan'] for _,result in revised if result['plan']['turns'][-1]['result'] is not None))
    plan['turns'][-1][field]=None
    plan['plan_id']=fingerprint({key:value for key,value in plan.items() if key!='plan_id'})
    with pytest.raises(ValueError):validate_rollout_plan(plan,context,bundle)


def test_future_supplied_observation_cannot_support_the_initial_turn(revised,context,bundle):
    plan=deepcopy(next(result['plan'] for _,result in revised if result['plan']['records']))
    plan['records'][0]['available_at']=1
    plan['plan_id']=fingerprint({key:value for key,value in plan.items() if key!='plan_id'})
    with pytest.raises(ValueError):validate_rollout_plan(plan,context,bundle)

def test_unchecked_rendered_prose_and_changed_values_rejected(revised):
    plan=revised[0][1]['plan'];slots=render_plan(plan)
    slots[-1]['decision']+=' The full graph is empty.'
    with pytest.raises(ValueError):validate_render_plan(plan,slots)
    slots=render_plan(plan);slots[-1]['request']=slots[-1]['request'].replace('layer_membership_partition','shortest_path')
    with pytest.raises(ValueError):validate_render_plan(plan,slots)


def test_unknown_layer_is_a_local_prerequisite_without_classification(revised):
    diagnostics=[result['plan'] for old,result in revised if old['metadata']['catalog_case_id']=='S2.6.18']
    assert diagnostics
    for plan in diagnostics:
        assert plan['tool_events']==[]
        assert plan['terminal']['status']=='not_found'
        assert plan['terminal']['result']['issue_code']=='UNKNOWN_LAYER'
        assert plan['terminal']['result']['request']['layer_id']=='TFs:missing_context'
        assert 'layer_gene_ids' not in plan['terminal']['result']

def test_checker_has_no_producer_dependency():
    import ast
    source=(ROOT/'runtime/world_model/s2_6_trace_validation_v2.py').read_text()
    tree=ast.parse(source)
    assert all('trace_rollout' not in (node.module or '') and 'trace_policy' not in (node.module or '')
               for node in ast.walk(tree) if isinstance(node,ast.ImportFrom))
