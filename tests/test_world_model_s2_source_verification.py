"""Source separation follows the task's gene or unordered-pair population."""
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.verify_world_model_s2_source_candidate import StoredSourceOracle, check_split_separation, current_csr_observation


def pools():
    names = ('train.jsonl', 'validation.jsonl', 'legacy_validation.jsonl')
    subjects = dict(zip(names, ({'a', 'b'}, {'a', 'c'}, {'b', 'd'})))
    identities = {name: {name} for name in names}
    return subjects, identities, deepcopy(identities)


def test_pair_pools_allow_shared_endpoints_but_never_shared_source_pairs():
    subjects, units, groups = pools()
    check_split_separation({'split_kind': 'pair'}, subjects, units, groups)
    groups['validation.jsonl'] = groups['train.jsonl']
    with pytest.raises(ValueError, match='historical split groups overlap'):
        check_split_separation({'split_kind': 'pair'}, subjects, units, groups)


def test_pair_training_cannot_reuse_legacy_validation_pair_in_another_layer():
    subjects, units, groups = pools()
    groups['legacy_validation.jsonl'] = groups['train.jsonl']
    with pytest.raises(ValueError, match='training/legacy historical split groups overlap'):
        check_split_separation({'split_kind': 'pair'}, subjects, units, groups)


def test_gene_pools_reject_shared_subjects_even_with_different_task_units():
    with pytest.raises(ValueError, match='fresh query pools overlap'):
        check_split_separation({'split_kind': 'gene'}, *pools())


def test_pair_pools_reject_overlapping_execution_units():
    subjects, units, groups = pools()
    units['validation.jsonl'] = units['train.jsonl']
    with pytest.raises(ValueError, match='fresh task pools overlap'):
        check_split_separation({'split_kind': 'pair'}, subjects, units, groups)


@pytest.fixture
def raw_source(tmp_path):
    genes=[f'ENSG{i:011d}' for i in range(1,6)]
    raw=[*genes,'source'];rows=[[] for _ in raw]
    for a,b,w in [(0,1,0.),(1,2,1.),(0,3,1.),(3,2,1.),(1,3,1.),(4,5,2.)]:
        rows[a].append((b,w));rows[b].append((a,w))
    arrays={'indptr':np.r_[0,np.cumsum(list(map(len,rows)))].astype('uint64'),
            'indices':np.array([b for row in rows for b,w in sorted(row)],dtype='uint32'),
            'weights':np.array([w for row in rows for b,w in sorted(row)],dtype='float32')}
    for name,values in arrays.items():values.tofile(tmp_path/name)
    layer='fixture';graph=SimpleNamespace(raw_genes=raw,index_by_gene={g:i for i,g in enumerate(genes)},
        layers=[{'layer_name':layer,**{name+'_file':name for name in arrays}}],member=lambda n:tmp_path/n)
    return StoredSourceOracle(graph,{layer:'fixture'}),genes,layer


def test_raw_oracle_retains_zero_weight_edges_and_rejects_fabricated_weight(raw_source):
    oracle,genes,layer=raw_source
    observation={'operation':'get_edge','status':'resolved','arguments':{'layer_id':layer,'gene_ids':genes[:2]},
                 'result':{'edge_exists':True,'weight':0.}}
    oracle.check(observation)
    observation['result']['weight']=1.
    with pytest.raises(ValueError,match='direct float32 CSR'):oracle.check(observation)


def test_raw_oracle_degree_rank_excludes_quarantined_header_arcs(raw_source):
    oracle,genes,layer=raw_source
    a={'layer_scope':{'kind':'layers','layer_ids':[layer],'layer_family':None},'gene_id':genes[0]}
    r={'resolved_layer_ids':[layer],'degree':2,'membership':{'present_in_multiplex':True,'present_in_scope':True},
       'rank_support':{'lower_degree_count':0,'equal_degree_count':2,'population_count':4}}
    oracle.check({'operation':'get_degree','status':'resolved','arguments':a,'result':r})
    assert oracle.neighbors(layer,genes[4])==()
    r['rank_support']['population_count']=5
    with pytest.raises(ValueError,match='raw CSR census'):
        oracle.check({'operation':'get_degree','status':'resolved','arguments':a,'result':r})


def test_raw_oracle_rejects_valid_route_that_is_not_shortest(raw_source):
    oracle,genes,layer=raw_source
    observation={'operation':'shortest_path','status':'resolved',
        'arguments':{'layer_id':layer,'gene_ids':[genes[0],genes[2]]},
        'result':{'path_found':True,'path_gene_ids':[genes[0],genes[1],genes[2]],'hop_count':2}}
    oracle.check(observation)
    observation['result'].update(path_gene_ids=[genes[0],genes[1],genes[3],genes[2]],hop_count=3)
    with pytest.raises(ValueError,match='shortest native route'):oracle.check(observation)


def test_raw_oracle_requires_complete_induced_result_to_keep_every_edge(raw_source):
    oracle,genes,layer=raw_source
    observation={'operation':'induce_subgraph','status':'resolved',
        'arguments':{'layer_id':layer,'gene_ids':genes[:2],'mode':'complete','cursor':None},
        'result':{'edges':[{'gene_ids':genes[:2],'weight':0.}], 'layer_gene_count':2,
                  'collection':{'returned_count':1,'total_count':1,'complete':True}}}
    oracle.check(observation)
    observation['result'].update(edges=[],collection={'returned_count':0,'total_count':1,'complete':True})
    with pytest.raises(ValueError,match='complete source result omitted values'):oracle.check(observation)


def test_raw_inventory_distinguishes_global_presence_from_quarantined_only_membership(raw_source):
    oracle,genes,layer=raw_source
    observation={'operation':'get_gene_layers','status':'resolved',
        'arguments':{'gene_id':genes[4],'layer_scope':{'kind':'layers','layer_ids':[layer],'layer_family':None},
                     'mode':'complete','cursor':None},
        'result':{'present':True,'layer_count':0,'layer_ids':[],
                  'collection':{'returned_count':0,'total_count':0,'complete':True}}}
    oracle.check(observation)
    assert oracle.member(layer,genes[0]) is True  # The weight-zero native edge establishes membership.
    observation['result']['layer_ids']=[layer]
    observation['result']['layer_count']=1
    with pytest.raises(ValueError,match='layer count differs'):oracle.check(observation)


def test_graph_oracle_leaves_flat_registry_wires_to_the_native_registry_validator(raw_source):
    oracle,genes,layer=raw_source
    oracle.check({'operation':'lookup_human_gene_symbol','status':'resolved',
        'arguments':{'gene_symbol':'fixture'},'gene_id':genes[0],'gene_symbol':'fixture'})
    assert not oracle.checked
    with pytest.raises(KeyError):
        oracle.check({'operation':'get_edge','status':'resolved','arguments':{'layer_id':layer,'gene_ids':genes[:2]}})


def test_same_layer_in_an_old_multiplex_does_not_name_the_current_csr_population(raw_source):
    oracle,genes,layer=raw_source
    view=SimpleNamespace(multiplex_id='current',graph_version='a'*64)
    old={'operation':'get_nodes_by_layer','status':'resolved',
        'arguments':{'multiplex_id':'old','layer_id':layer,'gene_ids':[genes[4]]},
        'provenance':{'graph':[{'multiplex_id':'old','graph_version':'b'*64}]},
        'result':{'layer_gene_ids':[],'not_in_layer_gene_ids':[],'missing_gene_ids':[genes[4]]}}
    assert not current_csr_observation(old,view)
    wrong=deepcopy(old)
    wrong['arguments']['multiplex_id']='current'
    wrong['provenance']['graph'][0]={'multiplex_id':'current','graph_version':'a'*64}
    assert current_csr_observation(wrong,view)
    with pytest.raises(ValueError,match='raw CSR input membership differs'):
        oracle.check(wrong)
    wrong['provenance']['graph'][0]['graph_version']='b'*64
    assert not current_csr_observation(wrong,view)


def test_raw_batch_membership_deduplicates_inputs_and_retains_every_requested_category(raw_source):
    oracle,genes,layer=raw_source;missing='ENSG99999999999'
    observation={'operation':'get_nodes_by_layer','status':'resolved',
        'arguments':{'layer_id':layer,'gene_ids':[genes[0],genes[0],genes[4],missing]},
        'result':{'layer_gene_ids':[genes[0]],'layer_gene_count':1,
                  'not_in_layer_gene_ids':[genes[4]],'missing_gene_ids':[missing]}}
    oracle.check(observation)
    observation['result']['layer_gene_ids'].append(genes[0])
    with pytest.raises(ValueError,match='raw CSR input membership differs'):oracle.check(observation)


def test_scope_rejections_do_not_claim_csr_acquisitions():
    view=SimpleNamespace(multiplex_id='current',graph_version='a'*64)
    observation={'operation':'get_nodes_by_layer','status':'not_found',
        'arguments':{'multiplex_id':'unknown'},'provenance':{'graph':[]},
        'result':{'issue_code':'UNKNOWN_MULTIPLEX'}}
    assert not current_csr_observation(observation,view)
