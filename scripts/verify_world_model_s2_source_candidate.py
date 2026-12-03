#!/usr/bin/env python3
"""Verify saved full-source ingredients, including native replay and raw CSR truth.

This offline check never reads test bodies or changes a scored evaluator. It
checks the published bytes, not in-memory constructor results. Git refs retain
implementation pins when later compatible adapters extend shared builders.
"""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import hashlib
import importlib
import json
import math
import multiprocessing
from pathlib import Path
import struct
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from runtime.world_model.s2_3_tokens import load_tokenizer
from runtime.world_model.s2_production_adapter import flatten_row,tokenize_row,tools_sha256
from runtime.world_model.source_foundation import artifact,fingerprint,pinned,require


class StoredSourceOracle:
    """Read CSR files directly, independently of task constructors and indexes."""

    def __init__(self, graph, layer_families):
        self.graph=graph;self.families=layer_families
        self.descriptors={r['layer_name']:r for r in graph.layers}
        self.checked=Counter();self.compiled_queries={}
        self.valid_raw=[g in graph.index_by_gene for g in graph.raw_genes]

    @lru_cache(maxsize=358)
    def arrays(self, layer):
        import numpy as np
        d=self.descriptors[layer]
        def read(key,dtype):
            path=self.graph.member(d[key+'_file'])
            return np.memmap(path,mode='r',dtype=dtype) if path.stat().st_size else np.array([],dtype=dtype)
        return read('indptr','uint64'),read('indices','uint32'),read('weights','float32')

    @lru_cache(maxsize=8192)
    def neighbors(self, layer, gene):
        index=self.graph.index_by_gene.get(gene)
        if index is None:return ()
        ptr,ids,weights=self.arrays(layer);lo,hi=int(ptr[index]),int(ptr[index+1])
        return tuple(sorted(((self.graph.raw_genes[int(i)],float(w)) for i,w in zip(ids[lo:hi],weights[lo:hi])
                             if self.graph.raw_genes[int(i)] in self.graph.index_by_gene),
                            key=lambda pair:(-pair[1],pair[0])))

    @lru_cache(maxsize=65536)
    def member(self, layer, gene):
        index=self.graph.index_by_gene.get(gene)
        if index is None:return False
        ptr,ids,_=self.arrays(layer);lo,hi=int(ptr[index]),int(ptr[index+1])
        return lo<hi and (self.valid_raw[int(ids[lo])] or any(self.valid_raw[int(i)] for i in ids[lo+1:hi]))

    def scope(self, request):
        names=list(self.descriptors)
        if request['kind']=='layers':return [n for n in names if n in request['layer_ids']]
        return [n for n in names if request['layer_family'] is None or self.families[n]==request['layer_family']]

    def partition(self, layer, inputs):
        present=set(inputs)&self.graph.index_by_gene.keys()
        inside=sorted(g for g in present if self.member(layer,g))
        return {'layer_gene_ids':inside,'not_in_layer_gene_ids':sorted(present-set(inside)),
                'missing_gene_ids':sorted(set(inputs)-present)}

    def assert_partition(self, layer, inputs, result):
        for key,truth in self.partition(layer,inputs).items():
            if key in result:require(result[key]==truth,'raw CSR input membership differs: '+key)

    @staticmethod
    def page(actual, truth, arguments, collection):
        """Opaque-cursor scheduling is checked natively; source values are exact."""
        require(collection['returned_count']==len(actual),'source page count changed')
        if collection.get('total_count') is not None:
            require(collection['total_count']==len(truth),'source page total changed')
        selected=truth[:arguments['top_k']] if arguments.get('mode')=='top_k' else truth
        if arguments.get('cursor') is None:
            require(actual==selected[:len(actual)],'source first page is not the exact native prefix')
        elif actual:
            require(any(actual==selected[i:i+len(actual)] for i in range(len(selected))),
                    'source continuation is not a native contiguous page')
        if collection['complete']:require(actual==truth,'complete source result omitted values')

    @lru_cache(maxsize=8)
    def matrix(self, layer):
        import numpy as np
        from scipy.sparse import csr_matrix
        ptr,ids,_=self.arrays(layer);n=len(self.graph.raw_genes)
        # Preserve structural zero-weight edges; remove quarantined endpoints.
        valid=np.array([g in self.graph.index_by_gene for g in self.graph.raw_genes])
        rows=np.repeat(np.arange(n),np.diff(ptr).astype(np.int64));keep=valid[rows]&valid[ids]
        return csr_matrix((np.ones(int(keep.sum()),dtype=bool),(rows[keep],ids[keep])),shape=(n,n))

    @lru_cache(maxsize=64)
    def distances(self, layer, gene):
        from scipy.sparse.csgraph import dijkstra
        return dijkstra(self.matrix(layer),directed=True,indices=self.graph.index_by_gene[gene],unweighted=True)

    @lru_cache(maxsize=358)
    def degree_population(self, layer):
        matrix=self.matrix(layer);counts=matrix.indptr[1:]-matrix.indptr[:-1]
        return counts[counts>0]

    def check(self, observation):
        op=observation['operation']
        if op not in {'get_edge','get_edge_layers','get_gene_layers','get_degree','get_nodes_by_layer','induce_subgraph','shortest_path'}:
            return  # Registry wires are independently replayed and may have a flat payload.
        a,r=observation['arguments'],observation['result']
        if observation['status']=='error' or 'issue_code' in r:return
        layer=a.get('layer_id');gene=a.get('gene_id')
        if layer in self.descriptors:
            inputs=a.get('gene_ids') or ([gene] if gene else [])
            representative=next((g for g in inputs if g in self.graph.index_by_gene),None)
            if representative:self.compiled_queries.setdefault(layer,representative)
        if op=='get_edge':
            self.assert_partition(layer,a['gene_ids'],r)
            first,second=a['gene_ids'];missing=bool(set(a['gene_ids'])-self.graph.index_by_gene.keys())
            weight=dict(self.neighbors(layer,first)).get(second)
            exists=None if missing else second in dict(self.neighbors(layer,first))
            require(r['edge_exists']==exists and r['weight']==(weight if exists else None),
                    'saved edge differs from direct float32 CSR')
        elif op=='get_nodes_by_layer':
            self.assert_partition(layer,a['gene_ids'],r)
            if 'layer_gene_count' in r:
                require(r['layer_gene_count']==len(self.partition(layer,a['gene_ids'])['layer_gene_ids']),
                        'saved batch member count differs from raw CSR')
        elif op=='get_edge_layers':
            for cell in r['layer_results'] or []:
                name=cell['layer_id'];first,second=a['gene_ids']
                weight=dict(self.neighbors(name,first)).get(second)
                exists=second in dict(self.neighbors(name,first))
                require(cell['edge_exists']==exists,'saved multiplex predicate differs from raw CSR')
                expected=[{'gene_ids':sorted([first,second]),'weight':weight}] if exists else []
                require(cell['edges']==expected,'saved multiplex evidence differs from raw CSR')
                self.compiled_queries.setdefault(name,first)
        elif op=='get_gene_layers':
            selected=self.scope(a['layer_scope']);truth=[n for n in selected if self.member(n,gene)]
            require(r['present']==(gene in self.graph.index_by_gene),'saved global presence differs from CSR inventory')
            if r['layer_count'] is not None:require(r['layer_count']==len(truth),'saved layer count differs from raw CSR')
            self.page(r['layer_ids'],truth,a,r['collection'])
            for name in selected:self.compiled_queries.setdefault(name,gene)
        elif op=='get_degree':
            selected=self.scope(a['layer_scope']);present=gene in self.graph.index_by_gene
            neighbors={g for name in selected for g,w in self.neighbors(name,gene)}
            require(r['resolved_layer_ids']==selected,'saved degree scope differs from pinned inventory')
            require(r['degree']==(len(neighbors) if present else None),'saved distinct degree differs from raw CSR')
            require(r['membership']=={'present_in_multiplex':present,
                'present_in_scope':any(self.member(n,gene) for n in selected) if present else None},
                'saved degree membership differs from raw CSR')
            # Single-layer ranks admit an independent direct structural census.
            if r['rank_support'] is not None and len(selected)==1:
                population=self.degree_population(selected[0]);rank=r['rank_support'];degree=len(neighbors)
                require(rank['population_count']==len(population)
                    and rank['lower_degree_count']==int((population<degree).sum())
                    and rank['equal_degree_count']==int((population==degree).sum()),'saved rank differs from raw CSR census')
            for name in selected:self.compiled_queries.setdefault(name,gene)
        elif op=='induce_subgraph':
            self.assert_partition(layer,a['gene_ids'],r);selected=set(a['gene_ids']);edges={}
            for first in selected:
                for second,weight in self.neighbors(layer,first):
                    if second in selected:edges[tuple(sorted((first,second)))]=weight
            truth=[{'gene_ids':list(pair),'weight':edges[pair]} for pair in sorted(edges)]
            self.page(r['edges'],truth,a,r['collection'])
            require(r['layer_gene_count']==len(self.partition(layer,a['gene_ids'])['layer_gene_ids']),
                    'saved induced member count differs from raw CSR')
        elif op=='shortest_path':
            import math
            self.assert_partition(layer,a['gene_ids'],r);first,second=a['gene_ids']
            partition=self.partition(layer,a['gene_ids']);missing=bool(partition['missing_gene_ids'])
            outside=bool(partition['not_in_layer_gene_ids']);path=r['path_gene_ids']
            distance=float('inf') if missing or outside else float(self.distances(layer,first)[self.graph.index_by_gene[second]])
            found=None if missing else math.isfinite(distance)
            require(r['path_found']==found,'saved path existence differs from complete raw CSR search')
            if found:
                require(path[0]==first and path[-1]==second and len(path)-1==r['hop_count']==distance,
                        'saved path is not a shortest native route')
                require(all(v in dict(self.neighbors(layer,u)) for u,v in zip(path,path[1:])),
                        'saved path contains an unsupported native edge')
            else:require(path==(None if missing else []) and r['hop_count'] is None,'negative path fabricates a route')
        else:return
        self.checked[op]+=1


def check_native(row):
    _adapter.validate_candidate_row(row,_parents,_config)
    parent=_parents[row['metadata']['source_domain']]
    native=parent['wire'].expand_row(row,parent['contract']) if row['metadata'].get('wire_format')=='source_catalog' else row
    from runtime.world_model.source_task_reasoning import plan_from_row
    plan_from_row(native,parent['renderer'],_bundle,parent['receipt'])
    return True


def genes(row):
    meta=row['metadata']
    return set(meta.get('gene_ids') or ([meta['gene_id']] if meta.get('gene_id') else []))


def check_split_separation(config, subjects, units, groups):
    """Check the declared source unit; endpoint pairs may share individual genes.

    Pair tasks bind both orientations and every layer to the historical pair
    hash. Gene tasks bind the query subjects instead. Both policies additionally
    require disjoint task identities and historical split groups.
    """
    train, validation, legacy = 'train.jsonl', 'validation.jsonl', 'legacy_validation.jsonl'
    if config.get('split_kind') != 'pair':
        require(not subjects[train] & subjects[validation], 'fresh query pools overlap')
        require(not subjects[train] & subjects[legacy], 'training/legacy query pools overlap')
    require(not groups[train] & groups[validation], 'fresh historical split groups overlap')
    require(not groups[train] & groups[legacy], 'training/legacy historical split groups overlap')
    require(not units[train] & units[validation], 'fresh task pools overlap')


def observations(row):
    values=json.loads(row['messages'][1]['content'])['observations']
    for first,second in zip(row['messages'],row['messages'][1:]):
        if 'tool_call' in first and second['role']=='tool':
            values.append({'operation':first['tool_call']['name'],'arguments':first['tool_call']['arguments'],**second['content']})
    return values


def current_csr_observation(observation,view):
    """Old-view contrasts keep their own source; native replay checks those facts.

    A layer name alone cannot identify a population. The active CSR oracle is
    appropriate only for this exact multiplex and graph version. Resolver
    rejections have no acquired source values and are checked by native replay.
    """
    result=observation.get('result')
    if not isinstance(result,dict) or 'issue_code' in result:return False
    if observation['arguments'].get('multiplex_id',view.multiplex_id)!=view.multiplex_id:return False
    return all(p['multiplex_id']==view.multiplex_id and p['graph_version']==view.graph_version
               for p in observation.get('provenance',{}).get('graph',[]))


def verify(config_path,workers):
    global _adapter,_parents,_config,_bundle
    verification_code=artifact(Path(__file__))
    config_path=config_path.resolve();_config=config=json.loads(config_path.read_text())
    output=ROOT/config['output'];m=json.loads((output/'manifest.json').read_text())
    require(m['build_id']==fingerprint({k:v for k,v in m.items() if k!='build_id'}),'manifest identity changed')
    for name,pin in m['files'].items():require(artifact(output/name)==pin,'artifact changed: '+name)
    require(artifact(config_path)=={k:v for k,v in m['config'].items() if k!='path'},'config changed')
    provenance=ROOT/'diagnostics/s2_v5_preparation'/('s2_'+config['family'].split('.')[1]+'_code_provenance.json')
    git_commit=json.loads(provenance.read_text())['git_commit'] if provenance.is_file() else None
    current_differences=[]
    for name,pin in m['code'].items():
        if artifact(ROOT/name)!=pin:
            require(git_commit is not None,'changed implementation lacks Git provenance: '+name)
            raw=subprocess.check_output(['git','show',git_commit+':'+name],cwd=ROOT)
            require({'sha256':hashlib.sha256(raw).hexdigest(),'bytes':len(raw)}==pin,'Git implementation pin differs: '+name)
            current_differences.append(name)
    _adapter=importlib.import_module(config.get('source_adapter','runtime.world_model.source_family_corpus'))
    foundation,_parents,bundle,baseline=_adapter.prepare(config,ROOT)
    _bundle=bundle
    from runtime.world_model.s2_multiplex import MultiplexRuntime
    stored_runtime=MultiplexRuntime(_parents['stored']['view'])
    raw_oracle=StoredSourceOracle(foundation.graph,{n:stored_runtime.family_of(n) for n in foundation.graph.layer_names})
    tokenizer=load_tokenizer(baseline['tokenizer']);sampling=json.loads((output/'sampling_report.json').read_text())
    subjects,units,ids,groups,summaries={}, {}, {}, {}, {};oracle={};memberships={};sample_count=0
    non_current_observations=Counter()
    with multiprocessing.get_context('fork').Pool(workers) as pool:
        for filename,split,fresh in [('train.jsonl','train',True),('validation.jsonl','validation',True),
                                    ('replay_train.jsonl','train',False),('legacy_validation.jsonl','validation',False)]:
            counts=Counter();seen=set();selected=set();source_units=set();split_groups=set();token_cases=Counter();maximum=0
            rows=[json.loads(line) for line in (output/filename).open()]
            if fresh:
                for _ in pool.imap(check_native,rows,chunksize=8):pass
            checks={r['row_id']:r for r in map(json.loads,(output/(split+'_checks.jsonl')).open())} if fresh else {}
            for row in rows:
                meta=row['metadata'];case=meta['catalog_case_id']
                require(row['row_id'] not in seen,'duplicate row ID');seen.add(row['row_id'])
                selected.update(genes(row));source_units.add(meta.get('source_unit',meta.get('split_unit')));counts[case]+=1
                require(isinstance(meta.get('split_unit'),str) and meta['split_unit'], 'missing historical split unit')
                split_groups.add(meta['split_unit'])
                if fresh and config.get('split_kind')=='pair' and len(meta.get('gene_ids',[]))==2:
                    from runtime.world_model.s2_corpus import _pair_group
                    require(_pair_group(meta['gene_ids'],config['split_policy']['seed'])==(meta['split_unit'],split),
                            'pair assignment differs from the independent historical hash')
                route={config['family']:{'contract_version':meta['tool_contract_version'],
                    'system_prompt_sha256':meta['system_prompt_sha256'],'tools_sha256':tools_sha256(row['tools'])}}
                flat=flatten_row(row,expected_split=split,contract_routes=route)
                require(json.loads(flat['trace_json'])==row,'production adapter changed native values')
                if fresh:
                    c=checks.pop(row['row_id']);require(not c['budget']['violations'],'recorded budget violation')
                    require(c['source_unit']==meta['source_unit'],'saved provenance differs from sampled source unit')
                    parent=_parents[meta['source_domain']]
                    require(meta['full_source_global_membership_count']==len(parent['view'].multiplex_nodes),
                            'saved full-source population count changed')
                    maximum=max(maximum,c['budget']['training_tokens'])
                    probability=meta['source_sampling']['conditional_frame_inclusion_probability']
                    frame=sampling[split+'/'+case];strata=frame['anchor_layer_frame_sizes']
                    n=strata[meta['source_sampling']['anchor_layer']];k=len(strata)
                    total=frame['eligible_realized_frame'];amount=frame['selected']
                    expected=(amount/(k*n) if amount<k else 1.0 if amount==total else
                              1/n+(1-1/n)*(amount-k)/(total-k))
                    require(0<probability<=1+1e-12 and math.isclose(probability,expected,rel_tol=1e-12,abs_tol=1e-15),
                            'conditional sampling probability differs from independent frame allocation')
                if token_cases[case]<2:
                    tokens=tokenize_row(row,tokenizer,expected_split=split,contract_routes=route)
                    if fresh:require(len(tokens['input_ids'])==c['budget']['training_tokens'],'saved-row tokens changed')
                    token_cases[case]+=1;sample_count+=1
                if fresh and meta['source_domain']=='stored':
                    native=row
                    parent=_parents['stored']
                    if meta.get('wire_format')=='source_catalog':native=parent['wire'].expand_row(row,parent['contract'])
                    for observation in observations(native):
                        if observation['status']=='error':continue
                        if not current_csr_observation(observation,parent['view']):
                            non_current_observations[observation['operation']]+=1
                            continue
                        raw_oracle.check(observation)
                        a=observation['arguments'];op=observation['operation']
                        if op=='get_neighbors' and observation['result'].get('neighbors') is not None:
                            oracle.setdefault((a['layer_id'],a['gene_id']),observation)
                        if op=='get_nodes_by_layer':
                            memberships.setdefault((a['layer_id'],tuple(a['gene_ids'])),observation['result'])
            require(not checks,'unused saved-row checks')
            if fresh:require(sum(counts.values())==m['splits'][split]['rows'],'split row count changed')
            subjects[filename]=selected;units[filename]=source_units;ids[filename]=seen;groups[filename]=split_groups
            summaries[filename]={'rows':len(rows),'types':len(counts),'distinct_subjects':len(selected),
                'tokenized_representatives':sum(token_cases.values()),'maximum_training_tokens':maximum if fresh else None}
            print(filename,summaries[filename],flush=True)
    check_split_separation(config,subjects,units,groups)
    require(not ids['train.jsonl']&ids['replay_train.jsonl'],'fresh/protected replay identity collision')
    require(artifact(output/'legacy_validation.jsonl')==artifact(pinned(config['legacy_validation'],ROOT)),'legacy bytes changed')
    protected={r['new_row_id'] for r in map(json.loads,pinned(config['protected_source_changes'],ROOT).open())}
    require(ids['replay_train.jsonl']==protected,'protected replay membership changed')
    expected=b''.join(line for line in pinned(config['replay_train'],ROOT).open('rb') if json.loads(line)['row_id'] in protected)
    require((output/'replay_train.jsonl').read_bytes()==expected,'protected replay bytes changed')
    graph=foundation.graph;descriptors={r['layer_name']:r for r in graph.layers}
    def raw_neighbors(layer,gene):
        row=graph.index_by_gene.get(gene)
        if row is None:return []
        d=descriptors[layer]
        with graph.member(d['indptr_file']).open('rb') as f:f.seek(row*8);start,end=struct.unpack('<QQ',f.read(16))
        with graph.member(d['indices_file']).open('rb') as f:
            f.seek(start*4);indices=struct.unpack('<'+'I'*(end-start),f.read((end-start)*4))
        with graph.member(d['weights_file']).open('rb') as f:
            f.seek(start*4);weights=struct.unpack('<'+'f'*(end-start),f.read((end-start)*4))
        return sorted([(graph.raw_genes[i],w) for i,w in zip(indices,weights) if graph.raw_genes[i] in graph.index_by_gene],
                      key=lambda pair:(-pair[1],pair[0]))
    compiled_queries={}
    for (layer,gene),o in oracle.items():
        a,r=o['arguments'],o['result'];truth=raw_neighbors(layer,gene)
        cursor=a.get('cursor');start=int(cursor.split(':')[-1]) if cursor and cursor.split(':')[-1].isdigit() else 0
        if cursor:continue  # Native validator checks exact authenticated cursors; oracle uses first acquisitions.
        limit=a.get('top_k') if a.get('mode')=='top_k' else None
        if limit is not None:truth=truth[:limit]
        actual=[(n['gene_id'],n['weight']) for n in r['neighbors']]
        require(actual==truth[:len(actual)],'saved ranked neighbors differ from direct raw float32 CSR')
        if r['collection']['complete']:require(actual==truth,'complete neighbors omit native source values')
        compiled_queries.setdefault(layer,gene)
    checked_members=0
    for (layer,inputs),result in memberships.items():
        present=sorted(set(inputs)&graph.index_by_gene.keys())
        inside=sorted(g for g in present if raw_neighbors(layer,g));outside=sorted(set(present)-set(inside))
        missing=sorted(set(inputs)-set(present))
        for key,truth in [('layer_gene_ids',inside),('not_in_layer_gene_ids',outside),('missing_gene_ids',missing)]:
            require(result[key]==truth,'saved membership differs from direct CSR endpoint inventory')
        checked_members+=len(inputs)
        if present:compiled_queries.setdefault(layer,present[0])
    compiled_queries.update(raw_oracle.compiled_queries)
    from runtime.backend import CompiledRuntimeBackend
    backend=CompiledRuntimeBackend(store_dir=str(graph.root))
    for layer,gene in compiled_queries.items():
        actual=backend.get_neighbors(gene,layers=[layer]).payload['unique_neighbors']
        require(set(actual)=={g for g,w in raw_neighbors(layer,gene)},'compiled store disagrees with direct CSR')
    for name,digest in config['frozen_evaluator_files'].items():require(artifact(ROOT/name)['sha256']==digest,'frozen evaluator changed')
    require(artifact(Path(__file__))==verification_code,'verification implementation changed during the check')
    report={'build_id':m['build_id'],'candidate_id':m['candidate_id'],'git_commit':git_commit,
        'verification_code_sha256':verification_code['sha256'],
        'native_source_references':{d:p['receipt'] for d,p in _parents.items()},
        'manifest_code_pins_verified':True,'compatible_current_validator_differences':current_differences,
        'current_validator_sha256':artifact(Path(_adapter.__file__))['sha256'],'saved_rows':summaries,
        'all_fresh_rows_native_replayed':True,'all_saved_rows_production_flattened':True,
        'all_fresh_rows_visible_prefix_rechecked':True,
        'independent_conditional_probabilities_checked':True,
        'query_and_task_pools_disjoint':not (subjects['train.jsonl']&subjects['validation.jsonl']
                                           or subjects['train.jsonl']&subjects['legacy_validation.jsonl']),
        'declared_split_pools_disjoint':True,
        'split_kind':config.get('split_kind','gene'),
        'historical_task_split_groups_disjoint':True,
        'train_validation_query_overlap':len(subjects['train.jsonl']&subjects['validation.jsonl']),
        'protected_replay_and_legacy_bytes_unchanged':True,'direct_raw_csr_neighbor_acquisitions':len(oracle),
        'direct_raw_csr_membership_subjects':checked_members,'compiled_stored_layers_checked':len(compiled_queries),
        'direct_raw_csr_observations_by_operation':dict(raw_oracle.checked),
        'non_current_csr_observations_replayed_natively':dict(non_current_observations),
        'frozen_evaluator_hashes_checked':len(config['frozen_evaluator_files']),'test_bodies_read':False,
        'accuracy_improvement_measured':False}
    target=ROOT/'diagnostics/s2_v5_preparation'/('s2_'+config['family'].split('.')[1]+'_full_source_verification.json')
    target.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--workers',type=int,default=12);a=p.parse_args();verify(a.config,a.workers)
