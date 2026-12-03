"""Config-driven source sampling for retained S2 task families.

Source coordinates are drawn from pinned complete populations. Constructors
recompute every call, observation and label; historical rows supply task options
and protected replay only. Unsupported proposals are recorded, never relabeled.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict
import hashlib
import importlib
import json
import multiprocessing
from pathlib import Path
import tempfile

import numpy as np

from .full_source_views import task_view, TaskIndex
from .s1_prompt_banks import load_s2_prompt_banks
from .s2_2_identity import get_symbols
from .s2_3_corpus import gene_group
from .s2_3_tokens import load_tokenizer
from .s2_case_specs_v2 import encoded, load_case_specs
from .s2_context_sampling import SCOPE_RULE as LATTICE_SCOPE_RULE
from .s2_full_source import load_sources
from .s2_full_source_corpus import draw_frame, row_bytes
from .s2_production_adapter import flatten_row, tools_sha256
from .s2_production_identity import model_trace_sha256
from .s2_reasoning_checks_v4 import unseen_values
from .s2_shared_neighbor_sampling import anchors
from .s2_subgraphs import SubgraphIndex
from .source_foundation import artifact, fingerprint, pinned, require, write_json
from .source_task_reasoning import plan_from_row, render_row

SCOPE_RULE = ('\n\nOnly task-relevant registered layers are listed in the harness; their native '
              'adjacency is complete. Global membership refers to the entire pinned multiplex, '
              'including genes outside these layers. The source representation fixes direction '
              'and weight precision; a symmetric float32 stored network is not an original directed network.')


def module(number, suffix='corpus'):
    return importlib.import_module(f'runtime.world_model.s2_{number}_{suffix}')


def prepare(config, root, *, lattice=None):
    number = int(config['family'].split('.')[1])
    renderer = module(number, 'reasoning_v3')
    if lattice is None:
        foundation, registry, parents = load_sources(config, root)
        bundle = load_case_specs(pinned(config['case_specs'], root))
        baseline = json.loads(pinned(bundle['baseline'], root).read_text())
        templates = {}
        for line in pinned(config['replay_train'], root).open():
            row = json.loads(line); case = row['metadata']['catalog_case_id']
            templates.setdefault(case, row)
    else:
        parent, registry, bundle, baseline, templates = lattice
        foundation, parents = None, {'lattice': parent}
    base = module(number)
    contract = base.load_build_contract()
    contract['system_prompt'] += LATTICE_SCOPE_RULE if lattice else SCOPE_RULE
    bank = load_s2_prompt_banks(contract['prompt_bank'])
    for domain, parent in parents.items():
        parent.update(domain=domain, registry=registry, contract=contract, bank=bank,
            seed=config['split_policy']['seed'], renderer=renderer, number=number,
            task_contexts={}, foundation=foundation, templates=templates)
        parent['groups'] = {g: gene_group(g, parent['seed'])
            for g in parent['view'].multiplex_nodes | registry.symbols_by_id.keys()}
        parent['global_pools'] = {s: sorted(g for g in parent['view'].multiplex_nodes if parent['groups'][g][1] == s)
            for s in parent.get('source_splits', ('train', 'validation'))}
        parent['outside_pools'] = {s: sorted(g for g in registry.symbols_by_id if g not in parent['view'].multiplex_nodes
                                           and parent['groups'][g][1] == s) for s in parent.get('source_splits', ('train', 'validation'))}
    return foundation, parents, bundle, baseline


def context_for(parent, layer):
    if layer not in parent['task_contexts']:
        names = parent['view'].layer_order
        companion = names[(names.index(layer) - 1) % len(names)]
        view = task_view(parent, (layer, companion))
        index = TaskIndex(parent['native_index'], view)
        context = {'view': view, 'index': SubgraphIndex(view, index=index),
            'contract': parent['contract'], 'bank': parent['bank'], 'registry': parent['registry'],
            'seed': parent['seed']}
        parent['task_contexts'][layer] = context
    return parent['task_contexts'][layer]


def _pick(pool, count, coordinate):
    if len(pool) < count: return None
    rng = np.random.Generator(np.random.PCG64(int(fingerprint(coordinate)[:16], 16)))
    return [pool[int(i)] for i in rng.choice(len(pool), count, replace=False)]


def _neighbor_frames(case, split, foundation, parents, config):
    """Full gene/layer degree strata with declared native-list size restrictions."""
    number = int(case.split('.')[-1]); frame, cells, rejected = {}, [], Counter()
    direction = ('undirected' if number in (1,2,3,5,6,7,13,14,15,16,17,18,21,23,24,25)
                 else 'in' if number in (9,19) else 'both' if number in (12,22) else 'out')
    domain = 'lattice' if 'lattice' in parents else 'stored' if direction == 'undirected' else 'native'
    parent = parents[domain]; view, native = parent['view'], parent['native_index']
    for layer in view.layer_order:
        if view.layers[layer].directed != (direction != 'undirected'): continue
        pool = (parent['outside_pools'][split] if number == 6 else
                [g for g in parent['global_pools'][split] if g not in view.layers[layer].nodes] if number == 5 else
                [g for g in sorted(view.layers[layer].nodes) if parent['groups'][g][1] == split])
        side = 'in' if direction == 'in' else 'out' if view.layers[layer].directed else 'undirected'
        if domain == 'stored':
            i = foundation.graph.layer_names.index(layer)
            degrees = {g: int(foundation.degrees[i, foundation.genes[g]['graph_column']])
                       if foundation.genes.get(g,{}).get('graph_column') is not None else 0 for g in pool}
        elif domain == 'lattice':
            source_degrees = native.degrees(layer, side)
            degrees = {g: source_degrees.get(g, 0) for g in pool}
        else: degrees = {g: len(native.neighbors(layer,g,side)) for g in pool}
        if number==19:pool=[g for g in pool if (g,g) in view.layers[layer].edges]
        if number==20:pool=[g for g in pool if degrees[g]>=731]
        proposed = list(anchors(pool,degrees,key=[config['sampling']['seed'],case,split,domain,layer],
                                config=config,native=side!='undirected'))
        cells.append({'domain':domain,'layer_id':layer,'split_population':len(pool),'proposals':len(proposed)})
        for gene, probability in proposed:
            counts = ([None] if gene not in view.multiplex_nodes else
                [len(native.neighbors(layer,gene,d)) for d in ('in','out')] if direction=='both' else [degrees[gene]])
            size = max((n or 0 for n in counts),default=0)
            if number not in (5,6,10,23) and not size: rejected['positive native degree required']+=1;continue
            if number == 10 and size: rejected['native out-zero required']+=1;continue
            if number in (3,7,13,14,15,16,17,18,21,25) and size<2: rejected['nontrivial native list required']+=1;continue
            if number == 19 and (gene,gene) not in view.layers[layer].edges: rejected['native self-loop required']+=1;continue
            if number == 20 and size<731: rejected['reviewed large native-list branch requires at least 731 entries']+=1;continue
            if number == 22 and not all(counts): rejected['both native directions required']+=1;continue
            if number == 4:
                try: get_symbols([gene],parent['registry'])
                except ValueError: rejected['unique assigned symbol required']+=1;continue
            if number == 18:
                entries=native.neighbors(layer,gene,direction)
                if not any(entries[i-1][1]==entries[i][1] for i in range(1,len(entries))):
                    rejected['native cutoff tie required']+=1;continue
            if number not in (3,17,18,20,21,24) and sum(n or 0 for n in counts)>config['sampling']['maximum_complete_native_entries']:
                rejected['declared complete-list size restriction']+=1;continue
            key=fingerprint([domain,layer,gene,direction])
            frame[key]={'case':case,'split':split,'domain':domain,'layer_id':layer,'gene_id':gene,'direction':direction,
                'unit':key,'sampling':{**probability,'anchor_layer':domain+'/'+layer,
                    'unconditional_semantic_inclusion_probability':None}}
    return frame,{'source_population_cells':cells,'restrictions':dict(rejected)}


def _nodes_frames(case,split,foundation,parents,config):
    """Sample finite same-pool membership sets without cycling a curated panel."""
    frame,cells,rejected={},[],Counter(); number=int(case.split('.')[-1])
    for domain,parent in parents.items():
        template=parent['templates'][case]['metadata']
        pattern=tuple(template.get('category_counts') or config['sampling']['diagnostic_membership_patterns'][case])
        view,native=parent['view'],parent['native_index']
        for layer in view.layer_order:
            if number==16 and not view.layers[layer].directed:continue
            members=[g for g in parent['global_pools'][split] if g in view.layers[layer].nodes]
            absent=[g for g in parent['global_pools'][split] if g not in view.layers[layer].nodes]
            pools=[members,absent,parent['outside_pools'][split]]
            if number==5:
                filtered=[]
                for pool in pools:
                    values=[]
                    for gene in pool:
                        try:get_symbols([gene],parent['registry']);values.append(gene)
                        except ValueError:pass
                    filtered.append(values)
                pools=filtered
            if number==16:pools[0]=[g for g in pools[0] if not native.neighbors(layer,g,'out')]
            if number==21:
                earlier=view.layer_order[:view.layer_order.index(layer)]
                pools[0]=[g for g in pools[0] if any(g in view.layers[l].nodes for l in earlier)]
            if any(len(pool)<count for pool,count in zip(pools,pattern)):
                rejected['membership-composition source pool too small']+=1;continue
            count=config['sampling']['set_proposals_per_layer'] if any(pattern) else 1
            cells.append({'domain':domain,'layer_id':layer,'pattern':pattern,'population_sizes':list(map(len,pools)),
                          'independent_set_draws':count})
            for ordinal in range(count):
                genes=[]; paths=[]
                for kind,(pool,amount) in enumerate(zip(pools,pattern)):
                    chosen=_pick(pool,amount,[config['sampling']['seed'],case,split,domain,layer,ordinal,kind])
                    genes.extend(chosen); paths.append({'category':kind,'population':len(pool),'draw_size':amount})
                if not genes:
                    _,assigned=gene_group('empty-set:'+domain+':'+layer,parent['seed'])
                    if assigned!=split:continue
                key=fingerprint([domain,layer,sorted(genes)])
                frame.setdefault(key,{'case':case,'split':split,'domain':domain,'layer_id':layer,'gene_ids':genes,
                    'unit':key,'sampling':{'anchor_layer':domain+'/'+layer,'category_draws':paths,
                        'proposal_draw':ordinal,'proposal_scheme':'independent SRS without replacement within fixed membership/split pools',
                        'unconditional_semantic_inclusion_probability':None}})
    return frame,{'source_population_cells':cells,'restrictions':dict(rejected)}


def construct(coordinate,parent,config):
    number=parent['number'];case=coordinate['case'];context=context_for(parent,coordinate['layer_id'])
    view,native=context['view'],context['index'].native_index
    template=parent['templates'][case]['metadata'];split=coordinate['split']
    ordinal=int(fingerprint([coordinate['unit'],config['sampling']['seed']])[:16],16)%4
    if number==3:
        from . import s2_3_corpus as neighbors
        from .s2_production_cases_1_3 import _neighbor_row
        fact=neighbors._fact(view,native,coordinate['gene_id'],coordinate['layer_id'],coordinate['direction'],parent['seed'])
        if int(case.split('.')[-1]) in (19,20):
            from . import s2_production_case_3_19 as extension
            extension.prepare_context(context)
            contract=context['_incoming_loop_contract'] if case=='S2.3.19' else context['contract']
            mode,bound=('complete',None) if case=='S2.3.19' else ('top_k',1)
            row=neighbors.build_row(view,fact,mode,bound,'direct','lookup',ordinal,context['bank'],contract,
                                   index=native,registry=parent['registry'],seed=parent['seed'])
            row['metadata'].update(catalog_case_id=case,production_extension=
                extension.EXTENSION if case=='S2.3.19' else extension.HIGH_EXTENSION)
            row=extension._rename(row,row['row_id'],extension._row_id(row,view))
        else:row=_neighbor_row(case,fact,context,ordinal)
    elif number==6:
        from . import s2_6_corpus as nodes
        from .s2_production_cases_4_6 import _reword
        fact=nodes._fact(view,coordinate['layer_id'],coordinate['gene_ids'],parent['seed'],split=split)
        framing,variant=template['framing'],template['variant']
        if int(case.split('.')[-1]) in (18,24):
            row=nodes.build_diagnostic(view,fact,framing,ordinal,context['bank'],context['contract'],kind=variant,seed=parent['seed'])
        else:
            row=nodes.build_row(view,fact,framing,variant,ordinal,context['bank'],context['contract'],
                index=native,registry=parent['registry'],seed=parent['seed'])
        row['metadata']['catalog_case_id']=case
        if len(fact.gene_ids)==1:row['metadata']['gene_id']=fact.gene_ids[0]
        wrapper=int(fingerprint(['wrapper',coordinate['unit']])[:16],16)%len(context['bank'][split][framing])
        row=_reword(row,context,wrapper,ordinal)
    else:raise ValueError('source family constructor is not implemented')
    return row,context


def validate_native(row,context):
    number=int(row['metadata']['question_family'].split('.')[1])
    if number==3:
        from .s2_production_case_3_19 import validate_row
        from .s2_audit_source import SourceFeatures
        from .s2_audit_cases_3_6 import matches
        validate_row(row,context)
        classified=dict(row);classified['_audit_source']=SourceFeatures(context['view'],context['index']).for_row(row)
        require(matches(row['metadata']['catalog_case_id'],classified),'neighbor case predicate differs')
    elif number==6:
        from .s2_production_cases_4_6 import validate_row
        validate_row(row,context)
    else:raise ValueError('native family validation is not implemented')


def author(coordinate,parent,bundle,config):
    row,context=construct(coordinate,parent,config)
    validate_native(row,context)
    receipt={**parent['receipt'],'task_layers':list(context['view'].layer_order),
             'global_membership_count':len(context['view'].multiplex_nodes)}
    plan=plan_from_row(row,parent['renderer'],bundle,receipt)
    row,fallback=render_row(row,parent['renderer'],plan)
    row['metadata'].update(source_domain=parent['domain'],source_representation=parent['representation'],
        source_unit=coordinate['unit'],source_sampling=deepcopy(coordinate['sampling']),
        full_source_global_membership_count=len(parent['view'].multiplex_nodes))
    require(not unseen_values(row),'fresh reasoning contains unseen information')
    validate_native(row,context)
    return row,plan,fallback


def validate_candidate_row(row,parents,config):
    parent=parents[row['metadata']['source_domain']]
    context=context_for(parent,row['metadata']['layer_id'])
    require(row['metadata']['source_representation']==parent['representation'],'source representation changed')
    validate_native(row,context)
    require(not unseen_values(row),'saved reasoning contains unseen information')


def frames(case,split,foundation,parents,config):
    return {3:_neighbor_frames,6:_nodes_frames}[int(config['family'].split('.')[1])](case,split,foundation,parents,config)


def _work(coordinate):
    from scripts.audit_world_model_s2_gold_budgets_v3 import measure_row
    try:
        row,plan,fallback=_adapter.author(coordinate,_parents[coordinate['domain']],_bundle,_config)
        row=json.loads(row_bytes(row));_adapter.validate_candidate_row(row,_parents,_config)
        meta=row['metadata'];route={_config['family']:{'contract_version':meta['tool_contract_version'],
            'system_prompt_sha256':meta['system_prompt_sha256'],'tools_sha256':tools_sha256(row['tools'])}}
        flatten_row(row,expected_split=coordinate['split'],contract_routes=route)
        measurement=deepcopy(row);measurement['metadata']['split']='train'
        budget=measure_row(measurement,_tokenizer)
        require(not budget['violations'],'source task token budget: '+str(budget['violations']))
        return row,{'source_unit':coordinate['unit'],'plan_id':plan['plan_id'],'budget':budget,
                    'fallback_reasoning_turns':fallback},None
    except (ValueError,KeyError,TypeError,AssertionError,StopIteration) as error:
        return None,coordinate,f'{type(error).__name__}: {str(error)[:400]}'


def build_candidate(config_path,workers,root):
    global _adapter,_parents,_bundle,_config,_tokenizer
    from scripts.freeze_world_model_s2_baseline import publish
    _config=config=json.loads(config_path.read_text())
    _adapter=importlib.import_module(config.get('source_adapter',__name__))
    foundation,_parents,_bundle,baseline=_adapter.prepare(config,root)
    _tokenizer=load_tokenizer(baseline['tokenizer'])
    output=(root/config['output']).resolve();require(output.is_relative_to(root),'source output escapes repository')
    output.parent.mkdir(parents=True,exist_ok=True)
    names={str(Path(__file__).relative_to(root)),str(Path(_adapter.__file__).relative_to(root)),
        'runtime/world_model/full_source_views.py','runtime/world_model/source_task_reasoning.py',
        'runtime/world_model/s2_full_source.py','runtime/world_model/s2_full_source_corpus.py',
        'runtime/world_model/s2_shared_neighbor_sampling.py','scripts/build_world_model_s2_family_candidate.py',
        *config.get('implementation_files',[])}
    code={name:artifact(root/name) for name in sorted(names)}
    cases=tuple(sorted(next(iter(_parents.values()))['templates'],key=lambda c:int(c.split('.')[-1])))
    report,summaries,queries,source_units,split_groups={}, {}, {}, {}, {}
    with tempfile.TemporaryDirectory(prefix='.'+output.name+'-',dir=output.parent) as temporary:
        staging=Path(temporary)
        for split in ('train','validation'):
            jobs=[];populations={}
            for case in cases:
                frame,population=_adapter.frames(case,split,foundation,_parents,config)
                populations[case]=population
                require(frame,f'empty declared source frame: {split}/{case}')
                amount=min(config['sampling']['rows_per_case'][split],len(frame))
                chosen,probabilities,strata=draw_frame(frame,amount,case,split,config)
                for key in chosen:
                    coordinate=deepcopy(frame[key]);coordinate['sampling'].update(
                        eligible_realized_frame_size=len(frame),selected_before_validation=amount,
                        conditional_frame_inclusion_probability=1.0 if amount==len(frame) else probabilities[key])
                    jobs.append(coordinate)
                report[split+'/'+case]={'eligible_realized_frame':len(frame),'selected':amount,
                                      'anchor_layer_frame_sizes':strata}
                print(f'{split}/{case}: frame={len(frame)}, selected={amount}',flush=True)
            write_json(staging/(split+'_source_population.json'),populations)
            counts,failures=Counter(),defaultdict(Counter)
            subjects,units,layers=defaultdict(set),defaultdict(set),defaultdict(set)
            positive_layers=set();maximum=0;fallbacks=Counter()
            row_ids,model_traces,groups=set(),set(),set()
            with (staging/(split+'.jsonl')).open('wb') as rows,(staging/(split+'_checks.jsonl')).open('wb') as checks:
                with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
                    for coordinate,(row,check,error) in zip(jobs,pool.map(_work,jobs,chunksize=4)):
                        case=coordinate['case']
                        if error:failures[case][error]+=1;continue
                        trace=model_trace_sha256(row)
                        if row['row_id'] in row_ids or trace in model_traces:
                            failures[case]['duplicate saved row identity or model trace']+=1;continue
                        row_ids.add(row['row_id']);model_traces.add(trace)
                        groups.add(row['metadata'].get('split_unit'))
                        rows.write(row_bytes(row));checks.write(encoded({'row_id':row['row_id'],**check}))
                        counts[case]+=1;units[case].add(coordinate['unit']);layers[case].add(coordinate['domain']+'/'+coordinate['layer_id'])
                        genes=coordinate.get('gene_ids',[coordinate.get('gene_id')]);subjects[case].update(g for g in genes if g)
                        maximum=max(maximum,check['budget']['training_tokens']);fallbacks[case]+=check['fallback_reasoning_turns']
                        if coordinate['domain']=='stored' and any(g in _parents['stored']['view'].layers[coordinate['layer_id']].nodes for g in genes if g):
                            positive_layers.add(coordinate['layer_id'])
            require(all(counts[c] for c in cases),f'empty retained source cases: {split}: {dict(failures)}')
            queries[split]=set().union(*subjects.values());source_units[split]=set().union(*units.values())
            split_groups[split]=groups-{None}
            for case in cases:report[split+'/'+case].update(retained=counts[case],rejections=dict(failures[case]))
            summaries[split]={'rows':sum(counts.values()),'replacements':sum(counts.values()),
                'maximum_serialized_tokens':maximum,'canonical_layers_with_queried_members':len(positive_layers),
                'cases':{case:{'rows':counts[case],'semantic_units':len(units[case]),'distinct_subjects':len(subjects[case]),
                    'distinct_layers':len(layers[case]),'fallback_reasoning_turns':fallbacks[case]} for case in cases}}
            print(split,'retained',sum(counts.values()),'/',len(jobs),flush=True)
        if config.get('split_kind')!='pair':require(not queries['train']&queries['validation'],'query-subject pools overlap')
        require(not split_groups['train']&split_groups['validation'],'historical task split groups overlap')
        require(not source_units['train']&source_units['validation'],'source task pools overlap')
        legacy=pinned(config['legacy_validation'],root)
        def row_genes(row):
            meta=row['metadata'];return meta.get('gene_ids') or ([meta['gene_id']] if meta.get('gene_id') else [])
        legacy_genes={g for line in legacy.open() for g in row_genes(json.loads(line))}
        if config.get('split_kind')=='pair':
            legacy_groups={json.loads(line)['metadata']['split_unit'] for line in legacy.open()}
            require(not split_groups['train']&legacy_groups,'new training overlaps legacy validation source pairs')
        else:require(not queries['train']&legacy_genes,'new training overlaps legacy validation subjects')
        (staging/'legacy_validation.jsonl').write_bytes(legacy.read_bytes())
        protected={json.loads(line)['new_row_id'] for line in pinned(config['protected_source_changes'],root).open()}
        replay=[line for line in pinned(config['replay_train'],root).open('rb') if json.loads(line)['row_id'] in protected]
        require(len(replay)==len(protected),'protected source replay incomplete')
        (staging/'replay_train.jsonl').write_bytes(b''.join(replay));write_json(staging/'sampling_report.json',report)
        require(all(artifact(root/name)==pin for name,pin in code.items()),'source implementation changed during build')
        for name,digest in config['frozen_evaluator_files'].items():
            require(artifact(root/name)['sha256']==digest,'frozen evaluator changed: '+name)
        manifest={'schema_version':'mentor-rl-s2-full-source-candidate-v1','candidate_id':config['candidate_id'],
            'family':config['family'],'config':{'path':str(config_path.relative_to(root)),**artifact(config_path)},
            'foundation_build_id':config['foundation_build_id'],'splits':summaries,'protected_replay_rows':len(replay),
            'source_domains':{d:{'multiplex_id':p['view'].multiplex_id,'graph_version':p['view'].graph_version,
                'layers':len(p['view'].layer_order),'genes':len(p['view'].multiplex_nodes),
                'representation':p['representation'],'receipt':p['receipt']} for d,p in _parents.items()},
            'validator':_adapter.__name__+'.validate_candidate_row','legacy_validation_unchanged':True,
            'source_and_visible_prefix_checks_pass':True,'all_published_gold_budgets_pass':True,
            'serialized_production_adapter_roundtrips_pass':True,'train_validation_query_overlap':len(queries['train']&queries['validation']),
            'train_legacy_validation_query_overlap':len(queries['train']&legacy_genes),
            'historical_task_split_groups_disjoint':True,'split_kind':config.get('split_kind','gene'),
            'scored_evaluator_and_panels_unchanged':True,
            'probability_note':'Proposal probabilities and conditional realized-frame draw probabilities remain separate; no marginal deduplicated-task inclusion probability is claimed.',
            'production_ready':False,'remaining':['Full v5 assembly and mixture/contract routing checks',
                'Training and unchanged-evaluator generation evaluation; accuracy gains unmeasured'],
            'code':code,'files':{p.name:artifact(p) for p in sorted(staging.iterdir())}}
        manifest['build_id']=fingerprint(manifest);write_json(staging/'manifest.json',manifest);publish(staging,output)
    return manifest
