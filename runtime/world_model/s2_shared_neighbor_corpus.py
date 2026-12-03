"""Full-source S2.7 authoring with unchanged neighbor tools and answer schema.

Only task-relevant layer metadata is exposed; every exposed native layer and
the multiplex-wide membership inventory remain complete. Frozen constructors
are dependency-bound to declared page sizes, then independently replayed.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import multiprocessing
from pathlib import Path
import tempfile
from types import FunctionType, MappingProxyType, SimpleNamespace

from . import s2_7_corpus as corpus, s2_7_reasoning_v3 as reasoning, s2_7_trace_rollout_v2 as execution
from .s1_prompt_banks import load_s2_prompt_banks
from .s2_2_identity import get_symbols
from .s2_3_tokens import load_tokenizer
from .s2_audit_cases_7_10 import CASE_BINDINGS, matches
from .s2_case_specs_v2 import encoded, fingerprint as trace_hash, load_case_specs
from .s2_full_source import load_sources
from .s2_full_source_corpus import draw_frame
from .s2_reasoning_checks_v4 import unseen_values
from .s2_shared_neighbor_sampling import CASES, MATCHED, build_frames
from .s2_trace_plan_v2 import TraceTask
from .s2_trace_policy_v2 import PublicGraph
from .s2_trace_validation_semantics_v2 import inspect_prefix
from .s2_trace_validation_v2 import _decision, _inventory
from .s2_7_trace_validation_v2 import _arithmetic
from .source_foundation import artifact, canonical, fingerprint, gene_split, pinned, require, write_json


@dataclass(frozen=True)
class LayerView:
    multiplex_id: str
    graph_version: str
    layers: object
    multiplex_nodes: frozenset
    manifest_sha256: str
    source_pins: tuple

    @property
    def layer_order(self):
        return tuple(self.layers)


class LayerIndex:
    def __init__(self, parent, view):
        self.parent, self.view = parent, view

    def directions(self, layer):
        require(layer in self.view.layers, 'layer is outside supplied operation metadata')
        return self.parent.directions(layer)

    def neighbors(self, layer, gene, direction):
        require(layer in self.view.layers, 'layer is outside supplied operation metadata')
        return self.parent.neighbors(layer, gene, direction)


SCOPE_RULE = ('\n\nFor this single-layer task, active_graph.layers supplies the registered metadata relevant '
              'to the request; it is not an exhaustive multiplex inventory. Each supplied layer uses its '
              'complete source adjacency. Global membership always refers to the entire pinned multiplex, '
              'including genes outside the requested layer. The named source representation determines '
              'direction and weight precision; a stored symmetric float32 layer does not establish original directed arcs.')


def prepare(config, root, *, lattice=None):
    from .s2_context_sampling import SCOPE_RULE as lattice_scope
    if lattice is None:
        foundation, registry, contexts = load_sources(config, root)
        require(config['split_policy'] == foundation.manifest['config']['split_policy'], 'split policy differs from foundation')
        bundle = load_case_specs(pinned(config['case_specs'], root))
    else:
        context, registry, bundle, _, _ = lattice
        foundation, contexts = None, {'lattice': context}
    contract = corpus.load_build_contract()
    contract['system_prompt'] += lattice_scope if lattice else SCOPE_RULE
    bank = load_s2_prompt_banks(contract['prompt_bank'])
    entries = json.loads(pinned(config['case_metadata'], root).read_text())['case_entries']
    entries = {e['case_id']: e for e in entries if e['family'] == 'S2.7'}
    symbols = set()
    for gene in registry.symbols_by_id:
        try:
            symbol = get_symbols([gene], registry)[0]
        except ValueError:
            continue
        identity = foundation.resolve(symbol) if foundation is not None else None
        if foundation is None or identity and identity['subject_sampling_eligible']:
            symbols.add(gene)
    for domain, context in contexts.items():
        view = context['view']
        groups = {g: gene_split(g, config['split_policy']) for g in view.multiplex_nodes | registry.symbols_by_id.keys()}
        union_pools = {s: (foundation.subject_pool(s) if foundation is not None else
                           tuple(sorted(g for g, (_, split) in groups.items() if split == s)))
                       for s in ('train', 'validation', 'test')}
        context.update(domain=domain, contract=contract, bank=bank, registry=registry, groups=groups,
            seed=config['split_policy']['seed'], symbol_eligible=symbols, entries=entries, union_pools=union_pools,
            global_pools={s: sorted(g for g in view.multiplex_nodes if groups[g][1] == s) for s in ('train', 'validation', 'test')},
            outside_pools={s: sorted(g for g in registry.symbols_by_id if g not in view.multiplex_nodes and groups[g][1] == s)
                           for s in ('train', 'validation', 'test')},
            layer_indices={n: i for i, n in enumerate(view.layer_order)}, task_contexts={})
        context['global_membership_sha256'] = fingerprint(sorted(view.multiplex_nodes))
    return foundation, contexts, bundle


def task_context(parent, layer):
    if layer not in parent['task_contexts']:
        source = parent['view']
        view = source if parent['domain']=='lattice' else LayerView(
            source.multiplex_id, source.graph_version, MappingProxyType({layer: source.layers[layer]}),
            source.multiplex_nodes, source.manifest_sha256, source.source_pins)
        index = LayerIndex(parent['native_index'], view)
        context = {**parent, 'view': view, 'native_index': index, 'index': SimpleNamespace(native_index=index),
                   '_rollout_public': PublicGraph.from_view(view), '_rollout_runtimes': {}}
        receipt = {'parent_source': parent['receipt'], 'supplied_metadata_layers': list(view.layer_order),
                   'global_membership_count': len(view.multiplex_nodes),
                   'global_membership_sha256': parent['global_membership_sha256']}
        context['_rollout_source_replay'] = SimpleNamespace(receipt=receipt)
        parent['task_contexts'][layer] = context
    return parent['task_contexts'][layer]


def transport_for(config):
    def transport(view, index, fact, variant):
        value = corpus._transport(view, index, fact, variant)
        if value['page_size'] is not None:
            value['page_size'] = config['sampling']['page_size']
        if value['overlap']:
            require(value['page_size'] > value['overlap'], 'overlap consumes the entire page')
        return value
    return transport


def bound_function(function, **dependencies):
    """Supply explicit dependencies without editing pinned code/module globals."""
    return FunctionType(function.__code__, {**function.__globals__, **dependencies},
                        function.__name__, function.__defaults__, function.__closure__)


def validate_source(row, context, config):
    validator = bound_function(corpus.validate_row, _transport=transport_for(config))
    validator(row, context['view'], index=context['native_index'], bank=context['bank'],
              contract=context['contract'], registry=context['registry'])
    meta = row['metadata']; case = meta['catalog_case_id']
    classified = dict(row)
    a, b = [q['gene_id'] for q in meta['queries']]
    direction = 'out' if context['view'].layers[meta['layer_id']].directed else 'undirected'
    adjacent = b in {g for g, _ in context['native_index'].neighbors(meta['layer_id'], a, direction)}
    classified['_audit_source'] = {'input_pair_adjacent': adjacent,
                                  'directed': context['view'].layers[meta['layer_id']].directed}
    require(matches(case, classified), f'native row fails {case} predicate')
    entry = context['entries'][case]; answer = row['messages'][-1]['content']
    require(answer['status'] == entry['status'] and answer['continuation_decision'] == entry['continuation_decision'],
            'approved case completion changed')
    require(entry['framing_hint'] in (None, meta['framing']), 'approved framing changed')
    errors = [m['content'] for m in row['messages'] if m['role'] == 'tool' and m['content']['status'] == 'error']
    from .s2_corpus import _failure
    expected = {9: [_failure(None)], 10: [_failure(1)], 11: [_failure(1), _failure(0)], 14: [_failure(None)]}
    require(errors == expected.get(int(case.split('.')[-1]), []), 'fault schedule changed')


def validate_plan(plan, row, context, config):
    validate_source(row, context, config)
    require(plan['public_graph'] == context['_rollout_public'].to_dict() and
            plan['execution_source'] == context['_rollout_source_replay'].receipt, 'source receipt changed')
    require(plan['transport'] == execution._transport(row), 'transport differs from source-validated row')
    failures = 0
    for i, turn in enumerate(plan['turns']):
        visible = [r for r in plan['records'] if r['available_at'] <= i]
        observations = [r['observation'] for r in visible if r['observation']['status'] != 'error']
        proof = inspect_prefix(plan['task'], plan['public_graph'], observations)
        used = list(dict.fromkeys(trace_hash(o) for o in proof['used_observations']))
        require(turn['visible_record_ids'] == [r['record_id'] for r in visible] and turn['used_record_ids'] == used,
                'prefix evidence inventory changed')
        require(turn['evidence_inventory'] == _inventory(visible, used, plan['public_graph']['graph_version']), 'evidence sufficiency inventory changed')
        require(turn['result'] == proof['result'] and turn['provenance'] == proof['provenance']
                and turn['missing_work']['coverage'] == proof['coverage'], 'prefix result exceeds visible evidence')
        previous = plan['tool_events'][i - 1] if i else None
        require(turn['decision'] == _decision(plan['task'], proof, previous, failures), 'next action changed')
        call = proof['next_call'] if turn['decision']['kind'] in ('call', 'retry') else None
        require(turn['missing_work']['next_call'] == call, 'primitive order or cursor changed')
        _arithmetic(plan['task'], plan['public_graph'], visible, proof, turn)
        if call:
            event = plan['tool_events'][i]
            require(call == event['call'], 'source acquisition changed')
            failures = failures + 1 if event['response']['status'] == 'error' else 0
    answer = row['messages'][-1]['content']
    require(all(plan['terminal'][k] == answer[k] for k in ('status', 'provenance', 'result', 'continuation_decision')),
            'terminal result changed')
    require([m['tool_call'] for m in row['messages'] if 'tool_call' in m] == [e['call'] for e in plan['tool_events']]
            and [m['content'] for m in row['messages'] if m['role'] == 'tool'] == [e['response'] for e in plan['tool_events']],
            'source events changed')


def render_turn(plan, index, operand_limit=None):
    turn = plan['turns'][index]
    result = turn['result']
    if operand_limit is not None and result is not None and turn['decision']['kind'] in ('stop', 'continue'):
        visible = [r for r in plan['records'] if r['available_at'] <= index and r['record_id'] in turn['used_record_ids']]
        observations = [r['observation'] for r in visible]
        largest = max((len((o.get('result') or {}).get('neighbors') or []) for o in observations), default=0)
        if largest > operand_limit:
            evidence = reasoning.items(e for o in observations for e in reasoning.evidence_ids(o))
            suffix = (f"The distinct shared IDs are {reasoning.items(result['shared_neighbors'])}; all three shared-set counts are {len(result['shared_neighbors'])}. "
                      + ('This completes the requested workflow step; continue.' if turn['decision']['kind'] == 'continue' else 'This completes the standalone request; stop.'))
            if turn['empty_set_proof']:
                empty = turn['empty_set_proof']['basis']['empty_query']
                require(not result['shared_neighbors'] and all(m['present_in_multiplex'] for m in result['input_memberships']),
                        'empty proof lacks global prerequisites')
                return (f"Evidence {evidence} confirms both global prerequisites and the complete {reasoning.role(empty)} set is empty. "
                        'Its intersection with any defined opposite role is empty; the opposite list members need no further enumeration. ' + suffix)
            arithmetic = turn['union_containment_proof'] or turn
            intersection = next((d for d in arithmetic['derivations'] if d['operation'] == 'set_intersection'), None)
            if intersection is not None:
                values = [v['value'] for v in intersection['inputs']]
                small, large = sorted(values, key=len)
                if len(small) <= operand_limit:
                    shared = sorted(set(small) & set(large))
                    require(shared == intersection['output'] == result['shared_neighbors'], 'membership probes disagree with exact intersection')
                    if not small:
                        return (f"Evidence {evidence} supplies the complete role sets. The smaller role set is empty; "
                                'its intersection with any defined opposite role is empty. ' + suffix)
                    probes = '; '.join(f'{g} is ' + ('present' if g in set(large) else 'absent') for g in small)
                    return (f"Evidence {evidence} supplies the role sets. Use the smaller set {reasoning.items(small)} as candidates "
                            f"against the other visible set of {len(large)} distinct IDs: {probes}. " + suffix)
    text = reasoning.render_turn(plan, index)
    if index or plan['turns'][index]['decision']['reason_code'] == 'UNKNOWN_LAYER':
        return text
    task, turn = plan['task'], plan['turns'][index]
    identities = {v['literal']: v['gene_id'] for v in turn['identities'] if v['state'] == 'resolved'}
    roles = [{**q, 'gene_id': identities.get(q['gene_id'], q['gene_id'])} for q in task['request']['queries']]
    required = corpus._atomic({'queries': roles})
    inputs = ', then '.join(reasoning.role(q) for q in required)
    prefix = f"The requested roles are {reasoning.role(roles[0])} and {reasoning.role(roles[1])}; their distinct primitive inputs, in first-use order, are {inputs}. "
    if roles[0]['gene_id'] == roles[1]['gene_id'] and roles[0]['direction'] != roles[1]['direction']:
        prefix += 'The same gene in different directions still requires different native sets. '
    return prefix + text


def author(coordinate, parent, bundle, config):
    context = task_context(parent, coordinate['layer_id'])
    case = coordinate['case']; number = int(case.split('.')[-1]); split = coordinate['split']
    fact = corpus.fact_from_queries(context['view'], context['native_index'], coordinate['layer_id'],
        coordinate['queries'], config['split_policy']['seed'], split=split, category='full_source_ordered_roles')
    variant = CASE_BINDINGS[case]['variants'][0]
    if number == 13:
        choices = config['sampling']['paging_variants']
        variant = choices[int(fingerprint(['paging_variant', coordinate['unit']])[:16], 16) % len(choices)]
    entry = context['entries'][case]
    framing = entry['framing_hint'] or ('step' if number in (9, 11) else 'direct')
    wording = int(fingerprint([config['sampling']['seed'], 'wording', coordinate['unit']])[:16], 16)
    request = wording % len(context['contract']['_requests']['diagnostic_requests'][split]['unknown_layer'] if number == 22
                           else context['contract']['_requests'][split][corpus._kind([d for _, d in fact.queries])])
    if number == 22:
        row = corpus.build_diagnostic(context['view'], fact, framing, request, context['bank'], context['contract'], seed=context['seed'], kind='unknown_layer')
    else:
        constructor = bound_function(corpus.build_row, _transport=transport_for(config))
        row = constructor(context['view'], fact, framing, variant, request, context['bank'], context['contract'],
            index=context['native_index'], registry=context['registry'], seed=context['seed'])
    row['metadata']['catalog_case_id'] = case
    wrapper = (wording // 7) % len(context['bank'][split][framing])
    # Rebind the wrapper independently without changing the frozen core request.
    from .s2_7_prompts import render_s2_7_request, render_s2_7_diagnostic_request
    if number == 22:
        literal, _, _ = corpus._diagnostic_request(context['view'], fact, 'unknown_layer')
        core = render_s2_7_diagnostic_request(context['contract']['_requests'], split=split,
            kind='unknown_layer', variant_index=request, **literal)
    else:
        core = render_s2_7_request(context['contract']['_requests'], split=split, variant_index=request,
            multiplex_id=context['view'].multiplex_id, layer_id=fact.layer_id,
            genes=row['metadata']['input_genes'], directions=row['metadata']['directions'])
    row['messages'][2]['content'] = context['bank'][split][framing][wrapper].format(request=core)
    row['metadata']['wrapper_index'] = wrapper
    validate_source(row, context, config)
    literal_layer = 'TFs:missing_context' if number == 22 else fact.layer_id
    task = TraceTask(case, {'multiplex_id': context['view'].multiplex_id, 'layer_id': literal_layer,
        'queries': [{'gene_id': g, 'direction': d} for g, d in zip(row['metadata']['input_genes'], row['metadata']['directions'])]},
        framing=framing, split=split, workflow_target=execution.CONTINUATION_TARGET if framing == 'step' else None)
    observations = json.loads(row['messages'][1]['content'])['observations']
    responses = [m['content'] for m in row['messages'] if m['role'] == 'tool']
    schedule = [False if r['status'] != 'error' else 1 if 'retries_remaining=1' in r['message']
                else 0 if 'retries_remaining=0' in r['message'] else None for r in responses]
    compiler = bound_function(execution.compile_plan, _faults=lambda case: {'get_neighbors': schedule} if schedule else {})
    plan = compiler(task, observations, execution._acquisition_labels(row), context, bundle, transport=execution._transport(row))
    validate_plan(plan, row, context, config)
    from .source_task_reasoning import render_react_turn
    for i, message in enumerate(m for m in row['messages'][3:] if m['role'] == 'assistant'):
        render = lambda: render_turn(plan, i, config['sampling'].get('reasoning_operand_limit'))
        message['thinking'] = render_react_turn(plan, i, render) if parent['domain']=='lattice' else render()
    row['metadata'].update(source_domain=parent['domain'], source_representation=parent['representation'],
        source_unit=coordinate['unit'], source_sampling=coordinate['sampling'],
        full_source_global_membership_count=len(parent['view'].multiplex_nodes))
    row['row_id'] = 's27full_' + fingerprint([row['row_id'], config['candidate_id'], coordinate['unit']])[:32]
    validate_source(row, context, config)
    return row, plan


def validate_candidate_row(row, contexts, config):
    meta = row['metadata']; parent = contexts[meta['source_domain']]
    require(meta['source_representation'] == parent['representation'], 'source representation changed')
    require(not unseen_values(row), 'reasoning contains an unseen identifier or answer field')
    validate_source(row, task_context(parent, meta['layer_id']), config)


def row_bytes(row):
    """Preserve the native message field order required by the training contract."""
    return (json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()


def _work(coordinate):
    from scripts.audit_world_model_s2_gold_budgets_v3 import measure_row
    try:
        row, plan = author(coordinate, _contexts[coordinate['domain']], _bundle, _config)
        row = json.loads(row_bytes(row))
        validate_candidate_row(row, _contexts, _config)
        require(not unseen_values(row), f'unseen reasoning values: {unseen_values(row)[:3]}')
        measurement = deepcopy(row); measurement['metadata']['split'] = 'train'
        budget = measure_row(measurement, _tokenizer)
        require(not budget['violations'], 'token budget: ' + ', '.join(budget['violations']))
        return row, {'plan_id': plan['plan_id'], 'source_unit': coordinate['unit'], 'budget': budget}, None
    except (ValueError, KeyError, TypeError, AssertionError, StopIteration) as error:
        return None, coordinate, f'{type(error).__name__}: {str(error)[:350]}'


def build_candidate(config_path, workers, root):
    global _config, _contexts, _bundle, _tokenizer
    from scripts.freeze_world_model_s2_baseline import publish
    _config = config = json.loads(config_path.read_text())
    require(workers > 0 and config['family'] == 'S2.7', 'invalid shared-neighbor build')
    foundation, _contexts, _bundle = prepare(config, root)
    baseline = json.loads(pinned(_bundle['baseline'], root).read_text()); _tokenizer = load_tokenizer(baseline['tokenizer'])
    output = (root / config['output']).resolve(); require(output.is_relative_to(root), 'output escapes repository')
    output.parent.mkdir(parents=True, exist_ok=True)
    paths = [Path(__file__), root / 'runtime/world_model/s2_shared_neighbor_sampling.py',
             root / 'scripts/build_world_model_s2_family_candidate.py', root / 'runtime/world_model/s2_full_source.py',
             root / 'runtime/world_model/s2_full_source_corpus.py']
    code = {str(p.relative_to(root)): artifact(p) for p in paths}
    report, summaries, split_genes = {}, {}, {}
    with tempfile.TemporaryDirectory(prefix='.' + output.name + '-', dir=output.parent) as temp:
        staging = Path(temp)
        for split in ('train', 'validation'):
            frames, population_report = build_frames(foundation, _contexts, split, config)
            jobs = []
            for case, frame in frames.items():
                amount = min(config['sampling']['rows_per_case'][split], len(frame))
                draw_case = 'matched_positive' if int(case.split('.')[-1]) in MATCHED else case
                chosen, probabilities, strata = draw_frame(frame, amount, draw_case, split, config)
                require(chosen, f'empty declared frame for {split}/{case}')
                for key in chosen:
                    c = frame[key]; c['sampling'].update(conditional_frame_inclusion_probability=probabilities[key],
                        eligible_realized_frame_size=len(frame), selected_before_validation=amount)
                    jobs.append(c)
                report[split + '/' + case] = {'eligible_realized_frame': len(frame), 'selected': amount,
                    'anchor_layer_frame_sizes': strata, 'draw_namespace': draw_case}
                print(f'{split}/{case}: frame={len(frame)}, selected={amount}', flush=True)
            write_json(staging / (split + '_population.json'), population_report)
            counts, rejected = Counter(), defaultdict(Counter)
            subjects, units, layers = defaultdict(set), defaultdict(set), defaultdict(set)
            maximum = 0; positive_layers = set(); query_subjects = set()
            with (staging / (split + '.jsonl')).open('wb') as handle, (staging / (split + '_checks.jsonl')).open('wb') as checks:
                with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool:
                    for coordinate, (row, check, error) in zip(jobs, pool.map(_work, jobs, chunksize=4)):
                        case = coordinate['case']
                        if error:
                            rejected[case][error] += 1; continue
                        handle.write(row_bytes(row)); checks.write(encoded({'row_id': row['row_id'], **check}))
                        meta = row['metadata']; counts[case] += 1; units[case].add(meta['source_unit']); layers[case].add(meta['layer_id'])
                        subjects[case].update(q['gene_id'] for q in meta['queries']); query_subjects.update(q['gene_id'] for q in meta['queries'])
                        maximum = max(maximum, check['budget']['training_tokens'])
                        observations = json.loads(row['messages'][1]['content'])['observations']
                        observations += [m['content'] for m in row['messages'] if m['role'] == 'tool' and m['content']['status'] == 'resolved']
                        if meta['source_domain'] == 'stored' and any((o.get('result') or {}).get('neighbors') for o in observations):
                            positive_layers.add(meta['layer_id'])
            require(all(counts[c] for c in CASES), f'empty retained {split} cases: {dict(rejected)}')
            for case in CASES:
                report[split + '/' + case].update(retained=counts[case], rejections=dict(rejected[case]))
            summaries[split] = {'rows': sum(counts.values()), 'replacements': sum(counts.values()),
                'maximum_serialized_tokens': maximum, 'canonical_positive_evidence_layers': len(positive_layers),
                'cases': {c: {'rows': counts[c], 'semantic_units': len(units[c]), 'distinct_subjects': len(subjects[c]),
                              'distinct_layers': len(layers[c])} for c in CASES}}
            split_genes[split] = query_subjects
            print(f'{split}: retained {sum(counts.values())}/{len(jobs)} source rows', flush=True)
        require(not split_genes['train'] & split_genes['validation'], 'query subjects cross splits')
        legacy = pinned(config['legacy_validation'], root)
        legacy_rows = [json.loads(line) for line in legacy.open()]
        require(not split_genes['train'] & {q['gene_id'] for r in legacy_rows for q in r['metadata']['queries']}, 'training overlaps legacy validation')
        (staging / 'legacy_validation.jsonl').write_bytes(legacy.read_bytes())
        protected = {json.loads(line)['new_row_id'] for line in pinned(config['protected_source_changes'], root).open()}
        replay = [line for line in pinned(config['replay_train'], root).open('rb') if json.loads(line)['row_id'] in protected]
        require(len(replay) == len(protected), 'protected rows are missing')
        require(all(gene_split(q['gene_id'], config['split_policy'])[1] == 'train' for line in replay for q in json.loads(line)['metadata']['queries']), 'replay subject crosses splits')
        (staging / 'replay_train.jsonl').write_bytes(b''.join(replay)); write_json(staging / 'sampling_report.json', report)
        require(all(artifact(root / name) == pin for name, pin in code.items()), 'implementation changed during build')
        for name, sha in config['frozen_evaluator_files'].items():
            require(hashlib.sha256((root / name).read_bytes()).hexdigest() == sha, 'frozen evaluator changed: ' + name)
        manifest = {'schema_version': 'mentor-rl-s2-full-source-candidate-v1', 'candidate_id': config['candidate_id'],
            'family': config['family'], 'config': {'path': str(config_path.relative_to(root)), **artifact(config_path)},
            'foundation_build_id': config['foundation_build_id'], 'splits': summaries, 'protected_replay_rows': len(replay),
            'source_domains': {d: {'multiplex_id': c['view'].multiplex_id, 'graph_version': c['view'].graph_version,
                'layers': len(c['view'].layer_order), 'genes': len(c['view'].multiplex_nodes), 'representation': c['representation'],
                'receipt': c['receipt']} for d, c in _contexts.items()},
            'source_and_visible_prefix_checks_pass': True, 'all_published_gold_budgets_pass': True,
            'legacy_tool_and_answer_schema_unchanged': True, 'scored_evaluator_and_panels_unchanged': True,
            'legacy_validation_unchanged': True, 'train_validation_query_overlap': 0,
            'validator': 'runtime.world_model.s2_shared_neighbor_corpus.validate_candidate_row',
            'probability_note': 'Recorded anchor, partner-frame and conditional final-draw probabilities are distinct; no unconditional semantic-pair inclusion probability is claimed.',
            'production_ready': False, 'remaining': ['Full S2 v5 assembly and mixture/compatibility checks', 'Training and unchanged-evaluator generation evaluation; accuracy gains are unmeasured'],
            'code': code, 'files': {p.name: artifact(p) for p in sorted(staging.iterdir())}}
        manifest['build_id'] = fingerprint(manifest); write_json(staging / 'manifest.json', manifest); publish(staging, output)
    return manifest
