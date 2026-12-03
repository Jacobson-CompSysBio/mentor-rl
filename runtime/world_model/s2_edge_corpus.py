"""Full-source edge acquisition with literal reference order and native truth.

Historical constructors and validators are dependency-bound to complete source
views. Only their incidental identifier-sort restriction is replaced; numbered
case predicates, evidence rules, native directions and fault schedules remain.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
import multiprocessing
from pathlib import Path
import tempfile
from types import FunctionType, SimpleNamespace

import numpy as np

from . import s2_1_production as production, s2_1_reasoning_v3 as reasoning
from . import s2_1_trace_rollout_v2 as execution
from .full_source_views import task_view, TaskIndex
from .s2_1_trace_validation_v2 import _prefix
from .s2_2_identity import get_symbols, load_registry_context
from .s2_3_tokens import load_tokenizer
from .s2_case_specs_v2 import encoded, load_case_specs, validate_case_specs, fingerprint as trace_hash
from .s2_context_sampling import ContextNeighborIndex, ContextSampler
from .s2_corpus import _pair_group, SCHEMA_VERSION
from .s2_full_source import load_sources
from .s2_full_source_corpus import draw_frame, row_bytes
from .s2_production_adapter import flatten_row, tools_sha256
from .s2_production_identity import model_trace_sha256
from .s2_reasoning_checks_v4 import unseen_values
from .s2_shared_neighbor_sampling import anchors
from .s2_trace_plan_v2 import TraceTask
from .s2_trace_policy_v2 import PublicGraph
from .s2_trace_validation_v2 import _decision
from .s2_trace_validation_values_v2 import validate_values
from .source_foundation import artifact, fingerprint, pinned, require, write_json
from .source_task_reasoning import render_react_turn

CASES = tuple(production.CASE_BINDINGS)
SCOPE_RULE = ('\n\nThe harness lists task-relevant registered layers with complete native adjacency. '
              'Multiplex membership always refers to the entire pinned graph, including genes outside '
              'those layers. The named stored CSR representation is symmetric float32; its TF labels '
              'do not supply original directed arrows or original decimal weights.')
LATTICE_SCOPE_RULE = ('\n\nThe active graph is the named lattice context at the stated graph version. '
                      'The harness lists every layer of this context with its native directedness. '
                      'Use only evidence that matches the requested context, layer, and direction.')


def validate_predicate(view, fact, predicate, index, registry):
    """Check reviewed source states without restricting ID lexical order."""
    first, second = fact.gene_ids
    require(first != second, 'an edge task requires distinct endpoints')
    layer = view.layers[fact.layer_id]
    directed = predicate.startswith('d') or predicate.startswith('reciprocal')
    require(layer.directed == directed, 'case representation differs')
    missing = set(fact.gene_ids) - view.multiplex_nodes
    outside = (set(fact.gene_ids) & view.multiplex_nodes) - layer.nodes
    pair = (first, second) if directed else tuple(sorted(fact.gene_ids))
    exists, reverse = pair in layer.edges, (second, first) in layer.edges
    if predicate in ('outside_multiplex', 'directed_missing'):
        valid = len(missing) == 1 and not outside
    elif predicate == 'outside_layer':
        valid = not missing and len(outside) == 1
    elif missing or outside:
        valid = False
    elif predicate in ('uneg', 'uneg_bounded', 'dneither', 'dsink'):
        valid = not exists and (predicate != 'dneither' or not reverse)
        if predicate == 'uneg_bounded':
            valid &= len(index.neighbors(fact.layer_id, first, 'undirected')) > 1
        if predicate == 'dsink':
            valid &= not index.neighbors(fact.layer_id, first, 'out') and reverse
    elif predicate == 'dreverse':
        valid = not exists and reverse
    else:
        valid = exists
        if predicate == 'dpos': valid &= not reverse
        if predicate.startswith('reciprocal'): valid &= reverse
        native = index.neighbors(fact.layer_id, first, 'out' if directed else 'undirected')
        if predicate.endswith('_omit'): valid &= len(native) > 1 and native[0][0] != second
        if predicate == 'upos_top': valid &= len(native) > 1 and native[0][0] == second
        if predicate == 'identity': get_symbols(fact.gene_ids, registry)
    require(valid, 'source pair does not satisfy its reviewed case predicate')


_validate_native = FunctionType(production.validate_case_row.__code__,
    {**production.validate_case_row.__globals__, '_assert_source_predicate': validate_predicate})


def prepare(config, root):
    foundation, registry, contexts = load_sources(config, root)
    contract = production.load_build_contract()
    contract['system_prompt'] += SCOPE_RULE
    contract['_registry'] = registry
    bundle = load_case_specs(pinned(config['case_specs'], root))
    for domain, parent in contexts.items():
        parent.update(domain=domain, registry=registry, contract=contract, seed=config['split_policy']['seed'],
                      task_contexts={})
    return foundation, contexts, bundle


def scoped_context(parent, layer):
    if layer not in parent['task_contexts']:
        if parent['domain'] == 'lattice':
            view, native = parent['view'], parent['native_index']
        else:
            names = parent['view'].layer_order
            companion = names[(names.index(layer) + 1) % len(names)]
            view = task_view(parent, (layer, companion))
            native = TaskIndex(parent['native_index'], view)
        context = {**parent, 'view': view, 'native_index': native, 'index': SimpleNamespace(native_index=native)}
        context['_rollout_public'] = PublicGraph.from_view(view)
        context['_rollout_replay'] = SimpleNamespace(receipt={**parent['receipt'],
            'task_layers': list(view.layer_order), 'global_membership_count': len(view.multiplex_nodes)})
        parent['task_contexts'][layer] = context
    return parent['task_contexts'][layer]


def _draw(values, amount, key, *, ordered=False):
    values = values if ordered else sorted(values)
    if not values: return []
    count = min(amount, len(values))
    rng = np.random.Generator(np.random.PCG64(int(fingerprint(key)[:16], 16)))
    return [values[int(i)] for i in sorted(rng.choice(len(values), count, replace=False))]


def source_frames(predicate, foundation, contexts, config, *, requested_split=None):
    """Propose full-population anchors/partners; pair hashes preassign split pools.

    Anchor and partner probabilities describe proposal paths. Deduplicated pair
    probabilities are deliberately not claimed. Rejected proposals are counted;
    generation never refills a rejected slot to manufacture a quota.
    """
    directed = predicate.startswith(('d', 'reciprocal'))
    domain = 'lattice' if 'lattice' in contexts else 'native' if directed else 'stored'
    parent = contexts[domain]; view, index = parent['view'], parent['native_index']
    registry_outside = sorted(parent['registry'].symbols_by_id.keys() - view.multiplex_nodes)
    frames = {'train': {}, 'validation': {}}
    if domain == 'lattice' and requested_split == 'test':
        frames = {'test': {}}
    rejected, cells = Counter(), []
    family = 'oneway' if predicate in ('dpos', 'dreverse') else predicate
    for layer in view.layer_order:
        if view.layers[layer].directed != directed: continue
        direction = 'out' if directed else 'undirected'
        members = sorted(view.layers[layer].nodes)
        outside_layer = sorted(view.multiplex_nodes - view.layers[layer].nodes)
        if domain == 'stored':
            i = foundation.graph.layer_names.index(layer)
            degrees = {g: int(foundation.degrees[i, foundation.genes[g]['graph_column']]) for g in members}
        elif domain == 'native':
            degrees = {g: len(index.neighbors(layer, g, direction)) for g in members}
        else:
            degrees = index.degrees(layer, direction)
        sampling_key = [config['sampling']['seed'], domain, layer]
        if domain == 'lattice':
            sampling_key.extend((view.multiplex_id, view.graph_version))
        candidates = list(anchors(members, degrees, key=sampling_key, config=config, native=directed))
        for first, probability in candidates:
            native = index.neighbors(layer, first, direction)
            neighbor_ids = {g for g, _ in native}
            if predicate in ('outside_multiplex', 'directed_missing'):
                population = registry_outside
            elif predicate == 'outside_layer':
                population = outside_layer
            elif predicate in ('uneg', 'uneg_bounded', 'dneither'):
                population = members
            elif predicate == 'dsink':
                population = [g for g, _ in index.neighbors(layer, first, 'in')] if not native else []
            elif predicate == 'upos_top':
                population = [native[0][0]] if len(native) > 1 else []
            else:
                population = [g for g, _ in native if g != first]
                if predicate.endswith('_omit') and native:
                    population = [g for g in population if g != native[0][0]]
                if predicate in ('dpos', 'dreverse'):
                    population = [g for g in population if first not in dict(index.neighbors(layer, g, 'out'))]
                if predicate.startswith('reciprocal'):
                    population = [g for g in population if first in dict(index.neighbors(layer, g, 'out'))]
                if predicate == 'identity':
                    eligible = []
                    for g in population:
                        try:
                            symbols = get_symbols((first, g), parent['registry'])
                            if foundation is None or all((r := foundation.resolve(symbol))
                                                        and r['subject_sampling_eligible'] for symbol in symbols):
                                eligible.append(g)
                        except ValueError: pass
                    population = eligible
            amount = min(config['sampling']['partners_per_anchor'], len(population))
            cells.append({'layer_id': layer, 'anchor': first, 'partner_population': len(population),
                          'partner_draws': amount, **probability})
            sorted_pool = predicate in ('outside_multiplex', 'directed_missing', 'outside_layer', 'uneg', 'uneg_bounded', 'dneither')
            for second in _draw(population, amount, [*sampling_key, family, first], ordered=sorted_pool):
                if second == first or predicate in ('uneg', 'uneg_bounded', 'dneither') and second in neighbor_ids:
                    rejected['partner does not satisfy negative predicate'] += 1; continue
                if predicate == 'dneither' and first in dict(index.neighbors(layer, second, 'out')):
                    rejected['reverse arrow exists'] += 1; continue
                if predicate == 'uneg_bounded' and len(native) < 2:
                    rejected['bounded negative requires nontrivial native list'] += 1; continue
                if predicate.endswith('_omit') and len(native) < 2:
                    rejected['omission requires nontrivial native list'] += 1; continue
                pair = [second, first] if predicate in ('dreverse', 'reciprocal_reverse') else [first, second]
                unit, split = _pair_group(pair, config['split_policy']['seed'])
                if split == 'test' and 'test' not in frames:
                    rejected['sealed source-pair pool'] += 1; continue
                if requested_split is not None and split != requested_split:
                    rejected['pair assigned to a different split'] += 1; continue
                key_fields = [domain, layer, sorted(pair)]
                if domain == 'lattice':
                    key_fields.extend((view.multiplex_id, view.graph_version))
                key = fingerprint(key_fields)
                frames[split].setdefault(key, {'domain': domain, 'layer_id': layer, 'gene_ids': pair,
                    'unit': key, 'split_unit': unit, 'split': split, 'sampling': {
                        **probability, 'anchor_layer': layer, 'partner_population': len(population),
                        'partner_draws': amount, 'partner_inclusion_probability': amount / len(population),
                        'unconditional_semantic_pair_inclusion_probability': None}})
    return frames, {'domain': domain, 'predicate': predicate, 'proposal_cells': cells,
                    'rejections': dict(rejected)}


def validate_plan(plan, row, context):
    _validate_native(row, context['view'], contract=context['contract'], registry=context['registry'], index=context['native_index'])
    failures = 0
    for i, turn in enumerate(plan['turns']):
        visible = [r for r in plan['records'] if r['available_at'] <= i]
        observations = [r['observation'] for r in visible if r['observation']['status'] != 'error']
        proof = _prefix(plan['task'], plan['public_graph'], observations)
        used = list(dict.fromkeys(trace_hash(o) for o in proof['used_observations']))
        require(turn['visible_record_ids'] == [r['record_id'] for r in visible] and turn['used_record_ids'] == used,
                'edge prefix sees future or irrelevant evidence')
        require(turn['result'] == proof['result'] and turn['provenance'] == proof['provenance'], 'unsupported edge prefix value')
        previous = plan['tool_events'][i - 1] if i else None
        require(turn['decision'] == _decision(plan['task'], proof, previous, failures), 'incorrect edge continuation')
        call = proof['next_call'] if turn['decision']['kind'] in ('call', 'retry') else None
        require(call == turn['missing_work']['next_call'], 'incorrect edge orientation or missing acquisition')
        validate_values(plan['task'], plan['public_graph'], visible, turn)
        if call:
            event = plan['tool_events'][i]
            require(event['call'] == call, 'edge acquisition differs from visible-prefix proof')
            failures = failures + 1 if event['response']['status'] == 'error' else 0
    answer = row['messages'][-1]['content']
    require(all(plan['terminal'][k] == answer[k] for k in ('status', 'result', 'provenance', 'continuation_decision')),
            'edge terminal differs from native replay')


def author(coordinate, parent, bundle, config):
    context = scoped_context(parent, coordinate['layer_id'])
    view, contract, registry = context['view'], context['contract'], context['registry']
    case, split = coordinate['case'], coordinate['split']
    binding = production.CASE_BINDINGS[case]
    fact = production.CaseFact(coordinate['layer_id'], tuple(coordinate['gene_ids']), split, coordinate['split_unit'])
    wording = int(fingerprint([coordinate['unit'], config['sampling']['seed']])[:16], 16)
    user, wrapper = production._request(view, fact, case, contract, wording)
    row_id = 's21p_' + production.digest([case, fact.layer_id, fact.gene_ids, split, user, view.graph_version])[:32]
    observations = production._context(view, fact, case, row_id, context['native_index'], registry, context['seed'])
    steps, answer = production._run(view, fact, case, observations, row_id, registry)
    harness = {'active_graph': context['_rollout_public'].to_dict(), 'observations': observations}
    row = {'row_id': row_id, 'messages': [
        {'role': 'system', 'content': contract['system_prompt']},
        {'role': 'harness', 'content': production.canonical_json(harness)},
        {'role': 'user', 'content': user}, *steps,
        {'role': 'assistant', 'thinking': production._reason(view, fact, case, observations, steps, answer), 'content': answer}],
        'tools': deepcopy(contract['tools']), 'metadata': {
            'schema_version': SCHEMA_VERSION, 'tool_contract_version': contract['contract_version'],
            'system_prompt_sha256': hashlib.sha256(contract['system_prompt'].encode()).hexdigest(),
            'question_family': config['family'], 'catalog_case_id': case, 'split': split,
            'split_unit': fact.split_unit, 'selection_seed': context['seed'], 'graph_version': view.graph_version,
            'layer_id': fact.layer_id, 'gene_ids': list(fact.gene_ids), 'framing': binding['framing'],
            'variant': binding['behavior'], 'source_predicate': binding['source_predicate'],
            'wrapper_index': wrapper, 'wording_index': wording, 'supervision': 'current_turn_assistant_only',
            'training_ready': False, 'source_domain': parent['domain'], 'source_representation': parent['representation'],
            'source_unit': coordinate['unit'], 'source_sampling': deepcopy(coordinate['sampling']),
            'full_source_global_membership_count': len(view.multiplex_nodes)}}
    if parent['domain'] == 'lattice':
        row['metadata']['lattice_context'] = deepcopy(parent['receipt']['lattice_context'])
    kind = 'conflict' if case == 'S2.1.28' else 'any_direction' if case == 'S2.1.38' else 'both_directions' if case == 'S2.1.39' else 'directionality' if int(case.split('.')[-1]) >= 31 else 'edge'
    request = {'multiplex_id': view.multiplex_id, 'layer_id': fact.layer_id, 'gene_ids':
        list(get_symbols(fact.gene_ids, registry)) if binding['behavior'].startswith('symbol_') else list(fact.gene_ids)}
    task = TraceTask(case, request, options={'query_kind': kind}, framing=binding['framing'], split=split,
                     workflow_target=execution.CONTINUATION_TARGET if binding['framing'] == 'step' else None)
    plan = reasoning.compile_plan(task, observations, execution.acquisition_labels(row), context, bundle)
    validate_plan(plan, row, context)
    for i, message in enumerate(m for m in row['messages'][3:] if m['role'] == 'assistant'):
        message['thinking'] = (render_react_turn(plan, i, lambda: reasoning.render_turn(plan, i))
                               if parent['domain']=='lattice' else reasoning.render_turn(plan, i))
    return row, plan


def validate_candidate_row(row, contexts, config):
    parent = contexts[row['metadata']['source_domain']]
    context = scoped_context(parent, row['metadata']['layer_id'])
    require(row['metadata']['source_representation'] == parent['representation'], 'edge representation changed')
    if parent['domain'] == 'lattice':
        receipt = parent['receipt']['lattice_context']
        require(row['metadata']['lattice_context'] == receipt
                and row['metadata']['split'] == receipt['split'],
                'edge row changed its lattice context or split')
    _validate_native(row, context['view'], contract=context['contract'], registry=context['registry'], index=context['native_index'])
    require(not unseen_values(row), 'edge reasoning contains unseen information')


def _work(coordinate):
    return checked_row(coordinate, _contexts[coordinate['domain']], _bundle, _config, _tokenizer)


def checked_row(coordinate, parent, bundle, config, tokenizer):
    from scripts.audit_world_model_s2_gold_budgets_v3 import measure_row
    try:
        row, plan = author(coordinate, parent, bundle, config)
        row = json.loads(row_bytes(row))
        validate_candidate_row(row, {parent['domain']: parent}, config)
        meta = row['metadata']
        route = {meta['question_family']: {'contract_version': meta['tool_contract_version'],
                 'system_prompt_sha256': meta['system_prompt_sha256'], 'tools_sha256': tools_sha256(row['tools'])}}
        flatten_row(row, expected_split=coordinate['split'], contract_routes=route)
        measurement = deepcopy(row); measurement['metadata']['split'] = 'train'
        budget = measure_row(measurement, tokenizer)
        require(not budget['violations'], 'edge token budget: ' + str(budget['violations']))
        return row, {'source_unit': coordinate['unit'], 'plan_id': plan['plan_id'], 'budget': budget}, None
    except (ValueError, KeyError, TypeError, AssertionError, StopIteration) as error:
        return None, coordinate, f'{type(error).__name__}: {str(error)[:400]}'


def eligible_frame(frame, behavior, index, maximum_entries):
    if behavior not in ('complete_positive', 'complete_negative', 'complete_omission', 'incoming_positive'):
        return frame
    eligible = {}
    for key, coordinate in frame.items():
        layer = coordinate['layer_id']
        if behavior == 'incoming_positive':
            gene, direction = coordinate['gene_ids'][1], 'in'
        else:
            gene = coordinate['gene_ids'][0]
            direction = 'out' if index.view.layers[layer].directed else 'undirected'
        if len(index.neighbors(layer, gene, direction)) <= maximum_entries:
            eligible[key] = coordinate
    return eligible


def _lattice_rows(sample):
    split = sample['split']
    view = _context_sampler.view(sample)
    index = ContextNeighborIndex(view)
    receipt = {**sample, 'lattice_manifest_sha256': _context_sampler.manifest_sha256,
               'ontology_versions': _context_sampler.ontology_versions}
    parent = {'domain': 'lattice', 'view': view, 'native_index': index, 'registry': _registry,
              'contract': _lattice_contract, 'seed': _config['split_policy']['seed'], 'task_contexts': {},
              'representation': 'lattice_native_float64_csr', 'receipt': {'lattice_context': receipt}}
    rows, report, frames_by_predicate = [], {}, {}
    settings = _config['sampling']
    for case, binding in production.CASE_BINDINGS.items():
        predicate = binding['source_predicate']
        if predicate not in frames_by_predicate:
            frames, population = source_frames(predicate, None, {'lattice': parent}, _config, requested_split=split)
            frames_by_predicate[predicate] = frames[split], population
        frame, population = frames_by_predicate[predicate]
        eligible = eligible_frame(frame, binding['behavior'], index, settings['maximum_complete_native_entries'])
        amount = min(settings['rows_per_case_per_context'][split], len(eligible))
        rejections, retained = Counter(), 0
        if amount:
            chosen, probabilities, _ = draw_frame(eligible, amount, case, split, _config)
            for key in chosen:
                coordinate = deepcopy(eligible[key])
                coordinate['case'] = case
                coordinate['sampling'].update(
                    context_inclusion_probability=sample['context_inclusion_probability'],
                    eligible_realized_frame_size=len(eligible), selected_before_validation=amount,
                    conditional_frame_inclusion_probability=probabilities[key])
                row, check, error = checked_row(coordinate, parent, _bundle, _config, _tokenizer)
                if error:
                    rejections[error] += 1
                else:
                    rows.append((row, check))
                    retained += 1
        report[case] = {'eligible_realized_frame': len(eligible), 'selected': amount, 'retained': retained,
                        'complete_context_size_exclusions': len(frame) - len(eligible),
                        'row_rejections': dict(rejections)}
    predicates = {name: {'proposal_cells': len(population['proposal_cells']),
                         'rejections': population['rejections']}
                  for name, (_, population) in frames_by_predicate.items()}
    return rows, {**receipt, 'cases': report, 'predicates': predicates}


def build_lattice_candidate(config_path, workers, root):
    """Exercise context-first sampling and native edge execution in both SFT splits."""
    global _config, _context_sampler, _registry, _lattice_contract, _bundle, _tokenizer
    from scripts.freeze_world_model_s2_baseline import publish

    _config = config = json.loads(config_path.read_text())
    require(config['family'] == 'S2.1' and workers > 0, 'invalid lattice edge config')
    _context_sampler = ContextSampler(config['context_lattice'], root)
    _registry = load_registry_context(config['registry_index'])
    _lattice_contract = production.load_build_contract()
    _lattice_contract['_registry'] = _registry
    _lattice_contract['system_prompt'] += LATTICE_SCOPE_RULE
    # The pinned bundle provides case semantics. Its historical builder inputs
    # include the S1 sources this lattice build supersedes.
    _bundle = load_case_specs(pinned(config['case_specs'], root), verify_inputs=False)
    baseline = json.loads(pinned(_bundle['baseline'], root).read_text())
    validate_case_specs(_bundle, baseline=baseline)
    _tokenizer = load_tokenizer(baseline['tokenizer'])
    quotas = config['sampling']['rows_per_case_per_context']
    require(set(quotas) == {'train', 'validation'} and all(type(n) is int and n > 0 for n in quotas.values()),
            'lattice edge sampling requires positive per-context case quotas for both splits')
    output = (root / config['output']).resolve()
    require(output.is_relative_to(root), 'lattice edge output escapes repository')
    output.parent.mkdir(parents=True, exist_ok=True)
    draws = {split: _context_sampler.draw(split, config['family']) for split in quotas}
    implementation = {name: artifact(root / name) for name in (
        'runtime/world_model/context_lattice.py', 'runtime/world_model/s2_context_sampling.py',
        'runtime/world_model/s2_edge_corpus.py', 'runtime/world_model/s2_1_production.py',
        'runtime/world_model/s2_1_reasoning_v3.py', 'scripts/build_world_model_s2_family_candidate.py')}
    summaries, pair_units = {}, {}
    with tempfile.TemporaryDirectory(prefix='.' + output.name + '-', dir=output.parent) as temporary:
        staging = Path(temporary)
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool:
            for split, (samples, population) in draws.items():
                counts, units, row_ids, traces = Counter(), set(), set(), set()
                reports, maximum = [], 0
                with (staging / (split + '.jsonl')).open('wb') as rows, \
                        (staging / (split + '_checks.jsonl')).open('wb') as checks:
                    for saved, report in pool.map(_lattice_rows, samples):
                        reports.append(report)
                        for row, check in saved:
                            trace = model_trace_sha256(row)
                            require(row['row_id'] not in row_ids and trace not in traces, 'duplicate lattice edge trace')
                            row_ids.add(row['row_id'])
                            traces.add(trace)
                            meta = row['metadata']
                            units.add(meta['split_unit'])
                            counts[meta['catalog_case_id']] += 1
                            rows.write(row_bytes(row))
                            checks.write(encoded({'row_id': row['row_id'], **check}))
                            maximum = max(maximum, check['budget']['training_tokens'])
                require(bool(counts), f'no verified lattice edge rows for {split}')
                pair_units[split] = units
                summaries[split] = {'rows': sum(counts.values()), 'replacements': sum(counts.values()),
                                    'maximum_serialized_tokens': maximum, 'cases': dict(counts),
                                    'uncovered_cases': sorted(set(CASES) - counts.keys()),
                                    'context_population': population}
                write_json(staging / (split + '_context_sampling.json'), reports)
                print(f'{split}: {sum(counts.values())} verified rows from {len(samples)} sampled contexts', flush=True)
        require(not pair_units['train'] & pair_units['validation'], 'lattice edge source-pair pools overlap')
        require(all(artifact(root / name) == pin for name, pin in implementation.items()),
                'lattice edge implementation changed during the build')
        manifest = {'schema_version': 'mentor-rl-s2-lattice-edge-candidate-v1',
                    'candidate_id': config['candidate_id'], 'family': config['family'],
                    'config': {'path': str(config_path.relative_to(root)), **artifact(config_path)},
                    'source_lattice': config['context_lattice']['manifest'], 'registry_index': config['registry_index'],
                    'sampling_unit': 'split-specific canonical context ID',
                    'context_distribution': 'uniform without replacement within PEN-network-count strata',
                    'pair_split_unit': 'unordered endpoint pair shared by orientations, layers and contexts',
                    'splits': summaries, 'production_ready': False,
                    'implementation': implementation,
                    'files': {path.name: artifact(path) for path in sorted(staging.iterdir())}}
        manifest['build_id'] = fingerprint(manifest)
        write_json(staging / 'manifest.json', manifest)
        publish(staging, output)
    return manifest


def build_candidate(config_path, workers, root):
    global _config, _contexts, _bundle, _tokenizer
    from scripts.freeze_world_model_s2_baseline import publish
    _config = config = json.loads(config_path.read_text())
    require(config['family'] == 'S2.1' and workers > 0, 'invalid full-source edge config')
    foundation, _contexts, _bundle = prepare(config, root)
    baseline = json.loads(pinned(_bundle['baseline'], root).read_text())
    _tokenizer = load_tokenizer(baseline['tokenizer'])
    output = (root / config['output']).resolve()
    require(output.is_relative_to(root), 'edge output escapes repository')
    output.parent.mkdir(parents=True, exist_ok=True)
    code_names = [str(Path(__file__).relative_to(root)), 'runtime/world_model/full_source_views.py',
        'runtime/world_model/s2_full_source.py', 'runtime/world_model/s2_full_source_corpus.py',
        'runtime/world_model/s2_shared_neighbor_sampling.py', 'scripts/build_world_model_s2_family_candidate.py']
    code = {name: artifact(root / name) for name in code_names}
    jobs, report, populations = {'train': [], 'validation': []}, {}, {}
    grouped = defaultdict(list)
    for case, binding in production.CASE_BINDINGS.items(): grouped[binding['source_predicate']].append(case)
    for predicate, cases in grouped.items():
        frames, population_report = source_frames(predicate, foundation, _contexts, config)
        populations[predicate] = population_report
        for split, frame in frames.items():
            for case in cases:
                binding = production.CASE_BINDINGS[case]
                index = _contexts[population_report['domain']]['native_index']
                eligible = eligible_frame(frame, binding['behavior'], index,
                                          config['sampling']['maximum_complete_native_entries'])
                excluded = len(frame) - len(eligible)
                amount = min(config['sampling']['rows_per_case'][split], len(eligible))
                namespace = 'oneway' if predicate in ('dpos', 'dreverse') else predicate
                chosen, probabilities, strata = draw_frame(eligible, amount, namespace, split, config)
                require(chosen, f'empty full-source edge frame: {split}/{case}')
                for key in chosen:
                    coordinate = deepcopy(eligible[key]); coordinate['case'] = case
                    coordinate['sampling'].update(eligible_realized_frame_size=len(eligible),
                        selected_before_validation=amount, conditional_frame_inclusion_probability=probabilities[key])
                    jobs[split].append(coordinate)
                report[split + '/' + case] = {'eligible_realized_frame': len(eligible), 'selected': amount,
                    'anchor_layer_frame_sizes': strata,
                    'frame_exclusions': {'declared complete-context size restriction': excluded} if excluded else {}}
                print(f'{split}/{case}: frame={len(eligible)}, selected={amount}', flush=True)
    summaries, split_units = {}, {}
    with tempfile.TemporaryDirectory(prefix='.' + output.name + '-', dir=output.parent) as temporary:
        staging = Path(temporary)
        write_json(staging / 'source_population_report.json', populations)
        for split, coordinates in jobs.items():
            counts, failures = Counter(), defaultdict(Counter)
            units, subjects, layers = defaultdict(set), defaultdict(set), defaultdict(set)
            orders, states = defaultdict(Counter), defaultdict(Counter)
            positive_layers, all_pairs, maximum = set(), set(), 0
            with (staging / (split + '.jsonl')).open('wb') as rows, (staging / (split + '_checks.jsonl')).open('wb') as checks:
                with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool:
                    for coordinate, (row, check, error) in zip(coordinates, pool.map(_work, coordinates, chunksize=4)):
                        case = coordinate['case']
                        if error: failures[case][error] += 1; continue
                        rows.write(row_bytes(row)); checks.write(encoded({'row_id': row['row_id'], **check}))
                        meta = row['metadata']; counts[case] += 1; all_pairs.add(meta['split_unit'])
                        units[case].add(meta['source_unit']); subjects[case].update(meta['gene_ids']); layers[case].add(meta['layer_id'])
                        orders[case]['ascending' if meta['gene_ids'][0] < meta['gene_ids'][1] else 'descending'] += 1
                        value = row['messages'][-1]['content']['result']
                        state = value.get('directionality') if isinstance(value, dict) else None
                        states[case][str(state)] += 1
                        evidence = json.loads(row['messages'][1]['content'])['observations']
                        evidence += [m['content'] for m in row['messages'] if m['role'] == 'tool']
                        if meta['source_domain'] == 'stored' and any((o.get('result') or {}).get('edge_exists') is True or
                                bool((o.get('result') or {}).get('neighbors')) for o in evidence):
                            positive_layers.add(meta['layer_id'])
                        maximum = max(maximum, check['budget']['training_tokens'])
            require(all(counts[c] for c in CASES), f'empty retained edge cases: {split}: {dict(failures)}')
            for case in CASES:
                report[split + '/' + case].update(retained=counts[case], rejections=dict(failures[case]))
            summaries[split] = {'rows': sum(counts.values()), 'replacements': sum(counts.values()),
                'maximum_serialized_tokens': maximum, 'canonical_positive_evidence_layers': len(positive_layers),
                'cases': {case: {'rows': counts[case], 'semantic_units': len(units[case]),
                    'distinct_subjects': len(subjects[case]), 'distinct_layers': len(layers[case]),
                    'literal_reference_order': dict(orders[case]), 'directionality_results': dict(states[case])} for case in CASES}}
            split_units[split] = all_pairs
            print(split, 'retained', sum(counts.values()), '/', len(coordinates), flush=True)
        require(not split_units['train'] & split_units['validation'], 'edge source-pair pools overlap')
        legacy = pinned(config['legacy_validation'], root)
        legacy_units = {json.loads(line)['metadata']['split_unit'] for line in legacy.open()}
        require(not split_units['train'] & legacy_units, 'edge training overlaps legacy validation source pairs')
        (staging / 'legacy_validation.jsonl').write_bytes(legacy.read_bytes())
        protected = {json.loads(line)['new_row_id'] for line in pinned(config['protected_source_changes'], root).open()}
        replay = [line for line in pinned(config['replay_train'], root).open('rb') if json.loads(line)['row_id'] in protected]
        require(len(replay) == len(protected), 'protected edge replay is incomplete')
        (staging / 'replay_train.jsonl').write_bytes(b''.join(replay))
        write_json(staging / 'sampling_report.json', report)
        require(all(artifact(root / name) == pin for name, pin in code.items()), 'edge implementation changed during build')
        for name, sha in config['frozen_evaluator_files'].items():
            require(artifact(root / name)['sha256'] == sha, 'frozen evaluator changed: ' + name)
        manifest = {'schema_version': 'mentor-rl-s2-full-source-candidate-v1', 'candidate_id': config['candidate_id'],
            'family': config['family'], 'config': {'path': str(config_path.relative_to(root)), **artifact(config_path)},
            'foundation_build_id': config['foundation_build_id'], 'splits': summaries,
            'source_domains': {d: {'multiplex_id': p['view'].multiplex_id, 'graph_version': p['view'].graph_version,
                'genes': len(p['view'].multiplex_nodes), 'layers': len(p['view'].layer_order),
                'representation': p['representation'], 'receipt': p['receipt']} for d, p in _contexts.items()},
            'protected_replay_rows': len(replay), 'legacy_validation_unchanged': True,
            'validator': 'runtime.world_model.s2_edge_corpus.validate_candidate_row',
            'split_unit': 'unordered endpoint pair, shared across orientations and layers; historical pair hash',
            'train_validation_source_unit_overlap': 0, 'train_legacy_validation_source_unit_overlap': 0,
            'source_and_visible_prefix_checks_pass': True, 'all_published_gold_budgets_pass': True,
            'serialized_production_adapter_roundtrips_pass': True, 'scored_evaluator_and_panels_unchanged': True,
            'probability_note': 'Anchor and partner proposal probabilities and final conditional frame probabilities are separate. Deduplicated semantic-pair marginal inclusion probability is not claimed.',
            'production_ready': False, 'remaining': ['Full v5 assembly, replay/mixture and contract routing checks',
                'Training and unchanged-evaluator generation evaluation; accuracy gains unmeasured'],
            'code': code, 'files': {p.name: artifact(p) for p in sorted(staging.iterdir())}}
        manifest['build_id'] = fingerprint(manifest); write_json(staging / 'manifest.json', manifest); publish(staging, output)
    return manifest
