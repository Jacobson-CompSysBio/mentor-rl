"""Build lattice-backed S2 candidates through the reviewed family adapters."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import importlib
import json
import multiprocessing
from pathlib import Path
import tempfile

from . import s2_edge_corpus, s2_full_source_corpus, s2_shared_neighbor_corpus
from . import source_family_corpus
from .s2_1_production import CASE_BINDINGS as EDGE_CASES, load_build_contract
from .s2_2_identity import load_registry_context
from .s2_3_tokens import load_tokenizer
from .s2_case_specs_v2 import encoded, load_case_specs, validate_case_specs
from .s2_context_sampling import ContextSampler, SCOPE_RULE
from .s2_full_source_corpus import draw_frame, row_bytes
from .s2_production_adapter import flatten_row, tools_sha256
from .s2_production_identity import model_trace_sha256
from .s2_reasoning_checks_v4 import unseen_values
from .s2_shared_neighbor_sampling import MATCHED, anchors, build_frames
from .source_foundation import artifact, fingerprint, gene_split, pinned, require, write_json


def family_adapter(family, config):
    if family in ('S2.1', 'S2.4', 'S2.7'):
        return {'S2.1': s2_edge_corpus, 'S2.4': s2_full_source_corpus,
                'S2.7': s2_shared_neighbor_corpus}[family]
    return importlib.import_module(config.get('source_adapter', source_family_corpus.__name__))


def _templates(config, cases, root):
    remaining = set(cases)
    templates = {}
    with pinned(config['replay_train'], root).open() as stream:
        for line in stream:
            metadata = json.loads(line)['metadata']
            case = metadata['catalog_case_id']
            if case in remaining:
                templates[case] = {'metadata': metadata}
                remaining.remove(case)
            if not remaining:
                break
    require(not remaining, f'reviewed family metadata missing for {sorted(remaining)}')
    return templates


def _edge_frames(parent, split, config, cases):
    by_predicate = {}
    index = parent['native_index']
    for case, binding in EDGE_CASES.items():
        if case not in cases:
            continue
        predicate = binding['source_predicate']
        if predicate not in by_predicate:
            frames, report = s2_edge_corpus.source_frames(
                predicate, None, {'lattice': parent}, config, requested_split=split)
            by_predicate[predicate] = frames[split], report
        frame, report = by_predicate[predicate]
        yield case, s2_edge_corpus.eligible_frame(
            frame, binding['behavior'], index, config['sampling']['maximum_complete_native_entries']), report['rejections']


def _map_proposals(parent, split, config):
    view, index = parent['view'], parent['native_index']
    population = sorted(gene for gene in view.multiplex_nodes if gene_split(gene, config['split_policy'])[1] == split)
    for layer in view.layer_order:
        if view.layers[layer].directed:
            continue
        native = index.degrees(layer, 'undirected')
        degrees = {gene: native.get(gene, 0) for gene in population}
        for gene, probability in anchors(
                population, degrees, key=[config['sampling']['seed'], split, layer], config=config):
            yield {'gene_id': gene, 'layer_id': layer,
                   'inclusion_probability': probability['anchor_inclusion_probability'],
                   'stratum_population': probability['anchor_stratum_population'],
                   'stratum_sample_size': probability['anchor_stratum_sample_size']}


def _select(frame, case, split, config):
    amount = min(config['sampling']['rows_per_case'][split], len(frame))
    if not amount:
        return []
    namespace = ('matched_positive' if config['family']=='S2.7' and int(case.split('.')[-1]) in MATCHED
                 else case)
    chosen, probabilities, _ = draw_frame(frame, amount, namespace, split, config)
    selected = []
    for key in chosen:
        coordinate = deepcopy(frame[key])
        coordinate['case'] = case
        coordinate['sampling'].update(eligible_realized_frame_size=len(frame),
                                      selected_before_validation=amount,
                                      conditional_frame_inclusion_probability=probabilities[key])
        selected.append(coordinate)
    return selected


def _context_work(job):
    family, sample, alternate = job
    config, cases, templates = _families[family]
    config = {**config, 'sampling': {**config['sampling'], 'seed': int(fingerprint(
        [config['sampling']['seed'], sample['multiplex_id'], sample['graph_version']])[:16], 16)}}
    split = sample['split']
    parent = _sampler.parent(sample)
    if split == 'test':
        parent['source_splits'] = ('test',)
    if family in ('S2.12', 'S2.13'):
        parent['alternate_view'] = _sampler.view(alternate)
        parent['receipt']['lattice_context']['alternate_context'] = {
            key: alternate[key] for key in ('multiplex_id', 'split', 'graph_version')}
    inputs = parent, _registry, _bundle, _baseline, templates
    adapter = family_adapter(family, config)
    rows, report = [], {}
    if family == 'S2.1':
        contract = load_build_contract()
        contract['_registry'] = _registry
        contract['system_prompt'] += SCOPE_RULE
        parent.update(registry=_registry, contract=contract, seed=config['split_policy']['seed'], task_contexts={})
        contexts = {'lattice': parent}
        selections = ((case, _select(frame, case, split, config), len(frame), restrictions)
                      for case, frame, restrictions in _edge_frames(parent, split, config, cases))
    elif family == 'S2.4':
        _, contexts, _ = adapter.prepare(config, _root, lattice=inputs)
        proposals = list(_map_proposals(parent, split, config))

        def maps():
            for case in cases:
                selected, detail = adapter.select_frame(case, split, None, contexts, proposals, config)
                yield case, selected, detail['eligible_semantic_frame'], detail['frame_restriction_counts']

        selections = maps()
    elif family == 'S2.7':
        _, contexts, _ = adapter.prepare(config, _root, lattice=inputs)
        frames, restrictions = build_frames(None, contexts, split, config, cases=cases)
        totals = Counter()
        for item in restrictions:
            totals.update(item['frame_restrictions'])
        selections = ((case, _select(frames[case], case, split, config), len(frames[case]), dict(totals))
                      for case in cases)
    else:
        _, contexts, _, _ = adapter.prepare(config, _root, lattice=inputs)

        def other_tasks():
            for case in cases:
                frame, detail = adapter.frames(case, split, None, contexts, config)
                yield case, _select(frame, case, split, config), len(frame), detail.get('restrictions', {})

        selections = other_tasks()
    for case, selected, frame_size, restrictions in selections:
        rejections = Counter()
        retained = 0
        for coordinate in selected:
            coordinate['sampling']['context_inclusion_probability'] = sample['context_inclusion_probability']
            try:
                row, plan, *_ = adapter.author(coordinate, parent, _bundle, config)
                row = json.loads(row_bytes(row))
                adapter.validate_candidate_row(row, contexts, config)
                check = _verify_row(row, plan, parent, split)
            except (ValueError, KeyError, TypeError, AssertionError, StopIteration) as error:
                rejections[f'{type(error).__name__}: {str(error)[:180]}'] += 1
                continue
            rows.append((row, check))
            retained += 1
        report[case] = {'eligible_realized_frame': frame_size, 'selected': len(selected),
                        'retained': retained, 'frame_restrictions': restrictions, 'row_rejections': dict(rejections)}
    return family, split, rows, {**parent['receipt']['lattice_context'], 'cases': report}


def _verify_row(row, plan, parent, split):
    from scripts.audit_world_model_s2_gold_budgets_v3 import measure_row

    meta, view = row['metadata'], parent['view']
    require(meta['split'] == split and meta['graph_version'] == view.graph_version,
            'trajectory is bound to a different split or graph version')
    active = json.loads(row['messages'][1]['content'])['active_graph']
    require(active['multiplex_id'] == view.multiplex_id and active['graph_version'] == view.graph_version,
            'harness is bound to a different lattice view')
    expected = [(layer, view.layers[layer].directed) for layer in view.layer_order]
    actual = [(layer['layer_id'], layer['directed']) for layer in active.get('layers', [])]
    require(expected == actual, 'harness must list the full native lattice inventory')
    require(not unseen_values(row), 'reasoning contains information outside the visible prefix')
    assistants = [message for message in row['messages'][3:] if message['role'] == 'assistant']
    require(len(assistants) == len(plan['turns']) and all(message.get('thinking', '').strip() for message in assistants),
            'each assistant action needs a visible-prefix reasoning turn')
    meta['lattice_context'] = deepcopy(parent['receipt']['lattice_context'])
    route = {meta['question_family']: {'contract_version': meta['tool_contract_version'],
        'system_prompt_sha256': meta['system_prompt_sha256'], 'tools_sha256': tools_sha256(row['tools'])}}
    flatten_row(row, expected_split=split, contract_routes=route)
    measurement = {**row, 'metadata': {**meta, 'split': 'train'}}
    budget = measure_row(measurement, _tokenizer)
    require(not budget['violations'], 'gold generation budget: ' + ', '.join(budget['violations']))
    actions = [turn['decision']['kind'] for turn in plan['turns']]
    pages = sum(message.get('tool_call', {}).get('arguments', {}).get('cursor') is not None
                for message in assistants)
    return {'row_id': row['row_id'], 'plan_id': plan['plan_id'], 'budget': budget,
            'actions': actions, 'page_continuations': pages}


def _publish_family(results, population, config_path, output, expected):
    from scripts.freeze_world_model_s2_baseline import publish

    splits, split_units = {}, {}
    with tempfile.TemporaryDirectory(prefix='.' + output.name + '-', dir=output.parent) as temporary:
        staging = Path(temporary)
        for split, cohort in results.items():
            counts, rejections, actions = Counter(), Counter(), Counter()
            ids, traces, units = set(), set(), set()
            maximum = 0
            with (staging / f'{split}.jsonl').open('wb') as rows, (staging / f'{split}_checks.jsonl').open('wb') as checks:
                for saved, report in cohort:
                    for row, check in saved:
                        meta = row['metadata']
                        case, identity = meta['catalog_case_id'], model_trace_sha256(row)
                        require(case in expected, f'published row uses an undeclared case: {case}')
                        if meta.get('source_vocabulary_pool') is not None and counts[case]:
                            rejections['source-free vocabulary card already retained'] += 1
                            continue
                        if row['row_id'] in ids or identity in traces:
                            rejections['duplicate row or model trace'] += 1
                            continue
                        counts[case] += 1
                        ids.add(row['row_id'])
                        traces.add(identity)
                        units.add(meta['split_unit'])
                        maximum = max(maximum, check['budget']['training_tokens'])
                        actions.update(check['actions'])
                        actions['page'] += check['page_continuations']
                        actions['no_tool_call'] += not any('tool_call' in message for message in row['messages'])
                        rows.write(row_bytes(row))
                        checks.write(encoded(check))
            split_units[split] = units
            splits[split] = {'rows': sum(counts.values()), 'cases': dict(counts),
                             'uncovered_cases': sorted(set(expected) - counts.keys()),
                             'maximum_serialized_tokens': maximum, 'context_population': population[split],
                             'selection_rejections': dict(rejections), 'react_outcomes': dict(actions)}
            write_json(staging / f'{split}_context_sampling.json', [report for _, report in cohort])
        if 'test' not in split_units:
            require(not split_units['train'] & split_units['validation'], f'{output.name}: source split units overlap')
        require(artifact(config_path) == _config_pin, 'lattice recipe changed during the build')
        manifest = {'schema_version': 'mentor-rl-s2-lattice-family-v1', 'family': output.name,
                    'config': {'path': str(config_path.relative_to(_root)), **_config_pin},
                    'case_recipe': _recipe_pins[output.name], 'lattice_manifest': _lattice_pin,
                    'implementation': _code_pins[output.name],
                    'splits': splits, 'complete_case_coverage': all(not item['uncovered_cases'] for item in splits.values()),
                    'files': {path.name: artifact(path) for path in sorted(staging.iterdir())}}
        if _promotion_pin:
            pinned(_promotion_pin, _root)
            manifest['promotion_recipe'] = _promotion_pin
        if _base_config_pin:
            pinned(_base_config_pin, _root)
            manifest['base_config'] = _base_config_pin
        if _excluded_cases:
            manifest['excluded_cases'] = {case: reason for case, reason in _excluded_cases.items()
                                          if case.rsplit('.', 1)[0] == output.name}
        manifest['build_id'] = fingerprint(manifest)
        write_json(staging / 'manifest.json', manifest)
        publish(staging, output)
    return manifest


def load_candidate_config(config_path, root):
    """Resolve one pinned base recipe and validate the candidate's own settings."""
    config = json.loads(config_path.read_text())
    schema = 'mentor-rl-s2-lattice-candidate-config-v1'
    require(config.get('schema_version') == schema, 'unsupported lattice candidate config')
    reference = config.get('base_config')
    if reference:
        base = json.loads(pinned(reference, root).read_text())
        require(base.get('schema_version') == schema and 'base_config' not in base,
                'lattice base config must be a direct candidate recipe')
        require('candidate_id' in config and 'output' in config,
                'a derived lattice recipe needs its own candidate identity and output')
        require(base['candidate_id'] != config['candidate_id']
                and (root / base['output']).resolve() != (root / config['output']).resolve(),
                'a derived lattice recipe cannot reuse its base identity or output')
        config = {**base, **config}
    return config


def retained_cases(bundle, exclusions):
    """Partition the reviewed cases by family after applying declared exclusions."""
    reviewed = {spec['case_id'] for spec in bundle['cases']}
    require(isinstance(exclusions, dict) and set(exclusions) <= reviewed
            and all(isinstance(reason, str) and reason.strip() for reason in exclusions.values()),
            'lattice exclusions must name reviewed cases and give reasons')
    families = {}
    for spec in bundle['cases']:
        cases = families.setdefault(spec['family'], [])
        if spec['case_id'] not in exclusions:
            cases.append(spec['case_id'])
    require(all(families.values()), 'lattice exclusions remove an entire family')
    return families


def build_candidates(config_path, workers, root, *, only_family=None, promotion_path=None):
    global _root, _families, _sampler, _registry, _bundle, _baseline, _tokenizer
    global _recipe_pins, _lattice_pin, _config_pin, _code_pins, _base_config_pin, _excluded_cases, _promotion_pin

    require(workers > 0, 'worker count must be positive')
    _root = root
    _config_pin = artifact(config_path)
    config = load_candidate_config(config_path, root)
    _base_config_pin = config.get('base_config')
    _promotion_pin = None
    splits = ('train', 'validation')
    promotion = {}
    if promotion_path is not None:
        _promotion_pin = {'path': str(promotion_path.relative_to(root)), **artifact(promotion_path)}
        release = json.loads(promotion_path.read_text())
        require(release['schema_version'] == 'mentor-rl-s2-lattice-production-config-v1'
                and pinned(release['candidate'], root) == config_path.resolve(),
                'promotion recipe must identify this lattice candidate')
        promotion = release['promotion']
        splits = ('test',)
        config['output'] = promotion['source_output']
        config['context_lattice']['seed'] = promotion['seed']
        config['sampling']['rows_per_case'] = {'test': promotion['rows_per_case_per_context']}
    _recipe_pins = config['family_recipes']
    family_ids = sorted(_recipe_pins, key=lambda family: int(family.split('.')[1]))
    require(family_ids == [f'S2.{n}' for n in range(1, 14)], 'lattice recipe must cover all S2 families')
    require(only_family is None or only_family in family_ids, 'unknown S2 family')
    family_ids = [only_family] if only_family else family_ids
    _lattice_pin = config['context_lattice']['manifest']
    _sampler = ContextSampler(config['context_lattice'], root,
                              promotion_draws=promotion.get('contexts_per_stratum'))
    _registry = load_registry_context(config['registry_index'])
    _bundle = load_case_specs(pinned(config['case_specs'], root), verify_inputs=False)
    _excluded_cases = config.get('excluded_cases', {})
    eligible_by_family = retained_cases(_bundle, _excluded_cases)
    _baseline = json.loads(pinned(_bundle['baseline'], root).read_text())
    validate_case_specs(_bundle, baseline=_baseline)
    _tokenizer = load_tokenizer(_baseline['tokenizer'])
    output = (root / config['output']).resolve()
    require(output.is_relative_to(root), 'lattice output escapes the repository')
    if promotion:
        require(output.is_relative_to(root / 'data/world_model_v4/eval'),
                'promotion traces must be built in the protected evaluator tree')
    output.mkdir(parents=True, exist_ok=True, mode=0o700)

    jobs, populations, _families = [], {}, {}
    for family in family_ids:
        recipe = json.loads(pinned(_recipe_pins[family], root).read_text())
        require(recipe['family'] == family and recipe['case_specs'] == config['case_specs'],
                f'{family}: recipe names a different reviewed case bundle')
        recipe['candidate_id'] = config['candidate_id'] + '_' + family.replace('.', '_').lower()
        recipe['sampling'].update(config['sampling'])
        cases = eligible_by_family[family]
        _families[family] = recipe, cases, _templates(recipe, cases, root)
        populations[family] = {}
        for split in splits:
            samples, population = _sampler.draw(split, family)
            populations[family][split] = population
            for i, sample in enumerate(samples):
                candidates = samples[i + 1:] + samples[:i]
                alternate = next((row for row in candidates if row['graph_version'] != sample['graph_version']), None)
                require(family not in ('S2.12', 'S2.13') or alternate is not None,
                        'claim calibration requires distinct views in the same split')
                jobs.append((family, sample, alternate))
    files = {Path(__file__).relative_to(root).as_posix(),
             'scripts/build_world_model_s2_family_candidate.py'}
    files.update(f'runtime/world_model/{name}.py' for name in (
        'context_lattice', 's2_context_sampling', 'source_task_reasoning',
        'source_graph_sampling', 's2_shared_neighbor_sampling', 'source_path_index', 'source_claim_context',
        's2_12_corpus', 'full_source_views', 'source_family_corpus',
        's2_full_source_corpus', 's2_edge_corpus'))
    _code_pins = {}
    for family in family_ids:
        adapter_path = Path(family_adapter(family, _families[family][0]).__file__).relative_to(root).as_posix()
        _code_pins[family] = {name: artifact(root / name) for name in sorted(files | {adapter_path})}
    summaries = {}
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool:
        results = {}
        for family, split, rows, report in pool.map(_context_work, jobs):
            cohort = results.setdefault(family, {name: [] for name in splits})
            cohort[split].append((rows, report))
            expected_contexts = sum(stratum['sampled_contexts'] for pop in populations[family].values()
                                    for stratum in pop['strata'])
            if sum(map(len, cohort.values())) == expected_contexts:
                require(all(artifact(root / name) == pin for name, pin in _code_pins[family].items()),
                        'lattice implementation changed during the build')
                manifest = _publish_family(cohort, populations[family], config_path, output / family, _families[family][1])
                summaries[family] = {'build_id': manifest['build_id'], **manifest['splits']}
                print(f"{family}: " + ", ".join(
                    f"{split} {item['rows']} rows ({len(item['uncovered_cases'])} cases uncovered)"
                    for split, item in manifest['splits'].items()), flush=True)
                del results[family]
    return summaries
