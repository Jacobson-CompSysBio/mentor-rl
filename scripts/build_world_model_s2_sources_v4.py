#!/usr/bin/env python3
"""Build one S2 family's v4 training rows: the frozen v1 rows with the v4 data changes.

Every type keeps exactly 512 training rows. Three changes replace rows in place;
validation and test rows are not touched, and no held-out row is read.

1. Order balancing. Where a type's training requests list their genes in
   sorted order far more often than chance, rows are rebuilt with the genes
   in another order until about half are unsorted. The family's own
   constructor rebuilds the whole row (request, calls, tool results and
   answer), so each answer field keeps its native order convention. Types
   whose native validator rejects the reordered request (the order carries
   meaning, as in a source-to-target query) are left unchanged.
2. Contrastive pairs (v2's dimensions: complete vs bounded, existence vs
   exhaustive, standalone vs workflow, direction and representation). v2's
   iter_pairs proposes a partner that differs from an existing anchor row in
   one request field; the partner replaces an ordinary row of its own type.
3. Valid vs invalid pairs. For each zero-call reject type, a valid row of a
   twin type in the same family is rebuilt as the reject type on the same
   genes and layer; that partner replaces an ordinary row of the reject type.

Each change set targets PAIRS_PER_CELL rows per cell (32, agreed 2026-11-23).
A new row must pass the family's native validator, the training-split check,
the full v4 reasoning render, the evaluator's token budgets and a
model-trace uniqueness check. Anchor rows are never replaced, and no type
gives up more than MAX_REPLACED of its rows to pairs.

    python scripts/build_world_model_s2_sources_v4.py S2.10 --workers 16
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import random
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.world_model import s2_reject_reasoning_v4 as reject
from runtime.world_model.s2_3_tokens import load_tokenizer
from runtime.world_model.s2_case_specs_v2 import encoded, fingerprint, get_case_spec, load_case_specs
from runtime.world_model.s2_contrastive_v2 import (DIMENSIONS, candidate_links, iter_pairs, rebuild_partner,
                                                   validate_pair, validate_source_row)
from runtime.world_model.s2_production_identity import model_trace_sha256
from scripts.audit_world_model_s2_gold_budgets_v3 import measure_row
from scripts.build_world_model_s2_8_trace_pilot import wire
from scripts.build_world_model_s2_pairs_release import seed_training_only, verify_source_split
from scripts.build_world_model_s2_reasoning_v3 import read_training_row, require, select_inventory
from scripts.freeze_world_model_s2_baseline import Inputs, artifact, publish

DIAGNOSTICS = ROOT / 'data/world_model_v4/diagnostics'
PAIRS_PER_CELL = 32
MAX_REPLACED = 128          # pair partners per type: a quarter of 512, so the ordinary branch stays dominant
ORDER_SKEW = 0.25           # sorted share above chance that counts as a sampler skew
ORDER_TARGET = 0.5          # sorted share to aim for after balancing
ORDER_GIVE_UP = 16          # consecutive failed reorderings before a type counts as order-fixed
TWIN_ATTEMPTS = 400         # anchors tried per reject type
SEED = 20261123
REJECT_TYPES = tuple(sorted(set(reject.ISSUES) | {'S2.10.16', 'S2.10.17', 'S2.10.30', 'S2.10.33'},
                            key=lambda c: [int(x) for x in c.split('.')[1:]]))


def output_dir(family):
    return DIAGNOSTICS / f"s2_v4_sources_{family.lower().replace('.', '_')}"


def order_key(text):
    """A stable pseudo-random sort key, so every choice below is reproducible."""
    return hashlib.sha256(f'{SEED}:{text}'.encode()).hexdigest()


def request_genes(meta):
    """The request's ordered gene list, or None where order cannot vary (one gene, no list)."""
    if isinstance(meta.get('queries'), list):
        genes = [q['gene_id'] for q in meta['queries']]
    else:
        genes = meta.get('gene_ids')
    return genes if isinstance(genes, list) and len(set(genes)) > 1 else None


def reordered(row):
    """A copy of the row's metadata with the request genes in a seeded non-sorted order."""
    anchor = deepcopy(row)
    meta = anchor['metadata']
    genes = request_genes(meta)
    order = list(range(len(genes)))
    rng = random.Random(order_key(row['row_id']))
    while [genes[i] for i in order] == sorted(genes):
        rng.shuffle(order)
    if isinstance(meta.get('queries'), list):
        meta['queries'] = [meta['queries'][i] for i in order]
        if isinstance(meta.get('directions'), list):
            meta['directions'] = [meta['directions'][i] for i in order]
    else:
        meta['gene_ids'] = [meta['gene_ids'][i] for i in order]
    request = meta.get('request')
    if isinstance(request, dict) and isinstance(request.get('genes'), list) and request['genes'] == genes:
        request['genes'] = list(meta['gene_ids'])
    return anchor


def check_row(row, case):
    """Raise unless a rebuilt row is a valid, renderable, in-budget training row of its type."""
    meta = row['metadata']
    require(meta['catalog_case_id'] == case and meta['split'] == 'train', 'rebuilt row changed type or split')
    validate_source_row(row, _context)
    verify_source_split(row)
    revised, _ = _renderer.adapt_row(row, _context, _bundle, {})
    budget = measure_row(revised, _tokenizer)
    require(not budget['violations'], f"budget: {budget['violations']}")
    return model_trace_sha256(row)


def _try(job):
    """Worker: build one candidate row and check it; return (row, identity) or the failure reason."""
    kind, case, anchor, template = job
    try:
        source = reordered(anchor) if kind == 'order' else anchor
        row = rebuild_partner(source, source if kind == 'order' else template, _context)
        return row, check_row(row, case)
    except Exception as error:  # noqa: BLE001 - a rejected candidate is data, recorded by reason
        return None, f'{type(error).__name__}: {str(error)[:90]}'


def order_stats(rows):
    """Per type: (rows with a gene list, of them sorted, expected sorted by chance)."""
    stats = defaultdict(lambda: [0, 0, 0.0])
    for row in rows:
        genes = request_genes(row['metadata'])
        if genes:
            entry = stats[row['metadata']['catalog_case_id']]
            entry[0] += 1
            entry[1] += genes == sorted(genes)
            entry[2] += 1 / math.factorial(len(set(genes)))
    return {case: {'rows': n, 'sorted_share': round(s / n, 4), 'chance': round(c / n, 4)} for case, (n, s, c) in stats.items()}


def twin_candidates(case, cases):
    """Valid types to build reject partners from: linked counterparts first, then the closest request forms."""
    spec = get_case_spec(_bundle, case)
    linked = [t for item in candidate_links(spec) for t in item['counterpart_case_ids'] if t != case]
    own = spec['request']['selector_values']

    def overlap(other):
        values = get_case_spec(_bundle, other)['request']['selector_values']
        return sum(1 for key, value in own.items() if key != 'variant' and values.get(key) == value)

    rest = sorted((c for c in cases if c not in REJECT_TYPES and c not in linked), key=lambda c: (-overlap(c), c))
    return list(dict.fromkeys(c for c in linked if c in cases and c not in REJECT_TYPES)) + rest


def build(family, *, workers=8):
    global _context, _bundle, _renderer, _tokenizer
    output = output_dir(family)
    inputs = Inputs(ROOT)
    _bundle = load_case_specs()
    baseline, _ = inputs.json(_bundle['baseline'])
    require(baseline['baseline_id'] == _bundle['baseline_id'], 'baseline identity changed')
    selected = select_inventory(inputs, baseline, family)
    train = inputs.path(Path(baseline['baseline_manifest']['path']).parent / 'train.jsonl')
    inputs.verify({'path': str(train), 'sha256': baseline['corpus_files']['train.jsonl']['sha256']})
    with train.open('rb') as stream:
        rows = [read_training_row(stream, record, family) for record in selected]
    _renderer = reject.family(family)
    _context = _renderer.prepare_context(baseline, _bundle)
    seed_training_only(_context, family, SimpleRows(rows))
    _tokenizer = load_tokenizer(baseline['tokenizer'])

    slots = defaultdict(list)                  # type -> row positions, in frozen order
    for index, row in enumerate(rows):
        slots[row['metadata']['catalog_case_id']].append(index)
    identities = {model_trace_sha256(row) for row in rows}
    changes, rejected, anchors = {}, Counter(), set()
    before = order_stats(rows)

    def replace(index, row, identity, record):
        require(identity not in identities, 'duplicate model-visible trace')
        identities.add(identity)
        changes[index] = {'slot': index, 'case_id': row['metadata']['catalog_case_id'], 'old_row_id': rows[index]['row_id'],
                          'new_row_id': row['row_id'], **record}
        rows[index] = row

    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool:
        # 1. Order balancing.
        order_fixed = {}
        for case, stat in sorted(before.items()):
            if stat['sorted_share'] - stat['chance'] <= ORDER_SKEW:
                continue
            def is_sorted(index):
                genes = request_genes(rows[index]['metadata'])
                return genes is not None and genes == sorted(genes)

            candidates = sorted((i for i in slots[case] if is_sorted(i)), key=lambda i: order_key(rows[i]['row_id']))
            needed = stat['sorted_share'] * stat['rows'] - ORDER_TARGET * stat['rows']
            done = failures = 0
            for start in range(0, len(candidates), workers * 4):
                if done >= needed or failures >= ORDER_GIVE_UP:
                    break
                batch = candidates[start:start + workers * 4]
                for index, (row, result) in zip(batch, pool.map(_try, [('order', case, rows[i], None) for i in batch])):
                    if done >= needed or failures >= ORDER_GIVE_UP:
                        break
                    if row is None or result in identities:
                        failures += 1
                        rejected[('order', case, result if row is None else 'duplicate')] += 1
                        continue
                    failures = 0
                    replace(index, row, result, {'kind': 'order_balanced', 'anchor_row_id': rows[index]['row_id']})
                    done += 1
            if done < needed:
                order_fixed[case] = {'rebuilt': done, 'needed': math.ceil(needed)}

        # 2. Contrastive pairs on v2's dimensions, for every type (v2 used only its editable types).
        bundle_all = deepcopy(_bundle)
        for spec in bundle_all['cases']:
            spec['disposition'] = 'editable'
        partners_per_type = Counter()
        pair_cells = Counter()

        def free_slot(case, exclude=()):
            free = [i for i in slots[case] if i not in changes and rows[i]['row_id'] not in anchors
                    and rows[i]['row_id'] not in exclude]
            return min(free, key=lambda i: order_key('slot:' + rows[i]['row_id'])) if free else None

        def accept_partner(anchor_id, candidate, proposal):
            """Place a v2 partner. Helper-built anchors (S2.3/4/5/7) are new rows and are placed too."""
            case = candidate['metadata']['catalog_case_id']
            cell = (family, proposal['dimension'])
            generated = proposal.get('_anchor_candidate') if proposal.get('_canonical_request_pair') else None
            if pair_cells[cell] >= PAIRS_PER_CELL or partners_per_type[case] >= MAX_REPLACED:
                return False
            current = {row['row_id']: row for row in rows}
            try:
                if generated is None:
                    require(anchor_id in current, 'the anchor row was replaced earlier')
                    anchor = current[anchor_id]
                    validate_pair(anchor, candidate, proposal, bundle_all)
                else:
                    anchor = generated
                    anchor_identity = check_row(anchor, anchor['metadata']['catalog_case_id'])
                    require(anchor_identity not in identities, 'duplicate generated anchor')
                identity = check_row(candidate, case)
                require(identity not in identities, 'duplicate partner')
            except Exception as error:  # noqa: BLE001 - a rejected candidate is data, recorded by reason
                rejected[('pair', case, f'{type(error).__name__}: {str(error)[:90]}')] += 1
                return False
            partner_slot = free_slot(case, exclude={anchor_id})
            anchor_slot = free_slot(anchor['metadata']['catalog_case_id'], exclude={anchor_id}) if generated else None
            if partner_slot is None or (generated is not None and (anchor_slot is None or anchor_slot == partner_slot)):
                return False
            record = {'dimension': proposal['dimension'], 'selector': proposal.get('selector')}
            if generated is not None:
                replace(anchor_slot, anchor, anchor_identity, {'kind': 'contrastive_anchor', **record})
            anchors.add(anchor['row_id'])
            replace(partner_slot, candidate, identity, {'kind': 'contrastive_partner', 'anchor_row_id': anchor['row_id'], **record})
            partners_per_type[case] += 1
            pair_cells[cell] += 1
            return True

        templates = {case: [rows[indices[0]]] for case, indices in slots.items()}
        pair_diagnostics = {}
        for _ in iter_pairs(list(rows), _context, bundle_all, templates_by_case=templates, min_pairs=PAIRS_PER_CELL,
                            diagnostics=pair_diagnostics, accept_partner=accept_partner):
            pass

        # 3. Valid vs invalid pairs for the family's reject types.
        twin_cells = {}
        for case in (c for c in REJECT_TYPES if c in slots):
            template = rows[slots[case][0]]
            pool_rows = [i for twin in twin_candidates(case, slots) for i in sorted(slots[twin], key=lambda i: order_key(rows[i]['row_id']))
                         if i not in changes][:TWIN_ATTEMPTS]
            made = 0
            for start in range(0, len(pool_rows), workers * 4):
                if made >= PAIRS_PER_CELL:
                    break
                batch = pool_rows[start:start + workers * 4]
                for index, (row, result) in zip(batch, pool.map(_try, [('twin', case, rows[i], template) for i in batch])):
                    target = free_slot(case)
                    if made >= PAIRS_PER_CELL or partners_per_type[case] >= MAX_REPLACED or target is None:
                        break
                    if row is None or result in identities:
                        rejected[('twin', case, result if row is None else 'duplicate')] += 1
                        continue
                    anchor_id = rows[index]['row_id']
                    anchors.add(anchor_id)
                    replace(target, row, result, {'kind': 'valid_invalid_partner', 'anchor_row_id': anchor_id,
                                                  'anchor_case_id': rows[index]['metadata']['catalog_case_id']})
                    partners_per_type[case] += 1
                    made += 1
            twin_cells[case] = made

    after = order_stats(rows)
    require(Counter(row['metadata']['catalog_case_id'] for row in rows) == Counter({c: 512 for c in slots}), 'a type lost or gained rows')
    with tempfile.TemporaryDirectory(prefix='.' + output.name + '-', dir=DIAGNOSTICS) as temporary:
        staging = Path(temporary)
        (staging / 'rows.jsonl').write_bytes(b''.join(wire(row) for row in rows))
        (staging / 'changes.jsonl').write_bytes(b''.join(encoded(changes[i]) for i in sorted(changes)))
        inputs.assert_unchanged()
        kinds = Counter(change['kind'] for change in changes.values())
        code = [Path(__file__), ROOT / 'runtime/world_model/s2_contrastive_v2.py', ROOT / 'runtime/world_model/s2_reject_reasoning_v4.py',
                ROOT / 'scripts/build_world_model_s2_pairs_release.py']
        manifest = {
            'schema_version': 'mentor-rl-s2-v4-sources', 'family': family, 'baseline_id': baseline['baseline_id'],
            'source_train_sha256': baseline['corpus_files']['train.jsonl']['sha256'], 'rows': len(rows),
            'rows_changed': dict(kinds), 'pairs_per_cell': PAIRS_PER_CELL, 'max_replaced_per_type': MAX_REPLACED,
            'order': {case: {'before': before[case], 'after': after[case]} for case in sorted(before)
                      if before[case]['sorted_share'] - before[case]['chance'] > ORDER_SKEW},
            'order_left_unbalanced': order_fixed,
            'pair_cells': {dimension: pair_cells[(family, dimension)] for dimension in DIMENSIONS},
            'pair_diagnostics': pair_diagnostics.get('deferred_cells', []),
            'valid_invalid_pairs': twin_cells,
            'rejections': sorted([[*key, n] for key, n in rejected.items()], key=lambda x: -x[-1])[:200],
            'validation_and_test_touched': False, 'held_out_bodies_read': False, 'jobs_submitted': False,
            'code_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code},
            'files': {p.name: artifact(p) for p in sorted(staging.iterdir())}}
        manifest['build_id'] = fingerprint(manifest)
        (staging / 'manifest.json').write_bytes(encoded(manifest))
        publish(staging, output)
    return manifest


class SimpleRows:
    """The frozen training rows, in the shape seed_training_only expects."""

    def __init__(self, rows):
        self._rows = rows

    def rows(self, *, original_only=False):
        return iter(self._rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('family', choices=[f'S2.{n}' for n in range(1, 14)])
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    report = build(args.family, workers=args.workers)
    print(json.dumps({'build_id': report['build_id'], 'family': args.family, 'rows_changed': report['rows_changed'],
                      'pair_cells': report['pair_cells'], 'valid_invalid_pairs': report['valid_invalid_pairs'],
                      'order_left_unbalanced': report['order_left_unbalanced']}))
