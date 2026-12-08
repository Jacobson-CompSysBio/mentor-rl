#!/usr/bin/env python3
"""Report each S2 answer field's ordering convention and how visible it is in training.

For every type and every list of gene IDs in its final answer (at any depth),
classify each training row whose request lists its genes out of sorted order:
the list either follows the request's order, is sorted, or neither. Only such
rows can tell the two conventions apart, so their count is how visible the
convention is to training. A field is flagged when its rows disagree, which
means the native rule depends on something else (a direction, a role) or is
not consistent, and needs a human decision.

Reads only training rows (the v4 sources when built, else the frozen v1 rows'
v3 corpus); writes data/world_model_v4/diagnostics/s2_v4_conventions/report.json.

    python scripts/audit_world_model_s2_conventions_v4.py
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_world_model_s2_sources_v4 import request_genes

DIAGNOSTICS = ROOT / 'data/world_model_v4/diagnostics'
GENE = re.compile(r'^ENSG\d{11}$')


def gene_lists(value, path='result'):
    """Every list of two or more gene IDs inside an answer, with its JSON path (list positions removed)."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield from gene_lists(item, f'{path}.{key}')
    elif isinstance(value, list):
        if len(value) > 1 and all(isinstance(v, str) and GENE.match(v) for v in value):
            yield path, value
        else:
            for item in value:
                yield from gene_lists(item, path + '[]')


def training_rows(family):
    sources = DIAGNOSTICS / f"s2_v4_sources_{family.lower().replace('.', '_')}" / 'rows.jsonl'
    if sources.exists():
        return 'v4 sources', sources
    return 'v3 corpus', ROOT / 'data/world_model_v4/corpora/s2_production_v3_8k/train.jsonl'


def main():
    report, flagged = {}, []
    for number in range(1, 14):
        family = f'S2.{number}'
        label, path = training_rows(family)
        fields = defaultdict(Counter)
        unsorted_requests = Counter()
        with path.open() as stream:
            for line in stream:
                if f'"question_family":"{family}"' not in line.replace(' ', ''):
                    continue
                row = json.loads(line)
                meta = row['metadata']
                genes = request_genes(meta)
                if not genes or genes == sorted(genes):
                    continue
                case = meta['catalog_case_id']
                unsorted_requests[case] += 1
                result = row['messages'][-1]['content'].get('result')
                for field, values in gene_lists(result):
                    if set(values) <= set(genes):
                        ordered = [g for g in genes if g in values]
                        if ordered == sorted(values):
                            continue  # this subset reads the same under both conventions, so it decides nothing
                        kind = 'request order' if values == ordered else 'sorted' if values == sorted(values) else 'other'
                        fields[(case, field)][kind] += 1
        for (case, field), counts in sorted(fields.items()):
            entry = {'source': label, 'unsorted_training_requests': unsorted_requests[case], **counts}
            # Pair lists hold both orientations of a pair, and edge endpoints follow the
            # edge's direction: for these, order is defined by direction, not by a convention.
            entry['order_defined_by'] = ('orientation' if field.endswith('_pairs[]') or field.startswith('result.edge_results[]')
                                         else 'edge direction' if 'edges[]' in field else 'convention')
            report.setdefault(case, {})[field] = entry
            if entry['order_defined_by'] == 'convention' and len([k for k in ('request order', 'sorted') if counts.get(k)]) > 1:
                flagged.append({'case_id': case, 'field': field, **entry})
    out = DIAGNOSTICS / 's2_v4_conventions'
    out.mkdir(exist_ok=True)
    (out / 'report.json').write_text(json.dumps({'fields': report, 'mixed_conventions': flagged}, indent=1) + '\n')
    print(json.dumps({'types_with_gene_lists': len(report), 'mixed_conventions': len(flagged)}))


if __name__ == '__main__':
    main()
