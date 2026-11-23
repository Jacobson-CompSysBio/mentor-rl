from copy import deepcopy

import pytest

from scripts.assemble_world_model_s2_pairs_release import SentenceRepetition, pair_coverage
from runtime.world_model.s2_contrastive_v2 import DIMENSIONS


def declarations():
    return [{'family': 'S2.1', 'dimension': dimension, 'status': 'not_applicable',
             'reason': 'No eligible approved selector links', 'evidence': {'links': []}}
            for dimension in DIMENSIONS]


def pairs(count):
    return [{'family': 'S2.1', 'dimension': 'standalone_vs_workflow',
             'model_trace_sha256': [f'left-{i}', f'right-{i}']} for i in range(count)]


def test_every_applicable_cell_requires_distinct_pairs():
    bundle = {'cases': [{'family': 'S2.1'}]}
    cells = declarations()
    next(cell for cell in cells if cell['dimension'] == 'standalone_vs_workflow')['status'] = 'applicable'
    report = pair_coverage(bundle, pairs(32), cells, 32)
    assert report['complete'] and report['pair_count'] == 32
    with pytest.raises(ValueError, match='coverage below 32'):
        pair_coverage(bundle, pairs(31), cells, 32)
    with pytest.raises(ValueError, match='duplicate or identical'):
        pair_coverage(bundle, pairs(31) + pairs(1), cells, 32)


def test_unresolved_missing_or_contradictory_applicability_cannot_publish():
    bundle = {'cases': [{'family': 'S2.1'}]}
    cells = declarations()
    cells[0]['status'] = 'unresolved'
    with pytest.raises(ValueError, match='unresolved contrast'):
        pair_coverage(bundle, [], cells, 32)
    with pytest.raises(ValueError, match='exactly once'):
        pair_coverage(bundle, [], declarations()[:-1], 32)
    with pytest.raises(ValueError, match='contradicts non-applicability'):
        pair_coverage(bundle, pairs(1), declarations(), 32)
    cells = declarations()
    cells[0]['evidence'] = None
    with pytest.raises(ValueError, match='supporting evidence'):
        pair_coverage(bundle, [], cells, 32)


def test_only_user_authorized_cell_can_be_deferred_and_remains_visible():
    bundle = {'cases': [{'family': 'S2.4'}]}
    cells = [dict(item, family='S2.4') for item in declarations()]
    next(item for item in cells if item['dimension'] == 'complete_vs_bounded')['status'] = 'unresolved'
    exception = {'family': 'S2.4', 'dimension': 'complete_vs_bounded',
                 'authorization': 'Defer this category and build v2', 'deferred_to': 'next_version',
                 'evidence': {'path': 'diagnostic.json', 'sha256': '0' * 64}}
    report = pair_coverage(bundle, [], cells, 32, deferrals=[exception])
    deferred = next(item for item in report['cells'] if item['dimension'] == 'complete_vs_bounded')
    assert deferred['status'] == 'deferred_by_user' and deferred['underlying_status'] == 'unresolved'
    assert deferred['pairs'] == 0 and deferred['required_pairs_next_version'] == 32
    assert report['complete'] and not report['all_semantically_applicable_dimensions_covered']
    assert pair_coverage(bundle, [], report['cells'], 32, deferrals=[exception]) == report
    with pytest.raises(ValueError, match='unknown applicability status'):
        pair_coverage(bundle, [], report['cells'], 32)
    with pytest.raises(ValueError, match='explicit user authorization'):
        pair_coverage(bundle, [], cells, 32, deferrals=[dict(exception, authorization='inferred')])


def test_repetition_diagnostic_masks_values_and_excludes_historical_context():
    report = SentenceRepetition()
    row = {'messages': [{'role': 'system', 'content': ''},
                       {'role': 'assistant', 'thinking': 'Historical reasoning is excluded.', 'content': {}},
                       {'role': 'harness', 'content': ''},
                       {'role': 'user', 'content': ''},
                       {'role': 'assistant', 'thinking': 'Fetch ENSG00000000001 from ev_first.', 'tool_call': {}},
                       {'role': 'tool', 'content': {}},
                       {'role': 'assistant', 'thinking': 'ENSG00000000001 has 12 neighbors. Stop.', 'content': {}}]}
    report.add(row)
    second = deepcopy(row)
    second['messages'][-3]['thinking'] = 'Fetch ENSG00000000002 from ev_second.'
    second['messages'][-1]['thinking'] = 'ENSG00000000002 has 73 neighbors. Stop.'
    report.add(second)
    result = report.report()
    assert result['sentences'] == 6
    assert result['distinct_masked_sentences'] == 3
    assert result['repeated_occurrence_share'] == 1
    assert result['duplicate_occurrences_beyond_first'] == 3
