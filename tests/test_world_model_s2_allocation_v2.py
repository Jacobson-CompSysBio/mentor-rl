from copy import deepcopy

import pytest

from runtime.world_model.s2_allocation_v2 import (
    allocate_quotas, branch_report, difficulty_features, row_features, select_balanced,
)


def spec(key, *, disposition='editable', decision='stop', calls=1, context=False, shape='common'):
    return {'case_id': key, 'family': key.rsplit('.', 1)[0], 'disposition': disposition,
            'baseline': {'training_rows': 512},
            'evidence': {'patterns': [{'observations': [{}] if context else [], 'rows': 512}]},
            'execution': {'patterns': [{'calls': [{}] * calls, 'rows': 512}]},
            'completion': {'decision': decision},
            'request': {'selector_values': {'mode': ['complete']}},
            'result': {'shape_variants': [{'shape_id': shape, 'rows': 512}]}}


def descriptor(case, index, *, action='call', decision='stop', mode='complete'):
    return {'row_id': f'{case}-{index:06}', 'case_id': case, 'family': case.rsplit('.', 1)[0],
            'split': 'train', 'split_unit': 'original-training-source',
            'branches': {'action': action, 'decision': decision, 'mode': mode, 'context': 'none',
                         'derivation': 'none', 'call_count': '1', 'schema_variant': 'same'},
            'difficulty': {'supplied_prior_context': False, 'derived_value': False, 'multiple_calls': False}}


def test_capacity_constrained_mix_protected_rows_and_mandatory_rounding():
    specs = [spec('S2.1.1', disposition='protected'), spec('S2.1.2', context=True, calls=2)]
    report = allocate_quotas(specs, available_by_case={'S2.1.1': 512, 'S2.1.2': 1024},
                             required_by_case={'S2.1.2': 545}, replay_capacities={'S1': 216, 'S0': 72})
    assert report['quotas'] == {'S2.1.1': 512, 'S2.1.2': 640}
    assert report['stage_counts'] == {'S2': 1152, 'S1': 216, 'S0': 72}
    assert report['replay_capacity_limited']
    assert report['cases'][1]['mandatory_minimum'] == 560


def test_unavailable_candidates_and_impossible_pair_minimum_fail_closed():
    cases = [spec('S2.1.1', context=True)]
    assert allocate_quotas(cases, available_by_case={'S2.1.1': 547})['quotas'] == {'S2.1.1': 544}
    with pytest.raises(ValueError, match='capacity cannot satisfy'):
        allocate_quotas(cases, available_by_case={'S2.1.1': 547}, required_by_case={'S2.1.1': 545})
    with pytest.raises(ValueError, match='mandatory coverage exceeds'):
        allocate_quotas(cases, available_by_case={'S2.1.1': 1024}, required_by_case={'S2.1.1': 528},
                        replay_capacities={'S1': 96, 'S0': 32})
    with pytest.raises(ValueError, match='protected type'):
        allocate_quotas([spec('S2.1.1', disposition='protected')], available_by_case={'S2.1.1': 1024},
                        required_by_case={'S2.1.1': 513})


def test_family_imbalance_moves_expansion_to_minority_decision():
    cases = [spec('S2.1.1', context=True), spec('S2.1.2', context=True),
             spec('S2.1.3', decision='continue', context=True)]
    availability = {case['case_id']: 1024 for case in cases}
    result = allocate_quotas(cases, available_by_case=availability)
    assert sum(result['quotas'].values()) == 3 * 640
    assert result['quotas']['S2.1.3'] > result['quotas']['S2.1.1']
    assert result == allocate_quotas(list(reversed(cases)), available_by_case=dict(reversed(list(availability.items()))))


def test_rare_schema_uses_family_frequency_and_exact_ten_percent_boundary():
    cases = [spec(f'S2.1.{i}', shape='rare' if i == 1 else 'common') for i in range(1, 11)]
    assert not difficulty_features(cases)['S2.1.1']['features']['rare_schema_variant']
    cases.append(spec('S2.1.11'))
    assert difficulty_features(cases)['S2.1.1']['features']['rare_schema_variant']
    assert not difficulty_features(cases)['S2.1.2']['derived_value_coverage_complete']


def test_selection_preserves_baseline_and_pairs_and_favours_underrepresented_branches():
    rows = [descriptor('S2.1.1', i, mode='complete' if i < 600 else 'top_k') for i in range(800)]
    original_ids = [row['row_id'] for row in rows[:512]]
    pair = {'left_row_id': rows[0]['row_id'], 'right_row_id': rows[799]['row_id']}
    result = select_balanced(rows, {'S2.1.1': 640}, existing_row_ids=original_ids, pair_links=[pair])
    assert result['case_counts'] == {'S2.1.1': 640}
    assert result['all_existing_rows_retained'] and result['all_pair_endpoints_retained']
    assert result['branch_distributions']['S2.1']['mode']['counts'] == {'complete': 512, 'top_k': 128}
    assert result == select_balanced(list(reversed(rows)), {'S2.1.1': 640}, existing_row_ids=original_ids, pair_links=[pair])
    with pytest.raises(ValueError, match='mandatory pair or baseline rows'):
        select_balanced(rows, {'S2.1.1': 640}, mandatory_row_ids=['missing'])
    with pytest.raises(ValueError, match='cannot retain mandatory'):
        select_balanced(rows, {'S2.1.1': 512}, existing_row_ids=original_ids, pair_links=[pair])


def test_candidate_uniqueness_and_training_split_are_not_relaxed():
    rows = [descriptor('S2.1.1', i) for i in range(512)]
    with pytest.raises(ValueError, match='duplicate or unknown'):
        select_balanced(rows + [rows[0]], {'S2.1.1': 512})
    duplicate = deepcopy(rows)
    duplicate[0]['model_trace_sha256'] = duplicate[1]['model_trace_sha256'] = 'same'
    with pytest.raises(ValueError, match='duplicate model-visible'):
        select_balanced(duplicate, {'S2.1.1': 512})
    rows[0]['split'] = 'test'
    with pytest.raises(ValueError, match='held-out'):
        select_balanced(rows, {'S2.1.1': 512})


def test_row_features_distinguish_real_arithmetic_from_measured_native_values():
    row = {'row_id': 'row', 'metadata': {'catalog_case_id': 'S2.1.1', 'question_family': 'S2.1',
           'split': 'train', 'split_unit': 'group'}, 'messages': [
        {'role': 'harness', 'content': '{"observations": []}'},
        {'role': 'tool', 'content': {}},
        {'role': 'assistant', 'content': {'continuation_decision': 'stop', 'status': 'resolved',
                                         'result': {'count': 2}}}]}
    plan = {'case_id': 'S2.1.1', 'task': {'split': 'train'},
            'terminal': deepcopy(row['messages'][-1]['content']),
            'turns': [{'derivations': [{'operation': 'measured_value', 'inputs': [], 'output': 2}]}]}
    assert row_features(row)['difficulty']['derived_value'] is None
    assert row_features(row, plan)['difficulty']['derived_value'] is False
    plan['turns'][0]['derivations'].append({'operation': 'list_length', 'inputs': [], 'output': 2})
    assert row_features(row, plan)['difficulty']['derived_value'] is True
    plan['terminal']['result']['count'] = 3
    with pytest.raises(ValueError, match='different terminal'):
        row_features(row, plan)


def test_report_includes_feasible_unselected_branches():
    report = branch_report([descriptor('S2.1.1', 0)], supported_categories={'S2.1': {'mode': ['complete', 'top_k']}})
    assert report['S2.1']['mode']['counts'] == {'complete': 1, 'top_k': 0}
    assert report['S2.1']['mode']['total_variation_from_uniform'] == 0.5
