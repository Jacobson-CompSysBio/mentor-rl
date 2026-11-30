"""Deterministic, capacity-constrained allocation for the S2 v2 release.

This module consumes qualified training candidates; it does not qualify a new
trajectory or change its case, source group, split, or contents. Rule-based
difficulty features determine the expansion budget. Integer water filling then
favours underrepresented family branches within actual candidate capacities.
"""

from collections import Counter, defaultdict, deque
from collections.abc import Mapping
from fractions import Fraction
import json

from .s2_case_specs_v2 import case_order, fingerprint, infer_shape


VERSION = 'mentor-rl-s2-allocation-v2'
FEATURES = ('supplied_prior_context', 'derived_value', 'multiple_calls', 'rare_schema_variant')
BALANCE_AXES = ('action', 'decision', 'mode')
REPORT_AXES = BALANCE_AXES + ('context', 'derivation', 'call_count', 'schema_variant')
FLOOR, CAP, UNIT = 512, 1024, 16


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _cases(specs):
    cases = specs['cases'] if isinstance(specs, Mapping) else specs
    result = {case['case_id']: case for case in cases}
    require(len(result) == len(cases), 'duplicate case specifications')
    require(all(case['disposition'] in ('editable', 'protected') for case in cases),
            'unknown case disposition')
    return result


def _integer(value, label):
    require(type(value) is int and value >= 0, label + ' must be a nonnegative integer')
    return value


def _label(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _derivation_operations(value):
    """Include nested family proof packets, excluding native measured copies."""
    if isinstance(value, Mapping):
        if 'operation' in value and 'inputs' in value and 'output' in value:
            yield value['operation']
        for child in value.values():
            yield from _derivation_operations(child)
    elif isinstance(value, list):
        for child in value:
            yield from _derivation_operations(child)


def plan_features(plan):
    """Compact a validated plan for a streaming row-to-plan join."""
    operations = sorted(set(_derivation_operations(plan.get('turns', []))))
    return {'schema_version': 'mentor-rl-s2-allocation-plan-features-v2',
            'case_id': plan['case_id'], 'split': plan['task']['split'],
            'terminal_result_sha256': fingerprint(plan['terminal']['result']),
            'continuation_decision': plan['terminal']['continuation_decision'],
            'derivation_operations': [op for op in operations
                                      if op not in ('reference_policy_execution', 'measured_value')]}


def row_features(row, plan=None):
    """Describe an actual training trajectory without reading hidden sources.

    ``plan`` must be its already validated execution plan. Without one, derived
    value coverage is explicitly unknown; conditional family derivation menus
    are never mistaken for realized arithmetic.
    """
    meta, messages = row['metadata'], row['messages']
    require(meta.get('split') == 'train', 'allocation accepts training rows only')
    case = meta['catalog_case_id']
    family = meta['question_family']
    require(family == case.rsplit('.', 1)[0], 'candidate family disagrees with case')
    require(messages and messages[-1]['role'] == 'assistant', 'candidate has no terminal assistant')
    final = messages[-1]['content']
    require(isinstance(final, Mapping) and isinstance(final.get('result'), Mapping),
            'candidate has no structured terminal result')
    observations = []
    for message in messages:
        if message['role'] == 'harness':
            context = message['content']
            context = json.loads(context) if isinstance(context, str) else context
            observations.extend(context.get('observations', []))
    calls = sum(message['role'] == 'tool' for message in messages)
    decision = final['continuation_decision']
    require(decision in ('stop', 'continue', 'defer'), 'unknown terminal decision')
    action = 'diagnose' if decision == 'defer' else 'call' if calls else 'reuse'
    request = meta.get('request') or {}
    request = request if isinstance(request, Mapping) else {}
    result = final['result']
    collection = result.get('collection') or {}
    mode = meta.get('mode', request.get('mode', collection.get('mode', 'not_applicable')))
    operations = None
    if plan is not None:
        summary = plan if plan.get('schema_version') == 'mentor-rl-s2-allocation-plan-features-v2' else plan_features(plan)
        require(summary['case_id'] == case and summary['split'] == 'train',
                'candidate plan has a different case or split')
        require(summary['terminal_result_sha256'] == fingerprint(result)
                and summary['continuation_decision'] == decision,
                'candidate plan has a different terminal result or decision')
        operations = summary['derivation_operations']
    return {'row_id': row['row_id'], 'case_id': case, 'family': family,
            'split': 'train', 'split_unit': meta['split_unit'],
            'branches': {'action': action, 'decision': decision, 'mode': _label(mode),
                         'context': 'supplied' if observations else 'none',
                         'derivation': 'unknown' if operations is None else 'derived' if operations else 'none',
                         'call_count': str(calls),
                         'schema_variant': 'result_' + fingerprint(infer_shape(result))},
            'difficulty': {'supplied_prior_context': bool(observations),
                           'derived_value': None if operations is None else bool(operations),
                           'multiple_calls': calls > 1},
            'derivation_operations': operations}


def difficulty_features(specs, baseline_candidates=None):
    """Compute the four rule features using frozen family schema frequencies."""
    cases = _cases(specs)
    schema_counts, family_rows = defaultdict(Counter), Counter()
    for case in cases.values():
        family_rows[case['family']] += case['baseline']['training_rows']
        for shape in case['result']['shape_variants']:
            schema_counts[case['family']][shape['shape_id']] += shape['rows']
    observed = defaultdict(list)
    if baseline_candidates is not None:
        seen = set()
        for row in baseline_candidates:
            key = row['row_id']
            require(key not in seen and row['case_id'] in cases, 'duplicate or unknown baseline candidate')
            seen.add(key)
            observed[row['case_id']].append(row)
    result = {}
    for key, case in cases.items():
        flags = {
            'supplied_prior_context': any(p['observations'] for p in case['evidence']['patterns']),
            'derived_value': False,
            'multiple_calls': any(len(p['calls']) > 1 for p in case['execution']['patterns']),
            'rare_schema_variant': any(10 * schema_counts[case['family']][shape['shape_id']]
                                       < family_rows[case['family']]
                                       for shape in case['result']['shape_variants']),
        }
        rows = observed.get(key, [])
        known = bool(rows) and all(row.get('difficulty', {}).get('derived_value') is not None for row in rows)
        if rows:
            require(len(rows) == case['baseline']['training_rows'], 'baseline feature coverage is incomplete for ' + key)
            for feature in FEATURES[:3]:
                flags[feature] = any(row.get('difficulty', {}).get(feature) is True for row in rows)
        count = sum(flags.values())
        result[key] = {'features': flags, 'feature_count': count,
                       'multiplier': min(2.0, 1 + count / 4),
                       'rule_target': FLOOR if case['disposition'] == 'protected' else FLOOR + 128 * count,
                       'derived_value_coverage_complete': known,
                       'rare_schema_family_denominator': family_rows[case['family']]}
    return result


def _baseline_profiles(cases, candidates):
    profiles = {key: {axis: Counter() for axis in BALANCE_AXES} for key in cases}
    if candidates is not None:
        counts, ids = Counter(), set()
        for row in candidates:
            key = row['case_id']
            require(key in cases and row['row_id'] not in ids, 'invalid baseline branch candidate')
            require(row.get('split', 'train') == 'train', 'held-out allocation candidate')
            ids.add(row['row_id'])
            counts[key] += 1
            for axis in BALANCE_AXES:
                profiles[key][axis][_label(row['branches'][axis])] += 1
        require(all(counts[key] == cases[key]['baseline']['training_rows'] for key in cases),
                'baseline branch coverage is incomplete')
        return profiles
    for key, case in cases.items():
        n = case['baseline']['training_rows']
        decision = case['completion']['decision']
        profiles[key]['decision'][decision] = n
        for pattern in case['execution']['patterns']:
            action = 'diagnose' if decision == 'defer' else 'call' if pattern['calls'] else 'reuse'
            profiles[key]['action'][action] += pattern['rows']
        modes = case['request']['selector_values'].get('mode', [])
        if len(modes) <= 1:
            profiles[key]['mode'][_label(modes[0]) if modes else 'not_applicable'] = n
        # Multiple selectors without frequencies are deliberately not imputed.
    return profiles


def _parity_cost(counts):
    total = sum(counts.values())
    if not total or len(counts) < 2:
        return Fraction(0)
    return sum((count / total - Fraction(1, len(counts))) ** 2 for count in counts.values())


def allocate_quotas(specs, *, available_by_case, required_by_case=None,
                    replay_capacities=None, total_s2_limit=None,
                    baseline_candidates=None, features_by_case=None):
    """Allocate rows in units of sixteen, respecting mandatory pair endpoints.

    ``required_by_case`` counts the *union* of retained baseline and mandatory
    pair rows. ``available_by_case`` counts distinct qualified candidates, not
    generator attempts. All baseline rows are retained. The rule targets define
    a total budget, then marginal family parity improvements determine where to
    spend it; remaining rule-target deficits break ties deterministically.
    """
    cases = _cases(specs)
    require(set(available_by_case) == set(cases), 'candidate availability does not cover exactly the retained types')
    required_by_case = required_by_case or {}
    require(set(required_by_case) <= set(cases), 'mandatory rows include an unknown case')
    replay_capacities = {'S1': 55000, 'S0': 16384} if replay_capacities is None else replay_capacities
    require(set(replay_capacities) == {'S1', 'S0'}, 'replay capacity must cover S1 and S0')
    capacity = min(UNIT * (_integer(replay_capacities['S1'], 'S1 capacity') // 3),
                   UNIT * _integer(replay_capacities['S0'], 'S0 capacity'))
    if total_s2_limit is not None:
        capacity = min(capacity, _integer(total_s2_limit, 'S2 limit') // UNIT * UNIT)
    baseline_candidates = list(baseline_candidates) if baseline_candidates is not None else None
    features = difficulty_features(specs, baseline_candidates) if features_by_case is None else features_by_case
    require(set(features) == set(cases), 'difficulty features do not cover exactly the retained types')
    profiles = _baseline_profiles(cases, baseline_candidates)
    quotas, limits, desired, minima = {}, {}, {}, {}
    for key, case in cases.items():
        require(case['baseline']['training_rows'] == FLOOR, 'unexpected frozen per-type floor')
        available = _integer(available_by_case[key], 'available rows')
        required = max(FLOOR, _integer(required_by_case.get(key, FLOOR), 'mandatory rows'))
        if case['disposition'] == 'protected':
            require(required == FLOOR, 'protected type cannot acquire new mandatory rows: ' + key)
            limits[key] = FLOOR
        else:
            limits[key] = min(CAP, available // UNIT * UNIT)
        minima[key] = (required + UNIT - 1) // UNIT * UNIT
        require(available >= FLOOR and minima[key] <= limits[key], 'qualified candidate capacity cannot satisfy minimum for ' + key)
        count = features[key]['feature_count']
        require(type(count) is int and 0 <= count <= 4, 'invalid difficulty feature count')
        target = FLOOR if case['disposition'] == 'protected' else FLOOR + 128 * count
        desired[key] = max(minima[key], min(limits[key], target))
        quotas[key] = minima[key]
    require(sum(minima.values()) <= capacity, 'mandatory coverage exceeds distinct replay capacity')
    budget = min(capacity, sum(desired.values()))
    family_counts = defaultdict(lambda: {axis: Counter() for axis in BALANCE_AXES})
    per_unit = {}
    for key, profile in profiles.items():
        family = cases[key]['family']
        per_unit[key] = {}
        for axis, counts in profile.items():
            n = sum(counts.values())
            per_unit[key][axis] = {label: Fraction(UNIT * count, n) for label, count in counts.items()} if n else {}
            for label, count in counts.items():
                family_counts[family][axis][label] += Fraction(quotas[key] * count, n)
    order = sorted(cases, key=case_order)
    while sum(quotas.values()) < budget:
        family_costs = {family: {axis: _parity_cost(counts) for axis, counts in axes.items()}
                        for family, axes in family_counts.items()}
        best, best_score = None, None
        for key in order:
            if quotas[key] >= limits[key]:
                continue
            family = cases[key]['family']
            benefit = Fraction(0)
            for axis in BALANCE_AXES:
                updated = family_counts[family][axis].copy()
                updated.update(per_unit[key][axis])
                benefit += family_costs[family][axis] - _parity_cost(updated)
            deficit = Fraction(desired[key] - quotas[key], max(UNIT, desired[key] - FLOOR))
            score = (benefit, deficit, features[key]['feature_count'], -quotas[key])
            if best_score is None or score > best_score:
                best, best_score = key, score
        require(best is not None, 'allocation budget exceeds all candidate capacities')
        quotas[best] += UNIT
        for axis in BALANCE_AXES:
            family_counts[cases[best]['family']][axis].update(per_unit[best][axis])
    s2 = sum(quotas.values())
    stage_counts = {'S2': s2, 'S1': s2 // UNIT * 3, 'S0': s2 // UNIT}
    records = []
    for key in order:
        records.append({'case_id': key, 'disposition': cases[key]['disposition'],
                        'rows_before': FLOOR, 'rows_after': quotas[key],
                        'qualified_available': available_by_case[key], 'mandatory_minimum': minima[key],
                        'rule_target': FLOOR if cases[key]['disposition'] == 'protected' else FLOOR + 128 * features[key]['feature_count'],
                        'features': features[key],
                        'candidate_limited': cases[key]['disposition'] == 'editable'
                                             and limits[key] < (FLOOR + 128 * features[key]['feature_count']),
                        'difference_from_rule_target': quotas[key] - (FLOOR if cases[key]['disposition'] == 'protected' else FLOOR + 128 * features[key]['feature_count'])})
    return {'schema_version': VERSION, 'quotas': quotas, 'cases': records,
            'stage_counts': stage_counts, 'total_training_rows': sum(stage_counts.values()),
            'replay_capacities': dict(replay_capacities), 's2_capacity_ceiling': capacity,
            'requested_s2_rows': sum(desired.values()), 'replay_capacity_limited': sum(desired.values()) > capacity,
            'algorithm': 'integer_marginal_family_parity_then_rule_deficit',
            'parity_guarantee': 'greedy_local_improvement; exact_parity_not_guaranteed',
            'baseline_rows_preserved': True}


def branch_report(candidates, *, supported_categories=None):
    """Measure realized distributions, including feasible but absent branches."""
    counts = defaultdict(lambda: {axis: Counter() for axis in REPORT_AXES})
    for row in candidates:
        for axis in REPORT_AXES:
            counts[row['family']][axis][_label(row['branches'].get(axis, 'unknown'))] += 1
    for family, axes in (supported_categories or {}).items():
        for axis, labels in axes.items():
            for label in labels:
                counts[family][axis][_label(label)] += 0
    report = {}
    for family in sorted(counts, key=lambda name: tuple(map(int, name.split('.')[1:]))):
        report[family] = {}
        for axis in REPORT_AXES:
            counter = counts[family][axis]
            n = sum(counter.values())
            k = len(counter)
            report[family][axis] = {
                'counts': dict(sorted(counter.items())), 'total': n,
                'share_range': (max(counter.values()) - min(counter.values())) / n if n else 0,
                'total_variation_from_uniform': sum(abs(count / n - 1 / k) for count in counter.values()) / 2 if n and k else 0,
            }
    return report


def select_balanced(candidates, quotas, *, mandatory_row_ids=(), existing_row_ids=(), pair_links=()):
    """Select immutable candidate descriptors while retaining baseline and pairs.

    Pair links use ``left_row_id``/``right_row_id``. Both endpoints are mandatory;
    an existing protected partner is selected from the ordinary baseline pool.
    Every input candidate must already have passed source, case, trace, length,
    and uniqueness checks. Selection operates on descriptors, never row bodies.
    """
    candidates = list(candidates)
    existing_row_ids, pair_links = set(existing_row_ids), list(pair_links)
    by_id, by_case, supported = {}, defaultdict(list), defaultdict(lambda: defaultdict(set))
    identities = set()
    for row in candidates:
        key, case = row['row_id'], row['case_id']
        require(key not in by_id and case in quotas, 'duplicate or unknown selection candidate')
        require(row.get('split', 'train') == 'train', 'held-out selection candidate')
        require(row['family'] == case.rsplit('.', 1)[0], 'selection candidate family differs')
        identity = row.get('model_trace_sha256')
        require(identity is None or identity not in identities, 'duplicate model-visible candidate')
        if identity is not None:
            identities.add(identity)
        by_id[key] = row
        by_case[case].append(row)
        for axis in REPORT_AXES:
            supported[row['family']][axis].add(_label(row['branches'].get(axis, 'unknown')))
    required = set(mandatory_row_ids) | existing_row_ids
    for pair in pair_links:
        require(pair['left_row_id'] != pair['right_row_id'], 'contrastive pair endpoints are identical')
        required.update((pair['left_row_id'], pair['right_row_id']))
    require(required <= set(by_id), 'mandatory pair or baseline rows are unavailable')
    chosen, chosen_ids, counts, family_counts = [], set(), Counter(), defaultdict(lambda: defaultdict(Counter))

    def add(row):
        chosen.append(row)
        chosen_ids.add(row['row_id'])
        counts[row['case_id']] += 1
        for axis in BALANCE_AXES:
            family_counts[row['family']][axis][_label(row['branches'][axis])] += 1

    for key in sorted(required):
        add(by_id[key])
    pools = {}
    for case in sorted(quotas, key=case_order):
        quota = _integer(quotas[case], 'quota')
        require(FLOOR <= quota <= CAP and quota % UNIT == 0, 'quota violates the per-type release bounds')
        require(counts[case] <= quota <= len(by_case[case]), 'quota cannot retain mandatory rows or lacks candidates: ' + case)
        grouped = defaultdict(list)
        for row in by_case[case]:
            if row['row_id'] not in chosen_ids:
                signature = tuple(_label(row['branches'].get(axis, 'unknown')) for axis in REPORT_AXES)
                grouped[signature].append(row)
        pools[case] = {sig: deque(sorted(rows, key=lambda row: row['row_id'])) for sig, rows in sorted(grouped.items())}
    # Round-robin cases avoid letting traversal order exhaust favourable branches.
    while any(counts[case] < quotas[case] for case in quotas):
        for case in sorted(quotas, key=case_order):
            if counts[case] >= quotas[case]:
                continue
            family = case.rsplit('.', 1)[0]
            best, score = None, None
            for signature, pool in pools[case].items():
                if not pool:
                    continue
                # Minimize the exact marginal change in squared category counts.
                # All buckets contribute one row per axis, so the common terms
                # cancel and a smaller sum of existing counts is preferable.
                current = sum(Fraction(family_counts[family][axis][signature[index]],
                                       max(1, sum(family_counts[family][axis].values())))
                              for index, axis in enumerate(BALANCE_AXES))
                candidate_score = (current, signature, pool[0]['row_id'])
                if score is None or candidate_score < score:
                    best, score = signature, candidate_score
            require(best is not None, 'candidate pool exhausted before its quota')
            add(pools[case][best].popleft())
    selected = sorted(chosen, key=lambda row: (case_order(row['case_id']), row['row_id']))
    return {'selected': selected, 'selected_row_ids': [row['row_id'] for row in selected],
            'case_counts': dict(sorted(counts.items(), key=lambda item: case_order(item[0]))),
            'mandatory_rows': len(required), 'pair_count': len(pair_links),
            'branch_distributions': branch_report(selected, supported_categories=supported),
            'all_existing_rows_retained': set(existing_row_ids) <= chosen_ids,
            'all_pair_endpoints_retained': all(pair['left_row_id'] in chosen_ids and pair['right_row_id'] in chosen_ids for pair in pair_links)}
