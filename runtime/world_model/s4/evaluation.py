"""Apply S4's family floors and near-cutoff gate to canonical row scores."""

from collections import defaultdict


def tiered_gate(records, answers, settings):
    families, near = defaultdict(list), []
    for row in records:
        families[row['question_family']].append(row)
        meta = answers[row['row_id']]['scoring_metadata']
        if meta['catalog_case_id'] in settings['banded_types'] and meta['stratum'] == 'just_beyond':
            near.append(row)

    def rate(rows, field):
        return sum(row[field] for row in rows) / len(rows) if rows else None

    observed = {'valid_trajectory': rate(records, 'valid_trajectory'),
                'exact_tool_calls': rate(records, 'exact_tool_calls'),
                'just_beyond': rate(near, 'structured_accuracy')}
    checks = {field: observed[field] is not None and observed[field] >= settings['minimum_valid_trajectory']
              for field in ('valid_trajectory', 'exact_tool_calls')}
    for family, floor in settings['family_floors'].items():
        observed[family] = rate(families[family], 'structured_accuracy')
        checks[family] = observed[family] is not None and observed[family] >= floor
    checks['just_beyond'] = observed['just_beyond'] is not None and observed['just_beyond'] >= settings['minimum_just_beyond']
    checks['family_coverage'] = set(families) == set(settings['family_floors'])
    return {'profile': settings['profile'], 'mode': 'gate', 'passed': all(checks.values()),
            'checks': checks, 'observed': observed, 'thresholds': settings,
            'just_beyond_rows': len(near)}
