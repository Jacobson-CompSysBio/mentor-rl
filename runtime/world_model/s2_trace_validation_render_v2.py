"""Check the factual grammar of Step 4 renders, without invoking the renderer.

This checks the current deterministic renderer contract. Future LLM paraphrases
need the separate Step 10 rewrite/semantic validation contract.
"""

import json

from .s2_trace_validation_common_v2 import require, same, evidence_ids


SLOTS = ('request', 'identities', 'evidence_inventory', 'missing_work', 'derivation', 'decision')


def _parse(text, prefix, values, separators, *, turn):
    """Consume every character; an added factual claim cannot hide after JSON."""
    require(isinstance(text, str) and text.startswith(prefix), 'RENDER_TEXT', 'renderer clause differs', turn=turn)
    text = text[len(prefix):]
    decoder = json.JSONDecoder()
    for expected, separator in zip(values, separators):
        value, end = decoder.raw_decode(text)
        require(same(value, expected), 'RENDER_FACT', 'rendered factual span differs from the validated plan', turn=turn)
        require(text[end:].startswith(separator), 'RENDER_TEXT', 'renderer separator differs', turn=turn)
        text = text[end + len(separator):]
    require(text == '', 'RENDER_TEXT', 'unvalidated prose follows a factual span', turn=turn)


def validate_rendered(plan, rendered_turns):
    require(isinstance(rendered_turns, (list, tuple)) and len(rendered_turns) == len(plan['turns']),
            'RENDER_COVERAGE', 'rendered turns do not cover the execution exactly')
    records = {record['record_id']: record for record in plan['records']}
    for index, (turn, slots) in enumerate(zip(plan['turns'], rendered_turns)):
        require(isinstance(slots, dict) and set(slots) == set(SLOTS), 'RENDER_SLOTS', 'six factual renderer slots are required', turn=index)
        _parse(slots['request'], 'The request interpretation is ',
               [turn['request_interpretation'], plan['task']['request']], ['. The literal request is ', '.'], turn=index)
        _parse(slots['identities'], 'Identity bindings at this turn are ', [turn['identities']], ['.'], turn=index)
        if turn['evidence_inventory']:
            _parse(slots['evidence_inventory'], 'The visible evidence inventory is ', [turn['evidence_inventory']], ['.'], turn=index)
        else:
            require(slots['evidence_inventory'] == 'No supplied or acquired observations are visible at this turn.',
                    'RENDER_EVIDENCE', 'empty inventory statement differs', turn=index)
        missing = turn['missing_work']
        if missing['next_call'] is not None:
            _parse(slots['missing_work'], 'The required next acquisition is ', [missing['next_call']], ['.'], turn=index)
        elif missing['issue_code']:
            _parse(slots['missing_work'], 'The unresolved prerequisite is ', [missing['issue_code']], ['.'], turn=index)
        else:
            require(slots['missing_work'] == 'The family policy has no remaining acquisition for this request.',
                    'RENDER_REQUIREMENT', 'remaining-work statement differs', turn=index)
        lines = slots['derivation'].split('\n') if slots['derivation'] else []
        require(len(lines) == len(turn['derivations']), 'RENDER_DERIVATION', 'render omits or adds a derivation', turn=index)
        for node, line in zip(turn['derivations'], lines):
            if node['operation'] == 'reference_policy_execution':
                supporting = {item['record_id'] for item in turn['evidence_inventory'] if item['used_by_policy']}
                expected = [{'evidence_ids': evidence_ids(records[key]['observation']),
                             'operation': records[key]['observation']['operation'],
                             'result': records[key]['observation'].get('result')}
                            for key in turn['used_record_ids'] if key in supporting]
                if expected:
                    _parse(line, 'The supporting source observations contain ', [expected], ['.'], turn=index)
                else:
                    _parse(line, 'The request and registered metadata determine ', [node['output']], ['.'], turn=index)
            else:
                _parse(line, 'Apply ' + node['operation'] + ' to ',
                       [node['inputs'], node['parameters'], node['output']],
                       [' with ', '; the result is ', '.'], turn=index)
        decision = turn['decision']
        expected = ('Continue to ' + decision['workflow_target'] + ': ' + decision['detail']
                    if decision['kind'] == 'continue' else decision['kind'].capitalize() + ': ' + decision['detail']
                    + ' Reason: ' + decision['reason_code'] + '.')
        require(slots['decision'] == expected, 'RENDER_DECISION', 'rendered decision differs', turn=index)
