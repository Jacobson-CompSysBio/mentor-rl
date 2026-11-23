"""Small independent primitives shared by the S2 v2 trace auditors."""

import hashlib
import json


class TraceValidationError(ValueError):
    def __init__(self, code, detail, *, turn=None):
        self.code, self.turn = code, turn
        where = '' if turn is None else f' turn={turn}'
        super().__init__(f'{code}{where}: {detail}')


def require(condition, code, detail, *, turn=None):
    if not condition:
        raise TraceValidationError(code, detail, turn=turn)


def encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'),
                       allow_nan=False) + '\n').encode('utf-8')


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def same(first, second):
    # Python's equality conflates bool and int; source facts must retain types.
    return encoded(first) == encoded(second)


def evidence_ids(observation):
    return list(dict.fromkeys(item['evidence_id'] for channel in ('registry', 'graph')
                for item in observation['provenance'][channel] if 'evidence_id' in item))


def failure_response(remaining):
    require(remaining is None or type(remaining) is int and remaining in (0, 1),
            'RETRY_ALLOWANCE', 'unsupported backend retry allowance')
    suffix = '' if remaining is None else f' retries_remaining={remaining}'
    return {'status': 'error', 'provenance': {'registry': [], 'graph': []},
            'error_code': 'BACKEND_UNAVAILABLE', 'message': 'The graph backend is unavailable.' + suffix}


def failure_allowance(response):
    for allowance in (None, 0, 1):
        if same(response, failure_response(allowance)):
            return allowance
    raise TraceValidationError('TRANSPORT_FAILURE', 'response is not an approved backend failure')
