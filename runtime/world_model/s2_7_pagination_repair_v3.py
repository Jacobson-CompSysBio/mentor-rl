"""Authorized removal of injected empty pages from exactly 64 S2.7.13 rows.

Original IDs remain source-lineage identifiers. Every question, graph value,
nonempty acquisition and final semantic field is fixed. Historical generators,
validators, review artifacts and the four-call evaluator limit are unchanged.
"""
from copy import deepcopy
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from . import s2_7_reasoning_v3 as reasoning
from .s2_case_specs_v2 import fingerprint

ROOT = Path(__file__).resolve().parents[2]
REVIEW = ROOT / 'data/world_model_v4/diagnostics/s2_v3_s2_7_reasoning_review'
FAILURES_SHA256 = 'dc425b902ecb3d5281c5dc382b7fd317dbddaee243a952d42bede32dcdb66251'
REVIEW_BUILD_ID = '42eed305f7ff47605d232804c2dd243f01da48496a7ba6cd0d8753f2eb3630e1'
require = reasoning.require


def wire(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode() + b'\n'


def without_thinking(row):
    result = deepcopy(row)
    for message in result['messages'][3:]:
        if message['role'] == 'assistant':
            message.pop('thinking', None)
    return result


@lru_cache(maxsize=1)
def authorized_row_ids():
    raw = (REVIEW / 'budget_failures.jsonl').read_bytes()
    require(hashlib.sha256(raw).hexdigest() == FAILURES_SHA256, 'authorized failure list changed')
    failures = [json.loads(line) for line in raw.splitlines()]
    require(len(failures) == 64 and all(f['case_id'] == 'S2.7.13' and f['tool_calls'] == 6
            and f['maximum_tool_calls'] == 4 and f['violations'] == ['tool_count_limit']
            and f['unchanged_native_trajectory'] is True for f in failures), 'invalid repair scope')
    ids = frozenset(f['row_id'] for f in failures)
    require(len(ids) == 64, 'duplicate authorized row')
    return ids


def _cursor(arguments, metadata):
    # The native NeighborRuntime binds cursors to graph, selection, transport,
    # and page ordinal. Full source replay independently checks this encoding.
    selection = {key: value for key, value in arguments.items() if key != 'cursor'}
    transport = dict(metadata['transport'], empty_first_page=False)
    identity = json.dumps([metadata['graph_version'], selection, transport],
                          sort_keys=True, separators=(',', ':'))
    return 's23_' + hashlib.sha256((identity + ':1').encode()).hexdigest()


def validate_repair_delta(old, new):
    """Reject every change beyond this exact authorized transport projection.

    Accepts either the frozen v1 source or its reasoning-only review as `old`.
    No runtime context is needed by assembly: even new opaque cursor values are
    bound here. Source truth is checked separately with the original validators.
    """
    require(old['row_id'] in authorized_row_ids(), 'row is not authorized for pagination repair')
    meta, messages = old['metadata'], old['messages']
    require(meta['catalog_case_id'] == 'S2.7.13' and meta['split'] == 'train'
            and meta['variant'] == 'empty_page'
            and wire(meta['transport']) == wire({'page_size': 1, 'disclose_total': True,
                                                'overlap': 0, 'empty_page_at': 1}), 'source transport changed')
    require(len(messages) == 16 and [m['role'] for m in messages[3:]] == ['assistant', 'tool'] * 6 + ['assistant'],
            'source is not the authorized six-call trace')
    require(json.loads(messages[1]['content'])['observations'] == [], 'source harness unexpectedly supplies evidence')
    pages = [messages[4 + 2 * i]['content'] for i in range(6)]
    require([p['result']['collection']['returned_count'] for p in pages] == [1, 0, 1, 1, 0, 1]
            and all(p['status'] == 'resolved' and p['result']['collection']['total_count'] == 2
                    and p['result']['collection']['complete'] is False for p in pages)
            and all(pages[i]['result']['neighbors'] == [] for i in (1, 4)), 'source page facts changed')
    require(all(messages[3 + 2 * i]['tool_call']['name'] == 'get_neighbors' for i in range(6)),
            'source has a non-neighbor call')
    expected = deepcopy(old)
    expected['metadata']['variant'] = 'paged'
    expected['metadata']['transport']['empty_page_at'] = None
    expected['messages'] = deepcopy(messages[:3])
    for start in (0, 3):
        first, last = start, start + 2
        first_call = messages[3 + 2 * first]['tool_call']
        token = _cursor(first_call['arguments'], expected['metadata'])
        for ordinal, original in enumerate((first, last)):
            assistant, tool = deepcopy(messages[3 + 2 * original:5 + 2 * original])
            assistant['tool_call']['arguments']['cursor'] = None if ordinal == 0 else token
            tool['content']['result']['collection']['next_cursor'] = token if ordinal == 0 else None
            expected['messages'].extend((assistant, tool))
    final = deepcopy(messages[-1])
    removed = {p['evidence_id'] for i in (1, 4) for channel in ('registry', 'graph')
               for p in pages[i]['provenance'][channel]}
    final['content']['provenance'] = {channel: [p for p in final['content']['provenance'][channel]
                                              if p['evidence_id'] not in removed]
                                      for channel in ('registry', 'graph')}
    expected['messages'].append(final)
    require(wire(without_thinking(expected)) == wire(without_thinking(new)),
            'repair exceeds the authorized empty-page, cursor, provenance and metadata delta')


def render_turn(plan, index):
    """Use the reviewed family reasoning, with explicit final count operands."""
    text = reasoning.render_turn(plan, index)
    if index == len(plan['turns']) - 1:
        shared = plan['turns'][index]['result']['shared_neighbors']
        count = len(shared)  # The family renderer independently checked all count fields.
        original = (f'The distinct shared set has {count} members, so shared_neighbor_count, '
                    f'returned_count and total_count are {count}.')
        operands = ' + '.join('1' for _ in shared) or '0'
        counted = (f'Count one per distinct member of {reasoning.items(shared)}: {operands} = {count}. '
                   f'Use {count} for shared_neighbor_count, returned_count and total_count.')
        require(text.count(original) == 1, 'final count sentence changed')
        text = text.replace(original, counted)
    return text


def repair_row(old, context, bundle, cache):
    """Generate four native pages, validate them independently, then render v3."""
    require(old['row_id'] in authorized_row_ids(), 'row is not authorized for pagination repair')
    execution = reasoning.execution
    execution._validate_source_row(old, context)
    task, observations = reasoning.literal_task(old)
    labels = execution._acquisition_labels(old)
    labels = [labels[i] for i in (0, 2, 3, 5)]
    transport = dict(execution._transport(old), empty_page_at=None)
    key = fingerprint([asdict(task), observations, labels, transport])
    if key not in cache:
        plan = execution.compile_plan(task, observations, labels, context, bundle, transport=transport)
        execution._bind_plan(plan, task, observations, labels, bundle, transport)
        cache[key] = plan, [render_turn(plan, i) for i in range(len(plan['turns']))]
    plan, texts = cache[key]
    revised = deepcopy(old)
    revised['metadata']['variant'] = 'paged'
    revised['metadata']['transport']['empty_page_at'] = None
    revised['messages'] = deepcopy(old['messages'][:3])
    for event, text in zip(plan['tool_events'], texts):
        revised['messages'].extend(({'role': 'assistant', 'thinking': text, 'tool_call': deepcopy(event['call'])},
            {'role': 'tool', 'name': event['call']['name'], 'content': deepcopy(event['response'])}))
    final = deepcopy(old['messages'][-1])
    final['thinking'] = texts[-1]
    final['content']['provenance'] = deepcopy(plan['terminal']['provenance'])
    revised['messages'].append(final)
    validate_repair_delta(old, revised)
    # `paged` is an existing valid S2.7.13 source variant. The original wording
    # binding still identifies the same fixed question; no guard is bypassed.
    execution._validate_source_row(revised, context)
    reasoning.validate_execution(plan, revised, context, bundle)
    return revised, plan
