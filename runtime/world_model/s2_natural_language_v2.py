"""Deterministic, fact-preserving English for the editable S2 v2 reasoning.

Only authenticated six-slot source reasoning is accepted. No inference is added:
operation sentences and scoped predicates express the source facts; repeated
ordered literal lists have definitions before references within the same turn.
"""
from __future__ import annotations

from collections import Counter
import json
import math
import re
from typing import Any

from .s2_natural_language_grammar_v2 import (
    BOOL_CLAUSES, DECISION_CLAUSES, DEFAULT_NULL, FIELD_TEMPLATES, EVIDENCE_OPERATION_PREFIX,
    NULL_PHRASES, OPERATION_CLAUSES, REASONING_RENDER_CONTRACT,
    S27_EVIDENCE_PARTS, S27_GRAPH, S27_USED, SLOT_INTROS, SLOTS,
    RAW_TEXT_FIELDS, SCALAR_ALIAS_PATTERNS, NUMBERED_LIST_FIELDS,
    NUMBERED_ROOT_SLOTS, ENUM_CLAUSES,
    VALUE_PHRASES, EVIDENCE_PREFIX_PATTERN, EVIDENCE_PREFIX_MIN_LENGTH,
    EVIDENCE_PREFIX_LEGEND,
    SCALAR_ALIAS_MIN_LENGTH, S27_IDENTITY_STATES, S27_COMPACT_IDENTITY_KEYS,
    S27_COMPACT_SCOPE_KEYS, S27_COMPACT_FACT_KEYS, S27_COMPACT_GRAPH,
    S27_COMPACT_USED, S27_COMPACT_CURSOR, S27_COMPACT_PARTS,
    OBJECT_ALIAS_KEYS, RAW_DIRECT_SENTENCE_FIELDS, COVERAGE_OPERATION_PREFIX,
    ALIAS_FIELD_PREFIXES,
)

_BASE = ('Request: ', 'Identity bindings: ', 'Visible evidence: ', 'Remaining work: ', 'Derivation: ', 'Decision: ')
SOURCE_PREFIXES = {f'S2.{n}': _BASE for n in range(1, 14)}
SOURCE_PREFIXES.update({
 'S2.1': ('Requested edge operation: ', 'Visible identity bindings: ', 'Evidence available before acquisition: ', 'Remaining requirement: ', 'Source-supported edge reasoning: ', 'Decision and reason: '),
 'S2.2': _BASE[:4] + ('Visible layer predicates and supporting-layer counts: ', 'Decision and reason: '),
 'S2.4': ('Requested map and scope: ', 'Identity bindings: ', 'Visible evidence before acquisition: ', 'Remaining work: ', 'Visible members and computations: ', 'Decision and reason: '),
 'S2.7': ('Request: ', 'Identity bindings: ', 'Evidence [IDs,scope,state,current_graph,used,facts]: ', 'Remaining work: ', 'Derivation: ', 'Decision: '),
 'S2.8': ('Request and required statistic: ', 'Literal identity bindings: ', 'Visible evidence before acquisition: ', 'Remaining requirements at this prefix: ', 'Visible operands and computed values: ', 'Decision and reason: '),
 **{f'S2.{n}': _BASE[:4] + ('Evidence-based claim assessment: ', 'Decision and reason: ') for n in (11, 12, 13)},
})


class NaturalLanguageRenderError(ValueError):
    """The authenticated source has an unsupported or malformed fact shape."""


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise NaturalLanguageRenderError(f'duplicate source key: {key}')
        result[key] = value
    return result


def parse_reasoning(family: str, text: str) -> dict[str, Any]:
    """Parse the unchanged legacy six-slot JSON clauses, without accepting prose."""
    if family not in SOURCE_PREFIXES:
        raise NaturalLanguageRenderError(f'unknown family: {family}')
    lines = text.split('\n')
    if len(lines) != 6:
        raise NaturalLanguageRenderError('source reasoning must have exactly six slots')
    result = {}
    for slot, prefix, line in zip(SLOTS, SOURCE_PREFIXES[family], lines):
        if not line.startswith(prefix) or not line.endswith('.'):
            raise NaturalLanguageRenderError(f'wrong source prefix or ending for {slot}')
        try:
            result[slot] = json.loads(line[len(prefix):-1], object_pairs_hook=_pairs,
                                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
        except (ValueError, TypeError) as exc:
            raise NaturalLanguageRenderError(f'invalid source JSON in {slot}: {exc}') from exc
    return result


def quote_literal(value: str) -> str:
    """Quote a single literal; never serialize a source object or list as JSON."""
    escapes = {'"': '\\"', '\\': '\\\\', '\n': '\\n', '\r': '\\r', '\t': '\\t', '\b': '\\b', '\f': '\\f'}
    return '"' + ''.join(escapes.get(c, '\\u%04x' % ord(c) if ord(c) < 32 else c) for c in value) + '"'


def _list_key(value):
    if isinstance(value, list) and len(value) >= 2 and all(type(x) in (str, int, float, bool, type(None)) for x in value):
        return tuple(_typed_key(x) for x in value)
    return None


def _walk_lists(value, counts):
    if isinstance(value, dict):
        for item in value.values():
            _walk_lists(item, counts)
    elif isinstance(value, list):
        key = _list_key(value)
        if key is not None:
            counts[key] += 1
        for item in value:
            _walk_lists(item, counts)


def _walk_strings(value, counts):
    if isinstance(value, dict):
        for item in value.values():
            _walk_strings(item, counts)
    elif isinstance(value, list):
        for item in value:
            _walk_strings(item, counts)
    elif type(value) is str:
        counts[value] += 1


def _typed_key(value):
    if isinstance(value, dict):
        return ('dict', tuple((key, _typed_key(item)) for key, item in value.items()))
    if isinstance(value, list):
        return ('list', tuple(_typed_key(item) for item in value))
    if type(value) is float:
        return ('float', repr(value))
    return (type(value).__name__, value)


def _walk_objects(value, counts):
    if isinstance(value, dict):
        if len(value) >= 2:
            counts[_typed_key(value)] += 1
        for item in value.values():
            _walk_objects(item, counts)
    elif isinstance(value, list):
        for item in value:
            _walk_objects(item, counts)


def _sentences(parts):
    text = ''
    for part in parts:
        if text:
            text += ' ' if text.endswith('.') else '. '
        text += part
    return text


def _alias_name(index: int) -> str:
    result = ''
    index += 1
    while index:
        index, remainder = divmod(index - 1, 26)
        result = chr(65 + remainder) + result
    return result


class _Renderer:
    def __init__(self, family, slots):
        self.family = family
        self.counts = Counter()
        _walk_lists(slots, self.counts)
        self.aliases = {}
        self.string_counts = Counter()
        _walk_strings(slots, self.string_counts)
        self.string_aliases = {}
        self.string_alias_counts = Counter()
        self.object_counts = Counter()
        _walk_objects(slots, self.object_counts)
        self.object_aliases = {}
        self.object_alias_counts = Counter()
        prefix_members = {}
        prefix_first_slot = {}
        for slot, payload in slots.items():
            local_strings = Counter()
            _walk_strings(payload, local_strings)
            for text in local_strings:
                match = re.fullmatch(EVIDENCE_PREFIX_PATTERN, text)
                if match and len(match.group(1)) >= EVIDENCE_PREFIX_MIN_LENGTH:
                    prefix = match.group(1)
                    prefix_members.setdefault(prefix, set()).add(text)
                    prefix_first_slot.setdefault(prefix, slot)
        self.evidence_prefixes = {}
        self.prefix_legends = {slot: [] for slot in SLOTS}
        for prefix, members in prefix_members.items():
            if len(members) < 2:
                continue
            name = _alias_name(len(self.evidence_prefixes))
            self.evidence_prefixes[prefix] = name
            a, b, c = EVIDENCE_PREFIX_LEGEND
            self.prefix_legends[prefix_first_slot[prefix]].append(a + name + b + quote_literal(prefix) + c)

    def scalar(self, value, key=''):
        if value is None:
            return NULL_PHRASES.get(key, DEFAULT_NULL)
        if type(value) is bool:
            return 'yes' if value else 'no'
        if type(value) is str:
            if key in RAW_TEXT_FIELDS:
                return value
            if key in VALUE_PHRASES and value in VALUE_PHRASES[key]:
                return VALUE_PHRASES[key][value]
            match = re.fullmatch(EVIDENCE_PREFIX_PATTERN, value)
            if match and match.group(1) in self.evidence_prefixes:
                return 'observation ' + self.evidence_prefixes[match.group(1)] + match.group(2)
            if len(value) >= SCALAR_ALIAS_MIN_LENGTH and self.string_counts[value] > 1:
                domain = next((kind for kind, pattern in SCALAR_ALIAS_PATTERNS if re.fullmatch(pattern, value)), None)
                if domain is not None:
                    if value in self.string_aliases:
                        return self.string_aliases[value]
                    name = domain + ' ' + _alias_name(self.string_alias_counts[domain])
                    self.string_alias_counts[domain] += 1
                    self.string_aliases[value] = name
                    return name + ' (' + quote_literal(value) + ')'
            return quote_literal(value)
        if type(value) in (int, float):
            if type(value) is float and not math.isfinite(value):
                raise NaturalLanguageRenderError('non-finite source number')
            return repr(value)
        raise NaturalLanguageRenderError(f'unsupported scalar type: {type(value).__name__}')

    def value(self, value, key='', path=()):
        if isinstance(value, dict):
            identity = _typed_key(value)
            if identity in self.object_aliases:
                return self.object_aliases[identity]
            if len(value) >= 2 and key in OBJECT_ALIAS_KEYS and self.object_counts[identity] > 1:
                domain = OBJECT_ALIAS_KEYS[key]
                name = domain + ' ' + _alias_name(self.object_alias_counts[domain])
                self.object_alias_counts[domain] += 1
                # Store before traversing children: references are allowed only
                # after this complete value returns, and source trees are acyclic.
                self.object_aliases[identity] = name
                return name + ' (' + self.object(value, path=path) + ')'
            return '(' + self.object(value, path=path) + ')' if value else 'no details'
        if isinstance(value, list):
            if not value:
                return 'none'
            alias_key = _list_key(value)
            if alias_key is not None and self.counts[alias_key] > 1:
                literal = '(' + ', '.join(quote_literal(x) if type(x) is str else self.scalar(x) for x in value) + ')'
                # Short lists are clearer inline; long repetitions get names.
                if len(literal) >= 32:
                    if alias_key in self.aliases:
                        return 'list ' + self.aliases[alias_key]
                    name = _alias_name(len(self.aliases))
                    self.aliases[alias_key] = name
                    return 'list ' + name + ' (' + ', '.join(self.scalar(x) for x in value) + ')'
            if all(isinstance(x, dict) for x in value) and (key in NUMBERED_LIST_FIELDS or (len(path) == 1 and path[0] in NUMBERED_ROOT_SLOTS)):
                return _sentences([f'{i + 1}) ' + self.object(x, path=path + (i,)) for i, x in enumerate(value)])
            return '(' + ', '.join(self.value(x, path=path + (i,)) for i, x in enumerate(value)) + ')'
        return self.scalar(value, key)

    def object(self, obj, path=()):
        clauses = []
        for key, value in obj.items():
            if key not in FIELD_TEMPLATES:
                raise NaturalLanguageRenderError(f'unrecognized source field: {key}')
            if key == 'operation':
                if value not in OPERATION_CLAUSES:
                    raise NaturalLanguageRenderError(f'unrecognized operation: {value}')
                if len(path) == 2 and path[0] == 'evidence_inventory' and type(path[1]) is int:
                    clauses.append(EVIDENCE_OPERATION_PREFIX + quote_literal(value))
                elif 'coverage' in path:
                    clauses.append(COVERAGE_OPERATION_PREFIX + quote_literal(value))
                else:
                    clauses.append(OPERATION_CLAUSES[value])
            elif key == 'kind' and path == ('decision',):
                if value not in DECISION_CLAUSES:
                    raise NaturalLanguageRenderError(f'unrecognized decision: {value}')
                clauses.append(DECISION_CLAUSES[value])
            elif key in BOOL_CLAUSES and type(value) is bool:
                clauses.append(BOOL_CLAUSES[key][0 if value else 1])
            elif key in ENUM_CLAUSES and type(value) is str and value in ENUM_CLAUSES[key]:
                clauses.append(ENUM_CLAUSES[key][value])
            elif key in RAW_DIRECT_SENTENCE_FIELDS and type(value) is str and value.endswith('.'):
                clauses.append(value)
            else:
                prefix, suffix = FIELD_TEMPLATES[key]
                rendered = self.value(value, key=key, path=path + (key,))
                if key in ALIAS_FIELD_PREFIXES:
                    domain, shorter_prefix = ALIAS_FIELD_PREFIXES[key]
                    if rendered.startswith(domain):
                        prefix = shorter_prefix
                clauses.append(prefix + rendered + suffix)
        return (_sentences(clauses) if len(path) == 1 else '; '.join(clauses)) if clauses else 'no details'

    def evidence27(self, rows):
        if not isinstance(rows, list):
            raise NaturalLanguageRenderError('S2.7 evidence must be a list')
        clauses = []
        for index, row in enumerate(rows):
            if isinstance(row, dict):
                clauses.append(f'{index + 1}) ' + self.object(row, path=('evidence_inventory', index)))
                continue
            if not isinstance(row, list) or len(row) != 6:
                raise NaturalLanguageRenderError('S2.7 evidence must retain all six columns')
            ids, scope, state, current, used, facts = row
            if type(current) not in (bool, type(None)) or type(used) is not bool:
                raise NaturalLanguageRenderError('invalid S2.7 graph/applicability fact')
            compact = (isinstance(ids, list) and len(ids) == 1 and type(ids[0]) is str
                       and isinstance(scope, dict) and tuple(scope) == S27_COMPACT_SCOPE_KEYS
                       and type(scope['role']) is int and scope['direction'] in VALUE_PHRASES['direction']
                       and isinstance(facts, dict) and tuple(facts) == S27_COMPACT_FACT_KEYS
                       and type(facts['returned_count']) is int and type(facts['next_page']) is bool
                       and state in VALUE_PHRASES['state'])
            if compact:
                identifier = self.scalar(ids[0])
                lead = ('The ' if identifier.startswith('observation ') else 'Observation ') + identifier
                p = S27_COMPACT_PARTS
                count = facts['returned_count']
                text = (lead + p[0] + repr(scope['role']) + p[1] + self.scalar(scope['direction'], 'direction')
                        + p[2] + self.scalar(state, 'state') + p[3] + S27_COMPACT_GRAPH[current]
                        + p[4] + S27_COMPACT_USED[used] + p[5] + repr(count)
                        + p[6] + ('item' if count == 1 else 'items') + p[7] + S27_COMPACT_CURSOR[facts['next_page']])
                clauses.append(text)
                continue
            p = S27_EVIDENCE_PARTS
            text = (p[0] + self.value(ids) + p[1] + self.value(scope, path=('evidence_inventory', index, 1)) + p[2] + self.scalar(state, 'state')
                    + p[3] + S27_GRAPH[current] + p[4] + S27_USED[used] + p[5] + self.value(facts, path=('evidence_inventory', index, 5)) + p[6])
            clauses.append(f'{index + 1}) ' + text)
        return _sentences(clauses) if clauses else 'none'

    def render(self, slots):
        result = {}
        for slot in SLOTS:
            value = slots[slot]
            compact_identity = (self.family == 'S2.7' and slot == 'identities' and isinstance(value, list)
                                and all(isinstance(item, dict) and tuple(item) == S27_COMPACT_IDENTITY_KEYS
                                        and type(item['role']) is int and item['state'] in S27_IDENTITY_STATES
                                        for item in value))
            if compact_identity:
                body = _sentences(['Role ' + repr(item['role']) + ' ' + S27_IDENTITY_STATES[item['state']] for item in value]) if value else 'none'
            elif slot == 'evidence_inventory' and self.family == 'S2.7':
                body = self.evidence27(value)
            elif isinstance(value, dict):
                body = self.object(value, path=(slot,))
            else:
                body = self.value(value, path=(slot,))
            result[slot] = SLOT_INTROS[slot] + ''.join(self.prefix_legends[slot]) + body + ('' if body.endswith('.') else '.')
        return result


def render_slots(family: str, slots_jsonpayloads: dict[str, Any]) -> dict[str, str]:
    """Render exactly six authenticated payloads, preserving every typed fact."""
    if family not in SOURCE_PREFIXES:
        raise NaturalLanguageRenderError(f'unknown family: {family}')
    if tuple(slots_jsonpayloads) != SLOTS:
        raise NaturalLanguageRenderError('expected six source slots in their original order')
    return _Renderer(family, slots_jsonpayloads).render(slots_jsonpayloads)


def render_reasoning(family: str, text: str) -> str:
    return '\n'.join(render_slots(family, parse_reasoning(family, text)).values())
