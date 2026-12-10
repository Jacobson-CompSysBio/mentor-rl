"""Two checks every S2 v4 reasoning block must pass: no leaks and no boilerplate.

Leaks (AGENTS.md: reasoning must not use unseen information). A block may name
an identifier (gene, evidence or layer ID), an upper-case code, or a field of
the final answer only once the row has shown it: in the harness, the request,
or an earlier turn or tool result. The system prompt and tool schema are shared
vocabulary and do not count as seen. The one exception is the final block's
issue code, which that block derives from its own check.

Boilerplate (AGENTS.md: no unnecessary or boilerplate wording). A sentence
that names no row-specific value (no ID, number, list or assignment once
identifiers and numbers are masked) reads the same in every row. A type's
constant share is the fraction of its reasoning characters in such sentences.
Sentences that are constant only because the data is constant within a type
(a fixed claim's verdict, an error code a tool returned) can be exempted by
the caller.
"""
import json
import re

from .s2_wording_v4 import masked

IDENTIFIERS = re.compile(
    r'\bENSG\d{11}\b|\bev_[0-9A-Za-z_]+|\b[A-Za-z][\w+-]*:[\w+:.-]*\w|\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b')
FIELD_NAMES = re.compile(r'\b[a-z]+(?:_[a-z]+)+\b')
CODE = re.compile(r'[A-Z][A-Z0-9_]+')
SENTENCE_BREAK = re.compile(r'(?<=[.;])\s+(?=[A-Z\[])')   # a colon introduces its list, so it does not end a sentence
# A layer ID, a list, an assignment, or a computed answer field stated in prose ("single_component is false",
# "a layer_gene_count of 3"): each is a row's own value, even where it repeats across a type.
# Gene symbols (CNOT1, HER2, ZNF503-AS1: uppercase with a digit, no underscore) are row values too.
ROW_VALUE = re.compile(r'[A-Za-z]+:[\w:+.-]+|\[|=|\b[a-z]+(?:_[a-z]+)+ (?:is|of) (?:true|false|null|-?\d)'
                       r'|\b[A-Z][A-Z0-9]*\d[A-Z0-9]*(?:-[A-Z0-9]+)?\b')


def _text(value):
    return value if isinstance(value, str) else json.dumps(value)


def _keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _keys(item)


def unseen_values(row):
    """Every value a reasoning block names before the row has shown it, as (block, value, kind)."""
    answer = row['messages'][-1].get('content') or {}
    result = answer.get('result') if isinstance(answer.get('result'), dict) else {}
    answer_fields = set(_keys(result)) | {'error_code', 'failed_tool'}
    issue = result.get('issue_code')
    seen = ' '.join(_text(m.get('content', '')) for m in row['messages'][1:3])
    blocks = [m for m in row['messages'][3:] if m['role'] == 'assistant']
    found, index = [], 0
    for message in row['messages'][3:]:
        if message['role'] != 'assistant':
            seen += ' ' + _text(message.get('content', ''))
            continue
        final = index == len(blocks) - 1
        thinking = message.get('thinking', '')
        for value in sorted({v for v in IDENTIFIERS.findall(thinking) if v not in seen}):
            if not (final and value == issue):
                found.append((index, value, 'code' if CODE.fullmatch(value) else 'identifier'))
        if not final:
            found += [(index, name, 'answer field') for name in sorted(set(FIELD_NAMES.findall(thinking)))
                      if name in answer_fields and name not in seen]
        seen += ' ' + thinking + ' ' + _text(message.get('tool_call', '')) + ' ' + _text(message.get('content', ''))
        index += 1
    return found


def sentences(text):
    return [s.strip() for s in SENTENCE_BREAK.split(text) if s.strip()]


def is_constant(sentence):
    """True if the sentence names nothing specific to its row."""
    return masked(sentence) == sentence and not ROW_VALUE.search(sentence)


def constant_characters(row, exempt=()):
    """(characters in constant sentences, all reasoning characters) for one row."""
    constant = total = 0
    for message in row['messages'][3:]:
        if message['role'] == 'assistant':
            for sentence in sentences(message.get('thinking', '')):
                total += len(sentence)
                if is_constant(sentence) and sentence not in exempt:
                    constant += len(sentence)
    return constant, total
