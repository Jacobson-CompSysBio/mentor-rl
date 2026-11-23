"""Independent, lossless validation of controlled-English S2 reasoning.

The caller authenticates the original training row and its existing source
validation receipt.  This module independently reads the six original factual
payloads and checks the actual authored English.  It never calls the new
renderer, and does not treat a bag of identifiers or numbers as a fact proof.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from copy import deepcopy
from typing import Any


VERSION = "mentor-rl-s2-natural-language-validation-v2"
SLOTS = ("request", "identities", "evidence_inventory", "missing_work", "derivation", "decision")
_ORDINARY = ("Request: ", "Identity bindings: ", "Visible evidence: ", "Remaining work: ", "Derivation: ", "Decision: ")
_PREFIXES = {f"S2.{number}": _ORDINARY for number in range(1, 14)}
_PREFIXES.update({
    "S2.1": ("Requested edge operation: ", "Visible identity bindings: ", "Evidence available before acquisition: ",
             "Remaining requirement: ", "Source-supported edge reasoning: ", "Decision and reason: "),
    "S2.2": ("Request: ", "Identity bindings: ", "Visible evidence: ", "Remaining work: ",
             "Visible layer predicates and supporting-layer counts: ", "Decision and reason: "),
    "S2.4": ("Requested map and scope: ", "Identity bindings: ", "Visible evidence before acquisition: ",
             "Remaining work: ", "Visible members and computations: ", "Decision and reason: "),
    "S2.7": ("Request: ", "Identity bindings: ", "Evidence [IDs,scope,state,current_graph,used,facts]: ",
             "Remaining work: ", "Derivation: ", "Decision: "),
    "S2.8": ("Request and required statistic: ", "Literal identity bindings: ", "Visible evidence before acquisition: ",
             "Remaining requirements at this prefix: ", "Visible operands and computed values: ", "Decision and reason: "),
})
for _family in ("S2.11", "S2.12", "S2.13"):
    _PREFIXES[_family] = ("Request: ", "Identity bindings: ", "Visible evidence: ", "Remaining work: ",
                          "Evidence-based claim assessment: ", "Decision and reason: ")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError("S2_NATURAL_LANGUAGE_VALIDATION: " + message)


def _pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
    value = {}
    for key, item in items:
        _require(key not in value, "duplicate source JSON key")
        value[key] = item
    return value


def _nonfinite(value: str) -> None:
    raise ValueError("S2_NATURAL_LANGUAGE_VALIDATION: nonfinite source JSON value " + value)


def _encoded(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha(value: str | bytes) -> str:
    return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def parse_source_reasoning(family: str, text: str) -> dict[str, Any]:
    """Read exact historical six-slot syntax without importing any renderer."""
    _require(family in _PREFIXES, "unknown family")
    _require(isinstance(text, str), "source reasoning is not text")
    lines = text.split("\n")
    _require(len(lines) == len(SLOTS), "source must contain exactly six factual slots")
    decoder = json.JSONDecoder(object_pairs_hook=_pairs, parse_constant=_nonfinite)
    result = {}
    for slot, prefix, line in zip(SLOTS, _PREFIXES[family], lines):
        _require(line.startswith(prefix), "wrong source prefix: " + slot)
        payload, end = decoder.raw_decode(line[len(prefix):])
        _require(line[len(prefix) + end:] == ".", "extra source prose: " + slot)
        # Encoding rejects overflowed numeric values as well as explicit NaN.
        _encoded(payload)
        result[slot] = payload
    return result


def _fact_counts(value: Any) -> tuple[int, int]:
    if isinstance(value, dict):
        child = [_fact_counts(item) for item in value.values()]
    elif isinstance(value, list):
        child = [_fact_counts(item) for item in value]
    else:
        _require(value is None or type(value) in (str, int, float, bool), "unsupported fact type")
        if type(value) is float:
            _require(math.isfinite(value), "nonfinite fact")
        return 1, 0
    return sum(x for x, _ in child), 1 + sum(y for _, y in child)


class _Cursor:
    """Strict tokenizer for the authored text, with no ignored prose."""

    def __init__(self, text: str):
        _require(isinstance(text, str), "natural-language reasoning is not text")
        self.text = text
        self.position = 0

    def literal(self, value: str) -> None:
        _require(self.text.startswith(value, self.position),
                 f"unexpected English at character {self.position}: expected {value!r}")
        self.position += len(value)

    def quoted(self) -> str:
        _require(self.text.startswith('"', self.position), "an exact quoted identifier or literal is required")
        try:
            value, size = json.JSONDecoder().raw_decode(self.text[self.position:])
        except (ValueError, json.JSONDecodeError) as exc:
            raise ValueError("S2_NATURAL_LANGUAGE_VALIDATION: invalid quoted literal") from exc
        _require(type(value) is str, "quoted literal changed type")
        _require(self.text[self.position:self.position + size] == json.dumps(value, ensure_ascii=False),
                 "quoted literal is not the canonical spelling")
        self.position += size
        return value

    def number(self) -> int | float:
        match = re.match(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?", self.text[self.position:])
        _require(match is not None, "an exact numeric value is required")
        token = match.group(0)
        value = json.loads(token)
        _require(type(value) in (int, float) and (type(value) is int or math.isfinite(value)), "invalid numeric value")
        _require(token == repr(value), "numeric literal is not the exact canonical representation")
        self.position += len(token)
        return value

    def end(self) -> None:
        _require(self.position == len(self.text), f"unvalidated prose at character {self.position}")


def _primitive_list(value: Any) -> bool:
    return isinstance(value, list) and len(value) >= 2 and all(type(item) not in (list, dict) for item in value)


def _list_occurrences(value: Any, counts: Counter) -> None:
    if _primitive_list(value):
        counts[_encoded(value)] += 1
    if isinstance(value, dict):
        for child in value.values():
            _list_occurrences(child, counts)
    elif isinstance(value, list):
        for child in value:
            _list_occurrences(child, counts)


def _string_occurrences(value: Any, counts: Counter) -> None:
    if type(value) is str:
        counts[value] += 1
    elif isinstance(value, dict):
        for child in value.values():
            _string_occurrences(child, counts)
    elif isinstance(value, list):
        for child in value:
            _string_occurrences(child, counts)


def _ordered_identity(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _object_occurrences(value: Any, counts: Counter) -> None:
    if isinstance(value, dict):
        if len(value) >= 2:
            counts[_ordered_identity(value)] += 1
        children = value.values()
    elif isinstance(value, list):
        children = value
    else:
        return
    for child in children:
        _object_occurrences(child, counts)


def _alias_name(index: int) -> str:
    value = ""
    index += 1
    while index:
        index, digit = divmod(index - 1, 26)
        value = chr(65 + digit) + value
    return value


class _EnglishParser:
    """Source-guided recursive descent with actual values read from English.

    The source determines which scoped predicates and ordered record shapes are
    legal.  Scalar values and named-list definitions are parsed from the actual
    text; reconstruction is compared byte-canonically with the original facts.
    Only the declarative vocabulary is shared with the authoring code.
    """

    def __init__(self, family: str, source: dict[str, Any], text: str):
        from . import s2_natural_language_grammar_v2 as grammar
        self.grammar = grammar
        self.family = family
        self.source = source
        self.cursor = _Cursor(text)
        self.occurrences = Counter()
        _list_occurrences(source, self.occurrences)
        self.aliases: dict[bytes, tuple[str, list]] = {}
        self.string_counts = Counter()
        _string_occurrences(source, self.string_counts)
        self.scalar_aliases: dict[str, tuple[str, str]] = {}
        self.scalar_domain_counts = Counter()
        self.object_counts = Counter()
        _object_occurrences(source, self.object_counts)
        self.object_aliases = {}
        self.object_domain_counts = Counter()
        self.prefix_names = {}
        self.prefix_definitions = {slot: [] for slot in SLOTS}
        self.prefix_values = {}
        groups, first_slots = {}, {}
        if hasattr(grammar, "EVIDENCE_PREFIX_PATTERN"):
            for slot in SLOTS:
                local = Counter()
                _string_occurrences(source[slot], local)
                for value in local:
                    match = re.fullmatch(grammar.EVIDENCE_PREFIX_PATTERN, value)
                    if match and len(match.group(1)) >= grammar.EVIDENCE_PREFIX_MIN_LENGTH:
                        prefix = match.group(1)
                        groups.setdefault(prefix, set()).add(value)
                        first_slots.setdefault(prefix, slot)
            for prefix, members in groups.items():
                if len(members) >= 2:
                    name = _alias_name(len(self.prefix_names))
                    self.prefix_names[prefix] = name
                    self.prefix_definitions[first_slots[prefix]].append(prefix)

    def choice(self, choices: dict[Any, str]) -> Any:
        # The longest phrase avoids interpreting a complete clause's proper
        # prefix as a different operation. Following punctuation is still read
        # by the caller, so an unrecognized suffix cannot pass.
        for value, phrase in sorted(choices.items(), key=lambda item: len(item[1]), reverse=True):
            if self.cursor.text.startswith(phrase, self.cursor.position):
                self.cursor.literal(phrase)
                return deepcopy(value)
        _require(False, f"unknown controlled-English clause at character {self.cursor.position}")

    def field(self, key: str, expected: Any, path: tuple) -> Any:
        grammar = self.grammar
        if key == "operation" and type(expected) is str:
            if len(path) == 2 and path[0] == "evidence_inventory" and type(path[1]) is int:
                self.cursor.literal(grammar.EVIDENCE_OPERATION_PREFIX)
                return self.cursor.quoted()
            if "coverage" in path:
                self.cursor.literal(grammar.COVERAGE_OPERATION_PREFIX)
                return self.cursor.quoted()
            return self.choice(grammar.OPERATION_CLAUSES)
        if key == "kind" and path == ("decision",):
            return self.choice(grammar.DECISION_CLAUSES)
        if type(expected) is bool and key in grammar.BOOL_CLAUSES:
            positive, negative = grammar.BOOL_CLAUSES[key]
            return self.choice({True: positive, False: negative})
        enums = getattr(grammar, "ENUM_CLAUSES", {})
        if type(expected) is str and key in enums and expected in enums[key]:
            return self.choice(enums[key])
        if type(expected) is str and key in getattr(grammar, "RAW_DIRECT_SENTENCE_FIELDS", ()) and expected.endswith("."):
            actual = self.cursor.text[self.cursor.position:self.cursor.position + len(expected)]
            _require(len(actual) == len(expected), "truncated direct explanatory sentence")
            self.cursor.position += len(expected)
            return actual
        _require(key in grammar.FIELD_TEMPLATES, "no reviewed English predicate for " + key)
        prefix, suffix = grammar.FIELD_TEMPLATES[key]
        alias_prefixes = getattr(grammar, "ALIAS_FIELD_PREFIXES", {})
        alias_rule = alias_prefixes.get(key)
        if alias_rule is not None:
            domain, shorter = alias_rule
            alias_start = re.escape(shorter + domain) + r"[A-Z]+(?=$|[ (),.;\n])"
            if re.match(alias_start, self.cursor.text[self.cursor.position:]):
                prefix = shorter
        self.cursor.literal(prefix)
        value_start = self.cursor.position
        if type(expected) is str and key in getattr(grammar, "RAW_TEXT_FIELDS", ()):
            actual = self.cursor.text[self.cursor.position:self.cursor.position + len(expected)]
            _require(len(actual) == len(expected), "truncated explanatory prose")
            self.cursor.position += len(expected)
        else:
            actual = self.value(expected, path + (key,), key=key)
        if alias_rule is not None:
            domain, shorter = alias_rule
            wanted = shorter if self.cursor.text.startswith(domain, value_start) else grammar.FIELD_TEMPLATES[key][0]
            _require(prefix == wanted, "noncanonical alias-aware sentence prefix")
        self.cursor.literal(suffix)
        return actual

    def object(self, expected: dict, path: tuple, *, root: bool = False, unwrapped: bool = False) -> dict:
        if not expected:
            self.cursor.literal("no details")
            return {}
        if not root and not unwrapped:
            self.cursor.literal("(")
        result = {}
        for index, (key, child) in enumerate(expected.items()):
            if index:
                if root and getattr(self.grammar, "ROOT_SENTENCES", False):
                    self.cursor.literal(" " if self.cursor.text[self.cursor.position - 1:self.cursor.position] == "." else ". ")
                else:
                    self.cursor.literal("; ")
            result[key] = self.field(key, child, path)
        if not root and not unwrapped:
            self.cursor.literal(")")
        return result

    def sequence(self, expected: list, path: tuple, *, key: str | None = None) -> list:
        if not expected:
            self.cursor.literal("none")
            return []
        compact_identity = (self.family == "S2.7" and path == ("identities",) and
                            all(isinstance(item, dict) and tuple(item) == self.grammar.S27_COMPACT_IDENTITY_KEYS
                                and type(item["role"]) is int and item["state"] in self.grammar.S27_IDENTITY_STATES
                                for item in expected))
        if compact_identity:
            result = []
            for index, child in enumerate(expected):
                if index:
                    self.cursor.literal(". ")
                self.cursor.literal("Role ")
                role = self.cursor.number()
                self.cursor.literal(" ")
                state = self.choice(self.grammar.S27_IDENTITY_STATES)
                result.append({"role": role, "state": state})
            return result
        positional = self.family == "S2.7" and path == ("evidence_inventory",)
        numbered = (positional or all(isinstance(item, dict) for item in expected) and
                    (key in getattr(self.grammar, "NUMBERED_LIST_FIELDS", ()) or
                     len(path) == 1 and path[0] in getattr(self.grammar, "NUMBERED_ROOT_SLOTS", ())))
        if numbered:
            result = []
            for index, child in enumerate(expected):
                if index:
                    self.cursor.literal(" " if self.cursor.text[self.cursor.position - 1:self.cursor.position] == "." else ". ")
                if positional and isinstance(child, list) and self.compact_evidence_shape(child):
                    result.append(self.compact_evidence(child, path + (index,)))
                    continue
                self.cursor.literal(str(index + 1) + ") ")
                result.append(self.object(child, path + (index,), unwrapped=True)
                              if isinstance(child, dict) else self.positional_evidence(child, path + (index,)))
            return result
        identity = _encoded(expected)
        named = False
        if _primitive_list(expected) and self.occurrences[identity] > 1:
            # The grammar names only repeated lists whose literal spelling has
            # at least 32 characters. Compute the length independently instead
            # of importing any rendering helper.
            widths = []
            for item in expected:
                if item is None:
                    widths.append(len(self.grammar.DEFAULT_NULL))
                elif type(item) is bool:
                    widths.append(3 if item else 2)
                elif type(item) is str:
                    widths.append(len(json.dumps(item, ensure_ascii=False)))
                else:
                    widths.append(len(repr(item)))
            named = 2 + sum(widths) + 2 * (len(expected) - 1) >= 32
        if named:
            if identity in self.aliases:
                name, actual = self.aliases[identity]
                self.cursor.literal("list " + name)
                return deepcopy(actual)
            name = _alias_name(len(self.aliases))
            self.cursor.literal("list " + name + " ")
        self.cursor.literal("(")
        result = []
        for index, child in enumerate(expected):
            if index:
                self.cursor.literal(", ")
            result.append(self.value(child, path + (index,)))
        self.cursor.literal(")")
        if named:
            # Names are installed only after their full definitions have been
            # parsed. No undefined, cyclic, or forward reference can pass.
            self.aliases[identity] = (name, deepcopy(result))
        return result

    def compact_evidence_shape(self, value: list) -> bool:
        g = self.grammar
        if len(value) != 6:
            return False
        ids, scope, state, graph, used, facts = value
        return (isinstance(ids, list) and len(ids) == 1 and type(ids[0]) is str and
                isinstance(scope, dict) and tuple(scope) == g.S27_COMPACT_SCOPE_KEYS and
                type(scope["role"]) is int and scope["direction"] in g.VALUE_PHRASES["direction"] and
                isinstance(facts, dict) and tuple(facts) == g.S27_COMPACT_FACT_KEYS and
                type(facts["returned_count"]) is int and type(facts["next_page"]) is bool and
                state in g.VALUE_PHRASES["state"] and type(graph) in (bool, type(None)) and type(used) is bool)

    def compact_evidence(self, expected: list, path: tuple) -> list:
        g = self.grammar
        identifier = expected[0][0]
        # A named observation has a definite article; a literal ID has the
        # explicit noun. The actual scalar parser still reads its definition.
        match = re.fullmatch(g.EVIDENCE_PREFIX_PATTERN, identifier)
        prefix_named = bool(match and match.group(1) in self.prefix_names)
        scalar_named = (len(identifier) >= g.SCALAR_ALIAS_MIN_LENGTH and self.string_counts[identifier] > 1
                        and any(label == "observation" and re.fullmatch(pattern, identifier)
                                for label, pattern in g.SCALAR_ALIAS_PATTERNS))
        self.cursor.literal("The " if prefix_named or scalar_named else "Observation ")
        actual_id = self.value(identifier, path + (0, 0))
        p = g.S27_COMPACT_PARTS
        self.cursor.literal(p[0])
        role = self.cursor.number()
        self.cursor.literal(p[1])
        direction = self.value(expected[1]["direction"], path + (1, "direction"), key="direction")
        self.cursor.literal(p[2])
        state = self.value(expected[2], path + (2,), key="state")
        self.cursor.literal(p[3])
        graph = self.choice(g.S27_COMPACT_GRAPH)
        self.cursor.literal(p[4])
        used = self.choice(g.S27_COMPACT_USED)
        self.cursor.literal(p[5])
        count = self.cursor.number()
        self.cursor.literal(p[6])
        self.cursor.literal("item" if count == 1 else "items")
        self.cursor.literal(p[7])
        cursor = self.choice(g.S27_COMPACT_CURSOR)
        return [[actual_id], {"role": role, "direction": direction}, state, graph, used,
                {"returned_count": count, "next_page": cursor}]

    def positional_evidence(self, expected: list, path: tuple) -> list:
        grammar = self.grammar
        _require(len(expected) == 6 and isinstance(expected[0], list) and isinstance(expected[1], dict)
                 and type(expected[2]) is str and type(expected[3]) in (bool, type(None))
                 and type(expected[4]) is bool and isinstance(expected[5], dict),
                 "unrecognized positional evidence shape")
        p = grammar.S27_EVIDENCE_PARTS
        self.cursor.literal(p[0])
        ids = self.value(expected[0], path + (0,), key="evidence_ids")
        self.cursor.literal(p[1])
        scope = self.value(expected[1], path + (1,))
        self.cursor.literal(p[2])
        state = self.value(expected[2], path + (2,), key="state")
        self.cursor.literal(p[3])
        graph = self.choice(grammar.S27_GRAPH)
        self.cursor.literal(p[4])
        used = self.choice(grammar.S27_USED)
        self.cursor.literal(p[5])
        facts = self.value(expected[5], path + (5,))
        self.cursor.literal(p[6])
        return [ids, scope, state, graph, used, facts]

    def value(self, expected: Any, path: tuple, *, key: str | None = None, root: bool = False) -> Any:
        if (self.family == "S2.7" and len(path) == 2 and path[0] == "evidence_inventory"
                and type(path[1]) is int and isinstance(expected, list)):
            return self.positional_evidence(expected, path)
        if isinstance(expected, dict):
            identity = _ordered_identity(expected)
            if not root and identity in self.object_aliases:
                marker, actual = self.object_aliases[identity]
                self.cursor.literal(marker)
                return deepcopy(actual)
            domains = getattr(self.grammar, "OBJECT_ALIAS_KEYS", {})
            if not root and len(expected) >= 2 and key in domains and self.object_counts[identity] > 1:
                domain = domains[key]
                marker = domain + " " + _alias_name(self.object_domain_counts[domain])
                self.object_domain_counts[domain] += 1
                self.cursor.literal(marker + " ")
                actual = self.object(expected, path)
                self.object_aliases[identity] = (marker, deepcopy(actual))
                return actual
            return self.object(expected, path, root=root)
        if isinstance(expected, list):
            return self.sequence(expected, path, key=key)
        if expected is None:
            self.cursor.literal(self.grammar.NULL_PHRASES.get(key, self.grammar.DEFAULT_NULL))
            return None
        if type(expected) is bool:
            return self.choice({True: "yes", False: "no"})
        if type(expected) in (int, float):
            return self.cursor.number()
        if type(expected) is str:
            phrases = getattr(self.grammar, "VALUE_PHRASES", {})
            if key in phrases and expected in phrases[key]:
                return self.choice(phrases[key])
            if hasattr(self.grammar, "EVIDENCE_PREFIX_PATTERN"):
                match = re.fullmatch(self.grammar.EVIDENCE_PREFIX_PATTERN, expected)
                if match and match.group(1) in self.prefix_names:
                    prefix = match.group(1)
                    _require(prefix in self.prefix_values, "observation prefix used before its actual definition")
                    self.cursor.literal("observation " + self.prefix_names[prefix])
                    suffix = re.match(r"[0-9]+", self.cursor.text[self.cursor.position:])
                    _require(suffix is not None, "observation reference lacks its exact literal suffix")
                    self.cursor.position += len(suffix.group(0))
                    return self.prefix_values[prefix] + suffix.group(0)
            domain = None
            if len(expected) >= getattr(self.grammar, "SCALAR_ALIAS_MIN_LENGTH", 16) and self.string_counts[expected] > 1:
                for label, pattern in getattr(self.grammar, "SCALAR_ALIAS_PATTERNS", ()):
                    if re.fullmatch(pattern, expected):
                        domain = label
                        break
            if domain is None:
                return self.cursor.quoted()
            if expected in self.scalar_aliases:
                marker, actual = self.scalar_aliases[expected]
                self.cursor.literal(marker)
                return actual
            name = _alias_name(self.scalar_domain_counts[domain])
            self.scalar_domain_counts[domain] += 1
            marker = domain + " " + name
            self.cursor.literal(marker + " (")
            actual = self.cursor.quoted()
            self.cursor.literal(")")
            self.scalar_aliases[expected] = (marker, actual)
            return actual
        _require(False, "unsupported source fact type")

    def parse(self) -> dict[str, Any]:
        result = {}
        for index, slot in enumerate(SLOTS):
            if index:
                self.cursor.literal("\n")
            self.cursor.literal(self.grammar.SLOT_INTROS[slot])
            for prefix in self.prefix_definitions[slot]:
                a, b, c = self.grammar.EVIDENCE_PREFIX_LEGEND
                self.cursor.literal(a + self.prefix_names[prefix] + b)
                actual_prefix = self.cursor.quoted()
                _require(actual_prefix == prefix, "observation prefix declaration differs from its exact canonical boundary")
                self.cursor.literal(c)
                self.prefix_values[prefix] = actual_prefix
            result[slot] = self.value(self.source[slot], (slot,), root=True)
            if not (getattr(self.grammar, "ROOT_SENTENCES", False)
                    and self.cursor.text[self.cursor.position - 1:self.cursor.position] == "."):
                self.cursor.literal(".")
        self.cursor.end()
        return result


def parse_natural_language(family: str, old_text: str, new_text: str) -> dict[str, Any]:
    """Decode actual English, rejecting any departure from authenticated facts."""
    source = parse_source_reasoning(family, old_text)
    actual = _EnglishParser(family, source, new_text).parse()
    _require(_encoded(source) == _encoded(actual), "actual English changes a fact, type, scope, member, label, or order")
    return actual


def source_prefixes(family: str) -> tuple[str, ...]:
    """Return the independently checked historical slot prefixes for identity."""
    _require(family in _PREFIXES, "unknown family")
    return _PREFIXES[family]


def validate_natural_language(family: str, old_text: str, new_text: str) -> dict[str, Any]:
    """Prove exact typed facts and complete grammar for one authored prefix."""
    source = parse_source_reasoning(family, old_text)
    actual = parse_natural_language(family, old_text, new_text)
    source_bytes, actual_bytes = _encoded(source), _encoded(actual)
    scalar_facts, containers = _fact_counts(source)
    return {
        "schema_version": VERSION,
        "family": family,
        "source_text_sha256": _sha(old_text),
        "natural_language_text_sha256": _sha(new_text),
        "source_payload_sha256": _sha(source_bytes),
        "parsed_payload_sha256": _sha(actual_bytes),
        "slots": len(SLOTS),
        "scalar_facts": scalar_facts,
        "containers": containers,
        "exact_fact_preservation": True,
        "strict_grammar_passed": True,
    }
