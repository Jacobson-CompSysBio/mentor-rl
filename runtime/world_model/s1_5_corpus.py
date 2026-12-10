"""Build the S1.5 context-ID parsing corpus.

S1.5 teaches the context-lattice ID grammar closed book, the way S1.6 teaches
native layer tags:

    brain:<anatomy>:<cell_type>[:<subtype>]:v<N>

A context ID names one context-specific multiplex of the lattice. Its anatomy
and cell type are ontology-term slugs; `all` widens a field to every network,
bulk tissue included, and the cell type `bulk` selects bulk-tissue networks.
Leaf contexts that share both terms with another network add the native
subtype as a fifth field.

The sampling population is every canonical context ID and alias in the source
index's lattice catalog. A context belongs to the earliest split whose lattice
view contains it, and its aliases follow it. A validation or test ID therefore
names a context built only from held-out networks; no training multiplex has
it. Wrong-input rows use the same split's layer tags (the lattice network
split) and module IDs (the S1.6 module split).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
import re
import tempfile
from typing import Any

from . import s1_6_corpus as s1_6
from .contract import (
    CONTRACT_PATH,
    REPOSITORY_ROOT,
    load_contract,
    system_prompt_sha256,
    tool_definitions,
)
from .s1_overlay import apply_s1_overlay, overlay_pin
from .source_index import SOURCE_INDEX_V2_SCHEMA_VERSION, check_source_index
from .sources import file_sha256

CorpusBuildError = s1_6.CorpusBuildError

CORPUS_SCHEMA_VERSION = "mentor-rl-world-model-s1-5-corpus-v1"
MANIFEST_SCHEMA_VERSION = "mentor-rl-world-model-s1-5-manifest-v1"
QUESTION_FAMILY = "context_id_parsing"
SPLITS = ("train", "validation", "test")

FORM_BY_BUCKET = {
    "direct_parse": 1,
    "one_field": 2,
    "subtype_direct": 3,
    "list_filter": 4,
    "wrong_input_type": 5,
    "malformed_id": 6,
}
SEMANTIC_BUCKET_BY_FORM = {
    1: "direct_parse",
    2: "one_field",
    3: "direct_parse",
    4: "list_filter",
    5: "wrong_input_type",
    6: "malformed_id",
}
RESULT_FIELDS = ("context_id", "organ", "anatomy", "cell_type", "subtype", "version")
ONE_FIELD_NAMES = ("organ", "anatomy", "cell_type", "subtype", "version")
FILTER_FIELDS = ("anatomy", "cell_type")
FILTER_MATCH_COUNTS = (0, 1, 2)
WRONG_INPUT_TYPES = ("layer_tag", "module_id")
MALFORMED_SUBTYPES = (
    "unrecognized_prefix",
    "wrong_arity",
    "empty_field",
    "missing_version",
    "bad_version",
    "mixed_separator",
)
COUNT_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven"}
ORDINALS = {2: "second", 3: "third", 4: "fourth"}

DIRECT_REQUEST_VARIANTS = tuple(
    f"{verb} {scope}"
    for verb in ("parse", "read", "decode", "interpret", "extract", "return")
    for scope in (
        "all six fields for context {context_id}",
        "the complete parse of context ID {context_id}",
        "every field of context ID {context_id}",
        "the full parsed record for context {context_id}",
    )
)

# Each split has its own wrappers, so no prompt is shared across splits.
# Form-specific text stays in the request, so every wrapper fits every form.
CONTEXT_PROMPTS = {
    "train": {
        "direct": (
            "Parse this context request: {request}.",
            "Return the fields for this context request: {request}.",
            "Read the supplied context data: {request}.",
            "Answer this context-ID request: {request}.",
        ),
        "step": (
            "Before the next step, parse this context request: {request}.",
            "The next step needs these context fields: {request}.",
            "Prepare this context data for the next step: {request}.",
            "Check this context request before work continues: {request}.",
        ),
    },
    "validation": {
        "direct": (
            "Give the result for this context request: {request}.",
            "Find the fields in this context request: {request}.",
            "Supply the answer for this context ID: {request}.",
            "Read and answer this context request: {request}.",
        ),
        "step": (
            "Parse this context request before analysis continues: {request}.",
            "This context result is needed for the next action: {request}.",
            "Before work continues, read this context request: {request}.",
            "Prepare these context fields for later use: {request}.",
        ),
    },
    "test": {
        "direct": (
            "What is the answer for this context request: {request}?",
            "Give the parsed result for this context ID: {request}.",
            "Answer the following context request: {request}.",
            "Identify the fields in this context request: {request}.",
        ),
        "step": (
            "The workflow first needs this context request parsed: {request}.",
            "Answer this context request for the next action: {request}.",
            "Before the workflow advances, parse this request: {request}.",
            "Check these context fields for later use: {request}.",
        ),
    },
}


@dataclass(frozen=True, slots=True)
class ContextFact:
    """One context ID (canonical or alias) and its parsed fields."""

    context_id: str
    anatomy: str
    cell_type: str
    subtype: str | None
    version: str
    canonical_id: str

    @property
    def split_unit(self) -> str:
        return "context:" + self.canonical_id

    @property
    def is_alias(self) -> bool:
        return self.context_id != self.canonical_id

    @property
    def result(self) -> dict[str, Any]:
        return {
            "context_id": self.context_id,
            "organ": "brain",
            "anatomy": self.anatomy,
            "cell_type": self.cell_type,
            "subtype": self.subtype,
            "version": self.version,
        }


@dataclass(frozen=True, slots=True)
class Scenario:
    """One selected S1.5 question before rendering."""

    split: str
    form: int
    framing: str
    template_index: int
    occurrence: int
    facts: tuple[ContextFact, ...] = ()
    request_variant: int = 0
    requested_field: str | None = None
    filter_value: str | None = None
    invalid_input: str | None = None
    input_type: str | None = None
    malformed_subtype: str | None = None
    invalid_split_unit: str | None = None

    @property
    def source_trace(self) -> str:
        return f"S1.5.{self.form}"

    @property
    def split_units(self) -> tuple[str, ...]:
        if self.invalid_split_unit is not None:
            return (self.invalid_split_unit,)
        return tuple(sorted({fact.split_unit for fact in self.facts}))

    @property
    def metadata_split_unit(self) -> str:
        if len(self.split_units) == 1:
            return self.split_units[0]
        return "group_" + s1_6._stable_sha256(self.split_units)[:24]

    @property
    def matching_context_ids(self) -> list[str]:
        return [
            fact.context_id
            for fact in self.facts
            if getattr(fact, str(self.requested_field)) == self.filter_value
        ]

    @property
    def scenario_id(self) -> str:
        return s1_6._stable_sha256(
            {
                "split": self.split,
                "form": self.form,
                "framing": self.framing,
                "template_index": self.template_index,
                "occurrence": self.occurrence,
                "facts": [fact.context_id for fact in self.facts],
                "request_variant": self.request_variant,
                "requested_field": self.requested_field,
                "filter_value": self.filter_value,
                "invalid_input": self.invalid_input,
            }
        )


def parse_context_id(value: str, pattern: str) -> dict[str, Any]:
    """Parse one context ID by its grammar, independently of the catalog."""

    if not isinstance(value, str) or re.fullmatch(pattern, value) is None:
        raise CorpusBuildError(f"not a well-formed context ID: {value!r}")
    parts = value.split(":")
    return {
        "context_id": value,
        "organ": parts[0],
        "anatomy": parts[1],
        "cell_type": parts[2],
        "subtype": parts[3] if len(parts) == 5 else None,
        "version": parts[-1],
    }


# ---------- source pools ----------

def build_pools(
    payload: Mapping[str, Any], *, seed: int, contract: Mapping[str, Any]
) -> dict[str, dict[str, list[Any]]]:
    """Assign context IDs, layer tags, and module IDs to split-disjoint pools."""

    if payload["schema_version"] != SOURCE_INDEX_V2_SCHEMA_VERSION:
        raise CorpusBuildError("S1.5 needs a context-lattice source index")
    pattern = contract["provenance"]["graph_block"]["multiplex_id_pattern"]
    pools: dict[str, dict[str, list[Any]]] = {
        split: {"four": [], "five": [], "all": [], "layer_tag": [], "module_id": []}
        for split in SPLITS
    }
    for entry in payload["contexts"]:
        splits = entry["splits"]
        if not splits or list(splits) != [split for split in SPLITS if split in splits]:
            raise CorpusBuildError(f"invalid lattice splits for {entry['context_id']}")
        split = splits[0]
        for context_id in (entry["context_id"], *entry["aliases"]):
            parsed = parse_context_id(context_id, pattern)
            fact = ContextFact(
                context_id=context_id,
                anatomy=parsed["anatomy"],
                cell_type=parsed["cell_type"],
                subtype=parsed["subtype"],
                version=parsed["version"],
                canonical_id=entry["context_id"],
            )
            if not fact.is_alias and (
                fact.anatomy, fact.cell_type, fact.subtype
            ) != (entry["anatomy"], entry["cell_type"], entry["subtype"]):
                raise CorpusBuildError(f"{context_id} disagrees with its catalog fields")
            pools[split]["all"].append(fact)
            pools[split]["five" if fact.subtype else "four"].append(fact)
    for layer_id, split in sorted(payload["layer_splits"].items()):
        pools[split]["layer_tag"].append(layer_id)
    for split, modules in s1_6._module_facts(payload, seed=seed, contract=contract).items():
        pools[split]["module_id"].extend(fact.module_id for fact in modules)

    for split in SPLITS:
        for name in ("four", "five", "all"):
            # Canonical IDs lead each cycle, so every held-out context is asked.
            canonical = [fact for fact in pools[split][name] if not fact.is_alias]
            aliases = [fact for fact in pools[split][name] if fact.is_alias]
            pools[split][name] = (
                s1_6._seeded_order(canonical, seed=seed, label=f"s1_5:{name}:canonical")
                + s1_6._seeded_order(aliases, seed=seed, label=f"s1_5:{name}:alias")
            )
        for name in ("layer_tag", "module_id"):
            pools[split][name] = s1_6._seeded_order(
                pools[split][name], seed=seed, label=f"s1_5:{name}"
            )
        if any(not values for values in pools[split].values()):
            raise CorpusBuildError(f"{split} lacks an S1.5 source pool")
    units = {
        split: {fact.split_unit for fact in pools[split]["all"]} for split in SPLITS
    }
    if units["train"] & units["validation"] or units["train"] & units["test"] or units["validation"] & units["test"]:
        raise CorpusBuildError("S1.5 context split units overlap")
    return pools


def pool_counts(pools: Mapping[str, Mapping[str, Sequence[Any]]]) -> dict[str, dict[str, int]]:
    return {
        split: {
            "contexts": sum(not fact.is_alias for fact in pools[split]["all"]),
            "aliases": sum(fact.is_alias for fact in pools[split]["all"]),
            "four_field_ids": len(pools[split]["four"]),
            "five_field_ids": len(pools[split]["five"]),
            "layer_tags": len(pools[split]["layer_tag"]),
            "module_ids": len(pools[split]["module_id"]),
        }
        for split in SPLITS
    }


# ---------- selection ----------

def form_counts(total: int, settings: Mapping[str, Any]) -> dict[int, int]:
    """Return each form's row count for a split of `total` rows."""

    allocations = settings["allocations"]
    if tuple(allocations) != tuple(FORM_BY_BUCKET):
        raise CorpusBuildError("the S1.5 allocation fields changed")
    train_total = int(settings["train_rows"])
    if sum(int(value) for value in allocations.values()) != train_total:
        raise CorpusBuildError("the S1.5 allocations do not reconcile")
    counts = s1_6.largest_remainder_counts(
        total, {name: Fraction(int(value), train_total) for name, value in allocations.items()}
    )
    return {FORM_BY_BUCKET[name]: counts[name] for name in FORM_BY_BUCKET}


def _cycle(values: Sequence[Any], index: int) -> Any:
    return values[index % len(values)]


def _filter_cases(
    facts: Sequence[ContextFact], field: str, match_count: int, index: int
) -> tuple[tuple[ContextFact, ...], str]:
    """Pick three IDs and a filter value with exactly `match_count` matches."""

    by_value: dict[str, list[ContextFact]] = defaultdict(list)
    for fact in facts:
        by_value[getattr(fact, field)].append(fact)
    values = sorted(by_value)
    for offset in range(len(values)):
        value = _cycle(values, index + offset)
        members = by_value[value]
        others = [fact for fact in facts if getattr(fact, field) != value]
        if len(members) < match_count or len(others) < 3 - match_count:
            continue
        chosen = [_cycle(members, index + step) for step in range(match_count)]
        chosen += [_cycle(others, index * 7 + step * 3 + 1) for step in range(3 - match_count)]
        if len({fact.context_id for fact in chosen}) != 3:
            continue
        if match_count == 0 and value in {getattr(fact, field) for fact in chosen}:
            continue
        shift = index % 3
        return tuple(chosen[shift:] + chosen[:shift]), value
    raise CorpusBuildError(f"no {field} filter with {match_count} matches is feasible")


def _malformed_id(fact: ContextFact, subtype: str, variant: int) -> str:
    """Break one rule of the context-ID grammar."""

    parts = fact.context_id.split(":")
    if subtype == "unrecognized_prefix":
        prefix = ("context", "ctx", "Brain", "lattice")[variant % 4]
        return ":".join((prefix, *parts[1:]))
    if subtype == "wrong_arity":
        if variant % 2 == 0:
            return ":".join((parts[0], parts[1], parts[-1]))
        middle = parts[1:-1]
        return ":".join((parts[0], *middle, *middle[-1:] * (5 - len(middle)), parts[-1]))
    if subtype == "empty_field":
        position = 1 + variant % 2
        return ":".join(value if index != position else "" for index, value in enumerate(parts))
    if subtype == "missing_version":
        return ":".join(parts[:-1])
    if subtype == "bad_version":
        return ":".join((*parts[:-1], ("V1", "version1", "v1.0", "1")[variant % 4]))
    if subtype == "mixed_separator":
        return fact.context_id.replace(":", ("/", ".")[variant % 2], 1)
    raise CorpusBuildError(f"unknown malformed subtype {subtype!r}")


def _scenario(
    pool: Mapping[str, Sequence[Any]], common: Mapping[str, Any], attempt: int
) -> Scenario:
    """Build one candidate; `attempt` moves to the next source item."""

    form, occurrence = common["form"], common["occurrence"]
    rank = occurrence // 2
    if form in {1, 3}:
        facts = pool["four" if form == 1 else "five"]
        index = occurrence + attempt
        variant = (index // len(facts)) % len(DIRECT_REQUEST_VARIANTS)
        return Scenario(**common, facts=(_cycle(facts, index),), request_variant=variant)
    if form == 2:
        index = occurrence + attempt
        field = _cycle(ONE_FIELD_NAMES, index + index // len(pool["all"]))
        return Scenario(**common, facts=(_cycle(pool["all"], index),), requested_field=field)
    if form == 4:
        field = _cycle(FILTER_FIELDS, rank)
        match_count = _cycle(FILTER_MATCH_COUNTS, occurrence)
        facts, value = _filter_cases(pool["all"], field, match_count, occurrence + 3 * attempt)
        return Scenario(**common, facts=facts, requested_field=field, filter_value=value)
    if form == 5:
        input_type = _cycle(WRONG_INPUT_TYPES, rank)
        value = _cycle(pool[input_type], rank // 2 + attempt)
        return Scenario(
            **common, invalid_input=value, input_type=input_type,
            invalid_split_unit=f"{input_type}:{value}",
        )
    if form == 6:
        subtype = _cycle(MALFORMED_SUBTYPES, occurrence)
        variant = occurrence // len(MALFORMED_SUBTYPES)
        fact = _cycle(pool["all"], variant * 5 + occurrence + attempt)
        return Scenario(
            **common, facts=(fact,), invalid_input=_malformed_id(fact, subtype, variant),
            malformed_subtype=subtype,
        )
    raise CorpusBuildError(f"unsupported S1.5 form {form}")


def select_scenarios(
    pools: Mapping[str, Mapping[str, Sequence[Any]]],
    counts_by_split: Mapping[str, Mapping[int, int]],
) -> dict[str, list[Scenario]]:
    """Select each split's questions deterministically from its own pools.

    Framing alternates, wrappers cycle within each framing, and a candidate
    whose prompt already occurs in the split moves to the next source item.
    """

    selected: dict[str, list[Scenario]] = {}
    for split in SPLITS:
        scenarios: list[Scenario] = []
        prompts: set[str] = set()
        for form, count in counts_by_split[split].items():
            templates_seen: Counter[str] = Counter()
            for occurrence in range(count):
                framing = ("direct", "step")[occurrence % 2]
                template_index = templates_seen[framing] % len(CONTEXT_PROMPTS[split][framing])
                templates_seen[framing] += 1
                common = {
                    "split": split, "form": form, "framing": framing,
                    "template_index": template_index, "occurrence": occurrence,
                }
                for attempt in range(1000):
                    scenario = _scenario(pools[split], common, attempt)
                    if _prompt(scenario) not in prompts:
                        break
                else:
                    raise CorpusBuildError(f"{split} S1.5.{form} has no unused prompt")
                prompts.add(_prompt(scenario))
                scenarios.append(scenario)
        selected[split] = scenarios
    return selected


# ---------- rendering ----------

def _request(scenario: Scenario) -> str:
    if scenario.form in {1, 3}:
        return DIRECT_REQUEST_VARIANTS[scenario.request_variant].format(
            context_id=scenario.facts[0].context_id
        )
    if scenario.form == 2:
        field = str(scenario.requested_field).replace("_", " ")
        return f"report the exact {field} field for context {scenario.facts[0].context_id}"
    if scenario.form == 4:
        field = str(scenario.requested_field).replace("_", " ")
        listed = ", ".join(fact.context_id for fact in scenario.facts)
        return f"filter three contexts by exact {field}: {scenario.filter_value}. IDs: {listed}"
    return f"parse this context ID: {scenario.invalid_input}"


def _prompt(scenario: Scenario) -> str:
    template = CONTEXT_PROMPTS[scenario.split][scenario.framing][scenario.template_index]
    return template.format(request=_request(scenario).rstrip(".!?"))


def _field_walk(fact: ContextFact) -> str:
    """Read one ID's components in order and say what the wide values mean.

    The preceding sentence names the ID.
    """

    count = 5 if fact.subtype else 4
    sentences = [
        f"It has {COUNT_WORDS[count]} colon-separated components.",
        f"The first, brain, is the organ; the second gives anatomy {fact.anatomy}; "
        f"the third gives cell type {fact.cell_type}.",
    ]
    if fact.subtype:
        sentences.append(
            f"The fourth is the optional subtype {fact.subtype}, and the last gives version {fact.version}."
        )
    else:
        sentences.append(
            f"The last gives version {fact.version}, so the ID has no subtype and subtype is null."
        )
    if fact.anatomy == "all":
        sentences.append("Anatomy all spans every brain region.")
    if fact.cell_type == "all":
        sentences.append("Cell type all spans every cell type, bulk tissue included.")
    elif fact.cell_type == "bulk":
        sentences.append("Cell type bulk selects the bulk-tissue networks.")
    return " ".join(sentences)


def _short_fields(fact: ContextFact) -> str:
    subtype = f"subtype {fact.subtype}" if fact.subtype else "no subtype"
    return (
        f"{fact.context_id} gives anatomy {fact.anatomy}, cell type {fact.cell_type}, "
        f"{subtype}, and version {fact.version}."
    )


def _decision_sentence(scenario: Scenario) -> str:
    if scenario.framing == "step":
        return "A later step uses this result, so continue."
    return "Nothing else was asked, so stop."


def _malformed_problem(scenario: Scenario) -> str:
    value = str(scenario.invalid_input)
    parts = value.split(":")
    subtype = scenario.malformed_subtype
    if subtype == "unrecognized_prefix":
        return f"It starts with {parts[0]} instead of brain."
    if subtype == "wrong_arity":
        return (
            f"It has {COUNT_WORDS[len(parts)]} colon-separated components, "
            "but a context ID has four or five."
        )
    if subtype == "empty_field":
        position = parts.index("")
        return f"Its {ORDINALS[position + 1]} component is empty."
    if subtype in {"missing_version", "bad_version"}:
        return f"It ends with {parts[-1]}, which is not a version of the form v followed by digits."
    if subtype == "mixed_separator":
        separator = "/" if "/" in value else "."
        return f"It uses {separator} where a colon belongs, after {value.split(separator, 1)[0]}."
    raise CorpusBuildError(f"unknown malformed subtype {subtype!r}")


def _wrong_input_reason(scenario: Scenario) -> str:
    value = str(scenario.invalid_input)
    prefix = value.split(":", 1)[0]
    if scenario.input_type == "layer_tag":
        return (
            f"The input {value} begins with {prefix}, a layer-tag prefix, not brain, "
            "and it carries no version. It is a layer tag, not a context ID."
        )
    embedded = re.search(r"(brain(?::[a-z0-9_]+)+?:v[0-9]+)(?=:seed_)", value)
    note = (
        f" The embedded {embedded.group(1)} names the module's multiplex, but the whole input is a module ID."
        if embedded else ""
    )
    return (
        f"The input {value} begins with {prefix}, a module-ID prefix, not brain.{note} "
        "It is a module ID, not a context ID."
    )


def _thinking(scenario: Scenario) -> str:
    """Explain the parse and the decision from the visible request alone."""

    if scenario.form in {1, 3}:
        fact = scenario.facts[0]
        return " ".join((
            f"The request asks for every field of context ID {fact.context_id}.",
            "A context ID reads brain, anatomy, cell type, an optional subtype, and a version, separated by colons.",
            _field_walk(fact),
            "Copy the ID unchanged into context_id. It follows the grammar, so the parse is resolved.",
            _decision_sentence(scenario),
        ))
    if scenario.form == 2:
        fact = scenario.facts[0]
        field = str(scenario.requested_field)
        value = fact.result[field]
        stated = (
            f"The requested {field.replace('_', ' ')} is {value}."
            if value is not None else
            "The requested subtype is null, because the ID has only four components."
        )
        return " ".join((
            f"The request asks for the {field.replace('_', ' ')} of context {fact.context_id}.",
            _field_walk(fact),
            stated,
            "Return the full parse, which carries that value. The ID is well formed, so the result is resolved.",
            _decision_sentence(scenario),
        ))
    if scenario.form == 4:
        field = str(scenario.requested_field)
        label = field.replace("_", " ")
        sentences = [
            f"The request filters three context IDs by exact {label} {scenario.filter_value}.",
        ]
        for fact in scenario.facts:
            verdict = "matches" if getattr(fact, field) == scenario.filter_value else "does not match"
            sentences.append(f"{_short_fields(fact)} Its {label} {verdict}.")
        matching = scenario.matching_context_ids
        if matching:
            sentences.append(
                "In input order, the matching IDs are " + ", ".join(matching) + "."
            )
        else:
            sentences.append("No listed ID matches, and an empty match list still answers the filter.")
        sentences.append(
            "Return all three parses, the filter, and the matching IDs; the result is resolved."
        )
        sentences.append(_decision_sentence(scenario))
        return " ".join(sentences)
    if scenario.form == 5:
        return " ".join((
            _wrong_input_reason(scenario),
            "There is no context ID to parse. Copy the input unchanged, set expected to context_id, "
            "and defer until a context ID is given.",
        ))
    if scenario.form == 6:
        return " ".join((
            f"The input is {scenario.invalid_input}.",
            _malformed_problem(scenario),
            "A context ID needs brain first, then anatomy, cell type, an optional subtype, and a version such as v1, "
            "so this input does not follow the grammar.",
            "Do not repair it. Copy it exactly as the input, set expected to context_id, "
            "and defer until a well-formed context ID is given.",
        ))
    raise CorpusBuildError(f"unsupported S1.5 form {scenario.form}")


def _answer(scenario: Scenario) -> dict[str, Any]:
    if scenario.form in {5, 6}:
        value = str(scenario.invalid_input)
        if scenario.form == 5:
            found = scenario.input_type.replace("_", " ").replace(" id", " ID")
            blocked_reason = f"The input {value} is a {found}, not a context ID."
            summary = f"The input is a {found}, not a context ID. Give a context ID to continue."
        else:
            blocked_reason = f"The input {value} is not a well-formed context ID."
            summary = "The input does not follow the context-ID grammar. Give a well-formed context ID to continue."
        status, decision = "invalid_input", "defer"
        result: dict[str, Any] = {"input": value, "expected": "context_id"}
    else:
        status, blocked_reason = "resolved", None
        decision = "continue" if scenario.framing == "step" else "stop"
        if scenario.form == 4:
            matching = scenario.matching_context_ids
            result = {
                "contexts": [fact.result for fact in scenario.facts],
                "filter": {"field": scenario.requested_field, "value": scenario.filter_value},
                "matching_context_ids": matching,
            }
            summary = (
                f"The exact {scenario.requested_field} filter matches "
                + ", ".join(f"<MULTIPLEX:{context_id}>" for context_id in matching) + "."
                if matching else
                f"No listed context has exact {scenario.requested_field} value {scenario.filter_value}."
            )
        else:
            fact = scenario.facts[0]
            result = fact.result
            if scenario.form == 2:
                value = s1_6._canonical_json(result[str(scenario.requested_field)], sort_keys=False)
                summary = f"<MULTIPLEX:{fact.context_id}> has {scenario.requested_field} equal to {value}."
            else:
                subtype = f", subtype {fact.subtype}" if fact.subtype else ""
                summary = (
                    f"<MULTIPLEX:{fact.context_id}> parses as anatomy {fact.anatomy}, "
                    f"cell type {fact.cell_type}{subtype}."
                )
    return {
        "status": status,
        "provenance": None,
        "result": result,
        "continuation_decision": decision,
        "blocked_reason": blocked_reason,
        "summary": summary,
    }


def build_row(
    scenario: Scenario, *, contract: Mapping[str, Any], tools: list[dict[str, Any]]
) -> dict[str, Any]:
    """Render one closed-book S1.5 row with no tool call."""

    schema_version = str(contract["runtime"]["row_schema_version"])
    metadata: dict[str, Any] = {
        "book_mode": "closed_book",
        "step": "S1",
        "question_family": QUESTION_FAMILY,
        "form": scenario.form,
        "source_trace": scenario.source_trace,
        "split_unit": scenario.metadata_split_unit,
        "blocked_reason_code": (
            "wrong_input_type" if scenario.form == 5 else
            "invalid_input" if scenario.form == 6 else None
        ),
        "schema_version": schema_version,
        "system_prompt_sha256": system_prompt_sha256(contract),
        "tool_contract_version": contract["runtime"]["tool_contract_version"],
        "ensembl_release": contract["coordinate_system"]["ensembl_release"],
        "identifier_registry_id": contract["coordinate_system"]["identifier_registry_id"],
    }
    if scenario.form == 5:
        metadata["found_input_type"] = scenario.input_type
    row_id = "wm4_s1_5_" + s1_6._stable_sha256(
        {"schema_version": schema_version, "scenario": scenario.scenario_id}
    )[:24]
    return {
        "row_id": row_id,
        "messages": [
            {"role": "system", "content": contract["runtime"]["system_prompt"]},
            {"role": "user", "content": _prompt(scenario)},
            {"role": "assistant", "thinking": _thinking(scenario), "content": _answer(scenario)},
        ],
        "tools": tools,
        "metadata": metadata,
    }


# ---------- checks ----------

def audit_rows(
    rows_by_split: Mapping[str, Sequence[Mapping[str, Any]]],
    scenarios_by_split: Mapping[str, Sequence[Scenario]],
    pools: Mapping[str, Mapping[str, Sequence[Any]]],
    *,
    contract: Mapping[str, Any],
) -> dict[str, Any]:
    """Re-derive every answer from the visible input and check split separation."""

    pattern = contract["provenance"]["graph_block"]["multiplex_id_pattern"]
    units_by_split: dict[str, set[str]] = {}
    coverage: dict[str, dict[str, int]] = {}
    for split in SPLITS:
        prompts: set[str] = set()
        units: set[str] = set()
        asked: set[str] = set()
        for row, scenario in zip(rows_by_split[split], scenarios_by_split[split], strict=True):
            prompt = row["messages"][1]["content"]
            if prompt in prompts:
                raise CorpusBuildError(f"{split} repeats the prompt {prompt!r}")
            prompts.add(prompt)
            answer = row["messages"][-1]["content"]
            result = answer["result"]
            if scenario.form in {1, 2, 3}:
                if list(result) != list(RESULT_FIELDS) or result != parse_context_id(
                    scenario.facts[0].context_id, pattern
                ):
                    raise CorpusBuildError(f"{row['row_id']} changes the context parse")
            elif scenario.form == 4:
                parsed = [parse_context_id(fact.context_id, pattern) for fact in scenario.facts]
                field, value = scenario.requested_field, scenario.filter_value
                expected = [item["context_id"] for item in parsed if item[field] == value]
                if result["contexts"] != parsed or result["matching_context_ids"] != expected:
                    raise CorpusBuildError(f"{row['row_id']} changes the filter result")
            else:
                if re.fullmatch(pattern, str(scenario.invalid_input)):
                    raise CorpusBuildError(f"{row['row_id']} rejects a well-formed context ID")
                if result != {"input": scenario.invalid_input, "expected": "context_id"}:
                    raise CorpusBuildError(f"{row['row_id']} changes the rejected input")
            units.update(scenario.split_units)
            asked.update(fact.canonical_id for fact in scenario.facts if scenario.form != 6)
        units_by_split[split] = units
        contexts = {fact.canonical_id for fact in pools[split]["all"]}
        if split != "train" and asked != contexts:
            raise CorpusBuildError(f"{split} leaves {len(contexts - asked)} held-out contexts unasked")
        coverage[split] = {
            "contexts_in_pool": len(contexts),
            "contexts_asked": len(asked),
            "distinct_ids_asked": len({
                fact.context_id for scenario in scenarios_by_split[split] for fact in scenario.facts
            }),
        }
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if units_by_split[left] & units_by_split[right]:
            raise CorpusBuildError(f"S1.5 split units overlap in {left} and {right}")
    return {"coverage": coverage}


# ---------- build ----------

def build_corpus(
    source_index_path: Path,
    output_directory: Path,
    *,
    contract: Mapping[str, Any],
    contract_path: Path = CONTRACT_PATH,
    validate: bool = True,
    overlay: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build, check, and validate S1.5, then publish its manifest last."""

    source_index_path = source_index_path.resolve()
    payload = check_source_index(source_index_path, contract)
    curriculum = contract["curriculum"]
    settings = curriculum["families"]["S1.5"]
    if not settings.get("enabled") or settings.get("question_family") != QUESTION_FAMILY:
        raise CorpusBuildError("S1.5 is not enabled as context-ID parsing")
    seed = int(settings["assignment_seed"])
    row_counts = s1_6.split_row_counts(int(settings["train_rows"]), curriculum["split_fractions"])
    counts_by_split = {split: form_counts(row_counts[split], settings) for split in SPLITS}
    pools = build_pools(payload, seed=seed, contract=contract)
    counts = pool_counts(pools)
    if counts != settings["pool_counts"]:
        raise CorpusBuildError(f"the S1.5 source pools changed: {counts}")
    scenarios = select_scenarios(pools, counts_by_split)
    tools = tool_definitions(contract)
    rows_by_split = {
        split: [build_row(item, contract=contract, tools=tools) for item in scenarios[split]]
        for split in SPLITS
    }
    audit = audit_rows(rows_by_split, scenarios, pools, contract=contract)

    with tempfile.TemporaryDirectory(dir=output_directory.parent if output_directory.parent.exists() else None) as directory:
        temporary = Path(directory)
        paths = {split: temporary / f"{split}.jsonl" for split in SPLITS}
        for split, path in paths.items():
            s1_6._write_jsonl(path, rows_by_split[split])
            if validate:
                s1_6._validate_corpus(path, overlay)
        manifest: dict[str, Any] = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "corpus_schema_version": CORPUS_SCHEMA_VERSION,
            "section": "S1.5",
            "dataset_id": settings["dataset_id"],
            "seed": seed,
            "row_counts": row_counts,
            "form_counts": {
                split: {f"S1.5.{form}": count for form, count in counts_by_split[split].items()}
                for split in SPLITS
            },
            "semantic_bucket_counts": {
                split: dict(sorted(Counter(
                    SEMANTIC_BUCKET_BY_FORM[item.form] for item in scenarios[split]
                ).items()))
                for split in SPLITS
            },
            "framing_counts": {
                split: dict(sorted(Counter(item.framing for item in scenarios[split]).items()))
                for split in SPLITS
            },
            "pool_counts": counts,
            "coverage": audit["coverage"],
            "split_rule": "earliest_lattice_view_with_aliases_following_their_context",
            "sources": {
                "source_index": {
                    "path": str(source_index_path.relative_to(REPOSITORY_ROOT)),
                    "sha256": file_sha256(source_index_path),
                    "content_sha256": contract["source_index"]["content_sha256"],
                },
                **{name: dict(payload["sources"][name]) for name in ("multiplex_store", "context_lattice")},
                "contract": {
                    "path": str(Path(contract_path).resolve().relative_to(REPOSITORY_ROOT)),
                    "sha256": file_sha256(Path(contract_path).resolve()),
                },
                "builder": {
                    "path": str(Path(__file__).resolve().relative_to(REPOSITORY_ROOT)),
                    "sha256": file_sha256(Path(__file__).resolve()),
                },
            },
            "files": {
                path.name: {"row_count": row_counts[split], "sha256": file_sha256(path)}
                for split, path in paths.items()
            },
        }
        if overlay is not None:
            manifest["s1_overlay"] = dict(overlay)
        manifest_path = temporary / "manifest.json"
        s1_6._write_json(manifest_path, manifest)
        output_directory.mkdir(parents=True, exist_ok=True)
        for split in SPLITS:
            paths[split].replace(output_directory / f"{split}.jsonl")
        manifest_path.replace(output_directory / "manifest.json")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--contract", type=Path, default=CONTRACT_PATH)
    parser.add_argument("--overlay", type=Path, required=True, help="an S1 overlay that enables S1.5")
    parser.add_argument("--source-index", type=Path)
    parser.add_argument("--output-directory", type=Path)
    parser.add_argument("--no-validate", action="store_true")
    args = parser.parse_args(argv)
    contract, payload = apply_s1_overlay(
        load_contract(args.contract), args.overlay, base_contract_path=args.contract
    )
    overlay = overlay_pin(args.overlay, payload)
    digest = contract["source_index"]["content_sha256"]
    source_index = args.source_index or (
        s1_6._configured_path(contract["source_index"]["output_directory"])
        / f"world_model_source_index_{digest}.json.gz"
    )
    settings = contract["curriculum"]["families"]["S1.5"]
    canonical_output = s1_6._configured_path(settings["output_directory"])
    output_directory = args.output_directory or canonical_output
    if args.no_validate and output_directory.resolve() == canonical_output.resolve():
        parser.error("--no-validate requires an explicit noncanonical output directory")
    manifest = build_corpus(
        source_index,
        output_directory,
        contract=contract,
        contract_path=args.contract,
        validate=not args.no_validate,
        overlay=overlay,
    )
    print(json.dumps(
        {"output_directory": str(output_directory.resolve()), "row_counts": manifest["row_counts"],
         "form_counts": manifest["form_counts"], "coverage": manifest["coverage"]},
        sort_keys=True,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
