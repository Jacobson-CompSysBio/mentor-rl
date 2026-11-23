#!/usr/bin/env python3
"""Audit one family's training gold against fixed S2 generation budgets on CPU.

This is an additional diagnostic, not a replacement for source, semantic or
schema validators. It never reads validation/test bodies or modifies a corpus.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.world_model.s2_3_tokens import (  # noqa: E402
    RENDER_DATE, _model_messages, load_tokenizer, tokenize_trace, verification_clock,
)
from scripts.run_world_model_s1_exact_generation import clean_decoded_generation  # noqa: E402

LIMITS = {"max_tool_call_tokens": 1024, "max_new_tokens": 4096,
          "max_total_tokens": 8192, "max_final_prompt_tokens": 8191,
          "maximum_tool_calls": 4}
BASELINE = "data/world_model_v4/diagnostics/s2_v2_baseline/manifest.json"


def training_path(corpus: Path, root: Path = ROOT) -> Path:
    """Allow only a train.jsonl inside the corpus tree, including after resolution."""
    tree = root.resolve() / "data/world_model_v4/corpora"
    lexical = Path(os.path.abspath(root / corpus / "train.jsonl"))
    resolved = lexical.resolve()
    if (not lexical.is_relative_to(tree) or not resolved.is_relative_to(tree.resolve())
            or resolved.name != "train.jsonl"):
        raise ValueError("only corpus train.jsonl inputs are allowed")
    return resolved


def token_count(tokenizer, text: str, *, special: bool = False) -> int:
    return len(tokenizer(text, add_special_tokens=special)["input_ids"])


def measure_row(row: dict, tokenizer) -> dict:
    """Count gold actions with the evaluator's terminal cleanup and tokenizer.

    The template may strip earlier analysis when adding an answer. Extract the
    gold completion using a history without earlier thinking, but measure the
    actual generation prompt with its retained thinking, as the evaluator does.
    Training length separately retains every supervised current-turn segment.
    """
    if row.get("metadata", {}).get("split") != "train":
        raise ValueError("gold-budget audit accepts training rows only")
    final = row["messages"][-1].get("content")
    if not isinstance(final, dict):
        raise ValueError("final answer must be a JSON object")
    json.loads(json.dumps(final, ensure_ascii=False, allow_nan=False))
    messages = _model_messages(row)
    current_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
    violations, turns = [], []

    def render(history, generation):
        return tokenizer.apply_chat_template(
            history, tools=row["tools"], tokenize=False,
            add_generation_prompt=generation, enable_thinking=True,
            reasoning_effort="low", strftime_now=verification_clock,
        )

    for i in range(current_user + 1, len(messages)):
        message = messages[i]
        if message["role"] != "assistant":
            continue
        history = messages[:i]
        prompt = render(history, True)
        plain = [{k: v for k, v in m.items() if k != "thinking"} for m in history]
        prefix = render(plain, True)
        completed = render(plain + [message], False)
        if not prefix.endswith("<|start|>assistant") or not completed.startswith(prefix):
            raise ValueError("gold completion does not match the generation prefix")
        suffix = completed[len(prefix):]
        action, disallowed = clean_decoded_generation(
            suffix, eos_token=tokenizer.eos_token, pad_token=tokenizer.pad_token,
        )
        call = "tool_calls" in message
        prompt_tokens = token_count(tokenizer, prompt, special=True)
        completion_tokens = token_count(tokenizer, suffix)
        action_tokens = token_count(tokenizer, action)
        turn = {"kind": "call" if call else "final", "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens, "action_tokens": action_tokens}
        turns.append(turn)
        if disallowed:
            violations.append("disallowed_special_tokens")
        if call and action_tokens > LIMITS["max_tool_call_tokens"]:
            violations.append("tool_call_token_limit")
        if completion_tokens > LIMITS["max_new_tokens"]:
            violations.append("new_token_limit")
        if prompt_tokens + completion_tokens > LIMITS["max_total_tokens"]:
            violations.append("generation_context_limit")
        if len(turns) > 1 and prompt_tokens > LIMITS["max_final_prompt_tokens"]:
            violations.append("final_prompt_limit")
    calls = sum(t["kind"] == "call" for t in turns)
    if calls > LIMITS["maximum_tool_calls"]:
        violations.append("tool_count_limit")
    training_tokens = len(tokenize_trace(row, tokenizer)["input_ids"])
    if training_tokens > LIMITS["max_total_tokens"]:
        violations.append("training_context_limit")
    return {"turns": turns, "training_tokens": training_tokens,
            "final_json_valid": True, "violations": sorted(set(violations))}


def distribution(values: list[int]) -> dict:
    ordered = sorted(values)
    return {"count": len(values), "max": max(values, default=0),
            "p99": ordered[math.ceil(0.99 * len(ordered)) - 1] if ordered else None}


def audit(corpus: Path, family: str, *, limit_per_case: int | None = None) -> dict:
    if limit_per_case is not None and limit_per_case < 1:
        raise ValueError("sample size must be positive")
    path = training_path(corpus)
    with (ROOT / "docs/s2_v1_type_results.csv").open() as source:
        cases = {r["case_id"]: r["failing"] == "false" for r in csv.DictReader(source)
                 if r["family"] == family}
    if not cases:
        raise ValueError("family must have retained types in the frozen CSV")
    pin = json.loads((ROOT / BASELINE).read_text())["tokenizer"]
    os.environ.update(TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", USE_TORCH="0", USE_TF="0", USE_FLAX="0")
    tokenizer = load_tokenizer(pin)
    before = path.stat()
    by_case = {case: {"rows": 0, "protected_in_v1": protected,
                     "final_json_valid_rows": 0,
                     "call_action_tokens": [], "final_completion_tokens": [],
                     "training_tokens": [], "failures": Counter(), "examples": []}
               for case, protected in cases.items()}
    selected_digest, read_digest = hashlib.sha256(), hashlib.sha256()
    selected_ids = set()
    complete_read, passed, read_bytes = True, True, 0
    marker = ('"' + family + '.').encode()
    with path.open("rb") as source:
        for raw in source:
            read_digest.update(raw)
            read_bytes += len(raw)
            # Skip unrelated families without decoding multi-gigabyte JSON bodies.
            if marker not in raw:
                continue
            row = json.loads(raw)
            meta = row.get("metadata", {})
            case = meta.get("catalog_case_id")
            if meta.get("source_stage") in ("S0", "S1"):
                continue
            if meta.get("question_family") != family:
                continue
            if case not in cases:
                raise ValueError("selected family contains an unregistered type")
            entry = by_case[case]
            if limit_per_case and entry["rows"] >= limit_per_case:
                continue
            row_id = row.get("row_id")
            if not isinstance(row_id, str) or not row_id or row_id in selected_ids:
                raise ValueError("selected training IDs must be distinct and nonempty")
            selected_ids.add(row_id)
            selected_digest.update(raw)
            entry["rows"] += 1
            try:
                check = measure_row(row, tokenizer)
            except (ValueError, TypeError, KeyError) as error:
                check = {"violations": ["invalid_gold_or_wire"]}
                # Do not echo exception text: tokenizer errors may include gold text.
                check["error_type"] = type(error).__name__
            if "turns" in check:
                entry["final_json_valid_rows"] += 1
                for turn in check["turns"]:
                    field = "call_action_tokens" if turn["kind"] == "call" else "final_completion_tokens"
                    entry[field].append(turn["action_tokens"] if turn["kind"] == "call" else turn["completion_tokens"])
                entry["training_tokens"].append(check["training_tokens"])
            if check["violations"]:
                passed = False
                entry["failures"].update(check["violations"])
                if len(entry["examples"]) < 5:
                    entry["examples"].append({"row_id": row_id, "violations": check["violations"]})
            if limit_per_case and all(e["rows"] >= limit_per_case for e in by_case.values()):
                complete_read = False
                break
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise ValueError("training file changed while auditing")
    for entry in by_case.values():
        for field in ("call_action_tokens", "final_completion_tokens", "training_tokens"):
            entry[field] = distribution(entry[field])
        entry["failures"] = dict(sorted(entry["failures"].items()))
    missing = [case for case, entry in by_case.items()
               if entry["rows"] < (limit_per_case or 1)]
    return {"schema_version": "mentor-rl-s2-gold-budget-audit-v3",
            "family": family, "input": str(path.relative_to(ROOT)), "limits": LIMITS,
            "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "render_date": RENDER_DATE,
            "package_versions": {name: version(name) for name in ("transformers", "tokenizers", "jinja2")},
            "tokenizer": pin, "sample_limit_per_case": limit_per_case,
            "scope": "sample" if limit_per_case else "full_family",
            "source_fully_read": complete_read, "source_bytes_read": read_bytes,
            "source_bytes_read_sha256": read_digest.hexdigest(),
            "selected_raw_rows_sha256": selected_digest.hexdigest(),
            "rows_checked": len(selected_ids), "missing_cases": missing,
            "all_checked_rows_pass": passed and not missing,
            "family_budget_checks_complete": limit_per_case is None and not missing,
            "corpus_release_certified": False, "truncation_applied": False,
            "held_out_bodies_read": False, "cases": by_case}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--family", required=True)
    parser.add_argument("--limit-per-case", type=int, help="smoke sample only; cannot certify a family")
    parser.add_argument("--output", type=Path, required=True, help="new report below diagnostics/")
    args = parser.parse_args()
    output = (ROOT / args.output).resolve()
    if not output.is_relative_to((ROOT / "diagnostics").resolve()) or output.suffix != ".json":
        parser.error("output must be a new JSON file below diagnostics/")
    if output.exists():
        parser.error("refusing to overwrite an existing report")
    report = audit(args.corpus, args.family, limit_per_case=args.limit_per_case)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as destination:
        json.dump(report, destination, indent=2, sort_keys=True, allow_nan=False)
        destination.write("\n")
    print(json.dumps({key: report[key] for key in ("family", "scope", "rows_checked",
                     "all_checked_rows_pass", "family_budget_checks_complete", "missing_cases")}))
    return 0 if report["all_checked_rows_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
