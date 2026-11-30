"""Publish a thinking-only natural-language overlay over the immutable S2 v2 rows.

Only training bodies are decoded. Original row checks authenticate the source;
new grammar and tokenizer checks apply to the actual output. Legacy family
validator receipts are referenced as source provenance, never relabelled as
validation of the new English grammar.
"""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
from importlib.metadata import version
from itertools import zip_longest
import json
import os
from pathlib import Path
import shutil
import sqlite3
import tempfile

from scripts.freeze_world_model_s2_baseline import Inputs, artifact, encoded, publish
from .s2_production_identity import model_trace_sha256
from .s2_release_assembly_v2 import held_out_model_identities, row_bytes

SOURCE = "data/world_model_v4/corpora/s2_production_v2_8k"
SOURCE_SHA256 = "f2d3036c39d916dec9ff2438e2307df28550d5c5b87d3ffa1d2ef830617a869f"
OUTPUT = "data/world_model_v4/corpora/s2_production_v2_nl_8k"
POLICY = "config/world_model_s2_release_v2_natural_language.json"
SEMANTIC_REVIEW = "diagnostics/s2_v2_natural_language_build/source_semantic_review.json"
SCHEMA = "mentor-rl-s2-production-corpus-v2-nl"
RENDER_ROUTE = "authenticated_source_to_independently_parsed_natural_language_v2"
EXPECTED_STAGES = {"S2": 247136, "S1": 46338, "S0": 15446}
EXPECTED_DISPOSITIONS = {"editable": 151904, "protected": 95232, "replay": 61784}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(value):
    return hashlib.sha256(value).hexdigest()


def tokenization_environment():
    from .s2_3_tokens import RENDER_DATE
    return {"render_date": RENDER_DATE,
            "package_versions": {name: version(name) for name in ("transformers", "tokenizers", "jinja2")},
            "local_files_only": True, "trust_remote_code": False, "device": "cpu"}


def nonthinking_projection(row):
    """Remove only mutable current-turn thinking, retaining historical analysis."""
    result = copy.deepcopy(row)
    last_user = max(i for i, message in enumerate(result["messages"]) if message["role"] == "user")
    for index, message in enumerate(result["messages"]):
        if index > last_user and message["role"] == "assistant":
            message.pop("thinking", None)
    return result


def assert_thinking_only(source, result):
    require(row_bytes(nonthinking_projection(source)) == row_bytes(nonthinking_projection(result)),
            "natural-language overlay changed a nonthinking field or historical thinking")


def initialize_worker(tokenizer_path, routes, cases):
    global _TOKENIZER, _ROUTES, _CASES
    os.environ.update(TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      USE_TORCH="0", USE_TF="0", USE_FLAX="0")
    from transformers import AutoTokenizer
    _TOKENIZER = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True, trust_remote_code=False)
    _ROUTES, _CASES = routes, cases


def transform_record(record):
    """Authenticate one source row and check every token of its resulting wire."""
    from .s2_natural_language_v2 import render_reasoning
    from .s2_natural_language_validation_v2 import parse_natural_language, validate_natural_language
    from .s2_natural_language_identity_v2 import canonical_natural_language_identity
    from .s2_training_v2 import tokenize_training_row
    number, raw, raw_check = record
    source, prior = json.loads(raw), json.loads(raw_check)
    require(raw.endswith(b"\n") and raw.count(b"\n") == 1, "source is not one complete JSONL row")
    source_identity = model_trace_sha256(source)
    require(prior["row_id"] == source["row_id"] and prior["output_raw_sha256"] == sha256(raw)
            and prior["model_trace_sha256"] == source_identity, "source row/check identity mismatch")
    meta = source["metadata"]
    stage = prior["stage"]
    require(stage in EXPECTED_STAGES
            and (meta.get("split") if stage == "S2" else meta.get("split", "train")) == "train"
            and (meta.get("source_stage") is None if stage == "S2" else meta.get("source_stage") == stage),
            "source stage/split mismatch")
    case = meta.get("catalog_case_id") if stage == "S2" else None
    disposition = _CASES[case] if stage == "S2" else "replay"
    require(stage != "S2" or prior["case_id"] == case and prior["disposition"] == disposition,
            "source case/disposition mismatch")
    result, turns, parsed_turns = copy.deepcopy(source), [], {}
    if disposition == "editable":
        validation = prior.get("independent_validation", {})
        require(prior.get("source_predicate_checked") is True and prior.get("supervision_checked") is True
                and all(validation.get(key) is True for key in ("valid", "independent", "source_verified"))
                and prior.get("truncation_applied") is False,
                "editable source lacks its previously qualified source/supervision proof")
        original_family = prior.get("original_family_validator_passed") is True
        source_overlay = (prior.get("original_family_validator_passed") is False
                          and prior.get("source_row_original_family_validator_passed") is True
                          and sum(isinstance(prior.get(key), dict) for key in
                                  ("request_overlay_validation", "minimal_request_overlay_validation")) == 1)
        require(original_family or source_overlay, "editable source lacks its original family/overlay route")
        source_tokens, source_assistant = prior.get("revised_tokens", prior.get("tokens")), prior.get("assistant_tokens")
        require(type(source_tokens) is int and type(source_assistant) is int
                and 0 < source_assistant <= source_tokens <= 8192, "editable source lacks bounded token evidence")
        last_user = max(i for i, message in enumerate(source["messages"]) if message["role"] == "user")
        for index, message in enumerate(source["messages"]):
            if index <= last_user or message["role"] != "assistant":
                continue
            old = message["thinking"]
            new = render_reasoning(meta["question_family"], old)
            proof = validate_natural_language(meta["question_family"], old, new)
            parsed_turns[index] = parse_natural_language(meta["question_family"], old, new)
            require(isinstance(new, str) and new.strip() and new != old,
                    "editable thinking was not converted to natural language")
            require(proof.get("source_text_sha256") == sha256(old.encode())
                    and proof.get("natural_language_text_sha256") == sha256(new.encode())
                    and proof.get("exact_fact_preservation") is True
                    and proof.get("strict_grammar_passed") is True,
                    "independent natural-language validation did not bind the actual texts")
            result["messages"][index]["thinking"] = new
            turns.append({"message_index": index, "actual_parsed_payload": parsed_turns[index],
                          "validation": proof})
        require(turns, "editable source has no current-turn assistant thinking")
    assert_thinking_only(source, result)
    output_raw = row_bytes(result) if disposition == "editable" else raw
    require(disposition == "editable" or output_raw == raw, "protected or replay bytes changed")
    tokens = tokenize_training_row(result, _TOKENIZER, expected_split="train", contract_routes=_ROUTES)
    ids, mask, labels, segments = (tokens[key] for key in ("input_ids", "completion_mask", "labels", "loss_segments"))
    require(0 < len(ids) <= 8192 and len(ids) == len(mask) == len(labels) == len(segments), "invalid untruncated token shape")
    require(all(label == (token if active else -100) and bool(segment) == bool(active)
                for token, active, label, segment in zip(ids, mask, labels, segments)), "current-turn loss mask is inconsistent")
    require(sum(mask) > 0 and any(segment == 1 for segment in segments), "missing assistant/reasoning supervision")
    assert_thinking_only(source, result)
    require(model_trace_sha256(json.loads(output_raw)) == model_trace_sha256(result), "tokenizer mutated output model fields")
    canonical_identity = canonical_natural_language_identity(result, parsed_turns) if turns else model_trace_sha256(result)
    require(canonical_identity == source_identity,
            "actual decoded NL facts changed the original canonical fact/trace identity")
    proof = {
        "schema_version": "mentor-rl-s2-natural-language-row-check-v2", "row_id": result["row_id"],
        "stage": stage, "case_id": case, "disposition": disposition, "split_unit": meta["split_unit"],
        "source_index": number, "source_raw_sha256": sha256(raw), "source_model_trace_sha256": source_identity,
        "source_validation": {"scope": "original_published_row_only", "row_checks_file": SOURCE + "/row_checks.jsonl",
                              "row_check_sha256": sha256(raw_check)},
        "validation_route": RENDER_ROUTE if turns else "unchanged_raw_bytes_with_fresh_native_tokenizer_checks",
        "thinking_turns_changed": len(turns), "nonthinking_fields_sha256": sha256(row_bytes(nonthinking_projection(source))),
        "output_raw_sha256": sha256(output_raw), "model_trace_sha256": model_trace_sha256(result),
        "canonical_fact_trace_sha256": canonical_identity,
        "raw_bytes_identical": output_raw == raw, "tokens": len(ids), "assistant_tokens": sum(mask),
        "segment_tokens": dict(sorted(Counter(map(str, segments)).items())),
        "native_tokenizer_checked": True, "current_turn_loss_mask_checked": True, "truncation_applied": False,
        "token_ids_sha256": sha256(encoded(ids)), "completion_mask_sha256": sha256(encoded(mask)),
        "loss_segments_sha256": sha256(encoded(segments)),
    }
    facts = None
    if turns:
        facts = {"schema_version": "mentor-rl-s2-natural-language-facts-v2", "row_id": result["row_id"],
                 "source_raw_sha256": sha256(raw), "output_raw_sha256": sha256(output_raw), "turns": turns}
        proof["natural_language_facts_sha256"] = sha256(encoded(facts))
    return output_raw, proof, facts


def process_batch(batch):
    results = []
    for record in batch:
        try:
            results.append(transform_record(record))
        except Exception as error:
            row = json.loads(record[1])
            raise ValueError(f"row {row['row_id']} ({row['metadata'].get('catalog_case_id')}) at source index {record[0]}: {error}") from error
    return results


def preview_record(record):
    try:
        return {"result": transform_record(record)}
    except Exception as error:
        row = json.loads(record[1])
        return {"failure": {"row_id": row["row_id"], "case_id": row["metadata"].get("catalog_case_id"),
                            "source_index": record[0], "error": str(error)}}


def build_preview(root, *, workers=8, case_max=False):
    """Check the authenticated largest editable rows before full publication."""
    require(type(workers) is int and 1 <= workers <= 8, "use between one and eight CPU workers")
    root, inputs = Path(root).resolve(), Inputs(Path(root))
    source, _ = inputs.json({"path": SOURCE + "/manifest.json", "sha256": SOURCE_SHA256})
    baseline, _ = inputs.json(source["baseline"])
    directory = "diagnostics/s2_v2_natural_language_build"
    basename = "case_max_sources" if case_max else "preview_sources"
    selection, selection_pin = inputs.json({"path": directory + "/" + basename + "_manifest.json"})
    require(selection["source_manifest_sha256"] == SOURCE_SHA256 and len(selection["rows"]) == (208 if case_max else 44),
            "preview source selection changed")
    inputs.verify({"path": directory + "/" + basename + ".jsonl", "sha256": selection["sha256"]})
    inputs.verify({"path": SOURCE + "/row_checks.jsonl", "sha256": source["sidecars"]["row_checks.jsonl"]["sha256"]})
    requested = {item["source_index"]: item for item in selection["rows"]}
    checks = {}
    with inputs.path(SOURCE + "/row_checks.jsonl").open("rb") as stream:
        for index, raw in enumerate(stream):
            if index in requested:
                entry = json.loads(raw)
                require(entry["row_id"] == requested[index]["row_id"]
                        and entry["output_raw_sha256"] == requested[index]["raw_sha256"]
                        and entry["tokens"] == requested[index]["tokens"]
                        and entry["disposition"] == "editable", "preview row is detached from its source check")
                checks[index] = raw
    require(len(checks) == len(requested), "preview source checks are missing")
    records = []
    with inputs.path(directory + "/" + basename + ".jsonl").open("rb") as stream:
        for (index, item), raw in zip_longest(sorted(requested.items()), stream):
            require(raw is not None and sha256(raw) == item["raw_sha256"], "preview raw row identity differs")
            records.append((index, raw, checks[index]))
    tokenizer = baseline["tokenizer"]
    for name, identity in tokenizer["artifacts"].items():
        inputs.verify({"path": tokenizer["path"] + "/" + name, "sha256": identity})
    for path in sorted((root / "runtime/world_model").glob("s2_natural_language*.py")):
        inputs.read({"path": str(path)})
    inputs.read({"path": "scripts/build_world_model_s2_natural_language.py"})
    pins = sorted([{"path": inputs.name(path), "sha256": value} for path, value in inputs.verified.items()], key=lambda pin: pin["path"])
    preview_id = sha256(encoded(pins))
    output = inputs.path(directory + "/preview-" + preview_id[:16])
    cases = {entry["case_id"]: entry["disposition"] for entry in baseline["cases"]}
    args = (str(inputs.path(tokenizer["path"])), source["contract_routes"], cases)
    results, failures = [], []
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker, initargs=args) as pool:
        for item in pool.map(preview_record, records):
            if "failure" in item:
                failures.append(item["failure"])
            else:
                results.append(item["result"])
    report = {"schema_version": "mentor-rl-s2-natural-language-preview-v2", "preview_id": preview_id,
              "tokenization_environment": tokenization_environment(),
              "valid": not failures, "source_selection": selection_pin, "input_pins": pins,
              "preview_scope": "longest_per_editable_case" if case_max else "largest_32_plus_longest_per_family",
              "rows_requested": len(records), "rows_passed": len(results), "failures": failures,
              "max_tokens_before": max(item["tokens"] for item in requested.values()),
              "max_tokens_after": max((proof["tokens"] for _, proof, _ in results), default=None),
              "rows": [{"row_id": proof["row_id"], "case_id": proof["case_id"], "source_index": proof["source_index"],
                        "tokens_before": requested[proof["source_index"]]["tokens"], "tokens_after": proof["tokens"]}
                       for _, proof, _ in results]}
    with tempfile.TemporaryDirectory(prefix=".preview-", dir=output.parent) as temporary:
        staging = Path(temporary)
        (staging / "rows.jsonl").write_bytes(b"".join(raw for raw, _, _ in results))
        (staging / "row_checks.jsonl").write_bytes(b"".join(encoded(proof) for _, proof, _ in results))
        (staging / "reasoning_facts.jsonl").write_bytes(b"".join(encoded(facts) for _, _, facts in results))
        (staging / "report.json").write_bytes(encoded(report))
        inputs.assert_unchanged()
        publish(staging, output)
    return report, output


def ordered_batches(source, workers, initializer_args, *, batch_size=32):
    """Bound in-flight work and keep publication order independent of scheduling."""
    def batches():
        with (source / "train.jsonl").open("rb") as rows, (source / "row_checks.jsonl").open("rb") as checks:
            batch = []
            for number, (raw, check) in enumerate(zip_longest(rows, checks)):
                require(raw is not None and check is not None, "source training/check row counts differ")
                batch.append((number, raw, check))
                if len(batch) == batch_size:
                    yield batch
                    batch = []
            if batch:
                yield batch
    with ProcessPoolExecutor(max_workers=workers, initializer=initialize_worker, initargs=initializer_args) as pool:
        pending, iterator = deque(), iter(batches())
        for _ in range(2 * workers):
            item = next(iterator, None)
            if item is not None:
                pending.append(pool.submit(process_batch, item))
        while pending:
            yield from pending.popleft().result()
            item = next(iterator, None)
            if item is not None:
                pending.append(pool.submit(process_batch, item))


def _pin_inputs(root, policy_path, progress):
    inputs = Inputs(root)
    policy, policy_pin = inputs.json({"path": policy_path})
    require(policy["schema_version"] == "mentor-rl-s2-release-policy-v2-natural-language"
            and policy["release_id"] == "s2_production_v2_nl_8k"
            and policy["source_release"] == {"path": SOURCE + "/manifest.json", "sha256": SOURCE_SHA256}
            and policy["submission_authorized"] is False and policy["training_ready"] is False,
            "unexpected natural-language release policy")
    require(policy["training"] == {
        "train_rows": 308920, "editable_s2_rows": 151904, "protected_s2_rows": 95232,
        "replay_rows": 61784, "stage_counts": EXPECTED_STAGES, "max_length": 8192,
        "truncation_allowed": False, "row_ids_and_order": "unchanged", "per_case_quotas": "unchanged"},
        "natural-language policy changed the frozen rows, quotas, mixture, or token limit")
    require(policy["mutation_policy"] == {
        "only_current_turn_assistant_thinking": True, "nonthinking_fields": "exactly_unchanged",
        "historical_thinking": "exactly_unchanged", "protected_and_replay_rows": "exact_raw_bytes",
        "held_out_files": "opaque_hash_and_copy_only", "semantic_changes_authorized": False,
        "metadata_lineage": "sidecars_only"}, "natural-language mutation scope changed")
    require(policy["reasoning"]["natural_language_only"] is True
            and policy["reasoning"]["json_fallback_allowed"] is False
            and policy["reasoning"]["llm_rewrites_applied"] is False
            and policy["reasoning"]["renderer"] == "runtime/world_model/s2_natural_language_v2.py"
            and policy["reasoning"]["independent_validator"] == "runtime/world_model/s2_natural_language_validation_v2.py",
            "the deterministic natural-language/no-fallback policy changed")
    previous_policy, _ = inputs.json(policy["supersedes"])
    require(policy["contrastive"]["pair_count"] == 640
            and policy["contrastive"]["deferred_cells"] == previous_policy["contrastive"]["deferred_cells"],
            "contrastive coverage or the authorized sole deferral changed")
    original, original_pin = inputs.json(policy["source_release"])
    require(original["production_id"] == "s2_production_v2_8k" and original["data_ready"] is True
            and original["build_id"] == sha256(encoded({k: v for k, v in original.items() if k != "build_id"})),
            "source release identity or readiness changed")
    source = inputs.path(SOURCE)
    require({p.name for p in source.iterdir()} == set(original["files"]) | set(original["sidecars"]) | {"manifest.json"},
            "source release artifact set changed")
    pins = [{"path": SOURCE + "/" + name, "sha256": entry["sha256"]}
            for name, entry in (original["files"] | original["sidecars"]).items()] + original["input_pins"]
    for number, pin in enumerate(pins, 1):
        inputs.verify(pin)
        if number % 250 == 0:
            progress(f"Verified {number}/{len(pins)} source/dependency pins")
    baseline, _ = inputs.json(original["baseline"])
    cases = {item["case_id"]: item["disposition"] for item in baseline["cases"]}
    require(Counter(cases.values()) == {"editable": 208, "protected": 186}, "retained case scope changed")
    tokenizer = baseline["tokenizer"]
    for name, identity in tokenizer["artifacts"].items():
        inputs.verify({"path": tokenizer["path"] + "/" + name, "sha256": identity})
    for name in (
        "runtime/world_model/s2_natural_language_corpus_v2.py", "runtime/world_model/s2_natural_language_v2.py",
        "runtime/world_model/s2_natural_language_validation_v2.py", "scripts/build_world_model_s2_natural_language.py",
        "runtime/world_model/s2_training_v2.py", "runtime/world_model/s2_production_adapter.py",
        "runtime/world_model/s2_production_identity.py", "runtime/world_model_training.py",
        "runtime/world_model/s2_contrastive_v2.py", "runtime/world_model/s2_case_specs_v2.json",
    ):
        inputs.read({"path": name})
    for path in sorted((root / "runtime/world_model").glob("s2_natural_language*.py")):
        inputs.read({"path": str(path)})
    review, _ = inputs.json({"path": SEMANTIC_REVIEW})
    require(review["schema_version"] == "mentor-rl-s2-natural-language-source-semantic-review-v2"
            and review["valid"] is True and review["named_boolean_fields_reviewed"] == 31
            and review["positional_boolean_fields_reviewed"] == 2 and review["unresolved_findings"] == [],
            "the source-backed English semantic review is incomplete")
    require(review["source_pins"] and review["grammar_pins"], "semantic review has no authenticated source/grammar scope")
    for pin in review["source_pins"] + review["grammar_pins"] + review["test_pins"] + [review["schema_inventory"]]:
        inputs.verify(pin)
    return inputs, policy, policy_pin, original, original_pin, baseline, cases, tokenizer


def _sidecars(inputs, source, staging, original, db, bundle):
    """Update current identities while retaining explicit original selection lineage."""
    from .s2_case_specs_v2 import fingerprint
    from .s2_contrastive_v2 import validate_pair
    def entry(row_id):
        value = db.execute("SELECT model,source_model,offset,length,check_offset,check_length FROM rows WHERE row_id=?", (row_id,)).fetchone()
        require(value is not None, "sidecar references an absent row")
        return value
    count = 0
    with (source / "selected_candidates.jsonl").open("rb") as old, (staging / "selected_candidates.jsonl").open("wb") as new:
        for raw in old:
            candidate = json.loads(raw)
            model, old_model, offset, length, check_offset, check_length = entry(candidate["row_id"])
            require(candidate["model_trace_sha256"] == old_model, "source selected candidate is detached")
            result = {"schema_version": "mentor-rl-s2-natural-language-selection-v2", "row_id": candidate["row_id"],
                      "case_id": candidate["case_id"], "family": candidate["family"], "disposition": candidate["disposition"],
                      "split": "train", "model_trace_sha256": model, "byte_offset": offset, "byte_length": length,
                      "check_byte_offset": check_offset, "check_byte_length": check_length,
                      "artifact": "train.jsonl", "check_artifact": "row_checks.jsonl", "source_candidate": candidate,
                      "source_candidate_sha256": sha256(raw)}
            new.write(encoded(result))
            count += 1
    require(count == EXPECTED_STAGES["S2"], "selected S2 sidecar count changed")
    pairs = []
    with (source / "contrastive_pairs.jsonl").open("rb") as old, (staging / "contrastive_pairs.jsonl").open("wb") as new, (staging / "train.jsonl").open("rb") as rows:
        for raw in old:
            pair = json.loads(raw)
            require(pair["pair_id"] == fingerprint({k: v for k, v in pair.items() if k != "pair_id"}), "source pair identity changed")
            actual, new_models = [], []
            for index, row_id in enumerate(pair["row_ids"]):
                model, old_model, offset, length, _, _ = entry(row_id)
                require(old_model == pair["model_trace_sha256"][index], "source pair endpoint identity changed")
                rows.seek(offset)
                actual.append(json.loads(rows.read(length)))
                new_models.append(model)
            result = validate_pair(*actual, pair, bundle)
            for key, value in result.items():
                if key not in ("pair_id", "model_trace_sha256"):
                    require(value == pair[key], "natural-language conversion changed a contrastive condition")
            require(result["model_trace_sha256"] == new_models, "updated contrastive endpoint hashes differ")
            result.update(schema_version="mentor-rl-s2-natural-language-contrastive-pairs-v2",
                          source_pair_id=pair["pair_id"], source_pair_sha256=sha256(raw),
                          source_constructor_validation={"native_constructor_reexecuted": pair["native_constructor_reexecuted"],
                                                        "anchor_source_replayed": pair["anchor_source_replayed"],
                                                        "scope": "authenticated_original_pair_only"})
            result.pop("pair_id", None)
            result["pair_id"] = fingerprint(result)
            new.write(encoded(result))
            pairs.append(result)
    require(len(pairs) == 640 and len({item["pair_id"] for item in pairs}) == 640, "contrastive pair count/identity changed")
    coverage = json.loads((source / "contrastive_coverage.json").read_bytes())
    counts = Counter((item["family"], item["dimension"]) for item in pairs)
    require(coverage["pair_count"] == 640 and all(counts[(cell["family"], cell["dimension"])] == cell["pairs"] for cell in coverage["cells"]),
            "contrastive coverage changed")
    for name in ("quotas.json", "contrastive_coverage.json", "branch_distributions.json", "selection.json"):
        shutil.copyfile(source / name, staging / name)
    (staging / "family_candidates.json").write_bytes(encoded({
        "schema_version": "mentor-rl-s2-natural-language-family-lineage-v2",
        "scope": "original_qualified_candidates_before_natural_language_conversion",
        "source_file": {"path": SOURCE + "/family_candidates.json", "sha256": original["sidecars"]["family_candidates.json"]["sha256"]},
        "source_candidates": json.loads((source / "family_candidates.json").read_bytes())}))


def build(root, *, output_dir=OUTPUT, policy_path=POLICY, workers=8, check=False, progress=print):
    require(type(workers) is int and 1 <= workers <= 8, "use between one and eight CPU workers")
    root = Path(root).resolve()
    inputs, policy, policy_pin, original, original_pin, baseline, cases, tokenizer = _pin_inputs(root, policy_path, progress)
    source, output = inputs.path(SOURCE), inputs.path(output_dir)
    require(output == root / OUTPUT and not output.is_symlink(), "natural-language publication destination changed")
    require(not check or output.is_dir(), "--check requires an existing immutable publication")
    held_out, held_out_proof = held_out_model_identities(inputs, baseline)
    bundle, _ = inputs.json({"path": "runtime/world_model/s2_case_specs_v2.json"})
    from scripts.assemble_world_model_s2_pairs_release import SentenceRepetition
    from .s2_natural_language_grammar_v2 import REASONING_RENDER_CONTRACT
    from .s2_natural_language_identity_v2 import IDENTITY_CONTRACT
    repetition = SentenceRepetition()
    counts, dispositions, per_case, tokens_by_family = Counter(), Counter(), Counter(), {}
    raw_before = {key: hashlib.sha256() for key in EXPECTED_DISPOSITIONS}
    raw_after = {key: hashlib.sha256() for key in EXPECTED_DISPOSITIONS}
    maximum, total, changed_turns = 0, 0, 0
    with tempfile.TemporaryDirectory(prefix="s2-nl-index-") as scratch, tempfile.TemporaryDirectory(prefix=".s2-nl-", dir=output.parent) as directory:
        staging = Path(directory)
        db = sqlite3.connect(str(Path(scratch) / "rows.sqlite"))
        db.execute("CREATE TABLE rows(row_id TEXT PRIMARY KEY,model TEXT UNIQUE,canonical_fact TEXT UNIQUE,source_model TEXT,offset INTEGER,length INTEGER,check_offset INTEGER,check_length INTEGER)")
        args = (str(inputs.path(tokenizer["path"])), original["contract_routes"], cases)
        with (staging / "train.jsonl").open("wb") as rows, (staging / "row_checks.jsonl").open("wb") as checks, (staging / "reasoning_facts.jsonl").open("wb") as facts:
            for raw, proof, factual in ordered_batches(source, workers, args):
                require(proof["source_index"] == total and proof["model_trace_sha256"] not in held_out
                        and proof["canonical_fact_trace_sha256"] not in held_out,
                        "row order or wire/canonical-fact cross-split separation changed")
                raw_check = encoded(proof)
                db.execute("INSERT INTO rows VALUES(?,?,?,?,?,?,?,?)", (proof["row_id"], proof["model_trace_sha256"],
                           proof["canonical_fact_trace_sha256"], proof["source_model_trace_sha256"], rows.tell(), len(raw), checks.tell(), len(raw_check)))
                rows.write(raw)
                checks.write(raw_check)
                if factual is not None:
                    facts.write(encoded(factual))
                stage, disposition = proof["stage"], proof["disposition"]
                counts[stage] += 1
                dispositions[disposition] += 1
                raw_before[disposition].update(bytes.fromhex(proof["source_raw_sha256"]))
                raw_after[disposition].update(bytes.fromhex(proof["output_raw_sha256"]))
                if stage == "S2":
                    per_case[proof["case_id"]] += 1
                    repetition.add(json.loads(raw))
                family = proof["case_id"].rsplit(".", 1)[0] if stage == "S2" else stage
                tokens_by_family[family] = max(tokens_by_family.get(family, 0), proof["tokens"])
                maximum = max(maximum, proof["tokens"])
                changed_turns += proof["thinking_turns_changed"]
                total += 1
                if total % 10000 == 0:
                    progress(f"Validated {total:,}/308,920 rows; max_tokens={maximum}")
        require(dict(counts) == EXPECTED_STAGES and dict(dispositions) == EXPECTED_DISPOSITIONS
                and dict(per_case) == original["per_case_quotas"], "stage mix, dispositions, or case quotas changed")
        for name in ("protected", "replay"):
            require(raw_before[name].digest() == raw_after[name].digest(), "protected/replay raw-row hash sequence changed")
        db.commit()
        _sidecars(inputs, source, staging, original, db, bundle)
        db.close()
        preservation = {"schema_version": "mentor-rl-s2-natural-language-preservation-v2", "rows": total,
            "tokenization_environment": tokenization_environment(),
            "stage_counts": dict(counts), "disposition_counts": dict(dispositions), "row_order_preserved": True,
            "row_ids_preserved": True, "nonthinking_fields_preserved": True, "historical_thinking_preserved": True,
            "raw_row_digest_sequences": {key: {"source": raw_before[key].hexdigest(), "output": raw_after[key].hexdigest()} for key in raw_before},
            "changed_thinking_turns": changed_turns, "all_output_rows_tokenized": True, "current_turn_loss_masks_checked": True,
            "max_tokens": maximum, "max_tokens_by_family": dict(sorted(tokens_by_family.items())), "truncation_applied": False}
        (staging / "preservation.json").write_bytes(encoded(preservation))
        (staging / "sentence_repetition.json").write_bytes(encoded(repetition.report()))
        files = {"train.jsonl": artifact(staging / "train.jsonl")}
        for split in ("validation", "test"):
            name = split + ".jsonl"
            shutil.copyfile(source / name, staging / name)
            files[name] = artifact(staging / name)
            require(files[name] == original["files"][name], "opaque held-out copy changed")
        sidecars = {path.name: artifact(path) for path in sorted(staging.iterdir()) if path.name not in files}
        manifest = {key: copy.deepcopy(original[key]) for key in (
            "baseline", "baseline_id", "budget", "case_entries", "catalog", "contract_routes", "excluded_case_ids",
            "panel_id", "per_case_quotas", "retained_cases", "scope", "trainer_interface", "replay")}
        manifest.update(schema_version=SCHEMA, production_id=policy["release_id"], source_release=original_pin,
            tokenization_environment=tokenization_environment(),
            source_semantic_review=inputs.json({"path": SEMANTIC_REVIEW})[1],
            release_policy=policy_pin, files=files, sidecars=sidecars, reasoning_render_contract=REASONING_RENDER_CONTRACT,
            reasoning_validation_route=RENDER_ROUTE,
            reasoning_scope="only_current_turn_assistant_thinking_of_151904_editable_S2_rows",
            source_validation_scope="authenticated_original_rows_and_source_proofs; old_JSON_grammar_not_claimed_for_NL",
            max_length=8192, max_tokens=original["max_tokens"] | {"train": maximum}, truncation_applied=False,
            ordering="exact_original_v2_row_order", data_ready=True, training_ready=False,
            submission_authorized=False, jobs_submitted=False, case_coverage_ready=True, production_export_allowed=True,
            training_handoff_status="new_dataset_identity_requires_separate_loader_and_training_preparation; prior_pinned_loaders_intentionally_reject_it",
            whole_trace_source_and_supervision_checked=True, duplicate_model_traces=0, unique_training_model_traces=total,
            duplicate_canonical_fact_traces=0, unique_canonical_fact_traces=total,
            identity_contract={"model_trace_sha256": "existing_wire_identity_for_compatibility",
                "canonical_fact_contract": IDENTITY_CONTRACT,
                "canonical_fact_trace_sha256": "actual_independently_decoded_NL_payloads_in_original_six_slot_representation_then_original_opaque_ID_normalizer",
                "scope": "semantic_fact_proof_identity_separate_from_new_wire_hash",
                "uniqueness_and_held_out_comparison": "both_wire_and_canonical_fact_identities",
                "canonical_fact_identity_matches_authenticated_source": True},
            cross_split_duplicate_model_traces=0, held_out_identity_comparison=held_out_proof, held_out_bodies_parsed=False,
            protected_rows_preserved=95232, replay_rows_preserved=61784, changed_reasoning_rows=151904,
            llm_rewrites_applied=False, regression_fitted=False,
            split_separation="Same row IDs/source groups and opaque held-out files; new model identities compared with frozen held-out hash receipts.",
            input_pins=sorted([{"path": inputs.name(path), "sha256": identity} for path, identity in inputs.verified.items()], key=lambda item: item["path"]))
        manifest["build_id"] = sha256(encoded(manifest))
        (staging / "manifest.json").write_bytes(encoded(manifest))
        inputs.assert_unchanged()
        publish(staging, output)
        if not check:
            for path in output.iterdir():
                path.chmod(0o444)
            output.chmod(0o555)
    return manifest
