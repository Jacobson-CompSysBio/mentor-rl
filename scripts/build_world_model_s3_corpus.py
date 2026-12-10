#!/usr/bin/env python3
"""Build the split-specific S3 corpus and answer-separated exact replay panel."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.world_model.s2_3_tokens import load_tokenizer
from runtime.world_model.s2_production_adapter import evaluation_target, tools_sha256
from runtime.world_model.s3 import sampling as sampling_module
from runtime.world_model.s3.contract import CONTRACT_VERSION, SYSTEM_PROMPT
from runtime.world_model.s3.sampling import CASES, ContextSampler, small_clades, subject_split
from runtime.world_model.s3.traces import ROW_SCHEMA, TOOL_DEFINITIONS, render_bridge, render_path
from runtime.world_model.s3.verification import check_row
from runtime.world_model.source_foundation import fingerprint, require, write_json
from runtime.world_model.sources import file_sha256, read_dendrogram
from scripts.audit_world_model_s2_gold_budgets_v3 import LIMITS, measure_row
from scripts.build_context_dendrograms import SPLITS, open_lattice
from scripts.build_world_model_s2_generation_bundle import (
    EVALUATION_CONTRACT, GENERATION_BUNDLE_SCHEMA_VERSION, TOOL_FIXTURE_SCHEMA_VERSION,
    _tool_fixture, _validate_question,
)
from scripts.evaluate_world_model_s2 import (
    PUBLIC_METADATA_KEYS, SCORED_TARGET_KEYS, load_predictions, score_s2_record, stable_sha256,
)


def jsonl(path, rows, mode=0o640):
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    path.chmod(mode)


def registry_data(pin):
    source = ROOT / pin["path"]
    require(file_sha256(source) == pin["sha256"], "Ensembl registry cache changed")
    queries = defaultdict(set)
    spelling = {}
    for key, hits in json.loads(source.read_text()).items():
        kind, _, query = key.partition("::")
        if kind not in {"symbol", "alias"} or not query:
            continue
        for hit in hits or []:
            if hit.get("taxid") != 9606 or not hit.get("symbol"):
                continue
            entries = hit.get("ensembl", [])
            for entry in entries if isinstance(entries, list) else [entries]:
                identifiers = entry.get("gene", [])
                for gene in identifiers if isinstance(identifiers, list) else [identifiers]:
                    queries[query.casefold()].add((gene, hit["symbol"]))
                    spelling[query.casefold()] = query
    by_query = {key: next(iter(items)) for key, items in queries.items() if len(items) == 1}
    by_gene = defaultdict(list)
    for key, (gene, symbol) in sorted(by_query.items()):
        by_gene[gene].append((spelling[key], symbol))
    return by_query, by_gene


def registry_population(pin):
    source = ROOT / pin["path"]
    require(file_sha256(source) == pin["sha256"], "Ensembl population catalog changed")
    with source.open() as handle:
        return frozenset(row["gene_id"] for row in map(json.loads, handle) if row["in_registry"])


class TreeCatalog:
    def __init__(self, directory, config, *, pilot=False):
        self.directory = directory
        plan = directory / "plan.json"
        manifest_path = directory / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            index = directory / "views.jsonl"
            require(manifest["lattice"] == config["lattice"] and manifest["method"] == config["dendrogram"]
                    and manifest["plan_sha256"] == file_sha256(plan) and manifest["views_sha256"] == file_sha256(index),
                    "Dendrogram view index differs from the pinned lattice plan")
            self.views = {(row["split"], row["multiplex_id"]): row for row in map(json.loads, index.open())}
        else:
            require(pilot, "S3.5 generation requires a complete dendrogram view index")
            draft = json.loads(plan.read_text())
            self.views = {}
            for row in draft["views"]:
                receipt = self.tree_path(row).parent / "receipt.json"
                if receipt.exists():
                    self.views[(row["split"], row["multiplex_id"])] = row | {
                        "tree_sha256": json.loads(receipt.read_text())["sha256"]}

    def tree_path(self, row):
        return self.directory / "trees" / row["tree_id"] / "dendrogram.tsv"

    def clades(self, context, bounds):
        record = self.views[(context["split"], context["multiplex_id"])]
        path = self.tree_path(record)
        require(record["graph_version"] == context["graph_version"] and file_sha256(path) == record["tree_sha256"],
                "Clade evidence is not from the selected graph version")
        return small_clades(read_dendrogram(path), *bounds), record


def stratified_contexts(contexts, lattice, rng):
    strata = defaultdict(list)
    for context in contexts:
        n = context["network_count"]
        size = next(bound for bound in (1, 2, 5, 10, 20, 40, 60) if n <= bound)
        families = tuple(sorted({lattice.store.layers[layer]["family"] for layer in context["pen_layers"]}))
        strata[size, families].append(context)
    order = sorted(strata)
    rng.shuffle(order)
    for stratum in order:
        rng.shuffle(strata[stratum])
    frames = []
    while any(strata.values()):
        for stratum in order:
            population = len(strata[stratum])
            if population:
                frames.append((strata[stratum].pop(), stratum, population))
    return frames


def load_parent(config):
    source = config["extends"]
    path = ROOT / source["manifest"]
    require(file_sha256(path) == source["sha256"], "Parent corpus manifest changed")
    manifest = json.loads(path.read_text())
    recipe = ROOT / source["config"]
    require(file_sha256(recipe) == manifest["config_sha256"], "Parent corpus recipe changed")
    previous = json.loads(recipe.read_text())
    require(all(previous[key] == config[key] for key in
                ("lattice", "registry", "tokenizer_manifest", "gold_examples", "dendrogram")),
            "Training expansion must use the parent's graph, registry, tokenizer and evaluator inputs")
    before, after = previous["sampling"], config["sampling"]
    quotas = after["rows_per_case"]
    original = before["rows_per_case"]
    require(all(before[key] == after[key] for key in before if key not in {"rows_per_case", "max_proposals_per_case"})
            and quotas["train"] > original["train"]
            and all(quotas[split] == original[split] for split in SPLITS if split != "train"),
            "Training expansion must preserve the parent sampling frame and held-out quotas")
    return manifest, recipe


def read_case(staging, case, split, config_sha256, expected):
    case_dir = staging / split / case
    receipt = json.loads((case_dir / "receipt.json").read_text())
    data = case_dir / "rows.jsonl"
    require(receipt["case"] == case and receipt["split"] == split
            and receipt["config_sha256"] == config_sha256 and not receipt["pilot"]
            and receipt["rows"] == expected and file_sha256(data) == receipt["rows_sha256"],
            f"Case receipt does not match this production recipe: {split}/{case}")
    with data.open() as handle:
        rows = list(map(json.loads, handle))
    require(len(rows) == expected, f"Case row count differs from its receipt: {split}/{case}")
    return receipt, rows


def generate(config_path, staging, dendrograms, case, split, pilot_limit=None):
    config = json.loads(config_path.read_text())
    selection = config["sampling"]
    lattice = open_lattice(config["lattice"])
    registry, lexicon = registry_data(config["registry"])
    population = registry_population(config["registry"]["gene_population"]) if case == "S3.1.5" else ()
    pin = json.loads((ROOT / config["tokenizer_manifest"]).read_text())["tokenizer"]
    tokenizer = load_tokenizer(pin)
    bridge = case.startswith("S3.5.")
    trees = TreeCatalog(dendrograms, config, pilot=pilot_limit is not None) if bridge else None
    contexts = [row for row in lattice.contexts_in(split) if row["network_count"] <= selection["pen_layer_cap"]
                and (not bridge or (split, row["multiplex_id"]) in trees.views)]
    require(contexts, f"No eligible {split} context inputs for {case}")
    require(all(lattice.networks[name]["split"] in SPLITS[split] for row in contexts for name in row["pen_layers"]),
            "The selected sampling frames cross a network holdout")
    rng = random.Random(f"{selection['seed']}/{split}/{case}")
    limit = pilot_limit if pilot_limit is not None else selection["rows_per_case"][split]
    proposals, rows, rejected, stratified_hops, target_populations = 0, [], Counter(), Counter(), Counter()
    contexts_used, units = Counter(), set()
    max_tokens = maximum_calls = 0
    inherited = {}
    if "extends" in config:
        require(split == "train" and pilot_limit is None, "A training expansion generates production training cases")
        parent, _ = load_parent(config)
        source = config["extends"]
        coverage = (ROOT / source["manifest"]).with_name("train_coverage.json")
        require(file_sha256(coverage) == source["train_coverage_sha256"], "Parent training coverage changed")
        parent_count = parent["sampling"]["rows_per_case"][split]
        inherited, rows = read_case(ROOT / source["staging"], case, split, parent["config_sha256"], parent_count)
        require(inherited == next(item for item in json.loads(coverage.read_text()) if item["case"] == case),
                f"Parent training case does not match the published coverage: {case}")
        contexts_used.update(row["metadata"]["multiplex_id"] for row in rows)
        units.update(row["metadata"]["split_unit"] for row in rows)
        require(len(units) == parent_count, f"Repeated source subjects in the parent training case: {case}")
        for stratum in inherited["hop_strata"]:
            key = stratum["families"], stratum["hops"]
            stratified_hops[key] += stratum["rows"]
            target_populations[key] += stratum["candidate_targets_from_drawn_anchors"]
        max_tokens, maximum_calls = inherited["max_tokens"], inherited["max_tool_calls"]
        rng.seed(f"{selection['seed']}/{split}/{case}/{source['sha256']}")
    maximum = selection["max_proposals_per_case"]
    for allowance in (1, 2, 4, limit):
        if len(rows) == limit or proposals >= maximum:
            break
        eligible = [context for context in contexts if contexts_used[context["multiplex_id"]] < allowance]
        for context, stratum, remaining in stratified_contexts(eligible, lattice, rng):
            if len(rows) == limit or proposals >= maximum:
                break
            ctx = context["multiplex_id"]
            view = lattice.view(ctx, split)
            sampler = ContextSampler(view, split, selection, rng, stratified_hops, population)
            clades, tree = trees.clades(context, selection["clade_size"]) if bridge else (None, None)
            for _ in range(min(32 if bridge else 6, maximum - proposals)):
                proposals += 1
                coordinate = sampler.bridge_case(case, clades) if bridge else sampler.path_case(case)
                if coordinate is None:
                    rejected["subtype_or_split"] += 1
                    continue
                subjects = [tuple(group) for group in coordinate["clusters"]] if bridge else coordinate["pair"]
                unit, assigned = subject_split(ctx, subjects, selection)
                require(assigned == split, "Sampling crossed the assigned subject split")
                if unit in units:
                    rejected["duplicate_subject"] += 1
                    continue
                meta = {"split": split, "multiplex_id": ctx, "graph_version": view.graph_version,
                        "lattice_context": {key: context[key] for key in ("anatomy", "cell_type", "subtype", "pen_layers")},
                        "ensembl_release": config["registry"]["ensembl_release"], "scope": coordinate["scope"],
                        "source_subjects": subjects, "sampling": coordinate["sampling"] |
                        {"context_stratum": stratum, "conditional_context_draw_probability": 1 / remaining}}
                if bridge:
                    meta.update(dendrogram=tree, clade_node_ids=coordinate["clade_node_ids"])
                    row = render_bridge(sampler, case, coordinate, unit, meta)
                else:
                    row = render_path(sampler, case, coordinate, unit, meta, lexicon)
                budget = measure_row({**row, "metadata": {**row["metadata"], "split": "train"}}, tokenizer)
                if budget["violations"]:
                    rejected.update(budget["violations"])
                    continue
                check_row(row, sampler.tools, registry)
                hops = coordinate["sampling"]
                if "scope_families" in hops:
                    stratified_hops[hops["scope_families"], hops["hop_stratum"]] += 1
                max_tokens = max(max_tokens, budget["training_tokens"])
                maximum_calls = max(maximum_calls, sum(turn["kind"] == "call" for turn in budget["turns"]))
                row["metadata"]["training_tokens"] = budget["training_tokens"]
                units.add(unit)
                rows.append(row)
                contexts_used[ctx] += 1
                break
            target_populations.update(sampler.target_populations)
    require(len(rows) == limit, f"{split}/{case} filled {len(rows)} of {limit} after {proposals} proposals {dict(rejected)}")
    output = staging / split / case
    output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    require(not output.exists(), f"Case already built: {output}")
    with TemporaryDirectory(prefix=f".{case}-", dir=output.parent) as tmp:
        stage = Path(tmp)
        jsonl(stage / "rows.jsonl", rows, mode=0o600)
        receipt = {"case": case, "split": split, "rows": len(rows), "proposals": proposals, "rejections": dict(rejected),
                   "source_views": len(contexts), "distinct_views": len(contexts_used), "max_tokens": max_tokens,
                   "max_tool_calls": maximum_calls, "rows_sha256": file_sha256(stage / "rows.jsonl"),
                   "config_sha256": file_sha256(config_path), "pilot": pilot_limit is not None,
                   "sampler_sha256": file_sha256(Path(sampling_module.__file__)),
                   "hop_strata": [{"families": family, "hops": hop, "rows": stratified_hops[family, hop],
                                   "candidate_targets_from_drawn_anchors": n}
                                  for (family, hop), n in target_populations.items()]}
        if inherited:
            receipt.update(inherited_rows=inherited["rows"], added_rows=len(rows) - inherited["rows"],
                           inherited_rows_sha256=inherited["rows_sha256"])
        write_json(stage / "receipt.json", receipt)
        stage.rename(output)
    return receipt


def cases_in(staging, config_path, split):
    config = json.loads(config_path.read_text())
    expected = config["sampling"]["rows_per_case"][split]
    config_sha256 = file_sha256(config_path)
    for case in CASES:
        yield read_case(staging, case, split, config_sha256, expected)


def create_evaluator(output, config, test):
    output.mkdir()
    questions, answers, fixtures = [], [], []
    route = {"contract_version": CONTRACT_VERSION, "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
             "tools_sha256": tools_sha256(TOOL_DEFINITIONS)}
    routes = {f"S3.{family}": route for family in range(1, 6)}
    for row in test:
        metadata = row["metadata"]
        question = {"row_id": row["row_id"], "messages": row["messages"][:3], "tools": row["tools"],
                    "metadata": {key: metadata[key] for key in sorted(PUBLIC_METADATA_KEYS)}}
        _validate_question(question, routes)
        answer = {"row_id": row["row_id"], "scoring_metadata": {key: metadata[key] for key in
                  ("question_family", "catalog_case_id")}, "target": evaluation_target(row)}
        questions.append(question)
        answers.append(answer)
        fixtures.append(_tool_fixture(answer, question))
    qpath, apath, fpath = (output / name for name in ("questions.jsonl", "answer_key.jsonl", "tool_fixtures.jsonl"))
    jsonl(qpath, questions)
    jsonl(apath, answers, mode=0o600)
    jsonl(fpath, fixtures, mode=0o600)
    counts = dict(Counter(row["metadata"]["question_family"] for row in questions))
    ids = stable_sha256([row["row_id"] for row in questions])
    panel_id = fingerprint([file_sha256(qpath), file_sha256(apath)])
    evaluator = {"schema_version": "mentor-rl-s3-evaluator-v1", "dataset_id": config["corpus_id"],
                 "record_count": len(questions), "record_ids_sha256": ids, "test_panel_id": panel_id,
                 "questions_sha256": file_sha256(qpath), "answer_key_sha256": file_sha256(apath),
                 "contract_routes": routes, "target_fields": list(SCORED_TARGET_KEYS), "family_counts": counts}
    write_json(output / "evaluator.json", evaluator)
    bundle = {"schema_version": GENERATION_BUNDLE_SCHEMA_VERSION, "dataset_id": config["corpus_id"],
              "evaluation_contract": EVALUATION_CONTRACT, "test_panel_id": panel_id, "record_count": len(questions),
              "record_ids_sha256": ids, "family_counts": counts, "contract_routes": routes,
              "source_evaluator_manifest_sha256": file_sha256(output / "evaluator.json"),
              "source_questions_sha256": evaluator["questions_sha256"], "source_answer_key_sha256": evaluator["answer_key_sha256"],
              "questions_sha256": evaluator["questions_sha256"], "tool_fixtures_sha256": file_sha256(fpath),
              "tool_fixture_schema_version": TOOL_FIXTURE_SCHEMA_VERSION,
              "maximum_tool_calls": max(len(fixture["steps"]) for fixture in fixtures), "native_transcript": True,
              "reads_private_answer_keys": False, "tool_fixtures_contain_final_targets": False}
    write_json(output / "manifest.json", bundle | {"bundle_sha256": stable_sha256(bundle)})
    return evaluator


def assemble(config_path, staging, output):
    config = json.loads(config_path.read_text())
    parent = load_parent(config) if "extends" in config else None
    require(not output.exists(), f"Corpus already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as tmp:
        stage = Path(tmp)
        seen_ids, seen_units, splits = set(), {}, {}
        for split in SPLITS:
            split_rows, receipts = [], []
            case_staging, case_config = staging, config_path
            if parent and split != "train":
                case_staging, case_config = ROOT / config["extends"]["staging"], parent[1]
            for receipt, rows in cases_in(case_staging, case_config, split):
                receipts.append(receipt)
                for row in rows:
                    meta = row["metadata"]
                    require(meta["split"] == split and row["row_id"] not in seen_ids, "A row leaked across splits")
                    unit = meta["split_unit"]
                    require(seen_units.setdefault(unit, split) == split, "A source subject leaked across splits")
                    seen_ids.add(row["row_id"])
                    split_rows.append(row)
            split_rows.sort(key=lambda row: fingerprint([config["sampling"]["seed"], row["row_id"]]))
            info = {"rows": len(split_rows), "max_tokens": max(row["metadata"]["training_tokens"] for row in split_rows),
                    "cases": len(receipts), "distinct_contexts": len({row["metadata"]["multiplex_id"] for row in split_rows}),
                    "distinct_units": len({row["metadata"]["split_unit"] for row in split_rows}),
                    "identifier_forms": dict(Counter(row["metadata"]["identifier_form"] for row in split_rows))}
            if split == "test":
                info |= {"private_answer_key": "evaluation/answer_key.jsonl",
                         "evaluator": create_evaluator(stage / "evaluation", config, split_rows)}
            else:
                path = stage / f"{split}.jsonl"
                jsonl(path, split_rows)
                info.update(path=path.name, sha256=file_sha256(path))
            if parent and split != "train":
                original = parent[0]["splits"][split]
                if split == "validation":
                    require(info == original, "Expansion changed the published validation split")
                else:
                    original_id = original["evaluator"]["dataset_id"]
                    inherited_test = info | {"evaluator": info["evaluator"] | {"dataset_id": original_id}}
                    require(inherited_test == original, "Expansion changed the sealed test panel")
            splits[split] = info
            write_json(stage / f"{split}_coverage.json", receipts)
        manifest = {"schema_version": "mentor-rl-s3-production-corpus-v1", "corpus_id": config["corpus_id"],
                    "row_schema_version": ROW_SCHEMA, "config_sha256": file_sha256(config_path),
                    "lattice": config["lattice"], "registry": config["registry"], "gold_examples": config["gold_examples"],
                    "limits": LIMITS, "splits": splits,
                    "sampling": config["sampling"] | {
                        "context_selection": "Round robin over network-count and PEN-family strata with seeded permutations",
                        "subject_selection": "Subject split fixed before acceptance. Rebalanced native reachable hop strata and predicates",
                        "scope_restrictions": "One to sixty PEN networks for corpus sampling. Trees cover all frozen views",
                        "symbol_restrictions": "Unique exact symbol or alias cache matches when a question can begin with lookup",
                        "bridge_membership": "Whole clades from the split-local tree, with scope exclusions from the native graph"}}
        if parent:
            manifest["extends"] = config["extends"]
        write_json(stage / "manifest.json", manifest)
        stage.rename(output)
    return manifest


def score_generation(evaluation, predictions_path, generation_manifest):
    evaluator_path = evaluation / "evaluator.json"
    evaluator = json.loads(evaluator_path.read_text())
    require(evaluator["schema_version"] == "mentor-rl-s3-evaluator-v1", "Wrong evaluator schema")
    qpath, apath = evaluation / "questions.jsonl", evaluation / "answer_key.jsonl"
    require(file_sha256(qpath) == evaluator["questions_sha256"] and file_sha256(apath) == evaluator["answer_key_sha256"]
            and (apath.stat().st_mode & 0o077) == 0, "S3 evaluator artifacts changed")
    questions = {row["row_id"]: row["metadata"] for row in map(json.loads, qpath.open())}
    answers = {row["row_id"]: row for row in map(json.loads, apath.open())}
    require(questions.keys() == answers.keys() and len(questions) == evaluator["record_count"], "S3 panel is incomplete")
    _, predictions = load_predictions(predictions_path, generation_manifest, expected_record_ids=set(questions),
                                     expected_test_panel_id=evaluator["test_panel_id"],
                                     expected_evaluator_manifest_sha256=file_sha256(evaluator_path))
    scores = [score_s2_record(questions[key], answers[key], predictions[key]) for key in questions]
    totals, correct = Counter(row["question_family"] for row in scores), Counter(
        row["question_family"] for row in scores if row["structured_accuracy"])
    return {"record_count": len(scores), "structured_accuracy": sum(correct.values()) / len(scores),
            "families": {key: {"rows": total, "correct": correct[key], "structured_accuracy": correct[key] / total}
                         for key, total in sorted(totals.items())}, "records": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    generation = sub.add_parser("generate")
    generation.add_argument("config", type=Path)
    generation.add_argument("staging", type=Path)
    generation.add_argument("dendrograms", type=Path)
    generation.add_argument("index", type=int)
    generation.add_argument("--bridges", action="store_true")
    generation.add_argument("--pilot-rows", type=int)
    generation.add_argument("--workers", type=int, default=1,
                            help="Generate every case assigned to this rank when greater than one")
    assembly = sub.add_parser("assemble")
    assembly.add_argument("config", type=Path)
    assembly.add_argument("staging", type=Path)
    assembly.add_argument("output", type=Path)
    score = sub.add_parser("score")
    score.add_argument("evaluation", type=Path)
    score.add_argument("predictions", type=Path)
    score.add_argument("generation_manifest", type=Path)
    score.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.command == "generate":
        cases = [case for case in CASES if case.startswith("S3.5.") == args.bridges]
        config = json.loads(args.config.read_text())
        splits = ("train",) if "extends" in config else SPLITS
        work = [(split, case) for split in splits for case in cases]
        if args.workers > 1:
            # Interleave case types and splits to spread the more expensive scopes across workers.
            random.Random("s3-corpus-workers").shuffle(work)
            work = work[args.index::args.workers]
        else:
            work = [work[args.index]]
        errors = []
        for split, case in work:
            if (args.staging / split / case / "receipt.json").is_file():
                print(f"Already built {split}/{case}", flush=True)
                continue
            try:
                result = generate(args.config, args.staging, args.dendrograms, case, split, args.pilot_rows)
                print(json.dumps(result), flush=True)
            except (OSError, ValueError) as error:
                print(f"{split}/{case}: {error}", file=sys.stderr, flush=True)
                errors.append(f"{split}/{case}")
        require(not errors, f"Case generation failed: {errors}")
    elif args.command == "assemble":
        print(json.dumps(assemble(args.config, args.staging, args.output), indent=2))
    else:
        write_json(args.output, score_generation(args.evaluation, args.predictions, args.generation_manifest))


if __name__ == "__main__":
    main()
