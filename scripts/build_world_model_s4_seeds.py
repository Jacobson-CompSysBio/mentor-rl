#!/usr/bin/env python3
"""Build S4 question seeds on the context lattice.

  plan      order each split's eligible contexts round robin over network-count
            and PEN-family strata (S3 rule), mark the contexts that also build
            the vector questions, set the per-context caps, and shard them;
  generate  walk one shard's contexts (or the plan's pilot contexts) and write
            each context's seeds.jsonl and receipt.json under staging/<split>/;
  select    fill every type and stratum quota round robin over the contexts in
            plan order, and write <split>.jsonl with a coverage report.

Generation runs inside a one-node allocation (world_model_s4_walks.slurm);
every walk call is an srun step.
"""

import argparse
import json
import math
import os
import random
import socket
import subprocess
import sys
import traceback
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.world_model.s4 import seeds as seeds_module, walks as walks_module
from runtime.world_model.s4.seeds import BANDED, STRATA, TYPES, VECTOR, ContextSeeds, strata
from runtime.world_model.s4.walks import WalkRunner
from runtime.world_model.source_foundation import fingerprint, require, write_json
from runtime.world_model.sources import file_sha256
from scripts.build_context_dendrograms import SPLITS, open_lattice
from scripts.build_world_model_s3_corpus import registry_population, stratified_contexts


def stratum_quota(kind, split, quotas):
    """Seeds wanted per stratum: the band quota for banded types, else the type quota split evenly."""
    if kind in BANDED:
        return quotas["band"][split]
    return math.ceil(quotas["type"][split] / len(strata(kind)))


def eligible(lattice, split, cap):
    contexts = [row for row in lattice.contexts_in(split) if row["network_count"] <= cap]
    require(all(lattice.networks[name]["split"] in SPLITS[split] for row in contexts for name in row["pen_layers"]),
            f"A {split} context crosses a network holdout")
    return contexts


def plan(config_path, output):
    config = json.loads(config_path.read_text())
    draw = config["sampling"]
    lattice = open_lattice(config["lattice"])
    rng = random.Random(f"{draw['seed']}/s4-contexts")
    splits = {}
    for split in SPLITS:
        frames = stratified_contexts(eligible(lattice, split, draw["pen_layer_cap"]), lattice, rng)
        count = min(len(frames), math.ceil(draw["quotas"]["type"][split] * draw["context_overfill"] / draw["per_context"]))
        vectors = min(draw["vector_contexts"][split], count)
        caps = {}
        for kind in TYPES:
            hosts = vectors if kind in VECTOR else count  # vector types are built only on vector contexts
            # Types whose strata are rare on a context (min_caps) keep more seeds per context and get more proposals.
            caps[kind] = max(draw["min_caps"].get(kind, 0),
                             math.ceil(stratum_quota(kind, split, draw["quotas"]) * draw["context_overfill"] / hosts))
        splits[split] = {"eligible": len(frames), "caps": caps, "contexts": [
            {"multiplex_id": context["multiplex_id"], "stratum": list(stratum), "stratum_population": population,
             "vectors": index < vectors, "network_count": context["network_count"], "num_genes": context["num_genes"]}
            for index, (context, stratum, population) in enumerate(frames[:count])]}
    # Interleave splits so every shard mixes them, and spread the slower vector contexts evenly.
    work = sorted(((split, index) for split, info in splits.items() for index in range(len(info["contexts"]))),
                  key=lambda item: (not splits[item[0]]["contexts"][item[1]]["vectors"], item[1], item[0]))
    for position, (split, index) in enumerate(work):
        splits[split]["contexts"][index]["shard"] = position % draw["shards"]
    pilot = [("train", 0), ("train", len(splits["train"]["contexts"]) - 1),
             ("validation", 0), ("test", len(splits["test"]["contexts"]) - 1)]
    result = {"config": str(config_path.relative_to(ROOT)), "config_sha256": file_sha256(config_path),
              "lattice": config["lattice"], "shards": draw["shards"], "splits": splits,
              "pilot": [{"split": split, "index": index} for split, index in pilot]}
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "plan.json", result)
    return {split: {"contexts": len(info["contexts"]), "eligible": info["eligible"],
                    "vector_contexts": sum(row["vectors"] for row in info["contexts"])} for split, info in splits.items()}


def load_plan(config_path, plan_path):
    config = json.loads(config_path.read_text())
    plan_data = json.loads(plan_path.read_text())
    require(plan_data["config_sha256"] == file_sha256(config_path), "The S4 config changed after planning")
    return config, plan_data


def context_dir(staging, split, multiplex_id):
    return staging / split / multiplex_id.replace("/", "_")


def generate(config_path, plan_path, staging, scratch, shard=None, pilot=False):
    config, plan_data = load_plan(config_path, plan_path)
    draw = config["sampling"]
    lattice = open_lattice(config["lattice"])
    store = lattice.store
    outside = sorted(registry_population(config["registry"]["gene_population"]) - set(store.genes))
    work = ([(item["split"], plan_data["splits"][item["split"]]["contexts"][item["index"]]) for item in plan_data["pilot"]]
            if pilot else [(split, row) for split, info in plan_data["splits"].items() for row in info["contexts"]
                           if row["shard"] == shard])
    code = [Path(module.__file__).resolve() for module in (seeds_module, walks_module)]
    sources = {"code_sha256": {str(path.relative_to(ROOT)): file_sha256(path) for path in code}}
    errors = []
    for split, row in work:
        cid = row["multiplex_id"]
        output = context_dir(staging, split, cid)
        if (output / "receipt.json").is_file():
            print(f"Already built {split}/{cid}", flush=True)
            continue
        context = lattice.contexts[cid, split]
        rng = np.random.default_rng(int(fingerprint([draw["seed"], split, cid])[:16], 16))
        start = monotonic()
        try:
            with TemporaryDirectory(prefix="s4-seeds-", dir=scratch) as tmp:
                work_dir = Path(tmp)
                (work_dir / "context").mkdir()
                runner = WalkRunner(config["walk"], store, context, work_dir / "context")

                def partner():
                    # Another context of the same split, for S4.7.2's context stratum.
                    others = [other for other in eligible(lattice, split, draw["pen_layer_cap"]) if other["multiplex_id"] != cid]
                    if not others:
                        return None
                    other = others[int(rng.integers(len(others)))]
                    (work_dir / "partner").mkdir()
                    return other, WalkRunner(config["walk"], store, other, work_dir / "partner")

                builder = ContextSeeds(runner, context, split, config, plan_data["splits"][split]["caps"], rng,
                                       vectors=row["vectors"], outside=outside, partner=partner)
                seeds = builder.build()
            output.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".seeds-", dir=output.parent) as staged:
                stage = Path(staged)
                with (stage / "seeds.jsonl").open("w", encoding="utf-8") as handle:
                    for seed in seeds:
                        handle.write(json.dumps(seed, sort_keys=True, allow_nan=False) + "\n")
                counts = Counter(f"{seed['type']}/{seed['stratum']}" for seed in seeds)
                write_json(stage / "receipt.json", {
                    "multiplex_id": cid, "split": split, "vectors": row["vectors"], "num_genes": context["num_genes"],
                    "network_count": context["network_count"], "seeds": len(seeds), "seeds_sha256": file_sha256(stage / "seeds.jsonl"),
                    "counts": dict(sorted(counts.items())),
                    "rejected": {f"{kind}/{reason}": n for (kind, reason), n in sorted(builder.rejected.items())},
                    "calls": builder.calls, "checks": builder.checks, "seconds": round(monotonic() - start, 1),
                    "partner": builder.partner_context[0]["multiplex_id"] if builder.partner_context else None,
                    "config_sha256": plan_data["config_sha256"], "plan_sha256": file_sha256(plan_path), **sources,
                    "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                    "job_id": os.environ.get("SLURM_JOB_ID"), "hostname": socket.gethostname()})
                stage.rename(output)
            print(f"Built {split}/{cid}: {len(seeds)} seeds in {monotonic() - start:.0f}s", flush=True)
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            print(f"Failed {split}/{cid}: {error!r}\n{traceback.format_exc()}", file=sys.stderr, flush=True)
            errors.append(f"{split}/{cid}")
    require(not errors, f"Seed generation failed: {errors}")


def select(config_path, plan_path, staging, output, allow_short=False):
    """Round robin over contexts in plan order, one seed per type and stratum per pass, until each quota is met."""
    config, plan_data = load_plan(config_path, plan_path)
    quotas = config["sampling"]["quotas"]
    output.mkdir(parents=True, exist_ok=True)
    report = {}
    for split, info in plan_data["splits"].items():
        pools = defaultdict(list)  # (type, stratum) -> per-context seed lists in plan order
        built = 0
        for row in info["contexts"]:
            path = context_dir(staging, split, row["multiplex_id"])
            if not (path / "receipt.json").is_file():
                continue
            receipt = json.loads((path / "receipt.json").read_text())
            require(receipt["config_sha256"] == plan_data["config_sha256"]
                    and file_sha256(path / "seeds.jsonl") == receipt["seeds_sha256"], f"Stale seeds: {path}")
            built += 1
            by_stratum = defaultdict(list)
            for line in (path / "seeds.jsonl").open(encoding="utf-8"):
                seed = json.loads(line)
                by_stratum[seed["type"], seed["stratum"]].append(seed)
            for key, seeds in by_stratum.items():
                pools[key].append(seeds)
        chosen, coverage, short = [], {}, {}
        for kind in TYPES:
            for stratum in STRATA.get(kind, ("all",)):
                quota = stratum_quota(kind, split, quotas)
                queues = [list(seeds) for seeds in pools[kind, stratum]]
                picked = []
                while len(picked) < quota and any(queues):
                    for queue in queues:
                        if queue and len(picked) < quota:
                            picked.append(queue.pop(0))
                chosen += picked
                coverage[f"{kind}/{stratum}"] = {"seeds": len(picked), "quota": quota,
                                                 "contexts": len({seed["multiplex_id"] for seed in picked}),
                                                 "available": sum(map(len, pools[kind, stratum]))}
                if len(picked) < quota:
                    short[f"{kind}/{stratum}"] = quota - len(picked)
        require(allow_short or not short, f"{split} quotas are short: {short}")
        with (output / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for seed in chosen:
                handle.write(json.dumps(seed, sort_keys=True) + "\n")
        report[split] = {"contexts_built": built, "contexts_planned": len(info["contexts"]), "seeds": len(chosen),
                         "short": short, "coverage": coverage}
    write_json(output / "coverage.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    planning = sub.add_parser("plan")
    planning.add_argument("config", type=Path)
    planning.add_argument("output", type=Path)
    generation = sub.add_parser("generate")
    generation.add_argument("config", type=Path)
    generation.add_argument("plan", type=Path)
    generation.add_argument("staging", type=Path)
    generation.add_argument("--shard", type=int, default=os.environ.get("SLURM_ARRAY_TASK_ID"),
                            help="Default: the Slurm array task ID")
    generation.add_argument("--pilot", action="store_true", help="Build the plan's pilot contexts")
    generation.add_argument("--scratch", type=Path, default=Path(os.environ.get("S4_SCRATCH", "/tmp")))
    selection = sub.add_parser("select")
    selection.add_argument("config", type=Path)
    selection.add_argument("plan", type=Path)
    selection.add_argument("staging", type=Path)
    selection.add_argument("output", type=Path)
    selection.add_argument("--allow-short", action="store_true", help="Write what is available (pilots)")
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(plan(args.config.resolve(), args.output), indent=1))
    elif args.command == "generate":
        require(args.pilot != (args.shard is not None), "Give --shard or --pilot")
        generate(args.config.resolve(), args.plan, args.staging, args.scratch, args.shard, args.pilot)
    else:
        report = select(args.config.resolve(), args.plan, args.staging, args.output, args.allow_short)
        print(json.dumps({split: {key: value for key, value in info.items() if key != "coverage"}
                          for split, info in report.items()}, indent=1))


if __name__ == "__main__":
    main()
