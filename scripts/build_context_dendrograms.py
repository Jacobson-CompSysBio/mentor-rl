#!/usr/bin/env python3
"""Plan, materialize, and verify MENTOR-EV dendrograms for the frozen lattice."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.world_model.context_lattice import ContextLattice
from runtime.world_model.source_foundation import fingerprint, require, write_json, write_jsonl
from runtime.world_model.sources import file_sha256, read_dendrogram


SPLITS = {"train": {"train"}, "validation": {"train", "validation"},
          "test": {"train", "validation", "test"}}
RECIPE = ("scripts/build_context_dendrograms.py", "scripts/cluster_context_distances.R",
          "world_model_s3_dendrograms.slurm", "runtime/world_model/context_lattice.py",
          "runtime/world_model/sources.py")


def open_lattice(pin):
    manifest = ROOT / pin["path"]
    require(file_sha256(manifest) == pin["sha256"], "Lattice manifest changed")
    lattice = ContextLattice(manifest.parent)
    for entry, digest in lattice.manifest["files"].items():
        require(file_sha256(lattice.directory / entry) == digest, f"Lattice catalog changed: {entry}")
    return lattice


def make_plan(config, output):
    lattice = open_lattice(config["lattice"])
    method = config["dendrogram"]
    program = Path(method["rwr_program"])
    require(file_sha256(program) == method["rwr_sha256"], "RWR executable changed")
    trees, views = {}, []
    for context in lattice.contexts.values():
        split = context["split"]
        pen = context["pen_layers"]
        allowed = SPLITS[split]
        require(all(lattice.networks[layer]["split"] in allowed for layer in pen),
                f"Holdout boundary changed for {split}/{context['multiplex_id']}")
        layers = [name for name in lattice.store.layers if name in context["backbone_layers"] or name in pen]
        tree_id = fingerprint([lattice.store.manifest_sha256, layers, method])
        trees.setdefault(tree_id, {"pen_layers": pen, "layers": layers, "num_genes": context["num_genes"]})
        views.append({key: context[key] for key in ("split", "multiplex_id", "graph_version", "num_genes")} |
                     {"tree_id": tree_id})

    def cost(tree_id):
        tree = trees[tree_id]
        n = tree["num_genes"]
        edges = sum(lattice.store.layers[name]["edge_count"] for name in tree["layers"])
        return n * edges + n ** 3 / 1000

    shard_count = min(method["shards"], len(trees))
    shards, loads = [[] for _ in range(shard_count)], [0] * shard_count
    for tree_id in sorted(trees, key=lambda key: (-cost(key), key)):
        index = min(range(shard_count), key=loads.__getitem__)
        shards[index].append(tree_id)
        loads[index] += cost(tree_id)
    by_size = sorted(trees, key=lambda key: (trees[key]["num_genes"], key))
    plan = {"schema_version": "mentor-rl-context-dendrogram-plan-v1", "lattice": config["lattice"],
            "store_sha256": lattice.store.manifest_sha256, "method": method, "trees": trees, "views": views,
            "shards": shards, "pilot": [by_size[index] for index in (0, len(by_size) // 2, len(by_size) - 1)],
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "implementation_files": {name: file_sha256(ROOT / name) for name in RECIPE}}
    output.mkdir(parents=True, exist_ok=True)
    path = output / "plan.json"
    require(not path.exists(), f"Plan already exists: {path}")
    write_json(path, plan)
    return {"plan": str(path), "views": dict(Counter(row["split"] for row in views)), "trees": len(trees),
            "shards": shard_count, "pilot_gene_counts": [trees[key]["num_genes"] for key in plan["pilot"]]}


def expected_leaves(store, task):
    mask = np.logical_or.reduce([store.gene_mask(layer) for layer in task["pen_layers"]])
    require(int(mask.sum()) == task["num_genes"], "PEN universe differs from lattice view")
    return mask


def write_flist(store, task, output):
    """Materialize exact induced native weights for the RWR undirected view."""
    universe = expected_leaves(store, task)
    genes = store.genes
    entries = []
    for i, layer in enumerate(task["layers"]):
        offsets, columns, values = store.walk_csr(layer)
        counts = np.diff(offsets).astype(np.int64)
        sources = np.repeat(np.arange(len(genes), dtype=np.int32), counts)
        keep = (sources <= columns) & universe[sources] & universe[columns]
        if not np.any(keep):
            continue  # An empty layer cannot contribute an intra-layer or inter-layer transition.
        edge_file = output / f"{i}.tsv"
        with edge_file.open("w", encoding="ascii") as handle:
            handle.write("source\ttarget\tweight\n")
            handle.writelines(f"{genes[src]}\t{genes[dst]}\t{weight:.17g}\n"
                              for src, dst, weight in zip(sources[keep], columns[keep], values[keep], strict=True))
        entries.append((str(edge_file), layer, int(keep.sum())))
    (output / "flist.tsv").write_text("".join(f"{path}\t{name}\n" for path, name, _ in entries))
    return [[name, edges] for _, name, edges in entries]


def check_tree(path, store, task):
    tree = read_dendrogram(path)
    mask = expected_leaves(store, task)
    require(tree.leaf_gene_ids() == tuple(gene for gene, keep in zip(store.genes, mask) if keep),
            f"Leaf gene universe differs for {path}")
    for node in tree.nodes.values():
        if not node.is_leaf:
            require(node.height >= max(tree.nodes[node.left_id].height, tree.nodes[node.right_id].height),
                    f"Complete-link tree heights decrease at {path}/{node.node_id}")


def load_plan(path):
    plan = json.loads(path.read_text())
    for name, digest in plan["implementation_files"].items():
        require(file_sha256(ROOT / name) == digest, f"Dendrogram implementation changed: {name}")
    lattice = open_lattice(plan["lattice"])
    require(lattice.store.manifest_sha256 == plan["store_sha256"], "RWR store differs from the plan")
    return plan, lattice.store


def run_shard(plan_path, index, scratch, *, pilot=False):
    plan, store = load_plan(plan_path)
    method = plan["method"]
    require(file_sha256(Path(method["rwr_program"])) == method["rwr_sha256"], "RWR executable changed")
    tree_ids = [plan["pilot"][index]] if pilot else plan["shards"][index]
    trees_dir = plan_path.parent / "trees"
    trees_dir.mkdir(exist_ok=True)
    errors = []
    for tree_id in tree_ids:
        tree_dir = trees_dir / tree_id
        if tree_dir.exists():
            require(file_sha256(tree_dir / "dendrogram.tsv") == json.loads((tree_dir / "receipt.json").read_text())["sha256"],
                    f"Previously built tree changed: {tree_id}")
            continue
        task = plan["trees"][tree_id]
        start = monotonic()
        try:
            with TemporaryDirectory(prefix="view-", dir=scratch) as tmp, \
                    TemporaryDirectory(prefix=f".{tree_id[:12]}-", dir=trees_dir) as staging:
                work, stage = Path(tmp), Path(staging)
                layers = write_flist(store, task, work)
                subprocess.run(["srun", "-N1", "-n8", "-c7", "--gpus-per-task=1", "--gpu-bind=closest",
                                "--kill-on-bad-exit=1", method["rwr_program"], "-f", str(work / "flist.tsv"),
                                "-o", str(work) + "/", "--runtag", "context", "--restart", str(method["restart"]),
                                "--delta", str(method["delta"]), "--threshold", str(method["threshold"]),
                                "--reduction_method", method["reduction"], "--distance_metric", method["distance"]],
                               check=True, cwd=work)
                distance = work / f"context_{method['distance']}_dist_matrix_distributed.tsv"
                saved_tree = stage / "dendrogram.tsv"
                subprocess.run([method["rscript"], str(ROOT / RECIPE[1]), str(distance), str(saved_tree),
                                method["linkage"], str(task["num_genes"])], check=True, cwd=work)
                check_tree(saved_tree, store, task)
                write_json(stage / "receipt.json", {"tree_id": tree_id, "sha256": file_sha256(saved_tree),
                           "layers": layers, "num_genes": task["num_genes"], "seconds": round(monotonic() - start, 2),
                           "job_id": os.environ.get("SLURM_JOB_ID"), "hostname": socket.gethostname()})
                stage.rename(tree_dir)
                print(f"Built {tree_id} ({task['num_genes']} genes) in {monotonic() - start:.1f}s", flush=True)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            print(f"Failed {tree_id}: {error}", file=sys.stderr, flush=True)
            errors.append(tree_id)
    require(not errors, f"Failed to finish {len(errors)} dendrograms: {errors}")


def index_trees(plan_path):
    plan, store = load_plan(plan_path)
    output = plan_path.parent
    hashes, missing = {}, []
    for tree_id, task in plan["trees"].items():
        directory = output / "trees" / tree_id
        if not directory.exists():
            missing.append(tree_id)
            continue
        receipt = json.loads((directory / "receipt.json").read_text())
        tree = directory / "dendrogram.tsv"
        require(receipt["tree_id"] == tree_id and file_sha256(tree) == receipt["sha256"], f"Invalid tree receipt: {tree_id}")
        check_tree(tree, store, task)
        hashes[tree_id] = receipt["sha256"]
    require(not missing, f"{len(missing)} of {len(plan['trees'])} distinct trees are still missing")
    write_jsonl(output / "views.jsonl", [row | {"tree_sha256": hashes[row["tree_id"]]} for row in plan["views"]])
    manifest = {"schema_version": "mentor-rl-context-dendrograms-v1", "method": plan["method"],
                "lattice": plan["lattice"], "tree_count": len(hashes), "view_count": len(plan["views"]),
                "views_sha256": file_sha256(output / "views.jsonl"), "plan_sha256": file_sha256(plan_path)}
    write_json(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan")
    plan.add_argument("config", type=Path)
    plan.add_argument("output", type=Path)
    run = commands.add_parser("run-shard")
    run.add_argument("plan", type=Path)
    run.add_argument("index", type=int)
    run.add_argument("scratch", type=Path)
    run.add_argument("--pilot", action="store_true")
    index = commands.add_parser("index")
    index.add_argument("plan", type=Path)
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(make_plan(json.loads(args.config.read_text()), args.output), indent=2))
    elif args.command == "run-shard":
        run_shard(args.plan, args.index, args.scratch, pilot=args.pilot)
    else:
        print(json.dumps(index_trees(args.plan), indent=2))


if __name__ == "__main__":
    main()
