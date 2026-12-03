import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from runtime.world_model.context_lattice import MultiplexStore, build_context_view
from runtime.world_model.s2_context_sampling import ContextNeighborIndex, ContextSampler
from runtime.world_model.s2_lattice_corpus import retained_cases
from runtime.world_model.s2_paths import PathIndex
from runtime.world_model.source_path_index import SourcePathIndex
from runtime.world_model.source_task_reasoning import render_react_turn
from scripts.build_multiplex_store import build_store


G1, G2, G3, G4 = (f"ENSG0000000000{i}" for i in range(1, 5))


class ContextViewTests(unittest.TestCase):
    def test_context_induces_the_backbone_on_its_pen_genes_and_keeps_direction(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            files = {
                "HumanNetV3:ppi": [(G1, G2, 0.5), (G2, G3, 0.25)],
                "TFs:brain": [(G1, G2, 0.9), (G2, G1, 0.4), (G1, G4, 0.7)],
                "scPEN:brain:a": [(G1, G2, 0.1)],
                "scPEN:brain:b": [(G3, G4, 0.2)],
            }
            lines = []
            for index, (name, edges) in enumerate(files.items()):
                path = root / f"layer{index}.tsv"
                path.write_text("".join(f"{a}\t{b}\t{w}\n" for a, b, w in edges))
                lines.append(f"{path}\t{name}")
            (root / "input.flist").write_text("\n".join(lines) + "\n")
            build_store(
                multiplex_flist=str(root / "input.flist"),
                out_dir=str(root / "store"),
                layer_config={"TFs:brain": {"directed": True}},
                induce_non_pen_on_pen_universe=True,
            )
            view = build_context_view(MultiplexStore(root / "store"), "ctx_a", "v", ["scPEN:brain:a"])

            # The context's universe is layer a's genes; the backbone keeps only edges inside it.
            self.assertEqual(view.layer_order, ("HumanNetV3:ppi", "TFs:brain", "scPEN:brain:a"))
            self.assertEqual(view.multiplex_nodes, {G1, G2})
            self.assertEqual(dict(view.layers["HumanNetV3:ppi"].edges.items()), {(G1, G2): 0.5})
            self.assertEqual(dict(view.layers["TFs:brain"].edges.items()), {(G1, G2): 0.9, (G2, G1): 0.4})
            self.assertEqual(view.neighbors("TFs:brain", G1, "out"), [(G2, 0.9)])
            self.assertEqual(view.neighbors("TFs:brain", G1, "in"), [(G2, 0.4)])

            reverse = view.get_edge("ctx_a", "TFs:brain", [G2, G1], evidence_id="ev_1")["result"]
            self.assertEqual((reverse["edge_exists"], reverse["weight"]), (True, 0.4))
            outside = view.get_edge("ctx_a", "HumanNetV3:ppi", [G2, G3], evidence_id="ev_2")["result"]
            self.assertEqual((outside["edge_exists"], outside["missing_gene_ids"]), (None, [G3]))

            index = ContextNeighborIndex(view)
            self.assertEqual(index.neighbors("TFs:brain", G1, "out"), ((G2, 0.9),))
            self.assertEqual(index.neighbors("TFs:brain", G1, "in"), ((G2, 0.4),))
            self.assertEqual(index.degrees("HumanNetV3:ppi", "undirected"), {G1: 1, G2: 1})
            index = SourcePathIndex(view, index)
            self.assertEqual(index.path("TFs:brain", G1, G4), [])
            union = build_context_view(view.store, "union", "v2", ["scPEN:brain:a", "scPEN:brain:b"])
            native = ContextNeighborIndex(union)
            fast = SourcePathIndex(union, native)
            self.assertEqual(fast.path("TFs:brain", G1, G4), PathIndex(union, native).path("TFs:brain", G1, G4))
            self.assertEqual(fast.path_count("TFs:brain", G1, G4), 1)
            self.assertEqual(fast.path_count("TFs:brain", G4, G1), 0)

    def test_context_sampling_uses_frozen_split_views_and_pins(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            train, validation, test = "scPEN:brain:train", "scPEN:brain:validation", "scPEN:brain:test"
            (root / "train.tsv").write_text(f"{G1}\t{G2}\t0.25\n")
            (root / "validation.tsv").write_text(f"{G3}\t{G4}\t0.125\n")
            (root / "test.tsv").write_text(f"{G1}\t{G4}\t0.5\n")
            flist = root / "input.flist"
            flist.write_text(f"{root / 'train.tsv'}\t{train}\n{root / 'validation.tsv'}\t{validation}\n"
                             f"{root / 'test.tsv'}\t{test}\n")
            build_store(multiplex_flist=str(flist), out_dir=str(root / "store"))
            lattice = root / "lattice"
            lattice.mkdir()
            context_id = "brain:example:bulk:v1"
            records = {
                "contexts.jsonl": [
                    {"multiplex_id": context_id, "split": "train", "graph_version": "train_version",
                     "pen_layers": [train], "held_out_networks": [], "network_count": 1, "within_s2_cap": True},
                    {"multiplex_id": "brain:example:all:v1", "split": "train", "graph_version": "train_version",
                     "pen_layers": [train], "held_out_networks": [], "network_count": 1, "within_s2_cap": True},
                    {"multiplex_id": context_id, "split": "validation", "graph_version": "validation_version",
                     "pen_layers": [train, validation], "held_out_networks": [validation],
                     "network_count": 2, "within_s2_cap": True},
                    {"multiplex_id": context_id, "split": "test", "graph_version": "test_version",
                     "pen_layers": [train, test], "held_out_networks": [test],
                     "network_count": 2, "within_s2_cap": True},
                ],
                "networks.jsonl": [{"layer_name": layer, "split": split}
                                   for layer, split in ((train, "train"), (validation, "validation"), (test, "test"))],
                "ontology_terms.jsonl": [{"ontology": "UBERON", "release": "example_release"}],
            }
            hashes = {}
            for name, rows in records.items():
                data = "".join(json.dumps(row) + "\n" for row in rows).encode()
                (lattice / name).write_bytes(data)
                hashes[name] = hashlib.sha256(data).hexdigest()
            store_sha = hashlib.sha256((root / "store/manifest.json").read_bytes()).hexdigest()
            manifest = json.dumps({"files": hashes, "store_dir": str(root / "store"), "config": {"content": {
                "s2_max_networks": 2, "store_manifest": {"sha256": store_sha},
            }}}).encode()
            (lattice / "manifest.json").write_bytes(manifest)
            config = {"manifest": {"path": "lattice/manifest.json", "sha256": hashlib.sha256(manifest).hexdigest()},
                      "network_count_upper_bounds": [1, 2], "seed": 19,
                      "contexts_per_stratum": {"train": 1, "validation": 1}}
            sampler = ContextSampler(config, root)
            train_draws, _ = sampler.draw("train", "S2.1")
            validation_draws, _ = sampler.draw("validation", "S2.1")
            self.assertEqual(sampler.draw("train", "S2.1")[0], train_draws)
            self.assertEqual(train_draws[0]["context_inclusion_probability"], 0.5)
            self.assertEqual(validation_draws[0]["context_inclusion_probability"], 1.0)
            self.assertEqual(sampler.view(train_draws[0]).layer_order, (train,))
            self.assertEqual(sampler.view(validation_draws[0]).layer_order, (train, validation))
            self.assertEqual(sampler.view(train_draws[0]).multiplex_nodes, {G1, G2})
            self.assertEqual(sampler.view(validation_draws[0]).multiplex_nodes, {G1, G2, G3, G4})
            self.assertEqual(sampler.ontology_versions, {"UBERON": ["example_release"]})
            with self.assertRaisesRegex(ValueError, "train and validation only"):
                sampler.draw("test", "S2.1")
            promotion = ContextSampler(config, root, promotion_draws=1)
            test_draws, _ = promotion.draw("test", "S2.1")
            self.assertEqual(promotion.view(test_draws[0]).layer_order, (train, test))
            with self.assertRaisesRegex(ValueError, "accepts test only"):
                promotion.draw("train", "S2.1")
            with (lattice / "contexts.jsonl").open("a") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "catalog does not match its pin"):
                ContextSampler(config, root)

    def test_react_reasoning_sees_failure_only_after_the_observation(self) -> None:
        call = {"name": "get_neighbors", "arguments": {"gene_id": G1, "layer_id": "TFs:brain", "direction": "in"}}
        turns = [{"decision": {"kind": kind}, "missing_work": {"next_call": call if kind != "defer" else None},
                  "used_record_ids": [], "result": None} for kind in ("call", "retry", "defer")]
        plan = {"task": {"family": "S2.3"}, "turns": turns,
                "records": [{"available_at": 1, "observation": {"status": "error"}},
                            {"available_at": 2, "observation": {"status": "error"}}]}
        opening = render_react_turn(plan, 0, lambda: "fallback")
        self.assertIn(f"{G1} on TFs:brain", opening)
        self.assertNotIn("failed", opening)
        self.assertNotIn("retry", opening)
        self.assertIn("same arguments", render_react_turn(plan, 1, lambda: "fallback"))
        self.assertIn("defer", render_react_turn(plan, 2, lambda: "fallback"))

    def test_lattice_case_policy_keeps_a_reviewed_case_inventory(self) -> None:
        bundle = {"cases": [{"case_id": case, "family": "S2.7"} for case in ("S2.7.1", "S2.7.24")]}
        exclusions = {"S2.7.24": "Requires a directed self-loop."}
        self.assertEqual(retained_cases(bundle, exclusions), {"S2.7": ["S2.7.1"]})
        with self.assertRaisesRegex(ValueError, "name reviewed cases"):
            retained_cases(bundle, {"S2.8.1": "Unknown case."})
        with self.assertRaisesRegex(ValueError, "remove an entire family"):
            retained_cases(bundle, {**exclusions, "S2.7.1": "Removes the final case."})


if __name__ == "__main__":
    unittest.main()
