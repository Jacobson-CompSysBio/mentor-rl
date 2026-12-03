import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.build_multiplex_store import build_store, iter_weighted_edges, read_binary_string_table


def _write_test_inputs(base_dir: Path) -> Path:
    layer_one = base_dir / "layer_one.tsv"
    layer_one.write_text(
        "\n".join(
            [
                "ENSG1 ENSG2 1.0",
                "ENSG2 ENSG3 0.9",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    layer_two = base_dir / "layer_two.tsv"
    layer_two.write_text(
        "\n".join(
            [
                "ENSG1 ENSG3 0.8",
                "ENSG3 ENSG4 0.7",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    flist_path = base_dir / "test.flist"
    flist_path.write_text(
        "\n".join(
            [
                f"{layer_one}\tppi\t1",
                f"{layer_two}\tcoexp\t1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return flist_path


class MultiplexStoreBuilderTests(unittest.TestCase):
    def test_headers_never_become_nodes_and_header_only_layers_stay_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            edges = root / "edges.tsv"
            edges.write_text("# network\nsource\ttarget\tweight\nENSG1\tENSG2\t0.5\n")
            empty = root / "empty.tsv"
            empty.write_text("node1\tnode2\tedge_weight\n")
            flist = root / "input.flist"
            flist.write_text(f"{edges}\tpopulated\n{empty}\tempty\n")
            output = root / "store"
            manifest = build_store(multiplex_flist=str(flist), out_dir=str(output))
            self.assertEqual(manifest["num_genes"], 2)
            self.assertEqual(read_binary_string_table(output / "genes_data.bin", output / "genes_offsets.bin"), ["ENSG1", "ENSG2"])
            self.assertEqual([row["stored_nnz"] for row in manifest["layers"]], [2, 0])
            self.assertEqual([row["node_count"] for row in manifest["layers"]], [2, 0])

    def test_header_detection_preserves_real_edges_and_unweighted_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "edges.tsv"
            path.write_text("source target 0.25\nENSG1 ENSG2\nENSG2 ENSG3 0.0\n")
            self.assertEqual(list(iter_weighted_edges(str(path))),
                             [("source", "target", 0.25), ("ENSG1", "ENSG2", 1.0), ("ENSG2", "ENSG3", 0.0)])

    def test_build_store_writes_expected_metadata_and_arrays(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base_dir = Path(tmpdir)
            flist_path = _write_test_inputs(base_dir)
            out_dir = base_dir / "store"
            progress_path = out_dir / "progress.json"

            manifest = build_store(
                multiplex_flist=str(flist_path),
                out_dir=str(out_dir),
                progress_path=str(progress_path),
            )

            self.assertEqual(manifest["format_version"], "mentor-rl-multiplex-store-v3")
            self.assertEqual(manifest["num_genes"], 4)
            self.assertEqual(manifest["num_layers"], 2)
            self.assertTrue((out_dir / "manifest.json").exists())
            self.assertTrue((out_dir / "genes.tsv").exists())
            self.assertTrue((out_dir / "layers.tsv").exists())
            self.assertTrue((out_dir / "genes_data.bin").exists())
            self.assertTrue((out_dir / "genes_offsets.bin").exists())
            self.assertTrue((out_dir / "layer_names_data.bin").exists())
            self.assertTrue((out_dir / "layer_names_offsets.bin").exists())
            self.assertTrue((out_dir / "layer_node_counts.bin").exists())
            self.assertTrue((out_dir / "aggregate_indptr.bin").exists())
            self.assertTrue(progress_path.exists())

            saved_manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_manifest["num_layers"], 2)
            self.assertEqual(len(saved_manifest["layers"]), 2)
            self.assertEqual(saved_manifest["files"]["binary_metadata"]["genes"]["data_file"], "genes_data.bin")
            self.assertEqual(saved_manifest["files"]["binary_metadata"]["layers"]["node_counts_file"], "layer_node_counts.bin")

            saved_progress = json.loads(progress_path.read_text(encoding="utf-8"))
            self.assertEqual(saved_progress["status"], "completed")
            self.assertEqual(saved_progress["overall_progress"], 1.0)
            self.assertEqual(saved_progress["metrics"]["num_layers"], 2)
            self.assertEqual(saved_progress["metrics"]["num_genes"], 4)

            genes_table = (out_dir / "genes.tsv").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(genes_table[0], "0\tENSG1")
            self.assertEqual(genes_table[-1], "3\tENSG4")
            binary_genes = read_binary_string_table(out_dir / "genes_data.bin", out_dir / "genes_offsets.bin")
            self.assertEqual(binary_genes, ["ENSG1", "ENSG2", "ENSG3", "ENSG4"])
            binary_layers = read_binary_string_table(
                out_dir / "layer_names_data.bin",
                out_dir / "layer_names_offsets.bin",
            )
            self.assertEqual(binary_layers, ["ppi", "coexp"])

            aggregate_indptr = np.fromfile(out_dir / "aggregate_indptr.bin", dtype=np.uint64)
            aggregate_indices = np.fromfile(out_dir / "aggregate_indices.bin", dtype=np.uint32)
            aggregate_weights = np.fromfile(out_dir / "aggregate_weights.bin", dtype=np.float64)

            self.assertEqual(aggregate_indptr.tolist(), [0, 2, 4, 7, 8])
            self.assertEqual(aggregate_indices.tolist(), [1, 2, 0, 2, 0, 1, 3, 2])
            self.assertEqual(len(aggregate_weights), len(aggregate_indices))

    def test_directed_override_is_induced_on_the_pen_universe_and_keeps_direction(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            pen = root / "pen.tsv"
            pen.write_text("from\tto\tweight\nG1\tG2\t0.5\nG2\tG3\t0.25\n")
            cleaned = root / "tf_cleaned.tsv"
            cleaned.write_text("G1\tG2\t0.9\n")
            raw = root / "tf_raw.tsv"
            raw.write_text("from\tto\tweight\nG1\tG2\t0.9\nG2\tG1\t0.4\nG1\tG3\t0.123456789012345\nG1\tG9\t0.7\n")
            flist = root / "input.flist"
            flist.write_text(f"{pen}\tscPEN:brain:x\n{cleaned}\tTFs:brain\n")
            output = root / "store"
            manifest = build_store(
                multiplex_flist=str(flist),
                out_dir=str(output),
                layer_config={"TFs:brain": {"path": str(raw), "directed": True}},
                induce_non_pen_on_pen_universe=True,
            )

            self.assertEqual(manifest["num_genes"], 3)
            tf = manifest["layers"][1]
            self.assertTrue(tf["directed"])
            self.assertEqual((tf["source_records"], tf["dropped_outside_universe"], tf["edge_count"]), (4, 1, 3))
            out_indptr = np.fromfile(output / tf["indptr_file"], dtype=np.uint64)
            out_indices = np.fromfile(output / tf["indices_file"], dtype=np.uint32)
            out_weights = np.fromfile(output / tf["weights_file"], dtype=np.float64)
            self.assertEqual(out_indptr.tolist(), [0, 2, 3, 3])
            self.assertEqual(out_indices.tolist(), [1, 2, 0])
            self.assertEqual(out_weights.tolist(), [0.9, 0.123456789012345, 0.4])
            in_indptr = np.fromfile(output / tf["in_indptr_file"], dtype=np.uint64)
            self.assertEqual(in_indptr.tolist(), [0, 1, 2, 3])
            # The undirected view keeps the larger of the two reciprocal arcs.
            walk_indices = np.fromfile(output / tf["undirected_indices_file"], dtype=np.uint32)
            walk_weights = np.fromfile(output / tf["undirected_weights_file"], dtype=np.float64)
            self.assertEqual(walk_indices.tolist(), [1, 2, 0, 0])
            self.assertEqual(walk_weights.tolist(), [0.9, 0.123456789012345, 0.9, 0.123456789012345])

    def test_duplicate_edges_stop_the_build(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            edges = root / "edges.tsv"
            edges.write_text("G1\tG2\t0.5\nG2\tG1\t0.6\n")
            flist = root / "input.flist"
            flist.write_text(f"{edges}\tppi\n")
            with self.assertRaisesRegex(ValueError, "Duplicate edge"):
                build_store(multiplex_flist=str(flist), out_dir=str(root / "store"))

    def test_build_store_can_emit_binary_metadata_only(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base_dir = Path(tmpdir)
            flist_path = _write_test_inputs(base_dir)
            out_dir = base_dir / "store"

            manifest = build_store(
                multiplex_flist=str(flist_path),
                out_dir=str(out_dir),
                write_legacy_text_metadata=False,
            )

            self.assertFalse((out_dir / "genes.tsv").exists())
            self.assertFalse((out_dir / "layers.tsv").exists())
            self.assertTrue((out_dir / "genes_data.bin").exists())
            self.assertTrue((out_dir / "layer_names_data.bin").exists())
            self.assertIsNone(manifest["files"]["gene_table"])
            self.assertIsNone(manifest["files"]["layer_table"])


if __name__ == "__main__":
    unittest.main()
