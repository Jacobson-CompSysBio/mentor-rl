import tempfile
import unittest
from pathlib import Path

from runtime.world_model.context_lattice import MultiplexStore, build_context_view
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


if __name__ == "__main__":
    unittest.main()
