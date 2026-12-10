"""A frozen evaluator may share pinned data, while source escapes stay invalid."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts.validate_world_model_s2_eval_contract import _resolve_repo_path, S2EvaluationContractError


class SnapshotPathsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        self.source, self.snapshot = root / "source", root / "snapshot"
        (self.source / "data").mkdir(parents=True)
        self.snapshot.mkdir()
        self.data_file = self.source / "data/checkpoint.json"
        self.data_file.write_text("{}")
        (self.snapshot / "data").symlink_to(self.source / "data", target_is_directory=True)
        self.receipt = self.snapshot / "snapshot_identity.json"
        self.receipt.write_text(json.dumps(dict(snapshot_path=str(self.snapshot),
                                                source_repository=str(self.source))))

    def test_relative_and_absolute_paths_can_reuse_declared_data(self):
        for path in ("data/checkpoint.json", str(self.data_file)):
            self.assertEqual(_resolve_repo_path(self.snapshot, path, "checkpoint"), self.data_file)

    def test_unbound_data_link_is_rejected(self):
        self.receipt.unlink()
        with self.assertRaises(S2EvaluationContractError):
            _resolve_repo_path(self.snapshot, "data/checkpoint.json", "checkpoint")

    def test_source_escape_and_nested_data_escape_are_rejected(self):
        outside = self.source / "private.json"
        outside.write_text("{}")
        (self.source / "data/escape.json").symlink_to(outside)
        for path in (str(outside), "data/escape.json"):
            with self.assertRaises(S2EvaluationContractError):
                _resolve_repo_path(self.snapshot, path, "checkpoint")

    def test_wrong_snapshot_identity_is_rejected(self):
        self.receipt.write_text(json.dumps(dict(snapshot_path=str(self.source),
                                                source_repository=str(self.source))))
        with self.assertRaises(S2EvaluationContractError):
            _resolve_repo_path(self.snapshot, "data/checkpoint.json", "checkpoint")


if __name__ == "__main__":
    unittest.main()
