"""Exercise ordered native CPU cache workers, bounded input, and atomic failure."""

from copy import deepcopy
from itertools import islice
import json

import pytest

from scripts.world_model_comparison_data import CACHE_CHUNK_ROWS, ROOT, tokenized_cache_rows
from scripts.world_model_s0_comparison import file_sha256
from scripts.world_model_s0_zero3 import cache_location, load_matrix, prepare_cache


def small_corpus(tmp_path, *, broken=False):
    matrix, baseline = load_matrix(ROOT / "config/world_model_s0_model_comparison.json")
    matrix, baseline = deepcopy(matrix), deepcopy(baseline)
    sources = {}
    for split, count in (("train", 37), ("validation", 5)):
        original = ROOT / baseline["corpus"]["root"] / baseline["corpus"][f"{split}_file"]
        with original.open() as stream:
            rows = [json.loads(line) for line in islice(stream, count)]
        if broken and split == "train":
            # A later chunk fails after the first valid chunk has been written.
            rows[20]["messages"][-1]["role"] = "tool"
        target = tmp_path / f"{split}.jsonl"
        target.write_text("".join(json.dumps(row) + "\n" for row in rows))
        baseline["corpus"].update({f"{split}_file": str(target), f"{split}_sha256": file_sha256(target),
                                    f"{split}_rows": count})
        sources[split] = rows
    return matrix, baseline, sources


@pytest.mark.parametrize("model", ["gpt_oss_120b", "inkling"])
def test_real_parallel_cache_matches_sequential_bytes_and_source_order(tmp_path, model):
    matrix, baseline, sources = small_corpus(tmp_path)
    matrix["cache_root"] = str(tmp_path / "sequential")
    sequential = prepare_cache(matrix, baseline, model)
    matrix["cache_root"] = str(tmp_path / "parallel")
    parallel = prepare_cache(matrix, baseline, model, workers=2)
    assert sequential.name == parallel.name
    assert sorted(path.name for path in sequential.iterdir()) == sorted(path.name for path in parallel.iterdir())
    for path in sequential.iterdir():
        assert path.read_bytes() == (parallel / path.name).read_bytes()
    for split, rows in sources.items():
        actual = [json.loads(line) for line in (parallel / f"{split}.jsonl").read_text().splitlines()]
        assert [row["record_id"] for row in actual] == [row["row_id"] for row in rows]
        assert all("loss_segments" in row for row in actual)


def test_worker_error_removes_partial_cache_and_never_publishes_manifest(tmp_path):
    matrix, baseline, _ = small_corpus(tmp_path, broken=True)
    matrix["cache_root"] = str(tmp_path / "failed")
    destination, _ = cache_location(matrix, baseline, "inkling")
    with pytest.raises(ValueError):
        prepare_cache(matrix, baseline, "inkling", workers=2)
    assert not destination.exists()
    assert list(destination.parent.iterdir()) == []


def test_parallel_input_is_bounded_and_result_order_is_preserved():
    consumed = []
    workers = 3
    total = 9 * workers * CACHE_CHUNK_ROWS + 7

    def source():
        for index in range(total):
            consumed.append(index)
            yield str(index)

    class Ready:
        def __init__(self, lines):
            self.lines = lines

        def result(self):
            return [(line.encode(), len(line)) for line in self.lines]

    class Executor:
        def submit(self, function, split, lines):
            assert len(lines) <= CACHE_CHUNK_ROWS
            assert split == "train"
            return Ready(lines)

    iterator = tokenized_cache_rows(source(), None, {}, "train", {}, executor=Executor(), workers=workers)
    for index, (payload, length) in enumerate(iterator):
        assert payload == str(index).encode() and length == len(str(index))
        assert len(consumed) - index <= 2 * workers * CACHE_CHUNK_ROWS
    assert len(consumed) == total
