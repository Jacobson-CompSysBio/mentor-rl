#!/usr/bin/env python3
"""Check that every training and validation row fits a comparison matrix's max_length.

The trainers do not truncate (truncation_allowed is false), so one over-length
row stops a token cache or a legacy LoRA run after it has its allocation. This
renders train and validation rows with each production tokenizer the matrix
names, the same way the token cache does, and reports the longest rows. The
sealed test split is never read.

  python scripts/audit_world_model_corpus_token_lengths.py \
    --matrix config/world_model_s1_model_comparison_v11.json \
    --corpus-root data/world_model_v4/corpora/s1_v11 --output report.json

Exit status 1 means at least one row is longer than max_length; name such
training rows in the S1 overlay's train_length_gate and rebuild the bundle.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ("train", "validation")
CHUNK_ROWS = 256
_TOKENIZER = None


def _initialize(model_path: str, reasoning_field: str) -> None:
    for name in ("USE_TF", "USE_FLAX"):
        os.environ[name] = "0"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    sys.path.insert(0, str(ROOT))
    from transformers import AutoTokenizer
    from scripts.world_model_s0_comparison import ReasoningTokenizer
    global _TOKENIZER
    _TOKENIZER = ReasoningTokenizer(
        AutoTokenizer.from_pretrained(model_path, local_files_only=True), reasoning_field)


def _lengths(task: tuple[str, list[str]]) -> list[tuple[str, str, str, int]]:
    from runtime.world_model_training import tokenize_v3_trace_for_sft
    split, lines = task
    result = []
    for line in lines:
        record = json.loads(line)
        # A very large limit measures the length instead of raising at it.
        encoded = tokenize_v3_trace_for_sft(record, _TOKENIZER, 10**9)
        result.append((split, record["row_id"], str(record["metadata"].get("question_family")),
                       len(encoded["input_ids"])))
    return result


def _chunks(corpus_root: Path):
    for split in SPLITS:
        batch: list[str] = []
        with (corpus_root / f"{split}.jsonl").open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    batch.append(line)
                if len(batch) == CHUNK_ROWS:
                    yield split, batch
                    batch = []
        if batch:
            yield split, batch


def audit(matrix_path: Path, corpus_root: Path, workers: int, top: int) -> dict:
    matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    max_length = int(matrix["shared_settings"]["max_length"])
    report = {"schema_version": "mentor-rl-corpus-token-length-audit-v1",
              "matrix": str(matrix_path), "corpus_root": str(corpus_root),
              "max_length": max_length, "splits": list(SPLITS), "models": {}}
    for name, spec in matrix["models"].items():
        model_path = (ROOT / spec["path"]).resolve()
        rows = []
        with ProcessPoolExecutor(workers, initializer=_initialize,
                                 initargs=(str(model_path), spec["reasoning_field"])) as executor:
            for chunk in executor.map(_lengths, _chunks(corpus_root)):
                rows.extend(chunk)
        families: dict[str, int] = {}
        for _, _, family, length in rows:
            families[family] = max(families.get(family, 0), length)
        longest = sorted(rows, key=lambda row: -row[3])
        report["models"][name] = {
            "rows": len(rows),
            "max_tokens": longest[0][3] if longest else 0,
            "over_max_length": [dict(split=s, row_id=r, question_family=f, tokens=n)
                                for s, r, f, n in longest if n > max_length],
            "longest": [dict(split=s, row_id=r, question_family=f, tokens=n)
                        for s, r, f, n in longest[:top]],
            "max_tokens_by_family": dict(sorted(families.items(), key=lambda kv: -kv[1])),
        }
    report["passed"] = not any(model["over_max_length"] for model in report["models"].values())
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--corpus-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()
    os.chdir(ROOT)
    report = audit(args.matrix, args.corpus_root, args.workers, args.top)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for name, model in report["models"].items():
        print(f"{name}: {model['rows']} rows, longest {model['max_tokens']} tokens, "
              f"{len(model['over_max_length'])} over {report['max_length']}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
