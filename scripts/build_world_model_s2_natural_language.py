#!/usr/bin/env python3
"""Build or freshly reproduce the deterministic S2 v2 natural-language overlay."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.update(TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                  USE_TORCH="0", USE_TF="0", USE_FLAX="0")

from runtime.world_model.s2_natural_language_corpus_v2 import build, build_preview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="freshly convert and tokenize again; require byte-identical existing publication")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--preview", action="store_true", help="check the 44 authenticated largest editable examples; never publish the full corpus")
    parser.add_argument("--preview-case-max", action="store_true", help="check the longest source row for each of 208 editable types")
    args = parser.parse_args()
    if args.preview or args.preview_case_max:
        if args.check or args.preview and args.preview_case_max:
            parser.error("preview modes and --check are separate operations")
        report, output = build_preview(ROOT, workers=args.workers, case_max=args.preview_case_max)
        print(json.dumps({"valid": report["valid"], "output": str(output), "rows_passed": report["rows_passed"],
                          "failures": report["failures"], "max_tokens_before": report["max_tokens_before"],
                          "max_tokens_after": report["max_tokens_after"]}, indent=2))
        return 0 if report["valid"] else 1
    manifest = build(ROOT, workers=args.workers, check=args.check,
                     progress=lambda message: print(message, flush=True))
    print(json.dumps({"valid": True, "check": args.check, "build_id": manifest["build_id"],
                      "production_id": manifest["production_id"], "training_rows": manifest["budget"]["train"],
                      "max_tokens": manifest["max_tokens"], "data_ready": manifest["data_ready"],
                      "training_ready": manifest["training_ready"], "jobs_submitted": False}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
