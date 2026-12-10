#!/usr/bin/env python3
"""Build a source foundation from a pinned config, or verify an identical rebuild."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.world_model.source_foundation import build_foundation, canonical, require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    destination = (ROOT / config["output"]).resolve()
    require(destination.is_relative_to(ROOT), "foundation output must be inside the repository")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".source-foundation-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "build"
        manifest = build_foundation(config, ROOT, staging)
        if destination.exists():
            require((destination / "manifest.json").read_bytes() == (staging / "manifest.json").read_bytes(),
                    "existing foundation differs; choose a new output path in config")
            for name in manifest["artifacts"]:
                require((destination / name).read_bytes() == (staging / name).read_bytes(),
                        f"existing artifact differs: {name}")
        else:
            require(not args.check, "--check requires an existing foundation")
            staging.rename(destination)
    print(canonical({"build_id": manifest["build_id"], "output": str(destination), "identical_rebuild": args.check}))


if __name__ == "__main__":
    main()
