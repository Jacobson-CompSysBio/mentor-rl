#!/usr/bin/env python3
"""The source files a comparison job can run, which its plan pins.

Every job checks its plan's pinned files when it starts (verify_plan in
world_model_comparison_pipeline.py), so a plan that pins the whole checkout
fails on any unrelated edit. A plan pins source_pins() when it is written
instead: the comparison launchers, the pipeline, every file the evaluation
identity hashes (runtime/world_model, see world_model_comparison_eval.py), and
whatever those import or name by path, followed to the end.

    python scripts/world_model_comparison_sources.py > source_pins.json
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.world_model_s0_comparison import file_sha256

STARTS = ("world_model_comparison*.slurm", "scripts/world_model_comparison_pipeline.py",
          "runtime/world_model/*.py", "runtime/world_model/*.yaml",
          "runtime/world_model/s[34]/*.py")
# A repository file named in code or a launcher, such as a script a job starts.
NAMED_PATH = re.compile(r"\b(?:scripts|runtime|utils)/[\w/.-]+\.(?:py|slurm|sh|yaml)\b|\b[\w-]+\.slurm\b")


def imported_files(root, name, text):
    """Repository files the Python file `name` imports, with the packages on the way."""
    package = name[:-len(".py")].split("/")[:-1]
    modules = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            modules |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = package[:len(package) - node.level + 1] if node.level else []
            base = base + (node.module.split(".") if node.module else [])
            modules.add(".".join(base))
            modules |= {".".join([*base, alias.name]) for alias in node.names}  # from a package import a module
    files = set()
    for module in modules:
        parts = module.split(".")
        # From the repository root, or from the file's own directory as a script run directly sees it.
        for prefix in (Path(), Path(name).parent):
            for end in range(1, len(parts) + 1):
                stem = prefix.joinpath(*parts[:end])
                files |= {str(path) for path in (stem.with_suffix(".py"), stem / "__init__.py") if (root / path).is_file()}
    return files


def source_closure(root=ROOT):
    """Repository-relative paths of every source file a comparison job can run."""
    pending = [str(path.relative_to(root)) for pattern in STARTS for path in root.glob(pattern)]
    found = set()
    while pending:
        name = pending.pop()
        if name in found:
            continue
        found.add(name)
        text = (root / name).read_text()
        named = set(NAMED_PATH.findall(text)) | (imported_files(root, name, text) if name.endswith(".py") else set())
        pending += [path for path in named if (root / path).is_file()]
    return found


def source_pins(root=ROOT):
    """{path: SHA-256} of source_closure(), as a plan's source_sha256 pins it."""
    return {name: file_sha256(root / name) for name in sorted(source_closure(root))}


if __name__ == "__main__":
    print(json.dumps(source_pins(), indent=2))
