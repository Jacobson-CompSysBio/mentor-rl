"""Build a binary CSR multiplex store from a text edgelist flist.

The store is a directory of raw binary arrays plus a JSON manifest, cheap for
the compiled runtime (`cpp_runtime/`) and for NumPy to load:

- one global gene table and one layer table;
- per layer, CSR arrays. An undirected layer stores each edge in both rows.
  A directed layer stores its arcs once by source (`layer_NNNN_*`) and once by
  target (`layer_NNNN_in_*`), so direction is never lost. It also stores an
  undirected view (`layer_NNNN_undirected_*`) with one edge per gene pair and
  the larger weight of the two arcs, which is the rule MENTOR-EV uses when it
  cleans a network into an undirected one. Walks (RWR) use that view;
- one aggregate graph: the sum of every layer's undirected view. It is a
  derived view for multiplex walks, not a source layer.

Weights are float64 parsed from the source text, so stored values equal the
source decimals as a JSON reader parses them. Duplicate edges and unreadable
weights stop the build rather than being summed or replaced.

A store config (for example `config/full_brain_multiplex_store.json`) pins the
flist and per-layer overrides: a replacement source file, directedness, or a
corrected layer name. With `induce_non_pen_on_pen_universe`, the PEN layers
define the gene universe and every other layer keeps only the edges with both
endpoints in it, which is the multiplex lattice construction rule.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
from scipy import sparse


REPO_ROOT = Path(__file__).resolve().parent.parent
STORE_FORMAT_VERSION = "mentor-rl-multiplex-store-v3"
DEFAULT_STORE_CONFIG = REPO_ROOT / "config" / "full_brain_multiplex_store.json"
WEIGHT_DTYPE = np.float64
INDEX_DTYPE = np.uint32
INDPTR_DTYPE = np.uint64
HEADER_COLUMNS = {("source", "target"), ("node1", "node2"), ("gene1", "gene2"), ("from", "to")}
WEIGHT_HEADERS = {"weight", "edge_weight", "score"}
PROGRESS_STAGE_ORDER = (
    "parse_flist",
    "collect_gene_universe",
    "write_gene_table",
    "build_layers",
    "write_aggregate",
    "write_manifest",
)


@dataclass(frozen=True)
class FlistEntry:
    """One layer entry from the multiplex flist, after any config override."""

    path: str
    layer_name: str
    enabled: bool = True
    directed: bool = False
    sha256: str | None = None
    note: str | None = None


@dataclass
class BuildProgressTracker:
    """Persist simple progress updates for long multiplex-store builds."""

    path: Path
    stage_order: tuple[str, ...]
    metadata: dict[str, Any] = field(default_factory=dict)
    started_unix_time: float = field(default_factory=time.time)

    def update(
        self,
        stage: str,
        message: str,
        *,
        completed_in_stage: int | None = None,
        total_in_stage: int | None = None,
        metrics: dict[str, Any] | None = None,
        status: str = "running",
    ) -> None:
        """Write the current build stage and counters to disk."""

        stage_index = self.stage_order.index(stage)
        stage_count = len(self.stage_order)
        stage_progress = 0.0
        if total_in_stage not in (None, 0):
            stage_progress = max(
                0.0,
                min(1.0, float(completed_in_stage or 0) / float(total_in_stage)),
            )
        overall_progress = (stage_index + stage_progress) / float(stage_count)

        payload = {
            "status": status,
            "current_stage": stage,
            "stage_index": stage_index + 1,
            "stage_count": stage_count,
            "stage_progress": round(stage_progress, 6),
            "overall_progress": round(overall_progress, 6),
            "message": message,
            "metrics": metrics or {},
            "metadata": dict(self.metadata),
            "started_unix_time": int(self.started_unix_time),
            "updated_unix_time": int(time.time()),
        }
        if completed_in_stage is not None:
            payload["completed_in_stage"] = int(completed_in_stage)
        if total_in_stage is not None:
            payload["total_in_stage"] = int(total_in_stage)

        self._write(payload)

    def mark_completed(self, *, metrics: dict[str, Any] | None = None) -> None:
        """Mark the full build as complete."""

        self._write(
            {
                "status": "completed",
                "current_stage": "completed",
                "stage_index": len(self.stage_order),
                "stage_count": len(self.stage_order),
                "stage_progress": 1.0,
                "overall_progress": 1.0,
                "message": "Multiplex store build completed.",
                "metrics": metrics or {},
                "metadata": dict(self.metadata),
                "started_unix_time": int(self.started_unix_time),
                "updated_unix_time": int(time.time()),
            }
        )

    def mark_failed(self, error_message: str, *, stage: str, metrics: dict[str, Any] | None = None) -> None:
        """Mark the build as failed and persist the last known context."""

        stage_index = self.stage_order.index(stage)
        self._write(
            {
                "status": "failed",
                "current_stage": stage,
                "stage_index": stage_index + 1,
                "stage_count": len(self.stage_order),
                "stage_progress": 0.0,
                "overall_progress": round(stage_index / float(len(self.stage_order)), 6),
                "message": error_message,
                "metrics": metrics or {},
                "metadata": dict(self.metadata),
                "started_unix_time": int(self.started_unix_time),
                "updated_unix_time": int(time.time()),
            }
        )

    def _write(self, payload: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        tmp_path.replace(self.path)


def file_sha256(path: str | Path) -> str:
    """Return the SHA-256 of one file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_flist(flist_path: str, *, limit_layers: int | None = None) -> list[FlistEntry]:
    """Read the multiplex flist and return enabled layer entries."""

    entries: list[FlistEntry] = []
    with Path(flist_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue

            parts = line.split("\t")
            if len(parts) < 2:
                raise ValueError("Each flist row must have at least two tab-separated columns.")

            path = parts[0]
            layer_name = parts[1]
            enabled = True
            if len(parts) >= 3:
                enabled = parts[2].strip() not in {"0", "false", "False"}

            if enabled:
                entries.append(FlistEntry(path=path, layer_name=layer_name, enabled=enabled))

            if limit_layers is not None and len(entries) >= limit_layers:
                break

    if not entries:
        raise ValueError("No enabled layers were found in the flist.")
    return entries


def apply_layer_config(entries: list[FlistEntry], layer_config: dict[str, dict[str, Any]]) -> list[FlistEntry]:
    """Apply per-layer overrides: a replacement source file, directedness, or a corrected name."""

    unknown = set(layer_config) - {entry.layer_name for entry in entries}
    if unknown:
        raise ValueError(f"The store config names layers that are not in the flist: {sorted(unknown)}")

    configured = []
    for entry in entries:
        override = layer_config.get(entry.layer_name, {})
        configured.append(
            FlistEntry(
                path=override.get("path", entry.path),
                layer_name=override.get("name", entry.layer_name),
                enabled=entry.enabled,
                directed=bool(override.get("directed", entry.directed)),
                sha256=override.get("sha256"),
                note=override.get("note"),
            )
        )
    names = [entry.layer_name for entry in configured]
    if len(set(names)) != len(names):
        raise ValueError("Layer names must be unique after config overrides.")
    return configured


def layer_family(layer_name: str) -> str:
    """Return the family prefix of a layer name, such as `scPEN` or `HumanNetV3`."""

    return layer_name.split(":", 1)[0]


def iter_weighted_edges(edgelist_path: str) -> Iterable[tuple[str, str, float]]:
    """Yield (source, target, weight) records, skipping an optional column header.

    A missing weight column means an unweighted layer (weight 1.0). A weight
    that is present but unreadable stops the build.
    """

    first_record = True
    with Path(edgelist_path).open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            if len(parts) < 2:
                continue

            if first_record:
                first_record = False
                columns = tuple(part.casefold() for part in parts[:2])
                if columns in HEADER_COLUMNS and (len(parts) == 2 or parts[2].casefold() in WEIGHT_HEADERS):
                    continue

            weight = 1.0
            if len(parts) >= 3:
                try:
                    weight = float(parts[2])
                except ValueError as error:
                    raise ValueError(f"{edgelist_path}:{line_number}: unreadable weight {parts[2]!r}") from error
            yield parts[0], parts[1], weight


def read_layer_edges(
    entry: FlistEntry,
    *,
    universe: set[str] | None = None,
) -> tuple[list[tuple[str, str, float]], dict[str, int]]:
    """Read one layer, reject duplicate edges, and optionally induce it on `universe`.

    Undirected layers treat (a, b) and (b, a) as the same edge; directed
    layers treat them as two arcs. Self-loops are kept.
    """

    seen: set[tuple[str, str]] = set()
    kept: list[tuple[str, str, float]] = []
    records = 0
    outside = 0
    self_loops = 0
    for source, target, weight in iter_weighted_edges(entry.path):
        records += 1
        key = (source, target) if entry.directed or source <= target else (target, source)
        if key in seen:
            kind = "arc" if entry.directed else "edge"
            raise ValueError(f"Duplicate {kind} {key} in layer {entry.layer_name} ({entry.path}).")
        seen.add(key)
        if universe is not None and (source not in universe or target not in universe):
            outside += 1
            continue
        if source == target:
            self_loops += 1
        kept.append((source, target, weight))
    counts = {"source_records": records, "dropped_outside_universe": outside, "self_loops": self_loops}
    return kept, counts


def collect_gene_universe(
    entries: list[FlistEntry],
    *,
    progress_callback: Callable[[int, int, FlistEntry, int], None] | None = None,
) -> list[str]:
    """Read the given layers once and collect the sorted union of their endpoints."""

    genes: set[str] = set()
    total_entries = len(entries)
    for entry_index, entry in enumerate(entries, start=1):
        for source, target, _ in iter_weighted_edges(entry.path):
            genes.add(source)
            genes.add(target)
        if progress_callback is not None:
            progress_callback(entry_index, total_entries, entry, len(genes))

    if not genes:
        raise ValueError("No genes were found across the multiplex edgelists.")
    return sorted(genes)


def csr_matrix(rows: np.ndarray, cols: np.ndarray, data: np.ndarray, num_genes: int) -> sparse.csr_matrix:
    """Build a sorted CSR matrix; callers have already rejected duplicate entries."""

    matrix = sparse.coo_matrix(
        (data.astype(WEIGHT_DTYPE, copy=False), (rows, cols)),
        shape=(num_genes, num_genes),
        dtype=WEIGHT_DTYPE,
    ).tocsr()
    matrix.sort_indices()
    return matrix


def undirected_view(
    sources: np.ndarray,
    targets: np.ndarray,
    weights: np.ndarray,
    num_genes: int,
) -> sparse.csr_matrix:
    """Store each gene pair once in both rows; reciprocal arcs keep the larger weight."""

    low = np.minimum(sources, targets)
    high = np.maximum(sources, targets)
    pair_keys = low.astype(np.uint64) * np.uint64(num_genes) + high.astype(np.uint64)
    order = np.lexsort((-weights, pair_keys))
    first = np.ones(len(order), dtype=bool)
    first[1:] = pair_keys[order][1:] != pair_keys[order][:-1]
    low, high, best = low[order][first], high[order][first], weights[order][first]
    off_diagonal = low != high
    rows = np.concatenate([low, high[off_diagonal]])
    cols = np.concatenate([high, low[off_diagonal]])
    data = np.concatenate([best, best[off_diagonal]])
    return csr_matrix(rows, cols, data, num_genes)


def write_binary_array(path: Path, array: np.ndarray) -> None:
    """Write one typed NumPy array as raw binary bytes."""

    path.parent.mkdir(parents=True, exist_ok=True)
    contiguous = np.ascontiguousarray(array)
    contiguous.tofile(path)


def write_csr(out_path: Path, prefix: str, matrix: sparse.csr_matrix) -> dict[str, str]:
    """Write one CSR matrix as `<prefix>_indptr/_indices/_weights.bin`."""

    files = {
        "indptr_file": f"{prefix}_indptr.bin",
        "indices_file": f"{prefix}_indices.bin",
        "weights_file": f"{prefix}_weights.bin",
    }
    write_binary_array(out_path / files["indptr_file"], matrix.indptr.astype(INDPTR_DTYPE, copy=False))
    write_binary_array(out_path / files["indices_file"], matrix.indices.astype(INDEX_DTYPE, copy=False))
    write_binary_array(out_path / files["weights_file"], matrix.data.astype(WEIGHT_DTYPE, copy=False))
    return files


def write_binary_string_table(
    values: list[str],
    out_dir: Path,
    *,
    data_filename: str,
    offsets_filename: str,
) -> dict[str, str]:
    """Write UTF-8 strings as binary data plus uint64 offsets."""

    data = bytearray()
    offsets = [0]
    for value in values:
        encoded = str(value).encode("utf-8")
        data.extend(encoded)
        offsets.append(len(data))

    data_path = out_dir / data_filename
    offsets_path = out_dir / offsets_filename
    data_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.write_bytes(bytes(data))
    write_binary_array(offsets_path, np.asarray(offsets, dtype=INDPTR_DTYPE))
    return {
        "data_file": data_filename,
        "offsets_file": offsets_filename,
    }


def read_binary_string_table(data_path: Path, offsets_path: Path) -> list[str]:
    """Read a binary string table produced by `write_binary_string_table`."""

    offsets = np.fromfile(offsets_path, dtype=INDPTR_DTYPE)
    if len(offsets) == 0:
        return []
    data = data_path.read_bytes()
    if int(offsets[-1]) != len(data):
        raise ValueError(f"String table offsets do not match data length: {offsets_path}")
    values = []
    for start, end in zip(offsets[:-1], offsets[1:]):
        values.append(data[int(start):int(end)].decode("utf-8"))
    return values


def write_binary_layer_metadata(rows: list[dict[str, object]], out_dir: Path) -> dict[str, str]:
    """Write fixed-width layer metadata and layer names as binary files."""

    layer_names = [str(row["layer_name"]) for row in rows]
    files = write_binary_string_table(
        layer_names,
        out_dir,
        data_filename="layer_names_data.bin",
        offsets_filename="layer_names_offsets.bin",
    )
    write_binary_array(out_dir / "layer_node_counts.bin", np.asarray([row["node_count"] for row in rows], dtype=INDEX_DTYPE))
    write_binary_array(out_dir / "layer_edge_counts.bin", np.asarray([row["edge_count"] for row in rows], dtype=INDPTR_DTYPE))
    write_binary_array(out_dir / "layer_stored_nnz.bin", np.asarray([row["stored_nnz"] for row in rows], dtype=INDPTR_DTYPE))
    write_binary_array(out_dir / "layer_directed.bin", np.asarray([row["directed"] for row in rows], dtype=np.uint8))
    files.update(
        {
            "node_counts_file": "layer_node_counts.bin",
            "edge_counts_file": "layer_edge_counts.bin",
            "stored_nnz_file": "layer_stored_nnz.bin",
            "directed_file": "layer_directed.bin",
        }
    )
    return files


def write_gene_table(genes: list[str], out_dir: Path) -> Path:
    """Write the global gene vocabulary as a simple TSV lookup table."""

    path = out_dir / "genes.tsv"
    with path.open("w", encoding="utf-8") as handle:
        for index, gene_id in enumerate(genes):
            handle.write(f"{index}\t{gene_id}\n")
    return path


LAYER_TABLE_COLUMNS = (
    "layer_index",
    "layer_name",
    "indptr_file",
    "indices_file",
    "weights_file",
    "node_count",
    "edge_count",
    "stored_nnz",
    "directed",
)


def write_layer_table(rows: list[dict[str, object]], out_dir: Path) -> Path:
    """Write the layer metadata table as readable TSV."""

    path = out_dir / "layers.tsv"
    with path.open("w", encoding="utf-8") as handle:
        handle.write("\t".join(LAYER_TABLE_COLUMNS) + "\n")
        for row in rows:
            handle.write("\t".join(str(int(row[key]) if key == "directed" else row[key]) for key in LAYER_TABLE_COLUMNS) + "\n")
    return path


def build_store(
    *,
    multiplex_flist: str,
    out_dir: str,
    limit_layers: int | None = None,
    progress_path: str | None = None,
    write_legacy_text_metadata: bool = True,
    layer_config: dict[str, dict[str, Any]] | None = None,
    pen_families: tuple[str, ...] = ("bulkPEN", "scPEN"),
    induce_non_pen_on_pen_universe: bool = False,
    expected_flist_sha256: str | None = None,
    store_config: dict[str, Any] | None = None,
) -> dict[str, object]:
    """Build the binary multiplex store and return the manifest payload."""

    start_time = time.time()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    if progress_path is None:
        progress_path = str(out_path / "progress.json")

    progress = BuildProgressTracker(
        path=Path(progress_path),
        stage_order=PROGRESS_STAGE_ORDER,
        metadata={
            "source_flist": multiplex_flist,
            "out_dir": str(out_path),
            "limit_layers": limit_layers,
            "write_legacy_text_metadata": write_legacy_text_metadata,
        },
    )
    current_stage = "parse_flist"

    try:
        progress.update(current_stage, "Reading multiplex flist and pinned inputs.")
        flist_sha256 = file_sha256(multiplex_flist)
        if expected_flist_sha256 is not None and flist_sha256 != expected_flist_sha256:
            raise ValueError(f"Flist hash {flist_sha256} does not match the pinned {expected_flist_sha256}.")
        entries = apply_layer_config(parse_flist(multiplex_flist, limit_layers=limit_layers), layer_config or {})
        source_hashes = []
        for entry in entries:
            digest = file_sha256(entry.path)
            if entry.sha256 is not None and digest != entry.sha256:
                raise ValueError(f"Source hash for layer {entry.layer_name} is {digest}, not the pinned {entry.sha256}.")
            source_hashes.append(digest)

        current_stage = "collect_gene_universe"
        pen_entries = [entry for entry in entries if layer_family(entry.layer_name) in pen_families]
        if induce_non_pen_on_pen_universe and not pen_entries:
            raise ValueError("Induction on the PEN universe needs at least one PEN layer.")
        universe_entries = pen_entries if induce_non_pen_on_pen_universe else entries
        progress.update(
            current_stage,
            "Collecting the gene universe.",
            completed_in_stage=0,
            total_in_stage=len(universe_entries),
            metrics={"layers_total": len(universe_entries), "unique_genes": 0},
        )
        genes = collect_gene_universe(
            universe_entries,
            progress_callback=lambda completed, total, entry, unique_genes: progress.update(
                current_stage,
                f"Collected genes from layer {completed}/{total}: {entry.layer_name}",
                completed_in_stage=completed,
                total_in_stage=total,
                metrics={"layers_total": total, "layers_completed": completed, "unique_genes": unique_genes},
            ),
        )
        gene_to_index = {gene_id: index for index, gene_id in enumerate(genes)}
        universe = set(genes) if induce_non_pen_on_pen_universe else None
        num_genes = len(genes)

        current_stage = "write_gene_table"
        progress.update(current_stage, "Writing global gene metadata.", completed_in_stage=0, total_in_stage=1)
        gene_binary_files = write_binary_string_table(
            genes,
            out_path,
            data_filename="genes_data.bin",
            offsets_filename="genes_offsets.bin",
        )
        gene_table_path = write_gene_table(genes, out_path) if write_legacy_text_metadata else None
        progress.update(current_stage, "Global gene metadata written.", completed_in_stage=1, total_in_stage=1)

        current_stage = "build_layers"
        aggregate_parts: list[sparse.csr_matrix] = []
        layer_rows: list[dict[str, object]] = []
        total_layers = len(entries)
        for layer_index, entry in enumerate(entries):
            progress.update(
                current_stage,
                f"Building CSR for layer {layer_index + 1}/{total_layers}: {entry.layer_name}",
                completed_in_stage=layer_index,
                total_in_stage=total_layers,
            )
            is_pen = layer_family(entry.layer_name) in pen_families
            edges, counts = read_layer_edges(entry, universe=None if is_pen else universe)
            sources = np.fromiter((gene_to_index[s] for s, _, _ in edges), dtype=INDEX_DTYPE, count=len(edges))
            targets = np.fromiter((gene_to_index[t] for _, t, _ in edges), dtype=INDEX_DTYPE, count=len(edges))
            weights = np.fromiter((w for _, _, w in edges), dtype=WEIGHT_DTYPE, count=len(edges))

            prefix = f"layer_{layer_index:04d}"
            walk = undirected_view(sources, targets, weights, num_genes)
            aggregate_parts.append(walk)
            if entry.directed:
                outgoing = csr_matrix(sources, targets, weights, num_genes)
                incoming = csr_matrix(targets, sources, weights, num_genes)
                files = write_csr(out_path, prefix, outgoing)
                files.update({f"in_{key}": value for key, value in write_csr(out_path, f"{prefix}_in", incoming).items()})
                files.update({f"undirected_{key}": value for key, value in write_csr(out_path, f"{prefix}_undirected", walk).items()})
                stored_nnz = int(outgoing.nnz)
            else:
                files = write_csr(out_path, prefix, walk)
                stored_nnz = int(walk.nnz)

            layer_rows.append(
                {
                    "layer_index": layer_index,
                    "layer_name": entry.layer_name,
                    "family": layer_family(entry.layer_name),
                    "directed": entry.directed,
                    "induced_on_pen_universe": bool(universe is not None and not is_pen),
                    "source_path": entry.path,
                    "source_sha256": source_hashes[layer_index],
                    "note": entry.note,
                    **counts,
                    "edge_count": len(edges),
                    "node_count": int(np.count_nonzero(np.diff(walk.indptr))),
                    "stored_nnz": stored_nnz,
                    **files,
                }
            )

        current_stage = "write_aggregate"
        progress.update(current_stage, "Writing aggregate graph arrays.", completed_in_stage=0, total_in_stage=1)
        stacked = [part.tocoo() for part in aggregate_parts]
        aggregate = sparse.coo_matrix(
            (
                np.concatenate([part.data for part in stacked]),
                (np.concatenate([part.row for part in stacked]), np.concatenate([part.col for part in stacked])),
            ),
            shape=(num_genes, num_genes),
            dtype=WEIGHT_DTYPE,
        ).tocsr()
        aggregate.sum_duplicates()
        aggregate.eliminate_zeros()
        aggregate.sort_indices()
        aggregate_files = write_csr(out_path, "aggregate", aggregate)
        layer_binary_files = write_binary_layer_metadata(layer_rows, out_path)
        layer_table_path = write_layer_table(layer_rows, out_path) if write_legacy_text_metadata else None
        progress.update(current_stage, "Aggregate graph and layer metadata written.", completed_in_stage=1, total_in_stage=1)

        current_stage = "write_manifest"
        progress.update(current_stage, "Writing final manifest.", completed_in_stage=0, total_in_stage=1)
        manifest = {
            "format_version": STORE_FORMAT_VERSION,
            "store_type": "raw_csr_directory",
            "store_id": (store_config or {}).get("store_id"),
            "source_flist": multiplex_flist,
            "source_flist_sha256": flist_sha256,
            "store_config": store_config,
            "construction": {
                "pen_families": list(pen_families),
                "induce_non_pen_on_pen_universe": induce_non_pen_on_pen_universe,
                "gene_universe": "union of PEN layer endpoints" if induce_non_pen_on_pen_universe else "union of all layer endpoints",
                "undirected_view": "one edge per gene pair; reciprocal arcs keep the larger weight",
                "aggregate": "sum of every layer's undirected view; a derived view for multiplex walks, not a source layer",
            },
            "created_unix_time": int(time.time()),
            "num_genes": num_genes,
            "num_layers": len(entries),
            "num_directed_layers": sum(1 for row in layer_rows if row["directed"]),
            "dtypes": {
                "weights": str(np.dtype(WEIGHT_DTYPE)),
                "indices": str(np.dtype(INDEX_DTYPE)),
                "indptr": str(np.dtype(INDPTR_DTYPE)),
                "directed": "uint8",
            },
            "files": {
                "gene_table": gene_table_path.name if gene_table_path is not None else None,
                "layer_table": layer_table_path.name if layer_table_path is not None else None,
                "binary_metadata": {
                    "genes": gene_binary_files,
                    "layers": layer_binary_files,
                },
                "aggregate": {
                    **aggregate_files,
                    "stored_nnz": int(aggregate.nnz),
                },
            },
            "layers": layer_rows,
            "implementation": {"scripts/build_multiplex_store.py": file_sha256(Path(__file__))},
            "write_legacy_text_metadata": write_legacy_text_metadata,
            "build_time_seconds": round(time.time() - start_time, 3),
        }
        with (out_path / "manifest.json").open("w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
        progress.mark_completed(
            metrics={
                "num_genes": num_genes,
                "num_layers": len(entries),
                "build_time_seconds": manifest["build_time_seconds"],
                "manifest_path": "manifest.json",
            }
        )
        return manifest
    except Exception as exc:
        progress.mark_failed(str(exc), stage=current_stage)
        raise


def build_store_from_config(
    config_path: str | Path,
    *,
    out_dir: str | Path | None = None,
    progress_path: str | None = None,
) -> tuple[dict[str, object], Path]:
    """Build the store a config describes; `out_dir` overrides its output directory."""

    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    target = Path(out_dir) if out_dir is not None else REPO_ROOT / config["output_dir"]
    manifest = build_store(
        multiplex_flist=config["flist"]["path"],
        out_dir=str(target),
        progress_path=progress_path,
        layer_config=config.get("layers", {}),
        pen_families=tuple(config.get("pen_families", ("bulkPEN", "scPEN"))),
        induce_non_pen_on_pen_universe=bool(config.get("induce_non_pen_on_pen_universe", False)),
        expected_flist_sha256=config["flist"].get("sha256"),
        store_config={**config, "config_path": str(config_path), "config_sha256": file_sha256(config_path)},
    )
    return manifest, target


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the command-line interface for store building."""

    parser = argparse.ArgumentParser(description="Build a binary multiplex CSR store.")
    parser.add_argument(
        "--config",
        default=None,
        help=f"Store config JSON. Defaults to {DEFAULT_STORE_CONFIG.relative_to(REPO_ROOT)} when no flist is given.",
    )
    parser.add_argument("--multiplex-flist", default=None, help="Build directly from this flist, without a config.")
    parser.add_argument("--out-dir", default=None, help="Output directory; overrides the config's output_dir.")
    parser.add_argument(
        "--limit-layers",
        type=int,
        default=None,
        help="Optional number of enabled layers to build from a plain flist. Useful for smoke tests.",
    )
    parser.add_argument(
        "--progress-path",
        default=None,
        help="Optional JSON file used to track build progress. Defaults to OUT_DIR/progress.json.",
    )
    parser.add_argument(
        "--no-legacy-text-metadata",
        action="store_true",
        help="Do not write genes.tsv or layers.tsv; emit binary metadata only.",
    )
    return parser


def main() -> None:
    """Command-line entrypoint."""

    args = build_arg_parser().parse_args()
    if args.multiplex_flist is not None:
        if args.out_dir is None:
            raise ValueError("--multiplex-flist needs --out-dir.")
        out_dir = Path(args.out_dir)
        manifest = build_store(
            multiplex_flist=args.multiplex_flist,
            out_dir=str(out_dir),
            limit_layers=args.limit_layers,
            progress_path=args.progress_path,
            write_legacy_text_metadata=not args.no_legacy_text_metadata,
        )
    else:
        manifest, out_dir = build_store_from_config(
            args.config or DEFAULT_STORE_CONFIG,
            out_dir=args.out_dir,
            progress_path=args.progress_path,
        )
    print(
        json.dumps(
            {
                "format_version": manifest["format_version"],
                "num_genes": manifest["num_genes"],
                "num_layers": manifest["num_layers"],
                "num_directed_layers": manifest["num_directed_layers"],
                "out_dir": str(out_dir),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
