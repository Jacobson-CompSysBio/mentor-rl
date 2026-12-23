"""S4 walks: ranks, elbow neighborhoods, leave-one-out support and removals.

Every walk runs through the pinned `rwr_wrapper` build that made the MENTOR-EV
dendrograms, over the flist that the dendrogram build writes for a context, so
S4 neighborhoods and S5 clades describe the same proximity. One call encodes
many seed sets; `WalkRunner.walks` turns the recorded encodings into `Walk`s.

Rules (decisions in shared_memory/agents/s4_question_classes.md):
- ranks order a walk's non-seed universe genes by descending score, and tied
  genes share the lowest rank (`rwr_encoding_desc_min_rank_seed_excluded`);
- the cutoff is `geometric_elbow_v1`: the RWR++ `elbow_point` rule over every
  ranked gene's (rank, score) point, and a gene is inside the neighborhood when
  its rank is below the cutoff;
- only genes in the walk's multiplex are ranked. A universe gene that a layer
  scope or a removal leaves without edges scores 0 and has no rank;
- a gene is reachable when its score is above 0.

Vector questions use Spearman distance only, from rwr_wrapper's own matrix
(`WalkRunner.distances`), the matrix the MENTOR-EV dendrograms were cut from.
Pearson and dot product on the raw encodings measure each seed's own restart
mass rather than its neighborhood (pilot: Pearson about -1/n for any pair).
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from scripts.build_context_dendrograms import expected_leaves, write_flist
from ..source_foundation import require
from ..sources import file_sha256


RANKING = "rwr_encoding_desc_min_rank_seed_excluded"
CUTOFF = "geometric_elbow_v1"
RUNTAG = "s4"


def context_task(store, context):
    """The dendrogram build's walk task for a lattice context: backbone and PEN layers in store order."""
    pen = context["pen_layers"]
    layers = [name for name in store.layers if name in context["backbone_layers"] or name in pen]
    return {"pen_layers": pen, "layers": layers, "num_genes": context["num_genes"]}


def seed_key(genes):
    return tuple(sorted(genes))


@dataclass(frozen=True, eq=False)
class Walk:
    seeds: tuple[str, ...]
    universe: np.ndarray  # context genes in ID order, shared by every walk of a call
    present: np.ndarray   # universe mask of genes in this walk's multiplex
    values: np.ndarray    # the recorded encoding over the universe, seeds included; 0 where absent
    order: np.ndarray     # universe indices of present non-seed genes, best first
    scores: np.ndarray    # scores in that order
    ranks: np.ndarray     # min ranks in that order

    @classmethod
    def from_scores(cls, seeds, universe, present, values):
        candidates = np.flatnonzero(present & ~np.isin(universe, seeds))
        # Universe indices follow gene-ID order, so a stable sort breaks score ties by gene ID.
        order = candidates[np.argsort(-values[candidates], kind="stable")]
        ordered = values[order]
        ranks = np.searchsorted(-ordered, -ordered, side="left") + 1
        return cls(seed_key(seeds), universe, present, values, order, ordered, ranks)

    @cached_property
    def _position(self):
        position = np.full(len(self.universe), -1, dtype=np.int64)
        position[self.order] = np.arange(len(self.order))
        return position

    @cached_property
    def _index(self):
        return {gene: index for index, gene in enumerate(self.universe)}

    def position(self, gene):
        """The gene's 0-based place in the ranking, or None for a seed, an absent gene or one outside the context."""
        index = self._index.get(gene)
        position = -1 if index is None else int(self._position[index])
        return position if position >= 0 else None

    def rank(self, gene):
        """The gene's rank, or None for a seed or a gene this walk's multiplex lacks."""
        position = self.position(gene)
        return None if position is None else int(self.ranks[position])

    def score(self, gene):
        position = self.position(gene)
        return None if position is None else float(self.scores[position])

    def gene_at(self, position):
        return str(self.universe[self.order[position]])

    def entry(self, gene):
        """What `rwr` reports for a query gene."""
        return {"gene": gene, "rank": self.rank(gene), "score": self.score(gene)}

    def top(self, k):
        return [self.entry(self.gene_at(position)) for position in range(min(k, len(self.order)))]

    def first_position(self, rank):
        """The first ranked place whose rank is at least `rank`."""
        return int(np.searchsorted(self.ranks, rank, side="left"))

    @cached_property
    def reachable(self):
        """Present non-seed genes with a score above 0."""
        return int(np.count_nonzero(self.scores > 0))

    @cached_property
    def cutoff(self):
        """`geometric_elbow_v1`: the point farthest from the line joining the curve's endpoints."""
        x, y = self.ranks.astype(float), self.scores
        require(len(x) >= 2, "An elbow needs at least two ranked genes")
        start, end = int(np.argmin(x)), int(np.argmax(x))
        dx, dy = x[end] - x[start], y[end] - y[start]
        return int(x[np.argmax(np.abs(dx * (y[start] - y) - dy * (x[start] - x)))])

    @cached_property
    def neighborhood(self):
        return frozenset(self.universe[self.order[self.ranks < self.cutoff]])

    def summary(self):
        return {"cutoff": self.cutoff, "ranked_genes": len(self.order), "reachable": self.reachable}


@dataclass(frozen=True, eq=False)
class Distances:
    """Spearman distances between the single-gene walks of every context gene (rwr_wrapper's matrix)."""
    genes: np.ndarray  # matrix order
    lower: np.ndarray  # strict lower triangle by rows: d(i, j) for j < i sits at i * (i - 1) / 2 + j

    @cached_property
    def index(self):
        return {gene: i for i, gene in enumerate(self.genes)}

    def row(self, gene):
        """Distances from `gene` to every matrix gene, with NaN at the gene itself."""
        i = self.index[gene]
        j = np.arange(len(self.genes), dtype=np.int64)
        low, high = np.minimum(i, j), np.maximum(i, j)
        positions = high * (high - 1) // 2 + low
        positions[i] = 0
        row = self.lower[positions]
        row[i] = np.nan
        return row

    def value(self, a, b):
        i, j = sorted((self.index[a], self.index[b]))
        return float(self.lower[j * (j - 1) // 2 + i])

    def percentile(self, value):
        """Share of all gene pairs of the context with a smaller distance, in percent."""
        return float(100 * np.count_nonzero(self.lower < value) / len(self.lower))


class WalkRunner:
    """Run seed sets through the pinned `rwr_wrapper` on one lattice context.

    Call from inside a Slurm allocation: each call is one `srun` step on one node.
    """

    def __init__(self, walk, store, context, scratch):
        require(file_sha256(Path(walk["rwr_program"])) == walk["rwr_sha256"], "RWR executable changed")
        self.walk, self.store = walk, store
        self.task = context_task(store, context)
        mask = expected_leaves(store, self.task)
        self.universe = np.array([gene for gene, keep in zip(store.genes, mask) if keep])
        self.index = {gene: index for index, gene in enumerate(self.universe)}
        self.work = Path(scratch)
        self.layers = [name for name, _ in write_flist(store, self.task, self.work)]
        self._multiplex_genes, self._edge_cache = {}, {}

    def walks(self, seed_sets, *, layers=None, without_node=None):
        """Walk from each seed set over the context's layers, a layer scope, or every layer without one gene's edges.

        Returns walks keyed by sorted seed tuple. A seed set with a gene that the
        walk's multiplex lacks gets no walk: RWR++ would silently drop that seed,
        and a task left without a seed set hangs rwr_wrapper's gathers.
        """
        present = self.multiplex_genes(layers, without_node)
        requested = [seeds for seeds in dict.fromkeys(seed_key(seeds) for seeds in seed_sets)
                     if present[[self.index[gene] for gene in seeds]].all()]
        if not requested:
            return {}
        with TemporaryDirectory(prefix="walks-", dir=self.work) as tmp:
            out = Path(tmp)
            flist = self._flist(out, layers, without_node)
            seed_file = out / "seeds.tsv"
            seed_file.write_text("".join(f"set{i}\t" + "\t".join(seeds) + "\n" for i, seeds in enumerate(requested)))
            # Every rank must receive a seed set, or rwr_wrapper's gathers do not match.
            self._run(flist, out, min(8, len(requested)), "-s", str(seed_file), "--record_encodings")
            return self._read(out / f"{RUNTAG}_encodings.tsv", requested)

    def distances(self):
        """The Spearman distance matrix between single-gene walks of every context gene."""
        with TemporaryDirectory(prefix="distances-", dir=self.work) as tmp:
            out = Path(tmp)
            self._run(self.work / "flist.tsv", out, 8)
            path = out / f"{RUNTAG}_{self.walk['distance']}_dist_matrix_distributed.tsv"
            with path.open(encoding="ascii") as handle:
                genes = handle.readline().rstrip("\n").split("\t")[1:]
                require(sorted(genes) == list(self.universe), "Distance matrix genes differ from the context universe")
                lower = np.empty(len(genes) * (len(genes) - 1) // 2)
                for i, line in enumerate(handle):
                    fields = line.split("\t", i + 1)
                    require(fields[0] == genes[i], f"Distance matrix row {i} is out of order")
                    lower[i * (i - 1) // 2:i * (i + 1) // 2] = np.array(fields[1:i + 1], dtype=float)
            require(i == len(genes) - 1, "Distance matrix is incomplete")
        return Distances(np.array(genes), lower)

    def multiplex_genes(self, layers=None, without_node=None):
        """Universe mask of the genes a walk's multiplex holds: those with an edge that `write_flist` keeps in
        `layers` (default: every walk layer), not counting edges of `without_node`."""
        key = (None if layers is None else tuple(layers), without_node)
        if key not in self._multiplex_genes:
            rows, cols = self._edges(self.layers if layers is None else layers)
            if without_node is not None:
                node = self.index[without_node]
                rows = rows[(rows != node) & (cols != node)]
            mask = np.zeros(len(self.universe), dtype=bool)
            mask[rows] = True
            self._multiplex_genes[key] = mask
        return self._multiplex_genes[key]

    def components(self, layers):
        """Connected-component labels over the universe in the union of `layers`; -1 where absent."""
        rows, cols = self._edges(layers)
        n = len(self.universe)
        graph = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
        labels = connected_components(graph, directed=False)[1]
        labels[~self.multiplex_genes(layers)] = -1
        return labels

    def neighbors(self, gene):
        """Genes sharing an edge with `gene` in any walk layer, inside the universe."""
        rows, cols = self._edges(self.layers)
        return sorted({str(self.universe[i]) for i in cols[rows == self.index[gene]]})

    def _edges(self, layers):
        """Universe-index endpoints of the edges `write_flist` keeps for `layers`, both directions."""
        key = tuple(layers)
        if key in self._edge_cache:
            return self._edge_cache[key]
        rows, cols = [], []
        for layer in layers:
            offsets, columns, _ = self.store.walk_csr(layer)
            sources = np.repeat(np.arange(len(offsets) - 1, dtype=np.int64), np.diff(offsets).astype(np.int64))
            source, target = self.local[sources], self.local[columns]
            keep = (source >= 0) & (target >= 0)
            rows.append(source[keep])
            cols.append(target[keep])
        self._edge_cache = {key: (np.concatenate(rows), np.concatenate(cols))}  # keep only the latest layer set
        return self._edge_cache[key]

    @cached_property
    def outside_store_genes(self):
        """Full-brain store genes outside this context's universe."""
        return [gene for gene in self.store.genes if gene not in self.index]

    @cached_property
    def universe_rows(self):
        return np.array([self.store.gene_index[gene] for gene in self.universe])

    @cached_property
    def local(self):
        """Universe index of every store gene, or -1 outside the universe."""
        local = np.full(len(self.store.genes), -1, dtype=np.int64)
        local[self.universe_rows] = np.arange(len(self.universe))
        return local

    def _flist(self, out, layers, without_node):
        lines = (self.work / "flist.tsv").read_text().splitlines()
        if layers is None and without_node is None:
            return self.work / "flist.tsv"
        if layers is not None:
            chosen = set(layers)
            require(chosen <= set(self.layers), f"Not walk layers of this context: {sorted(chosen - set(self.layers))}")
            lines = [line for line in lines if line.split("\t")[1] in chosen]
        if without_node is not None:
            edited = []
            for i, line in enumerate(lines):
                source, name = line.split("\t")
                path = out / f"without_node_{i}.tsv"
                # Ensembl IDs have a fixed length, so a fixed-string match finds exactly the gene's edges.
                with path.open("w") as handle:
                    grep = subprocess.run(["grep", "-v", "-F", without_node, source], stdout=handle)
                require(grep.returncode in (0, 1), f"Could not remove {without_node} from {source}")
                if sum(1 for _ in path.open()) > 1:  # as in write_flist, a layer left empty is dropped
                    edited.append(f"{path}\t{name}")
            lines = edited
        flist = out / "flist.tsv"
        flist.write_text("\n".join(lines) + "\n")
        return flist

    def _run(self, flist, out, tasks, *arguments):
        walk = self.walk
        subprocess.run(["srun", "-N1", f"-n{tasks}", "-c7", "--gpus-per-task=1", "--gpu-bind=closest",
                        "--kill-on-bad-exit=1", walk["rwr_program"], "-f", str(flist), "-o", f"{out}/",
                        "--runtag", RUNTAG, "--restart", str(walk["restart"]), "--delta", str(walk["delta"]),
                        "--threshold", str(walk["threshold"]), "--reduction_method", walk["reduction"],
                        "--distance_metric", walk["distance"], *arguments], check=True, cwd=out,
                       timeout=walk["call_timeout_seconds"])

    def _read(self, path, requested):
        # rwr_wrapper labels each encoding with its seed genes joined by "_".
        wanted = {"_".join(seeds): seeds for seeds in requested}
        walks = {}
        with path.open(encoding="ascii") as handle:
            header = handle.readline().rstrip("\n").split("\t")
            require(header[0] == "INDEX", f"Unexpected encoding header in {path}")
            columns = np.array([self.index[gene] for gene in header[1:]])
            present = np.zeros(len(self.universe), dtype=bool)
            present[columns] = True
            for line in handle:
                label, _, values = line.rstrip("\n").partition("\t")
                if label not in wanted:
                    continue
                scores = np.zeros(len(self.universe))
                scores[columns] = np.array(values.split("\t"), dtype=float)
                walks[wanted[label]] = Walk.from_scores(wanted[label], self.universe, present, scores)
        return walks


def band(rank, cutoff, multiples):
    """The rank band relative to the cutoff: inside, then one band per multiple, then far beyond."""
    if rank < cutoff:
        return "inside"
    for name, multiple in zip(("just_beyond", "moderately_beyond"), multiples, strict=True):
        if rank < multiple * cutoff:
            return name
    return "far_beyond"


def without_each(genes):
    """Seed sets that leave out one gene each, in sorted gene order."""
    genes = seed_key(genes)
    require(len(genes) >= 2, "Leaving one out needs at least two genes")
    return [tuple(gene for gene in genes if gene != left) for left in genes]


def loo_support(members, walks):
    """S4.5: each member's rank in the walk from the other members; supported when below that walk's cutoff."""
    support = []
    for left, rest in zip(seed_key(members), without_each(members)):
        walk = walks[rest]
        rank = walk.rank(left)
        support.append({"gene": left, "rank": rank, "cutoff": walk.cutoff, "supported": rank < walk.cutoff})
    return support


def is_module(support, share):
    """A set is a module when at least `share` (a fraction such as "1/3") of its members are supported."""
    return sum(row["supported"] for row in support) >= Fraction(share) * len(support)


def seed_removal(seeds, walks):
    """S4.6.2: each seed's removal, as the Jaccard overlap of the neighborhoods with and without it.

    The removed seed is excluded from both neighborhoods; the seed with the lowest
    overlap changes the neighborhood most.
    """
    full = walks[seed_key(seeds)].neighborhood
    rows = []
    for left, rest in zip(seed_key(seeds), without_each(seeds)):
        reduced = walks[rest].neighborhood - {left}
        union = full | reduced
        rows.append({"seed": left, "overlap": len(full & reduced) / len(union) if union else 1.0,
                     "size_with": len(full), "size_without": len(reduced)})
    return rows


def proximity_change(before, after, tolerance):
    """S4.6.1: unchanged when the after rank is within a factor of the before rank."""
    if after <= before * tolerance and before <= after * tolerance:
        return "unchanged"
    return "closer" if after < before else "farther"
