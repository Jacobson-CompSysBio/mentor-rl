"""Sample S4 question seeds on one lattice context.

A seed is one question instance: the subjects the question names (seed set,
query genes, layer scope, removal), the runtime evidence that answers it, and
how it was drawn. Every value comes from pinned rwr_wrapper walks on the seed's
own context (walks.py). Rendering turns seeds into rows later.

`ContextSeeds.build` plans the questions, batches their walks into a few
rwr_wrapper calls (one per layer scope or removal), and emits seeds:
1. on vector contexts, the Spearman matrix of every gene, and the vector questions;
2. single-gene walks of genes drawn uniformly from the context universe;
3. seed sets, member sets and their leave-one-out sets, removal subsets, layer
   scopes, removed layers and a partner context, walked together;
4. removed nodes, which are drawn from the walks of step 3.

Split units are fixed before acceptance (S3 rule): the walk's seed set for walk
questions, the member set for leave-one-out questions, the compared genes for
vector questions. A context keeps a unit once per type, and at most `caps[type]`
seeds per type and stratum.

Draws, recorded on every seed with their probabilities:
- single genes: uniform over the context universe;
- seed sets: one gene with probability `single_seed_share`; otherwise a size
  log-uniform over `seed_set_size`, filled with uniform genes (probability
  `random_set_share`) or with a gene and members of its neighborhood;
- query genes and module members: a ranked place log-uniform over the walk's
  ranking (members: over the neighborhood), so near ranks are well covered;
- band candidates: a band uniformly among the non-empty ones, then a ranked
  place log-uniform within it. The band is read back from the gene's rank.
"""

from collections import Counter, defaultdict
from time import monotonic

import numpy as np
from scipy.stats import spearmanr

from .walks import band, is_module, loo_support, proximity_change, seed_key, seed_removal, without_each
from ..s3.sampling import subject_split


TYPES = tuple(f"S4.{family}.{case}" for family, count in enumerate((4, 3, 4, 3, 4, 3, 2), 1)
              for case in range(1, count + 1))
BANDS = ("just_beyond", "moderately_beyond", "far_beyond")
OUTCOMES = ("closer", "farther", "unchanged")
STRATA = {
    "S4.1.3": ("answered", "seed_set", "scope"),
    "S4.2.3": ("one_unreachable", "both_unreachable"),
    "S4.3.2": BANDS,
    "S4.4.2": ("inside", *BANDS),
    "S4.4.3": ("shared", "disjoint"),
    "S4.5.2": BANDS,
    "S4.6.1": OUTCOMES,
    "S4.6.3": OUTCOMES,
    "S4.7.1": ("close", "typical", "far"),
    "S4.7.2": ("seed_set", "scope", "context", "none"),
}
BANDED = ("S4.3.2", "S4.4.2", "S4.5.2")
VECTOR = ("S4.1.2", "S4.2.2", "S4.3.3", "S4.7.1")  # these need the Spearman matrix of every context gene
ALL = ("all",)


def strata(kind):
    return STRATA.get(kind, ("all",))


def layers_of(scope):
    """How a seed names its scope: "all", or the layer list."""
    return "all" if scope == ALL else list(scope[1:])


class ContextSeeds:
    def __init__(self, runner, context, split, config, caps, rng, *, vectors=False, outside=(), partner=None):
        self.runner, self.context, self.split, self.caps, self.rng = runner, context, split, caps, rng
        self.rules, self.draw = config["rules"], config["sampling"]
        self.multiples, self.metric = self.rules["band_multiples"], self.rules["vector_metric"]
        self.vectors, self.outside, self.partner = vectors, outside, partner
        self.cid = context["multiplex_id"]
        self.genes = [str(gene) for gene in runner.universe]
        self.walks, self.pending = defaultdict(dict), defaultdict(set)
        self.proposals, self.seeds = [], []
        self.counts, self.units, self.rejected = Counter(), defaultdict(set), Counter()
        self.distances, self.partner_context, self.calls, self.checks = None, None, [], {}

    # Split units and emission

    def allowed(self, genes):
        return subject_split(self.cid, list(genes), self.draw)[1] == self.split

    def wants(self, kind, stratum="all"):
        return self.counts[kind, stratum] < self.caps[kind]

    def emit(self, proposal, subjects, evidence, sampling=None, *, unit=None, stratum=None):
        kind = proposal["kind"]
        stratum = stratum or proposal.get("stratum", "all")
        if not self.wants(kind, stratum):
            self.rejected[kind, "stratum_full"] += 1
            return
        key, split = subject_split(self.cid, list(unit or subjects["seeds"]), self.draw)
        if split != self.split or key in self.units[kind]:
            self.rejected[kind, "split_or_repeat"] += 1
            return
        self.units[kind].add(key)
        self.counts[kind, stratum] += 1
        self.seeds.append({"type": kind, "stratum": stratum, "split": self.split, "multiplex_id": self.cid,
                           "graph_version": self.context["graph_version"], "split_unit": key, "subjects": subjects,
                           "evidence": evidence, "sampling": proposal.get("sampling", {}) | (sampling or {})})

    def reject(self, proposal, reason):
        self.rejected[proposal["kind"], reason] += 1

    def propose(self, kind, count=None, **fields):
        """`count` proposals per stratum (default: the cap times `proposals_per_seed`), cycling through the strata."""
        count = self.caps[kind] * self.draw["proposals_per_seed"] if count is None else count
        return [{"kind": kind, "stratum": stratum, **fields} for _ in range(count) for stratum in strata(kind)]

    # Walks

    def need(self, seeds, scope=ALL):
        key = seed_key(seeds)
        self.pending[scope].add(key)
        return key

    def walk(self, seeds, scope=ALL):
        return self.walks[scope].get(seed_key(seeds))

    def run(self):
        for scope, sets in sorted(self.pending.items()):
            todo = [seeds for seeds in sorted(sets) if seeds not in self.walks[scope]]
            if not todo:
                continue
            start = monotonic()
            if scope[0] == "partner":
                result = self.partner_context[1].walks(todo)
            elif scope[0] == "without_layer":
                result = self.runner.walks(todo, layers=[name for name in self.runner.layers if name != scope[1]])
            elif scope[0] == "without_node":
                result = self.runner.walks(todo, without_node=scope[1])
            else:
                result = self.runner.walks(todo, layers=None if scope == ALL else list(scope[1:]))
            self.walks[scope].update(result)
            self.calls.append({"scope": scope[0], "walks": len(todo), "seconds": round(monotonic() - start, 2)})
        self.pending.clear()

    # Draws

    def log_uniform(self, low, high):
        """An integer in [low, high) drawn log-uniformly (low >= 1), with its probability."""
        value = min(int(np.exp(self.rng.uniform(np.log(low), np.log(high)))), high - 1)
        return value, float(np.log((value + 1) / value) / np.log(high / low))

    def size(self, bounds):
        return self.log_uniform(bounds[0], bounds[1] + 1)

    def choose(self, values):
        return values[int(self.rng.integers(len(values)))]

    def place(self, walk, low, high):
        """The gene at a ranked place in [low, high), log-uniform over 1-based places."""
        value, probability = self.log_uniform(low + 1, high + 1)
        return walk.gene_at(value - 1), {"place": value - 1, "places": [low, high], "probability": probability}

    def inside(self, walk):
        return walk.first_position(walk.cutoff)

    def band_of(self, walk, gene):
        return band(walk.rank(gene), walk.cutoff, self.multiples)

    def band_place(self, walk, wanted=None):
        """A gene beyond the cutoff, from the wanted band or a band drawn uniformly among the non-empty ones."""
        c = walk.cutoff
        edges = [walk.first_position(rank) for rank in (c, self.multiples[0] * c, self.multiples[1] * c)]
        edges.append(len(walk.order))
        ranges = {name: (edges[i], edges[i + 1]) for i, name in enumerate(BANDS) if edges[i] < edges[i + 1]}
        if wanted is None and ranges:
            wanted = self.choose(sorted(ranges))
        if wanted not in ranges:
            return None
        gene, draw = self.place(walk, *ranges[wanted])
        return gene, draw | {"band_probability": 1 / len(ranges) if wanted is None else 1.0}

    def module(self, walk, seed, size):
        """The seed gene plus up to size - 1 distinct members drawn from its neighborhood."""
        inside = self.inside(walk)
        members = {seed}
        for _ in range(4 * size):
            if len(members) == min(size, inside + 1):
                break
            members.add(self.place(walk, 0, inside)[0])
        return seed_key(members)

    def seed_set(self, *, min_size=1, genes=None):
        """A walk seed set of at least `min_size` genes whose split unit belongs to this context's split,
        redrawn up to `redraws` times; (None, None) when no draw qualifies."""
        for _ in range(self.draw["redraws"]):
            seeds, draw = self.draw_seed_set(min_size, genes)
            if len(seeds) >= min_size and self.allowed(seeds):
                return seeds, draw
        return None, None

    def draw_seed_set(self, min_size, genes):
        """One walked single gene, a module around one, or uniform genes."""
        singles = [gene for gene in self.singles if genes is None or gene in genes]
        if min_size == 1 and self.rng.random() < self.draw["single_seed_share"]:
            return (self.choose(singles),), {"set": "single", "size_probability": self.draw["single_seed_share"]}
        size, probability = self.size(self.draw["seed_set_size"])
        if self.rng.random() < self.draw["random_set_share"]:
            pool = self.genes if genes is None else sorted(genes)
            seeds = seed_key(self.rng.choice(pool, min(size, len(pool)), replace=False).tolist())
            return seeds, {"set": "random", "size": size, "size_probability": probability}
        seed = self.choose(singles)
        members = self.module(self.walk((seed,)), seed, size)
        if genes is not None:
            members = seed_key(set(members) & genes)
        return members, {"set": "module", "module_seed": seed, "size": size, "size_probability": probability}

    # Planning

    def build(self):
        self.allowed_mask = np.array([self.allowed([gene]) for gene in self.genes])
        if self.vectors:
            start = monotonic()
            self.distances = self.runner.distances()
            self.calls.append({"scope": "distances", "walks": len(self.genes), "seconds": round(monotonic() - start, 2)})
            self.plan_vectors()
        allowed = [gene for gene, keep in zip(self.genes, self.allowed_mask) if keep]
        count = min(self.draw["singles"], len(allowed))
        self.singles = sorted(self.rng.choice(allowed, count, replace=False).tolist())
        for gene in self.singles:
            self.need((gene,))
        self.run()
        self.scopes = self.draw_scopes()
        self.plan_walk_questions()
        self.plan_support()
        self.plan_scoped()
        self.plan_layer_removal()
        self.plan_context_pairs()
        self.run()
        self.plan_node_removal()
        self.run()
        self.check_spearman()
        for proposal in self.proposals:
            if self.wants(proposal["kind"], proposal["stratum"]) or proposal["kind"] in OPEN_STRATA:
                getattr(self, EMIT[proposal["kind"]])(proposal)
        return self.seeds

    def draw_scopes(self):
        """A single layer and a few layers, as named layer scopes (sorted in the context's layer order)."""
        layers = self.runner.layers
        if len(layers) < 2:
            return []
        scopes = [("layers", self.choose(layers))]
        if len(layers) > 2:
            count = int(self.rng.integers(self.draw["scope_layers"][0], min(self.draw["scope_layers"][1], len(layers) - 1) + 1))
            chosen = set(self.rng.choice(layers, count, replace=False).tolist())
            scopes.append(("layers", *(name for name in layers if name in chosen)))
        return scopes[:self.draw["scopes_per_context"]]

    def scope_for(self, seeds):
        """The full multiplex, or with probability `scoped_share` a context scope where every seed has edges."""
        if not self.scopes or self.rng.random() >= self.draw["scoped_share"]:
            return ALL
        scope = self.choose(self.scopes)
        return scope if self.runner.multiplex_genes(scope[1:])[[self.runner.index[g] for g in seeds]].all() else ALL

    def plan_vectors(self):
        """Anchors draw their partners from their own Spearman row, so near pairs are well covered."""
        d = self.distances
        self.thresholds = [float(v) for v in np.percentile(d.lower, self.rules["percentile_classes"])]
        rows = {}

        def row(anchor):
            if anchor not in rows:
                values = d.row(anchor)
                rows[anchor] = values, np.lexsort((d.genes, values))[:-1]  # the anchor's own NaN sorts last
            return rows[anchor]

        def partner(anchor):
            values, order = row(anchor)
            value, probability = self.log_uniform(1, len(order) + 1)
            return str(d.genes[order[value - 1]]), {"closeness_place": value - 1, "probability": probability}

        def partners(anchor, count):
            """Partners redrawn on the same anchor until the compared genes' unit belongs to this split."""
            for _ in range(self.draw["redraws"]):
                drawn = [partner(anchor) for _ in range(count)]
                if self.allowed([anchor, *(gene for gene, _ in drawn)]):
                    break
            return drawn

        allowed = [gene for gene, keep in zip(self.genes, self.allowed_mask) if keep]
        for proposal in self.propose("S4.1.2") + self.propose("S4.2.2") + self.propose("S4.3.3"):
            anchor = self.choose(allowed if proposal["kind"] == "S4.3.3" else self.genes)
            others = partners(anchor, {"S4.1.2": 1, "S4.2.2": 2, "S4.3.3": 0}[proposal["kind"]])
            proposal |= {"anchor": anchor, "genes": [gene for gene, _ in others],
                         "sampling": {"partners": [draw for _, draw in others]}}
            if proposal["kind"] == "S4.3.3":
                k, probability = self.size(self.draw["top_k"])
                proposal |= {"k": k, "order": row(anchor), "sampling": {"k_probability": probability}}
            self.proposals.append(proposal)
        for proposal in self.propose("S4.7.1", count=self.caps["S4.7.1"] * self.draw["proposals_per_seed"] * 3):
            anchor = self.choose(self.genes)
            values, order = row(anchor)
            low, high = self.thresholds
            classes = {"close": order[values[order] < low], "typical": order[(values[order] >= low) & (values[order] <= high)],
                       "far": order[values[order] > high]}
            classes = {name: members for name, members in classes.items() if len(members)}
            for _ in range(self.draw["redraws"]):
                name = self.choose(sorted(classes))
                gene = str(d.genes[self.choose(classes[name])])
                if self.allowed([anchor, gene]):
                    break
            proposal |= {"anchor": anchor, "genes": [gene],
                         "sampling": {"drawn_class": name, "class_probability": 1 / len(classes),
                                      "gene_probability": 1 / len(classes[name])}}
            self.proposals.append(proposal)

    def plan_walk_questions(self):
        for kind in ("S4.1.1", "S4.2.1", "S4.3.1", "S4.3.2", "S4.6.2", "S4.6.3"):
            for proposal in self.propose(kind):
                seeds, draw = self.seed_set(min_size=2 if kind == "S4.6.2" else 1)
                if seeds is None:
                    continue
                scope = self.scope_for(seeds) if kind in ("S4.1.1", "S4.3.1") else ALL
                proposal |= {"seeds": self.need(seeds, scope), "scope": scope, "sampling": {"seed_set": draw}}
                if kind == "S4.6.2":
                    for rest in without_each(seeds):
                        self.need(rest)
                self.proposals.append(proposal)
        for kind in ("S4.4.1", "S4.4.2"):
            for proposal in self.propose(kind):
                proposal |= {"seeds": (self.choose(self.singles),), "scope": ALL}
                self.proposals.append(proposal)
        small = [gene for gene in self.singles if 0 < len(self.walk((gene,)).neighborhood) <= self.draw["listed_neighborhood_cap"]]
        for proposal in self.propose("S4.4.3"):
            if not small:
                break
            first = self.choose(small)
            walk = self.walk((first,))
            # Shared overlaps need a partner from the first gene's neighborhood; most of those exceed the listing
            # cap, so each proposal walks several and keeps the first that fits.
            near = proposal["stratum"] == "shared"
            partners = [self.place(walk, 0, self.inside(walk))[0] if near else self.choose(small)
                        for _ in range(self.draw["overlap_partners"])]
            partners = [self.need((gene,)) for gene in dict.fromkeys(partners)
                        if gene != first and self.allowed([(first,), (gene,)])]
            proposal |= {"first": (first,), "partners": partners,
                         "sampling": {"partner": "neighborhood" if near else "uniform"}}
            self.proposals.append(proposal)
        for proposal in self.propose("S4.1.4"):
            seeds, draw = self.seed_set()
            if seeds is None:
                continue
            proposal |= {"seeds": seeds, "target": self.choose(self.genes), "sampling": {"seed_set": draw}}
            self.proposals.append(proposal)
        for kind in ("S4.1.3", "S4.7.2"):
            for proposal in self.propose(kind):
                variant = proposal["stratum"]
                if variant == "context" or variant == "scope" and not self.scopes:
                    continue
                seeds, draw = self.seed_set()
                if seeds is None:
                    continue
                scope = ALL
                asked_seeds, asked_scope = seeds, scope
                if variant == "seed_set":
                    if len(seeds) > 1:
                        left = self.choose(seeds)
                        asked_seeds = tuple(gene for gene in seeds if gene != left)
                    elif self.inside(self.walk(seeds)):
                        walk = self.walk(seeds)
                        asked_seeds = seed_key([*seeds, self.place(walk, 0, self.inside(walk))[0]])
                    else:
                        continue
                elif variant == "scope":
                    asked_scope = self.choose(self.scopes)
                    if not self.runner.multiplex_genes(asked_scope[1:])[[self.runner.index[g] for g in seeds]].all():
                        continue
                proposal |= {"seeds": self.need(seeds, scope), "scope": scope, "asked_seeds": self.need(asked_seeds, asked_scope),
                             "asked_scope": asked_scope, "sampling": {"seed_set": draw}}
                self.proposals.append(proposal)

    def plan_support(self):
        """Member sets for leave-one-out questions: modules, modules padded from one band, and uniform genes."""
        for kind in ("S4.5.1", "S4.5.2", "S4.5.3", "S4.5.4"):
            # Every member supported is rarer, so S4.5.3 proposes twice as many modules.
            count = self.caps[kind] * self.draw["proposals_per_seed"] * (2 if kind == "S4.5.3" else 1)
            for proposal in self.propose(kind, count=count):
                for _ in range(self.draw["redraws"]):
                    drawn = self.member_set(kind, proposal["stratum"])
                    if drawn and self.allowed(drawn[0]):
                        break
                else:
                    continue
                members, added, draw = drawn
                for rest in without_each(members):
                    self.need(rest)
                proposal |= {"members": members, "added": added, "sampling": draw}
                self.proposals.append(proposal)

    def member_set(self, kind, stratum):
        """Members, band of each added gene, and the draw; None when no set of at least three genes came out."""
        size, probability = self.size(self.draw["member_set_size"])
        origin = {"S4.5.1": self.choose(["module", "padded"]), "S4.5.2": "padded", "S4.5.3": "module",
                  "S4.5.4": "random" if self.rng.random() < .75 else "padded"}[kind]
        draw = {"origin": origin, "size": size, "size_probability": probability}
        added = {}
        if origin == "random":
            return seed_key(self.rng.choice(self.genes, size, replace=False).tolist()), added, draw
        seed = self.choose(self.singles)
        walk = self.walk((seed,))
        members = self.module(walk, seed, size)
        if origin == "padded":
            wanted = stratum if kind == "S4.5.2" else None
            for _ in range(int(self.rng.integers(1, max(1, len(members) // 3) + 1))):
                gene = self.band_place(walk, wanted)
                if gene and gene[0] not in members:
                    added[gene[0]] = self.band_of(walk, gene[0])
            if not added:
                return None
            members = seed_key([*members, *added])
        if len(members) < 3:
            return None
        return members, added, draw | {"module_seed": seed}

    def plan_scoped(self):
        """Unreachable genes and short rankings come from components of a scope's union graph."""
        for scope in self.scopes:
            labels = self.runner.components(scope[1:])
            present = np.flatnonzero(labels >= 0)
            sizes = np.bincount(labels[present])
            seeds_pool = present[self.allowed_mask[present]]
            for proposal in self.propose("S4.2.3"):
                if not len(seeds_pool):
                    break
                seed = int(self.choose(seeds_pool))
                others = present[labels[present] != labels[seed]]
                if not len(others):
                    break
                unreachable = [self.genes[i] for i in self.rng.choice(others, min(2, len(others)), replace=False)]
                seeds = (self.genes[seed],)
                proposal |= {"seeds": self.need(seeds, scope), "scope": scope, "unreachable": unreachable,
                             "sampling": {"seed_probability": 1 / len(seeds_pool), "unreachable_pool": len(others)}}
                self.proposals.append(proposal)
            top = self.draw["top_k"][1]
            small = seeds_pool[(sizes[labels[seeds_pool]] >= 2) & (sizes[labels[seeds_pool]] <= top)]
            for proposal in self.propose("S4.3.4"):
                if not len(small):
                    break
                seed = int(self.choose(small))
                # Every other gene of the seed's component is reachable, so any k above its size minus one is short.
                k, probability = self.log_uniform(int(sizes[labels[seed]]), top + 1)
                proposal |= {"seeds": self.need((self.genes[seed],), scope), "scope": scope, "k": k,
                             "sampling": {"seed_pool": len(small), "k_probability": probability}}
                self.proposals.append(proposal)

    def plan_layer_removal(self):
        layers = self.runner.layers
        if len(layers) < 2:
            return
        removed = self.rng.choice(layers, min(self.draw["removed_layers_per_context"], len(layers)), replace=False)
        per_layer = -(-self.caps["S4.6.1"] * self.draw["proposals_per_seed"] * len(OUTCOMES) // len(removed))
        for layer in removed.tolist():
            for _ in range(per_layer):
                seed = self.choose(self.singles)
                self.need((seed,), ("without_layer", layer))
                self.proposals.append({"kind": "S4.6.1", "stratum": "any", "seeds": (seed,), "layer": layer,
                                       "sampling": {"removed_layer_probability": len(removed) / len(layers)}})

    def plan_context_pairs(self):
        if self.partner is None or not self.wants("S4.7.2", "context"):
            return
        self.partner_context = self.partner()
        if self.partner_context is None:
            return
        shared = set(self.genes) & set(self.partner_context[1].index)
        for proposal in self.propose("S4.7.2"):
            if proposal["stratum"] != "context" or not any(gene in shared for gene in self.singles):
                continue
            seeds, draw = self.seed_set(genes=shared)
            if seeds is None:
                continue
            proposal |= {"seeds": self.need(seeds), "scope": ALL, "asked_seeds": self.need(seeds, ("partner",)),
                         "asked_scope": ("partner",), "sampling": {"seed_set": draw, "shared_genes": len(shared)}}
            self.proposals.append(proposal)

    def plan_node_removal(self):
        planned = 0
        for proposal in self.proposals:
            if proposal["kind"] != "S4.6.3" or planned == self.draw["removed_nodes_per_context"]:
                continue
            walk = self.walk(proposal["seeds"])
            if walk is None or self.inside(walk) == 0:
                continue
            node, draw = self.place(walk, 0, self.inside(walk))
            proposal |= {"node": node, "stratum": "any"}
            proposal["sampling"] = proposal["sampling"] | {"node": draw}
            self.need(proposal["seeds"], ("without_node", node))
            planned += 1

    def check_spearman(self):
        """rwr_wrapper's Spearman matrix against Spearman on the recorded encodings, for a few walked pairs."""
        if self.distances is None:
            return
        pairs = [(a, b) for a, b in zip(self.singles[::2], self.singles[1::2])][:4]
        gaps = [abs(self.distances.value(a, b) - (1 - spearmanr(self.walk((a,)).values, self.walk((b,)).values)[0]))
                for a, b in pairs]
        self.checks["spearman_max_abs_difference"] = max(gaps) if gaps else None

    # Evidence helpers


    def ranked_pair(self, walk, count):
        """Distinct log-uniform places, as genes."""
        genes, draws = [], []
        for _ in range(4 * count):
            if len(genes) == count:
                break
            gene, draw = self.place(walk, 0, len(walk.order))
            if gene not in genes:
                genes.append(gene)
                draws.append(draw)
        return genes, draws

    # Emission, one method per type

    def rank_lookup(self, p):  # S4.1.1
        walk = self.walk(p["seeds"], p["scope"])
        if walk is None or not len(walk.order):
            return self.reject(p, "no_walk")
        target, draw = self.place(walk, 0, len(walk.order))
        self.emit(p, {"seeds": p["seeds"], "layers": layers_of(p["scope"]), "target": target},
                  {"walk": walk.summary(), "target": walk.entry(target)}, {"target": draw})

    def vector_value(self, p):  # S4.1.2
        a, (b,) = p["anchor"], p["genes"]
        self.emit(p, {"genes": [a, b], "metric": self.metric},
                  {"value": self.distances.value(a, b), "lower_is_closer": True}, unit=[a, b])

    def earlier_result(self, p):  # S4.1.3
        first, second = self.walk(p["seeds"], p["scope"]), self.walk(p["asked_seeds"], p["asked_scope"])
        if first is None or second is None or not len(first.order):
            return self.reject(p, "no_walk")
        queries, draws = self.ranked_pair(first, int(self.rng.integers(1, 4)))
        asked = self.choose(queries) if p["stratum"] == "answered" else queries[0]
        if second.rank(asked) is None:
            return self.reject(p, "asked_gene_unranked")
        self.emit(p, {"earlier": {"seeds": p["seeds"], "layers": layers_of(p["scope"]), "genes": queries},
                      "asked": {"seeds": p["asked_seeds"], "layers": layers_of(p["asked_scope"]), "gene": asked}},
                  {"earlier": {"walk": first.summary(), "genes": [first.entry(gene) for gene in queries]},
                   "asked": {"walk": second.summary(), "gene": second.entry(asked)}}, {"queries": draws}, unit=p["seeds"])

    def outside_gene(self, p):  # S4.1.4
        role = self.choose(["seed", "target"])
        in_store = not self.outside or self.rng.random() >= self.draw["outside_registry_share"]
        pool = self.runner.outside_store_genes if in_store else self.outside
        if not len(pool):
            return self.reject(p, "no_outside_gene")
        gene = str(self.choose(pool))
        seeds, target = (seed_key([*p["seeds"], gene]), p["target"]) if role == "seed" else (p["seeds"], gene)
        if target in seeds:
            return self.reject(p, "target_is_seed")
        self.emit(p, {"seeds": seeds, "layers": "all", "target": target},
                  {"outside_genes": [gene], "role": role, "in_full_brain_store": in_store},
                  {"outside_pool": len(pool)}, unit=p["seeds"])

    def closer_gene(self, p):  # S4.2.1
        walk = self.walk(p["seeds"])
        if walk is None:
            return self.reject(p, "no_walk")
        genes, draws = self.ranked_pair(walk, 2)
        entries = [walk.entry(gene) for gene in genes]
        if len(entries) < 2 or entries[0]["score"] == entries[1]["score"] or min(e["score"] for e in entries) <= 0:
            return self.reject(p, "tied_or_unreachable")
        closer = min(entries, key=lambda entry: entry["rank"])["gene"]
        self.emit(p, {"seeds": p["seeds"], "layers": "all", "genes": genes},
                  {"walk": walk.summary(), "genes": entries, "closer": closer}, {"genes": draws})

    def closer_vector(self, p):  # S4.2.2
        a, genes = p["anchor"], p["genes"]
        values = [self.distances.value(a, gene) for gene in genes]
        if len(set(genes)) < 2 or values[0] == values[1]:
            return self.reject(p, "tied")
        self.emit(p, {"anchor": a, "genes": genes, "metric": self.metric},
                  {"values": [{"gene": g, "value": v} for g, v in zip(genes, values)], "lower_is_closer": True,
                   "closer": genes[int(np.argmin(values))]}, unit=[a, *genes])

    def unreachable(self, p):  # S4.2.3
        walk = self.walk(p["seeds"], p["scope"])
        if walk is None:
            return self.reject(p, "no_walk")
        genes = p["unreachable"][:1]
        if p["stratum"] == "one_unreachable":
            if walk.reachable == 0:
                return self.reject(p, "nothing_reachable")
            genes.append(self.place(walk, 0, walk.reachable)[0])
        elif len(p["unreachable"]) == 2:
            genes.append(p["unreachable"][1])
        else:
            return self.reject(p, "one_unreachable_gene")
        entries = [walk.entry(gene) for gene in genes]
        reachable = [entry["score"] > 0 for entry in entries]
        if None in [entry["rank"] for entry in entries] or sum(reachable) != (p["stratum"] == "one_unreachable"):
            return self.reject(p, "reachability_differs")
        order = self.rng.permutation(2)
        entries, reachable = [entries[i] for i in order], [reachable[i] for i in order]
        self.emit(p, {"seeds": p["seeds"], "layers": layers_of(p["scope"]), "genes": [e["gene"] for e in entries]},
                  {"walk": walk.summary(), "genes": entries, "reachable": reachable})

    def top_genes(self, p):  # S4.3.1
        walk = self.walk(p["seeds"], p["scope"])
        k, probability = self.size(self.draw["top_k"])
        if walk is None or walk.reachable < k:
            return self.reject(p, "too_few_reachable")
        self.emit(p, {"seeds": p["seeds"], "layers": layers_of(p["scope"]), "k": k},
                  {"walk": walk.summary(), "top": walk.top(k)}, {"k_probability": probability})

    def ranked_candidates(self, p):  # S4.3.2
        walk = self.walk(p["seeds"])
        if walk is None or self.inside(walk) == 0:
            return self.reject(p, "no_neighborhood")
        count = int(self.rng.integers(self.draw["candidates"][0], self.draw["candidates"][1] + 1))
        members = int(self.rng.integers(1, count))
        roles = {}
        for _ in range(4 * count):
            if len(roles) == count:
                break
            if sum(role == "inside" for role in roles.values()) < members:
                gene = self.place(walk, 0, self.inside(walk))[0]
            else:
                drawn = self.band_place(walk, p["stratum"])
                if drawn is None:
                    return self.reject(p, "empty_band")
                gene = drawn[0]
            roles.setdefault(gene, self.band_of(walk, gene))
        candidates = sorted(roles)
        ranked = sorted((walk.entry(gene) for gene in candidates), key=lambda entry: (entry["rank"], entry["gene"]))
        self.emit(p, {"seeds": p["seeds"], "layers": "all", "candidates": candidates},
                  {"walk": walk.summary(), "ranked": ranked, "bands": roles}, {"candidates": count, "members": members})

    def closest_genes(self, p):  # S4.3.3
        values, order = p.pop("order")
        closest = [{"gene": str(self.distances.genes[i]), "value": float(values[i])} for i in order[:p["k"]]]
        self.emit(p, {"anchor": p["anchor"], "metric": self.metric, "k": p["k"]},
                  {"closest": closest, "lower_is_closer": True}, unit=[p["anchor"]])

    def few_reachable(self, p):  # S4.3.4
        walk = self.walk(p["seeds"], p["scope"])
        if walk is None or walk.reachable >= p["k"]:
            return self.reject(p, "enough_reachable")
        self.emit(p, {"seeds": p["seeds"], "layers": layers_of(p["scope"]), "k": p["k"]},
                  {"walk": walk.summary(), "top": walk.top(walk.reachable), "reachable": walk.reachable})

    def neighborhood_members(self, p):  # S4.4.1
        walk = self.walk(p["seeds"])
        if self.inside(walk) == 0:
            return self.reject(p, "no_neighborhood")
        count = int(self.rng.integers(self.draw["candidates"][0], self.draw["candidates"][1] + 1))
        wanted_inside = int(self.rng.integers(0, count + 1))
        genes = set()
        for _ in range(4 * count):
            if len(genes) == count:
                break
            inside = sum(walk.rank(gene) < walk.cutoff for gene in genes)
            drawn = (self.place(walk, 0, self.inside(walk)) if inside < wanted_inside else self.band_place(walk))
            if drawn:
                genes.add(drawn[0])
        candidates = sorted(genes)
        entries = [walk.entry(gene) for gene in candidates]
        retained = [e["gene"] for e in sorted(entries, key=lambda e: (e["rank"], e["gene"])) if e["rank"] < walk.cutoff]
        self.emit(p, {"seeds": p["seeds"], "layers": "all", "candidates": candidates},
                  {"walk": walk.summary(), "genes": entries, "retained": retained,
                   "excluded": [gene for gene in candidates if gene not in retained]},
                  {"candidates": count, "wanted_inside": wanted_inside})

    def neighborhood_band(self, p):  # S4.4.2
        walk = self.walk(p["seeds"])
        if p["stratum"] == "inside":
            if self.inside(walk) == 0:
                return self.reject(p, "no_neighborhood")
            gene, draw = self.place(walk, 0, self.inside(walk))
        else:
            drawn = self.band_place(walk, p["stratum"])
            if drawn is None:
                return self.reject(p, "empty_band")
            gene, draw = drawn
        self.emit(p, {"seeds": p["seeds"], "layers": "all", "gene": gene},
                  {"walk": walk.summary(), "gene": walk.entry(gene), "band": self.band_of(walk, gene)}, {"gene": draw},
                  stratum=self.band_of(walk, gene))

    def neighborhood_overlap(self, p):  # S4.4.3
        cap = self.draw["listed_neighborhood_cap"]
        first = self.walk(p["first"])
        for partner in p["partners"]:
            second = self.walk(partner)
            if second is None or not 0 < len(second.neighborhood) <= cap:
                continue
            shared = sorted(first.neighborhood & second.neighborhood)
            stratum = "shared" if shared else "disjoint"
            if not self.wants(p["kind"], stratum):
                continue
            walks, union = (first, second), first.neighborhood | second.neighborhood
            return self.emit(p, {"seed_sets": [p["first"], partner], "layers": "all"},
                             {"neighborhoods": [{"walk": walk.summary(), "genes": walk.top(len(walk.neighborhood))}
                                                for walk in walks],
                              "shared": shared, "sizes": [len(first.neighborhood), len(second.neighborhood)],
                              "jaccard": len(shared) / len(union)},
                             {"partners_walked": len(p["partners"])}, unit=[p["first"], partner], stratum=stratum)
        self.reject(p, "no_partner_within_cap")

    def support(self, p):
        walks = {rest: self.walk(rest) for rest in without_each(p["members"])}
        if None in walks.values():
            return None
        rows = loo_support(p["members"], walks)
        return rows, is_module(rows, self.rules["module_min_supported_share"])

    def support_evidence(self, p, rows, module):
        return {"support": rows, "supported": sum(row["supported"] for row in rows), "members": len(rows),
                "module": module, "added": p["added"]}

    def least_supported(self, p):  # S4.5.1
        result = self.support(p)
        if result is None:
            return self.reject(p, "no_walk")
        rows, module = result
        ranks = sorted(row["rank"] for row in rows)
        if ranks[-1] == ranks[-2]:
            return self.reject(p, "tied")
        gene = max(rows, key=lambda row: row["rank"])["gene"]
        self.emit(p, {"members": p["members"]}, self.support_evidence(p, rows, module) | {"least_supported": gene},
                  unit=p["members"])

    def drop_candidates(self, p):  # S4.5.2
        result = self.support(p)
        if result is None:
            return self.reject(p, "no_walk")
        rows, module = result
        drop = [row["gene"] for row in rows if not row["supported"]]
        if not module or not drop:
            return self.reject(p, "not_module_or_nothing_to_drop")
        self.emit(p, {"members": p["members"]}, self.support_evidence(p, rows, module) | {"drop": drop}, unit=p["members"])

    def all_supported(self, p):  # S4.5.3
        result = self.support(p)
        if result is None or not all(row["supported"] for row in result[0]):
            return self.reject(p, "a_member_unsupported")
        self.emit(p, {"members": p["members"]}, self.support_evidence(p, *result) | {"drop": []}, unit=p["members"])

    def not_module(self, p):  # S4.5.4
        result = self.support(p)
        if result is None or result[1]:
            return self.reject(p, "is_module")
        self.emit(p, {"members": p["members"]}, self.support_evidence(p, *result), unit=p["members"])

    def removal_effect(self, p, after, removal, node=None):
        """A target near the seeds whose change, at the proximity tolerance, fills an open outcome stratum.

        A removed node leaves the after ranking, so its before rank is dropped too: each target is ranked
        among the same genes before and after. Targets are the node's direct neighbors first, then
        log-uniform places within ten cutoffs of the top.
        """
        before = self.walk(p["seeds"])
        if before is None or after is None:
            return self.reject(p, "seed_lost")
        high = min(before.first_position(self.multiples[1] * before.cutoff), len(before.order))
        neighbors = [] if node is None else [gene for gene in self.runner.neighbors(node) if before.rank(gene) is not None]
        draws = [(gene, {"origin": "node_neighbor", "pool": len(neighbors)})
                 for gene in self.rng.permutation(neighbors)[:8].tolist()]
        draws += [(gene, {"origin": "place"} | draw) for gene, draw in (self.place(before, 0, high) for _ in range(8))]
        for target, draw in draws:
            if target == node or after.rank(target) is None:
                continue
            rank = before.rank(target) - (node is not None and before.score(node) > before.score(target))
            outcome = proximity_change(rank, after.rank(target), self.rules["proximity_tolerance"])
            if self.wants(p["kind"], outcome):
                return self.emit(p, {"seeds": p["seeds"], "layers": "all", "target": target, **removal},
                                 {"before": {"walk": before.summary(), "target": before.entry(target) | {"rank": rank}},
                                  "after": {"walk": after.summary(), "target": after.entry(target)},
                                  "outcome": outcome, "rank_shift": after.rank(target) - rank},
                                 {"target": draw}, stratum=outcome)
        self.reject(p, "no_open_outcome")

    def layer_removal(self, p):  # S4.6.1
        self.removal_effect(p, self.walk(p["seeds"], ("without_layer", p["layer"])), {"removed_layer": p["layer"]})

    def seed_removal_effect(self, p):  # S4.6.2
        walks = {rest: self.walk(rest) for rest in [p["seeds"], *without_each(p["seeds"])]}
        if None in walks.values():
            return self.reject(p, "seed_lost")
        rows = seed_removal(p["seeds"], walks)
        digits = self.rules["overlap_digits"]
        for row in rows:
            row["overlap"] = round(row["overlap"], digits)
        overlaps = sorted(row["overlap"] for row in rows)
        if overlaps[0] == overlaps[1]:
            return self.reject(p, "tied")
        self.emit(p, {"seeds": p["seeds"], "layers": "all"},
                  {"walk": walks[p["seeds"]].summary(), "removals": rows,
                   "most_changed": min(rows, key=lambda row: row["overlap"])["seed"]})

    def node_removal(self, p):  # S4.6.3
        if "node" not in p:
            return self.reject(p, "no_node_planned")
        self.removal_effect(p, self.walk(p["seeds"], ("without_node", p["node"])), {"removed_node": p["node"]},
                            node=p["node"])

    def distance_class(self, p):  # S4.7.1
        a, (b,) = p["anchor"], p["genes"]
        value = self.distances.value(a, b)
        percentile = self.distances.percentile(value)
        low, high = self.rules["percentile_classes"]
        name = "close" if percentile < low else "far" if percentile > high else "typical"
        self.emit(p, {"genes": [a, b], "metric": self.metric},
                  {"value": value, "percentile": percentile, "class": name, "lower_is_closer": True,
                   "percentile_classes": [low, high]}, unit=[a, b], stratum=name)

    def disagreement(self, p):  # S4.7.2
        first, second = self.walk(p["seeds"], p["scope"]), self.walk(p["asked_seeds"], p["asked_scope"])
        if first is None or second is None or not len(first.order):
            return self.reject(p, "no_walk")
        (target,), draws = self.ranked_pair(first, 1)
        asked = target
        if p["stratum"] == "none":
            (asked,), more = self.ranked_pair(first, 1)
            draws += more
            if asked == target:
                return self.reject(p, "same_gene")
        if second.rank(asked) is None:
            return self.reject(p, "asked_gene_unranked")
        context = self.partner_context[0]["multiplex_id"] if p["asked_scope"] == ("partner",) else self.cid
        layers = "all" if p["asked_scope"] == ("partner",) else layers_of(p["asked_scope"])
        self.emit(p, {"first": {"seeds": p["seeds"], "layers": layers_of(p["scope"]), "context": self.cid, "gene": target},
                      "second": {"seeds": p["asked_seeds"], "layers": layers, "context": context, "gene": asked}},
                  {"first": {"walk": first.summary(), "gene": first.entry(target)},
                   "second": {"walk": second.summary(), "gene": second.entry(asked)},
                   "differs_in": None if p["stratum"] == "none" else p["stratum"]}, {"genes": draws}, unit=p["seeds"])


EMIT = {
    "S4.1.1": "rank_lookup", "S4.1.2": "vector_value", "S4.1.3": "earlier_result", "S4.1.4": "outside_gene",
    "S4.2.1": "closer_gene", "S4.2.2": "closer_vector", "S4.2.3": "unreachable",
    "S4.3.1": "top_genes", "S4.3.2": "ranked_candidates", "S4.3.3": "closest_genes", "S4.3.4": "few_reachable",
    "S4.4.1": "neighborhood_members", "S4.4.2": "neighborhood_band", "S4.4.3": "neighborhood_overlap",
    "S4.5.1": "least_supported", "S4.5.2": "drop_candidates", "S4.5.3": "all_supported", "S4.5.4": "not_module",
    "S4.6.1": "layer_removal", "S4.6.2": "seed_removal_effect", "S4.6.3": "node_removal",
    "S4.7.1": "distance_class", "S4.7.2": "disagreement",
}
# Strata read from the drawn gene or target, so a proposal cannot know its stratum before emission.
OPEN_STRATA = {"S4.4.2", "S4.4.3", "S4.6.1", "S4.6.3", "S4.7.1"}
