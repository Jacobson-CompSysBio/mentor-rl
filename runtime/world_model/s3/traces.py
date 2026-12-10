"""Render S3 trajectories from native evidence in the worked examples' order."""

from collections import Counter, defaultdict
import hashlib

from .contract import CLAIM_VOCABULARY, CONTRACT_VERSION, FAMILY_CLAIMS, SYSTEM_PROMPT, tools
from .sampling import ALL, layer_scope
from ..source_foundation import canonical, fingerprint


ROW_SCHEMA = "mentor-rl-s3-corpus-row-v1"
TOOL_DEFINITIONS = tools()


def names(values):
    return ", ".join(values)


def scope_text(scope):
    if scope["kind"] == "all":
        return "all layers"
    if scope["kind"] == "family":
        return f"the {scope['layer_family']} family"
    return names(scope["layer_ids"])


def scope_reason(runtime, scope):
    layers = runtime.layers(scope)
    directed = [layer for layer in layers if runtime.view.layers[layer].directed]
    n = len(layers) - len(directed)
    if directed:
        direction = f"{names(directed)} follows regulator-to-target arcs"
        if n:
            direction += f", and the {n} undirected layers allow either direction"
    else:
        direction = "each selected layer allows traversal in either direction"
    return f"The harness puts {scope_text(scope)} in {runtime.view.multiplex_id}. Here {direction}."


def path_reason(result):
    if result["missing_gene_ids"]:
        return f"The multiplex lacks {names(result['missing_gene_ids'])}, so the ordered search was unevaluated."
    if result["not_in_scope_gene_ids"]:
        return (f"The multiplex contains {names(result['not_in_scope_gene_ids'])}, but the selected layers lack "
                "those endpoints, so they have no path in this scope.")
    if not result["path_found"]:
        return f"Both {names(result['gene_ids'])} are in scope. The search found no route in the requested order."
    path = result["path_gene_ids"]
    count = result["hop_count"]
    return (f"The tool returns {' → '.join(path)} for the two in-scope endpoints. "
            f"The {len(path)} genes give {len(path)} − 1 = {count} {'hop' if count == 1 else 'hops'}.")


def decomposition_reason(result):
    parts = []
    for hop in result["hops"]:
        record = hop["supporting_layer_ids"]
        phrase = f"uses {names(record)}" if record else "has no in-scope record"
        parts.append(f"Hop {hop['hop']} from {hop['gene_ids'][0]} to {hop['gene_ids'][1]} {phrase}.")
    counts = [f"{item['layer_id']} records {item['hop_count']} {'hop' if item['hop_count'] == 1 else 'hops'}"
              for item in result["layer_counts"]]
    if counts:
        parts.append(". ".join(counts) + ".")
    if result["unrecorded_hops"]:
        parts.append(f"The unrecorded hops are {names(map(str, result['unrecorded_hops']))}, so this path is invalid in scope.")
    return " ".join(parts)


def bridge_reason(result):
    missing = [f"Cluster {label[-1].upper()} lists {names(genes)} outside the multiplex"
               for label, genes in result["missing_gene_ids"].items() if genes]
    outside = [f"Cluster {label[-1].upper()} lists {names(genes)} outside the selected layers" for label, genes in
               result["not_in_scope_gene_ids"].items() if genes]
    exclusions = (". ".join(missing + outside) + ". ") if missing or outside else ""
    count = result["total_bridge_count"]
    if not count:
        return exclusions + "The search returned 0 bridges and no minimum hop count."
    paths = [" → ".join(item["path_gene_ids"]) for item in result["bridges"]]
    n = result["bridge_hop_count"]
    return (f"{exclusions}The minimum is {n} hops with {count} tied path{'s' if count != 1 else ''}. "
            f"This page gives {' and '.join(paths)}, each with {n + 1} genes and {n + 1} − 1 = {n} hops.")


def family_counts(result, families):
    counts = defaultdict(list)
    for hop in result["hops"]:
        for family in dict.fromkeys(families[layer] for layer in hop["supporting_layer_ids"]):
            counts[family].append(hop["hop"])
    return [{"layer_family": family, "hop_count": len(hops), "hops": hops} for family, hops in counts.items()]


def segments(result):
    groups = []
    for hop in result["hops"]:
        support = hop["supporting_layer_ids"]
        shared = [layer for layer in groups[-1]["supporting_layer_ids"] if layer in support] if groups else []
        if shared:
            groups[-1]["hops"].append(hop["hop"])
            groups[-1]["supporting_layer_ids"] = shared
        else:
            groups.append({"hops": [hop["hop"]], "supporting_layer_ids": support})
    return groups


def compare(combined, separate):
    reports = separate["layer_results"]
    best = min((item["hop_count"] for item in reports if item["path_found"]), default=None)
    saves = best - combined["hop_count"] if best is not None else None
    tag = ("no_route" if not combined["path_found"] else "cross_layer_only" if best is None else
           "multiplex_shorter" if saves else "layer_matches")
    return combined | {"layer_results": reports, "best_layer_ids": [item["layer_id"] for item in reports
                       if item["path_found"] and item["hop_count"] == best], "hops_saved": saves, "comparison": tag}


def direction(first, second):
    return {(True, True): "both", (True, False): "forward_only", (False, True): "reverse_only", (False, False): "neither"}[
        bool(first["path_found"]), bool(second["path_found"])]


class Trace:
    def __init__(self, runtime, case, unit):
        self.runtime, self.case, self.unit = runtime, case, unit
        self.view = runtime.view
        self.prefix = []
        self.observations = []
        self.citations = {"registry": [], "graph": []}
        self.status = "resolved"

    def evidence_id(self):
        return "ev_s3_" + fingerprint([self.case, self.unit, len(self.observations), len(self.prefix)])[:24]

    def record(self, operation, arguments, response, thinking, prior, cite):
        if prior:
            self.observations.append({"operation": operation, "arguments": arguments, **response})
        else:
            self.prefix.extend([{"role": "assistant", "thinking": thinking,
                                 "tool_call": {"name": operation, "arguments": arguments}},
                                {"role": "tool", "name": operation, "content": response}])
        if cite:
            self.status = response["status"]
            for channel, items in response["provenance"].items():
                self.citations[channel].extend(items)
        return response["result"]

    def call(self, operation, fields, thinking=None, *, prior=False, cite=True):
        args = {"multiplex_id": self.view.multiplex_id, **fields}
        response = getattr(self.runtime, operation)(**args, evidence_id=self.evidence_id())
        return self.record(operation, args, response, thinking, prior, cite)

    def shortest(self, pair, scope, thinking=None, *, separate=False, prior=False, cite=True):
        return self.call("shortest_path", {"gene_ids": pair, "layer_scope": scope, "per_layer": separate},
                         thinking, prior=prior, cite=cite)

    def decompose(self, path, scope, thinking):
        return self.call("get_path_layer_counts", {"path_gene_ids": path, "layer_scope": scope}, thinking)

    def bridges(self, clusters, scope, thinking=None, *, cursor=None, prior=False):
        return self.call("get_bridges", {"cluster_gene_ids": clusters, "layer_scope": scope, "cursor": cursor},
                         thinking, prior=prior)

    def lookup(self, symbol, gene, supported_symbol, thinking, *, prior=False):
        response = {"status": "resolved", "provenance": {"registry": [{"registry": "ensembl", "release": "116",
                     "evidence_id": self.evidence_id()}], "graph": []},
                    "result": {"gene_id": gene, "gene_symbol": supported_symbol}}
        return self.record("lookup_human_gene_symbol", {"gene_symbol": symbol}, response, thinking, prior, True)

    def finish(self, request, reasoning, result, summary, metadata, *, continuing=False):
        harness = {"active_graph": {"multiplex_id": self.view.multiplex_id, "graph_version": self.view.graph_version,
                   "layers": [{"layer_id": layer, "family": self.runtime.families[layer],
                               "directed": self.view.layers[layer].directed} for layer in self.view.layer_order]},
                   "observations": self.observations}
        if continuing:
            request = "For the first step of a larger network review, " + request[0].lower() + request[1:]
            reasoning += " This supplies the requested first step of the network review."
        answer = {"status": self.status, "provenance": self.citations, "result": result,
                  "continuation_decision": "continue" if continuing else "stop", "blocked_reason": None,
                  "summary": summary}
        return {"row_id": "s3-" + fingerprint([self.unit, self.case, self.view.graph_version])[:24],
                "messages": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "harness", "content": canonical(harness)},
                             {"role": "user", "content": request}, *self.prefix,
                             {"role": "assistant", "thinking": reasoning, "content": answer}],
                "tools": TOOL_DEFINITIONS, "metadata": metadata | {"schema_version": ROW_SCHEMA,
                "question_family": self.case.rsplit(".", 1)[0], "catalog_case_id": self.case,
                "split_unit": self.unit, "tool_contract_version": CONTRACT_VERSION,
                "system_prompt_sha256": hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
                "supervision": "current_turn_assistant_only"}}


def render_path(sampler, case, coordinate, unit, metadata, lexicon):
    runtime = sampler.tools
    trace = Trace(runtime, case, unit)
    ctx = sampler.context_id
    pair, scope, path = (coordinate[key] for key in ("pair", "scope", "path"))
    family, subtype = map(int, case.split(".")[1:])
    scope_label = scope_text(scope)
    first_text = pair[0]
    simple = case in {"S3.1.1", "S3.1.2", "S3.1.4", "S3.1.5", "S3.2.1", "S3.2.2", "S3.2.3",
                      "S3.2.4", "S3.2.6", "S3.2.7", "S3.3.8", "S3.4.1", "S3.4.2", "S3.4.3", "S3.4.4", "S3.4.8"}
    if simple and pair[0] in lexicon and sampler.rng.random() < .35:
        first_text, symbol = sampler.choose(lexicon[pair[0]])
        prior_lookup = sampler.rng.random() < .3
        trace.lookup(first_text, pair[0], symbol,
                     f"The source {first_text} needs its Ensembl ID before searching toward {pair[1]} in {ctx}.",
                     prior=prior_lookup)
        intro = f"The {'saved mapping' if prior_lookup else 'registry'} resolves {first_text} to {pair[0]}. "
    else:
        intro = ""
    intro += scope_reason(runtime, scope)
    from_to = f"from {first_text} to {pair[1]}"
    ask = f"In {ctx}, using {scope_label}, "
    start = f"{intro} I will search from {pair[0]} to {pair[1]} in the combined scope."

    if case == "S3.1.3":
        result = trace.shortest(pair, scope, prior=True)
        query = ask + f"what is the shortest route {from_to}? Reuse an earlier search if it answers this."
        reason = (f"The saved search has the same graph, ordered pair {names(pair)}, and scope {scope_label}. "
                  + path_reason(result) + " The saved result answers this request.")
        summary = "The earlier search supplies the requested shortest path."
    elif case in {"S3.1.2", "S3.2.4", "S3.4.8"}:
        query = ask + f"what are the shortest routes {from_to} and back?"
        if case == "S3.4.8":
            query += " If travel is possible only one way, which layers support that route?"
        plan = start + f" Then I will swap the endpoints and search from {pair[1]} to {pair[0]}."
        if case == "S3.4.8":
            plan += " If only one order connects, I will look up its hop support."
        forward = trace.shortest(pair, scope, plan)
        reverse = trace.shortest(pair[::-1], scope, path_reason(forward) + f" I will search from {pair[1]} to {pair[0]} in {scope_label}.")
        label = direction(forward, reverse)
        reason = path_reason(reverse)
        result = {"multiplex_id": ctx, "layer_scope": scope, "gene_ids": pair, "directionality": label,
                  "path_results": [forward, reverse]}
        if case == "S3.4.8":
            layers = trace.decompose(forward["path_gene_ids"], scope, reason + " I will check the support of the forward hops.")
            reason = decomposition_reason(layers)
            result = layers | {"directionality": label, "path_results": [forward, reverse]}
        summary = (f"Forward and reverse shortest distances are {forward['hop_count']} and {reverse['hop_count']} hops."
                   if reverse["path_found"] else f"The forward route has {forward['hop_count']} hops. No reverse route was found.")
    elif case == "S3.2.5":
        earlier = trace.shortest(pair, ALL, prior=True, cite=False)
        query = ask + f"what is the shortest route {from_to}? An earlier search used all layers."
        result = trace.shortest(pair, scope, f"{intro} The earlier {earlier['hop_count']}-hop search used all layers. "
                                f"I need the distance for {names(pair)} using the narrower scope {scope_label}.")
        reason = path_reason(result)
        summary = f"The shortest route in the requested scope has {result['hop_count']} hops."
    elif case in {"S3.2.6", "S3.3.8"}:
        query = ask + f"what is the shortest route {from_to}, and which layers record each hop?"
        found = trace.shortest(pair, scope, start + " Then I will look up which layers record its hops in that scope.")
        result = trace.decompose(found["path_gene_ids"], scope, path_reason(found) + f" I will decompose those hops in {scope_label}.")
        reason = decomposition_reason(result)
        summary = f"The shortest route has {result['hop_count']} hops with the listed layer support."
    elif case == "S3.1.6":
        query = ask + f"is {names(path)} a valid path and is it shortest for the same endpoints? Give the shortest length."
        check = trace.decompose(path, scope, f"{intro} I will check each proposed hop, then search {names(pair)} for its shortest distance.")
        optimal = trace.shortest(pair, scope, decomposition_reason(check) + " I will measure the shortest route for those endpoints.")
        result = check | {"shortest_hop_count": optimal["hop_count"],
                          "path_optimal": not check["unrecorded_hops"] and check["hop_count"] == optimal["hop_count"]}
        reason = (path_reason(optimal) + f" The proposed path has {check['hop_count']} hops. "
                  + (f"Hops {names(map(str, check['unrecorded_hops']))} lack support." if check["unrecorded_hops"] else
                     f"It is valid and {check['hop_count']} − {optimal['hop_count']} = {check['hop_count'] - optimal['hop_count']} hops longer."))
        summary = f"The shortest valid path has {optimal['hop_count']} hops."
    elif case in {"S3.4.1", "S3.4.2", "S3.4.3", "S3.4.4", "S3.4.5", "S3.4.6"}:
        query, result, reason, summary = render_comparison(trace, subtype, pair, from_to, scope, ask, start, intro)
    elif case == "S3.2.8" or family == 3 or case == "S3.4.7":
        query, result, reason, summary = render_decomposition(trace, case, pair, path, scope, ask, intro)
    else:
        if sampler.rng.random() < .5:
            query = ask + f"what is the shortest path {from_to}?"
        else:
            query = ask + f"can you trace a minimum-hop route {from_to}?"
        result = trace.shortest(pair, scope, start)
        reason = summary = path_reason(result)
    return trace.finish(query, reason, result, summary, metadata |
                        {"identifier_form": "id" if first_text == pair[0] else "symbol_or_alias"},
                        continuing=sampler.rng.random() < .2)


def render_comparison(trace, subtype, pair, from_to, scope, ask, start, intro):
    separate_plan = f" I will set per_layer to true to search {names(pair)} layer by layer in {scope_text(scope)}."
    if subtype == 4:
        query = ask + f"which layers have a path {from_to}, which lack an endpoint, and which have both endpoints but no route?"
        separate = trace.shortest(pair, scope, intro + separate_plan, separate=True)
        reports = separate["layer_results"]
        with_path = [item["layer_id"] for item in reports if item["path_found"]]
        outside = [item["layer_id"] for item in reports if item["not_in_layer_gene_ids"]]
        disconnected = [item["layer_id"] for item in reports if not item["path_found"] and not item["not_in_layer_gene_ids"]]
        result = separate | {"supporting_layer_ids": with_path, "layers_without_gene": outside}
        reason = (f"The per-layer search places {names(disconnected)} in the no-route group, because both endpoints are present. "
                  f"The endpoint lists identify {len(outside)} layers missing at least one gene. "
                  f"There are {len(with_path)} layers with a route.")
        return query, result, reason, f"{len(with_path)} layers connect the pair and {len(outside)} lack an endpoint."
    if subtype == 6:
        query = ask + f"where does the earlier cross-layer route {from_to} change layers?"
        combined = trace.shortest(pair, scope, prior=True, cite=False)
        trace.shortest(pair, scope, separate=True, prior=True, cite=False)
        text = path_reason(combined) + " The saved searches match this pair and scope but lack the supporting layers per hop."
        result = trace.decompose(combined["path_gene_ids"], scope, text + " I will look up the support for the saved path.")
        groups = segments(result)
        result = result | {"segments": groups}
        reason = decomposition_reason(result) + " " + " ".join(
            f"Hops {names(map(str, group['hops']))} share {names(group['supporting_layer_ids'])}." for group in groups)
        return query, result, reason, f"The saved route divides into {len(groups)} runs of consecutive hops sharing a layer."
    if subtype == 5:
        combined = trace.shortest(pair, scope, prior=True)
        query = ask + f"the earlier search found a combined route {from_to}. Does this pair connect only when layers are combined?"
        thinking = (f"The saved combined search matches {names(pair)} in {scope_text(scope)} and gives {combined['hop_count']} hops. "
                    "To decide whether a single layer connects them, I need separate searches." + separate_plan)
    else:
        query = ask + f"how does the shortest route {from_to} compare with the best individual layer?"
        plan = start + " Then I will search each layer separately for the same endpoints."
        combined = trace.shortest(pair, scope, plan)
        thinking = path_reason(combined) + separate_plan
    separate = trace.shortest(pair, scope, thinking, separate=True)
    result = compare(combined, separate)
    best_layers = result["best_layer_ids"]
    if best_layers:
        best = combined["hop_count"] + result["hops_saved"]
        reason = (f"The best individual distance is {best} hops in {names(best_layers)}. "
                  f"The combined distance is {combined['hop_count']}, so combining layers saves "
                  f"{best} − {combined['hop_count']} = {result['hops_saved']} hops.")
        summary = f"Combining the layers saves {result['hops_saved']} hops relative to the best individual route."
    else:
        reason = (f"None of the {len(separate['layer_results'])} separate searches has a route. The combined search has "
                  f"{combined['hop_count']} hops, so this connection requires combining layers.")
        summary = "Only the combined scope connects the two endpoints."
    return query, result, reason, summary


def render_decomposition(trace, case, pair, path, scope, ask, intro):
    prior = case in {"S3.3.1", "S3.4.7"}
    if prior:
        found = trace.shortest(pair, scope, prior=True, cite=False)
        query = ask + f"for the path found from {pair[0]} to {pair[1]}, which layers record each hop?"
        thinking = (f"The earlier search has the same graph, ordered endpoints {names(pair)}, and scope. "
                    + path_reason(found) + " I will use the observed path in the layer-count call.")
        path = found["path_gene_ids"]
    else:
        query = ask + f"which layers record each hop along {names(path)}?"
        thinking = f"{intro} I will check the supplied order {' → '.join(path)} and return the counted hops by layer."
    extra = {"S3.2.8": " Can every step be used in this scope?", "S3.3.3": " Also count hops by layer family.",
             "S3.3.4": " Identify any requested layers that record zero hops.",
             "S3.3.5": f" A TFs:brain arc runs from {path[1]} to {path[0]}. Does TF support the walked hop?",
             "S3.3.6": " Is there a single layer that records every hop?",
             "S3.3.7": " Flag any unrecorded hops that prevent traversal.",
             "S3.4.7": " Count hops by family and evaluate whether this establishes a causal effect of the first gene on the last."}
    query += extra.get(case, "")
    result = trace.decompose(path, scope, thinking)
    reason = decomposition_reason(result)
    if case in {"S3.3.3", "S3.4.7"}:
        counts = family_counts(result, trace.runtime.families)
        result = result | {"family_counts": counts}
        reason += " " + " ".join(f"The {item['layer_family']} family covers hops {names(map(str, item['hops']))} "
                                 f"for a count of {item['hop_count']} after deduplicating layers." for item in counts)
    if case == "S3.3.4":
        reason += f" The tool lists {len(result['layers_without_hops'])} selected layers with zero recorded hops."
    if case == "S3.3.5":
        reason += f" The stated TFs:brain arc runs from {path[1]} to {path[0]}, opposite the walked order."
    if case == "S3.3.6":
        supporting = [item["layer_id"] for item in result["layer_counts"] if item["hop_count"] == result["hop_count"]]
        result = result | {"supporting_layer_ids": supporting}
        reason += f" {names(supporting)} each reaches the full count of {result['hop_count']} hops."
    if case == "S3.4.7":
        by_hop = [{claim for layer in hop["supporting_layer_ids"] for claim in FAMILY_CLAIMS[trace.runtime.families[layer]]}
                  for hop in result["hops"]]
        common = set.intersection(*by_hop)
        card = {"subject": {"kind": "path", "multiplex_id": trace.view.multiplex_id,
                 "graph_version": trace.view.graph_version, "layer_scope": scope, "path_gene_ids": path},
                "claim_vocabulary": "s1_layer_v1", "supported_claims": [claim for claim in CLAIM_VOCABULARY if claim in common],
                "unsupported_claims": [claim for claim in CLAIM_VOCABULARY if claim not in common],
                "claim": "causal_effect", "claim_supported": False}
        result = result | {"claim_cards": [card]}
        reason += f" The {result['hop_count']} recorded graph hops provide no intervention evidence for a causal effect."
    summary = (f"The requested path has {len(result['unrecorded_hops'])} unrecorded hops." if result["unrecorded_hops"] else
               f"Layer evidence accounts for the {result['hop_count']} walked hops.")
    return query, result, reason, summary


def render_bridge(sampler, case, coordinate, unit, metadata):
    trace = Trace(sampler.tools, case, unit)
    subtype = int(case.rsplit(".", 1)[1])
    clusters, scope = coordinate["clusters"], coordinate["scope"]
    a, b = clusters[:2]
    label = scope_text(scope)
    query = (f"In {sampler.context_id} using {label}, what are the shortest bridges from cluster A ({names(a)}) "
             f"to cluster B ({names(b)})?")
    thinking = (scope_reason(sampler.tools, scope) + f" I will search the ordered sets A ({names(a)}) and B ({names(b)}) "
                "from every eligible member of A to every eligible member of B.")
    if subtype == 8:
        claim = coordinate["claim"]
        query = (f"Does {claim} lie on any shortest bridge from A ({names(a)}) to B ({names(b)}) in {sampler.context_id} "
                 f"using {label}? Reuse the earlier search if its scope matches.")
        saved = trace.bridges([a, b], scope, prior=True)
        supported = any(claim in group for group in saved["bridge_gene_ids"].values())
        result = {"gene_id": claim, "is_bridge_gene": supported, "bridge_hop_count": saved["bridge_hop_count"]}
        summary = f"The observed bridge genes {'include' if supported else 'exclude'} {claim}."
        reason = (f"The saved search matches the graph, the A-to-B order, and {label}. The complete "
                  f"{saved['bridge_hop_count']}-hop tie set groups its bridge genes by cluster or outside. {summary}")
    else:
        if subtype == 1:
            query += " List the bridge genes in A, in B, and outside both."
        elif subtype == 2:
            query += f" Compare that minimum and tie count with bridges from A to C ({names(clusters[2])})."
            thinking += f" After A to B, I will use the same scope from A to C ({names(clusters[2])})."
        elif subtype == 3:
            query += " Rank the genes by the number of shortest bridges they appear on."
            thinking += " I will follow any continuation cursor before counting all path appearances."
        elif subtype == 4:
            query += " Check whether either layer connects the clusters by itself and show where the combined bridges switch layers."
            thinking += " After the combined search I will check each layer separately for the same two clusters."
        elif subtype == 5:
            query += " Can cluster B reach A following the same directed layer?"
            thinking += " Then I will swap the two cluster sets while keeping the TF scope."
        elif subtype == 7:
            query += " Identify any listed members outside the graph or absent from every selected layer."
            thinking += " I will pass all listed members so membership exclusions are reported with the search."
        result = first = trace.bridges([a, b], scope, thinking)
        reason = bridge_reason(first)
        summary = (f"The selected scope has {first['total_bridge_count']} shortest bridges." if first["total_bridge_count"]
                   else "The selected scope has no bridge between the two eligible sets.")
        if subtype in {2, 5}:
            other = [a, clusters[2]] if subtype == 2 else [b, a]
            next_reason = " I will keep A first and search to C." if subtype == 2 else " I will swap the endpoint sets and test B to A."
            second = trace.bridges(other, scope, reason + next_reason)
            result = {"bridge_results": [first, second]}
            reason = bridge_reason(second)
            summary = (f"A to B has {first['total_bridge_count']} minimum bridge. A to C has {second['total_bridge_count']} ties."
                       if subtype == 2 else f"A to B has {first['total_bridge_count']} shortest bridges. B to A has no route.")
        elif subtype == 3:
            pages = list(first["bridges"])
            page = first
            while page["next_cursor"]:
                thinking = reason + f" I have read {len(pages)} of {first['total_bridge_count']} routes. I will follow the returned cursor."
                page = trace.bridges([a, b], scope, thinking, cursor=page["next_cursor"])
                pages.extend(page["bridges"])
                reason = bridge_reason(page)
            counts = Counter(gene for item in pages for gene in item["path_gene_ids"])
            ordered = sorted(counts, key=lambda gene: (-counts[gene], gene))
            result = first | {"bridges": pages, "next_cursor": None,
                             "bridge_gene_counts": [{"gene_id": gene, "bridge_count": counts[gene]} for gene in ordered]}
            reason += " Across the complete tie set, " + ", ".join(f"{gene} appears {counts[gene]}" for gene in ordered) + "."
            summary = f"{ordered[0]} appears on {counts[ordered[0]]} of the {len(pages)} shortest bridges."
        elif subtype == 4:
            checked = []
            for layer in scope["layer_ids"]:
                report = trace.bridges([a, b], layer_scope(layer), reason + f" I will search {layer} alone.")
                checked.append({"layer_id": layer, "bridge_count": report["total_bridge_count"]})
                reason = f"The result for {layer} alone is complete. " + bridge_reason(report)
            shared_support = defaultdict(list)
            for i, bridge in enumerate(first["bridges"], 1):
                signature = tuple(tuple(layers) for layers in bridge["supporting_layer_ids"])
                shared_support[signature].append(i)
            for signature, indices in shared_support.items():
                groups = defaultdict(list)
                for hop, support in enumerate(signature, 1):
                    groups[support].append(hop)
                evidence = [f"{names(support)} at hops {names(map(str, hops))}" for support, hops in groups.items()]
                subject = "Bridges" if len(indices) > 1 else "Bridge"
                verb = "use" if len(indices) > 1 else "uses"
                reason += f" {subject} {names(map(str, indices))} {verb} {names(evidence)} in the combined search."
            result = {"combined": first, "single_layer_bridge_counts": checked, "cross_layer_only": True}
            summary = "The two selected layers connect the clades only when combined."
    return trace.finish(query, reason, result, summary, metadata | {"identifier_form": "id"},
                        continuing=sampler.rng.random() < .2)
