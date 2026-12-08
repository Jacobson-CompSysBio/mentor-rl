"""S2 v4 reasoning for the zero-call reject types outside S2.10.

In v3, each of these 18 types answered with one fixed verdict sentence, the
same in all 512 training rows. v4 rewrites that single turn, using the same
pattern as S2.10 (see s2_10_reasoning_v4):

1. what the request asks for, restated from its own fields;
2. the check that fails and the visible fact behind it: a layer's direction
   or family in the harness's active graph, the list of declared layers, or
   the supplied evidence;
3. one closing sentence: the issue code, the deferral, what the user must
   supply, and (when the request is a step of larger work) that the later
   step waits.

Each check states the rule the native validator applies (s2_neighbors,
s2_multiplex, s2_degrees, s2_paths, s2_7_evidence, s2_12_evidence). Every
sentence names something from its row (a gene, layer or evidence ID), so no
sentence reads the same in every row (see s2_reasoning_checks_v4). Wording
varies by row through the seeded phrasings in s2_wording_v4. Every other turn
and type keeps its v3 text.
"""
import importlib
import json
from types import SimpleNamespace

from .s2_wording_v4 import fill, listed, say

# Each changed type and the issue its single turn must end with.
ISSUES = {
    'S2.1.28': 'DIRECTION_UNAVAILABLE', 'S2.2.19': 'DIRECTION_UNAVAILABLE', 'S2.3.23': 'DIRECTION_UNAVAILABLE',
    'S2.4.21': 'DIRECTION_UNAVAILABLE', 'S2.4.22': 'NEIGHBOR_RANKING_AMBIGUOUS', 'S2.5.22': 'UNKNOWN_LAYER',
    'S2.6.18': 'UNKNOWN_LAYER', 'S2.6.24': 'MISSING_GENES', 'S2.7.22': 'UNKNOWN_LAYER',
    'S2.7.26': 'NO_MULTIPLEX_MEMBERSHIP', 'S2.8.27': 'DIRECTION_UNAVAILABLE', 'S2.9.24': 'MISSING_GENES',
    'S2.11.24': 'INVALID_PAIR', 'S2.11.25': 'AMBIGUOUS_PATH_DIRECTION', 'S2.11.36': 'UNSUPPORTED_TRUTH_SCOPE',
    'S2.12.25': 'UNSUPPORTED_TRUTH_SCOPE', 'S2.12.36': 'UNSUPPORTED_TRUTH_SCOPE', 'S2.13.31': 'UNSUPPORTED_TRUTH_SCOPE',
}
DIRECTION_WORDS = {'in': 'incoming', 'out': 'outgoing'}
DEGREE_DIRECTIONS = ('incident', 'in', 'out', 'undirected')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def be(values):
    return 'is' if len(values) == 1 else 'are'


def evidence_ids(observation):
    return listed(p['evidence_id'] for channel in ('registry', 'graph')
                  for p in observation.get('provenance', {}).get(channel, []))


def scope_layers(scope, layers):
    """The layer IDs a layer scope selects, in the active graph's order where it decides."""
    if scope['kind'] == 'all':
        family = scope['layer_family']
        return [layer for layer, info in layers.items() if family is None or info['family'] == family]
    require(scope['kind'] == 'layers', f"unhandled layer scope kind {scope['kind']}")
    return list(scope['layer_ids'])


def scope_phrase(scope, layers):
    """A layer scope in words: all registered layers, all coexpression layers (X), layers A and B."""
    if scope['kind'] == 'all':
        if scope['layer_family'] is None:
            return 'all registered layers'
        return f"all {scope['layer_family']} layers ({listed(scope_layers(scope, layers))})"
    ids = scope['layer_ids']
    return ('layer ' if len(ids) == 1 else 'layers ') + listed(ids)


# Folded into the closing sentence when the request feeds later work.
LATER_STEP = [
    ', and the later step waits until this is resolved',
    ', so the next step in the request stays blocked',
    '; the follow-on work cannot start yet',
]


def outcome(f, options, **values):
    """The closing sentence: every phrasing ends with '{later}.'."""
    later = fill(f.seed, 'later', LATER_STEP) if f.framing == 'step' else ''
    return say(f.seed, 'outcome', options, code=f.issue, later=later, **values)


# --- Direction conflicts -----------------------------------------------------

EDGE_ASKS = [
    'the request asks whether there is a source_to_target edge from {a} to {b} in {layer}.',
    'this checks for a directed edge with {a} as source and {b} as target in {layer} (direction source_to_target).',
    'I am asked for the source_to_target edge running from {a} to {b} in {layer}.',
    'the request wants the edge from source {a} to target {b} in {layer}, keeping the source_to_target direction.',
    'for {a} and {b} in {layer}, the request asks whether a source_to_target edge runs from the first to the second.',
    'the question is whether {layer} has an edge from {a} to {b} in the source_to_target direction.',
]
UNDIRECTED_EDGE = [
    'the active graph lists {layer} as undirected, so its edges have no source or target end.',
    '{layer} is undirected in the active graph; an edge there joins two genes without a direction.',
    'because the active graph marks {layer} as undirected, it cannot represent a source-to-target edge.',
    'in the active graph {layer} is an undirected layer, which records unordered pairs only.',
    '{layer} appears in the active graph as undirected, so it has no notion of which gene an edge starts from.',
    'the active graph shows {layer} with undirected edges, and those cannot be read as running from {a} to {b}.',
]
EDGE_OUTCOME = [
    'the requested direction is unavailable in {layer} ({code}), so I defer for a directed representation rather than check an unordered edge{later}.',
    'this is {code}: checking the unordered pair {a} and {b} would answer a different question, so I make no call and defer{later}.',
    'so the request fails with {code}; I keep the source_to_target request from {a} to {b} as given and defer{later}.',
    'that makes it {code}, and I defer without querying {layer}{later}.',
    'with {code}, I defer rather than answer with an undirected {layer} edge the user did not ask about{later}.',
    'the request cannot be met on {layer} ({code}), so I defer without calling a tool{later}.',
]


def edge_direction(f):
    """S2.1.28: a source-to-target edge on an undirected layer."""
    a, b = f.request['gene_ids']
    layer = f.request['layer_id']
    require(f.options.get('query_kind') == 'conflict' and not f.layers[layer]['directed'],
            'a direction conflict needs an undirected layer')
    return [say(f.seed, 'asks', EDGE_ASKS, a=a, b=b, layer=layer),
            say(f.seed, 'check', UNDIRECTED_EDGE, a=a, b=b, layer=layer),
            outcome(f, EDGE_OUTCOME, a=a, b=b, layer=layer)]


MULTIPLEX_EDGE_ASKS = [
    'the request asks which of {scope} have a {query} link from {a} to {b}.',
    'this searches {scope} for a {query} edge from {a} to {b}.',
    'I am asked to list the layers, among {scope}, where {a} links to {b} as source to target ({query}).',
    'the request covers {scope} and matches a {query} edge from {a} toward {b}.',
    'for {a} and {b}, the request wants every layer among {scope} with a {query} edge from the first to the second.',
    'the request looks across {scope} for a {query} link from {a} to {b}.',
]
UNDIRECTED_IN_SCOPE = [
    'that scope includes {undirected}, which the active graph lists as undirected, and a {query} edge is not defined there.',
    'the active graph shows {undirected} as undirected, and a {query} match needs every selected layer to be directed.',
    'among the selected layers, {undirected} {be} undirected, so {it} cannot say whether a link runs from {a} to {b}.',
    'a {query} query only applies to directed layers, but {undirected} in this scope {be} undirected.',
    'the selected scope takes in {undirected}, which the active graph marks as undirected, so a {query} test has no meaning there.',
    '{undirected} {be} undirected in the active graph, and a {query} edge needs a direction that undirected layers do not record.',
]
MULTIPLEX_EDGE_OUTCOME = [
    'the request fails with {code}; I defer for a scope without {undirected} or an any-direction query instead of calling a graph tool{later}.',
    'so this is {code}: I make no call and defer until the scope or the edge query for {a} and {b} changes{later}.',
    'that makes it {code}: rather than drop {undirected} myself, I defer for the user to choose{later}.',
    'this is {code}, so I defer without searching for an edge from {a} to {b}{later}.',
    'the edge query does not fit a scope with {undirected} ({code}), so I defer and let the user narrow the scope or change the query{later}.',
    'with {code}, no graph call can answer for {a} and {b} as asked, so I defer{later}.',
]


def multiplex_edge_direction(f):
    """S2.2.19: a directional edge query over a scope that contains undirected layers."""
    a, b = f.request['gene_ids']
    query, scope = f.request['edge_query'], f.request['layer_scope']
    undirected = [layer for layer in scope_layers(scope, f.layers) if not f.layers[layer]['directed']]
    require(query != 'any_direction' and undirected, 'a directional edge conflict needs undirected layers in scope')
    values = dict(a=a, b=b, query=query, scope=scope_phrase(scope, f.layers), undirected=listed(undirected),
                  be=be(undirected), it='it' if len(undirected) == 1 else 'they')
    return [say(f.seed, 'asks', MULTIPLEX_EDGE_ASKS, **values),
            say(f.seed, 'check', UNDIRECTED_IN_SCOPE, **values),
            outcome(f, MULTIPLEX_EDGE_OUTCOME, **values)]


NEIGHBOR_ASKS = [
    'the request asks for the {word} neighbors of {gene} in {scope} (direction {direction}).',
    'this lists every {word} neighbor of {gene} over {scope}, with direction {direction}.',
    "I am asked for {gene}'s {word} neighbors in {scope}, using direction {direction}.",
    'the request wants the complete {word} neighbor list of {gene} in {scope} (direction {direction}).',
    'for {gene} in {scope}, the request asks for {word} neighbors, direction {direction}.',
    "the request wants {gene}'s neighbors in {scope} along direction {direction}, that is, its {word} ones.",
]
UNDIRECTED_NEIGHBORS = [
    'the active graph lists {undirected} as undirected, so {its} edges have no incoming or outgoing side.',
    'in the active graph {undirected} {be} undirected, and there neighbors can only be undirected.',
    'because the active graph marks {undirected} as undirected, direction {direction} is not defined for {it}.',
    'direction {direction} needs a directed layer, and the active graph shows {undirected} as undirected.',
    '{undirected} {be} undirected according to the active graph, so direction {direction} has nothing to select there.',
    'the active graph records {undirected} without edge direction, which leaves no {word} neighbors to list.',
]
NEIGHBOR_OUTCOME = [
    'the requested direction is unavailable for {undirected} ({code}), so I defer for a compatible direction rather than call a tool{later}.',
    "this is {code}; I won't switch {gene} to undirected neighbors on the user's behalf, so I defer{later}.",
    'so the request fails with {code}, and I defer until an undirected request or a directed layer is given for {gene}{later}.',
    'that makes it {code}; I make no graph call for {gene} and defer{later}.',
    'the direction does not fit {undirected} ({code}), so I defer and ask for one that does{later}.',
    'with {code}, I make no call and defer until {gene} is requested with a supported direction{later}.',
]


def neighbor_direction(f):
    """S2.3.23 and S2.4.21: incoming or outgoing neighbors on undirected layers."""
    gene, direction = f.request['gene_id'], f.request['direction']
    if 'layer_scope' in f.request:
        selected, scope = scope_layers(f.request['layer_scope'], f.layers), scope_phrase(f.request['layer_scope'], f.layers)
    else:
        selected, scope = [f.request['layer_id']], f.request['layer_id']
    undirected = [layer for layer in selected if not f.layers[layer]['directed']]
    require(direction in DIRECTION_WORDS and undirected, 'a neighbor direction conflict needs in or out on an undirected layer')
    one = len(undirected) == 1
    values = dict(gene=gene, direction=direction, word=DIRECTION_WORDS[direction], scope=scope,
                  undirected=listed(undirected), be=be(undirected), it='it' if one else 'them', its='its' if one else 'their')
    return [say(f.seed, 'asks', NEIGHBOR_ASKS, **values),
            say(f.seed, 'check', UNDIRECTED_NEIGHBORS, **values),
            outcome(f, NEIGHBOR_OUTCOME, **values)]


DEGREE_ASKS = [
    'the request asks for the degree of {gene} over {scope}, with direction {direction}.',
    "this computes {gene}'s degree and hub status in {scope}, counting edges in direction {direction}.",
    'I am asked for the degree of {gene} across {scope} using direction {direction}.',
    'the request wants a {direction}-direction degree for {gene} in {scope}.',
]
NOT_A_DEGREE_DIRECTION = [
    'a degree over {layers} can be counted as incident, in, out or undirected, and {direction} is not one of those.',
    'direction {direction} is not a degree direction for {gene}; the options are incident, in, out and undirected.',
    'the degree tool counts incident, in, out or undirected edges of {gene}, and {direction} names none of them.',
]
DIRECTED_DEGREE_ON_UNDIRECTED = [
    'direction {direction} needs directed layers, and the active graph lists {undirected} as undirected.',
    'in the active graph {undirected} {be} undirected, so there is no {direction} side to count.',
]
UNDIRECTED_DEGREE_ON_DIRECTED = [
    'direction undirected needs undirected layers, and the active graph lists {directed} as directed.',
    'in the active graph {directed} {be} directed, so an undirected count does not apply.',
]
DEGREE_OUTCOME = [
    'over {layers} the compatible directions are {choices}, so the request fails with {code} and I defer rather than call get_degree{later}.',
    'this is {code}; a degree for {gene} over {layers} would have to be {choices}, and I will not substitute one, so I defer{later}.',
    'that makes it {code}: I defer and ask for an {choices} degree of {gene} instead{later}.',
    'with {code}, I keep the requested direction as given and defer until a direction that fits {layers} is chosen{later}.',
]


def degree_direction(f):
    """S2.8.27: a degree direction that the selected layers do not support."""
    gene, direction, scope = f.request['gene_id'], f.request['direction'], f.request['layer_scope']
    selected = scope_layers(scope, f.layers)
    undirected = [layer for layer in selected if not f.layers[layer]['directed']]
    directed = [layer for layer in selected if f.layers[layer]['directed']]
    values = dict(gene=gene, direction=direction, scope=scope_phrase(scope, f.layers), layers=listed(selected))
    sentences = [say(f.seed, 'asks', DEGREE_ASKS, **values)]
    if direction not in DEGREE_DIRECTIONS:
        sentences.append(say(f.seed, 'check', NOT_A_DEGREE_DIRECTION, **values))
    elif direction in ('in', 'out'):
        require(undirected, 'an in or out degree conflict needs an undirected layer')
        sentences.append(say(f.seed, 'check', DIRECTED_DEGREE_ON_UNDIRECTED, undirected=listed(undirected),
                             be=be(undirected), **values))
    else:
        require(direction == 'undirected' and directed, 'an undirected degree conflict needs a directed layer')
        sentences.append(say(f.seed, 'check', UNDIRECTED_DEGREE_ON_DIRECTED, directed=listed(directed), be=be(directed)))
    choices = ('incident or undirected' if not directed else 'incident, in or out' if not undirected else 'incident')
    sentences.append(outcome(f, DEGREE_OUTCOME, choices=choices, **values))
    return sentences


PATH_DIRECTION_ASKS = [
    'the request asks for the shortest path between {a} and {b} in {layer}, with direction null.',
    'this wants a minimum-hop path for {a} and {b} in {layer} and leaves the direction unset.',
    'I am asked for the shortest path linking {a} and {b} in {layer}; no direction is given.',
    'the request covers a path from {a} to {b} in {layer}, but its direction is null.',
    'for {a} and {b} in {layer}, the request asks for a shortest path but sets the direction to null.',
    'the shortest-path request for {a} and {b} in {layer} does not state a direction.',
]
DIRECTED_PATH = [
    'the active graph lists {layer} as directed, so a path there follows edges from source to target, and the request does not say to use that orientation.',
    '{layer} is directed in the active graph. With direction null, it is unclear whether the path should run from {a} to {b} along edge direction.',
    'because {layer} is a directed layer, the path depends on orientation, and neither listing order nor gene ID order can decide it for the user.',
    'on directed {layer} only a source_to_target path is defined, and a null direction leaves that choice unstated.',
    '{layer} has directed edges in the active graph, and a null direction does not say whether the path must follow them from {a} toward {b}.',
    'since {layer} is directed in the active graph, the path needs a stated source_to_target direction, which the request omits.',
]
PATH_DIRECTION_OUTCOME = [
    'the direction is ambiguous ({code}), so I defer and ask how the path between {a} and {b} should be oriented{later}.',
    'this is {code}; I defer rather than assume a source-to-target path from {a} to {b}{later}.',
    'so I stop with {code} and defer for the direction of the path in {layer} before any call{later}.',
    'that makes it {code}: I defer until the user states a direction for {layer}{later}.',
    'with the orientation open, this is {code}, and I defer without a path call in {layer}{later}.',
    'I defer with {code} until the user says how the path from {a} to {b} should be oriented{later}.',
]


def path_direction(f):
    """S2.11.25: no direction for a path on a directed layer."""
    a, b = f.request['gene_ids']
    layer = f.request['layer_id']
    require(f.request['direction'] is None and f.layers[layer]['directed'], 'an ambiguous path needs no direction on a directed layer')
    return [say(f.seed, 'asks', PATH_DIRECTION_ASKS, a=a, b=b, layer=layer),
            say(f.seed, 'check', DIRECTED_PATH, a=a, b=b, layer=layer),
            outcome(f, PATH_DIRECTION_OUTCOME, a=a, b=b, layer=layer)]


# --- Other request problems --------------------------------------------------

RANKING_ASKS = [
    'the request asks for the {k} strongest neighbors of {gene} across {scope}.',
    'this wants the top {k} neighbors of {gene} by strength over {scope}.',
    'I am asked to rank the neighbors of {gene} in {scope} and keep the strongest {k}.',
    'the request covers {scope} and asks which {k} neighbors of {gene} are strongest.',
    'for {gene} across {scope}, the request asks for a top-{k} list ranked by strength.',
    'the request wants only the {k} neighbors of {gene} with the strongest connections in {scope}.',
]
NO_RANKING_RULE = [
    'a neighbor of {gene} can carry a different weight in each of {scope}, and the request gives no rule for combining them, such as taking the largest or the sum.',
    'strongest is not defined across {scope} without a cross-layer ranking rule, and the request does not supply one.',
    'edge weights are per layer, so ranking across {scope} needs a stated rule; none is given, and ordering by gene ID would not measure strength.',
    'the weights live in separate layers ({scope}), and nothing in the request says how to compare them.',
    'with several layers in scope, a neighbor of {gene} may be strong in one layer and weak in another, and the request does not say which counts.',
    'ranking needs one number per neighbor, but across {scope} each neighbor has a weight per layer and no rule to combine them.',
]
RANKING_OUTCOME = [
    'the ranking is ambiguous ({code}), so I defer and ask how strength should be compared across {scope}{later}.',
    'this is {code}; I defer for the ranking rule instead of picking one for {gene} myself{later}.',
    'so I stop with {code} and ask for the cross-layer ranking before ranking the neighbors of {gene}{later}.',
    'that makes it {code}: I defer until the user says how to rank across {scope}{later}.',
    'without that rule the top {k} is undefined ({code}), so I defer{later}.',
    'I defer with {code} rather than impose a ranking on the neighbors of {gene} that the user did not choose{later}.',
]


def neighbor_ranking(f):
    """S2.4.22: the strongest neighbors across layers, with no ranking rule."""
    scope = f.request['layer_scope']
    require(f.options.get('ranking') == 'strongest_unspecified' and f.request['mode'] == 'top_k'
            and len(scope_layers(scope, f.layers)) > 1, 'an ambiguous ranking needs top_k over several layers')
    values = dict(gene=f.request['gene_id'], k=f.request['top_k'], scope=scope_phrase(scope, f.layers))
    return [say(f.seed, 'asks', RANKING_ASKS, **values),
            say(f.seed, 'check', NO_RANKING_RULE, **values),
            outcome(f, RANKING_OUTCOME, **values)]


UNKNOWN_LAYER_ASKS = {
    'S2.5.22': ['the request asks which layers contain {gene}, restricted to {scope}.',
                'this lists the layers holding {gene} within {scope}, with a scoped count.',
                'I am asked for the layers of {gene}, limited to {scope}.'],
    'S2.6.18': ['the request asks to classify {genes} against {layer}.',
                'this checks whether {genes} {be} in {layer}.',
                'I am asked for the membership of {genes} in {layer}.'],
    'S2.7.22': ['the request asks for the shared neighbors of {genes} in {layer}.',
                'this intersects the neighbor sets of {genes} in {layer}.',
                'I am asked for the neighbors that {genes} have in common in {layer}.'],
}
NOT_DECLARED = [
    'the active graph declares {known}, and {unknown} is not among them.',
    '{unknown} does not appear in the active graph, whose layers are {known}.',
    "none of the active graph's layers ({known}) is {unknown}.",
    'the layers in the active graph are {known}; {unknown} is not one of them.',
]
NOT_ABSENCE = [
    'an unknown layer says nothing about whether {genes} {be} in the graph.',
    'the problem is the layer name {unknown}, not evidence that any gene is missing.',
    'an unregistered layer does not make {genes} absent; there is simply no layer to check.',
]
DEFER_FOR_LAYER = [
    'so the request fails with {code}, and I defer for a valid layer in place of {unknown} rather than call a tool{later}.',
    'this is {code}; I defer and ask for a registered layer instead of {unknown}{later}.',
    'that makes it {code}: no lookup can run on {unknown}, so I defer{later}.',
    'the request therefore ends as {code}, and I defer until a declared layer replaces {unknown}{later}.',
]


def unknown_layer(f):
    """S2.5.22, S2.6.18 and S2.7.22: a layer the active graph does not declare."""
    if 'layer_scope' in f.request:
        named = scope_layers(f.request['layer_scope'], f.layers)
        genes = [f.request['gene_id']]
        scope = scope_phrase(f.request['layer_scope'], f.layers)
    else:
        named = [f.request['layer_id']]
        genes = [q['gene_id'] for q in f.request['queries']] if 'queries' in f.request else f.request['gene_ids']
        scope = named[0]
    unknown = [layer for layer in named if layer not in f.layers]
    require(unknown, 'an unknown-layer rejection needs an undeclared layer')
    values = dict(gene=listed(genes), genes=listed(genes), be=be(genes), layer=named[0], scope=scope, unknown=listed(unknown))
    return [say(f.seed, 'asks', UNKNOWN_LAYER_ASKS[f.case], **values),
            say(f.seed, 'check', NOT_DECLARED, known=listed(f.layers), unknown=listed(unknown)),
            say(f.seed, 'absence', NOT_ABSENCE, **values),
            outcome(f, DEFER_FOR_LAYER, **values)]


MISSING_GENES_ASKS = {
    'S2.6.24': ['the request asks to classify genes against {layer}, but the gene list is null.',
                'this checks membership in {layer} for a gene list that is given as null.',
                'I am asked to classify the supplied genes in {layer}, yet the request supplies null instead of a list.',
                'for {layer}, the request wants every supplied gene classified, but it supplies null rather than genes.',
                'the gene list for this {layer} membership check is null.'],
    'S2.9.24': ['the request asks for the subgraph induced in {layer}, but the gene list is null.',
                'this wants the induced subgraph among a null gene list in {layer}.',
                'I am asked for the edges among the given genes in {layer}, and the genes are null.',
                'for {layer}, the request wants the induced subgraph of a gene list that is null.',
                'the genes for this {layer} subgraph are given as null.'],
}
NULL_IS_NOT_EMPTY = {
    'S2.6.24': ['null is not an empty list: an empty list would leave nothing to classify in {layer}, while null means no list was given.',
                'null means the genes for {layer} were never specified, which is different from an explicit empty list.',
                'an empty list would be answerable with an empty {layer} classification; null leaves the input undefined.',
                'with null there is no input to classify in {layer}, and treating it as an empty list would invent an answer.',
                'an explicit empty list would yield an empty classification in {layer}; null is a missing input instead.'],
    'S2.9.24': ['null is not an empty list: an empty list would give an empty {layer} subgraph, while null means no list was given.',
                'a missing list is not a request for an empty {layer} graph.',
                'null means the genes for the {layer} subgraph were never specified, which is different from an explicit empty list.',
                'treating null as an empty list would return an empty {layer} graph the user never asked for.',
                'an empty list would be answerable in {layer}; null leaves the input undefined.'],
}
DEFER_FOR_GENES = [
    'the request fails with {code}; I defer and ask for the genes to use in {layer}, keeping the genes as null in the request I report{later}.',
    'so this is {code}: I defer for the input genes and report the {layer} request with its gene list null, as given{later}.',
    'I stop with {code} and defer for the gene list, echoing it as null rather than an empty list for {layer}{later}.',
    "that is {code}; I defer without calling a tool on {layer} and keep the request's null gene list unchanged{later}.",
    'with no genes given for {layer}, this is {code}; I defer for the list and keep it null in the reported request{later}.',
    'I defer with {code} until the user supplies genes for {layer}, and the request keeps its null gene list{later}.',
]


def missing_genes(f):
    """S2.6.24 and S2.9.24: no gene list."""
    require(f.request['gene_ids'] is None, 'a missing-gene rejection needs a null gene list')
    layer = f.request['layer_id']
    return [say(f.seed, 'asks', MISSING_GENES_ASKS[f.case], layer=layer),
            say(f.seed, 'null', NULL_IS_NOT_EMPTY[f.case], layer=layer),
            outcome(f, DEFER_FOR_GENES, layer=layer)]


PAIR_ASKS = [
    'the request asks for the shortest path with endpoint positions {genes} in {layer}.',
    'this wants an unweighted shortest path in {layer} for the endpoints {genes}.',
    'I am asked for the minimum-hop path between the listed endpoints {genes} in {layer}.',
    'the request gives {genes} as the endpoints of a shortest path in {layer}.',
    'for the endpoints {genes} in {layer}, the request asks for one unweighted shortest path.',
    'the shortest-path request in {layer} lists {genes} as its endpoints.',
]
NOT_A_PAIR = [
    'a path has exactly two endpoints, a start and an end, but the request lists {n} positions.',
    'that is {n} endpoint positions, and a shortest path needs exactly two.',
    'with {n} positions there is no single start-and-end pair to connect.',
    'shortest paths are defined between two endpoints, and {n} positions do not form a pair.',
    'the path tool takes exactly two endpoints; this list has {n}.',
]
REPEATED = ['{genes} {be} listed more than once.', '{genes} {be} repeated in the list.']
PAIR_OUTCOME = [
    'so the request fails with {code}, and I defer for a valid pair rather than guess which two of the {n} are meant{later}.',
    'this is {code}; I make no path call in {layer} and defer{later}.',
    'that makes it {code}: I defer until exactly two endpoints are given for {layer}{later}.',
    'the request ends as {code}, and I defer for a proper pair in {layer}{later}.',
    'with {n} endpoints, this is {code}; I defer and ask for two{later}.',
]


def invalid_pair(f):
    """S2.11.24: a path request without exactly two endpoint positions."""
    genes, layer = f.request['gene_ids'], f.request['layer_id']
    require(isinstance(genes, list) and len(genes) != 2, 'an invalid pair needs a list of other than two genes')
    repeated = list(dict.fromkeys(g for g in genes if genes.count(g) > 1))
    sentences = [say(f.seed, 'asks', PAIR_ASKS, genes=listed(genes), layer=layer),
                 say(f.seed, 'check', NOT_A_PAIR, n=len(genes))]
    if repeated:
        sentences.append(say(f.seed, 'repeated', REPEATED, genes=listed(repeated), be=be(repeated)))
    sentences.append(outcome(f, PAIR_OUTCOME, n=len(genes), layer=layer))
    return sentences


SHARED_ASKS = [
    'the request asks for the neighbors that {a} and {b} share in {layer} (direction {directions}).',
    'this intersects the {words} neighbor sets of {a} and {b} in {layer}, with direction {directions}.',
    'I am asked for the shared {words} neighbors of {a} and {b} in {layer} (direction {directions}).',
]
SHARED_DIRECTION_WORDS = {'in': 'incoming', 'out': 'outgoing', 'both': 'two-way', 'undirected': 'undirected'}
OUTSIDE_MULTIPLEX = [
    'the supplied membership record {evidence} shows that {absent} {be} not in the multiplex, while {present} {is_present} present.',
    'according to {evidence}, {absent} {be} absent from the multiplex and {present} {is_present} in it.',
    'membership evidence {evidence} places {absent} outside the multiplex and {present} inside it.',
]
EMPTY_LIST_IS_NOT_EMPTY_RESULT = [
    "the neighbor list {evidence} for {gene} is empty, but that does not make the intersection empty: {absent} has no neighbor set in this multiplex to intersect.",
    'the empty list {evidence} for {gene} is beside the point, because a shared-neighbor set needs both genes in the multiplex.',
    'an intersection needs both genes in the multiplex, so the empty neighbor list {evidence} cannot stand in for an empty result.',
]
LIST_DOES_NOT_SETTLE = [
    'the neighbor list {evidence} for {gene} cannot settle the intersection, because {absent} has no neighbor set in this multiplex.',
    'a shared-neighbor set needs both genes in the multiplex, so the list {evidence} for {gene} does not decide it.',
]
SHARED_OUTCOME = [
    'so the request ends as {code}, and I defer with the {layer} intersection unavailable{later}.',
    'this is {code}; I report the supplied evidence as partial results and defer, since {absent} is outside the multiplex{later}.',
    'that makes it {code}: no shared-neighbor set is defined in {layer}, so I defer{later}.',
]


def shared_outside_multiplex(f):
    """S2.7.26: a shared-neighbor request where one gene is not in the multiplex."""
    queries = f.request['queries']
    a, b = (q['gene_id'] for q in queries)
    layer = f.request['layer_id']
    directions = list(dict.fromkeys(q['direction'] for q in queries))
    membership = [o for o in f.observations if o['operation'] == 'check_multiplex_membership']
    lists = [o for o in f.observations if o['operation'] == 'get_neighbors' and o.get('status') == 'resolved']
    require(len(membership) == 1 and len(lists) <= 1, 'unexpected shared-neighbor evidence')
    absent, present = membership[0]['result']['absent_gene_ids'], membership[0]['result']['present_gene_ids']
    require(absent and set(absent) | set(present) == {a, b}, 'membership evidence does not cover both genes')
    sentences = [say(f.seed, 'asks', SHARED_ASKS, a=a, b=b, layer=layer,
                     directions=directions[0] if len(directions) == 1 else listed(directions),
                     words=listed(SHARED_DIRECTION_WORDS[d] for d in directions)),
                 say(f.seed, 'membership', OUTSIDE_MULTIPLEX, evidence=evidence_ids(membership[0]), absent=listed(absent),
                     be=be(absent), present=listed(present) if present else 'neither other gene',
                     is_present='is' if len(present) <= 1 else 'are')]
    if lists:
        neighbors = lists[0]
        empty = neighbors['result']['collection']['total_count'] == 0
        sentences.append(say(f.seed, 'list', EMPTY_LIST_IS_NOT_EMPTY_RESULT if empty else LIST_DOES_NOT_SETTLE,
                             evidence=evidence_ids(neighbors), gene=neighbors['arguments']['gene_id'], absent=listed(absent)))
    sentences.append(outcome(f, SHARED_OUTCOME, layer=layer, absent=listed(absent)))
    return sentences


# --- Claims the evidence cannot decide ---------------------------------------

DEFER_FOR_TRUTH = [
    'the truth scope is unsupported ({code}), so I defer instead of calling the statement true or false from {evidence}{later}.',
    'this is {code}; I keep {evidence} as a partial result and defer{later}.',
    'so the statement stays undecided with {code}, and I defer with {evidence} as the only evidence{later}.',
    'that makes it {code}: {evidence} cannot decide it, so I defer{later}.',
]
ALL_LAYER_PATH_CLAIM = [
    'the request asks me to judge the statement that there is no path from {a} to {b} in any layer of {multiplex}.',
    'this asks whether {a} and {b} are unconnected in every layer, a claim with truth scope all_layers.',
    'I am asked to decide a claim about every layer: that no path joins {a} and {b} anywhere in {multiplex}.',
]
ONE_LAYER_NO_PATH = [
    'the supplied evidence {evidence} finds no {kind}path between them, and only in {layer}.',
    '{evidence} shows no {kind}path from {a} to {b} in {layer} and covers no other layer.',
    'the only evidence, {evidence}, is a {layer} search that found no {kind}path.',
]
LOCAL_NEGATIVE = [
    'a negative result in {layer} cannot establish absence in every layer.',
    "{layer}'s missing path says nothing about the other layers.",
    'the claim reaches beyond {layer}, so this local result cannot decide it.',
]


def all_layer_path_claim(f):
    """S2.11.36: a claim about every layer, judged from a one-layer path search."""
    a, b = f.request['gene_ids']
    layer = f.request['layer_id']
    require(f.options['truth_scope'] == 'all_layers' and f.options['claim'] == 'absence_holds_in_other_layers',
            'unexpected path claim')
    searches = [o for o in f.observations if o['operation'] == 'shortest_path']
    require(len(searches) == 1 and searches[0]['result']['path_found'] is False
            and searches[0]['arguments']['layer_id'] == layer, 'the path claim needs one negative search in the request layer')
    evidence = evidence_ids(searches[0])
    kind = 'source-to-target ' if f.request['direction'] == 'source_to_target' else ''
    return [say(f.seed, 'asks', ALL_LAYER_PATH_CLAIM, a=a, b=b, multiplex=f.request['multiplex_id']),
            say(f.seed, 'evidence', ONE_LAYER_NO_PATH, evidence=evidence, kind=kind, a=a, b=b, layer=layer),
            say(f.seed, 'limit', LOCAL_NEGATIVE, layer=layer),
            outcome(f, DEFER_FOR_TRUTH, evidence=evidence)]


def outside_layer(f, gene, layer):
    """The one supplied membership record, which must place the gene in the multiplex but outside the layer."""
    records = [o for o in f.observations if o['operation'] == 'get_nodes_by_layer']
    require(len(records) == 1 and records[0]['arguments']['layer_id'] == layer
            and records[0]['result']['not_in_layer_gene_ids'] == [gene], 'expected one record placing the gene outside the layer')
    return evidence_ids(records[0])


OTHER_LAYERS_CLAIM = [
    'the request asks me to judge whether {gene} is absent from every layer in {truth_layers}.',
    "this asks about {gene}'s absence from {truth_layers}, with truth scope layers.",
    'I am asked to decide a claim about {truth_layers}: that {gene} is in none of them.',
]
MEMBERSHIP_ELSEWHERE = [
    'the supplied evidence {evidence} classifies {gene} only in {layer}, where it is outside the layer but present in the multiplex.',
    '{evidence} covers {layer} alone and shows {gene} absent from it, though still in the multiplex.',
    'the available membership record, {evidence}, is for {layer} and finds {gene} not in that layer.',
]
OTHER_LAYERS_LIMIT = [
    'membership in {layer} says nothing about {truth_layers}.',
    'the claim concerns {truth_layers}, so a classification in {layer} cannot settle it.',
    'that evidence does not cover {either_layer}.',
]


def other_layers_claim(f):
    """S2.12.25: a claim about other layers, judged from membership in one layer."""
    gene, layer = f.request['genes'][0], f.request['layer_id']
    require(f.options['truth_scope'] == 'layers' and f.options['truth_layer_ids'] and layer not in f.options['truth_layer_ids'],
            'unexpected layer claim')
    truth_layers = listed(f.options['truth_layer_ids'])
    evidence = outside_layer(f, gene, layer)
    return [say(f.seed, 'asks', OTHER_LAYERS_CLAIM, gene=gene, truth_layers=truth_layers),
            say(f.seed, 'evidence', MEMBERSHIP_ELSEWHERE, evidence=evidence, gene=gene, layer=layer),
            say(f.seed, 'limit', OTHER_LAYERS_LIMIT, layer=layer, truth_layers=truth_layers,
                either_layer=' or '.join(f.options['truth_layer_ids'])),
            outcome(f, DEFER_FOR_TRUTH, evidence=evidence)]


EXPRESSION_CLAIM = [
    'the request asks me to judge the statement that {gene} is not biologically expressed in the context of {layer}.',
    'this is a claim about biological expression (truth scope expression) for {gene} in {layer}.',
    'I am asked whether {gene} is unexpressed in the {layer} context.',
]
NOT_IN_LAYER = [
    '{evidence} shows that {gene} is not in {layer}, though it is in the multiplex.',
    'the supplied evidence {evidence} finds {gene} outside {layer}.',
    'according to {evidence}, {layer} does not contain {gene}.',
]
GRAPH_IS_NOT_EXPRESSION = [
    'absence from {layer} is a graph fact about {gene}; it does not show whether {gene} is expressed.',
    'membership in {layer} cannot decide whether {gene} is biologically expressed.',
    'a gene can be missing from {layer} for reasons that have nothing to do with its expression.',
]


def expression_claim(f):
    """S2.12.36: a claim about biological expression, judged from layer membership."""
    gene, layer = f.request['genes'][0], f.request['layer_id']
    require(f.options['truth_scope'] == 'expression', 'unexpected expression claim')
    evidence = outside_layer(f, gene, layer)
    return [say(f.seed, 'asks', EXPRESSION_CLAIM, gene=gene, layer=layer),
            say(f.seed, 'evidence', NOT_IN_LAYER, evidence=evidence, gene=gene, layer=layer),
            say(f.seed, 'limit', GRAPH_IS_NOT_EXPRESSION, gene=gene, layer=layer),
            outcome(f, DEFER_FOR_TRUTH, evidence=evidence)]


CAUSAL_CLAIM = [
    'the request asks me to judge the biological statement that {a} and {b} have a causal effect on one another in {layer}.',
    'this is a causal claim about {a} and {b} in the setting of {layer}, to be judged from graph evidence only.',
    'I am asked whether {a} and {b} affect each other causally in {layer}.',
]
UNDIRECTED_EDGE_EVIDENCE = [
    '{evidence} records an undirected edge between {a} and {b} in {layer}.',
    'the supplied edge evidence {evidence} shows {a} and {b} connected in {layer}, with no direction.',
    'according to {evidence}, {layer} links {a} and {b} by an undirected edge.',
]
NO_EDGE_EVIDENCE = [
    '{evidence} records no edge between {a} and {b} in {layer}.',
    'the supplied edge evidence {evidence} finds {a} and {b} unconnected in {layer}.',
]
EDGE_IS_NOT_CAUSE = [
    'an edge between {a} and {b} records association in {layer}, not cause and effect.',
    'an edge between {a} and {b} cannot establish causation, whatever its weight.',
    'a connection in {layer} does not tell which gene, if either, changes the other.',
]


def causal_claim(f):
    """S2.13.31: a causal claim, judged from an edge record."""
    a, b = f.request['genes']
    layer = f.request['layer_id']
    require(f.options['claim'] == 'causal_effect', 'unexpected biological claim')
    edges = [o for o in f.observations if o['operation'] == 'get_edge']
    require(len(edges) == 1 and edges[0]['result']['layer_id'] == layer, 'the causal claim needs one edge record in the layer')
    evidence = evidence_ids(edges[0])
    found = edges[0]['result']['edge_exists']
    require(found is False or edges[0]['result']['directed'] is False, 'a directed edge needs its own wording')
    return [say(f.seed, 'asks', CAUSAL_CLAIM, a=a, b=b, layer=layer),
            say(f.seed, 'evidence', UNDIRECTED_EDGE_EVIDENCE if found else NO_EDGE_EVIDENCE, evidence=evidence, a=a, b=b, layer=layer),
            say(f.seed, 'limit', EDGE_IS_NOT_CAUSE, a=a, b=b, layer=layer),
            outcome(f, DEFER_FOR_TRUTH, evidence=evidence)]


RENDERERS = {
    'S2.1.28': edge_direction, 'S2.2.19': multiplex_edge_direction, 'S2.3.23': neighbor_direction,
    'S2.4.21': neighbor_direction, 'S2.4.22': neighbor_ranking, 'S2.5.22': unknown_layer, 'S2.6.18': unknown_layer,
    'S2.6.24': missing_genes, 'S2.7.22': unknown_layer, 'S2.7.26': shared_outside_multiplex,
    'S2.8.27': degree_direction, 'S2.9.24': missing_genes, 'S2.11.24': invalid_pair, 'S2.11.25': path_direction,
    'S2.11.36': all_layer_path_claim, 'S2.12.25': other_layers_claim, 'S2.12.36': expression_claim,
    'S2.13.31': causal_claim,
}


def reject_text(row, plan):
    """The v4 text of the single reject turn of a changed type."""
    case = plan['case_id']
    turn = plan['turns'][0]
    issue = turn['missing_work']['issue_code']
    require(len(plan['turns']) == 1 and issue == ISSUES[case] and turn['decision']['kind'] == 'defer',
            f'{case} is not a single-turn {ISSUES[case]} deferral')
    for identity in turn['identities']:
        require(identity['state'] == 'canonical_literal' or identity['literal'] is None,
                'a reject input needs registry wording that v4 does not have yet')
    harness = json.loads(row['messages'][1]['content'])
    layers = {layer['layer_id']: {'directed': layer['directed'], 'family': layer.get('family')}
              for layer in harness['active_graph']['layers']}
    observations = [r['observation'] for r in plan['records'] if r['record_id'] in turn['used_record_ids']]
    facts = SimpleNamespace(case=case, issue=issue, seed=f"{row['row_id']}:0", request=plan['task']['request'],
                            options=plan['task']['options'], framing=plan['task']['framing'], layers=layers,
                            observations=observations)
    text = ' '.join(RENDERERS[case](facts))
    request = facts.request
    genes = request.get('gene_ids', request.get('genes', [request['gene_id']] if 'gene_id' in request else None))
    if 'queries' in request:
        genes = [q['gene_id'] for q in request['queries']]
    shown = [issue, *(genes or ['null']), *([request['layer_id']] if 'layer_id' in request else [])]
    require(all(str(value) in text for value in shown), f'{case} reasoning lost a request value')
    return text


class Family:
    """One family's v4 renderer: v3 for every turn, except the reject turns of its changed types."""

    def __init__(self, name):
        self.__file__ = __file__
        self.family = name
        self.v3 = importlib.import_module(f"runtime.world_model.s2_{name.split('.')[1]}_reasoning_v3")
        self.CASE_IDS = self.v3.CASE_IDS
        self.CHANGED_CASES = tuple(case for case in RENDERERS if case.rsplit('.', 1)[0] == name)
        require(self.CHANGED_CASES, f'{name} has no v4 reject types')
        self.prepare_context = getattr(self.v3, 'prepare_context', None) or self.v3.execution.prepare_context
        # v3 rebuilt 64 S2.7.13 rows without their injected empty pages (6 -> 4 calls); those rows
        # are rendered through the same repair, as the v3 family build did.
        self.repaired, self.repair = set(), None
        if name == 'S2.7':
            from . import s2_7_pagination_repair_v3 as repair
            self.repaired, self.repair = set(repair.authorized_row_ids()), repair.repair_row

    def adapt_row(self, row, context, bundle, cache):
        if row['row_id'] in self.repaired:
            revised, plan = self.repair(row, context, bundle, cache)
        else:
            revised, plan = self.v3.adapt_row(row, context, bundle, cache)
        if self.family == 'S2.6':
            # The one-phrase refinement v3's S2.6 training rows received (refine_world_model_s2_6_reasoning_v3):
            # "established" read as if membership were positive.
            for message in revised['messages'][3:]:
                if message['role'] == 'assistant':
                    message['thinking'] = message['thinking'].replace('Membership is already established for ',
                                                                      'Membership classification is already known for ')
        if plan['case_id'] in self.CHANGED_CASES:
            assistants = [m for m in revised['messages'][3:] if m['role'] == 'assistant']
            require(len(assistants) == 1, 'a reject row has more than one assistant turn')
            assistants[0]['thinking'] = reject_text(row, plan)
        return revised, plan


class Composed:
    """A family's full v4 renderer: its reject rewrites, then the shared v4 turn structure on every row."""

    def __init__(self, base):
        from . import s2_reasoning_v4
        self.base, self.compose = base, s2_reasoning_v4.compose
        self.__file__ = base.__file__
        self.REJECT_CASES = tuple(base.CHANGED_CASES)
        self.CASE_IDS = base.CASE_IDS
        self.CHANGED_CASES = tuple(base.CASE_IDS)       # every type now gets the v4 structure
        self.prepare_context = base.prepare_context
        self.v3 = getattr(base, 'v3', None)

    def adapt_row(self, row, context, bundle, cache):
        revised, plan = self.base.adapt_row(row, context, bundle, cache)
        self.compose(row, revised, plan, skip_final=plan['case_id'] in self.REJECT_CASES)
        return revised, plan


def family(name):
    """The v4 renderer for an S2 family."""
    if name == 'S2.10':
        return Composed(importlib.import_module('runtime.world_model.s2_10_reasoning_v4'))
    return Composed(Family(name))
