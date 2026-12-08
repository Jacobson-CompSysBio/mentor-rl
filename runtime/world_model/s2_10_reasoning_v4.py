"""S2.10 v4 reasoning: reject turns show their check in varied natural language.

In v3, each S2.10 rejection was one fixed sentence that stated the verdict
("The gene list is missing. Defer for the selected genes ..."), identical in
all 512 rows of a type. These types fell sharply in v3 (S2.10.16 64/64 -> 4/64,
S2.10.30 63 -> 3) even though they held up in v1 and v2-nl.

v4 changes only the turns that end in a rejection, in four types:

* S2.10.16: no connectivity kind on a directed layer (CONNECTIVITY_KIND_REQUIRED)
* S2.10.17: a kind the layer does not support (CONNECTIVITY_KIND_UNAVAILABLE)
* S2.10.30: no gene list (MISSING_GENES)
* S2.10.33: an input outside the layer when all inputs must be in it
  (MEMBERSHIP_PRECONDITION_UNSATISFIED)

Every other turn, and every other type, is the v3 text byte for byte.

A reject turn follows the order of the native checks (gene list and layer
first, then the connectivity kind against the layer's direction, then the
all-members requirement) and says three things, each from facts the model can
see at that point:

1. what the request asks for, restated from its own fields;
2. the check that fails, citing the visible fact behind it: the layer's
   direction in the harness's active graph, or the supplied or returned
   membership evidence;
3. the outcome: the issue code, the deferral, and what the user must supply.

Wording varies by row through the seeded phrasings in s2_wording_v4.
"""
import json

from . import s2_10_reasoning_v3 as v3
from .s2_reject_reasoning_v4 import LATER_STEP
from .s2_wording_v4 import fill, listed, say

CASE_IDS = v3.CASE_IDS
VERSION = 'mentor-rl-s2-10-reasoning-plan-v4'
CHANGED_CASES = ('S2.10.16', 'S2.10.17', 'S2.10.30', 'S2.10.33')
prepare_context = v3.prepare_context
validate_execution = v3.validate_execution
require = v3.require


# --- Restating the request ---------------------------------------------------

ASKS_WITHOUT_KIND = [
    'the request asks for the connected components of {genes} in {layer} but leaves the connectivity kind unset.',
    'this partitions {genes} into components within {layer}, and the connectivity kind is given as null.',
    'I am asked to group {genes} into connected components in {layer}, with no connectivity kind specified.',
    'the request covers {genes} in {layer}; its connectivity kind is null.',
    'the components of {genes} in {layer} are requested without saying which connectivity kind to use.',
    'for {genes} in {layer}, the request wants a component partition but sets the connectivity kind to null.',
]
ASKS_WITH_KIND = [
    'the request asks for {kind} components of {genes} in {layer}.',
    'this groups {genes} in {layer} using {kind} connectivity.',
    'I am asked to partition {genes} within {layer} with the connectivity kind set to {kind}.',
    'the request wants the {kind} connected components of {genes} in {layer}.',
    'the request partitions {genes} in {layer}, asking for {kind} connectivity.',
    'for {genes} in {layer}, the request specifies {kind} as the connectivity kind.',
]
ASKS_WITHOUT_GENES = [
    'the request names {layer} but gives no gene list: the genes are null.',
    'this asks for components in {layer}, yet the input genes are null rather than a list.',
    'I am asked to partition genes in {layer}, but the request supplies null where the gene list should be.',
    'the request has a layer, {layer}, and no genes; the gene list is null.',
]
ASKS_ALL_MEMBERS = [
    'the request requires every one of {genes} to be in {layer} before they are partitioned with {kind} connectivity.',
    'this asks for {kind} components of {genes} in {layer}, and it requires all of them to be members of {layer}.',
    'all of {genes} must belong to {layer} for this request, because its all-members requirement is true.',
]
ASKS_ONE_MEMBER = [
    'the request requires {genes} to be in {layer} before it is partitioned with {kind} connectivity.',
    'this asks for {kind} components of {genes} in {layer}, and it requires {genes} to be a member of {layer}.',
    '{genes} must belong to {layer} for this request, because its all-members requirement is true.',
]

# --- The failing check -------------------------------------------------------

DIRECTED_NEEDS_KIND = [
    'the active graph lists {layer} as directed, so its components can be weak or strong, and the two can split the genes differently.',
    '{layer} is directed in the active graph, and an unset kind only defaults to undirected on an undirected layer, so for {layer} it has to be weak or strong.',
    'since the active graph marks {layer} as directed, the partition depends on whether weak or strong connectivity is meant.',
    'in the active graph {layer} is a directed layer, where a missing kind has no default: weak and strong connectivity are both possible readings.',
    '{layer} appears as directed in the active graph, and its edges can be grouped by weak or by strong connectivity, which need not agree.',
    'the active graph shows {layer} as a directed layer, so without a stated kind it is unclear whether to follow edge direction (strong) or ignore it (weak).',
]
UNDIRECTED_KIND_ON_DIRECTED = [
    'the active graph marks {layer} as directed, and a directed layer supports weak or strong components, not undirected ones.',
    '{layer} is directed in the active graph, so undirected connectivity does not apply there; its options are weak and strong.',
    'because {layer} is a directed layer in the active graph, {kind} is not one of its connectivity kinds.',
    'the active graph lists {layer} as directed, and undirected connectivity is only defined for undirected layers.',
    'in the active graph {layer} is directed; its components are either weak or strong, and undirected is not an option there.',
    '{layer} has directed edges according to the active graph, so undirected connectivity is not defined for it.',
]
DIRECTED_KIND_ON_UNDIRECTED = [
    'the active graph lists {layer} as undirected, and {kind} connectivity only applies to directed layers.',
    '{layer} is undirected in the active graph, so {kind} connectivity does not apply; the only kind it supports is undirected.',
    'because the active graph marks {layer} as undirected, weak and strong connectivity are not defined there.',
]
NULL_IS_NOT_EMPTY = [
    'null is not an empty list: an empty list would give an empty {layer} partition, but null leaves the input undefined.',
    'null means the genes for {layer} were never given, which differs from an explicit empty list that would be answerable.',
    'an empty list would yield no components in {layer}; null instead means there is nothing defined to partition.',
]
GENES_CHECKED_FIRST = [
    'the connectivity kind is also unset on directed {layer}, but the gene list is checked first, so the missing genes are what to report.',
    'the kind is null too, and {layer} is directed, but the missing gene list fails before the kind is checked.',
    'although an unset kind would matter on directed {layer}, the gene list is checked before it and fails first.',
]
SUPPLIED_EVIDENCE = [
    'the supplied membership evidence {evidence} shows that {findings}; it covers every requested gene, so no new call is needed.',
    'evidence {evidence}, already in the context, shows that {findings}; every input is classified there, so no call is needed.',
    'according to the supplied membership record {evidence}, {findings}; its coverage includes all the inputs, so nothing else needs to be looked up.',
]
RETURNED_EVIDENCE = [
    'the get_nodes_by_layer result {evidence} shows that {findings}.',
    'the membership check returned {evidence}, which shows that {findings}.',
    'according to the returned evidence {evidence}, {findings}.',
]
IN_LAYER = ['{genes} {be} in {layer}', '{layer} contains {genes}']
NOT_IN_LAYER = ['{genes} {be} outside {layer}, though still in the multiplex',
                '{genes} {be} absent from {layer} though present in the multiplex']
NOT_IN_MULTIPLEX = ['{genes} {be} not in the multiplex at all', '{genes} {be} missing from the multiplex entirely']
# --- The outcome: one sentence, ending '{later}.' (the later-step clause) -----

DEFER_FOR_KIND = [
    "that choice is the user's to make, so the request fails with {code}; I defer and ask whether weak or strong connectivity is wanted for {layer}{later}.",
    'no membership or subgraph lookup in {layer} can settle which kind is wanted, so I stop with {code} and defer for a weak or strong choice{later}.',
    'the request is incomplete ({code}), and I defer until a kind is chosen for {layer} rather than call a tool{later}.',
    'so this is {code}: I defer and ask for weak or strong connectivity before partitioning {genes}{later}.',
    "I cannot pick weak or strong for {layer} on the user's behalf, so this is {code}, and I defer for that choice{later}.",
    'the partition of {genes} stays undefined until a kind is given, which makes this {code}; I defer without a tool call{later}.',
]
DEFER_FOR_COMPATIBLE_KIND = [
    'the requested kind is unavailable for {layer} ({code}), so I defer for {compatible} rather than call a tool{later}.',
    'this is {code}: I will not swap in another kind for {layer}, so I defer and ask for {compatible}{later}.',
    'so the request fails with {code}, and I defer until the user picks {compatible} for {layer}{later}.',
    'that makes it {code}: no call can change the kind, so I defer for {compatible} before partitioning {genes}{later}.',
    'the kind and {layer} do not fit together ({code}); I defer and ask for {compatible} instead of guessing{later}.',
    'with {code}, there is nothing to look up in {layer}: I defer until {compatible} is requested{later}.',
]
DEFER_FOR_GENES = [
    'the request fails with {code}; I defer and ask for the genes to partition in {layer}, keeping the genes as null in the request I report{later}.',
    'so this is {code}: I defer for the input genes and report the {layer} request with its gene list null, as given{later}.',
    'I stop with {code} and defer for the genes, echoing them as null rather than an empty list for {layer}{later}.',
    "that is {code}; I defer without calling a tool on {layer} and keep the request's null gene list unchanged{later}.",
]
DEFER_FOR_MEMBERSHIP = [
    'an input is outside {layer}, so the all-members requirement fails with {code}, and I defer without partitioning{later}.',
    'that breaks the requirement for {layer}, which is {code}; I defer rather than return a partial partition{later}.',
    'the requirement is not met for {layer} ({code}), so I stop and defer instead of returning a partition{later}.',
    'so the request ends as {code}: with an input outside {layer}, I defer and return no partition{later}.',
]
IDENTITY = ['{evidence} maps {literal} to {gene}.', 'the registry record {evidence} resolves {literal} to {gene}.',
            '{literal} is {gene} according to {evidence}.']


def layer_is_directed(harness, layer_id):
    """The direction the harness's active graph shows the model for a layer."""
    matches = [layer['directed'] for layer in harness['active_graph'].get('layers', []) if layer['layer_id'] == layer_id]
    require(len(matches) == 1, f'the active graph does not show layer {layer_id}')
    return matches[0]


def identity_sentences(seed, turn):
    """One sentence per input the registry resolved from a symbol."""
    sentences = []
    for number, identity in enumerate(turn.get('identities', [])):
        require(identity['state'] in ('canonical_literal', 'resolved'), 'a reject turn has an unresolved input')
        if identity['state'] == 'resolved':
            sentences.append(say(seed, f'identity {number}', IDENTITY, literal=identity['literal'],
                                 gene=identity['gene_id'], evidence=listed(identity['registry_evidence_ids'])))
    return sentences


def membership_findings(seed, layer, genes, observations):
    """Where the evidence places each input, as clauses in input order."""
    places = {}
    for observation in observations:
        result = observation.get('result') or {}
        for field, place in (('layer_gene_ids', 'in'), ('not_in_layer_gene_ids', 'outside'), ('missing_gene_ids', 'missing')):
            for gene in result.get(field, []):
                if gene in genes:
                    require(places.setdefault(gene, place) == place, 'evidence places an input in two classes')
    require(set(places) == set(genes), 'membership evidence does not classify every input')
    require(any(places[gene] != 'in' for gene in genes), 'every input is in the layer, so the requirement holds')

    def clause(place, options):
        group = [gene for gene in genes if places[gene] == place]
        return fill(seed, f'membership {place}', options, genes=listed(group), layer=layer,
                    be='is' if len(group) == 1 else 'are') if group else None

    # Gene lists already use "and", so clauses join with ", and" and ", but".
    present = clause('in', IN_LAYER)
    outside = ', and '.join(c for c in (clause('outside', NOT_IN_LAYER), clause('missing', NOT_IN_MULTIPLEX)) if c)
    return f'{present}, but {outside}' if present else outside


def kind_phrase(kind):
    return kind if kind is not None else 'the default undirected'


def reject_turn(plan, index, harness, row_id):
    """The v4 text for a turn that ends in a rejection, or None for every other turn.

    Wording is seeded by the row, not the plan: rows that share a gene set
    share a plan, and they should still read differently.
    """
    case = plan['case_id']
    turn = plan['turns'][index]
    if case == 'S2.10.30':
        issue = plan['native_prerequisite_diagnostic']['issue_code']
    else:
        issue = (turn.get('missing_work') or {}).get('issue_code')
        if issue not in ('CONNECTIVITY_KIND_REQUIRED', 'CONNECTIVITY_KIND_UNAVAILABLE', 'MEMBERSHIP_PRECONDITION_UNSATISFIED'):
            return None
        require(turn['decision']['kind'] == 'defer' and turn['decision']['status'] != 'error', 'reject turn is not a deferral')
    require(case in CHANGED_CASES, f'{case} has a {issue} rejection that v4 does not cover')
    seed = f'{row_id}:{index}'
    request, options, framing = plan['task']['request'], plan['task']['options'], plan['task']['framing']
    layer, kind, genes = request['layer_id'], request['connectivity_kind'], request['gene_ids']
    directed = layer_is_directed(harness, layer)
    sentences = identity_sentences(seed, turn) if index == 0 else []
    later = fill(seed, 'later', LATER_STEP) if framing == 'step' else ''

    if issue == 'MISSING_GENES':
        require(genes is None, 'a missing-gene rejection needs a null gene list')
        sentences.append(say(seed, 'asks', ASKS_WITHOUT_GENES, layer=layer))
        sentences.append(say(seed, 'null', NULL_IS_NOT_EMPTY, layer=layer))
        if kind is None and directed:
            sentences.append(say(seed, 'order', GENES_CHECKED_FIRST, layer=layer))
        sentences.append(say(seed, 'outcome', DEFER_FOR_GENES, code=issue, layer=layer, later=later))
    elif issue == 'CONNECTIVITY_KIND_REQUIRED':
        require(kind is None and directed, 'a required-kind rejection needs no kind on a directed layer')
        sentences.append(say(seed, 'asks', ASKS_WITHOUT_KIND, genes=listed(genes), layer=layer))
        sentences.append(say(seed, 'check', DIRECTED_NEEDS_KIND, layer=layer))
        sentences.append(say(seed, 'outcome', DEFER_FOR_KIND, code=issue, layer=layer, genes=listed(genes), later=later))
    elif issue == 'CONNECTIVITY_KIND_UNAVAILABLE':
        require(kind in ('undirected', 'weak', 'strong') and directed == (kind == 'undirected'),
                'an unavailable-kind rejection needs a kind that does not match the layer')
        sentences.append(say(seed, 'asks', ASKS_WITH_KIND, genes=listed(genes), layer=layer, kind=kind))
        sentences.append(say(seed, 'check', UNDIRECTED_KIND_ON_DIRECTED if directed else DIRECTED_KIND_ON_UNDIRECTED,
                             layer=layer, kind=kind))
        compatible = 'weak or strong connectivity' if directed else 'undirected connectivity'
        sentences.append(say(seed, 'outcome', DEFER_FOR_COMPATIBLE_KIND, code=issue, compatible=compatible,
                             layer=layer, genes=listed(genes), later=later))
    else:
        require(options['require_all_in_layer'] is True, 'a membership rejection needs the all-members requirement')
        selected = [identity['gene_id'] for identity in turn['identities']]
        records = [r for r in plan['records'] if r['available_at'] <= index and r['record_id'] in turn['used_record_ids']]
        require(records, 'a membership rejection needs visible membership evidence')
        observations = [r['observation'] for r in records]
        asks = ASKS_ONE_MEMBER if len(selected) == 1 else ASKS_ALL_MEMBERS
        sentences.append(say(seed, 'asks', asks, genes=listed(genes), layer=layer, kind=kind_phrase(kind)))
        supplied = all(r['origin'] == 'supplied' for r in records)
        evidence = listed(e for o in observations for e in v3.evidence_ids(o))
        sentences.append(say(seed, 'evidence', SUPPLIED_EVIDENCE if supplied else RETURNED_EVIDENCE, evidence=evidence,
                             findings=membership_findings(seed, layer, selected, observations)))
        if supplied:
            require(not (turn['missing_work']['coverage'] or {}).get('unchecked_gene_ids'), 'supplied evidence leaves inputs unchecked')
        sentences.append(say(seed, 'outcome', DEFER_FOR_MEMBERSHIP, code=issue, layer=layer, later=later))

    text = ' '.join(sentences)
    shown = ['null'] if genes is None else [str(g) for g in genes]
    require(all(value in text for value in [layer, issue, *shown]), 'reject reasoning lost a request value')
    return text


def adapt_row(row, context, bundle, cache):
    """The v3 row with its reject turns rewritten; every other turn keeps the v3 text."""
    revised, plan = v3.adapt_row(row, context, bundle, cache)
    harness = json.loads(row['messages'][1]['content'])
    assistants = [m for m in revised['messages'][3:] if m['role'] == 'assistant']
    require(len(assistants) == len(plan['turns']), 'component assistant turn count changed')
    for index, message in enumerate(assistants):
        text = reject_turn(plan, index, harness, row['row_id'])
        if text is not None:
            message['thinking'] = text
    v3.execution._validate_source_row(revised, context)
    return revised, plan
