"""S2 v4 reasoning: one turn structure for every type, on top of each family's v3 content.

Every row, whatever its branch, now opens the same way and closes with a stated
reason:

* First block: a restatement of the request from its own fields (the same
  phrasings for a valid row and a rejected one, so the opening words no longer
  predict the branch), then the family's v3 content for that block (registry
  mappings, what the supplied evidence settles, the action), then, where the
  request itself requires more than one call, the plan of calls.
* Middle blocks: the family's v3 content, then where the plan stands.
* Final block: the family's v3 content without its fixed closer ("...; stop
  without another call."), then one closing sentence that ties the decision to
  the evidence and to how the user framed the request.

The restatement also binds the arguments the v3 failures got wrong: a degree
request names its hub policy by ID and threshold, and a shared-neighbor
request names each gene with its own direction.

Everything a block says comes from what is visible at that block: the plan's
calls are described only by values the request already shows, and retries
and cursor follow-ups are never planned (no block can know of them before a
tool returns). Reject turns rewritten by s2_reject_reasoning_v4 and
s2_10_reasoning_v4 are left as they are.
"""
import json
import re

from .s2_derivations_v4 import claim_enumeration, derive
from .s2_wording_v4 import listed, masked, say

BOILERPLATE_EXEMPT = ('S2.13.1', 'S2.13.2', 'S2.13.3', 'S2.13.4', 'S2.13.5', 'S2.13.6')
DIRECTION_WORDS = {'in': 'incoming', 'out': 'outgoing', 'both': 'incoming and outgoing', 'undirected': 'undirected',
                   'incident': 'incident'}
OPENINGS = [
    'the request asks for {subject}.',
    'this is a request for {subject}.',
    'I am asked for {subject}.',
    'the question is about {subject}.',
    'the user wants {subject}.',
]
CLOSER_WORDS = re.compile(r'\b(stop|continue|return it)\b')
STOP = [
    '{evidence} answers the request as asked, and nothing else was requested, so I stop.',
    'with {evidence} the request is settled, and it stands alone, so I stop here.',
    'the answer rests on {evidence}; the user asked only for this, so I stop.',
    'nothing more is needed beyond {evidence}, and no later step was requested, so I stop.',
]
CONTINUE = [
    '{evidence} settles this step, and the user wants it as input to later work, so I continue.',
    'this answer from {evidence} feeds the next step of the request, so I continue.',
    'with {evidence} the step is done; the user asked for more after it, so I continue.',
    'the result from {evidence} is what the later work needs, so I continue to it.',
]
PLAN = [
    'that takes {n} calls: {calls}.',
    'I plan {n} calls: {calls}.',
    'answering needs {n} calls, {calls}.',
]
PROGRESS = [
    '{done} is back; {remaining} remains.',
    'that settles {done}, and {remaining} is still needed.',
    'with {done} in hand, the next planned call is {remaining}.',
]


def _scope(request):
    """The request's layer or layer scope in words."""
    if request.get('layer_id'):
        return request['layer_id']
    if request.get('layer_family'):
        return f"the {request['layer_family']} layers"
    scope = request.get('layer_scope') or {}
    if scope.get('kind') == 'layers':
        ids = scope['layer_ids']
        return ('layer ' if len(ids) == 1 else 'layers ') + listed(ids)
    if scope.get('layer_family'):
        return f"all {scope['layer_family']} layers"
    return 'all registered layers'


def _genes(request):
    for key in ('gene_ids', 'genes'):
        if isinstance(request.get(key), list):
            return request[key]
    if isinstance(request.get('queries'), list):
        return list(dict.fromkeys(q['gene_id'] for q in request['queries']))
    return [request['gene_id']] if request.get('gene_id') else []


def _bound(request, noun):
    """'the first 2 {noun}' for a top_k request, otherwise 'the {noun}'."""
    if request.get('mode') == 'top_k' and request.get('top_k'):
        return f"the first {request['top_k']} {noun}"
    return f'the {noun}'


def _gene_list(genes):
    return listed(genes) if genes else 'an explicitly empty gene list'


def subject(operation, request, options):
    """What the request asks for, as a noun phrase that names its genes and layers."""
    genes, scope = _genes(request), _scope(request)
    a, b = (genes + [None, None])[:2]
    listed_genes = _gene_list(genes)
    if operation == 'layer_edge':
        kind = options.get('query_kind')
        if kind == 'directionality':
            return f'the direction of the connection between {a} and {b} in {scope}'
        if kind == 'both_directions':
            return f'whether {a} and {b} are linked in both directions in {scope}'
        if kind == 'any_direction':
            return f'whether {a} and {b} are linked in either direction in {scope}'
        return f'the edge between {a} and {b} in {scope}'
    if operation == 'multiplex_edge':
        query = request.get('edge_query', 'any_direction')
        lead = 'whether any of' if request.get('mode') == 'exists' else _bound(request, 'layers among')
        return f'{lead} {scope} with a {query} edge from {a} to {b}'
    if operation in ('layer_neighbors', 'multiplex_neighbors'):
        word = DIRECTION_WORDS.get(request.get('direction'), request.get('direction'))
        return f"{_bound(request, word + ' neighbors')} of {a} in {scope}"
    if operation == 'gene_layers':
        return f"{_bound(request, 'layers')} of {scope} that contain {a}"
    if operation == 'nodes_by_layer':
        return f'which of {listed_genes} are members of {scope}' if len(genes) > 1 else f'whether {a} is a member of {scope}'
    if operation == 'shared_neighbors':
        roles = listed(f"the {DIRECTION_WORDS.get(q['direction'], q['direction'])} neighbors of {q['gene_id']}"
                       for q in request['queries'])
        return f'what {roles} have in common in {scope}'
    if operation == 'degree':
        word = DIRECTION_WORDS.get(request.get('direction'), request.get('direction'))
        text = f"the {word} degree of {a} over {scope}"
        policy = request.get('hub_policy')
        if request.get('request_kind') == 'degree_and_hub' and isinstance(policy, dict):
            text += (f", and whether it is a hub under policy {policy['policy_id']} "
                     f"at the {policy['threshold_percentile']}th percentile")
        return text
    if operation == 'induced_subgraph':
        text = f"{_bound(request, 'edges of the subgraph')} that {scope} induces on {listed_genes}"
        return text + (', with every input required to be in the layer' if options.get('require_all_in_layer') else '')
    if operation == 'connected_components':
        kind = request.get('connectivity_kind') or 'default'
        text = f'the {kind} connected components of {listed_genes} in {scope}'
        return text + (', with every input required to be in the layer' if options.get('require_all_in_layer') else '')
    if operation == 'path':
        if request.get('direction') == 'source_to_target':
            return f'the shortest source-to-target path from {a} to {b} in {scope}'
        return f'the shortest path between {a} and {b} in {scope}'
    claim = options.get('claim')
    about = listed_genes if genes else scope
    text = f'an assessment of {"the claim " + claim if claim else "what the evidence supports"} for {about} in {scope}'
    return text


def statement_check(request, answer):
    """The decision-bearing check for claim cards, stated in the final block where the card is built.

    v1 stated this rule in every claim type ("Only an explicit truth task receives a
    truth verdict"); v3 dropped it from the types without statement_true, and
    S2.12.6 fell 61 -> 3. Here it names the row's genes or layer and follows the answer.
    """
    cards = (answer.get('result') or {}).get('claim_cards') if isinstance(answer.get('result'), dict) else None
    if not cards:
        return None
    about = listed(_genes(request)) if _genes(request) else _scope(request)
    if any('statement_true' in card for card in cards):
        return f'the request asks for a truth verdict on {about}, so the card needs statement_true as well as claim_supported.'
    return f'the request asks only what the evidence supports for {about}, not for a truth verdict, so the card reports claim_supported without statement_true.'


def _answer_evidence(row, visible):
    """Up to two evidence IDs the final answer cites that the model has already seen."""
    provenance = row['messages'][-1]['content'].get('provenance') or {}
    ids = [p['evidence_id'] for channel in ('graph', 'registry') for p in provenance.get(channel) or []
           if isinstance(p, dict) and p.get('evidence_id') in visible]
    return list(dict.fromkeys(ids))[:2]


def describe(call, visible):
    """A planned call in words, using only values already visible."""
    args, name = call['arguments'], call['name']
    shown = lambda value: isinstance(value, str) and value in visible
    if name == 'get_edge' and all(shown(g) for g in args.get('gene_ids', [])):
        a, b = args['gene_ids']
        return f'get_edge for {a} to {b} in {args["layer_id"]}'
    if name == 'get_neighbors' and shown(args.get('gene_id')):
        return f"get_neighbors for {args['gene_id']} ({args['direction']}) in {args['layer_id']}"
    if name.startswith('lookup_human_'):
        return f"a registry lookup of {args.get('gene_symbol', 'the symbol')}"
    return f'{name} for the resolved inputs'


def planned_calls(plan):
    """The calls the request itself requires: both orientations of a pair, both neighbor lists,
    or a registry lookup before the graph call. Retries and cursor follow-ups are never planned."""
    events = [e['call'] for i, e in enumerate(plan.get('tool_events', []))
              if not e['call']['arguments'].get('cursor') and not (i and plan['tool_events'][i - 1]['call'] == e['call'])]
    if len(events) < 2:
        return []
    names = [c['name'] for c in events]
    if names == ['get_edge', 'get_edge'] and events[0]['arguments']['gene_ids'] == events[1]['arguments']['gene_ids'][::-1]:
        return events
    if names == ['get_neighbors', 'get_neighbors'] and events[0]['arguments']['gene_id'] != events[1]['arguments']['gene_id']:
        return events
    if names[0].startswith('lookup_human_') and len(events) == 2:
        return events
    return []


def _visible(row, upto):
    """Everything the model has seen before assistant block `upto`."""
    text, index = [json.dumps(m.get('content', '')) for m in row['messages'][1:3]], 0
    for message in row['messages'][3:]:
        if message['role'] == 'assistant':
            if index == upto:
                break
            text += [message.get('thinking', ''), json.dumps(message.get('tool_call', ''))]
            index += 1
        else:
            text.append(json.dumps(message.get('content', '')))
    return ' '.join(text)


def compose(row, revised, plan, skip_final=False):
    """Apply the v4 turn structure to a rendered row in place."""
    assistants = [m for m in revised['messages'][3:] if m['role'] == 'assistant']
    request, options, framing = plan['task']['request'], plan['task'].get('options') or {}, plan['task'].get('framing')
    operation = next((t.get('request_interpretation', {}).get('operation') for t in plan.get('turns', [])
                      if t.get('request_interpretation')), None)
    answer = row['messages'][-1]['content']
    calls = planned_calls(plan)
    straight = len(calls) == len(plan.get('tool_events', []))   # no retries or cursor follow-ups to interleave
    # A canonical ID resolved from a symbol is not visible until its registry evidence is;
    # until then the restatement shows the request's own literal.
    literals = {i['gene_id']: i['literal'] for t in plan.get('turns', []) for i in t.get('identities', [])
                if i.get('gene_id') and i.get('literal')}
    # Family-capability cards name no gene or layer, so every sentence is type-level by design
    # (exempt from the boilerplate cap, agreed 2026-11-23).
    exempt = plan['case_id'] in BOILERPLATE_EXEMPT
    harness = json.loads(row['messages'][1]['content'])
    supplied = [p['evidence_id'] for o in harness.get('observations', []) for channel in ('graph', 'registry')
                for p in (o.get('provenance') or {}).get(channel) or [] if isinstance(p, dict) and p.get('evidence_id')]
    supplied = list(dict.fromkeys(supplied))[:2]
    # For each block: the call it makes, and the call and tool response that came just before it.
    before, last_call, last_response = [], None, None
    for message in revised['messages'][3:]:
        if message['role'] == 'assistant':
            before.append((last_call, last_response))
            last_call = message.get('tool_call', last_call)
        elif message['role'] == 'tool':
            last_response = message.get('content')
    for index, message in enumerate(assistants):
        final = index == len(assistants) - 1
        if final and skip_final:
            continue
        seed = f"{row['row_id']}:{index}:v4"
        text = apply_rules(derive(bind_text(message['thinking'], request), plan, index), request)
        previous_call, previous_response = before[index]
        if index and isinstance(previous_response, dict) and previous_response.get('status') == 'error':
            evidence = _answer_evidence(row, _visible(revised, index)) if final else []
            text = bind_failure(text, seed, {'call': previous_call, 'response': previous_response}, evidence, final)
        if 'tool_call' in message:
            retry = (index and previous_call == message['tool_call'] and isinstance(previous_response, dict)
                     and previous_response.get('status') == 'error')
            text = bind_calls(text, seed, message['tool_call'], retry)
        if final:
            text = bind_deferral(text, request)
        text = attach_qualifiers(text)
        if not exempt:
            text = bind_remaining(text, request, supplied)
        parts = []
        if index == 0 and operation:
            opening = say(seed, 'opening', OPENINGS, subject=subject(operation, request, options))
            visible = _visible(revised, 0)
            for gene_id, literal in literals.items():
                if gene_id not in visible and gene_id in opening:
                    opening = opening.replace(gene_id, literal)
            parts.append(opening)
        if final:
            text = _drop_closer(text)
        parts.append(text)
        if index == 0 and calls:
            visible = _visible(revised, 0)
            described = listed(describe(c, visible) for c in calls)
            if calls[0]['name'] == 'get_edge':
                a, b = calls[0]['arguments']['gene_ids']
                parts.append(say(seed, 'plan', PLAN_BOTH, a=a, b=b, calls=described))
            else:
                parts.append(say(seed, 'plan', PLAN, n=len(calls), calls=described))
        elif not final and calls and straight and index < len(calls):
            visible = _visible(revised, index)
            parts.append(say(seed, 'progress', PROGRESS, done=describe(calls[index - 1], visible),
                             remaining=describe(calls[index], visible)))
        if final:
            enumeration = claim_enumeration(answer, options)
            if enumeration:
                parts.append(enumeration)
            check = statement_check(request, answer)
            if check:
                parts.append(check[0].upper() + check[1:])
            decision = answer.get('continuation_decision')
            if decision in ('stop', 'continue'):
                visible = _visible(revised, index)
                evidence = _answer_evidence(row, visible)
                cited = listed(evidence) if evidence else ('the request for ' + _scope(request))
                parts.append(say(seed, 'closer', STOP if decision == 'stop' else CONTINUE, evidence=cited))
        message['thinking'] = ' '.join(p for p in parts if p)


LABELS = re.compile(r'(Present elsewhere but absent from this layer|Absent from the multiplex): \[([^\]]*)\]\.?')
CALL_WORDS = re.compile(r'\b(Call|Query|Use|Follow|Repeat|Acquire|Retrieve|Resolve)\b')
FAILED = re.compile(r'failed with ([A-Z_]+)')
RESULT = re.compile(r'^(Therefore [\w_]+ is (?:supported|unsupported by this evidence))\.$|^(The statement in its requested truth scope is (?:true|false))\.$')
CALL_SENTENCE = ['call {name} {args}.', 'next, {name} {args}.', 'I will call {name} {args}.']
RETRY_SENTENCE = ['repeat {name} {args} with the same arguments.', 'call {name} {args} again, unchanged.']
FAILURE = [
    '{name} {args} failed with {code}, and {retry}.',
    'the {name} call {args} came back with {code}; {retry}.',
]
DEFER_AFTER_FAILURE = [
    'with {name} {args} unanswered, the request stays unresolved, so I defer{keep}.',
    'I defer because {name} {args} did not return{keep}.',
    'the failed {name} call {args} leaves the answer open, so I defer{keep}.',
]


def call_args(call):
    """A call's arguments in words: its genes, layer scope, direction and cursor."""
    args = call['arguments']
    genes = args.get('gene_ids') or ([args['gene_id']] if args.get('gene_id') else [])
    if args.get('gene_symbol'):
        genes = [args['gene_symbol']]
    parts = [('for ' + _gene_list(genes)) if genes else '']
    scope = args.get('layer_id') or (_scope(args) if args.get('layer_scope') else '')
    if scope:
        parts.append(f'in {scope}')
    if args.get('direction'):
        parts.append(f"(direction {args['direction']})")
    if args.get('cursor'):
        parts.append(f"from cursor {args['cursor']}")
    return ' '.join(p for p in parts if p)


def bind_calls(text, seed, call, retry):
    """Replace call sentences that name no argument with one that names the call's own arguments."""
    from .s2_reasoning_checks_v4 import is_constant, sentences
    kept = [s for s in sentences(text) if not (is_constant(s) and CALL_WORDS.search(s))]
    if call is not None and not any(call['name'] in s for s in kept):
        bank = RETRY_SENTENCE if retry else CALL_SENTENCE
        kept.append(say(seed, 'call', bank, name=call['name'], args=call_args(call)))
    return ' '.join(kept)


def bind_failure(text, seed, event, evidence, final):
    """Rewrite the fixed failure and deferral sentences after an error to name the failed call."""
    from .s2_reasoning_checks_v4 import is_constant, sentences
    out, code = [], (event['response'].get('error_code') or (FAILED.search(text) or [None, 'an error'])[1])
    name, args = event['call']['name'], call_args(event['call'])
    for s in sentences(text):
        simple = re.search(r'retry|no remaining|no retry', s) and re.search(r'\bfail', s)
        if final and is_constant(s) and s.startswith('Defer'):
            # Keep the deferral's own reason ("an incomplete search does not prove no path exists").
            keep = f' and keep {listed(evidence)} as partial results' if evidence else ''
            bound = say(seed, 'defer', DEFER_AFTER_FAILURE, name=name, args=args, keep=keep)
            reason = re.sub(r'^Defer(?: because|:|\.)?\s*', '', s).rstrip('.')
            out.append(bound[:-1] + '; ' + reason + '.' if reason else bound)
        elif is_constant(s) and simple:
            retry = 'the response allows one retry' if re.search(r'permits one retry|grants one retry', s) else 'no retry remains'
            out.append(say(seed, 'failure', FAILURE, name=name, args=args, code=code, retry=retry))
        elif is_constant(s) and re.search(r'\bfail', s):
            out.append(f'For the {name} call {args}, {s[0].lower()}{s[1:]}')
        else:
            out.append(s)
    return ' '.join(out)


# v3 rule reminders, each restated about the row it applies to (agreed rule: apply a rule to the
# row's values or leave it out). Values: gene, a, b, genes, scope, kind, direction.
RULES = {
    'Retain decreasing weight order, with canonical ID as the tie-breaker.':
        'Within {scope}, order the neighbors of {gene} by decreasing weight, breaking ties by canonical ID.',
    'The repeated endpoint is a layer member, so the empty traversal suffices; a self-loop does not change this distance.':
        '{a} is both endpoints and a member of {scope}, so the path is {a} alone with 0 hops; a self-loop would not change that distance.',
    'Qualifying layers in manifest order are none.': 'No layer qualifies for {a} and {b}.',
    'Combine the compatible observations by gene ID, retaining each neighbor once.':
        'Combine the compatible observations for {gene} by gene ID, keeping each neighbor once.',
    'The visible edges already connect this entire member set under the requested rule; additional edges cannot split its component.':
        'The visible edges already connect all of {genes} under {kind} connectivity, so further edges cannot split that component.',
    'The checked missing edge does not exclude an indirect route.':
        'The missing direct edge between {a} and {b} does not exclude an indirect route between them.',
    'The two query roles are identical, so one complete acquisition can supply both sets.':
        'Both roles ask for the same neighbor list of {gene}, so one complete acquisition supplies both sets.',
    'The gene is present in the layer; this direction has no neighbors.':
        '{gene} is a member of {scope} but has no neighbors in this direction.',
    'A scoped graph negative does not establish biological noninteraction.':
        'Finding no edge between {a} and {b} in {scope} does not establish that they do not interact biologically.',
    'The layer has no path for this pair; use an empty witness and null hop count.':
        '{scope} has no path between {a} and {b}, so the witness is empty and the hop count is null.',
    'The positive witness settles this existence request without scanning the remaining layers.':
        'The positive witness for {a} and {b} settles this existence request without scanning the remaining layers.',
    'The degree is known, but these observations do not supply its population rank.':
        'The degree of {gene} is known, but these observations do not supply its population rank.',
    'The saved observations do not cover all requested memberships and possible internal edges.':
        'The saved observations do not cover every membership and possible internal edge among {genes}.',
    'For each both-direction role, combine incoming and outgoing neighbors before intersecting the two role sets.':
        'For {genes}, each two-way role combines its incoming and outgoing neighbors before the two role sets are intersected.',
    'Classifying this directed pair requires checking both ordered orientations.': '',
}
PLAN_BOTH = [
    'classifying how {a} and {b} connect in a directed layer needs both orientations, so that takes 2 calls: {calls}.',
    'both orientations of {a} and {b} have to be checked, which takes 2 calls: {calls}.',
]


def apply_rules(text, request):
    from .s2_reasoning_checks_v4 import sentences
    genes = _genes(request)
    values = dict(gene=genes[0] if genes else _scope(request), a=(genes + ['', ''])[0], b=(genes + ['', ''])[1],
                  genes=_gene_list(genes), scope=_scope(request), kind=request.get('connectivity_kind') or 'the requested',
                  direction=request.get('direction'))
    out = []
    for s in sentences(text):
        if s in RULES:
            if RULES[s]:
                rewritten = RULES[s].format(**values)
                out.append(rewritten[0].upper() + rewritten[1:])
        else:
            out.append(s)
    return ' '.join(out)


EVIDENCE_NOUN = re.compile(r'\b(saved|supplied|visible|earlier|stored) ((?:bounded |complete |partial )?[a-z]+(?: [a-z]+)?)\b')


def bind_remaining(text, request, supplied):
    """Any sentence still naming nothing from its row says which evidence or inputs it is about:
    a sentence about saved or supplied evidence names that evidence; any other names the request's inputs."""
    from .s2_reasoning_checks_v4 import is_constant, sentences
    genes = _genes(request)
    about = f'{listed(genes)} in {_scope(request)}' if genes else _scope(request)
    out = []
    for s in sentences(text):
        if is_constant(s) and supplied and EVIDENCE_NOUN.search(s):
            s = EVIDENCE_NOUN.sub(lambda m: f'{m.group(1)} {m.group(2)} ({listed(supplied)})', s, count=1)
        elif is_constant(s):
            s = f'For {about}, {s[0].lower()}{s[1:]}'
        out.append(s)
    return ' '.join(out)


QUALIFIER = re.compile(r'^(That|These|Those|It|Its|This|Evidence for another)\b')


def attach_qualifiers(text):
    """Join a clause that explains the sentence before it ('That arrow does not ...') to that
    sentence, and a label that introduces a list ('Merge these lists by gene ID:') to its list."""
    from .s2_reasoning_checks_v4 import is_constant, sentences
    out = []
    for s in sentences(text):
        if out and is_constant(s) and QUALIFIER.match(s) and not is_constant(out[-1]):
            out[-1] = out[-1].rstrip('.') + '; ' + s[0].lower() + s[1:]
        elif out and out[-1].endswith(':') and is_constant(out[-1]):
            out[-1] = out[-1] + ' ' + s
        else:
            out.append(s)
    return ' '.join(out)


def bind_deferral(text, request):
    """A deferral reason in a final block names the inputs it holds for."""
    from .s2_reasoning_checks_v4 import is_constant, sentences
    genes = _genes(request)
    prefix = f'For {listed(genes)} in {_scope(request)}' if genes else f'For {_scope(request)}'
    return ' '.join(f'{prefix}, {s[0].lower()}{s[1:]}' if is_constant(s) and re.search(r'\b[Dd]efer\b', s) else s
                    for s in sentences(text))


def bind_text(text, request):
    """Labels and fixed results, stated with the row's own values."""
    def label(match):
        genes = [g.strip() for g in match.group(2).split(',') if g.strip()]
        if not genes:
            return ''
        verb = 'is' if len(genes) == 1 else 'are'
        return f"{listed(genes)} {verb} {match.group(1)[0].lower() + match.group(1)[1:]}."
    text = re.sub(r'\s+', ' ', LABELS.sub(label, text)).strip()
    from .s2_reasoning_checks_v4 import sentences
    about = listed(_genes(request)) if _genes(request) else _scope(request)
    out = []
    for s in sentences(text):
        match = RESULT.match(s)
        out.append(f'{(match.group(1) or match.group(2))} for {about}.' if match else s)
    return ' '.join(out)


def _drop_closer(text):
    """Remove v3's fixed closing sentences ('...; stop without another call.') from a final block."""
    from .s2_reasoning_checks_v4 import sentences
    kept = sentences(text)
    while kept and CLOSER_WORDS.search(kept[-1]) and masked(kept[-1]) == kept[-1]:
        kept.pop()
    if kept and ';' in kept[-1]:
        head, _, tail = kept[-1].rpartition(';')
        if CLOSER_WORDS.search(tail) and masked(tail) == tail:
            # 'This answers the standalone request; stop ...': the head only restates the closer.
            if masked(head) == head and not re.search(r'[A-Za-z]+:[\w:+.-]+|\[|=', head):
                kept.pop()
            else:
                kept[-1] = head.rstrip() + '.'
    return ' '.join(kept)
