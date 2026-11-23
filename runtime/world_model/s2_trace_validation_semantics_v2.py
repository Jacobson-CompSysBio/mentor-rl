"""Independent visible-prefix adjudication for S2 v2 trace validation.

This module does not import the trace compiler, its policy adapters, or its
arithmetic implementation. It calls the frozen evidence contracts directly on
literal inputs and public metadata. Native source replay belongs to the audit's
separate source boundary; no source inventory is available to these checks.
"""

from copy import deepcopy
from dataclasses import dataclass
from importlib import import_module
from types import MappingProxyType, SimpleNamespace

from .s2_multiplex import EvidenceError, MultiplexRuntime, SelectionError
from .sources import GENE_ID_PATTERN


class SemanticValidationError(ValueError):
    """A literal task cannot be adjudicated under its approved interface."""


@dataclass(frozen=True, slots=True)
class MetadataLayer:
    layer_id: str
    directed: bool

    def __getattr__(self, name):
        raise SemanticValidationError(f'hidden layer data is unavailable: {name}')


@dataclass(frozen=True, slots=True)
class MetadataGraph:
    multiplex_id: str
    graph_version: str
    layers: object

    @property
    def layer_order(self):
        return tuple(self.layers)

    def __getattr__(self, name):
        raise SemanticValidationError(f'hidden graph data is unavailable: {name}')


def metadata_graph(document):
    if set(document) != {'multiplex_id', 'graph_version', 'layers'}:
        raise SemanticValidationError('public graph contains undeclared fields')
    layers = {}
    for row in document['layers']:
        if (set(row) != {'layer_id', 'directed'} or not isinstance(row['layer_id'], str)
                or type(row['directed']) is not bool or row['layer_id'] in layers):
            raise SemanticValidationError('invalid or duplicate public layer metadata')
        layers[row['layer_id']] = MetadataLayer(**row)
    return MetadataGraph(document['multiplex_id'], document['graph_version'], MappingProxyType(layers))


REQUEST_KEYS = {
    1: {'multiplex_id', 'layer_id', 'gene_ids'},
    2: {'multiplex_id', 'gene_ids', 'layer_scope', 'edge_query', 'mode', 'top_k'},
    3: {'multiplex_id', 'layer_id', 'gene_id', 'direction', 'mode', 'top_k', 'cursor'},
    4: {'multiplex_id', 'gene_id', 'layer_scope', 'direction', 'mode', 'top_k', 'cursor'},
    5: {'multiplex_id', 'gene_id', 'layer_scope', 'mode', 'top_k', 'cursor'},
    6: {'multiplex_id', 'layer_id', 'gene_ids'},
    7: {'multiplex_id', 'layer_id', 'queries'},
    8: {'multiplex_id', 'gene_id', 'layer_scope', 'direction', 'request_kind', 'hub_policy'},
    9: {'multiplex_id', 'layer_id', 'gene_ids', 'mode', 'top_k', 'cursor'},
    10: {'multiplex_id', 'layer_id', 'gene_ids', 'connectivity_kind'},
    11: {'multiplex_id', 'layer_id', 'gene_ids', 'direction'},
    12: {'multiplex_id', 'layer_id', 'genes'},
    13: {'multiplex_id', 'layer_id', 'genes', 'direction'},
}
OPTION_KEYS = {
    1: {'query_kind'}, 2: set(), 3: set(), 4: {'ranking'}, 5: set(), 6: {'batch_limit'},
    7: {'ranking'}, 8: set(), 9: {'require_all_in_layer'},
    10: {'require_all_in_layer', 'membership_first'},
    11: {'question_kind', 'claim', 'truth_scope', 'statement', 'membership_cards'},
    12: {'question_kind', 'claim', 'truth_scope', 'truth_layer_ids', 'truth_family', 'statement', 'require_membership'},
    13: {'question_kind', 'claim', 'subjects', 'statement', 'graph_claim', 'graph_truth_scope', 'layer_family'},
}


def _provenance(observations):
    value = {'registry': [], 'graph': []}
    for observation in observations:
        for channel in value:
            for item in observation['provenance'][channel]:
                if item not in value[channel]:
                    value[channel].append(deepcopy(item))
    return value


def _answer(result=None, next_call=None, used=(), provenance=None, *, status='resolved', issue=None, coverage=None):
    return {'result': deepcopy(result), 'next_call': deepcopy(next_call),
            'used_observations': deepcopy(list(used)),
            'provenance': deepcopy(_provenance(used) if provenance is None else provenance),
            'status': status, 'issue_code': issue, 'coverage': deepcopy(coverage)}


def _with_identities(answer, identities, observations):
    answer['used_observations'] = [deepcopy(item) for item in observations
                                   if item in identities or item in answer['used_observations']]
    for identity in identities:
        for source in identity['provenance']['registry']:
            if source not in answer['provenance']['registry']:
                answer['provenance']['registry'].append(deepcopy(source))
    return answer


def _resolve(request, observations, *, retain_all=False):
    """Resolve each literal against matching, already-visible registry records."""
    from .s2_11_evidence import _registry_key
    identities = [item for item in observations if item['operation'].startswith('lookup_human_')] if retain_all else []
    canonical = deepcopy(request)
    for field in ('gene', 'genes', 'gene_id', 'gene_ids', 'queries'):
        if field not in request:
            continue
        original = request[field]
        inputs = original if isinstance(original, list) else [original]
        outputs = []
        for item in inputs:
            raw = item.get('gene_id') if isinstance(item, dict) else item
            if not isinstance(raw, str) or not raw.strip():
                raise SelectionError('invalid_input', 'MISSING_GENE')
            if GENE_ID_PATTERN.fullmatch(raw):
                gene = raw
                matching = [record for record in observations if record['operation'].startswith('lookup_human_')
                            and record['status'] == 'resolved' and record.get('result', {}).get('gene_id') == gene]
                for record in matching:
                    if record not in identities:
                        identities.append(record)
            else:
                operation = ('lookup_human_ensembl_gene_id' if raw.strip().lower().startswith('ensg')
                             else 'lookup_human_gene_symbol')
                name = 'gene_id' if operation.endswith('gene_id') else 'gene_symbol'
                matching = []
                for record in observations:
                    if record['operation'] != operation:
                        continue
                    if record['status'] == 'resolved':
                        original_key = _registry_key(operation, record['arguments'], record['result'])
                        try:
                            requested_key = _registry_key(operation, {name: raw}, record['result'])
                        except EvidenceError:
                            continue
                        compatible = original_key == requested_key
                    else:
                        compatible = record['arguments'] == {name: raw}
                    if compatible:
                        matching.append(record)
                if not matching:
                    return None, identities, _answer(next_call={'name': operation, 'arguments': {name: raw}}, used=identities)
                selected = matching[0]
                if selected not in identities:
                    identities.append(selected)
                if selected['status'] != 'resolved':
                    return None, identities, _answer(used=identities, status=selected['status'], issue='UNRESOLVED_IDENTITY')
                gene = selected['result']['gene_id']
            outputs.append({**deepcopy(item), 'gene_id': gene} if isinstance(item, dict) else gene)
        canonical[field] = outputs if isinstance(original, list) else outputs[0]
    return canonical, identities, None


def _edge(view, request, observations, kind):
    """Use native edge evidence contracts and independently assemble quantifiers."""
    from .s2_13_evidence import _records, _ordinary
    from .s2_11_evidence import _inspect
    from .s2_paths import PathRuntime
    layer = view.layers.get(request.get('layer_id'))
    directed = False if layer is None else layer.directed
    PathRuntime(view).validate_arguments({**request, 'direction': 'source_to_target' if directed else 'undirected'})
    if len(set(request['gene_ids'])) != 2:
        raise SelectionError('invalid_input', 'INVALID_PAIR')
    if kind not in ('edge', 'directionality', 'any_direction', 'both_directions'):
        raise SemanticValidationError('unsupported edge query kind')
    visible = _records(view, observations)
    requested = [request['gene_ids']]
    if kind != 'edge' and directed:
        requested.append(request['gene_ids'][::-1])
    results, used = [], []
    for pair in requested:
        arguments = {**request, 'gene_ids': pair}
        facts = _inspect(view, {**arguments, 'direction': 'source_to_target' if directed else 'undirected'}, visible)
        result = _ordinary(view, arguments, visible, facts)
        matching = [record for record in visible if record['operation'] == 'get_edge' and record['arguments'] == arguments]
        selected = matching or list(facts.used)
        selected.extend(record for record in visible if record['operation'].startswith('lookup_human_') and record not in selected)
        for record in visible:
            if record in selected and record not in used:
                used.append(record)
        if result is None:
            return _answer(next_call={'name': 'get_edge', 'arguments': arguments}, used=used)
        results.append(result)
        if kind == 'any_direction' and result['edge_exists'] is True or kind == 'both_directions' and result['edge_exists'] is False:
            break
    if kind == 'edge':
        return _answer(result=results[0], used=used)
    if len(results) < len(requested):
        results.append({**deepcopy(results[0]), 'gene_ids': requested[1], 'edge_exists': None, 'weight': None})
    values = [row['edge_exists'] for row in results]
    complete = all(value is not None for value in values)
    any_edge = True if True in values else False if complete else None
    both = False if False in values else True if complete else None
    directionality = None
    if complete:
        directionality = ('undirected' if not directed and any_edge else 'neither' if not any_edge else
                          'both' if both else 'forward_only' if values[0] else 'reverse_only')
    checked = [pair for pair, result in zip(requested, results) if result['edge_exists'] is not None]
    result = {'query_kind': kind, 'gene_ids': list(request['gene_ids']), 'multiplex_id': request['multiplex_id'],
              'layer_id': request['layer_id'], 'directed': directed, 'directionality': directionality,
              'any_edge_exists': any_edge, 'both_directions_exist': both if directed else None,
              'edge_results': results, 'coverage': {'operation': 'edge_checks', 'requested_pairs': requested,
              'checked_pairs': checked, 'unchecked_pairs': [pair for pair in requested if pair not in checked]}}
    return _answer(result=result, used=used)


def _multiplex_edge(view, request, observations):
    from .s2_multiplex import _pair, _selection
    if not request['multiplex_id'] or request['layer_scope'] is None:
        raise SelectionError('invalid_input', 'MISSING_SCOPE')
    if request['multiplex_id'] != view.multiplex_id:
        raise SelectionError('not_found', 'UNKNOWN_MULTIPLEX')
    _pair(request['gene_ids'])
    _selection(request['edge_query'], request['mode'], request['top_k'])
    runtime = MultiplexRuntime(view)
    layers = runtime.resolve_scope(request['layer_scope'], request['edge_query'])
    rows, missing, used = [], [], []
    for record in observations:
        provenance = record['provenance']['graph']
        source = record.get('result', {})
        if (not provenance or any(item['graph_version'] != view.graph_version or item['multiplex_id'] != view.multiplex_id
                                 for item in provenance)
                or source.get('multiplex_id') != request['multiplex_id']
                or set(source.get('gene_ids', [])) != set(request['gene_ids'])):
            continue
        if record['operation'] == 'get_edge_layers':
            for row in source['layer_results'] or []:
                if row['layer_id'] in layers:
                    try:
                        rows.append(runtime.requery_layer(row, request['edge_query'], request['gene_ids']))
                    except EvidenceError:
                        continue
        elif record['operation'] == 'get_edge' and source['layer_id'] in layers:
            if not source['missing_gene_ids']:
                try:
                    rows.append(runtime.layer_from_edge(source, request['edge_query'], request['gene_ids']))
                except EvidenceError:
                    continue
        else:
            continue
        missing.extend(source['missing_gene_ids'])
        used.append(record)
    if used:
        try:
            result = runtime.assemble_result(request['gene_ids'], request['layer_scope'], request['edge_query'],
                                             request['mode'], request['top_k'], rows, sorted(set(missing)))
            return _answer(result=result, used=used)
        except EvidenceError:
            pass
    arguments = deepcopy(request)
    if used:
        checked = {row['layer_id'] for row in rows}
        remaining = [layer for layer in layers if layer not in checked]
        if request['mode'] == 'top_k':
            positives = {row['layer_id'] for row in rows if row['edge_exists']}
            matches = [layer for layer in layers if layer in positives]
            if len(matches) >= request['top_k']:
                boundary = layers.index(matches[request['top_k'] - 1])
                remaining = [layer for layer in layers[:boundary + 1] if layer not in checked]
            for layer in layers:
                if layer not in checked:
                    break
                arguments['top_k'] -= layer in positives
        arguments['layer_scope'] = {'kind': 'layers', 'layer_ids': remaining, 'layer_family': None}
    return _answer(next_call={'name': 'get_edge_layers', 'arguments': arguments}, used=used)


def _neighbors(view, request, observations):
    from .s2_neighbors import NeighborRuntime
    runtime = NeighborRuntime(view, index=SimpleNamespace(view=view))
    directions = ['in', 'out'] if request['direction'] == 'both' else [request['direction']]
    proofs = {direction: runtime.collect({**request, 'direction': direction}, observations) for direction in directions}
    used = []
    for proof in proofs.values():
        used.extend(item for item in proof.observations if item not in used)
    if len(directions) == 1:
        proof = proofs[directions[0]]
        call = None if proof.next_arguments is None else {'name': 'get_neighbors', 'arguments': proof.next_arguments}
        return _answer(result=proof.result, next_call=call, used=used)
    finished = {direction: proof.result for direction, proof in proofs.items() if proof.result is not None}
    absent = next((value for value in finished.values() if value['not_in_layer_gene_ids']), None)
    if absent is not None:
        finished = {direction: {**deepcopy(absent), 'direction': direction} for direction in directions}
    checked = [direction for direction in directions if direction in finished and not finished[direction]['missing_gene_ids']]
    coverage = {'operation': 'neighbor_directions', 'requested_directions': directions,
                'checked_directions': checked, 'unchecked_directions': [direction for direction in directions if direction not in checked]}
    if any(value['missing_gene_ids'] for value in finished.values()) or len(checked) == len(directions):
        result = {'gene_id': request['gene_id'], 'multiplex_id': view.multiplex_id, 'layer_id': request['layer_id'],
                  'direction': 'both', 'incoming': finished.get('in'), 'outgoing': finished.get('out'), 'coverage': coverage}
        return _answer(result=result, used=used, coverage=coverage)
    pending = next(direction for direction in directions if direction not in checked)
    return _answer(next_call={'name': 'get_neighbors', 'arguments': proofs[pending].next_arguments}, used=used, coverage=coverage)


def _calibrated(number, view, request, options, observations, canonical):
    module = import_module(f'runtime.world_model.s2_{number}_corpus')
    defaults = ({'question_kind': 'path', 'claim': None, 'truth_scope': None, 'statement': None, 'membership_cards': False}
                if number == 11 else {'question_kind': 'membership_card', 'claim': None, 'truth_scope': None,
                'truth_layer_ids': None, 'truth_family': None, 'statement': None, 'require_membership': None}
                if number == 12 else {'question_kind': 'edge_card', 'claim': None, 'subjects': None,
                'statement': None, 'graph_claim': None, 'graph_truth_scope': None})
    selected = {**defaults, **options}
    if (isinstance(request.get('layer_id'), str) and request['layer_id'] in view.layers
            and request.get('multiplex_id') == view.multiplex_id):
        genes = canonical['gene_ids'] if number == 11 else canonical['genes']
        fact = SimpleNamespace(layer_id=request['layer_id'], gene_ids=genes, gene_id=genes[0],
                               layer_family=MultiplexRuntime(view).family_of(request['layer_id']))
        if number == 11:
            selected = module._task(view, fact, **selected)
        else:
            if number == 12 and selected['question_kind'].endswith(('support', 'truth')) and selected['claim'] is None:
                raise SemanticValidationError('assessed membership tasks require their explicit claim')
            selected = module.validate_task(view, fact, **selected)
    evidence = import_module(f'runtime.world_model.s2_{number}_evidence')
    if number == 11:
        if selected['question_kind'] == 'path':
            return evidence.collect(view, canonical, observations)
        return evidence.calibrate(view, canonical, observations,
            path_requested=selected['question_kind'].startswith('path'), claim=selected['claim'],
            truth_scope=selected['truth_scope'], membership_cards=selected['membership_cards'])
    arguments = {'multiplex_id': request['multiplex_id'], 'layer_id': request['layer_id'], 'gene_ids': canonical['genes']}
    if number == 12:
        return evidence.collect(view, arguments, observations,
            classification_requested=selected['question_kind'].startswith('membership'), claim=selected['claim'],
            truth_scope=selected['truth_scope'], truth_layer_ids=selected['truth_layer_ids'],
            truth_family=selected['truth_family'], require_membership=selected['require_membership'])
    if len(set(canonical['genes'])) != 2:
        return SimpleNamespace(result=None, next_arguments=None, next_tool=None, observations=(),
                               provenance={'registry': [], 'graph': []}, status='invalid_input', issue_code='INVALID_PAIR')
    return evidence.collect(view, arguments, observations,
        acquisition_requested=selected['question_kind'].startswith('edge_'), claim=selected['claim'],
        subjects=selected['subjects'], graph_direction=request['direction'],
        truth_kind='graph' if selected['question_kind'] == 'graph_truth' else
                   'biological' if selected['question_kind'] == 'biological_truth' else None,
        graph_claim=selected['graph_claim'] or 'no_edge_recorded_in_scope', graph_truth_scope=selected['graph_truth_scope'] or 'scope')


def _inspect_prefix(task, public_graph, visible_observations):
    """Adjudicate one prefix without the producer policy or future observations.

    Failed responses remain timeline/transport records and must be checked by
    the caller; they supply no ordinary evidence to the frozen collectors.
    """
    family = task['family']
    try:
        number = int(family.removeprefix('S2.'))
    except (TypeError, ValueError) as error:
        raise SemanticValidationError('invalid family identity') from error
    if family != f'S2.{number}' or number not in REQUEST_KEYS:
        raise SemanticValidationError('unknown family identity')
    request, options = deepcopy(task['request']), deepcopy(task['options'])
    observations = deepcopy([item for item in visible_observations if item['status'] != 'error'])
    view = metadata_graph(public_graph)
    if set(options) - OPTION_KEYS[number] or set(request) - REQUEST_KEYS[number]:
        raise SemanticValidationError('task contains undeclared literal fields')
    if any(key in options and type(options[key]) is not bool for key in ('require_all_in_layer', 'membership_first', 'membership_cards')):
        raise SemanticValidationError('task flags must be explicit booleans')
    if 'batch_limit' in options and options['batch_limit'] is not None and (
            type(options['batch_limit']) is not int or options['batch_limit'] < 1):
        raise SemanticValidationError('membership batch limit must be a positive integer')
    try:
        if number in (4, 7) and options.get('ranking') is not None:
            return _answer(status='ambiguous', issue='NEIGHBOR_RANKING_AMBIGUOUS' if number == 4 else 'SHARED_NEIGHBOR_RANKING_REQUIRED')
        if number == 13 and options.get('question_kind') in ('family_card', 'family_support'):
            from .s2_13_evidence import CLAIM_VOCABULARY, family_result
            kind, claim = options['question_kind'], options.get('claim')
            if (kind == 'family_card' and claim is not None or kind == 'family_support' and claim not in CLAIM_VOCABULARY
                    or any(value is not None for value in request.values())
                    or any(value not in (None, []) for key, value in options.items() if key not in ('question_kind', 'layer_family', 'claim'))):
                raise SemanticValidationError('conceptual family task has incompatible proposition fields')
            return _answer(result=family_result(options['layer_family'], claim=claim))
        if set(request) != REQUEST_KEYS[number]:
            raise SelectionError('invalid_input', 'INVALID_SELECTION')
        if number == 3 and request['cursor'] is not None:
            raise SemanticValidationError('native neighbor request must start at the origin')
        if number in (12, 13) and (not isinstance(request['genes'], list) or len(request['genes']) != (1 if number == 12 else 2)
                or any(not isinstance(raw, str) or not raw.strip() for raw in request['genes'])):
            raise SelectionError('invalid_input', 'INVALID_GENE_LIST' if number == 12 else 'INVALID_PAIR')
        canonical, identities, pending = _resolve(request, observations, retain_all=number in (12, 13))
        if pending is not None:
            return pending
        if number not in (12, 13):
            observations = [record for record in observations if not record['operation'].startswith('lookup_human_') or record in identities]
        if number == 1:
            answer = _edge(view, canonical, observations, options.get('query_kind', 'edge'))
        elif number == 2:
            answer = _multiplex_edge(view, canonical, observations)
        elif number == 3:
            answer = _neighbors(view, canonical, observations)
        else:
            if number in (11, 12, 13):
                proof = _calibrated(number, view, request, options, observations, canonical)
            else:
                collect = import_module(f'runtime.world_model.s2_{number}_evidence').collect
                keywords = ({'batch_limit': options.get('batch_limit')} if number == 6 else
                            {'require_all_in_layer': options.get('require_all_in_layer', False)} if number == 9 else
                            {'require_all_in_layer': options.get('require_all_in_layer', False),
                             'membership_first': options.get('membership_first', False)} if number == 10 else {})
                proof = collect(view, canonical, observations, **keywords)
            issue = getattr(proof, 'issue_code', None)
            answer = _answer(result=proof.result, next_call=None if proof.next_arguments is None else
                             {'name': proof.next_tool, 'arguments': proof.next_arguments}, used=proof.observations,
                             provenance=proof.provenance, status=getattr(proof, 'status', 'not_found' if issue else 'resolved'),
                             issue=issue, coverage=getattr(proof, 'coverage', None))
        return _with_identities(answer, identities, observations)
    except SelectionError as error:
        return _answer(status=error.status, issue=error.issue_code)


def inspect_prefix(task, public_graph, visible_observations):
    """Return the independent adjudication and its approved execution binding.

    Hook names identify the frozen authoring interface, not functions invoked by
    this checker. Its proof evaluation goes directly through evidence contracts.
    """
    answer = _inspect_prefix(task, public_graph, visible_observations)
    number = int(task['family'].split('.')[1])
    entrypoint = ('runtime.world_model.s2_1_production._proof' if number == 1 else
                  'runtime.world_model.s2_2_corpus._remaining' if number == 2 else
                  f'runtime.world_model.s2_{number}_corpus._plan')
    if number in (4, 7) and task['options'].get('ranking') is not None:
        entrypoint = f'runtime.world_model.s2_{number}_corpus.build_diagnostic'
    elif number == 13 and task['options'].get('question_kind') in ('family_card', 'family_support'):
        entrypoint = 'runtime.world_model.s2_13_evidence.family_result'
    elif number not in (12, 13) and (answer['issue_code'] == 'UNRESOLVED_IDENTITY'
            or answer['next_call'] is not None and answer['next_call']['name'] in (
                'lookup_human_gene_symbol', 'lookup_human_ensembl_gene_id')):
        entrypoint = 'visible_identity_resolution'
    answer['entrypoint'] = entrypoint
    return answer
