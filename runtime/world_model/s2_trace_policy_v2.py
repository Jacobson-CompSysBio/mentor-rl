"""Uniform, metadata-only adapters for the frozen S2 family evidence policies.

These adapters take literal task inputs and visible observations. They never
receive the graph executor, a sampling fact, a target answer, or a complete row.
"""

from copy import deepcopy
from dataclasses import dataclass
from importlib import import_module
from types import MappingProxyType, SimpleNamespace

from .s2_case_specs_v2 import PLANNERS
from .s2_multiplex import EvidenceError, MultiplexRuntime, SelectionError
from .sources import GENE_ID_PATTERN


class TracePolicyError(ValueError):
    pass


class HiddenGraphAccess(TracePolicyError):
    pass


@dataclass(frozen=True, slots=True)
class LayerMetadata:
    layer_id: str
    directed: bool

    def __getattr__(self, name):
        raise HiddenGraphAccess(f'policy cannot read layer data: {name}')


@dataclass(frozen=True, slots=True)
class PublicGraph:
    multiplex_id: str
    graph_version: str
    layers: object

    def __post_init__(self):
        # Copy metadata rather than accepting a proxy around a native view.
        if any(type(layer) is not LayerMetadata or layer.layer_id != key
               or type(layer.directed) is not bool for key, layer in self.layers.items()):
            raise HiddenGraphAccess('public graph accepts layer identity/direction metadata only')
        object.__setattr__(self, 'layers', MappingProxyType(dict(self.layers)))

    @classmethod
    def from_view(cls, view):
        return cls(view.multiplex_id, view.graph_version, MappingProxyType({
            layer: LayerMetadata(layer, view.layers[layer].directed) for layer in view.layer_order}))

    @property
    def layer_order(self):
        return tuple(self.layers)

    def to_dict(self):
        return {'multiplex_id': self.multiplex_id, 'graph_version': self.graph_version,
                'layers': [{'layer_id': layer, 'directed': self.layers[layer].directed} for layer in self.layer_order]}

    def __getattr__(self, name):
        raise HiddenGraphAccess(f'policy cannot read graph data: {name}')


@dataclass(frozen=True)
class PolicyStep:
    result: dict | None
    next_call: dict | None
    used: tuple
    provenance: dict
    issue_code: str | None = None
    status: str = 'resolved'
    coverage: dict | None = None
    entrypoint: str = ''


TASK_OPTIONS = {
    1: {'query_kind'}, 2: set(), 3: set(), 4: {'ranking'}, 5: set(), 6: {'batch_limit'},
    7: {'ranking'}, 8: set(), 9: {'require_all_in_layer'},
    10: {'require_all_in_layer', 'membership_first'},
    11: {'question_kind', 'claim', 'truth_scope', 'statement', 'membership_cards'},
    12: {'question_kind', 'claim', 'truth_scope', 'truth_layer_ids', 'truth_family', 'statement', 'require_membership'},
    13: {'question_kind', 'claim', 'subjects', 'statement', 'graph_claim', 'graph_truth_scope', 'layer_family'},
}
REQUEST_FIELDS = {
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


def _provenance(used):
    result = {'registry': [], 'graph': []}
    for observation in used:
        for channel in result:
            for record in observation['provenance'][channel]:
                if record not in result[channel]:
                    result[channel].append(deepcopy(record))
    return result


def _step(proof, used, entrypoint):
    call = None if proof.next_arguments is None else {'name': proof.next_tool, 'arguments': deepcopy(proof.next_arguments)}
    issue = getattr(proof, 'issue_code', None)
    return PolicyStep(deepcopy(proof.result), call, tuple(deepcopy(used)), deepcopy(proof.provenance),
                      issue, getattr(proof, 'status', 'not_found' if issue else 'resolved'),
                      getattr(proof, 'coverage', None), entrypoint)


def _retain_identities(step, identities, observations):
    """Keep the identity acquisition beside graph evidence for every family."""
    used = tuple(item for item in observations if item in identities or item in step.used)
    provenance = deepcopy(step.provenance)
    for item in identities:
        for record in item['provenance']['registry']:
            if record not in provenance['registry']:
                provenance['registry'].append(deepcopy(record))
    return PolicyStep(step.result, step.next_call, used, provenance, step.issue_code,
                      step.status, step.coverage, step.entrypoint)


def _identities(request, observations):
    """Resolve only literal gene inputs, including S1's original lookup outcomes."""
    values, identities = deepcopy(request), []
    for field in ('gene', 'genes', 'gene_id', 'gene_ids', 'queries'):
        if field not in values:
            continue
        items = values[field] if isinstance(values[field], list) else [values[field]]
        resolved = []
        for item in items:
            raw = item.get('gene_id') if isinstance(item, dict) else item
            if not isinstance(raw, str) or not raw.strip():
                raise SelectionError('invalid_input', 'MISSING_GENE')
            if GENE_ID_PATTERN.fullmatch(raw):
                gene = raw
                matches = [item for item in observations if item['operation'].startswith('lookup_human_')
                           and item['status'] == 'resolved' and item['result'].get('gene_id') == gene]
                identities.extend(item for item in matches if item not in identities)
            else:
                operation = 'lookup_human_ensembl_gene_id' if raw.strip().lower().startswith('ensg') else 'lookup_human_gene_symbol'
                key = 'gene_id' if operation.endswith('gene_id') else 'gene_symbol'
                from .s2_11_evidence import _registry_key
                matches = []
                for observation in observations:
                    if observation['operation'] != operation:
                        continue
                    if observation['status'] != 'resolved':
                        if observation['arguments'] == {key: raw}:
                            matches.append(observation)
                        continue
                    actual = _registry_key(operation, observation['arguments'], observation['result'])
                    try:
                        requested = _registry_key(operation, {key: raw}, observation['result'])
                    except EvidenceError:
                        continue
                    if actual == requested:
                        matches.append(observation)
                if not matches:
                    return None, PolicyStep(None, {'name': operation, 'arguments': {key: raw}}, tuple(identities),
                                            _provenance(identities), entrypoint='visible_identity_resolution'), identities
                chosen = matches[0]
                if chosen not in identities:
                    identities.append(chosen)
                if chosen['status'] != 'resolved':
                    return None, PolicyStep(None, None, tuple(identities), _provenance(identities),
                                            'UNRESOLVED_IDENTITY', chosen['status'], entrypoint='visible_identity_resolution'), identities
                gene = chosen['result']['gene_id']
            resolved.append({**item, 'gene_id': gene} if isinstance(item, dict) else gene)
        values[field] = resolved if isinstance(values[field], list) else resolved[0]
    return values, None, identities


def _calibrated_task(number, public, request, options, observations):
    """Validate literal task variants through the original metadata-only rules.

    The validation facts contain request identities and layer grammar only;
    membership, routes, and edges remain exclusively in visible observations.
    """
    module = import_module(f'runtime.world_model.s2_{number}_corpus')
    defaults = ({'question_kind': 'path', 'claim': None, 'truth_scope': None,
                 'statement': None, 'membership_cards': False} if number == 11 else
                {'question_kind': 'membership_card', 'claim': None, 'truth_scope': None,
                 'truth_layer_ids': None, 'truth_family': None, 'statement': None,
                 'require_membership': None} if number == 12 else
                {'question_kind': 'edge_card', 'claim': None, 'subjects': None,
                 'statement': None, 'graph_claim': None, 'graph_truth_scope': None})
    task = {**defaults, **options}
    # An unresolved identity or malformed scope is handled by the family
    # diagnostic policy before validating a canonical truth proposition.
    canonical, pending, _ = _identities(request, observations)
    if (pending is not None or not isinstance(request.get('layer_id'), str)
            or request['layer_id'] not in public.layers or request.get('multiplex_id') != public.multiplex_id):
        return task
    genes = canonical['gene_ids'] if number == 11 else canonical['genes']
    fact = SimpleNamespace(layer_id=request['layer_id'], gene_ids=genes,
                           gene_id=genes[0], layer_family=MultiplexRuntime(public).family_of(request['layer_id']))
    if number == 11:
        return module._task(public, fact, **task)
    if number == 12:
        # Choosing a default claim from a sampled source category would leak a
        # hidden membership fact. Assessed requests must name their proposition.
        if task['question_kind'].endswith(('support', 'truth')) and task['claim'] is None:
            raise TracePolicyError('calibrated membership requests require an explicit claim')
        return module.validate_task(public, fact, **task)
    return module.validate_task(public, fact, **task)


def decide(family, public, request, options, observations):
    """Evaluate one visible prefix. Result and next call are computed afresh."""
    if type(public) is not PublicGraph:
        raise HiddenGraphAccess('reference policies require the metadata-only public graph')
    number = int(family.split('.')[1])
    if number not in TASK_OPTIONS or set(options) - TASK_OPTIONS[number]:
        raise TracePolicyError('unknown family or non-request policy options')
    if set(request) - REQUEST_FIELDS[number]:
        raise TracePolicyError('request contains fields outside its literal request interface')
    request, options, observations = deepcopy(request), deepcopy(options), deepcopy(observations)
    entrypoint = PLANNERS[number]
    try:
        if number in (4, 7) and options.get('ranking') is not None:
            # These approved requests lack a cross-layer/shared ranking rule;
            # substituting canonical-ID order would change the user request.
            code = 'NEIGHBOR_RANKING_AMBIGUOUS' if number == 4 else 'SHARED_NEIGHBOR_RANKING_REQUIRED'
            return PolicyStep(None, None, (), {'registry': [], 'graph': []}, code, 'ambiguous',
                              entrypoint=f'runtime.world_model.s2_{number}_corpus.build_diagnostic')
        if number == 13 and options.get('question_kind') in ('family_card', 'family_support'):
            from .s2_13_evidence import CLAIM_VOCABULARY, family_result
            if (options['question_kind'] == 'family_card' and options.get('claim') is not None
                    or options['question_kind'] == 'family_support' and options.get('claim') not in CLAIM_VOCABULARY):
                raise TracePolicyError('family cards and assessed family support require their original claim fields')
            if (any(value is not None for value in request.values())
                    or any(value not in (None, []) for key, value in options.items()
                           if key not in ('question_kind', 'layer_family', 'claim'))):
                raise TracePolicyError('a conceptual family request cannot include a pair proposition')
            result = family_result(options['layer_family'], claim=options.get('claim'))
            return PolicyStep(result, None, (), {'registry': [], 'graph': []},
                              entrypoint='runtime.world_model.s2_13_evidence.family_result')
        if set(request) != REQUEST_FIELDS[number]:
            raise SelectionError('invalid_input', 'INVALID_SELECTION')
        if number == 3 and request['cursor'] is not None:
            raise TracePolicyError('native neighbor tasks start at the request origin; provide saved pages as observations')
        if any(key in options and type(options[key]) is not bool
               for key in ('require_all_in_layer', 'membership_first', 'membership_cards')):
            raise TracePolicyError('policy selector flags must be booleans')
        if 'batch_limit' in options and options['batch_limit'] is not None and (
                type(options['batch_limit']) is not int or options['batch_limit'] <= 0):
            raise TracePolicyError('membership batch_limit must be a positive integer or null')
        if number not in (12, 13):
            request, pending_identity, identities = _identities(request, observations)
            if pending_identity is not None:
                return pending_identity
            observations = [item for item in observations if not item['operation'].startswith('lookup_human_') or item in identities]
        elif (not isinstance(request.get('genes'), list) or len(request['genes']) != (1 if number == 12 else 2)
              or any(not isinstance(raw, str) or not raw.strip() for raw in request['genes'])):
            raise SelectionError('invalid_input', 'INVALID_GENE_LIST' if number == 12 else 'INVALID_PAIR')
        identities = [o for o in observations if o['operation'].startswith('lookup_human_')]
        if number == 1:
            from .s2_1_production import _proof, _direction_result
            kind = options.get('query_kind', 'edge')
            # GraphView's original syntax/manifest checks, with no source access.
            from .s2_paths import PathRuntime
            check = {**request, 'direction': 'source_to_target' if public.layers.get(
                request.get('layer_id'), LayerMetadata('', False)).directed else 'undirected'}
            PathRuntime(public).validate_arguments(check)
            if len(set(request['gene_ids'])) != 2:
                raise SelectionError('invalid_input', 'INVALID_PAIR')
            if kind == 'edge':
                result, used = _proof(public, request, observations)
                call = None if result is not None else {'name': 'get_edge', 'arguments': request}
            else:
                if kind not in ('any_direction', 'both_directions', 'directionality'):
                    raise TracePolicyError('unsupported S2.1 query kind')
                pairs = [request['gene_ids']]
                if public.layers[request['layer_id']].directed:
                    pairs.append(request['gene_ids'][::-1])
                results, used, call = [], list(identities), None
                for pair in pairs:
                    args = {**request, 'gene_ids': pair}
                    value, supporting = _proof(public, args, observations)
                    if value is None:
                        call = {'name': 'get_edge', 'arguments': args}
                        break
                    results.append(value)
                    used.extend(o for o in supporting if o not in used)
                    if (kind == 'any_direction' and value['edge_exists'] is True
                            or kind == 'both_directions' and value['edge_exists'] is False):
                        break
                # Preserve null for an orientation that was not acquired.
                if call is None and len(results) < len(pairs):
                    empty = {**deepcopy(results[0]), 'gene_ids': pairs[1], 'edge_exists': None, 'weight': None}
                    results.append(empty)
                result = None if call else _direction_result(public, request, results, kind)
            return _retain_identities(PolicyStep(result, call, tuple(used), _provenance(used), entrypoint=entrypoint),
                                      identities, observations)
        if number == 2:
            from .s2_2_corpus import _remaining, _proofs
            from .s2_multiplex import _pair, _selection
            if not request['multiplex_id'] or request['layer_scope'] is None:
                raise SelectionError('invalid_input', 'MISSING_SCOPE')
            if request['multiplex_id'] != public.multiplex_id:
                raise SelectionError('not_found', 'UNKNOWN_MULTIPLEX')
            _pair(request['gene_ids'])
            _selection(request['edge_query'], request['mode'], request['top_k'])
            runtime = MultiplexRuntime(public)
            pending = _remaining(runtime, request, observations)
            rows, missing, used, provenance = _proofs(runtime, request, observations)
            result = None if pending is not None else runtime.assemble_result(
                request['gene_ids'], request['layer_scope'], request['edge_query'], request['mode'], request['top_k'], rows, missing)
            return _retain_identities(PolicyStep(result, None if pending is None else {'name': 'get_edge_layers', 'arguments': pending},
                              tuple(used), provenance, entrypoint=entrypoint), identities, observations)
        module = import_module(f'runtime.world_model.s2_{number}_corpus')
        if number == 3:
            from .s2_neighbors import NeighborRuntime
            # Its constructor normally builds a native adjacency index eagerly.
            # A denied index is sufficient for the existing visible collect().
            denied_index = SimpleNamespace(view=public)
            runtime = NeighborRuntime(public, index=denied_index)
            fact = SimpleNamespace(gene_id=request['gene_id'], layer_id=request['layer_id'], direction=request['direction'])
            result, pending, used, coverage = module._plan(runtime, public, fact, request['mode'], request['top_k'], observations)
            return _retain_identities(PolicyStep(result, None if pending is None else {'name': 'get_neighbors', 'arguments': pending},
                              tuple(used), _provenance(used), coverage=coverage, entrypoint=entrypoint), identities, observations)
        if number == 6:
            proof, used = module._plan(public, request, observations, options.get('batch_limit'))
        elif number == 9:
            proof, used = module._plan(public, request, observations, options.get('require_all_in_layer', False))
        elif number == 10:
            proof, used = module._plan(public, request, observations, options.get('require_all_in_layer', False),
                                       options.get('membership_first', False))
        elif number in (11, 12, 13):
            task = _calibrated_task(number, public, request, options, observations)
            proof, used = module._plan(public, request, observations, task)
        else:
            proof, used = module._plan(public, request, observations)
        return _retain_identities(_step(proof, used, entrypoint), identities, observations)
    except SelectionError as error:
        return PolicyStep(None, None, (), {'registry': [], 'graph': []}, error.issue_code, error.status,
                          entrypoint=entrypoint)
