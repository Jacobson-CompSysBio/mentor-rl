"""Source-backed tool boundary for trace plans; no corpus/evaluator I/O."""

from collections import defaultdict
from copy import deepcopy
from types import SimpleNamespace

from .s2_case_specs_v2 import fingerprint
from .s2_trace_policy_v2 import PublicGraph, TracePolicyError


OPERATIONS = frozenset({
    'lookup_human_gene_symbol', 'lookup_human_ensembl_gene_id', 'get_edge', 'get_edge_layers',
    'get_neighbors', 'get_neighbor_layers', 'get_gene_layers', 'get_nodes_by_layer',
    'get_degree', 'induce_subgraph', 'shortest_path', 'check_multiplex_membership', 'degree_distribution'})


class FixtureExecutor:
    """Execute original tools on an explicitly supplied immutable graph fixture.

    Source selection, graph loading, and training split checks belong to the
    caller. No projection of a large graph is silently treated as a full graph.
    Fault schedules are explicit transport inputs, never policy-visible labels.
    """

    def __init__(self, view, *, registry=None, registry_details=None, transport=None, faults=None, other_views=()):
        self._view = view
        self._views = {}
        for candidate in (view, *other_views):
            previous = self._views.get(candidate.graph_version)
            if previous is not None and self._graph_pin(previous) != self._graph_pin(candidate):
                raise TracePolicyError('one graph version names different source fixtures')
            self._views[candidate.graph_version] = candidate
        self._registry = registry
        self._details = deepcopy(registry_details or {})
        self._transport = deepcopy(transport or {})
        self._faults = deepcopy(faults or {})
        if set(self._transport) - OPERATIONS or set(self._faults) - OPERATIONS:
            raise TracePolicyError('transport or fault schedule names an unsupported operation')
        if any(not isinstance(schedule, (list, tuple)) or any(
                allowance is not False and allowance is not None
                and (type(allowance) is not int or allowance not in (0, 1)) for allowance in schedule)
               for schedule in self._faults.values()):
            raise TracePolicyError('fault allowance must be zero, one, null, or false for success')
        self._attempts = defaultdict(int)
        self._runtimes = {}
        self.public = PublicGraph.from_view(view)
        self.receipt = {'kind': 'explicit_source_fixture', 'graphs': [self._graph_pin(v) for v in self._views.values()],
                        'registry_sha256': fingerprint(None if registry is None else {
                            'release': registry.release, 'registry_id': registry.registry_id,
                            'symbols': dict(registry.symbols_by_id), 'details': self._details}),
                        'transport': deepcopy(self._transport), 'faults': deepcopy(self._faults)}

    @staticmethod
    def _graph_pin(view):
        return {'multiplex_id': view.multiplex_id, 'graph_version': view.graph_version,
                'manifest_sha256': view.manifest_sha256, 'source_pins': [list(p) for p in view.source_pins],
                'fixture_sha256': fingerprint([{'layer_id': layer, 'directed': view.layers[layer].directed,
                    'nodes': sorted(view.layers[layer].nodes),
                    'edges': [[*pair, weight] for pair, weight in sorted(view.layers[layer].edges.items())]}
                    for layer in view.layer_order])}

    def _runtime(self, view, operation):
        key = view.graph_version, operation
        if key not in self._runtimes:
            from .s2_neighbors import NeighborRuntime
            from .s2_neighbor_layers import NeighborLayersRuntime
            from .s2_gene_layers import GeneLayersRuntime
            from .s2_nodes_by_layer import NodesByLayerRuntime
            from .s2_degrees import DegreeRuntime
            from .s2_subgraphs import SubgraphRuntime
            from .s2_paths import PathRuntime
            from .s2_multiplex import MultiplexRuntime
            classes = {'get_neighbors': NeighborRuntime, 'get_neighbor_layers': NeighborLayersRuntime,
                       'get_gene_layers': GeneLayersRuntime, 'get_nodes_by_layer': NodesByLayerRuntime,
                       'get_degree': DegreeRuntime, 'induce_subgraph': SubgraphRuntime,
                       'shortest_path': PathRuntime, 'get_edge_layers': MultiplexRuntime}
            if operation not in classes:
                raise TracePolicyError(f'unsupported fixture operation: {operation}')
            options = self._transport.get(operation, {})
            self._runtimes[key] = classes[operation](view, **options)
        return self._runtimes[key]

    def _execute(self, operation, arguments, evidence_id, view):
        if operation.startswith('lookup_human_'):
            if self._registry is None:
                raise TracePolicyError('identity execution requires an explicit registry fixture')
            from .tools import WorldModelToolRuntime
            fields = {'lookup_human_gene_symbol': ('gene_symbol', WorldModelToolRuntime._lookup_symbol),
                      'lookup_human_ensembl_gene_id': ('gene_id', WorldModelToolRuntime._lookup_gene_id)}
            if operation not in fields:
                raise TracePolicyError('unsupported registry operation')
            field, execute = fields[operation]
            if set(arguments) != {field} or not isinstance(arguments[field], str) or not arguments[field].strip():
                raise TracePolicyError('registry execution needs its exact literal argument')
            # Unknown optional details remain null; caller can supply real fixture details.
            data = SimpleNamespace(_gene_ids_by_symbol=self._registry.gene_ids_by_symbol,
                _genes_by_id={gene: [symbol, *self._details.get(gene, [None, None])]
                              for gene, symbol in self._registry.symbols_by_id.items()})
            provenance = {'registry': [{'registry': 'ensembl', 'release': self._registry.release,
                                       'evidence_id': evidence_id}], 'graph': []}
            raw = execute(data, arguments[field].strip(), provenance)
            return {'status': raw['status'], 'result': {k: v for k, v in raw.items() if k not in ('status', 'provenance')},
                    'provenance': raw['provenance']}
        if operation == 'get_edge':
            return view.get_edge(**arguments, evidence_id=evidence_id)
        if operation == 'check_multiplex_membership':
            from .s2_6_corpus import _global_observation
            if set(arguments) != {'multiplex_id', 'gene_ids'} or arguments['multiplex_id'] != view.multiplex_id:
                raise TracePolicyError('global membership context requires an explicit current multiplex')
            record = _global_observation(view, arguments['gene_ids'], evidence_id)
            return {key: record[key] for key in ('status', 'result', 'provenance')}
        if operation == 'degree_distribution':
            from .s2_8_corpus import _histogram_observation
            from .s2_degrees import DegreeIndex, DEGREE_POLICY_ID, POPULATION_POLICY_ID
            if (set(arguments) != {'multiplex_id', 'layer_scope', 'direction', 'degree_policy_id', 'population_policy_id'}
                    or arguments['degree_policy_id'] != DEGREE_POLICY_ID or arguments['population_policy_id'] != POPULATION_POLICY_ID):
                raise TracePolicyError('distribution context requires the registered degree and population policies')
            # The unchanged builder validates a full degree selection before
            # constructing this query-independent distribution. Its gene does
            # not enter the histogram; select an actual fixture member.
            if not view.multiplex_nodes:
                raise TracePolicyError('this fixture histogram adapter requires a nonempty source inventory')
            selection = {key: arguments[key] for key in ('multiplex_id', 'layer_scope', 'direction')}
            selection.update(gene_id=min(view.multiplex_nodes), request_kind='degree_only', hub_policy=None)
            record = _histogram_observation(view, DegreeIndex(view), selection, evidence_id)
            return {key: record[key] for key in ('status', 'result', 'provenance')}
        runtime = self._runtime(view, operation)
        return getattr(runtime, operation)(**arguments, evidence_id=evidence_id)

    def execute(self, call, evidence_id):
        if not isinstance(call, dict) or set(call) != {'name', 'arguments'}:
            raise TracePolicyError('fixture execution requires an exact named call')
        operation, arguments = call['name'], deepcopy(call['arguments'])
        self._validate_invocation(operation, arguments, evidence_id)
        attempt = self._attempts[operation]
        self._attempts[operation] += 1
        failures = self._faults.get(operation, [])
        if attempt < len(failures) and failures[attempt] is not False:
            from .s2_corpus import _failure
            remaining = failures[attempt]
            if remaining is not None and (type(remaining) is not int or remaining not in (0, 1)):
                raise TracePolicyError('fault allowance must be zero, one, null, or false for success')
            return _failure(remaining)
        return self._execute(operation, arguments, evidence_id, self._view)

    @staticmethod
    def _validate_invocation(operation, arguments, evidence_id):
        if not isinstance(operation, str) or operation not in OPERATIONS:
            raise TracePolicyError('unsupported fixture operation')
        if not isinstance(arguments, dict):
            raise TracePolicyError('fixture arguments must be an object')
        if not isinstance(evidence_id, str) or not evidence_id.strip() or evidence_id != evidence_id.strip():
            raise TracePolicyError('fixture execution requires a nonempty trimmed evidence ID')
        # The same canonical representation as plans rejects nonfinite inputs.
        fingerprint(arguments)

    def observation(self, operation, arguments, evidence_id, *, graph_version=None):
        """Create honest supplied context without consuming live fault attempts."""
        self._validate_invocation(operation, arguments, evidence_id)
        version = self._view.graph_version if graph_version is None else graph_version
        if version not in self._views:
            raise TracePolicyError('supplied context graph lacks an explicit source fixture')
        return {'operation': operation, 'arguments': deepcopy(arguments),
                **self._execute(operation, deepcopy(arguments), evidence_id, self._views[version])}

    def verify_observation(self, observation):
        if (not isinstance(observation, dict) or not {'operation', 'arguments', 'status', 'provenance'} <= set(observation)
                or not isinstance(observation['provenance'], dict)
                or set(observation['provenance']) != {'registry', 'graph'}):
            raise TracePolicyError('fixture context requires an attributed operation and literal arguments')
        self._validate_invocation(observation['operation'], observation['arguments'], 'ev_trace_verification')
        if observation['status'] == 'error':
            from .s2_corpus import _failure
            response = {key: value for key, value in observation.items() if key not in ('operation', 'arguments')}
            if response not in tuple(_failure(value) for value in (None, 0, 1)):
                raise TracePolicyError('supplied transport failure is not a supported backend response')
            # Replay the attempted invocation to reject unsupported operations or
            # argument signatures, without consuming the live fault schedule.
            self._execute(observation['operation'], deepcopy(observation['arguments']),
                          'ev_trace_verification', self._view)
            return
        provenance = observation['provenance']
        records = provenance['graph'] or provenance['registry']
        if not records:
            expected = {'operation': observation['operation'], 'arguments': observation['arguments'],
                        **self._execute(observation['operation'], deepcopy(observation['arguments']),
                                        'ev_trace_verification', self._view)}
            if expected != observation:
                raise TracePolicyError('unattributed supplied response differs from fixture execution')
            return
        if len(records) != 1:
            raise TracePolicyError('fixture context must contain one atomic source attribution')
        version = records[0].get('graph_version', self._view.graph_version)
        expected = self.observation(observation['operation'], observation['arguments'], records[0]['evidence_id'],
                                    graph_version=version)
        if expected != observation:
            raise TracePolicyError('supplied observation differs from fixture tool execution')

    def fresh(self):
        return FixtureExecutor(self._view, registry=self._registry, registry_details=self._details,
                               transport=self._transport, faults=self._faults,
                               other_views=[v for version, v in self._views.items() if version != self._view.graph_version])
