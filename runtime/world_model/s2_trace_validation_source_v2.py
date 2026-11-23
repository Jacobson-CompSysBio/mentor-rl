"""Replay original tools on explicit sources without the trace producer."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from types import SimpleNamespace

from .s2_trace_validation_common_v2 import (
    TraceValidationError, digest, require, same, evidence_ids, failure_allowance, failure_response,
)


@dataclass(frozen=True)
class ValidationSource:
    view: object
    registry: object = None
    registry_details: dict = field(default_factory=dict)
    transport: dict = field(default_factory=dict)
    faults: dict = field(default_factory=dict)
    other_views: tuple = ()

    @classmethod
    def from_fixture(cls, fixture):
        """Accept a source holder; never call its producer execution methods."""
        require(fixture is not None, 'SOURCE_REQUIRED', 'an explicit training source fixture is required')
        if isinstance(fixture, cls):
            return fixture
        return cls(fixture._view, fixture._registry, deepcopy(fixture._details),
                   deepcopy(fixture._transport), deepcopy(fixture._faults),
                   tuple(view for key, view in fixture._views.items() if key != fixture._view.graph_version))


class SourceReplay:
    def __init__(self, source):
        self.source = ValidationSource.from_fixture(source)
        self.views, self.runtimes, self.attempts = {}, {}, defaultdict(int)
        for view in (self.source.view, *self.source.other_views):
            if view.graph_version in self.views:
                require(same(self.graph_pin(view), self.graph_pin(self.views[view.graph_version])),
                        'SOURCE_VERSION', 'one version identifies conflicting source graphs')
            self.views[view.graph_version] = view
        self.public = {'multiplex_id': self.source.view.multiplex_id,
                       'graph_version': self.source.view.graph_version,
                       'layers': [{'layer_id': name, 'directed': self.source.view.layers[name].directed}
                                  for name in self.source.view.layer_order]}
        registry = self.source.registry
        self.receipt = {'kind': 'explicit_source_fixture',
                        'graphs': [self.graph_pin(view) for view in self.views.values()],
                        'registry_sha256': digest(None if registry is None else {
                            'release': registry.release, 'registry_id': registry.registry_id,
                            'symbols': dict(registry.symbols_by_id), 'details': self.source.registry_details}),
                        'transport': deepcopy(self.source.transport), 'faults': deepcopy(self.source.faults)}

    @staticmethod
    def graph_pin(view):
        layers = [{'layer_id': key, 'directed': view.layers[key].directed,
                   'nodes': sorted(view.layers[key].nodes),
                   'edges': [[*pair, weight] for pair, weight in sorted(view.layers[key].edges.items())]}
                  for key in view.layer_order]
        return {'multiplex_id': view.multiplex_id, 'graph_version': view.graph_version,
                'manifest_sha256': view.manifest_sha256, 'source_pins': [list(pin) for pin in view.source_pins],
                'fixture_sha256': digest(layers)}

    def invoke(self, call, evidence_id, *, view=None):
        """The trusted original tool implementation is the source oracle."""
        require(isinstance(call, dict) and set(call) == {'name', 'arguments'},
                'SOURCE_CALL', 'source replay needs one exact named call')
        view = self.source.view if view is None else view
        operation, arguments = call['name'], deepcopy(call['arguments'])
        require(isinstance(arguments, dict), 'SOURCE_CALL', 'tool arguments must be an object')
        if operation in ('lookup_human_gene_symbol', 'lookup_human_ensembl_gene_id'):
            from .tools import WorldModelToolRuntime
            registry = self.source.registry
            require(registry is not None, 'SOURCE_REGISTRY', 'a lookup requires the original registry fixture')
            field, method = (('gene_symbol', WorldModelToolRuntime._lookup_symbol)
                             if operation.endswith('symbol') else ('gene_id', WorldModelToolRuntime._lookup_gene_id))
            require(set(arguments) == {field} and isinstance(arguments[field], str) and arguments[field].strip(),
                    'SOURCE_LOOKUP', 'lookup arguments differ from the registry interface')
            data = SimpleNamespace(_gene_ids_by_symbol=registry.gene_ids_by_symbol,
                _genes_by_id={gene: [symbol, *self.source.registry_details.get(gene, [None, None])]
                              for gene, symbol in registry.symbols_by_id.items()})
            provenance = {'registry': [{'registry': 'ensembl', 'release': registry.release,
                                       'evidence_id': evidence_id}], 'graph': []}
            result = method(data, arguments[field].strip(), provenance)
            return {'status': result['status'], 'provenance': result['provenance'],
                    'result': {key: value for key, value in result.items() if key not in ('status', 'provenance')}}
        if operation == 'get_edge':
            return view.get_edge(**arguments, evidence_id=evidence_id)
        if operation == 'check_multiplex_membership':
            require(set(arguments) == {'multiplex_id', 'gene_ids'} and arguments['multiplex_id'] == view.multiplex_id,
                    'SOURCE_MEMBERSHIP', 'membership acquisition names a different scope')
            genes = arguments['gene_ids']
            return {'status': 'resolved', 'result': {'multiplex_id': view.multiplex_id,
                    'present_gene_ids': sorted(gene for gene in genes if gene in view.multiplex_nodes),
                    'absent_gene_ids': sorted(gene for gene in genes if gene not in view.multiplex_nodes)},
                    'provenance': {'registry': [], 'graph': [{'multiplex_id': view.multiplex_id,
                        'graph_version': view.graph_version,
                        'layer_scope': {'kind': 'all', 'layer_ids': [], 'layer_family': None}, 'evidence_id': evidence_id}]}}
        if operation == 'degree_distribution':
            from .s2_degrees import DegreeRuntime, DegreeIndex, DEGREE_POLICY_ID, POPULATION_POLICY_ID
            require(set(arguments) == {'multiplex_id', 'layer_scope', 'direction', 'degree_policy_id', 'population_policy_id'}
                    and arguments['multiplex_id'] == view.multiplex_id
                    and arguments['degree_policy_id'] == DEGREE_POLICY_ID
                    and arguments['population_policy_id'] == POPULATION_POLICY_ID,
                    'SOURCE_DISTRIBUTION', 'unsupported distribution acquisition')
            runtime, index = DegreeRuntime(view), DegreeIndex(view)
            layers = runtime.resolve_scope(arguments['layer_scope'], arguments['direction'])
            scope = runtime.multiplex._scope(arguments['layer_scope'], layers)
            return {'status': 'resolved', 'result': {**arguments, 'layer_scope': scope,
                    'resolved_layer_ids': list(layers), 'population_count': len(index.population(layers)),
                    'degree_histogram': index.histogram(layers, arguments['direction']), 'complete': True},
                    'provenance': {'registry': [], 'graph': [{'multiplex_id': view.multiplex_id,
                        'graph_version': view.graph_version, 'layer_scope': scope, 'evidence_id': evidence_id}]}}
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
        require(operation in classes, 'SOURCE_TOOL', f'unsupported tool {operation}')
        key = view.graph_version, operation
        if key not in self.runtimes:
            self.runtimes[key] = classes[operation](view, **self.source.transport.get(operation, {}))
        return getattr(self.runtimes[key], operation)(**arguments, evidence_id=evidence_id)

    def supplied(self, observation):
        call = {'name': observation['operation'], 'arguments': observation['arguments']}
        if observation['status'] == 'error':
            failure_allowance({key: value for key, value in observation.items() if key not in ('operation', 'arguments')})
            self.invoke(call, 'ev_validation_failure')
            return
        attribution = observation['provenance']['graph'] or observation['provenance']['registry']
        require(len(attribution) <= 1, 'SOURCE_ATTRIBUTION', 'an atomic source response has conflicting attributions')
        version = attribution[0].get('graph_version', self.source.view.graph_version) if attribution else self.source.view.graph_version
        require(version in self.views, 'SOURCE_VERSION', 'observation refers to an unavailable source version')
        identity = attribution[0]['evidence_id'] if attribution else 'ev_validation_unattributed'
        expected = {'operation': call['name'], 'arguments': call['arguments'],
                    **self.invoke(call, identity, view=self.views[version])}
        require(same(expected, observation), 'SOURCE_OBSERVATION', 'supplied evidence differs from original source execution')

    def event(self, event):
        name = event['call']['name']
        count = self.attempts[name]
        self.attempts[name] += 1
        schedule = self.source.faults.get(name, ())
        ids = evidence_ids(event['response'])
        if count < len(schedule) and schedule[count] is not False:
            require(same(event['response'], failure_response(schedule[count])),
                    'SOURCE_FAILURE', 'tool failure differs from the explicit transport schedule')
        else:
            identity = ids[0] if ids else 'ev_validation_unattributed'
            expected = self.invoke(event['call'], identity)
            require(same(expected, event['response']), 'SOURCE_RESPONSE', 'tool response differs from original source execution')
