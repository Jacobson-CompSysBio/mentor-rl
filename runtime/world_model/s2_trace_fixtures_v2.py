"""Small complete training-only source fixtures for the shared trace compiler.

These are adapter/branch examples, not revised corpus candidates or biological
observations. Every displayed graph fact is computed by the original tools.
"""

from copy import deepcopy

from .s2_case_specs_v2 import fingerprint
from .s2_trace_plan_v2 import TraceTask
from .s2_trace_tools_v2 import FixtureExecutor


PPI = 'HumanNetV3:string_ppi'
COEX = 'HumanNetV3:coexpression'
TF = 'TFs:brain'
BULK = 'bulkPEN:brain:amygdala'
SINGLE = 'scPEN:brain:extended-amygdala:astrocyte'
SEED = 20261028


def source_fixture():
    from .s2_sources import GraphView, LayerGraph
    from .s2_2_identity import RegistryContext
    from .s2_3_corpus import gene_group
    genes = [f'ENSG{number:011d}' for number in range(1, 100)
             if gene_group(f'ENSG{number:011d}', SEED)[1] == 'train'][:9]
    a, b, c, d, isolated, outside, missing, ambiguous1, ambiguous2 = genes
    definitions = [(PPI, False, [(a, a), (a, b), (a, c), (b, c), (c, d)], [a, b, c, d, isolated]),
                   (COEX, False, [(a, d), (b, d)], [a, b, d, outside]),
                   (TF, True, [(a, b), (b, a), (b, c), (c, d)], [a, b, c, d, isolated]),
                   (BULK, False, [(a, b)], [a, b]),
                   (SINGLE, False, [(c, d)], [c, d])]
    layers = {layer: LayerGraph(layer, directed,
              {pair if directed else tuple(sorted(pair)): (len(pairs) - index) / 10 for index, pair in enumerate(pairs)},
              frozenset(nodes)) for layer, directed, pairs, nodes in definitions}
    version = fingerprint([{'layer_id': layer, 'directed': record.directed,
                           'edges': [[*pair, weight] for pair, weight in sorted(record.edges.items())],
                           'nodes': sorted(record.nodes)} for layer, record in layers.items()])
    view = GraphView('s2_trace_training_fixture_v2', version, layers)
    symbols = {gene: 'FIXTURE_' + str(index) for index, gene in enumerate(genes)}
    symbols[ambiguous1] = symbols[ambiguous2] = 'FIXTURE_AMBIGUOUS'
    registry = RegistryContext('110', 'ensembl_homo_sapiens_110_trace_fixture_v2', symbols)
    return view, registry, genes


def scope(*layers):
    return {'kind': 'layers' if layers else 'all', 'layer_ids': list(layers), 'layer_family': None}


def fixture_scenarios(bundle):
    view, registry, genes = source_fixture()
    a, b, c, d, isolated, outside, missing, *_ = genes
    mux = view.multiplex_id
    pair = {'multiplex_id': mux, 'layer_id': PPI, 'gene_ids': [a, b]}
    native = {'multiplex_id': mux, 'layer_id': PPI, 'gene_id': a,
              'direction': 'undirected', 'mode': 'complete', 'top_k': None, 'cursor': None}
    requests = {
        1: pair,
        2: {'multiplex_id': mux, 'gene_ids': [a, b], 'layer_scope': scope(), 'edge_query': 'any_direction',
            'mode': 'complete', 'top_k': None},
        3: native,
        4: {'multiplex_id': mux, 'gene_id': a, 'layer_scope': scope(PPI, TF), 'direction': 'incident',
            'mode': 'complete', 'top_k': None, 'cursor': None},
        5: {'multiplex_id': mux, 'gene_id': a, 'layer_scope': scope(), 'mode': 'complete', 'top_k': None, 'cursor': None},
        6: {'multiplex_id': mux, 'layer_id': PPI, 'gene_ids': [a, b, missing]},
        7: {'multiplex_id': mux, 'layer_id': PPI, 'queries': [
            {'gene_id': a, 'direction': 'undirected'}, {'gene_id': b, 'direction': 'undirected'}]},
        8: {'multiplex_id': mux, 'gene_id': a, 'layer_scope': scope(PPI), 'direction': 'undirected',
            'request_kind': 'degree_and_hub', 'hub_policy': {'policy_id': 'degree_midrank_v1', 'threshold_percentile': 95}},
        9: {'multiplex_id': mux, 'layer_id': PPI, 'gene_ids': [a, b, c], 'mode': 'complete', 'top_k': None, 'cursor': None},
        10: {'multiplex_id': mux, 'layer_id': PPI, 'gene_ids': [a, b, c], 'connectivity_kind': 'undirected'},
        11: {'multiplex_id': mux, 'layer_id': PPI, 'gene_ids': [a, d], 'direction': 'undirected'},
        12: {'multiplex_id': mux, 'layer_id': PPI, 'genes': [a]},
        13: {'multiplex_id': mux, 'layer_id': PPI, 'genes': [a, b], 'direction': None},
    }

    def scenario(name, number, *, request=None, options=None, framing='direct', transport=None,
                 faults=None, supplied=None, selectors=None, expected_status='resolved', expected_decision=None):
        request = deepcopy(requests[number] if request is None else request)
        choices = [case for case in bundle['cases'] if case['family'] == f'S2.{number}']
        decision = expected_decision or ('continue' if framing == 'step' else 'stop')
        choices = [case for case in choices if case['completion']['decision'] == decision and case['completion']['status'] == expected_status]
        inferred = {key: request[key] for key in ('mode', 'direction', 'request_kind', 'edge_query') if key in request}
        if number in (11, 12, 13):
            inferred['question_kind'] = (options or {}).get('question_kind', {11: 'path', 12: 'membership_card', 13: 'edge_card'}[number])
        inferred.update(selectors or {})
        for key, value in inferred.items():
            selected = [case for case in choices if value in case['request']['selector_values'].get(key, [])]
            if selected:
                choices = selected
        task = TraceTask(choices[0]['case_id'], request, options or {}, framing,
                         'fixture evidence comparison' if framing == 'step' else None)
        executor = FixtureExecutor(view, registry=registry, transport=transport, faults=faults)
        return {'name': name, 'task': task, 'executor': executor,
                'observations': [] if supplied is None else supplied(executor)}

    for number in range(1, 14):
        options = {'batch_limit': 1} if number == 6 else {}
        transport = {'get_neighbors': {'page_size': 2, 'disclose_total': False}} if number in (3, 7) else {}
        yield scenario(f'family_{number}_acquire', number, options=options, transport=transport)
    yield scenario('reuse_supplied_edge', 1, supplied=lambda backend: [backend.observation('get_edge', pair, 'ev_fixture_saved_edge')])
    yield scenario('resume_supplied_prefix', 3,
                   transport={'get_neighbors': {'page_size': 2, 'disclose_total': False}},
                   supplied=lambda backend: [backend.observation('get_neighbors', native, 'ev_fixture_saved_prefix')])
    yield scenario('workflow_continue', 8, framing='step')
    yield scenario('recovered_retry', 3, faults={'get_neighbors': [1, False]})
    yield scenario('terminal_failure', 3, faults={'get_neighbors': [None]}, expected_status='error', expected_decision='defer')
    yield scenario('exhausted_retry', 3, faults={'get_neighbors': [1, 0]}, expected_status='error', expected_decision='defer')
    from .s2_corpus import _failure

    def supplied_failure(allowance):
        return {'operation': 'get_neighbors', 'arguments': deepcopy(native), **_failure(allowance)}

    yield scenario('supplied_retry', 3, supplied=lambda backend: [supplied_failure(1)])
    yield scenario('supplied_terminal_failure', 3, supplied=lambda backend: [supplied_failure(None)],
                   expected_status='error', expected_decision='defer')
    yield scenario('supplied_exhausted_failure', 3, supplied=lambda backend: [supplied_failure(0)],
                   expected_status='error', expected_decision='defer')
    yield scenario('unrelated_supplied_failure', 1, supplied=lambda backend: [supplied_failure(None),
                   backend.observation('get_edge', pair, 'ev_fixture_complete_edge')])
    yield scenario('bounded_selection', 3, request={**native, 'mode': 'top_k', 'top_k': 1}, selectors={'mode': 'top_k'})
    for number in (2, 4, 5):
        yield scenario(f'family_{number}_bounded', number,
                       request={**requests[number], 'mode': 'top_k', 'top_k': 1}, selectors={'mode': 'top_k'})
    yield scenario('empty_neighbors', 3, request={**native, 'gene_id': isolated})
    yield scenario('missing_membership', 8, request={**requests[8], 'gene_id': missing}, expected_status='not_found', expected_decision='defer')
    yield scenario('symbol_lookup', 12, request={**requests[12], 'genes': [registry.symbols_by_id[a]]})
    yield scenario('symbol_context', 8, request={**requests[8], 'gene_id': registry.symbols_by_id[a]},
                   supplied=lambda backend: [backend.observation('lookup_human_gene_symbol',
                       {'gene_symbol': registry.symbols_by_id[a]}, 'ev_fixture_registry')])
    yield scenario('symbol_acquisition', 1, request={**pair, 'gene_ids': [registry.symbols_by_id[a], b]})
    yield scenario('ambiguous_identity', 12, request={**requests[12], 'genes': ['FIXTURE_AMBIGUOUS']},
                   expected_status='ambiguous', expected_decision='defer')
    yield scenario('unknown_identity', 12, request={**requests[12], 'genes': ['FIXTURE_UNKNOWN']},
                   expected_status='not_found', expected_decision='defer')
    yield scenario('invalid_literal_scope', 8, request={**requests[8], 'layer_scope': None},
                   expected_status='invalid_input', expected_decision='defer')
    yield scenario('directionality', 1, request={**pair, 'layer_id': TF}, options={'query_kind': 'directionality'}, selectors={'query_kind': 'directionality'})
    yield scenario('existence_witness', 1, request={**pair, 'layer_id': TF}, options={'query_kind': 'any_direction'}, selectors={'query_kind': 'any_direction'})
    yield scenario('family_card', 13, request={}, options={'question_kind': 'family_card', 'layer_family': 'bulk_pen'})
    yield scenario('ranking_rule_required', 4, request={**requests[4], 'mode': 'top_k', 'top_k': 2},
                   options={'ranking': 'strongest_unspecified'}, expected_status='ambiguous', expected_decision='defer')
    count_request = {**requests[8], 'request_kind': 'degree_only', 'hub_policy': None}
    yield scenario('native_degree_derivation', 8, request=count_request,
                   supplied=lambda backend: [backend.observation('get_neighbors', native, 'ev_fixture_native')])
    from .s2_degrees import DEGREE_POLICY_ID, POPULATION_POLICY_ID
    histogram = {'multiplex_id': mux, 'layer_scope': scope(PPI), 'direction': 'undirected',
                 'degree_policy_id': DEGREE_POLICY_ID, 'population_policy_id': POPULATION_POLICY_ID}
    yield scenario('histogram_rank_derivation', 8, supplied=lambda backend: [
        backend.observation('get_degree', count_request, 'ev_fixture_degree'),
        backend.observation('degree_distribution', histogram, 'ev_fixture_distribution')])
    # Exercise exactly the conventions frozen in Step 2, using source fixtures.
    for case_id in ('S2.1.37', 'S2.2.6', 'S2.2.16', 'S2.13.19', 'S2.13.20'):
        spec = next(case for case in bundle['cases'] if case['case_id'] == case_id)
        framing = 'step' if spec['completion']['decision'] == 'continue' else 'direct'
        number = int(spec['family'].split('.')[1])
        options, supplied = {}, []
        faults = {'get_edge_layers': [1, False]} if case_id == 'S2.2.16' else None
        executor = FixtureExecutor(view, registry=registry, faults=faults)
        if number == 1:
            request = {**pair, 'gene_ids': [b, a]}
            options = {'query_kind': 'directionality'}
        elif number == 2:
            request = {**requests[2], 'gene_ids': [b, a]}
            partial = {**request, 'layer_scope': scope(PPI)}
            supplied = [executor.observation('get_edge_layers', partial, 'ev_fixture_partial_scope')]
        else:
            primary, other = (SINGLE, BULK) if case_id == 'S2.13.19' else (BULK, SINGLE)
            first = {**pair, 'gene_ids': [b, a], 'layer_id': other}
            second = {**pair, 'gene_ids': [b, a], 'layer_id': primary}
            request = {'multiplex_id': mux, 'layer_id': primary, 'genes': [b, a], 'direction': None}
            options = {'question_kind': 'edge_support', 'claim': 'context_predictive_expression',
                       'subjects': [first, second]}
            supplied = [executor.observation('get_edge', first, 'ev_fixture_other_pen')]
        task = TraceTask(case_id, request, options, framing, 'fixture evidence comparison' if framing == 'step' else None)
        yield {'name': 'convention_' + case_id, 'task': task, 'executor': executor, 'observations': supplied}
