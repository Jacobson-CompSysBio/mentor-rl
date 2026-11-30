"""Independent operand, arithmetic, and proof-coverage checks for S2 plans.

This checker consumes an already independently checked prefix result. It does
not call the trace producer, its reference-policy adapter, or its arithmetic
dispatcher. A policy-execution node is an attribution binding, never sufficient
evidence for a derived count, rank, set operation, or component partition.
"""

from copy import deepcopy
from fractions import Fraction
import hashlib
import json
import math
import re


POPULATION_POLICY = 'selected_layer_node_union_v1'
_GENE = re.compile(r'ENSG[0-9]{11}\Z')


def _require(condition, code, message):
    if not condition:
        raise ValueError(f'VALUE_{code}: {message}')


def _encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False,
                       separators=(',', ':'), allow_nan=False) + '\n').encode()


def _same(left, right):
    return _encoded(left) == _encoded(right)


def _digest(value):
    return hashlib.sha256(_encoded(value)).hexdigest()


def _pointer(value, path):
    _require(isinstance(path, str) and (not path or path.startswith('/')),
             'POINTER', 'operand pointer must be an absolute JSON pointer')
    try:
        for token in path.split('/')[1:] if path else ():
            _require(re.search(r'~(?![01])', token) is None, 'POINTER', 'invalid JSON pointer escape')
            token = token.replace('~1', '/').replace('~0', '~')
            if isinstance(value, list):
                _require(re.fullmatch(r'0|[1-9][0-9]*', token) is not None,
                         'POINTER', 'list pointer index is not canonical')
                value = value[int(token)]
            else:
                value = value[token]
        return value
    except (IndexError, KeyError, TypeError) as error:
        raise ValueError('VALUE_POINTER: operand pointer does not resolve') from error


def _current(observation, public):
    graph = observation.get('provenance', {}).get('graph', [])
    return (observation.get('status') != 'error' and bool(graph)
            and all(item.get('graph_version') == public['graph_version']
                    and item.get('multiplex_id') == public['multiplex_id'] for item in graph))


def _rank(value):
    _require(isinstance(value, dict) and set(value) == {
        'population_policy_id', 'lower_degree_count', 'equal_degree_count', 'population_count'},
        'RANK', 'rank support must retain the exact policy and three counts')
    _require(value['population_policy_id'] == POPULATION_POLICY, 'RANK', 'unsupported population policy')
    low, equal, size = (value[key] for key in ('lower_degree_count', 'equal_degree_count', 'population_count'))
    _require(all(type(item) is int for item in (low, equal, size))
             and low >= 0 and equal >= 1 and size >= low + equal,
             'RANK', 'rank support must describe an included population member')
    return Fraction(50) if size == 1 else Fraction(100 * (2 * low + equal - 1), 2 * (size - 1))


def _percentile(value):
    exact = _rank(value)
    rounded, remainder = divmod(exact.numerator * 1_000_000, exact.denominator)
    if remainder * 2 >= exact.denominator:
        rounded += 1
    return float(Fraction(rounded, 1_000_000))


def _page_chain(observations, public):
    """Follow opaque cursor links independently; return rows and coverage."""
    _require(bool(observations), 'PAGES', 'a page chain needs visible observations')
    first = observations[0]['arguments']
    signature = {key: value for key, value in first.items() if key != 'cursor'}
    by_cursor = {}
    for observation in observations:
        _require(observation.get('operation') == 'get_neighbors' and _current(observation, public),
                 'PAGES', 'native page inputs must be successful current graph observations')
        args = observation['arguments']
        _require(_same({key: value for key, value in args.items() if key != 'cursor'}, signature),
                 'PAGES', 'pages change the native query, mode, or scope')
        cursor = args.get('cursor')
        _require(cursor is None or isinstance(cursor, str) and bool(cursor), 'PAGES', 'invalid input cursor')
        _require(cursor not in by_cursor or _same(by_cursor[cursor]['result'], observation['result']),
                 'PAGES', 'one input cursor has contradictory page contents')
        by_cursor[cursor] = observation
    _require(None in by_cursor, 'PAGES', 'a complete-prefix derivation lacks its initial null-cursor page')
    visited, ordered, known_weights, known_total = set(), [], {}, None
    cursor, full = None, False
    while cursor in by_cursor:
        _require(cursor not in visited, 'PAGES', 'page cursor links form a cycle')
        visited.add(cursor)
        observation = by_cursor[cursor]
        result = observation['result']
        collection, rows = result.get('collection'), result.get('neighbors')
        _require(isinstance(collection, dict) and isinstance(rows, list), 'PAGES', 'native page lacks rows or collection')
        _require(collection.get('mode') == signature['mode'] and type(collection.get('returned_count')) is int
                 and collection['returned_count'] == len(rows) and type(collection.get('complete')) is bool,
                 'PAGES', 'page returned count, mode, or completeness is inconsistent')
        total = collection.get('total_count')
        _require(total is None or type(total) is int and total >= 0, 'PAGES', 'page total is invalid')
        if total is not None:
            _require(known_total is None or known_total == total, 'PAGES', 'page totals disagree')
            known_total = total
            _require(collection['complete'] == (len(rows) == total), 'PAGES', 'whole-set flag contradicts measured total')
        page_ids = set()
        for row in rows:
            gene, weight = row.get('gene_id'), row.get('weight')
            _require(isinstance(gene, str) and _GENE.fullmatch(gene) is not None and gene not in page_ids
                     and type(weight) in (int, float) and math.isfinite(weight), 'PAGES', 'invalid native neighbor member')
            page_ids.add(gene)
            if gene in known_weights:
                _require(known_weights[gene] == weight, 'PAGES', 'one member has conflicting page weights')
                continue
            _require(not ordered or (-weight, gene) >= (-ordered[-1]['weight'], ordered[-1]['gene_id']),
                     'PAGES', 'pages violate global native weight/identifier order')
            ordered.append(deepcopy(row))
            known_weights[gene] = weight
        _require(rows == sorted(rows, key=lambda row: (-row['weight'], row['gene_id'])),
                 'PAGES', 'members inside a page are not in native order')
        _require(known_total is None or len(ordered) <= known_total, 'PAGES', 'visible members exceed measured total')
        following = collection.get('next_cursor')
        _require(following is None or isinstance(following, str) and bool(following), 'PAGES', 'invalid next cursor')
        if collection['complete']:
            _require(following is None and len(ordered) == len(rows), 'PAGES', 'whole-set page conflicts with other pages')
            full = True
            known_total = len(rows)
        cursor = following
        if cursor is None:
            break
    _require(len(visited) == len(by_cursor), 'PAGES', 'page inputs are disconnected from the initial prefix')
    mode, limit = signature['mode'], signature['top_k']
    if mode == 'top_k':
        _require(type(limit) is int and limit > 0 and len(ordered) <= limit, 'PAGES', 'bounded traversal exceeds its limit')
    if cursor is None and (mode == 'complete' or len(ordered) < limit):
        _require(known_total is None or known_total == len(ordered), 'PAGES', 'exhausted pages contradict measured total')
        full = True
    return ordered, {'native_sets': [{'arguments': deepcopy(first), 'full': full}]}


def _component_edges(public, members, observations, layer):
    layers = {item['layer_id']: item['directed'] for item in public['layers']}
    _require(layer in layers, 'COMPONENTS', 'component derivation names an unknown layer')
    selected, edges = set(members), set()

    def include(pair):
        _require(isinstance(pair, (list, tuple)) and len(pair) == 2, 'COMPONENTS', 'edge needs two endpoints')
        if set(pair) <= selected:
            edges.add(tuple(pair) if layers[layer] else tuple(sorted(pair)))

    for observation in observations:
        if not _current(observation, public):
            continue
        args, result = observation['arguments'], observation.get('result')
        if not isinstance(result, dict) or args.get('layer_id') != layer:
            continue
        operation = observation['operation']
        if operation == 'get_edge' and result.get('edge_exists') is True:
            include(result['gene_ids'])
        elif operation == 'induce_subgraph':
            for edge in result.get('edges', []):
                include(edge['gene_ids'])
        elif operation == 'get_neighbors':
            for row in result.get('neighbors', []):
                include([row['gene_id'], args['gene_id']] if args['direction'] == 'in'
                        else [args['gene_id'], row['gene_id']])
    return [list(pair) for pair in sorted(edges)]


def _partition(members, edges, kind):
    _require(kind in ('undirected', 'weak', 'strong'), 'COMPONENTS', 'unsupported connectivity interpretation')
    _require(isinstance(members, list) and members == sorted(set(members)),
             'COMPONENTS', 'partition members must be canonical and distinct')
    nodes = set(members)
    out, incoming = {node: set() for node in nodes}, {node: set() for node in nodes}
    for pair in edges:
        _require(isinstance(pair, list) and len(pair) == 2 and set(pair) <= nodes,
                 'COMPONENTS', 'partition edge is outside the selected membership')
        left, right = pair
        out[left].add(right)
        incoming[right].add(left)
        if kind != 'strong':
            out[right].add(left)
            incoming[left].add(right)

    def reachable(seed, adjacency):
        seen, pending = set(), [seed]
        while pending:
            node = pending.pop()
            if node not in seen:
                seen.add(node)
                pending.extend(adjacency[node] - seen)
        return seen

    remaining, result = set(nodes), []
    while remaining:
        seed = min(remaining)
        group = reachable(seed, out)
        if kind == 'strong':
            group &= reachable(seed, incoming)
        result.append(sorted(group))
        remaining -= group
    return sorted(result, key=lambda group: group[0])


def _direction(public, layers, direction):
    directed = {item['layer_id']: item['directed'] for item in public['layers']}
    return 'undirected' if direction == 'incident' and all(not directed[layer] for layer in layers) else direction


def _native_requirements(public, layers, direction):
    directed = {item['layer_id']: item['directed'] for item in public['layers']}
    return {(layer, native) for layer in layers for native in
            (('in', 'out') if directed[layer] else ('undirected',))
            if direction == 'incident' or native == direction}


def _direct_measurement(task, public, records, turn, path):
    """Accept a measured scalar explicitly shown in its source inventory."""
    expected_operation = {'S2.2': 'get_edge_layers', 'S2.3': 'get_neighbors',
                          'S2.4': 'get_neighbor_layers', 'S2.5': 'get_gene_layers',
                          'S2.6': 'get_nodes_by_layer', 'S2.8': 'get_degree',
                          'S2.9': 'induce_subgraph'}.get(task['family'])
    result = turn['result']
    for identity in turn['used_record_ids']:
        observation = records.get(identity)
        if observation is None or observation['operation'] != expected_operation or not _current(observation, public):
            continue
        source, args = observation.get('result'), observation['arguments']
        if not isinstance(source, dict):
            continue
        inventory = next((item for item in turn['evidence_inventory'] if item['record_id'] == identity), None)
        if inventory is None or not _same(inventory.get('visible_result'), source):
            continue
        keys = ('multiplex_id', 'gene_id', 'query_gene_id', 'gene_ids', 'layer_id', 'direction', 'layer_scope')
        if any(key in result and (key not in source or not _same(result[key], source[key])) for key in keys):
            continue
        if any(key in args and key in task['request'] and not _same(args[key], task['request'][key])
               for key in ('mode', 'top_k', 'gene_ids')):
            continue
        try:
            value = _pointer(source, path)
        except ValueError:
            continue
        if type(value) in (int, float) and _same(value, _pointer(result, path)):
            return True
    return False


def validate_values(task, public_graph_dict, visible_records, turn):
    """Validate explicit arithmetic after the caller checks prefix semantics.

    ``visible_records`` must contain only records available at this turn. The
    surrounding validator owns source replay, schema, task semantics, and time
    ordering; this function checks every arithmetic operand and result binding.
    """
    public, result = public_graph_dict, turn['result']
    records = {record['record_id']: record['observation'] for record in visible_records}
    sources = {'task': task, 'public_graph': public, **records}
    metadata = {identity: {'observation': observation} for identity, observation in records.items()}
    nodes, bound, root_nodes = {}, {}, []
    for node in turn['derivations']:
        identity, operation = node['derivation_id'], node['operation']
        _require(identity not in sources and identity == _digest({key: value for key, value in node.items()
                                                                 if key != 'derivation_id'}),
                 'IDENTITY', 'derivation identity is duplicated or does not match its content')
        inputs, input_metadata = [], []
        for operand in node['inputs']:
            source = operand['source']
            _require(source in sources, 'OPERAND', 'operand cites nonexistent, future, or later-derived data')
            resolved = _pointer(sources[source], operand['pointer'])
            _require(_same(resolved, operand['value']), 'OPERAND', 'operand value differs from its visible source')
            inputs.append(resolved)
            input_metadata.append(metadata.get(source, {}))
        parameters, extra = node['parameters'], {}
        allowed_parameters = {'supporting_layer_ids': {'all_checked'},
                              'visible_component_edges': {'layer_id'}, 'component_partition': {'kind'}}.get(operation, set())
        _require(set(parameters) <= allowed_parameters, 'PARAMETERS', 'derivation contains undeclared factual parameters')
        if 'all_checked' in parameters:
            _require(type(parameters['all_checked']) is bool, 'PARAMETERS', 'all-checked selector must be boolean')
        if operation == 'reference_policy_execution':
            _require(result is not None and node['output_path'] == '' and len(inputs) >= 2
                     and node['inputs'][0]['source'] == 'task' and node['inputs'][0]['pointer'] == ''
                     and node['inputs'][1]['source'] == 'public_graph' and node['inputs'][1]['pointer'] == ''
                     and _same(inputs[0], task) and _same(inputs[1], public),
                     'BINDING', 'policy result binding lacks the literal task or public metadata')
            expected_records = [record['record_id'] for record in visible_records if record['observation']['status'] != 'error']
            _require([operand['source'] for operand in node['inputs'][2:]] == expected_records
                     and all(operand['pointer'] == '' for operand in node['inputs'][2:]),
                     'BINDING', 'policy binding does not retain the exact successful visible prefix')
            output = result
            root_nodes.append(identity)
        elif operation == 'measured_value':
            _require(len(inputs) == 1 and node['inputs'][0]['source'] in records
                     and node['inputs'][0]['pointer'].startswith('/result/'),
                     'MEASUREMENT', 'measured scalar must cite an actual observation result field')
            observation = records[node['inputs'][0]['source']]
            _require(_current(observation, public), 'MEASUREMENT', 'measurement lacks successful current graph attribution')
            source_result = observation['result']
            for key in ('multiplex_id', 'gene_id', 'query_gene_id'):
                _require(key not in source_result or key not in result or source_result[key] == result[key],
                         'MEASUREMENT', 'measured scalar belongs to another query identity')
            if 'resolved_layer_ids' in result:
                _require(source_result.get('resolved_layer_ids') == result['resolved_layer_ids']
                         and _direction(public, result['resolved_layer_ids'], source_result.get('direction')) == result['direction'],
                         'MEASUREMENT', 'degree or rank measurement belongs to another scope/direction')
            elif 'layer_scope' in result:
                _require(source_result.get('layer_scope') == result['layer_scope']
                         and ('direction' not in result or source_result.get('direction') == result['direction']),
                         'MEASUREMENT', 'bounded measured total belongs to another scope/direction')
            _require(node['output_path'] == node['inputs'][0]['pointer'][len('/result'):],
                     'MEASUREMENT', 'measurement changes the meaning of its result field')
            output = deepcopy(inputs[0])
        elif operation == 'list_length':
            _require(len(inputs) == 1 and isinstance(inputs[0], list), 'COUNT', 'a derived count needs its explicit member list')
            output = len(inputs[0])
        elif operation == 'path_hop_count':
            _require(len(inputs) == 1 and isinstance(inputs[0], list) and bool(inputs[0]),
                     'PATH', 'hop count needs its visible nonempty path witness')
            _require(node['output_path'] is not None and node['output_path'].endswith('/hop_count')
                     and node['inputs'][0]['source'] in root_nodes
                     and node['inputs'][0]['pointer'] == node['output_path'][:-len('/hop_count')] + '/path_gene_ids',
                     'PATH', 'hop count does not cite its corresponding checked path witness')
            output = len(inputs[0]) - 1
        elif operation == 'neighbor_page_chain':
            _require(all(operand['source'] in records and operand['pointer'] == '' for operand in node['inputs']),
                     'PAGES', 'page derivation must cite complete observation records')
            output, extra = _page_chain(inputs, public)
        elif operation == 'unique_gene_ids':
            _require(bool(inputs) and all(isinstance(rows, list) and all(isinstance(row, dict)
                     and isinstance(row.get('gene_id'), str) for row in rows) for rows in inputs),
                     'SET', 'distinct-member derivation requires explicit native neighbor rows')
            output = sorted({row['gene_id'] for rows in inputs for row in rows})
            native = []
            for operand, origin in zip(node['inputs'], input_metadata):
                if 'native_sets' in origin:
                    native.extend(origin['native_sets'])
                elif 'observation' in origin:
                    observation = origin['observation']
                    _require(observation['operation'] == 'get_neighbors' and _current(observation, public)
                             and operand['pointer'] == '/result/neighbors', 'SET', 'native member operand lacks its source query')
                    native.append({'arguments': observation['arguments'],
                                   'full': observation['result']['collection']['complete']})
                else:
                    raise ValueError('VALUE_SET: distinct members are detached from visible native observations')
            extra = {'native_sets': native}
        elif operation in ('set_union', 'set_intersection'):
            _require(bool(inputs) and all(isinstance(rows, list) and all(isinstance(item, str) for item in rows)
                                         for rows in inputs), 'SET', 'set operation needs explicit identifier lists')
            _require(all('native_sets' in origin for origin in input_metadata),
                     'SET', 'set operands lack visible native page/member derivations')
            sets = [set(rows) for rows in inputs]
            output = sorted(set.union(*sets) if operation == 'set_union' else set.intersection(*sets))
            extra = {'native_sets': [item for origin in input_metadata for item in origin['native_sets']]}
        elif operation == 'supporting_layer_ids':
            _require(len(inputs) == 2 and isinstance(inputs[0], list) and isinstance(inputs[1], dict),
                     'LAYERS', 'support selection needs explicit layer results and literal request')
            rows, request = inputs
            _require(node['inputs'][0]['source'] in root_nodes and node['inputs'][0]['pointer'] == '/layer_results'
                     and node['inputs'][1]['source'] == 'task' and node['inputs'][1]['pointer'] == '/request',
                     'LAYERS', 'support selection is detached from checked layer results or literal request')
            ids = [row['layer_id'] for row in rows]
            _require(len(ids) == len(set(ids)), 'LAYERS', 'one layer is counted twice')
            output = [row['layer_id'] for row in rows if row['edge_exists'] is True]
            complete = not result.get('coverage', {}).get('unchecked_layer_ids', [])
            if not parameters.get('all_checked') and request['mode'] == 'top_k':
                output = output[:request['top_k']]
            extra = {'full_layer_support': bool(parameters.get('all_checked')) and complete}
        elif operation == 'rank_from_histogram':
            _require(len(inputs) == 2 and type(inputs[0]) is int and isinstance(inputs[1], list),
                     'RANK', 'histogram rank needs an exact degree and explicit frequency bins')
            origin = input_metadata[1].get('observation')
            degree_source = node['inputs'][0]
            _require(degree_source['source'] in root_nodes and degree_source['pointer'] == '/degree'
                     or any(candidate['derivation_id'] == degree_source['source'] and degree_source['pointer'] == ''
                            for candidate in bound.get('/degree', [])),
                     'RANK', 'histogram rank does not cite the checked query degree')
            _require(origin is not None and _current(origin, public)
                     and origin['operation'] in ('degree_distribution', 'get_degree_histogram')
                     and node['inputs'][1]['pointer'] == '/result/degree_histogram',
                     'RANK', 'histogram ranks must cite a current distribution observation')
            distribution, bins = origin['result'], inputs[1]
            _require(distribution.get('complete') is True
                     and distribution.get('resolved_layer_ids') == result.get('resolved_layer_ids')
                     and _direction(public, distribution['resolved_layer_ids'], distribution.get('direction')) == result['direction']
                     and distribution.get('population_policy_id') == POPULATION_POLICY,
                     'RANK', 'rank distribution has different scope, direction, policy, or incomplete population')
            _require(all(isinstance(row, dict) and set(row) == {'degree', 'node_count'}
                         and type(row['degree']) is int and row['degree'] >= 0
                         and type(row['node_count']) is int and row['node_count'] > 0 for row in bins)
                     and [row['degree'] for row in bins] == sorted({row['degree'] for row in bins}),
                     'RANK', 'histogram bins must have distinct ordered degrees and positive integer frequencies')
            degree = inputs[0]
            output = {'population_policy_id': POPULATION_POLICY,
                      'lower_degree_count': sum(row['node_count'] for row in bins if row['degree'] < degree),
                      'equal_degree_count': sum(row['node_count'] for row in bins if row['degree'] == degree),
                      'population_count': sum(row['node_count'] for row in bins)}
            _require(output['population_count'] == distribution['population_count'], 'RANK', 'histogram population total differs')
            _rank(output)
        elif operation == 'exact_percentile':
            _require(len(inputs) == 1, 'RANK', 'percentile requires one exact rank support')
            operand = node['inputs'][0]
            _require(operand['source'] in root_nodes and operand['pointer'] == '/rank_support'
                     or any(candidate['derivation_id'] == operand['source'] and operand['pointer'] == ''
                            for candidate in bound.get('/rank_support', [])),
                     'RANK', 'percentile does not cite the checked exact rank support')
            output = _percentile(inputs[0])
        elif operation == 'inclusive_hub_threshold':
            _require(len(inputs) == 2 and type(inputs[1]) is int and 0 <= inputs[1] <= 100,
                     'RANK', 'hub threshold must be an integer percentile from zero through 100')
            rank_operand, threshold_operand = node['inputs']
            _require(rank_operand['source'] in root_nodes and rank_operand['pointer'] == '/rank_support'
                     or any(candidate['derivation_id'] == rank_operand['source'] and rank_operand['pointer'] == ''
                            for candidate in bound.get('/rank_support', [])),
                     'RANK', 'hub classification does not cite the checked exact rank support')
            _require(threshold_operand['source'] in root_nodes
                     and threshold_operand['pointer'] == '/hub_policy/threshold_percentile'
                     or threshold_operand['source'] == 'task'
                     and threshold_operand['pointer'] == '/request/hub_policy/threshold_percentile',
                     'RANK', 'hub classification threshold is detached from the literal policy')
            output = _rank(inputs[0]) >= inputs[1]
        elif operation == 'visible_component_edges':
            _require(len(inputs) >= 2 and _same(inputs[0], public)
                     and node['inputs'][0]['source'] == 'public_graph'
                     and all(operand['source'] in records and operand['pointer'] == '' for operand in node['inputs'][2:]),
                     'COMPONENTS', 'component edge proof needs public metadata and actual visible observations')
            expected_used = [record['record_id'] for record in visible_records
                             if record['record_id'] in turn['used_record_ids'] and record['observation']['status'] != 'error']
            _require([operand['source'] for operand in node['inputs'][2:]] == expected_used
                     and parameters.get('layer_id') == result['layer_id'] and inputs[1] == result['layer_gene_ids'],
                     'COMPONENTS', 'component edge extraction changes the checked layer, members, or visible support')
            output = _component_edges(public, inputs[1], inputs[2:], parameters['layer_id'])
        elif operation == 'component_partition':
            _require(len(inputs) == 2 and input_metadata[1].get('operation') == 'visible_component_edges',
                     'COMPONENTS', 'component partition must use explicitly extracted visible native edges')
            _require(node['inputs'][0]['source'] in root_nodes and node['inputs'][0]['pointer'] == '/layer_gene_ids'
                     and parameters.get('kind') == result['connectivity_kind'],
                     'COMPONENTS', 'partition changes the selected membership or connectivity interpretation')
            output = _partition(inputs[0], inputs[1], parameters['kind'])
        else:
            raise ValueError(f'VALUE_OPERATION: unsupported derivation operation {operation}')
        _require(_same(output, node['output']), 'OUTPUT', f'{operation} output differs from independently computed operands')
        path = node['output_path']
        if path is not None:
            _require(_same(_pointer(result, path), output), 'RESULT', 'derivation output differs from its result field')
            bound.setdefault(path, []).append(node)
        sources[identity] = output
        metadata[identity] = {**extra, 'operation': operation}
        nodes[identity] = node
    if result is None:
        _require(not nodes, 'BINDING', 'unresolved prefix contains derived result facts')
        return
    _require(len(root_nodes) == 1, 'BINDING', 'resolved result needs one independently checked policy binding')

    def require_binding(path, operations):
        choices = [node for node in bound.get(path, []) if node['operation'] in operations]
        _require(bool(choices), 'COVERAGE', f'{path} lacks explicit visible operands or direct measured support')
        return choices

    count_lists = {'layer_count': 'layer_ids', 'supporting_layer_count': 'supporting_layers',
                   'layer_gene_count': 'layer_gene_ids', 'edge_count': 'edges', 'component_count': 'components',
                   'shared_neighbor_count': 'shared_neighbors', 'unique_neighbor_count': 'neighbors'}
    bounded_totals = {'layer_count', 'supporting_layer_count', 'unique_neighbor_count'}

    def count_binding(path, members_path, exhaustive):
        if not exhaustive and not bound.get(path) and _direct_measurement(task, public, records, turn, path):
            return
        for node in require_binding(path, {'list_length', 'measured_value'}):
            if node['operation'] == 'measured_value':
                continue
            operand = node['inputs'][0]
            origin = metadata.get(operand['source'], {})
            _require(exhaustive or origin.get('full_layer_support'), 'COVERAGE', 'bounded displayed members cannot prove an exhaustive total')
            _require(operand['source'] in root_nodes and operand['pointer'] == members_path
                     or origin.get('full_layer_support'), 'COUNT', f'{path} counts the wrong member collection')

    def walk(value, path=''):
        if isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, path + '/' + str(index))
        elif isinstance(value, dict):
            collection = value.get('collection')
            for scalar, members in count_lists.items():
                if type(value.get(scalar)) is int and isinstance(value.get(members), list):
                    exhaustive = scalar not in bounded_totals or not isinstance(collection, dict) or collection['complete']
                    count_binding(path + '/' + scalar, path + '/' + members, exhaustive)
            if type(value.get('hop_count')) is int:
                require_binding(path + '/hop_count', {'path_hop_count'})
            member_field = next((key for key in ('neighbors', 'shared_neighbors', 'components', 'edges', 'layer_ids',
                                'layer_gene_ids', 'supporting_layer_ids') if isinstance(value.get(key), list)), None)
            if isinstance(collection, dict) and member_field:
                count_binding(path + '/collection/returned_count', path + '/' + member_field, True)
                if type(collection.get('total_count')) is int:
                    count_binding(path + '/collection/total_count', path + '/' + member_field, collection['complete'])
            for key, child in value.items():
                walk(child, path + '/' + key.replace('~', '~0').replace('/', '~1'))
    walk(result)
    if isinstance(result.get('supporting_layer_ids'), list):
        require_binding('/supporting_layer_ids', {'supporting_layer_ids'})
        if type(result.get('supporting_layer_count')) is int:
            require_binding('/supporting_layer_count', {'list_length'})
    if type(result.get('degree')) is int:
        for node in require_binding('/degree', {'measured_value', 'list_length'}):
            if node['operation'] != 'list_length':
                continue
            native = metadata.get(node['inputs'][0]['source'], {}).get('native_sets', [])
            _require(bool(native) and all(item['full'] for item in native),
                     'DEGREE', 'derived degree lacks complete visible native traversals')
            needed = _native_requirements(public, result['resolved_layer_ids'], result['direction'])
            actual = {(item['arguments']['layer_id'], item['arguments']['direction']) for item in native}
            _require(actual == needed and all(item['arguments']['gene_id'] == result['gene_id'] for item in native),
                     'DEGREE', 'derived degree omits or changes selected layers, directions, or query identity')
    if result.get('rank_support') is not None:
        require_binding('/rank_support', {'measured_value', 'rank_from_histogram'})
        require_binding('/degree_percentile', {'exact_percentile'})
        if result.get('hub_like') is not None:
            require_binding('/hub_like', {'inclusive_hub_threshold'})
    if isinstance(result.get('components'), list):
        require_binding('/components', {'component_partition'})
        _require(result.get('single_component') == (len(result['components']) == 1),
                 'COMPONENTS', 'single-component conclusion contradicts the explicit partition')
    if isinstance(result.get('shared_neighbors'), list):
        memberships = result.get('input_memberships', [])
        forced_empty = any(item.get('present_in_multiplex') is False or item.get('present_in_layer') is False for item in memberships)
        intersections = [node for node in nodes.values() if node['operation'] == 'set_intersection']
        _require(forced_empty and not result['shared_neighbors'] or bool(intersections),
                 'INTERSECTION', 'shared neighbors lack explicit visible set operands')
        for node in intersections:
            _require(node['output'] == sorted(item['gene_id'] if isinstance(item, dict) else item
                                             for item in result['shared_neighbors']),
                     'INTERSECTION', 'visible intersection differs from the shared-neighbor result')
            queries = result['queries']
            _require(len(node['inputs']) == len(queries), 'INTERSECTION', 'intersection omits a requested query role')
            matched, complete, values = set(), [], []
            for operand in node['inputs']:
                native = metadata[operand['source']]['native_sets']
                choices = []
                for index, query in enumerate(queries):
                    if index in matched:
                        continue
                    needed = {'in', 'out'} if query['direction'] == 'both' else {query['direction']}
                    actual = {item['arguments']['direction'] for item in native}
                    if (actual == needed and all(item['arguments']['gene_id'] == query['gene_id']
                            and item['arguments']['layer_id'] == result['layer_id'] for item in native)):
                        choices.append((index, needed))
                _require(bool(choices), 'INTERSECTION', 'intersection changes a query identity, layer, or direction')
                index, needed = choices[0]
                matched.add(index)
                complete.append(all(any(item['full'] and item['arguments']['direction'] == direction
                                        for item in native) for direction in needed))
                values.append(set(_pointer(sources[operand['source']], operand['pointer'])))
            settled = all(complete) or any(full and all(values[index] <= other for other_index, other in enumerate(values)
                                                       if index != other_index) for index, full in enumerate(complete))
            _require(settled, 'INTERSECTION', 'partial positive sets cannot establish the exact shared-neighbor intersection')
