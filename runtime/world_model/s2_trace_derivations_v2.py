"""Executable, attributed derivation nodes for S2 trace plans."""

from collections import defaultdict
from copy import deepcopy

from .s2_case_specs_v2 import fingerprint
from .s2_trace_policy_v2 import PublicGraph, LayerMetadata, decide, TracePolicyError
from types import MappingProxyType


def pointer(value, path):
    for key in path.split('/')[1:] if path else ():
        key = key.replace('~1', '/').replace('~0', '~')
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def public_graph(value):
    return PublicGraph(value['multiplex_id'], value['graph_version'], MappingProxyType({
        layer['layer_id']: LayerMetadata(**layer) for layer in value['layers']}))


def compute(operation, values, parameters):
    if operation == 'reference_policy_execution':
        task, metadata, *observations = values
        return decide(task['family'], public_graph(metadata), task['request'], task['options'], observations).result
    if operation == 'list_length':
        return len(values[0])
    if operation == 'path_hop_count':
        return len(values[0]) - 1
    if operation == 'measured_value':
        return deepcopy(values[0])
    if operation == 'neighbor_page_chain':
        from .s2_neighbors import _traversal
        return _traversal(values)[0]
    if operation == 'supporting_layer_ids':
        rows, request = values
        layers = [row['layer_id'] for row in rows if row['edge_exists']]
        if parameters.get('all_checked'):
            return layers
        return layers[:request['top_k']] if request['mode'] == 'top_k' else layers
    if operation == 'unique_gene_ids':
        return sorted({row['gene_id'] for rows in values for row in rows})
    if operation == 'set_union':
        return sorted(set().union(*map(set, values)))
    if operation == 'set_intersection':
        return sorted(set(values[0]).intersection(*map(set, values[1:])))
    if operation == 'rank_from_histogram':
        degree, histogram = values
        from .s2_degrees import POPULATION_POLICY_ID
        return {'population_policy_id': POPULATION_POLICY_ID,
                'lower_degree_count': sum(row['node_count'] for row in histogram if row['degree'] < degree),
                'equal_degree_count': sum(row['node_count'] for row in histogram if row['degree'] == degree),
                'population_count': sum(row['node_count'] for row in histogram)}
    if operation == 'exact_percentile':
        from .s2_degrees import percentile
        return percentile(values[0])
    if operation == 'inclusive_hub_threshold':
        from .s2_degrees import hub_like
        return hub_like(values[0], values[1])
    if operation == 'visible_component_edges':
        metadata, members, *observations = values
        from .s2_10_evidence import _facts
        _, positives, _, _, _, _ = _facts(public_graph(metadata), parameters['layer_id'], observations)
        return [list(pair) for layer, pair in sorted(positives)
                if layer == parameters['layer_id'] and set(pair) <= set(members)]
    if operation == 'component_partition':
        from .s2_components import components
        return components(values[0], values[1], parameters['kind'])
    raise TracePolicyError(f'unknown derivation operation: {operation}')


def derivations(task, public, records, step):
    """Capture the policy result and explicit arithmetic over its visible inputs.

    A policy execution node records all operands, including observations it
    ignored. Used-record attribution is separately retained by the trace turn.
    Later independent validators must check the family proof semantics too.
    """
    if step.result is None:
        return []
    nodes, values = [], {'task': task, 'public_graph': public.to_dict()}
    for record in records:
        values[record['record_id']] = record['observation']

    def ref(source, path=''):
        return {'source': source, 'pointer': path, 'value': deepcopy(pointer(values[source], path))}

    def add(operation, inputs, output_path=None, parameters=None, expected=None):
        parameters = parameters or {}
        output = compute(operation, [item['value'] for item in inputs], parameters)
        if output_path is not None and output != expected:
            raise TracePolicyError(f'derivation differs from reference result at {output_path}: {operation}')
        node = {'operation': operation, 'inputs': inputs, 'parameters': parameters,
                'output': output, 'output_path': output_path}
        node['derivation_id'] = fingerprint(node)
        nodes.append(node)
        values[node['derivation_id']] = output
        return node['derivation_id']

    successful = [record for record in records if record['observation']['status'] != 'error']
    root = add('reference_policy_execution', [ref('task'), ref('public_graph'),
               *[ref(record['record_id']) for record in successful]], '', expected=step.result)
    used = [record for record in successful if record['observation'] in step.used]
    result = step.result

    # Exact totals of bounded results are measured, not lengths of the visible
    # prefix. Only derive them from members after exhaustive coverage is known.
    pairs = {'layer_count': 'layer_ids', 'supporting_layer_count': 'supporting_layers',
             'layer_gene_count': 'layer_gene_ids', 'edge_count': 'edges', 'component_count': 'components',
             'shared_neighbor_count': 'shared_neighbors', 'unique_neighbor_count': 'neighbors'}
    total_fields = {'layer_count', 'supporting_layer_count', 'unique_neighbor_count'}

    def walk(value, path=''):
        if isinstance(value, list):
            for index, child in enumerate(value):
                walk(child, path + '/' + str(index))
        elif isinstance(value, dict):
            collection = value.get('collection')
            for scalar, members in pairs.items():
                if (type(value.get(scalar)) is int and isinstance(value.get(members), list)
                        and (scalar not in total_fields or not isinstance(collection, dict) or collection['complete'])):
                    add('list_length', [ref(root, path + '/' + members)], path + '/' + scalar, expected=value[scalar])
            if type(value.get('hop_count')) is int and isinstance(value.get('path_gene_ids'), list):
                add('path_hop_count', [ref(root, path + '/path_gene_ids')], path + '/hop_count', expected=value['hop_count'])
            members = next((key for key in ('neighbors', 'shared_neighbors', 'components', 'edges', 'layer_ids', 'layer_gene_ids', 'supporting_layer_ids')
                            if isinstance(value.get(key), list)), None)
            if isinstance(collection, dict) and members:
                add('list_length', [ref(root, path + '/' + members)], path + '/collection/returned_count',
                    expected=collection['returned_count'])
                if collection['complete']:
                    add('list_length', [ref(root, path + '/' + members)], path + '/collection/total_count',
                        expected=collection['total_count'])
            for key, child in value.items():
                walk(child, path + '/' + key.replace('~', '~0').replace('/', '~1'))
    # Native page chains expose visible pages, cursor continuity, and members
    # before any derived union or intersection. Bounded traversals remain useful
    # positive evidence and never acquire an implicit completeness claim.
    groups = defaultdict(list)
    for record in used:
        observation = record['observation']
        if observation['operation'] == 'get_neighbors' and observation['result'].get('neighbors') is not None:
            key = fingerprint({k: v for k, v in observation['arguments'].items() if k != 'cursor'})
            groups[key].append(record)
    visible_sets = []
    from .s2_neighbors import _traversal
    for group in groups.values():
        # A detached page can still prove positive membership or carry an exact
        # measured total. It cannot prove a complete neighbor set by itself.
        if any(record['observation']['arguments']['cursor'] is None for record in group):
            _, _, full, _ = _traversal([record['observation'] for record in group])
            pages = add('neighbor_page_chain', [ref(record['record_id']) for record in group])
            node = add('unique_gene_ids', [ref(pages)])
        else:
            full = False
            node = add('unique_gene_ids', [ref(record['record_id'], '/result/neighbors') for record in group])
        visible_sets.append((group[0]['observation']['arguments'], node, full))
    full_sets = [(args, node) for args, node, full in visible_sets if full]
    number = int(task['family'].split('.')[1])
    if number == 2 and isinstance(result.get('supporting_layer_ids'), list):
        add('supporting_layer_ids', [ref(root, '/layer_results'), ref('task', '/request')],
            '/supporting_layer_ids', expected=result['supporting_layer_ids'])
        if type(result['supporting_layer_count']) is int and not result['coverage']['unchecked_layer_ids']:
            support = add('supporting_layer_ids', [ref(root, '/layer_results'), ref('task', '/request')],
                          parameters={'all_checked': True})
            add('list_length', [ref(support)], '/supporting_layer_count', expected=result['supporting_layer_count'])
            add('list_length', [ref(support)], '/collection/total_count', expected=result['collection']['total_count'])
    if number in (4, 5) and isinstance(result.get('collection'), dict) and not result['collection']['complete']:
        # The exact population total on a bounded response is a tool scalar;
        # it must never be recomputed from the displayed first-K members.
        operation, field = ('get_neighbor_layers', 'unique_neighbor_count') if number == 4 else ('get_gene_layers', 'layer_count')
        identity = ('query_gene_id', 'multiplex_id', 'layer_scope', 'direction') if number == 4 else ('gene_id', 'multiplex_id', 'layer_scope')
        for record in used:
            observation = record['observation']
            source = observation.get('result', {})
            if (observation['operation'] == operation and type(source.get(field)) is int
                    and source[field] == result[field] and all(source.get(key) == result.get(key) for key in identity)):
                add('measured_value', [ref(record['record_id'], '/result/' + field)], '/' + field, expected=result[field])
                add('measured_value', [ref(record['record_id'], '/result/collection/total_count')],
                    '/collection/total_count', expected=result['collection']['total_count'])
                break
    if number == 4 and isinstance(result.get('collection'), dict) and result['collection']['complete']:
        from .s2_4_evidence import _native_inputs
        layers = [row['layer_id'] for row in result['layer_results']]
        required = {(item['layer_id'], item['direction']) for item in _native_inputs(public, layers, result['direction'])}
        available = [(args, node) for args, node in full_sets if args['gene_id'] == result['query_gene_id']
                     and (args['layer_id'], args['direction']) in required]
        if available and {(args['layer_id'], args['direction']) for args, _ in available} == required:
            union = add('set_union', [ref(node) for _, node in available])
            if values[union] != sorted(row['gene_id'] for row in result['neighbors']):
                raise TracePolicyError('visible native union differs from multiplex neighbors')
    if number == 7 and isinstance(result.get('shared_neighbors'), list):
        selected, complete = [], []
        for query in task['request']['queries']:
            directions = ('in', 'out') if query['direction'] == 'both' else (query['direction'],)
            role, role_complete = [], True
            for direction in directions:
                choices = [(node, full) for args, node, full in visible_sets if args['gene_id'] == query['gene_id']
                           and args['direction'] == direction and args['layer_id'] == task['request']['layer_id']]
                if not choices:
                    role_complete = False
                    continue
                role.extend(ref(node) for node, _ in choices)
                role_complete &= any(full for _, full in choices)
            if role:
                selected.append(ref(add('set_union', role)))
                complete.append(role_complete)
        if len(selected) == len(task['request']['queries']):
            target = sorted(row['gene_id'] if isinstance(row, dict) else row for row in result['shared_neighbors'])
            intersection = add('set_intersection', selected)
            if values[intersection] != target:
                raise TracePolicyError('visible neighbor intersection differs from reference result')
            # Both complete sets suffice; a complete subset of the other role's
            # visible positives also proves the exact intersection, including [];
            # absence from an incomplete positive set is never treated as false.
            if not (all(complete) or any(full and set(item['value']) <= set(other['value'])
                    for index, (item, full) in enumerate(zip(selected, complete))
                    for other in selected[:index] + selected[index + 1:])):
                raise TracePolicyError('shared-neighbor derivation lacks complete-set coverage')
    if number == 8 and type(result.get('degree')) is int:
        from .s2_8_evidence import _direction, _native_inputs
        required = {(item['layer_id'], item['direction']) for item in _native_inputs(
            public, result['resolved_layer_ids'], result['direction'])}
        available = [(args, node) for args, node in full_sets if args['gene_id'] == result['gene_id']
                     and (args['layer_id'], args['direction']) in required]
        selected = [ref(node) for _, node in available]
        covered = {(args['layer_id'], args['direction']) for args, _ in available}
        # Equality to a measured answer alone does not establish complete scope;
        # every required layer/orientation must have a full visible traversal.
        if selected and covered == required:
            union = add('set_union', selected)
            add('list_length', [ref(union)], '/degree', expected=result['degree'])
        else:
            for record in used:
                observation = record['observation']
                if observation['operation'] == 'get_degree' and observation['result'].get('degree') == result['degree']:
                    from .s2_8_evidence import _measurement
                    from .s2_degrees import DegreeRuntime
                    layers, _ = _measurement(DegreeRuntime(public), observation)
                    if (list(layers) == result['resolved_layer_ids'] and observation['arguments']['gene_id'] == result['gene_id']
                            and _direction(public, layers, observation['arguments']['direction']) == result['direction']):
                        add('measured_value', [ref(record['record_id'], '/result/degree')], '/degree', expected=result['degree'])
                        break
        rank = result.get('rank_support')
        if rank is not None:
            for record in used:
                observation = record['observation']
                if observation['operation'] in ('degree_distribution', 'get_degree_histogram'):
                    distribution = observation['result']
                    if (distribution.get('complete') and distribution['resolved_layer_ids'] == result['resolved_layer_ids']
                            and _direction(public, distribution['resolved_layer_ids'], distribution['direction']) == result['direction']
                            and compute('rank_from_histogram',
                            [result['degree'], distribution['degree_histogram']], {}) == rank):
                        add('rank_from_histogram', [ref(root, '/degree'), ref(record['record_id'], '/result/degree_histogram')],
                            '/rank_support', expected=rank)
                        break
                if (observation['operation'] == 'get_degree' and observation['result'].get('rank_support') == rank
                        and observation['result']['resolved_layer_ids'] == result['resolved_layer_ids']
                        and observation['arguments']['gene_id'] == result['gene_id']
                        and _direction(public, result['resolved_layer_ids'], observation['arguments']['direction']) == result['direction']):
                    add('measured_value', [ref(record['record_id'], '/result/rank_support')], '/rank_support', expected=rank)
                    break
            add('exact_percentile', [ref(root, '/rank_support')], '/degree_percentile', expected=result['degree_percentile'])
            add('inclusive_hub_threshold', [ref(root, '/rank_support'), ref(root, '/hub_policy/threshold_percentile')],
                '/hub_like', expected=result['hub_like'])
    if number == 10 and isinstance(result.get('components'), list):
        edges = add('visible_component_edges', [ref('public_graph'), ref(root, '/layer_gene_ids'),
                    *[ref(record['record_id']) for record in used]], parameters={'layer_id': result['layer_id']})
        add('component_partition', [ref(root, '/layer_gene_ids'), ref(edges)], '/components',
            parameters={'kind': result['connectivity_kind']}, expected=result['components'])
    walk(result)
    return nodes
