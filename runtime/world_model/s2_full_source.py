"""S2 adapters for verified source populations and lossless catalog references.

Stored and original native networks remain distinct multiplexes. No direction
or original decimal precision is inferred from a symmetrized CSR layer.
"""
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json

import numpy as np

from .s2_2_identity import RegistryContext
from .s2_sources import GraphView, load_source_view
from .s2_trace_policy_v2 import PublicGraph
from .source_foundation import SourceFoundation, REPRESENTATION, canonical, fingerprint, pinned, require


@dataclass(frozen=True)
class StoredLayer:
    layer_id: str
    nodes: frozenset
    directed: bool = False

    @property
    def edges(self):
        raise TypeError('use the verified CSR index; bulk edge materialization is unsupported')


class StoredNeighborIndex:
    """Read complete ranked native lists without loading every layer's edges."""
    def __init__(self, foundation, view):
        self.foundation, self.view = foundation, view
        self.files = OrderedDict()
        self.descriptors = {r['layer_name']: r for r in foundation.graph.layers}

    def directions(self, layer):
        require(layer in self.view.layers, 'unknown stored layer')
        return ('undirected',)

    def _arrays(self, layer):
        if layer not in self.files:
            descriptor = self.descriptors[layer]
            arrays = []
            for key, dtype in (('indptr', 'uint64'), ('indices', 'uint32'), ('weights', 'float32')):
                path = self.foundation.graph.member(descriptor[key + '_file'])
                arrays.append(np.memmap(path, mode='r', dtype=dtype) if path.stat().st_size else np.array([], dtype=dtype))
            self.files[layer] = tuple(arrays)
            if len(self.files) > 32:
                self.files.popitem(last=False)
        self.files.move_to_end(layer)
        return self.files[layer]

    @lru_cache(maxsize=2048)
    def neighbors(self, layer, gene, direction):
        require(direction == 'undirected', 'stored projection has no native in/out direction')
        require(layer in self.view.layers, 'unknown stored layer')
        index = self.foundation.graph.index_by_gene.get(gene)
        if index is None:
            return ()
        indptr, indices, weights = self._arrays(layer)
        start, end = int(indptr[index]), int(indptr[index + 1])
        graph = self.foundation.graph
        rows = [(graph.raw_genes[int(j)], float(w)) for j, w in zip(indices[start:end], weights[start:end])
                if graph.raw_genes[int(j)] in graph.index_by_gene]
        return tuple(sorted(rows, key=lambda row: (-row[1], row[0])))


def stored_view(foundation, multiplex_id):
    genes = np.array(foundation.graph.genes)
    layers = {name: StoredLayer(name, frozenset(genes[foundation.degrees[i] > 0].tolist()))
              for i, name in enumerate(foundation.graph.layer_names)}
    view = GraphView(multiplex_id, fingerprint({'foundation': foundation.manifest['build_id'],
        'representation': REPRESENTATION, 'multiplex_id': multiplex_id}), layers,
        manifest_sha256=foundation.manifest['sources']['graph_manifest']['sha256'])
    require(view.multiplex_nodes == frozenset(foundation.graph.genes), 'stored membership changed')
    return view, StoredNeighborIndex(foundation, view)


def load_sources(config, root):
    reference = config['source_foundation']
    manifest = pinned(reference, root)
    foundation = SourceFoundation(manifest.parent, root)
    require(foundation.manifest['build_id'] == config['foundation_build_id'], 'foundation build changed')
    registry = RegistryContext(release=config['ensembl_release'], registry_id=config['registry_id'],
        symbols_by_id={g: r['gene_symbol'] for g, r in foundation.genes.items() if r['in_registry']})
    view, index = stored_view(foundation, config['stored_multiplex_id'])
    native_path = pinned(config['native_sources'], root)
    native = load_source_view(native_path)
    from .s2_neighbors import NeighborIndex
    contexts = {
        'stored': {'view': view, 'native_index': index, 'representation': REPRESENTATION,
                   'receipt': {'foundation_build_id': foundation.manifest['build_id'], 'manifest': reference}},
        'native': {'view': native, 'native_index': NeighborIndex(native), 'representation': 'complete_original_native_files',
                   'receipt': {'manifest': config['native_sources'], 'graph_version': native.graph_version,
                               'source_pins': list(native.source_pins)}},
    }
    return foundation, registry, contexts


WIRE_RULES = """\n\nLayer-catalog wire format: the active graph's layers object names a pinned layer_catalog_ref, its layer_count, its representation, and selected_layers in registered order. It describes the full registered inventory, not a smaller graph. Only explicit requested layers are listed in selected_layers; an all-layer request still means the whole catalog. all_undirected:true establishes the representation of every registered layer. Coverage lists and layers_without_gene may be replaced by {layer_catalog_ref,layer_count}, meaning every catalog layer in registered order, or {layer_catalog_ref,layer_count,except_layer_ids}, meaning every catalog layer except those named. layer_results may be {layer_catalog_ref,layer_count,default,exceptions}: apply default to every layer, then replace named layer rows by the exceptions. These are lossless representations of complete source facts. Preserve references and exceptions exactly; do not expand the catalog, substitute a smaller scope, or treat omitted default rows as unchecked. Weights belong to the representation identified in the active graph; stored float32 weights do not establish original decimal values or original direction. All other neighbor-map, provenance, bound, evidence, and continuation rules above remain in force."""


class CatalogWire:
    """A reversible wire codec; it cannot create or discard a source observation."""
    LIST_KEYS = {'requested_layer_ids', 'checked_layer_ids', 'unchecked_layer_ids', 'layers_without_gene'}

    def __init__(self, view, representation):
        self.view, self.representation = view, representation
        self.names = list(view.layer_order)
        self.reference = {'layer_catalog_ref': fingerprint(PublicGraph.from_view(view).to_dict()),
                          'layer_count': len(self.names)}

    def _list(self, values):
        if values == self.names:
            return dict(self.reference)
        if (len(values) > len(self.names) // 2 and set(values) <= set(self.names)
                and values == [n for n in self.names if n in set(values)]):
            return {**self.reference, 'except_layer_ids': [name for name in self.names if name not in set(values)]}
        return values

    def pack(self, value, key=None):
        if isinstance(value, list):
            if key in self.LIST_KEYS:
                return self._list(value)
            if key == 'layer_results' and [r['layer_id'] for r in value] == self.names and value:
                defaults = OrderedDict()
                for row in value:
                    rest = {k: v for k, v in row.items() if k != 'layer_id'}
                    defaults.setdefault(canonical(rest), [rest, 0])[1] += 1
                default = max(defaults.values(), key=lambda pair: pair[1])[0]
                return {**self.reference, 'default': default,
                        'exceptions': [r for r in value if {k: v for k, v in r.items() if k != 'layer_id'} != default]}
            return [self.pack(v) for v in value]
        if isinstance(value, dict):
            return {k: self.pack(v, k) for k, v in value.items()}
        return value

    def unpack(self, value, key=None):
        if isinstance(value, dict) and 'layer_catalog_ref' in value:
            require(all(value.get(k) == v for k, v in self.reference.items()), 'unknown or corrupt layer catalog reference')
            if key in self.LIST_KEYS:
                require(set(value) <= set(self.reference) | {'except_layer_ids'}, 'unexpected catalog-list fields')
                excluded = value.get('except_layer_ids', [])
                require(len(excluded) == len(set(excluded)) and set(excluded) <= set(self.names), 'invalid catalog exceptions')
                return [name for name in self.names if name not in set(excluded)]
            if key == 'layer_results':
                require(set(value) == set(self.reference) | {'default', 'exceptions'}, 'unexpected layer-result reference fields')
                exceptions = value['exceptions']
                by_name = {r['layer_id']: r for r in exceptions}
                require(len(by_name) == len(exceptions) and set(by_name) <= set(self.names), 'invalid layer-result exceptions')
                require('layer_id' not in value['default'], 'default row must not override layer identity')
                return [deepcopy(by_name.get(name, {'layer_id': name, **value['default']})) for name in self.names]
            raise ValueError('catalog reference in an unsupported field')
        if isinstance(value, dict):
            return {k: self.unpack(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [self.unpack(v) for v in value]
        return value

    def compact_row(self, row, contract_version):
        revised = deepcopy(row)
        harness = json.loads(row['messages'][1]['content'])
        selected = row['metadata']['layer_scope']
        wanted = set(selected['layer_ids']) if selected['kind'] == 'layers' else set()
        harness['active_graph']['layers'] = {**self.reference, 'representation': self.representation,
            'all_undirected': all(not self.view.layers[n].directed for n in self.names),
            'selected_layers': [{'layer_id': n, 'directed': self.view.layers[n].directed} for n in self.names if n in wanted]}
        harness['observations'] = self.pack(harness['observations'])
        revised['messages'][1]['content'] = canonical(harness)
        revised['messages'][0]['content'] += WIRE_RULES
        for message in revised['messages'][3:]:
            if 'content' in message:
                message['content'] = self.pack(message['content'])
        revised['metadata'].update(wire_format='layer_catalog', tool_contract_version=contract_version,
            system_prompt_sha256=hashlib.sha256(revised['messages'][0]['content'].encode()).hexdigest())
        return revised

    def expand_row(self, row, contract):
        expanded = deepcopy(row)
        require(row['messages'][0]['content'] == contract['system_prompt'] + WIRE_RULES, 'wire system prompt changed')
        harness = json.loads(expanded['messages'][1]['content'])
        selected = row['metadata']['layer_scope']
        wanted = set(selected['layer_ids']) if selected['kind'] == 'layers' else set()
        expected = {**self.reference, 'representation': self.representation,
            'all_undirected': all(not self.view.layers[n].directed for n in self.names),
            'selected_layers': [{'layer_id': n, 'directed': self.view.layers[n].directed} for n in self.names if n in wanted]}
        require(harness['active_graph']['layers'] == expected, 'wire public metadata changed')
        harness['active_graph']['layers'] = PublicGraph.from_view(self.view).to_dict()['layers']
        harness['observations'] = self.unpack(harness['observations'])
        expanded['messages'][1]['content'] = canonical(harness)
        expanded['messages'][0]['content'] = contract['system_prompt']
        for message in expanded['messages'][3:]:
            if 'content' in message:
                message['content'] = self.unpack(message['content'])
        expanded['metadata'].pop('wire_format')
        expanded['metadata'].update(tool_contract_version=contract['contract_version'],
            system_prompt_sha256=hashlib.sha256(contract['system_prompt'].encode()).hexdigest())
        return expanded
