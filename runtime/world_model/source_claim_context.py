"""Complete sources and explicit catalog metadata for membership/claim tasks."""
from copy import deepcopy
from . import source_family_corpus as shared
from .full_source_views import task_view,TaskIndex
from .s2_12_sources import load_source_view
from .s2_3_corpus import gene_group
from .s2_neighbors import NeighborIndex
from .s2_subgraphs import SubgraphIndex
from .source_catalog_wire import SourceCatalogWire
from .source_foundation import pinned


class ClaimCatalogWire(SourceCatalogWire):
    def compact_row(self,row,contract_version):
        revised=deepcopy(row)
        if 'layer_scope' not in revised['metadata']:
            layer=revised['metadata'].get('layer_id')
            revised['metadata']['layer_scope']={'kind':'layers','layer_ids':[layer],'layer_family':None} if layer else {'kind':'all','layer_ids':[],'layer_family':None}
            revised['metadata']['catalog_added_scope_metadata']=True
        return super().compact_row(revised,contract_version)

    def expand_row(self,row,contract):
        revised=super().expand_row(row,contract)
        if revised['metadata'].pop('catalog_added_scope_metadata',False):revised['metadata'].pop('layer_scope')
        return revised


def prepare(config, root, *, lattice=None):
    foundation,parents,bundle,baseline=shared.prepare(config, root, lattice=lattice)
    if lattice is None:
        old_view=parents['native']['view'];native=load_source_view(pinned(config['specificity_native_sources'],root))
        parent=parents['native'];parent['view']=native;parent['native_index']=NeighborIndex(native)
        parent['receipt']={'manifest':config['specificity_native_sources'],'graph_version':native.graph_version,'source_pins':list(native.source_pins)}
    else:
        old_view=parents['lattice']['alternate_view']
    for parent in parents.values():
        view=task_view(parent,parent['view'].layer_order);index=SubgraphIndex(view,index=TaskIndex(parent['native_index'],view))
        parent['groups']={g:gene_group(g,parent['seed']) for g in view.multiplex_nodes|parent['registry'].symbols_by_id.keys()}
        parent['global_pools']={s:sorted(g for g in view.multiplex_nodes if parent['groups'][g][1]==s) for s in parent.get('source_splits', ('train', 'validation'))}
        parent['outside_pools']={s:sorted(g for g in parent['registry'].symbols_by_id if g not in view.multiplex_nodes and parent['groups'][g][1]==s) for s in parent.get('source_splits', ('train', 'validation'))}
        parent['context']={'view':view,'index':index,'contract':parent['contract'],'bank':parent['bank'],'registry':parent['registry'],
                           'seed':parent['seed'],'old_view':old_view}
        base=shared.module(parent['number'])
        parent['wire']=ClaimCatalogWire(view,parent['representation'],active_layers=base._active_context(view)['layers'])
        parent['old_view']=old_view
    return foundation,parents,bundle,baseline
