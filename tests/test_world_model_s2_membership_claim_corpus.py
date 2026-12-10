"""Membership proposal predicates preserve exact native structural edge facts."""
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from runtime.world_model.s2_membership_claim_corpus import _self_loop_genes


def test_stored_self_loop_predicate_counts_explicit_zero_edges_and_caches():
    matrix=csr_matrix((np.array([0.0,2.0]),np.array([0,2]),np.array([0,1,2,2])),shape=(3,3))
    calls=[]
    def load(descriptor):
        calls.append(descriptor)
        return matrix
    graph=SimpleNamespace(layers=[{'layer_name':'fixture'}],layer_names=['fixture'],
                          raw_genes=['gene0','gene1','gene2'],matrix=load)
    parent={'domain':'stored'}
    assert _self_loop_genes(parent,SimpleNamespace(graph=graph),'fixture')=={'gene0'}
    assert _self_loop_genes(parent,SimpleNamespace(graph=graph),'fixture')=={'gene0'}
    assert len(calls)==1


def test_native_self_loop_predicate_uses_oriented_edge_endpoints():
    layer=SimpleNamespace(edges={('gene0','gene0'):0.0,('gene1','gene2'):2.0})
    parent={'domain':'native','view':SimpleNamespace(layers={'fixture':layer})}
    assert _self_loop_genes(parent,None,'fixture')=={'gene0'}
