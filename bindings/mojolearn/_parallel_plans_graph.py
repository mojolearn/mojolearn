# SPDX-License-Identifier: Apache-2.0
"""The graph estimators' plans of the public multi-GPU drivers
(`parallel_graph`): AgglomerativeClustering, SpectralClustering and UMAP. Each
module's rows are connected by `_native_parallel_public` once that module is
imported; nothing here runs on a call."""
from ._native_parallel_public import arg, const, bind

a, y = arg(0), arg(1)

graph_modules=('_mojolearn_metrics','_mojolearn','_mojolearn_density','_mojolearn_linkage','_mojolearn_x_cluster','_mojolearn_x_neighbors','_mojolearn_x_decomp','_mojolearn_hdbscan')
# spectral and UMAP enter their own image in place of the metrics image (lane binding-split-3)
spectral_graph_modules=('_mojolearn_spectral',)+graph_modules[1:]
umap_graph_modules=('_mojolearn_umap',)+graph_modules[1:]


def _agglomerative(add, meta):
    # glue: import-time plan rows of AgglomerativeClustering (its x_cluster
    # binding name is the cluster door's class constant).
    from . import _hierarchy_impl as hier, _expansion_cluster as xc
    add('fit_graph',hier.AgglomerativeClustering,'graph_fit','family_cfb_agglo_fit',
        (bind(hier.AgglomerativeClustering._BINDING),bind('_mojolearn_linkage','identical'),bind(xc._XCluster._BINDING),bind('_mojolearn_x_neighbors'),a),graph_modules,mode='effective')


def _spectral(add, meta):
    # glue: import-time plan rows of SpectralClustering.
    from . import _spectral_impl as spectral
    # The spectral and UMAP owners take their public ABI ((X, y), (X, y) and
    # (X,)) and route their own bindings; a leading binding argument was
    # admitted as X and refused ("Sequential requires native input types").
    add('fit_graph',spectral.SpectralClustering,'graph_fit','family_cfb_sc_fit',(a,const(None)),spectral_graph_modules,mode='effective')


def _umap(add, meta):
    # glue: import-time plan rows of UMAP.
    from . import _umap_impl as umap
    # (X, y, graph): UMAP's fit takes `graph=` as its third word (lane sc-umap-graph-1); None here
    add('fit_graph',umap.UMAP,'graph_fit','family_mani_umap_fit',(a,const(None),const(None)),umap_graph_modules,mode='effective')
    add('transform_umap',umap.UMAP,'umap_transform','family_mani_umap_transform',
        (a,),umap_graph_modules,mode=None,check='umap_transform',output='transform')


#: (modules that must be imported, plan rows): `_native_parallel_public.connect`.
FAMILIES = (
    (('_hierarchy_impl',), _agglomerative),
    (('_spectral_impl',), _spectral),
    (('_umap_impl',), _umap),
)
