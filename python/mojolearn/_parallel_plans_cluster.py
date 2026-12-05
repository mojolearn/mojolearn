# SPDX-License-Identifier: Apache-2.0
"""The clustering estimators' plans of the public multi-GPU drivers
(`parallel_classical`): KMeans, DBSCAN, GaussianMixture and HDBSCAN. Each
module's rows are connected by `_native_parallel_public` once that module is
imported; nothing here runs on a call."""
from ._native_parallel_public import arg, bind

a, y = arg(0), arg(1)


def _kmeans(add, meta):
    # glue: import-time plan rows of cluster's KMeans.
    from . import cluster as cl
    add('fit_kmeans',cl.KMeans,'kmeans_fit','family_kmeans_fit',(bind(cl.KMeans._BINDING),a,arg(2)),
        ('_mojolearn','_mojolearn_x_cluster'),check='kmeans')


# The owners below are the inner operations the classes' public methods call for their work (one path for the
# work): DBSCAN.fit -> family_density_dbscan_fit -> cfb_dbscan_operation(CFB_OPN_FAMILY_CFB_DBSCAN_FIT)
# (providers/python/density_public_lifecycle_pyapi_pack.mojo:240-243); GaussianMixture.fit / predict* ->
# mixture_operation(gmm_public_plain(...)) / _gmm_infer (bindings/mixture_public_native_pack.mojo:335-337, :362);
# HDBSCAN.fit -> hdbscan_fit (providers/python/hdbscan_public_lifecycle_pyapi_pack.mojo:172). The parallel
# functions keep their own contract around that work: X admitted and refused in the driver's words ('matrix'),
# the old ValueError for an unfitted GaussianMixture ('gmm_predict'), no feature-name bookkeeping, DBSCAN's
# input_copied_ as the member sets it for an X it admits itself (lane MG3 restored these, 2026-12-04).
def _dbscan(add, meta):
    # glue: import-time plan rows of density's DBSCAN.
    from . import density as den
    add('fit_dbscan',den.DBSCAN,'dbscan_fit','family_cfb_dbscan_fit',(bind('_mojolearn_density'),a,arg(2)),('_mojolearn_density',))


def _mixture(add, meta):
    # glue: import-time plan rows of mixture's GaussianMixture.
    from . import mixture as mix
    add('fit_gaussian_mixture',mix.GaussianMixture,'gmm_fit','family_mix_gmm_fit',
        (bind('_mojolearn_mixture'),bind('_mojolearn_x_cluster'),a),('_mojolearn_mixture','_mojolearn_x_cluster','_mojolearn'),check='matrix')
    add('predict_gaussian_mixture',mix.GaussianMixture,'gmm_predict',
        {name:'family_mix_gmm_'+name for name in ('predict','predict_proba','score_samples')},  # glue: fixed output ABI names
        (bind('_mojolearn_mixture'),a),('_mojolearn_mixture',),method_arg=2,check='gmm_predict',output='argument')


def _hdbscan(add, meta):
    # glue: import-time plan rows of hdbscan's HDBSCAN.
    from . import hdbscan as hdb
    add('fit_hdbscan',hdb.HDBSCAN,'hdbscan_fit','family_cfa_hdbscan_fit',(bind(hdb.HDBSCAN._BINDING),a),('_mojolearn_hdbscan','_mojolearn_solver'),check='matrix')


#: (modules that must be imported, plan rows): `_native_parallel_public.connect`.
FAMILIES = (
    (('cluster',), _kmeans),
    (('density',), _dbscan),
    (('mixture',), _mixture),
    (('hdbscan',), _hdbscan),
)
