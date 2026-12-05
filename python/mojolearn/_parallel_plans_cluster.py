# SPDX-License-Identifier: Apache-2.0
"""The clustering estimators' plans of the public multi-GPU drivers
(`parallel_classical`): KMeans, DBSCAN, GaussianMixture and HDBSCAN. Each
module's rows are connected by `_native_parallel_public` once that module is
imported; nothing here runs on a call."""
from ._native_parallel_public import arg, bind, const

a, y = arg(0), arg(1)


def _kmeans(add, meta):
    # glue: import-time plan rows of cluster's KMeans.
    from . import cluster as cl
    add('fit_kmeans',cl.KMeans,'kmeans_fit','family_kmeans_fit',(bind(cl.KMeans._BINDING),a,arg(2)),
        ('_mojolearn','_mojolearn_x_cluster'),check='kmeans')


def _dbscan(add, meta):
    # glue: import-time plan rows of density's DBSCAN.
    from . import density as den
    # DBSCAN.fit's own operation (X, y, sample_weight): one path with the public method (lane MG2).
    add('fit_dbscan',den.DBSCAN,'dbscan_fit','family_density_dbscan_fit',(a,const(None),arg(2)),('_mojolearn_density',))


def _mixture(add, meta):
    # glue: import-time plan rows of mixture's GaussianMixture.
    from . import mixture as mix
    # GaussianMixture's own public operations (fit: (X, y); queries: (X,)): one path with the public methods
    # (lane MG2). They admit X and refuse an unfitted model themselves, so the driver no longer does (its
    # 'matrix' / 'gmm_predict' checks were removed with the plain second doors they served).
    add('fit_gaussian_mixture',mix.GaussianMixture,'gmm_fit','family_mix_gmm_public_fit',
        (a,const(None)),('_mojolearn_mixture','_mojolearn_x_cluster','_mojolearn'))
    add('predict_gaussian_mixture',mix.GaussianMixture,'gmm_predict',
        {name:'family_mix_gmm_public_'+name for name in ('predict','predict_proba','score_samples')},  # glue: fixed output ABI names
        (a,),('_mojolearn_mixture',),method_arg=2,output='argument')


def _hdbscan(add, meta):
    # glue: import-time plan rows of hdbscan's HDBSCAN.
    from . import hdbscan as hdb
    # HDBSCAN.fit's own operation (X, y): one path with the public method, which admits X itself (lane MG2).
    add('fit_hdbscan',hdb.HDBSCAN,'hdbscan_fit','family_hdbscan_public_fit',(a,const(None)),('_mojolearn_hdbscan','_mojolearn_solver'))


#: (modules that must be imported, plan rows): `_native_parallel_public.connect`.
FAMILIES = (
    (('cluster',), _kmeans),
    (('density',), _dbscan),
    (('mixture',), _mixture),
    (('hdbscan',), _hdbscan),
)
