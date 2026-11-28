# SPDX-License-Identifier: Apache-2.0
"""The decompositions' plans of the public multi-GPU drivers
(`parallel_classical.fit_gram_estimator`): PCA and TruncatedSVD as Gram owners,
and the classes the Gram check reads. Connected by `_native_parallel_public`
once `decomposition` is imported; nothing here runs on a call."""
from ._native_parallel_public import arg

a, y = arg(0), arg(1)


def _decomposition(add, meta):
    # glue: import-time plan rows of decomposition's classes.
    from . import decomposition as dec
    for cls, entry, op, owner, arity in (  # glue: fixed Gram owner alternatives
        (dec.PCA,dec._PCA_ENTRY,'fit',dec._PCA_CONTEXT,2),
        (dec.TruncatedSVD,dec._TSVD_ENTRY,'fit',dec._TSVD_CONTEXT,2),
    ):
        add('fit_gram_estimator',cls,'gram_fit',op,(a,y,arg(3))[:arity],
            ('_mojolearn_estimators','_mojolearn_x_linear','_mojolearn_x_decomp'),entry=entry,owner=owner,check='gram',
            error='fit_gram_estimator requires LinearRegression, Ridge, PCA or TruncatedSVD')
    meta.update(pca=dec.PCA,dense_solvers=tuple(dec.PCA._DENSE_SOLVERS),decompositions=(dec.PCA,dec.TruncatedSVD))


#: (modules that must be imported, plan rows): `_native_parallel_public.connect`.
FAMILIES = (
    (('decomposition',), _decomposition),
)
