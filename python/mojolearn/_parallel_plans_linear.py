# SPDX-License-Identifier: Apache-2.0
"""The linear models' plans of the public multi-GPU drivers (`parallel_classical`):
LogisticRegression, the Gram owners LinearRegression and Ridge, and the
coordinate-descent Lasso and ElasticNet. Connected by `_native_parallel_public`
once the defining module is imported; nothing here runs on a call."""
from ._native_parallel_public import arg, const

a, y = arg(0), arg(1)


def _linear_model(add, meta):
    # glue: import-time plan rows of linear_model's classes.
    from . import linear_model as lm
    add('fit_logistic', lm.LogisticRegression, 'glm_fit', 'fit', (a,y,const(None)), ('_mojolearn_estimators',), entry=lm._LR_CALL, owner=lm._LR_CONTEXT)
    for cls, entry, op, owner, arity in (  # glue: fixed Gram owner alternatives
        (lm.LinearRegression,lm._native_classical,'ols_fit',lm._CLASSICAL,3),
        (lm.Ridge,lm._native_classical,'ridge_fit',lm._CLASSICAL,3),
    ):
        # The bindings of the two estimators' routes: LinearRegression's TSQR table is the x_linear image's
        # (lane untangle-loads-2, 2026-12-02; `_mojolearn_x_decomp` was listed for it).
        add('fit_gram_estimator',cls,'gram_fit',op,(a,y,arg(3))[:arity],
            ('_mojolearn_estimators','_mojolearn_x_linear'),entry=entry,owner=owner,check='gram',
            error='fit_gram_estimator requires LinearRegression, Ridge, PCA or TruncatedSVD')


def _coordinate_descent(add, meta):
    # glue: import-time plan rows of the coordinate-descent classes.
    from . import _solver_impl as cd
    for cls in (cd.Lasso,cd.ElasticNet):  # glue: the fixed coordinate-descent classes
        add('fit_coordinate_descent',cls,'solver_fit','cd_fit',(a,y,const(None)),('_mojolearn_solver',),entry=cd._CD_CALL,owner=cd._CD_CONTEXT,mode='default')


#: (modules that must be imported, plan rows): `_native_parallel_public.connect`.
FAMILIES = (
    (('linear_model',), _linear_model),
    (('_solver_impl',), _coordinate_descent),
)
