# SPDX-License-Identifier: Apache-2.0
"""The tree ensembles' plans of the public multi-GPU drivers
(`parallel_ensemble`): gradient boosting, the isolation forest, and the forest
classes the pooled predictor snapshots. Each module's rows are connected by
`_native_parallel_public` once that module is imported; nothing here runs on
a call."""
from ._native_parallel_public import arg, const, _class

a, y = arg(0), arg(1)


def _boosting(add, meta):
    # glue: import-time plan rows of the boosting classes.
    from . import ensemble as ens, _gbdt_adapters as boost
    for cls,op,arity in ((ens.GradientBoosting,'trees_gbdt_fit',8),  # glue: fixed boosting public ABI arities
                        (boost.GradientBoostingClassifier,'trees_gbdt_adapter_classifier_fit',4),
                        (boost.GradientBoostingRegressor,'trees_gbdt_adapter_regressor_fit',4)):
        add('fit_boosting',cls,'gbdt_fit',op,(a,y,arg(3),arg(4),const(None),const(None),const(None),const(None))[:arity],
            ('_mojolearn_gbdt',),entry=ens._TREES if cls is ens.GradientBoosting else boost._TREES,
            owner=ens._TREES_CONTEXT if cls is ens.GradientBoosting else boost._TREES_CONTEXT)
    add('fit_ordered_rmse',ens.OrderedRMSE,'ordered_rmse_fit','trees_gbdt_ordered_fit',(a,y,arg(2),arg(4)),
        ('_mojolearn_gbdt',),entry=ens._TREES,owner=ens._TREES_CONTEXT)
    add('fit_feature_freq',ens.ExperimentalTwoLevelFeatureFreq,'gbdt_fit','trees_gbdt_feature_freq_fit',(a,y,arg(3)),
        ('_mojolearn_gbdt',),entry=ens._TREES,owner=ens._TREES_CONTEXT)


def _isolation_forest(add, meta):
    # glue: import-time plan rows of IsolationForest.
    from . import _iforest_impl as ifo
    add('fit_isolation_forest',ifo.IsolationForest,'iforest_fit','trees_iforest_fit',(a,const(None)),
        ('_mojolearn_iforest',),entry=ifo._TREES,owner=ifo._TREES_CONTEXT,check='iforest')
    add('score_isolation_forest',ifo.IsolationForest,'iforest_score',
        {'score_samples':'trees_iforest_score_samples','decision_function':'trees_iforest_decision_function','predict':'trees_iforest_predict'},
        (a,),('_mojolearn_iforest',),entry=ifo._TREES,owner=ifo._TREES_CONTEXT,method_arg=2,output='argument')


def _forests(add, meta):
    # glue: the forest classes the pooled predictor snapshots, and the tree
    # bindings it connects (no plan row: fit_forest is a shard driver).
    from . import randomforest as rf
    from .extratrees import ExtraTreesClassifier, ExtraTreesRegressor
    classes = meta['classes']
    forest_classes=(rf.RandomForestClassifier,rf.RandomForestRegressor,ExtraTreesClassifier,ExtraTreesRegressor)
    for cls in forest_classes:  # glue: native predictor snapshot layout
        classes[cls]=_class(cls)
    meta.update(forests=forest_classes,forest_classifier=(rf.RandomForestClassifier,ExtraTreesClassifier),
        trees_entry=rf._TREES,trees_context=rf._TREES_CONTEXT)
    return ('_mojolearn_rf','_mojolearn_trees')


#: (modules that must be imported, plan rows): `_native_parallel_public.connect`.
FAMILIES = (
    (('ensemble', '_gbdt_adapters'), _boosting),
    (('_iforest_impl',), _isolation_forest),
    (('randomforest', 'extratrees'), _forests),
)
