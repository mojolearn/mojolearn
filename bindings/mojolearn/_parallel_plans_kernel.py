# SPDX-License-Identifier: Apache-2.0
"""The kernel estimators' plans of the public multi-GPU drivers
(`parallel_classical`): SVC and SVR, GaussianProcessRegressor, KernelRidge,
Nystroem and RBFSampler. Each module's rows are connected by
`_native_parallel_public` once that module is imported; nothing here runs on
a call."""
from ._native_parallel_public import arg, const, bind

a, y = arg(0), arg(1)


def _svm(add, meta):
    # glue: import-time plan rows of the SVM classes.
    from . import _svm_impl as svm
    for cls,prefix in ((svm.SVC,'svc'),(svm.SVR,'svr')):  # glue: fixed SVM owner operations
        add('fit_svm',cls,'svm_fit','family_svc_'+prefix+'_fit',(bind(svm._EXT_NAME),a,y,arg(3)),(svm._EXT_NAME,))
        choices={'predict':'family_svc_'+prefix+'_predict'}
        if cls is svm.SVC:
            choices['decision_function']='family_svc_svc_decision'
        add('predict_svm',cls,'svm_predict',choices,(bind(svm._EXT_NAME),a),(svm._EXT_NAME,),method_arg=2,output='argument')


def _gaussian_process(add, meta):
    # glue: import-time plan rows of GaussianProcessRegressor.
    from . import _gp_impl as gp
    add('fit_gaussian_process',gp.GaussianProcessRegressor,'gp_fit','family_gp_gpr_fit',(bind('_mojolearn_gp'),a,y),('_mojolearn_gp',))
    add('predict_gaussian_process',gp.GaussianProcessRegressor,'gp_predict','family_gp_gpr_predict',
        (bind('_mojolearn_gp'),a,arg(2),const(False)),('_mojolearn_gp',),check='posterior',output='predict')


def _kernel_methods(add, meta):
    # glue: import-time plan rows of the kernel methods; RBFSampler's shard
    # route reads its class from the shard owner's tables.
    from . import kernel_methods as km
    from . import _native_parallel_shard as shard
    from . import _native_family_bridge
    # The direct route passes `family_km_par_*` through the family entry: its
    # door (kernel_methods' own import connects it too; named here so the
    # parallel route does not depend on that, lane family-door-1).
    _native_family_bridge.connect("kernel")
    for cls in (km.KernelRidge,km.Nystroem):  # glue: fixed kernel-method operations
        add('fit_kernel_method',cls,None,'family_km_par_fit',(bind(cls._BINDING),a,y,arg(2)),(),mode=None,route='direct')
        add('apply_kernel_method',cls,None,'family_km_par_apply',(bind(cls._BINDING),a,arg(1)),(),mode=None,route='direct',output='predict' if cls is km.KernelRidge else 'transform')
    add('transform_rbf_sampler',km.RBFSampler,None,'transform_rbf_sampler',
        (('model',),a,arg(1),arg(2),bind(km.RBFSampler._BINDING)),(),mode=None,route='shard',output='transform')
    # RBFSampler's shard rows run on the kernel-methods image, connected here (lane untangle-bridges-2: it was the
    # shared shard module's, which every driver's lane loaded).
    shard.register(rbf_class=km.RBFSampler, worker_bindings={"_mojolearn_kernel_methods": shard._connect_binding(
        "_mojolearn_kernel_methods", ("rbf_sampler_transform",), ("kernel_methods_numeric_mode",))})


#: (modules that must be imported, plan rows): `_native_parallel_public.connect`.
FAMILIES = (
    (('_svm_impl',), _svm),
    (('_gp_impl',), _gaussian_process),
    (('kernel_methods',), _kernel_methods),
)
