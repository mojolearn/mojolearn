"""Small array, scalar, random-stream and configuration endpoint checks."""
__mojolearn_user_boundary__ = True

import inspect
import struct
from ._verify_api import resolve, encode
from ._verify_api_metadata import factory

CLASSES = frozenset(('Array','ConstantKernel','RBF','Matern','WhiteKernel','TanimotoKernel','MinMaxKernel',
    'ParameterGrid','ParameterSampler','ConstantLR','WarmupLinearLR','WarmupCosineLR',
    'StepLR','ExponentialLR','OneCycleLR','Generator','BootstrapResult',
    'MonteCarloResult','PermutationTestResult','NonlinearMixedEffects'))
FUNCTIONS = frozenset(('gpu_arch_how','numeric_profile','numeric_profile_measured',
                      'numeric_profiles','set_numeric_mode','set_numeric_profile','require_identical',
                      'diffusion_pseudotime',
                      # lane scorecard-1 (2026-11-29): the scorecard and inference functions
                      'woe_binning','woe_transform','select_features_by_iv','scorecard_points','scorecard_score',
                      'population_stability_index','characteristic_stability_index','ks_2samp','scorecard_ks',
                      'logistic_inference'))
SCORECARD = frozenset(('woe_binning','woe_transform','select_features_by_iv','scorecard_points','scorecard_score',
                       'population_stability_index','characteristic_stability_index','ks_2samp','scorecard_ks',
                       'logistic_inference'))
# lane audit-verify (2026-11-29): single endpoints of classes whose other endpoints route elsewhere (their fit and
# fit_predict through the estimators, their parameters through the metadata). The wave added these TARGETS rows with
# no route (the estimators run only METHODS, which has no predict), so the capture skipped them; each is routed
# here by (class, method) alone, so no other endpoint of the class changes route.
METHOD_ROUTES = frozenset((('SelfOrganizingMap','predict'),('FlowSOM','predict'),
                           ('ImportedTreeModel','predict'),('ImportedTreeModel','close'),
                           ('TreeExplainer','shap_interaction_values')))


# lane audit-verify (2026-11-29): the wave's survival, image and pharmacometrics names, which had no TARGETS rows
# (survival-1/2/3, image-resample, nlme-sim-1, pk-ode-1). One small fixture each in `_wave_check`; KaplanMeierFitter
# and the two log-rank tests run on the host cores only (runner CPU_ONLY_CLASSES).
SURVIVAL = frozenset(('KaplanMeierFitter','CoxPHFitter','logrank_test','multivariate_logrank_test',
                      'concordance_index','concordance_index_censored','concordance_index_ipcw',
                      'cumulative_dynamic_auc','brier_score','integrated_brier_score'))
IMAGE = frozenset(('resize','rescale','zoom','map_coordinates','spline_filter','spline_filter1d',
                   'resample_to_spacing'))
PHARMACOMETRICS = frozenset(('vpc','npde','expm','expm_multiply'))
WAVE = SURVIVAL | IMAGE | PHARMACOMETRICS


def _wave_check(cls, public, name, method):
    """One WAVE endpoint: `cls` is the name resolved on the running side."""
    import numpy as np
    if name in SURVIVAL:
        # twelve subjects, tied times, a third censored; two covariates; a linear risk score and its curves
        dur = np.array([1, 2, 2, 3, 4, 4, 5, 6, 7, 8, 9, 10], np.float64)
        ev = np.array([1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1], np.float64)
        g = np.arange(12) % 2
        X = np.stack([np.linspace(-1.0, 1.0, 12), (np.arange(12) % 3 == 0).astype(np.float64)], axis=1)
        risk = np.round(0.75 * X[:, 0] + 0.25 * X[:, 1], 3)
        surv = (ev.astype(bool), dur)
        times = np.array([2.5, 5.0, 7.5])
        curves = np.ascontiguousarray(np.round(np.exp(-np.outer(np.exp(risk), times) / 10.0), 6))
        if name == 'KaplanMeierFitter':
            km = cls().fit(dur, ev)
            return [km.timeline_, km.survival_function_, km.confidence_interval_, km.survival_function_at_times(times)]
        if name == 'CoxPHFitter':
            c = cls(penalizer=0.1).fit(X, dur, ev)
            return [c.params_, c.baseline_cumulative_hazard_, float(c.log_likelihood_), c.predict_partial_hazard(X)]
        if name == 'logrank_test':
            r = cls(dur[g == 0], dur[g == 1], ev[g == 0], ev[g == 1])
            return [float(r.test_statistic), float(r.p_value)]
        if name == 'multivariate_logrank_test':
            r = cls(dur, np.arange(12) % 3, ev)
            return [float(r.test_statistic), float(r.p_value), int(r.degrees_of_freedom)]
        if name == 'concordance_index':
            return float(cls(dur, -risk, ev))
        if name == 'concordance_index_censored':
            return [np.asarray(v) for v in cls(ev.astype(bool), dur, risk)]
        if name == 'concordance_index_ipcw':
            return [np.asarray(v) for v in cls(surv, surv, risk, tau=8.0)]
        if name == 'cumulative_dynamic_auc':
            return [np.asarray(v) for v in cls(surv, surv, risk, times)]
        if name == 'brier_score':
            return [np.asarray(v) for v in cls(surv, surv, curves, times)]
        return float(cls(surv, surv, curves, times))
    if name in IMAGE:
        # a 4 x 5 ramp (a 1 x 3 x 4 x 4 channel-first volume for the spacing resample)
        im = np.ascontiguousarray(np.arange(20, dtype=np.float32).reshape(4, 5) / np.float32(8))
        if name == 'resize':
            return cls(im, (6, 7))
        if name == 'rescale':
            return cls(im, 1.5)
        if name == 'zoom':
            return cls(im, 1.5)
        if name == 'map_coordinates':
            return cls(im, np.array([[0.5, 1.5, 2.25], [0.5, 2.5, 3.75]], np.float32))
        if name in ('spline_filter', 'spline_filter1d'):
            return cls(im)
        vol = np.ascontiguousarray(np.arange(48, dtype=np.float32).reshape(1, 3, 4, 4) / np.float32(16))
        return cls(vol, (2.0, 1.0, 1.0), (1.0, 1.0, 1.0), channel_axis=0)
    # pharmacometrics: four subjects of four times, ten replicates; a 2 x 2 rate matrix
    if name == 'vpc':
        t = np.ascontiguousarray(np.tile(np.arange(1, 5, dtype=np.float32), 4))
        pred = np.ascontiguousarray(np.float32(2) + np.float32(4) / t)
        obs = np.ascontiguousarray(pred * (np.float32(1) + np.float32(0.3) * np.sin(np.arange(16, dtype=np.float32))))
        sim = np.ascontiguousarray(pred[None, :] * (np.float32(1) + np.float32(0.3) * np.sin(
            np.arange(160, dtype=np.float32).reshape(10, 16) * np.float32(0.7))))
        out = cls(t, obs, sim, bins=2)
        return [out['bin_edges'], out['obs_quantiles'], out['sim_quantiles']]
    if name == 'npde':
        ids = np.ascontiguousarray(np.repeat(np.arange(4, dtype=np.int32), 3))
        # integer-hash values (full-rank per-subject covariances: a sinusoid's columns would span two dimensions)
        sim = np.ascontiguousarray((((np.arange(240) * 7919) % 241).astype(np.float32) / np.float32(241)
                                    - np.float32(0.5)).reshape(20, 12))
        obs = np.ascontiguousarray(((np.arange(12) * 104729) % 97).astype(np.float32) / np.float32(97)
                                   - np.float32(0.5))
        out = cls(obs, sim, ids)
        return [out['npde'], out['npd']]
    A = np.array([[-0.5, 0.25], [0.125, -0.25]], np.float32)
    if name == 'expm':
        return cls(A)
    return cls(A, np.array([1.0, 0.5], np.float32))


def _method_route_check(public, name, method):
    """One METHOD_ROUTES endpoint on the fixture its class's other endpoints use."""
    import numpy as np
    if name in ('SelfOrganizingMap', 'FlowSOM'):
        # the estimators' eight rows and 2 x 2 map (their fit / fit_predict endpoints, _verify_api_estimators)
        from ._verify_api_estimators import dataset
        X = dataset(public)[0]
        kw = dict(xdim=2, ydim=2, rlen=2)
        if name == 'FlowSOM':
            kw.update(n_clusters=2, H=5, resample_proportion=0.75)
        return factory(public, **kw).fit(X).predict(X)
    # the metadata's four rows of two columns: TreeExplainer over a depth-1 tree fitted on them, ImportedTreeModel
    # over its one-split XGBoost JSON model (_verify_api_metadata.factory)
    X = np.array([[.125, .25], [.25, .5], [.5, .125], [.75, .5]], np.float32)
    obj = factory(public)
    if name == 'TreeExplainer':
        return obj.shap_interaction_values(X)
    if method == 'predict':
        return obj.predict(X)
    obj.close()
    try:
        obj.predict(X)
    except RuntimeError:
        return {'closed_predict_refused': True}
    raise AssertionError('ImportedTreeModel.predict ran after close')


def _scorecard_check(ml, name):
    """Lane scorecard-1: each function once on a small fixed fixture (200 rows, 2 features)."""
    import numpy as np
    i = np.arange(200, dtype=np.float32)
    X = np.ascontiguousarray(np.stack([np.sin(i * np.float32(0.37)), np.cos(i * np.float32(0.11))], axis=1)
                             .astype(np.float32))
    y = ((X[:, 0] + np.float32(0.5) * X[:, 1]) > np.float32(0.1)).astype(np.int64)
    y[::7] = 1 - y[::7]
    if name == 'logistic_inference':
        clf = ml.LogisticRegression(penalty=None).fit(X, y)
        r = ml.logistic_inference(clf, X, y)
        return {'params': r.params, 'bse': r.bse, 'pvalues': r.pvalues, 'llf': r.llf}
    if name == 'ks_2samp':
        r = ml.ks_2samp(X[:120, 0].copy(), X[120:, 0].copy())
        return {'statistic': r.statistic, 'pvalue': r.pvalue, 'statistic_location': r.statistic_location,
                'statistic_sign': r.statistic_sign}
    if name == 'scorecard_ks':
        r = ml.scorecard_ks(y, X[:, 0].copy())
        return {'statistic': r['statistic'], 'pvalue': r['pvalue'], 'threshold': r['threshold']}
    if name in ('population_stability_index', 'characteristic_stability_index'):
        if name == 'population_stability_index':
            r = ml.population_stability_index(X[:120, 0].copy(), X[120:, 0].copy(), bins=5)
            return {'psi': r['psi'], 'contribution': r['contribution']}
        r = ml.characteristic_stability_index(X[:120].copy(), X[120:].copy(), bins=5)
        return {'csi': r['csi']}
    bn = ml.woe_binning(X, y, max_n_prebins=8)
    if name == 'woe_binning':
        return {'n_bins': bn['n_bins'], 'woe': bn['woe'], 'total_iv': bn['total_iv']}
    if name == 'woe_transform':
        return ml.woe_transform(X, bn)
    if name == 'select_features_by_iv':
        return ml.select_features_by_iv(bn, min_iv=0.0)
    card = ml.scorecard_points(bn, [-1.0, -0.5], 0.25, scaling_method='pdo_odds')
    if name == 'scorecard_points':
        return {'points': card['points'], 'factor': card['factor'], 'offset': card['offset']}
    return ml.scorecard_score(X, bn, card)


def applicable(public, method):
    return (public.rsplit('.',1)[-1] in CLASSES|FUNCTIONS|WAVE or method=='get_n_splits'
            or (public.rsplit('.',1)[-1], method) in METHOD_ROUTES)


def check(public, method):
    import numpy as np
    from ._verify_api import package
    ml = package()
    cls = resolve(public)
    name = public.rsplit('.',1)[-1]
    if name=='Array':
        a=ml.Array.from_list([[.25,.5],[.75,1]],dtype='<f4')
        if method=='from_list': return ml.Array.from_list([[.125,.375]],dtype='<f4')
        if method=='__array__': return a.__array__()
        if method=='__array_interface__:get':
            view=a.__array_interface__
            assert view['shape']==(2,2) and view['typestr']=='<f4' and view['data'][0]>0
            return {'shape':view['shape'],'typestr':view['typestr'],'values':np.asarray(a)}
        if method=='__buffer__':
            view=a.__buffer__(0)
            assert view.shape==(2,2)
            return {'shape':view.shape,'format':view.format,'bytes':view.tobytes()}
        if method=='__bool__': return ml.Array.from_list([.25],dtype='<f4').__bool__()
        if method=='__getitem__': return a.__getitem__((slice(None),1))
        if method=='__iter__': return list(a.__iter__())
        if method=='__len__': return a.__len__()
        if method in ('__eq__','__ne__'): return getattr(a,method)(a)
        if method=='__reduce__':
            # (copyreg.__newobj__, (cls,), state): the state goes to __setstate__, as pickle does
            reducer,args,*state=a.__reduce__(); restored=reducer(*args)
            if state and state[0] is not None: restored.__setstate__(state[0])
            assert a.tobytes()==restored.tobytes()
            return restored
        if method=='flags:get': return a.flags
        return getattr(a,method)()
    if name in ('ConstantKernel','RBF','Matern','WhiteKernel','TanimotoKernel','MinMaxKernel'):
        kernel=cls()
        if method in ('__add__','__mul__'):
            combined=getattr(kernel,method)(ml.RBF(.5))
            x=np.array([[.125],[.5]],np.float32)
            m=ml.GaussianProcessRegressor(kernel=combined,optimizer=None)
            m.fit(x,np.array([.25,.75],np.float32))
            return m.predict(x)
        return getattr(kernel,method.split(':')[0])
    if method=='get_n_splits':
        splitter=factory(public,**({'test_size':.5} if public.endswith('StratifiedShuffleSplit') else {}))
        x=np.arange(16,dtype=np.float32).reshape(8,2); y=np.arange(8)%2; groups=np.arange(8)//2
        count=splitter.get_n_splits(x,y,groups)
        splits=list(splitter.split(x,y,groups))
        assert count==len(splits)
        return count
    if name in ('ParameterGrid','ParameterSampler'):
        obj=cls({'alpha':[.25,.5]}) if name=='ParameterGrid' else cls({'alpha':[.25,.5]},n_iter=2,random_state=7)
        if method=='__iter__':return list(obj.__iter__())
        if method=='__len__':return obj.__len__()
        return obj.__getitem__(0)
    if name=='Generator':
        gen=cls(7,numeric_mode='identical')
        if method=='next_stream':return gen.next_stream()
        if method=='dropout_backward':
            _, key=gen.dropout(np.ones((2,2),np.float32),.25)
            return gen.dropout_backward(np.ones((2,2),np.float32),key)
        kwargs={}
        if name.startswith('kaiming') or method.startswith('kaiming'):kwargs={'fan_in':2}
        if method.startswith('xavier'):kwargs={'fan_in':2,'fan_out':2}
        return getattr(gen,method)((2,2),**kwargs)
    if name in ('ConstantLR','WarmupLinearLR','WarmupCosineLR'):
        obj=cls(.125,warmup_steps=1,total_steps=3,min_lr=.03125)
        if method=='from_config':
            restored=cls.from_config(obj.config())
            return [restored.lr_at(t) for t in (1,2,3)]
        if method=='config':return obj.config()
        return [getattr(obj,method)(t) for t in (1,2,3)]
    if name in ('StepLR','ExponentialLR','OneCycleLR'):
        sig=inspect.signature(cls)
        values={'lr':.125,'base_lr':.125,'initial_lr':.125,'max_lr':.125,'step_size':2,'gamma':.5,'total_steps':4}
        kwargs={k:v for k,v in values.items() if k in sig.parameters}
        obj=cls(**kwargs)
        return [obj.lr_at(t) for t in (1,2,3)]
    if name in ('BootstrapResult','PermutationTestResult','MonteCarloResult'):
        if name == 'BootstrapResult':
            dist = np.array([.75, .25], np.float32)
            obj = cls(.55, dist, dist[::-1].copy(), .18, .25, .75, 0, 1)
            return [obj.point_estimate, obj.distribution, obj.sorted_distribution,
                    obj.standard_error, tuple(obj.confidence_interval), obj.order_low, obj.order_high]
        if name == 'PermutationTestResult':
            obj = cls(.625, np.array([.25, .5, .75], np.float32), .375, 2, 1)
            return [obj.statistic, obj.null_distribution, obj.pvalue, obj.count_less, obj.count_greater]
        obj = cls(.75, .375, 2., .625)
        return [obj.integral, obj.mean, obj.volume, obj.closed_form]
    if name=='set_numeric_mode':
        before=ml.runtime_report()['default_mode']
        try:
            result=cls('identical');assert ml.runtime_report()['default_mode']=='identical'
            try:cls('deterministic')
            except ValueError:pass
            else:raise AssertionError('retired mode must be refused')
            return {'identical_selected':True,'retired_refused':True}
        finally:cls(before)
    if name=='require_identical':
        cls();return {'identical_accepted':True}
    if name=='gpu_arch_how':
        result=cls();assert isinstance(result,(str,type(None)))
        return {'route_type_valid':True}
    if name=='set_numeric_profile':
        before=ml.numeric_profile()
        try:
            cls(before)
            try:cls('invalid_verifier_profile')
            except ValueError:pass
            else:raise AssertionError('unknown profile must be refused')
            return ml.numeric_profile()
        finally:cls(before)
    if name=='numeric_profile_measured':return cls(ml.numeric_profile())
    if name=='diffusion_pseudotime':
        # lane sc-dpt-1: the path map of the DiffusionMap.pseudotime endpoint, from the other end, one component
        from ._verify_api_estimators import dpt_path_map
        return cls(dpt_path_map(resolve('mojolearn.manifold.DiffusionMap')(n_comps=2)),3,n_dcs=1)
    if name in SCORECARD:return _scorecard_check(ml,name)
    if (name, method) in METHOD_ROUTES:return _method_route_check(public,name,method)
    if name in WAVE:return _wave_check(cls,public,name,method)
    if name in FUNCTIONS:return cls()
    if name=='NonlinearMixedEffects':
        # lane nlme-1 (tested after every existing name): four subjects, one IV bolus and three observations each,
        # observations simulated by the estimator from a fixed seed; FOCEI capped at three outer iterations, no
        # covariance step
        ids=np.repeat(np.arange(1,5),4).astype(np.float32)
        t=np.tile(np.array([0,1,4,8],np.float32),4)
        amt=np.where(t==0,100,0).astype(np.float32)
        m=cls(theta=[2.0,20.0],omega=[0.09,0.04],sigma=[0.01],max_iter=3,covariance=False)
        dv=m.simulate(ids,t,AMT=amt,seed=3)
        if method=='simulate':return dv
        m.fit(ids,t,dv,AMT=amt)
        if method=='fit':return [m.theta_,m.omega_,m.sigma_,m.ofv_,m.eta_]
        return m.predict(ids,t,AMT=amt)
    raise ValueError('unimplemented utility fixture: '+public+'.'+method)


def utility_checks(recorder, rows):
    for row in rows:
        recorder.check(row['endpoint'],lambda r=row:check(r['public'],r['op']))
