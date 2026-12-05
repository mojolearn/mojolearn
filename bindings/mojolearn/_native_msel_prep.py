# SPDX-License-Identifier: Apache-2.0
"""Import-time native plans for estimators composed by RFE and IterativeImputer."""


def connect(context, register, registry):
    # glue: fixed owner ABIs and constructor metadata, resolved once at import.
    # No signature inspection, binding lookup or Python constructor runs inside
    # a composed estimator operation.
    # Re-run when a family loads (lane lazy-family-import, 2026-11-12): each
    # block registers the classes of a LOADED family once (`add` keeps an
    # already registered plan); no family is imported here.
    import inspect
    import sys

    def loaded(name):
        return sys.modules.get(__package__ + '.' + name)

    linear, cd, svm, linear_svm = loaded('_expansion_linear'), loaded('_solver_impl'), loaded('_svm_impl'), loaded('svm')
    gp, km, neighbors, linear_model = loaded('_gp_impl'), loaded('kernel_methods'), loaded('neighbors'), loaded('linear_model')
    trees, ms, metrics = loaded('_expansion_trees'), loaded('model_selection'), loaded('_metrics_impl')
    cluster, mixture, decomposition = loaded('cluster'), loaded('mixture'), loaded('decomposition')
    xcluster, spectral = loaded('_expansion_cluster'), loaded('_spectral_impl')
    # The decomposition classes live one module per native owner (lane py-algo-b3, 2026-11-28).
    ipca, downer, dl, mani = loaded('_decomp_ipca'), loaded('_decomp_owner'), loaded('_decomp_dl'), loaded('_decomp_manifold')

    arg = lambda n: ('arg', n)
    constant = lambda value: ('constant', value)
    keyword = lambda name, default=None: ('keyword', name, default)
    binding = lambda name: ('binding', name)

    def add(cls, entry, owner, methods, *, initial=None, parameters=None, init=None):
        # glue: constructor names are copied from the exact built-in class.
        if cls in registry:
            return registry[cls]  # connected when its family first loaded
        names = tuple(inspect.signature(cls).parameters) if parameters is None else parameters
        register(cls, entry, owner, names, init, methods)
        plan = registry[cls]
        plan['initial_fields'] = {} if initial is None else initial
        plan['keywords'] = {
            name: tuple(item[1] for item in recipe if item[0] == 'keyword')  # glue: fixed ABI metadata connected once during package import
            for name, (_, recipe) in methods.items()  # glue: fixed ABI metadata connected once during package import
        }
        return plan

    # Restore every linear expansion that accepts a matrix and exposes a
    # supervised fit. IsotonicRegression accepts a vector, so was never a
    # supported RFE/IterativeImputer estimator; SGDOneClassSVM has no target.
    if linear is not None:
        for name, fit, classifier, weighted in (  # glue: fixed ABI metadata connected once during package import
            ('SGDClassifier', 'fit_sgd_classifier', True, True),
            ('SGDRegressor', 'fit_sgd_regressor', False, True),
            ('PoissonRegressor', 'fit_glm', False, True),
            ('GammaRegressor', 'fit_glm', False, True),
            ('TweedieRegressor', 'fit_glm', False, True),
            ('HuberRegressor', 'fit_huber', False, True),
            ('BayesianRidge', 'fit_bayes', False, True),
            ('ARDRegression', 'fit_ard', False, False),
            ('Lars', 'fit_lars', False, False),
            ('LassoLars', 'fit_lasso_lars', False, False),
            ('QuantileRegressor', 'fit_quantile', False, True),
            ('Perceptron', 'fit_perceptron', True, True),
            ('PassiveAggressiveClassifier', 'fit_pa_classifier', True, False),
            ('PassiveAggressiveRegressor', 'fit_pa_regressor', False, False),
            ('RidgeClassifier', 'fit_ridge_classifier', True, True),
            ('RidgeCV', 'fit_ridge_cv', False, True),
            ('LassoCV', 'fit_lasso_cv', False, True),
            ('ElasticNetCV', 'fit_elastic_net_cv', False, True),
            ('LogisticRegressionCV', 'fit_logistic_cv', True, True),
        ):
            methods = {
                'fit': (fit, (arg(0), arg(1)) + ((keyword('sample_weight'),) if weighted else ())),
                'predict': ('classifier_predict' if classifier else 'regressor_predict', (arg(0),)),
                'score': ('classifier_score' if classifier else 'regressor_score', (arg(0), arg(1))),
            }
            if classifier:
                methods['decision_function'] = ('decision_function', (arg(0),))
            if name in ('BayesianRidge', 'ARDRegression'):
                # predict(X, return_std=True): the (mean, std) pair (bindings/x_linear_native_door.mojo)
                methods['predict_std'] = ('regressor_predict', (arg(0), constant(True)))
            if name in ('SGDClassifier', 'LogisticRegressionCV'):
                methods['predict_proba'] = ('sgd_predict_proba' if name == 'SGDClassifier' else 'lrcv_predict_proba', (arg(0),))
            plan = add(getattr(linear, name), linear._XL_CALL, linear._XL_CONTEXT, methods)
            if not classifier:
                # A compiled caller that reads float32 words (an explainer, a meta
                # estimator, a native scorer) takes the kernel's float32 output, as
                # Ridge and LinearRegression's 'predict_score'; the public predict
                # still returns float64.
                plan['scorer_predict_operation'] = 'regressor_predict_score'

    if cd is not None:
        for cls in (cd.ElasticNet, cd.Lasso):  # glue: fixed ABI metadata connected once during package import
            add(cls, cd._CD_CALL, cd._CD_CONTEXT, {
                'fit': ('cd_fit', (arg(0), arg(1), keyword('sample_weight'))),
                'predict': ('cd_predict', (arg(0),)),
                'score': ('cd_score', (arg(0), arg(1))),
            }, initial={'l1_ratio': 1.0} if cls is cd.Lasso else None)

    if linear_model is not None:
        add(linear_model.QNRegressor, linear_model._QN_CALL, linear_model._QN_CONTEXT, {
            'fit': ('fit', (arg(0), arg(1), keyword('sample_weight'))),
            'predict': ('predict', (arg(0),)),
            'score': ('score', (arg(0), arg(1))),
        })

    if trees is not None:
        for name in ('BaggingClassifier', 'BaggingRegressor', 'AdaBoostClassifier', 'AdaBoostRegressor',  # glue: fixed ABI metadata connected once during package import
                     'DARTClassifier', 'DARTRegressor'):
            methods = {
                'fit': ('trees_boost_fit', (arg(0), arg(1), constant(None) if name.startswith('DART') else keyword('sample_weight'))),
                'predict': ('trees_boost_predict', (arg(0),)),
                'score': ('trees_boost_score', (arg(0), arg(1), constant(None))),
            }
            if name.endswith('Classifier'):
                methods['predict_proba'] = ('trees_boost_predict_proba', (arg(0),))
            if name == 'AdaBoostClassifier':
                methods['decision_function'] = ('trees_boost_decision_function', (arg(0),))
            add(getattr(trees, name), trees._TREES, trees._TREES_CONTEXT, methods)

    # The public SVM/kernel-method doors admit their import-connected binding
    # inside the shared native provider. Composed calls use the same None slot,
    # so replaced bindings and operation metadata follow that admission too.
    if svm is not None:
        for cls, prefix in ((svm.SVC, 'svc'), (svm.SVR, 'svr')):  # glue: fixed ABI metadata connected once during package import
            native = constant(None)
            methods = {
                'fit': ('family_svc_' + prefix + '_fit', (native, arg(0), arg(1), keyword('sample_weight'))),
                'predict': ('family_svc_' + prefix + '_predict', (native, arg(0))),
                'score': ('family_svc_' + prefix + '_score', (native, arg(0), arg(1))),
                'coef_': ('family_svc_' + prefix + '_coef', (native,)),
            }
            if cls is svm.SVC:
                methods.update(decision_function=('family_svc_svc_decision', (native, arg(0))),
                               predict_proba=('family_svc_svc_proba', (native, arg(0))))
            add(cls, svm._NATIVE, svm._NATIVE_CONTEXT, methods)

    if linear_svm is not None:
        for cls, prefix in ((linear_svm.LinearSVC, 'svc'), (linear_svm.LinearSVR, 'svr')):  # glue: fixed ABI metadata connected once during package import
            native = constant(None)
            methods = {
                'fit': ('family_svc_linear_' + prefix + '_fit', (native, arg(0), arg(1), keyword('sample_weight'))),
                'predict': ('family_svc_linear_svc_predict' if prefix == 'svc' else 'family_svm_linear_svr_predict', (native, arg(0))),
                'score': ('family_svc_linear_' + prefix + '_score', (native, arg(0), arg(1))),
            }
            if prefix == 'svc':
                methods['decision_function'] = ('family_svm_linear_svc_decision', (native, arg(0)))
            add(cls, linear_svm._NATIVE, linear_svm._NATIVE_CONTEXT, methods)

    # The public operations' None binding (bindings/gp_native_pack.mojo `gp_operation`: the public sentinel), as
    # GaussianProcessClassifier's schema below: the door resolves the estimator's device route and packs the public
    # output. A pinned GP binding ran a device="cpu" GPR of a search or a cross-validation on the
    # process's GPU image and returned the float32 internal mean from GridSearchCV.predict where
    # best_estimator_.predict returns float64 (proving suite, 2026-11-22).
    native = constant(None)
    if gp is not None:
        add(gp.GaussianProcessRegressor, gp._NATIVE, gp._NATIVE_CONTEXT, {
            'fit': ('family_gp_gpr_fit', (native, arg(0), arg(1))),
            'predict': ('family_gp_gpr_predict', (native, arg(0), constant(False), constant(False))),
            'predict_std': ('family_gp_gpr_predict', (native, arg(0), constant(True), constant(False))),
            'score': ('family_gp_gpr_score', (native, arg(0), arg(1))),
        })
        # Kernel objects are immutable constructor specifications copied through
        # native instance dictionaries, never _nodes/_replace/deepcopy callbacks.
        for cls, names in (  # glue: fixed ABI metadata connected once during package import
            (gp.ConstantKernel, ('constant_value', 'constant_value_bounds')),
            (gp.WhiteKernel, ('noise_level', 'noise_level_bounds')),
            (gp.RBF, ('length_scale', 'length_scale_bounds')),
            (gp.Matern, ('length_scale', 'length_scale_bounds', 'nu')),
            (gp.TanimotoKernel, ('variance', 'variance_bounds')),  # lane chem-graph-4
            (gp.MinMaxKernel, ('variance', 'variance_bounds')),
            (gp._Combined, ('a', 'b', 'op', 'sym')),
            (gp._SavedKernel, ('_SavedKernel__nodes',)),
        ):
            add(cls, gp._NATIVE, gp._NATIVE_CONTEXT, {}, parameters=names)

    native = constant(None)
    if km is not None:
        add(km.KernelRidge, km._NATIVE, km._NATIVE_CONTEXT, {
            'fit': ('family_km_krr_fit', (native, arg(0), arg(1), keyword('sample_weight'))),
            'predict': ('family_km_krr_predict', (native, arg(0))),
            # args[4] is not read: the door scores on the score binding (lane untangle-bridges, 2026-12-02)
            'score': ('family_km_krr_score', (native, arg(0), arg(1), constant(None), constant(None))),
    })
    if neighbors is not None:
        for cls, prefix in ((neighbors.KNeighborsClassifier, 'clf'), (neighbors.KNeighborsRegressor, 'reg')):  # glue: fixed ABI metadata connected once during package import
            methods = {
                # the x_neighbors binding's name is the neighbors module's (`_XN`): this hub file, which every
                # family's pass reaches, names no cluster binding (lane untangle-bridges-2, 2026-12-02)
                'fit': ('family_xn_knn_' + prefix + '_fit', (binding(neighbors._XN), arg(0), arg(1))),
                'predict': ('family_xn_knn_' + prefix + '_predict', (binding('_mojolearn'), arg(0))),
                # The regressor's score takes a fifth argument (None, unread: the door
                # resolves the score binding), as the public score passes it;
                # with four, CV's default scorer read args[4] out of range.
                'score': ('family_xn_knn_' + prefix + '_score', (binding('_mojolearn'), arg(0), arg(1), constant(None))
                          + ((constant(None),) if prefix == 'reg' else ())),
            }
            if prefix == 'clf':
                methods['predict_proba'] = ('family_xn_knn_clf_predict_proba', (binding('_mojolearn'), arg(0)))
            add(cls, neighbors._NATIVE, neighbors._NATIVE_CONTEXT, methods,
                initial={'_index': None, '_y_cols': None})
        # Lane cpu-product-residue (2026-11-15): NearestNeighbors and
        # RadiusNeighbors were pending migration, so the native clone (CV,
        # searches, scikit-learn's clone) refused them once the Python
        # model_selection._clone was deleted. Field-copy constructors.
        add(neighbors.NearestNeighbors, neighbors._NATIVE, neighbors._NATIVE_CONTEXT, {
            'fit': ('family_xn_knn_nn_fit', (arg(0), arg(1))),
        }, initial={'_index': None})
        add(neighbors.RadiusNeighbors, neighbors._NATIVE, neighbors._NATIVE_CONTEXT, {
            'fit': ('family_xn_radius_fit', (arg(0), arg(1))),
        }, initial={'_index': None, '_metric_value': None, '_metric_arg': None})
    # NearestCentroid (proving suite 2026-11-22: cross_val_score refused it as "pending migration"). Its public
    # methods' recipes (bindings/mojolearn/_expansion_neighbors.py): the None sentinel, then X (and y). Its member
    # kind (core/xneighbors_member.mojo) publishes no score, so the default scorer takes these doors; its
    # constructor stores its parameters only (field copy, init None).
    xneighbors = loaded('_expansion_neighbors')
    if xneighbors is not None:
        native = constant(None)
        add(xneighbors.NearestCentroid, xneighbors._NATIVE, xneighbors._NATIVE_CONTEXT, {
            'fit': ('family_xn_loc_nc_fit', (native, arg(0), arg(1))),
            'predict': ('family_xn_loc_nc_predict', (native, arg(0))),
            'decision_function': ('family_xn_loc_nc_decision_function', (native, arg(0))),
            'predict_proba': ('family_xn_loc_nc_predict_proba', (native, arg(0))),
            'predict_log_proba': ('family_xn_loc_nc_predict_log_proba', (native, arg(0))),
            'score': ('family_xn_loc_nc_score', (native, arg(0), arg(1), keyword('sample_weight'))),
        })
    # KernelDensity, ARIMA and Cholesky were pending migration since f4d37e5eec deleted the Python
    # model_selection._clone: the native clone refused them (smoke 2026-11-15). Their native initializers
    # derive fields (ARIMA's k_, n_exog_), so the clone runs the initializer with the stored parameters.
    density, arima, cholesky = loaded('density'), loaded('_arima_impl'), loaded('_cholesky_impl')
    if density is not None:
        add(density.KernelDensity, density._NATIVE, density._NATIVE_CONTEXT, {
            'fit': ('family_density_kde_fit', (arg(0), arg(1), keyword('sample_weight'))),
            'score_samples': ('family_density_kde_score_samples', (arg(0),)),
            'score': ('family_density_kde_score', (arg(0),)),
        }, init='family_density_kde_initialize')
    if arima is not None:
        add(arima.ARIMA, arima._TSA, arima._TSA_CONTEXT, {
            'fit': ('arima_fit', (arg(0), keyword('exog'))),
        }, init='arima_initialize')
    if cholesky is not None:
        add(cholesky.Cholesky, cholesky._NATIVE, cholesky._NATIVE_CONTEXT, {
            'fit': ('family_chol_fit', (constant(None), arg(0))),
        }, init='family_chol_initialize')
    if km is not None:
        # Nystroem and RBFSampler (pending migration until 2026-11-15, as above).
        for cls, prefix in ((km.Nystroem, 'nys'), (km.RBFSampler, 'rbf')):  # glue: fixed ABI metadata connected once during package import
            add(cls, km._NATIVE, km._NATIVE_CONTEXT, {
                'fit': ('family_km_' + prefix + '_fit', (constant(None), arg(0), arg(1))),
                'transform': ('family_km_' + prefix + '_transform', (constant(None), arg(0))),
            })
    gpc = loaded('_gpc_impl')
    if gpc is not None:
        # GaussianProcessClassifier (pending migration until 2026-11-15, as above).
        native = constant(None)
        add(gpc.GaussianProcessClassifier, gpc._NATIVE, gpc._NATIVE_CONTEXT, {
            'fit': ('family_gp_gpc_fit', (native, native, arg(0), arg(1))),
            'predict': ('family_gp_gpc_predict', (native, native, arg(0))),
            'predict_proba': ('family_gp_gpc_predict_proba', (native, arg(0))),
            'score': ('family_gp_gpc_score', (native, native, arg(0), arg(1))),
        })

    # Lane a7d: the clustering, mixture and decomposition families' fixed
    # owner ABIs, so cross_validate / GridSearchCV / RandomizedSearchCV /
    # learning_curve reach them natively (they were pending migration).
    # Every constructor stores its parameters only (field copy, init None).
    native = constant(None)
    if cluster is not None:
        add(cluster.KMeans, cluster._NATIVE, cluster._NATIVE_CONTEXT, {
            'fit': ('family_kmeans_fit', (native, arg(0), keyword('sample_weight'))),
            'predict': ('family_kmeans_predict', (native, arg(0))),
            'transform': ('family_kmeans_transform', (native, arg(0))),
            'score': ('family_kmeans_score', (native, arg(0), keyword('sample_weight'))),
        })
    if xcluster is not None:
        for cls, fit, predict in ((xcluster.MiniBatchKMeans, 'family_cfa_mbk_fit', 'family_xc_variants_predict'),  # glue: fixed ABI metadata connected once during package import
                                  (xcluster.BisectingKMeans, 'family_cfa_bisect_fit', 'family_xc_bisect_predict')):
            add(cls, xcluster._NATIVE, xcluster._NATIVE_CONTEXT, {
                'fit': (fit, (native, arg(0), keyword('sample_weight'), arg(1))),
                'predict': (predict, (native, arg(0))),
                'transform': ('family_xc_variants_transform', (native, arg(0))),
                'score': ('family_xc_variants_score', (native, arg(0))),
            })
        add(xcluster.MeanShift, xcluster._NATIVE, xcluster._NATIVE_CONTEXT, {
            'fit': ('family_cfa_meanshift_fit', (native, arg(0), arg(1))),
            'predict': ('family_xc_predict', (native, arg(0))),
        })
        add(xcluster.AffinityPropagation, xcluster._NATIVE, xcluster._NATIVE_CONTEXT, {
            'fit': ('family_cfa_ap_fit', (native, arg(0), arg(1))),
            'predict': ('family_xc_ap_predict', (native, arg(0))),
        })
        add(xcluster.BayesianGaussianMixture, xcluster._NATIVE, xcluster._NATIVE_CONTEXT, {
            'fit': ('family_mix_bgmm_fit', (native, arg(0), arg(1))),
            'predict': ('family_mix_bgmm_predict', (native, arg(0))),
            'predict_proba': ('family_mix_bgmm_predict_proba', (native, arg(0))),
            'score': ('family_mix_bgmm_score', (native, arg(0))),
        })
    if mixture is not None:
        add(mixture.GaussianMixture, mixture._NATIVE, mixture._NATIVE_CONTEXT, {
            'fit': ('family_mix_gmm_public_fit', (arg(0), arg(1))),
            'predict': ('family_mix_gmm_public_predict', (arg(0),)),
            'predict_proba': ('family_mix_gmm_public_predict_proba', (arg(0),)),
            'score': ('family_mix_gmm_public_score', (arg(0),)),
        })
    if decomposition is not None:
        add(decomposition.TruncatedSVD, decomposition._TSVD_ENTRY, decomposition._TSVD_CONTEXT, {
            'fit': ('fit', (arg(0), arg(1))),
            'transform': ('transform', (arg(0),)),
        })
    if ipca is not None:
        add(ipca.IncrementalPCA, ipca._IPCA_CALL, ipca._IPCA_CONTEXT, {
            'fit': ('fit', (arg(0),)),
            'transform': ('transform', (arg(0),)),
        })
    if downer is not None:
        for cls, score in ((downer.FactorAnalysis, True), (downer.LatentDirichletAllocation, True),  # glue: fixed ABI metadata connected once during package import
                           (downer.FastICA, False)):
            methods = {'fit': ('fit', (arg(0),)), 'transform': ('transform', (arg(0),) if cls is not downer.LatentDirichletAllocation
                                                                else (arg(0), constant(True)))}
            if score:
                methods['score'] = ('score', (arg(0),))
            add(cls, downer._DECOMP_CALL, downer._DECOMP_CONTEXT, methods)

    # Lane a8d: NMF, SparsePCA, OPTICS and the manifold family's fixed owner
    # ABIs (they were pending migration), the same recipes as their public
    # methods pass. NMF.fit's keyword dictionary is empty (no W / H).
    if downer is not None:
        add(downer.NMF, downer._DECOMP_CALL, downer._DECOMP_CONTEXT, {
            'fit': ('fit', (arg(0), constant({}))),
            'transform': ('transform', (arg(0),)),
        })
    if dl is not None:
        add(dl.SparsePCA, dl._DL_CALL, dl._DL_CONTEXT, {
            'fit': ('spca_fit', (arg(0),)),
            'transform': ('spca_transform', (arg(0),)),
        })
    if xcluster is not None:
        add(xcluster.OPTICS, xcluster._NATIVE, xcluster._NATIVE_CONTEXT, {
            'fit': ('family_cfa_optics_fit', (native, arg(0), arg(1))),
        })
    if mani is not None:
        for cls, prefix, query in ((mani.Isomap, 'iso', True), (mani.LocallyLinearEmbedding, 'lle', True),  # glue: fixed ABI metadata connected once during package import
                                   (mani.MDS, 'mds', False)):
            fit_args = (native, native, arg(0), constant(None), arg(1)) if prefix == 'mds' else (native, native, arg(0), arg(1))
            methods = {'fit': ('family_mani_' + prefix + '_fit', fit_args)}
            if query:
                methods['transform'] = ('family_mani_' + prefix + '_transform', (native, native, arg(0)))
            add(cls, mani._NATIVE, mani._NATIVE_CONTEXT, methods)
    if spectral is not None:
        add(spectral.SpectralEmbedding, spectral._NATIVE, spectral._NATIVE_CONTEXT, {
            'fit': ('family_cfb_se_fit', (arg(0), arg(1))),
        })

    if trees is not None:
        for name in ('VotingClassifier', 'VotingRegressor', 'StackingClassifier', 'StackingRegressor',  # glue: fixed meta-estimator ABIs at import
                     'MultiOutputRegressor', 'MultiOutputClassifier', 'OneVsRestClassifier', 'CalibratedClassifierCV'):  # glue: exact meta-estimator ABIs at import
            methods = {
                'fit': ('trees_meta_fit', (arg(0), arg(1), constant(None) if name in ('OneVsRestClassifier', 'CalibratedClassifierCV') else keyword('sample_weight'))),
                'predict': ('trees_meta_predict', (arg(0),)),
                'score': ('trees_meta_score', (arg(0), arg(1), constant(None))),
            }
            if name.endswith('Classifier') or name == 'CalibratedClassifierCV':
                methods['predict_proba'] = ('trees_meta_predict_proba', (arg(0),))
            if name.startswith(('Voting', 'Stacking')):
                methods['transform'] = ('trees_meta_transform', (arg(0),))
            add(getattr(trees, name), trees._TREES, trees._TREES_CONTEXT, methods,
                initial={'stack_method': 'predict'} if name == 'StackingRegressor' else None)

    splitter_fields = {
        'KFold': ('n_splits', 'shuffle', 'random_state'),
        'StratifiedKFold': ('n_splits', 'shuffle', 'random_state'),
        'GroupKFold': ('n_splits', 'shuffle', 'random_state'),
        'StratifiedGroupKFold': ('n_splits', 'shuffle', 'random_state'),
        'TimeSeriesSplit': ('n_splits', 'max_train_size', 'test_size', 'gap'),
        'LeaveOneOut': (), 'LeavePOut': ('p',), 'LeaveOneGroupOut': (), 'LeavePGroupsOut': ('n_groups',),
        'RepeatedKFold': ('cv', 'n_repeats', 'random_state', 'cvargs'),
        'RepeatedStratifiedKFold': ('cv', 'n_repeats', 'random_state', 'cvargs'),
        'ShuffleSplit': ('n_splits', 'test_size', 'train_size', 'random_state'),
        'StratifiedShuffleSplit': ('n_splits', 'test_size', 'train_size', 'random_state'),
        'GroupShuffleSplit': ('n_splits', 'test_size', 'train_size', 'random_state'),
        'PredefinedSplit': ('test_fold', '_folds'), '_IterableCV': ('_pairs',),
    }
    # Model selection's splitters, once it is imported (lane py-tables-1: the
    # estimator hub no longer imports it; `ms` is loaded whenever they are).
    for cls in context.get('family_msel_splitter_layouts', ()):  # glue: native CV configurations for composite cloning
        if cls.__name__ in splitter_fields:
            add(cls, ms._NATIVE, context, {}, parameters=splitter_fields[cls.__name__])
    # The default meta-estimator members are built by connect_estimator_defaults
    # once every public constructor is connected (their __init__ is native).

    # Existing plans used to discard these fit parameters unconditionally.
    # Match each public fit's ABI, including forest importances and boost eval.
    for cls, plan in tuple(registry.items()):  # glue: fixed ABI metadata connected once during package import
        name = cls.__name__.removeprefix('Host')
        params = {'sample_weight': (2, None)} if name in (
            'LinearRegression', 'Ridge', 'LogisticRegression', 'GaussianNB',
            'RandomForestClassifier', 'RandomForestRegressor', 'ExtraTreesClassifier', 'ExtraTreesRegressor',
            'DecisionTreeClassifier', 'DecisionTreeRegressor', 'GradientBoostingClassifier', 'GradientBoostingRegressor',
        ) else {}
        if name in ('RandomForestClassifier', 'RandomForestRegressor', 'ExtraTreesClassifier', 'ExtraTreesRegressor'):
            params['feature_importances'] = (3, False)
        if 'fit_entry' in plan:
            plan.setdefault('keywords', {})['fit'] = ('sample_weight',)
        if name in ('GradientBoostingClassifier', 'GradientBoostingRegressor'):
            params['eval_set'] = (3, None)
        # A member-only plan (a native constructor whose fit is its member entry, no methods['fit']) has no
        # fit recipe to extend; `import mojolearn._verify` raised KeyError 'fit' here for HostLogisticRegression.
        if not params or 'fit' not in plan.get('methods', {}):
            continue
        operation, old = plan['methods']['fit']
        recipe = list(old)
        for key, (position, default) in params.items():  # glue: fixed ABI metadata connected once during package import
            recipe[position] = keyword(key, default)
        plan['methods']['fit'] = (operation, tuple(recipe))
        plan.setdefault('keywords', {})['fit'] = tuple(params)

    wanted = {item[1] for plan in registry.values() for _, recipe in plan['methods'].values()  # glue: fixed ABI metadata connected once during package import
              for item in recipe if item[0] == 'binding'}  # glue: fixed ABI metadata connected once during package import
    if trees is not None:
        # the tree meta-estimators' metric owner, below; its name is the metrics module's (`_DEPENDS` loads it
        # with the trees), so this hub file names no metrics binding (lane untangle-bridges-2, 2026-12-02)
        wanted.add(metrics._BINDING)
    # The composed call hands a recipe's binding to the same native door the
    # public call reaches, and that door admits only the exact compiled module
    # (bindings/gp_native_boundary_door.mojo gp_entry_key,
    # bindings/neighbors_knn_native_door.mojo knn_door). Read it from the
    # family connection the public call uses (_native_family_bridge
    # connect_bindings), which on a CPU-only install resolves the
    # `_HostBinding` facade to its host extension once, at import. Lane
    # imputer-gp-native-module (2026-11-16): the table used to hold
    # `_backend.binding()`'s facade, so IterativeImputer/RFE over a
    # GaussianProcessRegressor (and KNeighbors*, KernelRidge.score) refused
    # with "requires its connected native module" on the CPU install.
    from . import _native_family_bridge
    connections = _native_family_bridge.shared_context().setdefault('family_binding_connections', {})
    modules = context.setdefault('family_msel_bindings', {})
    missing = sorted(wanted - set(modules))
    fresh = tuple(name for name in missing if name not in connections)  # glue: fixed binding names
    if fresh:
        _native_family_bridge.connect_bindings(*fresh)
    for basename in missing:  # glue: fixed ABI metadata connected once per binding
        # (module, name, reader) or (refusal text,): the door raises the text.
        modules[basename] = {mode: connections[basename][mode][0] for mode in ('identical', 'fast')}  # glue: two fixed modes
    # The CPU identical module of each recipe binding beside the device one
    # (_native_family_bridge.connect_bindings: module or refusal text): what
    # the composed call hands a member that says device="cpu" on a GPU
    # installation (bindings/msel_estimator_native_door.mojo). A name some
    # other owner connected before the CPU table existed is connected here.
    cpu_connections = _native_family_bridge.shared_context().setdefault('family_binding_connections_cpu', {})
    late = tuple(name for name in sorted(wanted) if name not in cpu_connections)  # glue: fixed binding names
    if late:
        _native_family_bridge.connect_bindings(*late)
    cpu_modules = context.setdefault('family_msel_bindings_cpu', {})
    for basename in sorted(wanted):  # glue: fixed ABI metadata connected once per binding
        cpu_modules.setdefault(basename, cpu_connections[basename][0])
    # (family context, metrics bindings by mode): bindings/trees_public_meta_door.mojo calls the metrics owner natively
    if trees is not None:
        trees._TREES_CONTEXT['native_meta_metrics'] = (metrics._NATIVE_CONTEXT, modules[metrics._BINDING])
    if linear is not None:
        linear._XL_CONTEXT.update(native_estimator_entry=ms._NATIVE, native_estimator_context=context)
    _connect_device_rows(registry)


def _connect_device_rows(registry):
    # glue: import-time ABI flag. Model selection hands these classes a
    # fold's X as `_arena_io.DeviceRows` (bindings/msel_cv_door.mojo
    # msel_device_rows_ok): every CV method of each reads X through a door
    # that resolves it with the rows gathered on the device out of model
    # selection's resident base. LinearRegression / Ridge: fit, predict and
    # score through classical_check_x and the classical admission
    # (bindings/device_rows_door.mojo). MaxAbsScaler / RobustScaler: fit and
    # transform through x_prep_native_owner.xprep_values, which keeps the
    # rows on the device. The same rows in the same order reach the same
    # kernels: no bit changes (bindings/mojolearn/tests/test_device_rows_door_cv.py).
    # Lane a6: every family and classical estimator whose CV methods admit X
    # through the one path (admit_x / admit_family_meta / family_lifecycle_begin
    # / classical_view, each of which resolves a DeviceRows) opts in, so its
    # folds are never downloaded: a host-address kernel takes the rows
    # gathered on the host out of model selection's host base (row tasks
    # across the cores), a device-X entry gathers them on the device out of
    # the resident base (core/msel_device_x.mojo). The same rows in the same
    # order: no bit changes.
    # Lane a7d: the clustering, mixture and decomposition families. KMeans'
    # fit, predict and transform gather a resident fold on the device
    # (cluster/kmeans_fold.mojo through the family lifecycle's device_x);
    # the others read the fold through their one-path doors (KMeans-family
    # and mixture: classical_check_x / admit_family_meta; decomposition:
    # decomp_admit), which gather its rows on the host out of the host base.
    # Lane a7c: the x_linear door is on admit_x (lane A1b), so Lasso,
    # ElasticNet and every x_linear estimator whose CV methods admit X only
    # through it (_xl_matrix / classical_view / admit_x, each resolving a
    # DeviceRows) join. The *CV estimators stay out: their fit hands X to
    # their own splitter (prep_native_split), which takes no fold handle.
    # Re-run when a family loads (lane lazy-family-import): the classes of the
    # LOADED families only, by (module, class name); the flag is idempotent.
    import sys
    xl = ('SGDClassifier', 'SGDRegressor', 'PoissonRegressor', 'GammaRegressor', 'TweedieRegressor',
          'HuberRegressor', 'BayesianRidge', 'ARDRegression', 'Lars', 'LassoLars', 'QuantileRegressor',
          'Perceptron', 'PassiveAggressiveClassifier', 'PassiveAggressiveRegressor', 'RidgeClassifier')
    # Lane a7a: GaussianProcessClassifier opts in (its door admits X through
    # admit_x; predict / predict_proba gather a fold on the device).
    # Lane a8d: NMF, SparsePCA, OPTICS, Isomap, LLE, MDS and SpectralEmbedding
    # through their admissions (decomp_admit, admit_family / admit_family_meta),
    # which gather a fold's rows out of the host base and test them in the gather.
    opted = (
        ('linear_model', ('LinearRegression', 'Ridge', 'LogisticRegression', 'QNRegressor')),
        ('_prep_maxabs', ('MaxAbsScaler',)), ('_prep_robust', ('RobustScaler',)),
        ('decomposition', ('PCA', 'TruncatedSVD')),
        ('_svm_impl', ('SVC', 'SVR')), ('svm', ('LinearSVC', 'LinearSVR')),
        ('_gp_impl', ('GaussianProcessRegressor',)), ('_gpc_impl', ('GaussianProcessClassifier',)),
        ('kernel_methods', ('KernelRidge',)), ('neighbors', ('KNeighborsClassifier', 'KNeighborsRegressor')),
        ('_solver_impl', ('Lasso', 'ElasticNet')), ('cluster', ('KMeans',)),
        ('_expansion_cluster', ('MiniBatchKMeans', 'BisectingKMeans', 'MeanShift', 'AffinityPropagation',
                                'BayesianGaussianMixture', 'OPTICS')),
        ('mixture', ('GaussianMixture',)),
        # the decomposition classes, each in its owner's module (lane py-algo-b3, 2026-11-28)
        ('_decomp_ipca', ('IncrementalPCA',)),
        ('_decomp_owner', ('FactorAnalysis', 'LatentDirichletAllocation', 'FastICA', 'NMF')),
        ('_decomp_dl', ('SparsePCA',)), ('_decomp_manifold', ('Isomap', 'LocallyLinearEmbedding', 'MDS')),
        ('_spectral_impl', ('SpectralEmbedding',)),
        ('_expansion_linear', xl),
    )
    for module_name, names in opted:  # glue: fixed ABI metadata of the loaded families
        module = sys.modules.get(__package__ + '.' + module_name)
        if module is None:
            continue
        for name in names:  # glue: fixed opted-in classes of one family
            cls = getattr(module, name)
            if cls in registry:
                registry[cls]['device_rows'] = True


def connect_estimator_defaults():
    # glue: the trees' default member estimators, constructed after the native
    # full-reset, linear and declared constructors are connected: an instance
    # built earlier would reach a constructor that is not ready yet.
    # Once, when the tree family is loaded; `_families.DEPENDS` loads the
    # linear model and SVM families with it (lane lazy-family-import).
    import sys
    trees = sys.modules.get(__package__ + '._expansion_trees')
    if trees is None or 'native_estimator_defaults' in trees._TREES_CONTEXT:
        return
    from . import svm as linear_svm, linear_model
    trees._TREES_CONTEXT['native_estimator_defaults'] = {
        'Ridge': linear_model.Ridge(), 'LogisticRegression': linear_model.LogisticRegression(),
        'LinearSVC': linear_svm.LinearSVC(),
    }
