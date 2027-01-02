classdef Session < mojolearn.Model
%SESSION  Device tensors and the native operations that combine them: every operation takes tensors and returns a new tensor; nothing is copied back to the host until numpy, scalar or grad. An operation's tensor is its first argument, `input`, as in PyTorch's functions; a method's formula calls it x. In Python a tensor is an ops.Tensor, PyTorch-like: `(x @ w + b).relu().mean().backward()` is the session's matmul, add, relu, mean and backward, one call each; `x[0]` and `x[1:3]` are its slice. A Python number beside a tensor keeps the tensor's shape, on either side of +, -, *, /, //, ** and of <, <=, >, >=, as in PyTorch: `2.0 * x` of an x of shape (n,) is (n,), and of a 0-dim tensor, such as the sum of every element, it is 0-dim. `==` compares the tensors as objects; elementwise it is `x.eq(y)`. An array given to `tensor` is read on the host, one copy to the device; `numpy` is one copy back.
%
%   m = mojolearn.Session(Name, Value, ...) makes an unfitted model (the constructor's checks run now, in the core);
%   m.fit(X, y, ...) fits it in place; m.apply_method(method, ...) reaches any method by its Python name.
%
%   Parameters (name-value; [] is Python's None):
%     record: Record each operation so backward can differentiate the composition (bool, default false).
%     numeric_mode: Numeric mode: None uses the library's (str|None, default null). Kernels exist for: identical, fast.
%     device: Where the session runs: None on this library's device (str|None, default null). Kernels exist for: cpu, gpu; the loaded library runs one column (mojolearn.Model.column()).
%   Methods: close, reset, free, gradient_report, execution_profile_begin, execution_profile_end, profile_reset, profile_report, tensor, upload, ids, state, shape, numpy, scalar, full, copy_, detach, to, matmul, add, sub, mul, div, relu, sigmoid, tanh, exp, log, sqrt, scale, transpose_, permute, reshape_, flatten, squeeze, unsqueeze, sum, mean, max, softmax, log_softmax, cat_, split, take, conv2d, max_pool2d, avg_pool2d, erf, gelu, softplus, silu, leaky_relu, elu, hardsigmoid, hardswish, abs, floor, ceil, round, sin, cos, sign, reciprocal, pow, minimum, maximum, where, eq_, equal, not_equal, greater, greater_equal, less, less_equal, logical_not, logical_and, logical_or, expand, argmax, pad, any, all, cumsum, index, linear, layer_norm, dropout, rms_norm, rotary, mamba_block, mamba_step, attention_block, attention_step, small_mlp, lm_head_loss, lstm, gru, rnn, conv_block, conv_linear, lm_embedding, lm_rows, lm_pick, lm_alive, randperm, embedding, mse_loss, l1_loss, huber_loss, cross_entropy, accuracy, log_loss, roc_auc, backward, grad, grad_tensor, vjp, jvp, hvp, capture, run, scan, checkpoint, load_control, load_training, load_program, load_partitioned, load_distributed, save_state, load_state, load_weights, zero_grad, optimizer, step, scheduler_step, learning_rate, optimizer_state, load_optimizer_state, attention, param_group_optimizer, learning_rates, optimizer_state_dict, load_optimizer_state_dict, scatter_add, embedding_bag, segment_sum, segment_mean, segment_max, custom_op, custom, function_value, function_report, interpolate, pixel_shuffle, pixel_unshuffle, conv1d, conv3d, conv_transpose1d, conv_transpose2d, conv_transpose3d, max_pool1d, avg_pool1d, max_pool3d, avg_pool3d, adaptive_avg_pool1d, adaptive_avg_pool2d, adaptive_avg_pool3d, adaptive_max_pool1d, adaptive_max_pool2d, sequence_mask, topk, gather, logsumexp, flip, einsum, stack, slice, index_select, roll, tile, repeat, repeat_interleave, tril, triu, masked_fill, clamp, logical_xor, one_hot, min, argmin, var, std, sort_, argsort, cumprod, cummax, cummin, scatter, scatter_reduce, neg, square, rsqrt, outer, arange, eye, scatter_nd, non_max_suppression, lgamma, digamma, randn_like, nb_log_prob, zinb_log_prob, poisson_log_prob, gamma_sample, poisson_sample, fft, ifft, rfft, irfft, fftn, ifftn, rfftn, irfftn, fft2, ifft2, rfft2, irfft2, afno2d, batch_norm, group_norm, instance_norm, prelu, mish, multihead_attention, positional_encoding, smooth_l1_loss, nll_loss, kl_div, binary_cross_entropy_with_logits, ctc_loss, selective_scan, ssd_scan, trapezoid_scan, nn_conv, dmpnn, mesh_block
%   The library's functions, by their references' names, on the session's tensors (help mojolearn.SessionFunctions): LanguageModelTrainer, adapters, astro, bandits, base, bayes, bayesopt, calibration, catalog, causal, cde, chem, cluster, compose, conformal, constants, control, coupling, covariance, cross_vendor, cvxlayers, dae, datasets, dde, decomposition, diagnostics, differentiate, dmd, ecg, ensemble, exporters, feature_extraction, feature_selection, fem, fftpack, image, importers, infer, inspection, integrate, io, isotonic, kinetics, linalg, linear_model, lm_corpus, lowbit, manifold, manifoldopt, mcrisk, mechanics, medimg, metrics, model_selection, models, moo, ndimage, neighbors, neuralops, nn, odr, ops, optimize, ot, parallel_training, pce, pde, pharmacometrics, pharmadev, portfolio, preprocessing, random_projection, recsys, resample, rl, sde, sensitivity, signal, sindy, sparse, spatial, special, statespace, stats, streaming, survival, svm, training, tree, tsml, utils, verification, array_astype, array_reduce, brier_score, characteristic_stability_index, check, check_verdict, cite, co_occurrence, concordance_index, concordance_index_censored, concordance_index_ipcw, conformance_diff, conformance_export, conformance_validate, cumulative_dynamic_auc, device_plan_log, digest, fingerprint_distances, fingerprint_kneighbors, fingerprint_radius_neighbors_graph, get_config, gpu_arch, gpu_arch_how, integrated_brier_score, knn_graph, kpss_test, layer_norm_backward, layer_norm_forward, logistic_conf_int, logistic_inference, logrank_test, median, minmax_similarity, multivariate_logrank_test, nanmedian, nanpercentile, nanquantile, neighbors_graph, nhood_enrichment, numeric_mode, numeric_profile, numeric_profile_measured, numeric_profiles, percentile, population_stability_index, quantile, rank_genes_groups, recipe, refine, resident_close, resident_open, resident_stats, ripley, runtime_report, scorecard_ks, scorecard_points, scorecard_score, select_d, select_features_by_iv, set_config, set_numeric_mode, set_numeric_profile, shared_neighbors_graph, spatial_autocorr, spatial_neighbors, standard_bins, tanimoto_similarity, vario_estimate, vendor, woe_binning, woe_transform, fft, interpolate, tensor
%   Its estimators, by their classes' names, made in the session (help mojolearn.SessionEstimator): pca = s.PCA('n_components', 3); pca.fit(x)
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.

    properties (Dependent)
        LanguageModelTrainer  % LanguageModelTrainer on the session's tensors.
        adapters  % adapters on the session's tensors.
        astro  % astro on the session's tensors.
        bandits  % bandits on the session's tensors.
        base  % base on the session's tensors.
        bayes  % bayes on the session's tensors.
        bayesopt  % bayesopt on the session's tensors.
        calibration  % calibration on the session's tensors.
        catalog  % catalog on the session's tensors.
        causal  % causal on the session's tensors.
        cde  % cde on the session's tensors.
        chem  % chem on the session's tensors.
        cluster  % cluster on the session's tensors.
        compose  % compose on the session's tensors.
        conformal  % conformal on the session's tensors.
        constants  % constants on the session's tensors.
        control  % control on the session's tensors.
        coupling  % coupling on the session's tensors.
        covariance  % covariance on the session's tensors.
        cross_vendor  % cross_vendor on the session's tensors.
        cvxlayers  % cvxlayers on the session's tensors.
        dae  % dae on the session's tensors.
        datasets  % datasets on the session's tensors.
        dde  % dde on the session's tensors.
        decomposition  % decomposition on the session's tensors.
        diagnostics  % diagnostics on the session's tensors.
        differentiate  % differentiate on the session's tensors.
        dmd  % dmd on the session's tensors.
        ecg  % ecg on the session's tensors.
        ensemble  % ensemble on the session's tensors.
        exporters  % exporters on the session's tensors.
        feature_extraction  % feature_extraction on the session's tensors.
        feature_selection  % feature_selection on the session's tensors.
        fem  % fem on the session's tensors.
        fftpack  % fftpack on the session's tensors.
        image  % image on the session's tensors.
        importers  % importers on the session's tensors.
        infer  % infer on the session's tensors.
        inspection  % inspection on the session's tensors.
        integrate  % integrate on the session's tensors.
        io  % io on the session's tensors.
        isotonic  % isotonic on the session's tensors.
        kinetics  % kinetics on the session's tensors.
        linalg  % linalg on the session's tensors.
        linear_model  % linear_model on the session's tensors.
        lm_corpus  % lm_corpus on the session's tensors.
        lowbit  % lowbit on the session's tensors.
        manifold  % manifold on the session's tensors.
        manifoldopt  % manifoldopt on the session's tensors.
        mcrisk  % mcrisk on the session's tensors.
        mechanics  % mechanics on the session's tensors.
        medimg  % medimg on the session's tensors.
        metrics  % metrics on the session's tensors.
        model_selection  % model_selection on the session's tensors.
        models  % models on the session's tensors.
        moo  % moo on the session's tensors.
        ndimage  % ndimage on the session's tensors.
        neighbors  % neighbors on the session's tensors.
        neuralops  % neuralops on the session's tensors.
        nn  % nn on the session's tensors.
        odr  % odr on the session's tensors.
        ops  % ops on the session's tensors.
        optimize  % optimize on the session's tensors.
        ot  % ot on the session's tensors.
        parallel_training  % parallel_training on the session's tensors.
        pce  % pce on the session's tensors.
        pde  % pde on the session's tensors.
        pharmacometrics  % pharmacometrics on the session's tensors.
        pharmadev  % pharmadev on the session's tensors.
        portfolio  % portfolio on the session's tensors.
        preprocessing  % preprocessing on the session's tensors.
        random_projection  % random_projection on the session's tensors.
        recsys  % recsys on the session's tensors.
        resample  % resample on the session's tensors.
        rl  % rl on the session's tensors.
        sde  % sde on the session's tensors.
        sensitivity  % sensitivity on the session's tensors.
        signal  % signal on the session's tensors.
        sindy  % sindy on the session's tensors.
        sparse  % sparse on the session's tensors.
        spatial  % spatial on the session's tensors.
        special  % special on the session's tensors.
        statespace  % statespace on the session's tensors.
        stats  % stats on the session's tensors.
        streaming  % streaming on the session's tensors.
        survival  % survival on the session's tensors.
        svm  % svm on the session's tensors.
        training  % training on the session's tensors.
        tree  % tree on the session's tensors.
        tsml  % tsml on the session's tensors.
        utils  % utils on the session's tensors.
        verification  % verification on the session's tensors.
        array_astype  % array_astype on the session's tensors.
        array_reduce  % array_reduce on the session's tensors.
        brier_score  % brier_score on the session's tensors.
        characteristic_stability_index  % characteristic_stability_index on the session's tensors.
        check  % check on the session's tensors.
        check_verdict  % check_verdict on the session's tensors.
        cite  % cite on the session's tensors.
        co_occurrence  % co_occurrence on the session's tensors.
        concordance_index  % concordance_index on the session's tensors.
        concordance_index_censored  % concordance_index_censored on the session's tensors.
        concordance_index_ipcw  % concordance_index_ipcw on the session's tensors.
        conformance_diff  % conformance_diff on the session's tensors.
        conformance_export  % conformance_export on the session's tensors.
        conformance_validate  % conformance_validate on the session's tensors.
        cumulative_dynamic_auc  % cumulative_dynamic_auc on the session's tensors.
        device_plan_log  % device_plan_log on the session's tensors.
        digest  % digest on the session's tensors.
        fingerprint_distances  % fingerprint_distances on the session's tensors.
        fingerprint_kneighbors  % fingerprint_kneighbors on the session's tensors.
        fingerprint_radius_neighbors_graph  % fingerprint_radius_neighbors_graph on the session's tensors.
        get_config  % get_config on the session's tensors.
        gpu_arch  % gpu_arch on the session's tensors.
        gpu_arch_how  % gpu_arch_how on the session's tensors.
        integrated_brier_score  % integrated_brier_score on the session's tensors.
        knn_graph  % knn_graph on the session's tensors.
        kpss_test  % kpss_test on the session's tensors.
        layer_norm_backward  % layer_norm_backward on the session's tensors.
        layer_norm_forward  % layer_norm_forward on the session's tensors.
        logistic_conf_int  % logistic_conf_int on the session's tensors.
        logistic_inference  % logistic_inference on the session's tensors.
        logrank_test  % logrank_test on the session's tensors.
        median  % median on the session's tensors.
        minmax_similarity  % minmax_similarity on the session's tensors.
        multivariate_logrank_test  % multivariate_logrank_test on the session's tensors.
        nanmedian  % nanmedian on the session's tensors.
        nanpercentile  % nanpercentile on the session's tensors.
        nanquantile  % nanquantile on the session's tensors.
        neighbors_graph  % neighbors_graph on the session's tensors.
        nhood_enrichment  % nhood_enrichment on the session's tensors.
        numeric_mode  % numeric_mode on the session's tensors.
        numeric_profile  % numeric_profile on the session's tensors.
        numeric_profile_measured  % numeric_profile_measured on the session's tensors.
        numeric_profiles  % numeric_profiles on the session's tensors.
        percentile  % percentile on the session's tensors.
        population_stability_index  % population_stability_index on the session's tensors.
        quantile  % quantile on the session's tensors.
        rank_genes_groups  % rank_genes_groups on the session's tensors.
        recipe  % recipe on the session's tensors.
        refine  % refine on the session's tensors.
        resident_close  % resident_close on the session's tensors.
        resident_open  % resident_open on the session's tensors.
        resident_stats  % resident_stats on the session's tensors.
        ripley  % ripley on the session's tensors.
        runtime_report  % runtime_report on the session's tensors.
        scorecard_ks  % scorecard_ks on the session's tensors.
        scorecard_points  % scorecard_points on the session's tensors.
        scorecard_score  % scorecard_score on the session's tensors.
        select_d  % select_d on the session's tensors.
        select_features_by_iv  % select_features_by_iv on the session's tensors.
        set_config  % set_config on the session's tensors.
        set_numeric_mode  % set_numeric_mode on the session's tensors.
        set_numeric_profile  % set_numeric_profile on the session's tensors.
        shared_neighbors_graph  % shared_neighbors_graph on the session's tensors.
        spatial_autocorr  % spatial_autocorr on the session's tensors.
        spatial_neighbors  % spatial_neighbors on the session's tensors.
        standard_bins  % standard_bins on the session's tensors.
        tanimoto_similarity  % tanimoto_similarity on the session's tensors.
        vario_estimate  % vario_estimate on the session's tensors.
        vendor  % vendor on the session's tensors.
        woe_binning  % woe_binning on the session's tensors.
        woe_transform  % woe_transform on the session's tensors.
        AFNO2D  % AFNO2D on the session's tensors.
        ARDRegression  % ARDRegression on the session's tensors.
        ARIMA  % ARIMA on the session's tensors.
        AalenJohansenFitter  % AalenJohansenFitter on the session's tensors.
        AdaBoostClassifier  % AdaBoostClassifier on the session's tensors.
        AdaBoostRegressor  % AdaBoostRegressor on the session's tensors.
        Adadelta  % Adadelta on the session's tensors.
        Adafactor  % Adafactor on the session's tensors.
        Adagrad  % Adagrad on the session's tensors.
        Adam  % Adam on the session's tensors.
        AdamW  % AdamW on the session's tensors.
        Adamax  % Adamax on the session's tensors.
        AdaptiveAvgPool1d  % AdaptiveAvgPool1d on the session's tensors.
        AdaptiveAvgPool2d  % AdaptiveAvgPool2d on the session's tensors.
        AdaptiveAvgPool3d  % AdaptiveAvgPool3d on the session's tensors.
        AdaptiveMaxPool1d  % AdaptiveMaxPool1d on the session's tensors.
        AdaptiveMaxPool2d  % AdaptiveMaxPool2d on the session's tensors.
        AdditiveChi2Sampler  % AdditiveChi2Sampler on the session's tensors.
        AffinityPropagation  % AffinityPropagation on the session's tensors.
        AgglomerativeClustering  % AgglomerativeClustering on the session's tensors.
        AlternatingLeastSquares  % AlternatingLeastSquares on the session's tensors.
        Anderson  % Anderson on the session's tensors.
        ArcsinhTransformer  % ArcsinhTransformer on the session's tensors.
        AutoARIMA  % AutoARIMA on the session's tensors.
        AutoTheta  % AutoTheta on the session's tensors.
        Autoregressive  % Autoregressive on the session's tensors.
        AvgPool1d  % AvgPool1d on the session's tensors.
        AvgPool2d  % AvgPool2d on the session's tensors.
        AvgPool3d  % AvgPool3d on the session's tensors.
        BCELoss  % BCELoss on the session's tensors.
        BCEWithLogitsLoss  % BCEWithLogitsLoss on the session's tensors.
        BaggingClassifier  % BaggingClassifier on the session's tensors.
        BaggingRegressor  % BaggingRegressor on the session's tensors.
        BallTree  % BallTree on the session's tensors.
        BasicBlock  % BasicBlock on the session's tensors.
        BatchFeed  % BatchFeed on the session's tensors.
        BatchNorm1d  % BatchNorm1d on the session's tensors.
        BatchNorm2d  % BatchNorm2d on the session's tensors.
        BatchNorm3d  % BatchNorm3d on the session's tensors.
        BatchSource  % BatchSource on the session's tensors.
        BayesianGaussianMixture  % BayesianGaussianMixture on the session's tensors.
        BayesianRidge  % BayesianRidge on the session's tensors.
        BearingsOnly  % BearingsOnly on the session's tensors.
        BernoulliNB  % BernoulliNB on the session's tensors.
        BernoulliRBM  % BernoulliRBM on the session's tensors.
        Binarizer  % Binarizer on the session's tensors.
        Binomial  % Binomial on the session's tensors.
        Birch  % Birch on the session's tensors.
        BisectingKMeans  % BisectingKMeans on the session's tensors.
        BootstrapMethod  % BootstrapMethod on the session's tensors.
        BpeTokenizer  % BpeTokenizer on the session's tensors.
        BpeVocabularyTrainer  % BpeVocabularyTrainer on the session's tensors.
        BroydenFirst  % BroydenFirst on the session's tensors.
        BroydenSecond  % BroydenSecond on the session's tensors.
        CCA  % CCA on the session's tensors.
        CELU  % CELU on the session's tensors.
        CNNClassifier  % CNNClassifier on the session's tensors.
        CSP  % CSP on the session's tensors.
        CTCLoss  % CTCLoss on the session's tensors.
        CagraIndex  % CagraIndex on the session's tensors.
        CalibratedClassifierCV  % CalibratedClassifierCV on the session's tensors.
        CategoricalHMM  % CategoricalHMM on the session's tensors.
        CategoricalNB  % CategoricalNB on the session's tensors.
        CausalLM  % CausalLM on the session's tensors.
        CausalLMState  % CausalLMState on the session's tensors.
        CauseSpecificCoxFitter  % CauseSpecificCoxFitter on the session's tensors.
        ChainedScheduler  % ChainedScheduler on the session's tensors.
        Checkpoint  % Checkpoint on the session's tensors.
        Cholesky  % Cholesky on the session's tensors.
        ClassicalMDS  % ClassicalMDS on the session's tensors.
        ClassifierChain  % ClassifierChain on the session's tensors.
        ClaytonCopula  % ClaytonCopula on the session's tensors.
        ClippedStandardScaler  % ClippedStandardScaler on the session's tensors.
        ColumnTransformer  % ColumnTransformer on the session's tensors.
        ComBat  % ComBat on the session's tensors.
        ComplementNB  % ComplementNB on the session's tensors.
        CompoundKernel  % CompoundKernel on the session's tensors.
        ConformalizedQuantileRegressor  % ConformalizedQuantileRegressor on the session's tensors.
        ConstantKernel  % ConstantKernel on the session's tensors.
        ConstantLR  % ConstantLR on the session's tensors.
        ConstantPad1d  % ConstantPad1d on the session's tensors.
        ConstantPad2d  % ConstantPad2d on the session's tensors.
        ConstantWithWarmupLR  % ConstantWithWarmupLR on the session's tensors.
        Conv1d  % Conv1d on the session's tensors.
        Conv2d  % Conv2d on the session's tensors.
        Conv3d  % Conv3d on the session's tensors.
        ConvTranspose1d  % ConvTranspose1d on the session's tensors.
        ConvTranspose2d  % ConvTranspose2d on the session's tensors.
        ConvTranspose3d  % ConvTranspose3d on the session's tensors.
        Coordinator  % Coordinator on the session's tensors.
        CosineAnnealingLR  % CosineAnnealingLR on the session's tensors.
        CosineAnnealingWarmRestarts  % CosineAnnealingWarmRestarts on the session's tensors.
        CountVectorizer  % CountVectorizer on the session's tensors.
        CoxPHFitter  % CoxPHFitter on the session's tensors.
        CoxTimeVaryingFitter  % CoxTimeVaryingFitter on the session's tensors.
        CrossConformalRegressor  % CrossConformalRegressor on the session's tensors.
        CrossEntropyLoss  % CrossEntropyLoss on the session's tensors.
        CrostonClassic  % CrostonClassic on the session's tensors.
        CrostonOptimized  % CrostonOptimized on the session's tensors.
        CrostonSBA  % CrostonSBA on the session's tensors.
        CyclicLR  % CyclicLR on the session's tensors.
        DARTClassifier  % DARTClassifier on the session's tensors.
        DARTRegressor  % DARTRegressor on the session's tensors.
        DBSCAN  % DBSCAN on the session's tensors.
        DRLearner  % DRLearner on the session's tensors.
        DecisionTreeClassifier  % DecisionTreeClassifier on the session's tensors.
        DecisionTreeRegressor  % DecisionTreeRegressor on the session's tensors.
        DiagBroyden  % DiagBroyden on the session's tensors.
        DiceCELoss  % DiceCELoss on the session's tensors.
        DiceLoss  % DiceLoss on the session's tensors.
        DictVectorizer  % DictVectorizer on the session's tensors.
        DictionaryLearning  % DictionaryLearning on the session's tensors.
        DiffusionMap  % DiffusionMap on the session's tensors.
        DistributedProgram  % DistributedProgram on the session's tensors.
        DotProduct  % DotProduct on the session's tensors.
        Dropout  % Dropout on the session's tensors.
        Dropout2d  % Dropout2d on the session's tensors.
        DummyClassifier  % DummyClassifier on the session's tensors.
        DummyRegressor  % DummyRegressor on the session's tensors.
        DynamicOptimizedTheta  % DynamicOptimizedTheta on the session's tensors.
        DynamicTheta  % DynamicTheta on the session's tensors.
        ELU  % ELU on the session's tensors.
        ETS  % ETS on the session's tensors.
        ElasticNet  % ElasticNet on the session's tensors.
        ElasticNetCV  % ElasticNetCV on the session's tensors.
        EllipticEnvelope  % EllipticEnvelope on the session's tensors.
        EllipticalSliceSampler  % EllipticalSliceSampler on the session's tensors.
        Embedding  % Embedding on the session's tensors.
        EmpiricalCovariance  % EmpiricalCovariance on the session's tensors.
        Equilibrium  % Equilibrium on the session's tensors.
        Exchangeable  % Exchangeable on the session's tensors.
        ExcitingMixing  % ExcitingMixing on the session's tensors.
        ExpSineSquared  % ExpSineSquared on the session's tensors.
        ExperimentalTwoLevelFeatureFreq  % ExperimentalTwoLevelFeatureFreq on the session's tensors.
        ExponentialAFTFitter  % ExponentialAFTFitter on the session's tensors.
        ExponentialLR  % ExponentialLR on the session's tensors.
        ExponentialSmoothing  % ExponentialSmoothing on the session's tensors.
        Exponentiation  % Exponentiation on the session's tensors.
        ExtendedKalmanFilter  % ExtendedKalmanFilter on the session's tensors.
        ExtraTreeClassifier  % ExtraTreeClassifier on the session's tensors.
        ExtraTreeRegressor  % ExtraTreeRegressor on the session's tensors.
        ExtraTreesClassifier  % ExtraTreesClassifier on the session's tensors.
        ExtraTreesRegressor  % ExtraTreesRegressor on the session's tensors.
        FactorAnalysis  % FactorAnalysis on the session's tensors.
        FastICA  % FastICA on the session's tensors.
        FeatureAgglomeration  % FeatureAgglomeration on the session's tensors.
        FeatureHasher  % FeatureHasher on the session's tensors.
        FeatureUnion  % FeatureUnion on the session's tensors.
        FineGrayFitter  % FineGrayFitter on the session's tensors.
        FixedThresholdClassifier  % FixedThresholdClassifier on the session's tensors.
        Flatten  % Flatten on the session's tensors.
        FlowSOM  % FlowSOM on the session's tensors.
        FrankCopula  % FrankCopula on the session's tensors.
        FrozenEstimator  % FrozenEstimator on the session's tensors.
        FunctionTransformer  % FunctionTransformer on the session's tensors.
        GARCH  % GARCH on the session's tensors.
        GCNConv  % GCNConv on the session's tensors.
        GEE  % GEE on the session's tensors.
        GELU  % GELU on the session's tensors.
        GLU  % GLU on the session's tensors.
        GRU  % GRU on the session's tensors.
        GRUClassifier  % GRUClassifier on the session's tensors.
        GRURegressor  % GRURegressor on the session's tensors.
        GammaRegressor  % GammaRegressor on the session's tensors.
        Gaussian  % Gaussian on the session's tensors.
        GaussianCopula  % GaussianCopula on the session's tensors.
        GaussianHMM  % GaussianHMM on the session's tensors.
        GaussianMixture  % GaussianMixture on the session's tensors.
        GaussianNB  % GaussianNB on the session's tensors.
        GaussianProcessClassifier  % GaussianProcessClassifier on the session's tensors.
        GaussianProcessRegressor  % GaussianProcessRegressor on the session's tensors.
        GaussianRandomProjection  % GaussianRandomProjection on the session's tensors.
        GenerationStream  % GenerationStream on the session's tensors.
        Generator  % Generator on the session's tensors.
        GenericUnivariateSelect  % GenericUnivariateSelect on the session's tensors.
        Gibbs  % Gibbs on the session's tensors.
        GradScaler  % GradScaler on the session's tensors.
        GradientBoosting  % GradientBoosting on the session's tensors.
        GradientBoostingClassifier  % GradientBoostingClassifier on the session's tensors.
        GradientBoostingRegressor  % GradientBoostingRegressor on the session's tensors.
        GraphIR  % GraphIR on the session's tensors.
        GraphicalLasso  % GraphicalLasso on the session's tensors.
        GraphicalLassoCV  % GraphicalLassoCV on the session's tensors.
        GridSearchCV  % GridSearchCV on the session's tensors.
        GroupKFold  % GroupKFold on the session's tensors.
        GroupNorm  % GroupNorm on the session's tensors.
        GroupShuffleSplit  % GroupShuffleSplit on the session's tensors.
        GumbelCopula  % GumbelCopula on the session's tensors.
        HDBSCAN  % HDBSCAN on the session's tensors.
        HFConfig  % HFConfig on the session's tensors.
        HMC  % HMC on the session's tensors.
        Halton  % Halton on the session's tensors.
        HalvingGridSearchCV  % HalvingGridSearchCV on the session's tensors.
        HalvingRandomSearchCV  % HalvingRandomSearchCV on the session's tensors.
        Hardshrink  % Hardshrink on the session's tensors.
        Hardsigmoid  % Hardsigmoid on the session's tensors.
        Hardswish  % Hardswish on the session's tensors.
        Hardtanh  % Hardtanh on the session's tensors.
        Harmony  % Harmony on the session's tensors.
        HashingVectorizer  % HashingVectorizer on the session's tensors.
        HierarchicalNormalModel  % HierarchicalNormalModel on the session's tensors.
        HighlyVariableGenes  % HighlyVariableGenes on the session's tensors.
        HingeEmbeddingLoss  % HingeEmbeddingLoss on the session's tensors.
        HistGradientBoostingClassifier  % HistGradientBoostingClassifier on the session's tensors.
        HistGradientBoostingRegressor  % HistGradientBoostingRegressor on the session's tensors.
        HuberLoss  % HuberLoss on the session's tensors.
        HuberRegressor  % HuberRegressor on the session's tensors.
        IPWEstimator  % IPWEstimator on the session's tensors.
        IVFIndex  % IVFIndex on the session's tensors.
        IVFPQIndex  % IVFPQIndex on the session's tensors.
        IVFRaBitQIndex  % IVFRaBitQIndex on the session's tensors.
        IVFSQIndex  % IVFSQIndex on the session's tensors.
        Identity  % Identity on the session's tensors.
        ImportedProgram  % ImportedProgram on the session's tensors.
        ImportedTreeModel  % ImportedTreeModel on the session's tensors.
        IncrementalPCA  % IncrementalPCA on the session's tensors.
        Independence  % Independence on the session's tensors.
        InstanceNorm1d  % InstanceNorm1d on the session's tensors.
        InstanceNorm2d  % InstanceNorm2d on the session's tensors.
        InstanceNorm3d  % InstanceNorm3d on the session's tensors.
        InverseJacobian  % InverseJacobian on the session's tensors.
        InverseRealSHT  % InverseRealSHT on the session's tensors.
        InverseRealVectorSHT  % InverseRealVectorSHT on the session's tensors.
        IsolationForest  % IsolationForest on the session's tensors.
        Isomap  % Isomap on the session's tensors.
        IsotonicRegression  % IsotonicRegression on the session's tensors.
        IterativeImputer  % IterativeImputer on the session's tensors.
        KBinsDiscretizer  % KBinsDiscretizer on the session's tensors.
        KDTree  % KDTree on the session's tensors.
        KFold  % KFold on the session's tensors.
        KLDivLoss  % KLDivLoss on the session's tensors.
        KMeans  % KMeans on the session's tensors.
        KNNImputer  % KNNImputer on the session's tensors.
        KNeighborsClassifier  % KNeighborsClassifier on the session's tensors.
        KNeighborsRegressor  % KNeighborsRegressor on the session's tensors.
        KNeighborsTimeSeriesClassifier  % KNeighborsTimeSeriesClassifier on the session's tensors.
        KNeighborsTransformer  % KNeighborsTransformer on the session's tensors.
        KalmanFilter  % KalmanFilter on the session's tensors.
        KaplanMeierFitter  % KaplanMeierFitter on the session's tensors.
        KernelCenterer  % KernelCenterer on the session's tensors.
        KernelDensity  % KernelDensity on the session's tensors.
        KernelExplainer  % KernelExplainer on the session's tensors.
        KernelPCA  % KernelPCA on the session's tensors.
        KernelRidge  % KernelRidge on the session's tensors.
        KrylovJacobian  % KrylovJacobian on the session's tensors.
        L1Loss  % L1Loss on the session's tensors.
        LAMB  % LAMB on the session's tensors.
        LSTM  % LSTM on the session's tensors.
        LSTMClassifier  % LSTMClassifier on the session's tensors.
        LSTMRegressor  % LSTMRegressor on the session's tensors.
        LabelBinarizer  % LabelBinarizer on the session's tensors.
        LabelEncoder  % LabelEncoder on the session's tensors.
        LabelPropagation  % LabelPropagation on the session's tensors.
        LabelSpreading  % LabelSpreading on the session's tensors.
        LambdaLR  % LambdaLR on the session's tensors.
        LanguageModelConfig  % LanguageModelConfig on the session's tensors.
        Lars  % Lars on the session's tensors.
        LarsCV  % LarsCV on the session's tensors.
        Lasso  % Lasso on the session's tensors.
        LassoCV  % LassoCV on the session's tensors.
        LassoLars  % LassoLars on the session's tensors.
        LassoLarsCV  % LassoLarsCV on the session's tensors.
        LassoLarsIC  % LassoLarsIC on the session's tensors.
        LatentDirichletAllocation  % LatentDirichletAllocation on the session's tensors.
        LatinHypercube  % LatinHypercube on the session's tensors.
        LayerNorm  % LayerNorm on the session's tensors.
        LazyConv1d  % LazyConv1d on the session's tensors.
        LazyConv2d  % LazyConv2d on the session's tensors.
        LazyConv3d  % LazyConv3d on the session's tensors.
        LazyConvTranspose1d  % LazyConvTranspose1d on the session's tensors.
        LazyConvTranspose2d  % LazyConvTranspose2d on the session's tensors.
        LazyConvTranspose3d  % LazyConvTranspose3d on the session's tensors.
        LazyLinear  % LazyLinear on the session's tensors.
        LeakyReLU  % LeakyReLU on the session's tensors.
        LearningRateTable  % LearningRateTable on the session's tensors.
        LearningShapelets  % LearningShapelets on the session's tensors.
        LeaveOneGroupOut  % LeaveOneGroupOut on the session's tensors.
        LeaveOneOut  % LeaveOneOut on the session's tensors.
        LeavePGroupsOut  % LeavePGroupsOut on the session's tensors.
        LeavePOut  % LeavePOut on the session's tensors.
        LedoitWolf  % LedoitWolf on the session's tensors.
        Leiden  % Leiden on the session's tensors.
        Linear  % Linear on the session's tensors.
        LinearDiscriminantAnalysis  % LinearDiscriminantAnalysis on the session's tensors.
        LinearGauss  % LinearGauss on the session's tensors.
        LinearLR  % LinearLR on the session's tensors.
        LinearMixing  % LinearMixing on the session's tensors.
        LinearRegression  % LinearRegression on the session's tensors.
        LinearRegressionModel  % LinearRegressionModel on the session's tensors.
        LinearSVC  % LinearSVC on the session's tensors.
        LinearSVR  % LinearSVR on the session's tensors.
        Lion  % Lion on the session's tensors.
        LocalOutlierFactor  % LocalOutlierFactor on the session's tensors.
        LocallyLinearEmbedding  % LocallyLinearEmbedding on the session's tensors.
        Log1pTransformer  % Log1pTransformer on the session's tensors.
        LogLogisticAFTFitter  % LogLogisticAFTFitter on the session's tensors.
        LogNormalAFTFitter  % LogNormalAFTFitter on the session's tensors.
        LogSigmoid  % LogSigmoid on the session's tensors.
        LogSoftmax  % LogSoftmax on the session's tensors.
        LogisticRegression  % LogisticRegression on the session's tensors.
        LogisticRegressionCV  % LogisticRegressionCV on the session's tensors.
        LogisticRegressionModel  % LogisticRegressionModel on the session's tensors.
        LogisticRegressionPropensityModel  % LogisticRegressionPropensityModel on the session's tensors.
        Louvain  % Louvain on the session's tensors.
        MALA  % MALA on the session's tensors.
        MCMC  % MCMC on the session's tensors.
        MDS  % MDS on the session's tensors.
        MLPClassifier  % MLPClassifier on the session's tensors.
        MLPRegressor  % MLPRegressor on the session's tensors.
        MSELoss  % MSELoss on the session's tensors.
        MVLinearGauss  % MVLinearGauss on the session's tensors.
        Mamba1Block  % Mamba1Block on the session's tensors.
        Mamba1DecodeSession  % Mamba1DecodeSession on the session's tensors.
        Mamba1State  % Mamba1State on the session's tensors.
        Mamba2Block  % Mamba2Block on the session's tensors.
        Mamba2DecodeSession  % Mamba2DecodeSession on the session's tensors.
        Mamba2State  % Mamba2State on the session's tensors.
        Mamba3Block  % Mamba3Block on the session's tensors.
        Mamba3DecodeSession  % Mamba3DecodeSession on the session's tensors.
        Mamba3State  % Mamba3State on the session's tensors.
        Matern  % Matern on the session's tensors.
        MaxAbsScaler  % MaxAbsScaler on the session's tensors.
        MaxPool1d  % MaxPool1d on the session's tensors.
        MaxPool2d  % MaxPool2d on the session's tensors.
        MaxPool3d  % MaxPool3d on the session's tensors.
        MeanShift  % MeanShift on the session's tensors.
        MinCovDet  % MinCovDet on the session's tensors.
        MinMaxKernel  % MinMaxKernel on the session's tensors.
        MinMaxScaler  % MinMaxScaler on the session's tensors.
        MiniBatchDictionaryLearning  % MiniBatchDictionaryLearning on the session's tensors.
        MiniBatchKMeans  % MiniBatchKMeans on the session's tensors.
        MiniBatchNMF  % MiniBatchNMF on the session's tensors.
        MiniBatchSparsePCA  % MiniBatchSparsePCA on the session's tensors.
        MiniRocket  % MiniRocket on the session's tensors.
        Mish  % Mish on the session's tensors.
        MissingIndicator  % MissingIndicator on the session's tensors.
        MixedGLM  % MixedGLM on the session's tensors.
        MixedLM  % MixedLM on the session's tensors.
        MoEBlock  % MoEBlock on the session's tensors.
        ModelPlan  % ModelPlan on the session's tensors.
        MonteCarloMethod  % MonteCarloMethod on the session's tensors.
        MultiLabelBinarizer  % MultiLabelBinarizer on the session's tensors.
        MultiLabelSoftMarginLoss  % MultiLabelSoftMarginLoss on the session's tensors.
        MultiMarginLoss  % MultiMarginLoss on the session's tensors.
        MultiOutputClassifier  % MultiOutputClassifier on the session's tensors.
        MultiOutputRegressor  % MultiOutputRegressor on the session's tensors.
        MultiRocket  % MultiRocket on the session's tensors.
        MultiStepLR  % MultiStepLR on the session's tensors.
        MultiTaskElasticNet  % MultiTaskElasticNet on the session's tensors.
        MultiTaskElasticNetCV  % MultiTaskElasticNetCV on the session's tensors.
        MultiTaskLasso  % MultiTaskLasso on the session's tensors.
        MultiTaskLassoCV  % MultiTaskLassoCV on the session's tensors.
        MultiheadAttention  % MultiheadAttention on the session's tensors.
        MultinomialNB  % MultinomialNB on the session's tensors.
        MultinomialQMC  % MultinomialQMC on the session's tensors.
        MultiplicativeLR  % MultiplicativeLR on the session's tensors.
        MultivariateNormalModel  % MultivariateNormalModel on the session's tensors.
        MultivariateNormalQMC  % MultivariateNormalQMC on the session's tensors.
        NAdam  % NAdam on the session's tensors.
        NLLLoss  % NLLLoss on the session's tensors.
        NMF  % NMF on the session's tensors.
        NUTS  % NUTS on the session's tensors.
        NearestCentroid  % NearestCentroid on the session's tensors.
        NearestNeighborMatch  % NearestNeighborMatch on the session's tensors.
        NearestNeighbors  % NearestNeighbors on the session's tensors.
        NeighborhoodComponentsAnalysis  % NeighborhoodComponentsAnalysis on the session's tensors.
        Nested  % Nested on the session's tensors.
        NonlinearConstraint  % NonlinearConstraint on the session's tensors.
        NonlinearMixedEffects  % NonlinearMixedEffects on the session's tensors.
        Normalizer  % Normalizer on the session's tensors.
        NuSVC  % NuSVC on the session's tensors.
        NuSVR  % NuSVR on the session's tensors.
        Nystroem  % Nystroem on the session's tensors.
        OAS  % OAS on the session's tensors.
        OPTICS  % OPTICS on the session's tensors.
        OneClassSVM  % OneClassSVM on the session's tensors.
        OneCycleLR  % OneCycleLR on the session's tensors.
        OneHotEncoder  % OneHotEncoder on the session's tensors.
        OneVsOneClassifier  % OneVsOneClassifier on the session's tensors.
        OneVsRestClassifier  % OneVsRestClassifier on the session's tensors.
        OptimizedTheta  % OptimizedTheta on the session's tensors.
        OrderedRMSE  % OrderedRMSE on the session's tensors.
        OrdinalEncoder  % OrdinalEncoder on the session's tensors.
        OrdinaryKriging  % OrdinaryKriging on the session's tensors.
        OrdinaryKriging3D  % OrdinaryKriging3D on the session's tensors.
        OrthogonalMatchingPursuit  % OrthogonalMatchingPursuit on the session's tensors.
        OrthogonalMatchingPursuitCV  % OrthogonalMatchingPursuitCV on the session's tensors.
        OutputCodeClassifier  % OutputCodeClassifier on the session's tensors.
        PAGA  % PAGA on the session's tensors.
        PCA  % PCA on the session's tensors.
        PLSCanonical  % PLSCanonical on the session's tensors.
        PLSRegression  % PLSRegression on the session's tensors.
        PLSSVD  % PLSSVD on the session's tensors.
        PReLU  % PReLU on the session's tensors.
        PageRank  % PageRank on the session's tensors.
        PairwiseKernel  % PairwiseKernel on the session's tensors.
        ParallelTempering  % ParallelTempering on the session's tensors.
        ParamGroup  % ParamGroup on the session's tensors.
        ParameterGrid  % ParameterGrid on the session's tensors.
        ParameterSampler  % ParameterSampler on the session's tensors.
        ParticleFilter  % ParticleFilter on the session's tensors.
        PartitionedProgram  % PartitionedProgram on the session's tensors.
        PassiveAggressiveClassifier  % PassiveAggressiveClassifier on the session's tensors.
        PassiveAggressiveRegressor  % PassiveAggressiveRegressor on the session's tensors.
        PatchExtractor  % PatchExtractor on the session's tensors.
        Pelt  % Pelt on the session's tensors.
        Perceptron  % Perceptron on the session's tensors.
        PermutationExplainer  % PermutationExplainer on the session's tensors.
        PermutationMethod  % PermutationMethod on the session's tensors.
        PhenoGraph  % PhenoGraph on the session's tensors.
        Pipeline  % Pipeline on the session's tensors.
        PixelShuffle  % PixelShuffle on the session's tensors.
        PixelUnshuffle  % PixelUnshuffle on the session's tensors.
        Poisson  % Poisson on the session's tensors.
        PoissonDisk  % PoissonDisk on the session's tensors.
        PoissonNLLLoss  % PoissonNLLLoss on the session's tensors.
        PoissonRegressor  % PoissonRegressor on the session's tensors.
        PolynomialCountSketch  % PolynomialCountSketch on the session's tensors.
        PolynomialFeatures  % PolynomialFeatures on the session's tensors.
        PolynomialLR  % PolynomialLR on the session's tensors.
        PowerTransformer  % PowerTransformer on the session's tensors.
        PredefinedSplit  % PredefinedSplit on the session's tensors.
        Product  % Product on the session's tensors.
        Program  % Program on the session's tensors.
        ProphetForecaster  % ProphetForecaster on the session's tensors.
        QNRegressor  % QNRegressor on the session's tensors.
        QuadraticDiscriminantAnalysis  % QuadraticDiscriminantAnalysis on the session's tensors.
        QuadraticProgram  % QuadraticProgram on the session's tensors.
        QuantileRegressor  % QuantileRegressor on the session's tensors.
        QuantileTransformer  % QuantileTransformer on the session's tensors.
        RANSACRegressor  % RANSACRegressor on the session's tensors.
        RAdam  % RAdam on the session's tensors.
        RBF  % RBF on the session's tensors.
        RBFSampler  % RBFSampler on the session's tensors.
        RFE  % RFE on the session's tensors.
        RFECV  % RFECV on the session's tensors.
        RMSNorm  % RMSNorm on the session's tensors.
        RMSprop  % RMSprop on the session's tensors.
        RNN  % RNN on the session's tensors.
        RNNClassifier  % RNNClassifier on the session's tensors.
        RNNRegressor  % RNNRegressor on the session's tensors.
        RadiusNeighborsClassifier  % RadiusNeighborsClassifier on the session's tensors.
        RadiusNeighborsRegressor  % RadiusNeighborsRegressor on the session's tensors.
        RadiusNeighborsTransformer  % RadiusNeighborsTransformer on the session's tensors.
        RandomForestClassifier  % RandomForestClassifier on the session's tensors.
        RandomForestRegressor  % RandomForestRegressor on the session's tensors.
        RandomStream  % RandomStream on the session's tensors.
        RandomSurvivalForest  % RandomSurvivalForest on the session's tensors.
        RandomTreesEmbedding  % RandomTreesEmbedding on the session's tensors.
        RandomWalkMetropolis  % RandomWalkMetropolis on the session's tensors.
        RandomizedSearchCV  % RandomizedSearchCV on the session's tensors.
        RationalQuadratic  % RationalQuadratic on the session's tensors.
        ReLU  % ReLU on the session's tensors.
        ReLU6  % ReLU6 on the session's tensors.
        RealSHT  % RealSHT on the session's tensors.
        RealVectorSHT  % RealVectorSHT on the session's tensors.
        ReduceLROnPlateau  % ReduceLROnPlateau on the session's tensors.
        ReflectionPad1d  % ReflectionPad1d on the session's tensors.
        ReflectionPad2d  % ReflectionPad2d on the session's tensors.
        RegressOut  % RegressOut on the session's tensors.
        RegressorChain  % RegressorChain on the session's tensors.
        RepeatedKFold  % RepeatedKFold on the session's tensors.
        RepeatedStratifiedKFold  % RepeatedStratifiedKFold on the session's tensors.
        ReplicationPad1d  % ReplicationPad1d on the session's tensors.
        ReplicationPad2d  % ReplicationPad2d on the session's tensors.
        Ridge  % Ridge on the session's tensors.
        RidgeCV  % RidgeCV on the session's tensors.
        RidgeClassifier  % RidgeClassifier on the session's tensors.
        RidgeClassifierCV  % RidgeClassifierCV on the session's tensors.
        RobustScaler  % RobustScaler on the session's tensors.
        Rocket  % Rocket on the session's tensors.
        SAGEConv  % SAGEConv on the session's tensors.
        SCVI  % SCVI on the session's tensors.
        SELU  % SELU on the session's tensors.
        SGD  % SGD on the session's tensors.
        SGDClassifier  % SGDClassifier on the session's tensors.
        SGDOneClassSVM  % SGDOneClassSVM on the session's tensors.
        SGDRegressor  % SGDRegressor on the session's tensors.
        SGHMC  % SGHMC on the session's tensors.
        SGLD  % SGLD on the session's tensors.
        SLearner  % SLearner on the session's tensors.
        SPoC  % SPoC on the session's tensors.
        STL  % STL on the session's tensors.
        SVC  % SVC on the session's tensors.
        SVGP  % SVGP on the session's tensors.
        SVR  % SVR on the session's tensors.
        SafetensorsFile  % SafetensorsFile on the session's tensors.
        Scrublet  % Scrublet on the session's tensors.
        SelectFdr  % SelectFdr on the session's tensors.
        SelectFpr  % SelectFpr on the session's tensors.
        SelectFromModel  % SelectFromModel on the session's tensors.
        SelectFwe  % SelectFwe on the session's tensors.
        SelectKBest  % SelectKBest on the session's tensors.
        SelectPercentile  % SelectPercentile on the session's tensors.
        SelfOrganizingMap  % SelfOrganizingMap on the session's tensors.
        SelfTrainingClassifier  % SelfTrainingClassifier on the session's tensors.
        Sequential  % Sequential on the session's tensors.
        SequentialFeatureSelector  % SequentialFeatureSelector on the session's tensors.
        SequentialLR  % SequentialLR on the session's tensors.
        ShrunkCovariance  % ShrunkCovariance on the session's tensors.
        ShuffleSplit  % ShuffleSplit on the session's tensors.
        SiLU  % SiLU on the session's tensors.
        Sigmoid  % Sigmoid on the session's tensors.
        SimpleImputer  % SimpleImputer on the session's tensors.
        SimpleKriging  % SimpleKriging on the session's tensors.
        SingleCellData  % SingleCellData on the session's tensors.
        SkewedChi2Sampler  % SkewedChi2Sampler on the session's tensors.
        SliceSampler  % SliceSampler on the session's tensors.
        SmoothL1Loss  % SmoothL1Loss on the session's tensors.
        Sobol  % Sobol on the session's tensors.
        SoftMarginLoss  % SoftMarginLoss on the session's tensors.
        Softmax  % Softmax on the session's tensors.
        Softmin  % Softmin on the session's tensors.
        Softplus  % Softplus on the session's tensors.
        Softshrink  % Softshrink on the session's tensors.
        Softsign  % Softsign on the session's tensors.
        SparseCoder  % SparseCoder on the session's tensors.
        SparsePCA  % SparsePCA on the session's tensors.
        SparseRandomProjection  % SparseRandomProjection on the session's tensors.
        Sparsemax  % Sparsemax on the session's tensors.
        SpectralBiclustering  % SpectralBiclustering on the session's tensors.
        SpectralClustering  % SpectralClustering on the session's tensors.
        SpectralCoclustering  % SpectralCoclustering on the session's tensors.
        SpectralEmbedding  % SpectralEmbedding on the session's tensors.
        SplineTransformer  % SplineTransformer on the session's tensors.
        SplitConformalClassifier  % SplitConformalClassifier on the session's tensors.
        SplitConformalRegressor  % SplitConformalRegressor on the session's tensors.
        StackingClassifier  % StackingClassifier on the session's tensors.
        StackingRegressor  % StackingRegressor on the session's tensors.
        StandardScaler  % StandardScaler on the session's tensors.
        StepLR  % StepLR on the session's tensors.
        StochVol  % StochVol on the session's tensors.
        StratifiedGroupKFold  % StratifiedGroupKFold on the session's tensors.
        StratifiedKFold  % StratifiedKFold on the session's tensors.
        StratifiedShuffleSplit  % StratifiedShuffleSplit on the session's tensors.
        StudentTCopula  % StudentTCopula on the session's tensors.
        Sum  % Sum on the session's tensors.
        TLearner  % TLearner on the session's tensors.
        TSNE  % TSNE on the session's tensors.
        Tanh  % Tanh on the session's tensors.
        Tanhshrink  % Tanhshrink on the session's tensors.
        TanimotoKernel  % TanimotoKernel on the session's tensors.
        TargetEncoder  % TargetEncoder on the session's tensors.
        TensorInfo  % TensorInfo on the session's tensors.
        TfidfTransformer  % TfidfTransformer on the session's tensors.
        TfidfVectorizer  % TfidfVectorizer on the session's tensors.
        TheilSenRegressor  % TheilSenRegressor on the session's tensors.
        Theta  % Theta on the session's tensors.
        Threshold  % Threshold on the session's tensors.
        TimeSeriesKMeans  % TimeSeriesKMeans on the session's tensors.
        TimeSeriesSplit  % TimeSeriesSplit on the session's tensors.
        TokenBatches  % TokenBatches on the session's tensors.
        TokenCrossEntropyLoss  % TokenCrossEntropyLoss on the session's tensors.
        TokenizedCorpus  % TokenizedCorpus on the session's tensors.
        Tokenizer  % Tokenizer on the session's tensors.
        TotalCountNormalizer  % TotalCountNormalizer on the session's tensors.
        TrainedBpeVocabulary  % TrainedBpeVocabulary on the session's tensors.
        TransformedTargetRegressor  % TransformedTargetRegressor on the session's tensors.
        TransformerBlock  % TransformerBlock on the session's tensors.
        TransformerDecodeSession  % TransformerDecodeSession on the session's tensors.
        TransformerDecoderLayer  % TransformerDecoderLayer on the session's tensors.
        TransformerEncoderLayer  % TransformerEncoderLayer on the session's tensors.
        TransformerState  % TransformerState on the session's tensors.
        TreeExplainer  % TreeExplainer on the session's tensors.
        TruncatedSVD  % TruncatedSVD on the session's tensors.
        TunedThresholdClassifierCV  % TunedThresholdClassifierCV on the session's tensors.
        TweedieRegressor  % TweedieRegressor on the session's tensors.
        UMAP  % UMAP on the session's tensors.
        UniversalKriging  % UniversalKriging on the session's tensors.
        UnobservedComponents  % UnobservedComponents on the session's tensors.
        UnscentedKalmanFilter  % UnscentedKalmanFilter on the session's tensors.
        Upsample  % Upsample on the session's tensors.
        UserModel  % UserModel on the session's tensors.
        UserObjective  % UserObjective on the session's tensors.
        UserStateSpace  % UserStateSpace on the session's tensors.
        VAR  % VAR on the session's tensors.
        VarianceThreshold  % VarianceThreshold on the session's tensors.
        VariogramModel  % VariogramModel on the session's tensors.
        VotingClassifier  % VotingClassifier on the session's tensors.
        VotingRegressor  % VotingRegressor on the session's tensors.
        WarmupCosineLR  % WarmupCosineLR on the session's tensors.
        WarmupLinearLR  % WarmupLinearLR on the session's tensors.
        WaveletPacket  % WaveletPacket on the session's tensors.
        WeibullAFTFitter  % WeibullAFTFitter on the session's tensors.
        WhiteKernel  % WhiteKernel on the session's tensors.
        Worker  % Worker on the session's tensors.
        XLearner  % XLearner on the session's tensors.
        Xdawn  % Xdawn on the session's tensors.
        ZeroPad1d  % ZeroPad1d on the session's tensors.
        ZeroPad2d  % ZeroPad2d on the session's tensors.
        make_scorer  % make_scorer on the session's tensors.
    end

    methods
        function obj = Session(varargin)
            obj@mojolearn.Model('Session', varargin{:});
        end

        function v = get.LanguageModelTrainer(obj), v = mojolearn.SessionFunctions(obj, 'LanguageModelTrainer'); end
        function v = get.adapters(obj), v = mojolearn.SessionFunctions(obj, 'adapters'); end
        function v = get.astro(obj), v = mojolearn.SessionFunctions(obj, 'astro'); end
        function v = get.bandits(obj), v = mojolearn.SessionFunctions(obj, 'bandits'); end
        function v = get.base(obj), v = mojolearn.SessionFunctions(obj, 'base'); end
        function v = get.bayes(obj), v = mojolearn.SessionFunctions(obj, 'bayes'); end
        function v = get.bayesopt(obj), v = mojolearn.SessionFunctions(obj, 'bayesopt'); end
        function v = get.calibration(obj), v = mojolearn.SessionFunctions(obj, 'calibration'); end
        function v = get.catalog(obj), v = mojolearn.SessionFunctions(obj, 'catalog'); end
        function v = get.causal(obj), v = mojolearn.SessionFunctions(obj, 'causal'); end
        function v = get.cde(obj), v = mojolearn.SessionFunctions(obj, 'cde'); end
        function v = get.chem(obj), v = mojolearn.SessionFunctions(obj, 'chem'); end
        function v = get.cluster(obj), v = mojolearn.SessionFunctions(obj, 'cluster'); end
        function v = get.compose(obj), v = mojolearn.SessionFunctions(obj, 'compose'); end
        function v = get.conformal(obj), v = mojolearn.SessionFunctions(obj, 'conformal'); end
        function v = get.constants(obj), v = mojolearn.SessionFunctions(obj, 'constants'); end
        function v = get.control(obj), v = mojolearn.SessionFunctions(obj, 'control'); end
        function v = get.coupling(obj), v = mojolearn.SessionFunctions(obj, 'coupling'); end
        function v = get.covariance(obj), v = mojolearn.SessionFunctions(obj, 'covariance'); end
        function v = get.cross_vendor(obj), v = mojolearn.SessionFunctions(obj, 'cross_vendor'); end
        function v = get.cvxlayers(obj), v = mojolearn.SessionFunctions(obj, 'cvxlayers'); end
        function v = get.dae(obj), v = mojolearn.SessionFunctions(obj, 'dae'); end
        function v = get.datasets(obj), v = mojolearn.SessionFunctions(obj, 'datasets'); end
        function v = get.dde(obj), v = mojolearn.SessionFunctions(obj, 'dde'); end
        function v = get.decomposition(obj), v = mojolearn.SessionFunctions(obj, 'decomposition'); end
        function v = get.diagnostics(obj), v = mojolearn.SessionFunctions(obj, 'diagnostics'); end
        function v = get.differentiate(obj), v = mojolearn.SessionFunctions(obj, 'differentiate'); end
        function v = get.dmd(obj), v = mojolearn.SessionFunctions(obj, 'dmd'); end
        function v = get.ecg(obj), v = mojolearn.SessionFunctions(obj, 'ecg'); end
        function v = get.ensemble(obj), v = mojolearn.SessionFunctions(obj, 'ensemble'); end
        function v = get.exporters(obj), v = mojolearn.SessionFunctions(obj, 'exporters'); end
        function v = get.feature_extraction(obj), v = mojolearn.SessionFunctions(obj, 'feature_extraction'); end
        function v = get.feature_selection(obj), v = mojolearn.SessionFunctions(obj, 'feature_selection'); end
        function v = get.fem(obj), v = mojolearn.SessionFunctions(obj, 'fem'); end
        function v = get.fftpack(obj), v = mojolearn.SessionFunctions(obj, 'fftpack'); end
        function v = get.image(obj), v = mojolearn.SessionFunctions(obj, 'image'); end
        function v = get.importers(obj), v = mojolearn.SessionFunctions(obj, 'importers'); end
        function v = get.infer(obj), v = mojolearn.SessionFunctions(obj, 'infer'); end
        function v = get.inspection(obj), v = mojolearn.SessionFunctions(obj, 'inspection'); end
        function v = get.integrate(obj), v = mojolearn.SessionFunctions(obj, 'integrate'); end
        function v = get.io(obj), v = mojolearn.SessionFunctions(obj, 'io'); end
        function v = get.isotonic(obj), v = mojolearn.SessionFunctions(obj, 'isotonic'); end
        function v = get.kinetics(obj), v = mojolearn.SessionFunctions(obj, 'kinetics'); end
        function v = get.linalg(obj), v = mojolearn.SessionFunctions(obj, 'linalg'); end
        function v = get.linear_model(obj), v = mojolearn.SessionFunctions(obj, 'linear_model'); end
        function v = get.lm_corpus(obj), v = mojolearn.SessionFunctions(obj, 'lm_corpus'); end
        function v = get.lowbit(obj), v = mojolearn.SessionFunctions(obj, 'lowbit'); end
        function v = get.manifold(obj), v = mojolearn.SessionFunctions(obj, 'manifold'); end
        function v = get.manifoldopt(obj), v = mojolearn.SessionFunctions(obj, 'manifoldopt'); end
        function v = get.mcrisk(obj), v = mojolearn.SessionFunctions(obj, 'mcrisk'); end
        function v = get.mechanics(obj), v = mojolearn.SessionFunctions(obj, 'mechanics'); end
        function v = get.medimg(obj), v = mojolearn.SessionFunctions(obj, 'medimg'); end
        function v = get.metrics(obj), v = mojolearn.SessionFunctions(obj, 'metrics'); end
        function v = get.model_selection(obj), v = mojolearn.SessionFunctions(obj, 'model_selection'); end
        function v = get.models(obj), v = mojolearn.SessionFunctions(obj, 'models'); end
        function v = get.moo(obj), v = mojolearn.SessionFunctions(obj, 'moo'); end
        function v = get.ndimage(obj), v = mojolearn.SessionFunctions(obj, 'ndimage'); end
        function v = get.neighbors(obj), v = mojolearn.SessionFunctions(obj, 'neighbors'); end
        function v = get.neuralops(obj), v = mojolearn.SessionFunctions(obj, 'neuralops'); end
        function v = get.nn(obj), v = mojolearn.SessionFunctions(obj, 'nn'); end
        function v = get.odr(obj), v = mojolearn.SessionFunctions(obj, 'odr'); end
        function v = get.ops(obj), v = mojolearn.SessionFunctions(obj, 'ops'); end
        function v = get.optimize(obj), v = mojolearn.SessionFunctions(obj, 'optimize'); end
        function v = get.ot(obj), v = mojolearn.SessionFunctions(obj, 'ot'); end
        function v = get.parallel_training(obj), v = mojolearn.SessionFunctions(obj, 'parallel_training'); end
        function v = get.pce(obj), v = mojolearn.SessionFunctions(obj, 'pce'); end
        function v = get.pde(obj), v = mojolearn.SessionFunctions(obj, 'pde'); end
        function v = get.pharmacometrics(obj), v = mojolearn.SessionFunctions(obj, 'pharmacometrics'); end
        function v = get.pharmadev(obj), v = mojolearn.SessionFunctions(obj, 'pharmadev'); end
        function v = get.portfolio(obj), v = mojolearn.SessionFunctions(obj, 'portfolio'); end
        function v = get.preprocessing(obj), v = mojolearn.SessionFunctions(obj, 'preprocessing'); end
        function v = get.random_projection(obj), v = mojolearn.SessionFunctions(obj, 'random_projection'); end
        function v = get.recsys(obj), v = mojolearn.SessionFunctions(obj, 'recsys'); end
        function v = get.resample(obj), v = mojolearn.SessionFunctions(obj, 'resample'); end
        function v = get.rl(obj), v = mojolearn.SessionFunctions(obj, 'rl'); end
        function v = get.sde(obj), v = mojolearn.SessionFunctions(obj, 'sde'); end
        function v = get.sensitivity(obj), v = mojolearn.SessionFunctions(obj, 'sensitivity'); end
        function v = get.signal(obj), v = mojolearn.SessionFunctions(obj, 'signal'); end
        function v = get.sindy(obj), v = mojolearn.SessionFunctions(obj, 'sindy'); end
        function v = get.sparse(obj), v = mojolearn.SessionFunctions(obj, 'sparse'); end
        function v = get.spatial(obj), v = mojolearn.SessionFunctions(obj, 'spatial'); end
        function v = get.special(obj), v = mojolearn.SessionFunctions(obj, 'special'); end
        function v = get.statespace(obj), v = mojolearn.SessionFunctions(obj, 'statespace'); end
        function v = get.stats(obj), v = mojolearn.SessionFunctions(obj, 'stats'); end
        function v = get.streaming(obj), v = mojolearn.SessionFunctions(obj, 'streaming'); end
        function v = get.survival(obj), v = mojolearn.SessionFunctions(obj, 'survival'); end
        function v = get.svm(obj), v = mojolearn.SessionFunctions(obj, 'svm'); end
        function v = get.training(obj), v = mojolearn.SessionFunctions(obj, 'training'); end
        function v = get.tree(obj), v = mojolearn.SessionFunctions(obj, 'tree'); end
        function v = get.tsml(obj), v = mojolearn.SessionFunctions(obj, 'tsml'); end
        function v = get.utils(obj), v = mojolearn.SessionFunctions(obj, 'utils'); end
        function v = get.verification(obj), v = mojolearn.SessionFunctions(obj, 'verification'); end
        function v = get.array_astype(obj), v = mojolearn.SessionFunctions(obj, 'array_astype'); end
        function v = get.array_reduce(obj), v = mojolearn.SessionFunctions(obj, 'array_reduce'); end
        function v = get.brier_score(obj), v = mojolearn.SessionFunctions(obj, 'brier_score'); end
        function v = get.characteristic_stability_index(obj), v = mojolearn.SessionFunctions(obj, 'characteristic_stability_index'); end
        function v = get.check(obj), v = mojolearn.SessionFunctions(obj, 'check'); end
        function v = get.check_verdict(obj), v = mojolearn.SessionFunctions(obj, 'check_verdict'); end
        function v = get.cite(obj), v = mojolearn.SessionFunctions(obj, 'cite'); end
        function v = get.co_occurrence(obj), v = mojolearn.SessionFunctions(obj, 'co_occurrence'); end
        function v = get.concordance_index(obj), v = mojolearn.SessionFunctions(obj, 'concordance_index'); end
        function v = get.concordance_index_censored(obj), v = mojolearn.SessionFunctions(obj, 'concordance_index_censored'); end
        function v = get.concordance_index_ipcw(obj), v = mojolearn.SessionFunctions(obj, 'concordance_index_ipcw'); end
        function v = get.conformance_diff(obj), v = mojolearn.SessionFunctions(obj, 'conformance_diff'); end
        function v = get.conformance_export(obj), v = mojolearn.SessionFunctions(obj, 'conformance_export'); end
        function v = get.conformance_validate(obj), v = mojolearn.SessionFunctions(obj, 'conformance_validate'); end
        function v = get.cumulative_dynamic_auc(obj), v = mojolearn.SessionFunctions(obj, 'cumulative_dynamic_auc'); end
        function v = get.device_plan_log(obj), v = mojolearn.SessionFunctions(obj, 'device_plan_log'); end
        function v = get.digest(obj), v = mojolearn.SessionFunctions(obj, 'digest'); end
        function v = get.fingerprint_distances(obj), v = mojolearn.SessionFunctions(obj, 'fingerprint_distances'); end
        function v = get.fingerprint_kneighbors(obj), v = mojolearn.SessionFunctions(obj, 'fingerprint_kneighbors'); end
        function v = get.fingerprint_radius_neighbors_graph(obj), v = mojolearn.SessionFunctions(obj, 'fingerprint_radius_neighbors_graph'); end
        function v = get.get_config(obj), v = mojolearn.SessionFunctions(obj, 'get_config'); end
        function v = get.gpu_arch(obj), v = mojolearn.SessionFunctions(obj, 'gpu_arch'); end
        function v = get.gpu_arch_how(obj), v = mojolearn.SessionFunctions(obj, 'gpu_arch_how'); end
        function v = get.integrated_brier_score(obj), v = mojolearn.SessionFunctions(obj, 'integrated_brier_score'); end
        function v = get.knn_graph(obj), v = mojolearn.SessionFunctions(obj, 'knn_graph'); end
        function v = get.kpss_test(obj), v = mojolearn.SessionFunctions(obj, 'kpss_test'); end
        function v = get.layer_norm_backward(obj), v = mojolearn.SessionFunctions(obj, 'layer_norm_backward'); end
        function v = get.layer_norm_forward(obj), v = mojolearn.SessionFunctions(obj, 'layer_norm_forward'); end
        function v = get.logistic_conf_int(obj), v = mojolearn.SessionFunctions(obj, 'logistic_conf_int'); end
        function v = get.logistic_inference(obj), v = mojolearn.SessionFunctions(obj, 'logistic_inference'); end
        function v = get.logrank_test(obj), v = mojolearn.SessionFunctions(obj, 'logrank_test'); end
        function v = get.median(obj), v = mojolearn.SessionFunctions(obj, 'median'); end
        function v = get.minmax_similarity(obj), v = mojolearn.SessionFunctions(obj, 'minmax_similarity'); end
        function v = get.multivariate_logrank_test(obj), v = mojolearn.SessionFunctions(obj, 'multivariate_logrank_test'); end
        function v = get.nanmedian(obj), v = mojolearn.SessionFunctions(obj, 'nanmedian'); end
        function v = get.nanpercentile(obj), v = mojolearn.SessionFunctions(obj, 'nanpercentile'); end
        function v = get.nanquantile(obj), v = mojolearn.SessionFunctions(obj, 'nanquantile'); end
        function v = get.neighbors_graph(obj), v = mojolearn.SessionFunctions(obj, 'neighbors_graph'); end
        function v = get.nhood_enrichment(obj), v = mojolearn.SessionFunctions(obj, 'nhood_enrichment'); end
        function v = get.numeric_mode(obj), v = mojolearn.SessionFunctions(obj, 'numeric_mode'); end
        function v = get.numeric_profile(obj), v = mojolearn.SessionFunctions(obj, 'numeric_profile'); end
        function v = get.numeric_profile_measured(obj), v = mojolearn.SessionFunctions(obj, 'numeric_profile_measured'); end
        function v = get.numeric_profiles(obj), v = mojolearn.SessionFunctions(obj, 'numeric_profiles'); end
        function v = get.percentile(obj), v = mojolearn.SessionFunctions(obj, 'percentile'); end
        function v = get.population_stability_index(obj), v = mojolearn.SessionFunctions(obj, 'population_stability_index'); end
        function v = get.quantile(obj), v = mojolearn.SessionFunctions(obj, 'quantile'); end
        function v = get.rank_genes_groups(obj), v = mojolearn.SessionFunctions(obj, 'rank_genes_groups'); end
        function v = get.recipe(obj), v = mojolearn.SessionFunctions(obj, 'recipe'); end
        function v = get.refine(obj), v = mojolearn.SessionFunctions(obj, 'refine'); end
        function v = get.resident_close(obj), v = mojolearn.SessionFunctions(obj, 'resident_close'); end
        function v = get.resident_open(obj), v = mojolearn.SessionFunctions(obj, 'resident_open'); end
        function v = get.resident_stats(obj), v = mojolearn.SessionFunctions(obj, 'resident_stats'); end
        function v = get.ripley(obj), v = mojolearn.SessionFunctions(obj, 'ripley'); end
        function v = get.runtime_report(obj), v = mojolearn.SessionFunctions(obj, 'runtime_report'); end
        function v = get.scorecard_ks(obj), v = mojolearn.SessionFunctions(obj, 'scorecard_ks'); end
        function v = get.scorecard_points(obj), v = mojolearn.SessionFunctions(obj, 'scorecard_points'); end
        function v = get.scorecard_score(obj), v = mojolearn.SessionFunctions(obj, 'scorecard_score'); end
        function v = get.select_d(obj), v = mojolearn.SessionFunctions(obj, 'select_d'); end
        function v = get.select_features_by_iv(obj), v = mojolearn.SessionFunctions(obj, 'select_features_by_iv'); end
        function v = get.set_config(obj), v = mojolearn.SessionFunctions(obj, 'set_config'); end
        function v = get.set_numeric_mode(obj), v = mojolearn.SessionFunctions(obj, 'set_numeric_mode'); end
        function v = get.set_numeric_profile(obj), v = mojolearn.SessionFunctions(obj, 'set_numeric_profile'); end
        function v = get.shared_neighbors_graph(obj), v = mojolearn.SessionFunctions(obj, 'shared_neighbors_graph'); end
        function v = get.spatial_autocorr(obj), v = mojolearn.SessionFunctions(obj, 'spatial_autocorr'); end
        function v = get.spatial_neighbors(obj), v = mojolearn.SessionFunctions(obj, 'spatial_neighbors'); end
        function v = get.standard_bins(obj), v = mojolearn.SessionFunctions(obj, 'standard_bins'); end
        function v = get.tanimoto_similarity(obj), v = mojolearn.SessionFunctions(obj, 'tanimoto_similarity'); end
        function v = get.vario_estimate(obj), v = mojolearn.SessionFunctions(obj, 'vario_estimate'); end
        function v = get.vendor(obj), v = mojolearn.SessionFunctions(obj, 'vendor'); end
        function v = get.woe_binning(obj), v = mojolearn.SessionFunctions(obj, 'woe_binning'); end
        function v = get.woe_transform(obj), v = mojolearn.SessionFunctions(obj, 'woe_transform'); end
        function v = get.AFNO2D(obj), v = mojolearn.SessionFunctions(obj, 'AFNO2D'); end
        function v = get.ARDRegression(obj), v = mojolearn.SessionFunctions(obj, 'ARDRegression'); end
        function v = get.ARIMA(obj), v = mojolearn.SessionFunctions(obj, 'ARIMA'); end
        function v = get.AalenJohansenFitter(obj), v = mojolearn.SessionFunctions(obj, 'AalenJohansenFitter'); end
        function v = get.AdaBoostClassifier(obj), v = mojolearn.SessionFunctions(obj, 'AdaBoostClassifier'); end
        function v = get.AdaBoostRegressor(obj), v = mojolearn.SessionFunctions(obj, 'AdaBoostRegressor'); end
        function v = get.Adadelta(obj), v = mojolearn.SessionFunctions(obj, 'Adadelta'); end
        function v = get.Adafactor(obj), v = mojolearn.SessionFunctions(obj, 'Adafactor'); end
        function v = get.Adagrad(obj), v = mojolearn.SessionFunctions(obj, 'Adagrad'); end
        function v = get.Adam(obj), v = mojolearn.SessionFunctions(obj, 'Adam'); end
        function v = get.AdamW(obj), v = mojolearn.SessionFunctions(obj, 'AdamW'); end
        function v = get.Adamax(obj), v = mojolearn.SessionFunctions(obj, 'Adamax'); end
        function v = get.AdaptiveAvgPool1d(obj), v = mojolearn.SessionFunctions(obj, 'AdaptiveAvgPool1d'); end
        function v = get.AdaptiveAvgPool2d(obj), v = mojolearn.SessionFunctions(obj, 'AdaptiveAvgPool2d'); end
        function v = get.AdaptiveAvgPool3d(obj), v = mojolearn.SessionFunctions(obj, 'AdaptiveAvgPool3d'); end
        function v = get.AdaptiveMaxPool1d(obj), v = mojolearn.SessionFunctions(obj, 'AdaptiveMaxPool1d'); end
        function v = get.AdaptiveMaxPool2d(obj), v = mojolearn.SessionFunctions(obj, 'AdaptiveMaxPool2d'); end
        function v = get.AdditiveChi2Sampler(obj), v = mojolearn.SessionFunctions(obj, 'AdditiveChi2Sampler'); end
        function v = get.AffinityPropagation(obj), v = mojolearn.SessionFunctions(obj, 'AffinityPropagation'); end
        function v = get.AgglomerativeClustering(obj), v = mojolearn.SessionFunctions(obj, 'AgglomerativeClustering'); end
        function v = get.AlternatingLeastSquares(obj), v = mojolearn.SessionFunctions(obj, 'AlternatingLeastSquares'); end
        function v = get.Anderson(obj), v = mojolearn.SessionFunctions(obj, 'Anderson'); end
        function v = get.ArcsinhTransformer(obj), v = mojolearn.SessionFunctions(obj, 'ArcsinhTransformer'); end
        function v = get.AutoARIMA(obj), v = mojolearn.SessionFunctions(obj, 'AutoARIMA'); end
        function v = get.AutoTheta(obj), v = mojolearn.SessionFunctions(obj, 'AutoTheta'); end
        function v = get.Autoregressive(obj), v = mojolearn.SessionFunctions(obj, 'Autoregressive'); end
        function v = get.AvgPool1d(obj), v = mojolearn.SessionFunctions(obj, 'AvgPool1d'); end
        function v = get.AvgPool2d(obj), v = mojolearn.SessionFunctions(obj, 'AvgPool2d'); end
        function v = get.AvgPool3d(obj), v = mojolearn.SessionFunctions(obj, 'AvgPool3d'); end
        function v = get.BCELoss(obj), v = mojolearn.SessionFunctions(obj, 'BCELoss'); end
        function v = get.BCEWithLogitsLoss(obj), v = mojolearn.SessionFunctions(obj, 'BCEWithLogitsLoss'); end
        function v = get.BaggingClassifier(obj), v = mojolearn.SessionFunctions(obj, 'BaggingClassifier'); end
        function v = get.BaggingRegressor(obj), v = mojolearn.SessionFunctions(obj, 'BaggingRegressor'); end
        function v = get.BallTree(obj), v = mojolearn.SessionFunctions(obj, 'BallTree'); end
        function v = get.BasicBlock(obj), v = mojolearn.SessionFunctions(obj, 'BasicBlock'); end
        function v = get.BatchFeed(obj), v = mojolearn.SessionFunctions(obj, 'BatchFeed'); end
        function v = get.BatchNorm1d(obj), v = mojolearn.SessionFunctions(obj, 'BatchNorm1d'); end
        function v = get.BatchNorm2d(obj), v = mojolearn.SessionFunctions(obj, 'BatchNorm2d'); end
        function v = get.BatchNorm3d(obj), v = mojolearn.SessionFunctions(obj, 'BatchNorm3d'); end
        function v = get.BatchSource(obj), v = mojolearn.SessionFunctions(obj, 'BatchSource'); end
        function v = get.BayesianGaussianMixture(obj), v = mojolearn.SessionFunctions(obj, 'BayesianGaussianMixture'); end
        function v = get.BayesianRidge(obj), v = mojolearn.SessionFunctions(obj, 'BayesianRidge'); end
        function v = get.BearingsOnly(obj), v = mojolearn.SessionFunctions(obj, 'BearingsOnly'); end
        function v = get.BernoulliNB(obj), v = mojolearn.SessionFunctions(obj, 'BernoulliNB'); end
        function v = get.BernoulliRBM(obj), v = mojolearn.SessionFunctions(obj, 'BernoulliRBM'); end
        function v = get.Binarizer(obj), v = mojolearn.SessionFunctions(obj, 'Binarizer'); end
        function v = get.Binomial(obj), v = mojolearn.SessionFunctions(obj, 'Binomial'); end
        function v = get.Birch(obj), v = mojolearn.SessionFunctions(obj, 'Birch'); end
        function v = get.BisectingKMeans(obj), v = mojolearn.SessionFunctions(obj, 'BisectingKMeans'); end
        function v = get.BootstrapMethod(obj), v = mojolearn.SessionFunctions(obj, 'BootstrapMethod'); end
        function v = get.BpeTokenizer(obj), v = mojolearn.SessionFunctions(obj, 'BpeTokenizer'); end
        function v = get.BpeVocabularyTrainer(obj), v = mojolearn.SessionFunctions(obj, 'BpeVocabularyTrainer'); end
        function v = get.BroydenFirst(obj), v = mojolearn.SessionFunctions(obj, 'BroydenFirst'); end
        function v = get.BroydenSecond(obj), v = mojolearn.SessionFunctions(obj, 'BroydenSecond'); end
        function v = get.CCA(obj), v = mojolearn.SessionFunctions(obj, 'CCA'); end
        function v = get.CELU(obj), v = mojolearn.SessionFunctions(obj, 'CELU'); end
        function v = get.CNNClassifier(obj), v = mojolearn.SessionFunctions(obj, 'CNNClassifier'); end
        function v = get.CSP(obj), v = mojolearn.SessionFunctions(obj, 'CSP'); end
        function v = get.CTCLoss(obj), v = mojolearn.SessionFunctions(obj, 'CTCLoss'); end
        function v = get.CagraIndex(obj), v = mojolearn.SessionFunctions(obj, 'CagraIndex'); end
        function v = get.CalibratedClassifierCV(obj), v = mojolearn.SessionFunctions(obj, 'CalibratedClassifierCV'); end
        function v = get.CategoricalHMM(obj), v = mojolearn.SessionFunctions(obj, 'CategoricalHMM'); end
        function v = get.CategoricalNB(obj), v = mojolearn.SessionFunctions(obj, 'CategoricalNB'); end
        function v = get.CausalLM(obj), v = mojolearn.SessionFunctions(obj, 'CausalLM'); end
        function v = get.CausalLMState(obj), v = mojolearn.SessionFunctions(obj, 'CausalLMState'); end
        function v = get.CauseSpecificCoxFitter(obj), v = mojolearn.SessionFunctions(obj, 'CauseSpecificCoxFitter'); end
        function v = get.ChainedScheduler(obj), v = mojolearn.SessionFunctions(obj, 'ChainedScheduler'); end
        function v = get.Checkpoint(obj), v = mojolearn.SessionFunctions(obj, 'Checkpoint'); end
        function v = get.Cholesky(obj), v = mojolearn.SessionFunctions(obj, 'Cholesky'); end
        function v = get.ClassicalMDS(obj), v = mojolearn.SessionFunctions(obj, 'ClassicalMDS'); end
        function v = get.ClassifierChain(obj), v = mojolearn.SessionFunctions(obj, 'ClassifierChain'); end
        function v = get.ClaytonCopula(obj), v = mojolearn.SessionFunctions(obj, 'ClaytonCopula'); end
        function v = get.ClippedStandardScaler(obj), v = mojolearn.SessionFunctions(obj, 'ClippedStandardScaler'); end
        function v = get.ColumnTransformer(obj), v = mojolearn.SessionFunctions(obj, 'ColumnTransformer'); end
        function v = get.ComBat(obj), v = mojolearn.SessionFunctions(obj, 'ComBat'); end
        function v = get.ComplementNB(obj), v = mojolearn.SessionFunctions(obj, 'ComplementNB'); end
        function v = get.CompoundKernel(obj), v = mojolearn.SessionFunctions(obj, 'CompoundKernel'); end
        function v = get.ConformalizedQuantileRegressor(obj), v = mojolearn.SessionFunctions(obj, 'ConformalizedQuantileRegressor'); end
        function v = get.ConstantKernel(obj), v = mojolearn.SessionFunctions(obj, 'ConstantKernel'); end
        function v = get.ConstantLR(obj), v = mojolearn.SessionFunctions(obj, 'ConstantLR'); end
        function v = get.ConstantPad1d(obj), v = mojolearn.SessionFunctions(obj, 'ConstantPad1d'); end
        function v = get.ConstantPad2d(obj), v = mojolearn.SessionFunctions(obj, 'ConstantPad2d'); end
        function v = get.ConstantWithWarmupLR(obj), v = mojolearn.SessionFunctions(obj, 'ConstantWithWarmupLR'); end
        function v = get.Conv1d(obj), v = mojolearn.SessionFunctions(obj, 'Conv1d'); end
        function v = get.Conv2d(obj), v = mojolearn.SessionFunctions(obj, 'Conv2d'); end
        function v = get.Conv3d(obj), v = mojolearn.SessionFunctions(obj, 'Conv3d'); end
        function v = get.ConvTranspose1d(obj), v = mojolearn.SessionFunctions(obj, 'ConvTranspose1d'); end
        function v = get.ConvTranspose2d(obj), v = mojolearn.SessionFunctions(obj, 'ConvTranspose2d'); end
        function v = get.ConvTranspose3d(obj), v = mojolearn.SessionFunctions(obj, 'ConvTranspose3d'); end
        function v = get.Coordinator(obj), v = mojolearn.SessionFunctions(obj, 'Coordinator'); end
        function v = get.CosineAnnealingLR(obj), v = mojolearn.SessionFunctions(obj, 'CosineAnnealingLR'); end
        function v = get.CosineAnnealingWarmRestarts(obj), v = mojolearn.SessionFunctions(obj, 'CosineAnnealingWarmRestarts'); end
        function v = get.CountVectorizer(obj), v = mojolearn.SessionFunctions(obj, 'CountVectorizer'); end
        function v = get.CoxPHFitter(obj), v = mojolearn.SessionFunctions(obj, 'CoxPHFitter'); end
        function v = get.CoxTimeVaryingFitter(obj), v = mojolearn.SessionFunctions(obj, 'CoxTimeVaryingFitter'); end
        function v = get.CrossConformalRegressor(obj), v = mojolearn.SessionFunctions(obj, 'CrossConformalRegressor'); end
        function v = get.CrossEntropyLoss(obj), v = mojolearn.SessionFunctions(obj, 'CrossEntropyLoss'); end
        function v = get.CrostonClassic(obj), v = mojolearn.SessionFunctions(obj, 'CrostonClassic'); end
        function v = get.CrostonOptimized(obj), v = mojolearn.SessionFunctions(obj, 'CrostonOptimized'); end
        function v = get.CrostonSBA(obj), v = mojolearn.SessionFunctions(obj, 'CrostonSBA'); end
        function v = get.CyclicLR(obj), v = mojolearn.SessionFunctions(obj, 'CyclicLR'); end
        function v = get.DARTClassifier(obj), v = mojolearn.SessionFunctions(obj, 'DARTClassifier'); end
        function v = get.DARTRegressor(obj), v = mojolearn.SessionFunctions(obj, 'DARTRegressor'); end
        function v = get.DBSCAN(obj), v = mojolearn.SessionFunctions(obj, 'DBSCAN'); end
        function v = get.DRLearner(obj), v = mojolearn.SessionFunctions(obj, 'DRLearner'); end
        function v = get.DecisionTreeClassifier(obj), v = mojolearn.SessionFunctions(obj, 'DecisionTreeClassifier'); end
        function v = get.DecisionTreeRegressor(obj), v = mojolearn.SessionFunctions(obj, 'DecisionTreeRegressor'); end
        function v = get.DiagBroyden(obj), v = mojolearn.SessionFunctions(obj, 'DiagBroyden'); end
        function v = get.DiceCELoss(obj), v = mojolearn.SessionFunctions(obj, 'DiceCELoss'); end
        function v = get.DiceLoss(obj), v = mojolearn.SessionFunctions(obj, 'DiceLoss'); end
        function v = get.DictVectorizer(obj), v = mojolearn.SessionFunctions(obj, 'DictVectorizer'); end
        function v = get.DictionaryLearning(obj), v = mojolearn.SessionFunctions(obj, 'DictionaryLearning'); end
        function v = get.DiffusionMap(obj), v = mojolearn.SessionFunctions(obj, 'DiffusionMap'); end
        function v = get.DistributedProgram(obj), v = mojolearn.SessionFunctions(obj, 'DistributedProgram'); end
        function v = get.DotProduct(obj), v = mojolearn.SessionFunctions(obj, 'DotProduct'); end
        function v = get.Dropout(obj), v = mojolearn.SessionFunctions(obj, 'Dropout'); end
        function v = get.Dropout2d(obj), v = mojolearn.SessionFunctions(obj, 'Dropout2d'); end
        function v = get.DummyClassifier(obj), v = mojolearn.SessionFunctions(obj, 'DummyClassifier'); end
        function v = get.DummyRegressor(obj), v = mojolearn.SessionFunctions(obj, 'DummyRegressor'); end
        function v = get.DynamicOptimizedTheta(obj), v = mojolearn.SessionFunctions(obj, 'DynamicOptimizedTheta'); end
        function v = get.DynamicTheta(obj), v = mojolearn.SessionFunctions(obj, 'DynamicTheta'); end
        function v = get.ELU(obj), v = mojolearn.SessionFunctions(obj, 'ELU'); end
        function v = get.ETS(obj), v = mojolearn.SessionFunctions(obj, 'ETS'); end
        function v = get.ElasticNet(obj), v = mojolearn.SessionFunctions(obj, 'ElasticNet'); end
        function v = get.ElasticNetCV(obj), v = mojolearn.SessionFunctions(obj, 'ElasticNetCV'); end
        function v = get.EllipticEnvelope(obj), v = mojolearn.SessionFunctions(obj, 'EllipticEnvelope'); end
        function v = get.EllipticalSliceSampler(obj), v = mojolearn.SessionFunctions(obj, 'EllipticalSliceSampler'); end
        function v = get.Embedding(obj), v = mojolearn.SessionFunctions(obj, 'Embedding'); end
        function v = get.EmpiricalCovariance(obj), v = mojolearn.SessionFunctions(obj, 'EmpiricalCovariance'); end
        function v = get.Equilibrium(obj), v = mojolearn.SessionFunctions(obj, 'Equilibrium'); end
        function v = get.Exchangeable(obj), v = mojolearn.SessionFunctions(obj, 'Exchangeable'); end
        function v = get.ExcitingMixing(obj), v = mojolearn.SessionFunctions(obj, 'ExcitingMixing'); end
        function v = get.ExpSineSquared(obj), v = mojolearn.SessionFunctions(obj, 'ExpSineSquared'); end
        function v = get.ExperimentalTwoLevelFeatureFreq(obj), v = mojolearn.SessionFunctions(obj, 'ExperimentalTwoLevelFeatureFreq'); end
        function v = get.ExponentialAFTFitter(obj), v = mojolearn.SessionFunctions(obj, 'ExponentialAFTFitter'); end
        function v = get.ExponentialLR(obj), v = mojolearn.SessionFunctions(obj, 'ExponentialLR'); end
        function v = get.ExponentialSmoothing(obj), v = mojolearn.SessionFunctions(obj, 'ExponentialSmoothing'); end
        function v = get.Exponentiation(obj), v = mojolearn.SessionFunctions(obj, 'Exponentiation'); end
        function v = get.ExtendedKalmanFilter(obj), v = mojolearn.SessionFunctions(obj, 'ExtendedKalmanFilter'); end
        function v = get.ExtraTreeClassifier(obj), v = mojolearn.SessionFunctions(obj, 'ExtraTreeClassifier'); end
        function v = get.ExtraTreeRegressor(obj), v = mojolearn.SessionFunctions(obj, 'ExtraTreeRegressor'); end
        function v = get.ExtraTreesClassifier(obj), v = mojolearn.SessionFunctions(obj, 'ExtraTreesClassifier'); end
        function v = get.ExtraTreesRegressor(obj), v = mojolearn.SessionFunctions(obj, 'ExtraTreesRegressor'); end
        function v = get.FactorAnalysis(obj), v = mojolearn.SessionFunctions(obj, 'FactorAnalysis'); end
        function v = get.FastICA(obj), v = mojolearn.SessionFunctions(obj, 'FastICA'); end
        function v = get.FeatureAgglomeration(obj), v = mojolearn.SessionFunctions(obj, 'FeatureAgglomeration'); end
        function v = get.FeatureHasher(obj), v = mojolearn.SessionFunctions(obj, 'FeatureHasher'); end
        function v = get.FeatureUnion(obj), v = mojolearn.SessionFunctions(obj, 'FeatureUnion'); end
        function v = get.FineGrayFitter(obj), v = mojolearn.SessionFunctions(obj, 'FineGrayFitter'); end
        function v = get.FixedThresholdClassifier(obj), v = mojolearn.SessionFunctions(obj, 'FixedThresholdClassifier'); end
        function v = get.Flatten(obj), v = mojolearn.SessionFunctions(obj, 'Flatten'); end
        function v = get.FlowSOM(obj), v = mojolearn.SessionFunctions(obj, 'FlowSOM'); end
        function v = get.FrankCopula(obj), v = mojolearn.SessionFunctions(obj, 'FrankCopula'); end
        function v = get.FrozenEstimator(obj), v = mojolearn.SessionFunctions(obj, 'FrozenEstimator'); end
        function v = get.FunctionTransformer(obj), v = mojolearn.SessionFunctions(obj, 'FunctionTransformer'); end
        function v = get.GARCH(obj), v = mojolearn.SessionFunctions(obj, 'GARCH'); end
        function v = get.GCNConv(obj), v = mojolearn.SessionFunctions(obj, 'GCNConv'); end
        function v = get.GEE(obj), v = mojolearn.SessionFunctions(obj, 'GEE'); end
        function v = get.GELU(obj), v = mojolearn.SessionFunctions(obj, 'GELU'); end
        function v = get.GLU(obj), v = mojolearn.SessionFunctions(obj, 'GLU'); end
        function v = get.GRU(obj), v = mojolearn.SessionFunctions(obj, 'GRU'); end
        function v = get.GRUClassifier(obj), v = mojolearn.SessionFunctions(obj, 'GRUClassifier'); end
        function v = get.GRURegressor(obj), v = mojolearn.SessionFunctions(obj, 'GRURegressor'); end
        function v = get.GammaRegressor(obj), v = mojolearn.SessionFunctions(obj, 'GammaRegressor'); end
        function v = get.Gaussian(obj), v = mojolearn.SessionFunctions(obj, 'Gaussian'); end
        function v = get.GaussianCopula(obj), v = mojolearn.SessionFunctions(obj, 'GaussianCopula'); end
        function v = get.GaussianHMM(obj), v = mojolearn.SessionFunctions(obj, 'GaussianHMM'); end
        function v = get.GaussianMixture(obj), v = mojolearn.SessionFunctions(obj, 'GaussianMixture'); end
        function v = get.GaussianNB(obj), v = mojolearn.SessionFunctions(obj, 'GaussianNB'); end
        function v = get.GaussianProcessClassifier(obj), v = mojolearn.SessionFunctions(obj, 'GaussianProcessClassifier'); end
        function v = get.GaussianProcessRegressor(obj), v = mojolearn.SessionFunctions(obj, 'GaussianProcessRegressor'); end
        function v = get.GaussianRandomProjection(obj), v = mojolearn.SessionFunctions(obj, 'GaussianRandomProjection'); end
        function v = get.GenerationStream(obj), v = mojolearn.SessionFunctions(obj, 'GenerationStream'); end
        function v = get.Generator(obj), v = mojolearn.SessionFunctions(obj, 'Generator'); end
        function v = get.GenericUnivariateSelect(obj), v = mojolearn.SessionFunctions(obj, 'GenericUnivariateSelect'); end
        function v = get.Gibbs(obj), v = mojolearn.SessionFunctions(obj, 'Gibbs'); end
        function v = get.GradScaler(obj), v = mojolearn.SessionFunctions(obj, 'GradScaler'); end
        function v = get.GradientBoosting(obj), v = mojolearn.SessionFunctions(obj, 'GradientBoosting'); end
        function v = get.GradientBoostingClassifier(obj), v = mojolearn.SessionFunctions(obj, 'GradientBoostingClassifier'); end
        function v = get.GradientBoostingRegressor(obj), v = mojolearn.SessionFunctions(obj, 'GradientBoostingRegressor'); end
        function v = get.GraphIR(obj), v = mojolearn.SessionFunctions(obj, 'GraphIR'); end
        function v = get.GraphicalLasso(obj), v = mojolearn.SessionFunctions(obj, 'GraphicalLasso'); end
        function v = get.GraphicalLassoCV(obj), v = mojolearn.SessionFunctions(obj, 'GraphicalLassoCV'); end
        function v = get.GridSearchCV(obj), v = mojolearn.SessionFunctions(obj, 'GridSearchCV'); end
        function v = get.GroupKFold(obj), v = mojolearn.SessionFunctions(obj, 'GroupKFold'); end
        function v = get.GroupNorm(obj), v = mojolearn.SessionFunctions(obj, 'GroupNorm'); end
        function v = get.GroupShuffleSplit(obj), v = mojolearn.SessionFunctions(obj, 'GroupShuffleSplit'); end
        function v = get.GumbelCopula(obj), v = mojolearn.SessionFunctions(obj, 'GumbelCopula'); end
        function v = get.HDBSCAN(obj), v = mojolearn.SessionFunctions(obj, 'HDBSCAN'); end
        function v = get.HFConfig(obj), v = mojolearn.SessionFunctions(obj, 'HFConfig'); end
        function v = get.HMC(obj), v = mojolearn.SessionFunctions(obj, 'HMC'); end
        function v = get.Halton(obj), v = mojolearn.SessionFunctions(obj, 'Halton'); end
        function v = get.HalvingGridSearchCV(obj), v = mojolearn.SessionFunctions(obj, 'HalvingGridSearchCV'); end
        function v = get.HalvingRandomSearchCV(obj), v = mojolearn.SessionFunctions(obj, 'HalvingRandomSearchCV'); end
        function v = get.Hardshrink(obj), v = mojolearn.SessionFunctions(obj, 'Hardshrink'); end
        function v = get.Hardsigmoid(obj), v = mojolearn.SessionFunctions(obj, 'Hardsigmoid'); end
        function v = get.Hardswish(obj), v = mojolearn.SessionFunctions(obj, 'Hardswish'); end
        function v = get.Hardtanh(obj), v = mojolearn.SessionFunctions(obj, 'Hardtanh'); end
        function v = get.Harmony(obj), v = mojolearn.SessionFunctions(obj, 'Harmony'); end
        function v = get.HashingVectorizer(obj), v = mojolearn.SessionFunctions(obj, 'HashingVectorizer'); end
        function v = get.HierarchicalNormalModel(obj), v = mojolearn.SessionFunctions(obj, 'HierarchicalNormalModel'); end
        function v = get.HighlyVariableGenes(obj), v = mojolearn.SessionFunctions(obj, 'HighlyVariableGenes'); end
        function v = get.HingeEmbeddingLoss(obj), v = mojolearn.SessionFunctions(obj, 'HingeEmbeddingLoss'); end
        function v = get.HistGradientBoostingClassifier(obj), v = mojolearn.SessionFunctions(obj, 'HistGradientBoostingClassifier'); end
        function v = get.HistGradientBoostingRegressor(obj), v = mojolearn.SessionFunctions(obj, 'HistGradientBoostingRegressor'); end
        function v = get.HuberLoss(obj), v = mojolearn.SessionFunctions(obj, 'HuberLoss'); end
        function v = get.HuberRegressor(obj), v = mojolearn.SessionFunctions(obj, 'HuberRegressor'); end
        function v = get.IPWEstimator(obj), v = mojolearn.SessionFunctions(obj, 'IPWEstimator'); end
        function v = get.IVFIndex(obj), v = mojolearn.SessionFunctions(obj, 'IVFIndex'); end
        function v = get.IVFPQIndex(obj), v = mojolearn.SessionFunctions(obj, 'IVFPQIndex'); end
        function v = get.IVFRaBitQIndex(obj), v = mojolearn.SessionFunctions(obj, 'IVFRaBitQIndex'); end
        function v = get.IVFSQIndex(obj), v = mojolearn.SessionFunctions(obj, 'IVFSQIndex'); end
        function v = get.Identity(obj), v = mojolearn.SessionFunctions(obj, 'Identity'); end
        function v = get.ImportedProgram(obj), v = mojolearn.SessionFunctions(obj, 'ImportedProgram'); end
        function v = get.ImportedTreeModel(obj), v = mojolearn.SessionFunctions(obj, 'ImportedTreeModel'); end
        function v = get.IncrementalPCA(obj), v = mojolearn.SessionFunctions(obj, 'IncrementalPCA'); end
        function v = get.Independence(obj), v = mojolearn.SessionFunctions(obj, 'Independence'); end
        function v = get.InstanceNorm1d(obj), v = mojolearn.SessionFunctions(obj, 'InstanceNorm1d'); end
        function v = get.InstanceNorm2d(obj), v = mojolearn.SessionFunctions(obj, 'InstanceNorm2d'); end
        function v = get.InstanceNorm3d(obj), v = mojolearn.SessionFunctions(obj, 'InstanceNorm3d'); end
        function v = get.InverseJacobian(obj), v = mojolearn.SessionFunctions(obj, 'InverseJacobian'); end
        function v = get.InverseRealSHT(obj), v = mojolearn.SessionFunctions(obj, 'InverseRealSHT'); end
        function v = get.InverseRealVectorSHT(obj), v = mojolearn.SessionFunctions(obj, 'InverseRealVectorSHT'); end
        function v = get.IsolationForest(obj), v = mojolearn.SessionFunctions(obj, 'IsolationForest'); end
        function v = get.Isomap(obj), v = mojolearn.SessionFunctions(obj, 'Isomap'); end
        function v = get.IsotonicRegression(obj), v = mojolearn.SessionFunctions(obj, 'IsotonicRegression'); end
        function v = get.IterativeImputer(obj), v = mojolearn.SessionFunctions(obj, 'IterativeImputer'); end
        function v = get.KBinsDiscretizer(obj), v = mojolearn.SessionFunctions(obj, 'KBinsDiscretizer'); end
        function v = get.KDTree(obj), v = mojolearn.SessionFunctions(obj, 'KDTree'); end
        function v = get.KFold(obj), v = mojolearn.SessionFunctions(obj, 'KFold'); end
        function v = get.KLDivLoss(obj), v = mojolearn.SessionFunctions(obj, 'KLDivLoss'); end
        function v = get.KMeans(obj), v = mojolearn.SessionFunctions(obj, 'KMeans'); end
        function v = get.KNNImputer(obj), v = mojolearn.SessionFunctions(obj, 'KNNImputer'); end
        function v = get.KNeighborsClassifier(obj), v = mojolearn.SessionFunctions(obj, 'KNeighborsClassifier'); end
        function v = get.KNeighborsRegressor(obj), v = mojolearn.SessionFunctions(obj, 'KNeighborsRegressor'); end
        function v = get.KNeighborsTimeSeriesClassifier(obj), v = mojolearn.SessionFunctions(obj, 'KNeighborsTimeSeriesClassifier'); end
        function v = get.KNeighborsTransformer(obj), v = mojolearn.SessionFunctions(obj, 'KNeighborsTransformer'); end
        function v = get.KalmanFilter(obj), v = mojolearn.SessionFunctions(obj, 'KalmanFilter'); end
        function v = get.KaplanMeierFitter(obj), v = mojolearn.SessionFunctions(obj, 'KaplanMeierFitter'); end
        function v = get.KernelCenterer(obj), v = mojolearn.SessionFunctions(obj, 'KernelCenterer'); end
        function v = get.KernelDensity(obj), v = mojolearn.SessionFunctions(obj, 'KernelDensity'); end
        function v = get.KernelExplainer(obj), v = mojolearn.SessionFunctions(obj, 'KernelExplainer'); end
        function v = get.KernelPCA(obj), v = mojolearn.SessionFunctions(obj, 'KernelPCA'); end
        function v = get.KernelRidge(obj), v = mojolearn.SessionFunctions(obj, 'KernelRidge'); end
        function v = get.KrylovJacobian(obj), v = mojolearn.SessionFunctions(obj, 'KrylovJacobian'); end
        function v = get.L1Loss(obj), v = mojolearn.SessionFunctions(obj, 'L1Loss'); end
        function v = get.LAMB(obj), v = mojolearn.SessionFunctions(obj, 'LAMB'); end
        function v = get.LSTM(obj), v = mojolearn.SessionFunctions(obj, 'LSTM'); end
        function v = get.LSTMClassifier(obj), v = mojolearn.SessionFunctions(obj, 'LSTMClassifier'); end
        function v = get.LSTMRegressor(obj), v = mojolearn.SessionFunctions(obj, 'LSTMRegressor'); end
        function v = get.LabelBinarizer(obj), v = mojolearn.SessionFunctions(obj, 'LabelBinarizer'); end
        function v = get.LabelEncoder(obj), v = mojolearn.SessionFunctions(obj, 'LabelEncoder'); end
        function v = get.LabelPropagation(obj), v = mojolearn.SessionFunctions(obj, 'LabelPropagation'); end
        function v = get.LabelSpreading(obj), v = mojolearn.SessionFunctions(obj, 'LabelSpreading'); end
        function v = get.LambdaLR(obj), v = mojolearn.SessionFunctions(obj, 'LambdaLR'); end
        function v = get.LanguageModelConfig(obj), v = mojolearn.SessionFunctions(obj, 'LanguageModelConfig'); end
        function v = get.Lars(obj), v = mojolearn.SessionFunctions(obj, 'Lars'); end
        function v = get.LarsCV(obj), v = mojolearn.SessionFunctions(obj, 'LarsCV'); end
        function v = get.Lasso(obj), v = mojolearn.SessionFunctions(obj, 'Lasso'); end
        function v = get.LassoCV(obj), v = mojolearn.SessionFunctions(obj, 'LassoCV'); end
        function v = get.LassoLars(obj), v = mojolearn.SessionFunctions(obj, 'LassoLars'); end
        function v = get.LassoLarsCV(obj), v = mojolearn.SessionFunctions(obj, 'LassoLarsCV'); end
        function v = get.LassoLarsIC(obj), v = mojolearn.SessionFunctions(obj, 'LassoLarsIC'); end
        function v = get.LatentDirichletAllocation(obj), v = mojolearn.SessionFunctions(obj, 'LatentDirichletAllocation'); end
        function v = get.LatinHypercube(obj), v = mojolearn.SessionFunctions(obj, 'LatinHypercube'); end
        function v = get.LayerNorm(obj), v = mojolearn.SessionFunctions(obj, 'LayerNorm'); end
        function v = get.LazyConv1d(obj), v = mojolearn.SessionFunctions(obj, 'LazyConv1d'); end
        function v = get.LazyConv2d(obj), v = mojolearn.SessionFunctions(obj, 'LazyConv2d'); end
        function v = get.LazyConv3d(obj), v = mojolearn.SessionFunctions(obj, 'LazyConv3d'); end
        function v = get.LazyConvTranspose1d(obj), v = mojolearn.SessionFunctions(obj, 'LazyConvTranspose1d'); end
        function v = get.LazyConvTranspose2d(obj), v = mojolearn.SessionFunctions(obj, 'LazyConvTranspose2d'); end
        function v = get.LazyConvTranspose3d(obj), v = mojolearn.SessionFunctions(obj, 'LazyConvTranspose3d'); end
        function v = get.LazyLinear(obj), v = mojolearn.SessionFunctions(obj, 'LazyLinear'); end
        function v = get.LeakyReLU(obj), v = mojolearn.SessionFunctions(obj, 'LeakyReLU'); end
        function v = get.LearningRateTable(obj), v = mojolearn.SessionFunctions(obj, 'LearningRateTable'); end
        function v = get.LearningShapelets(obj), v = mojolearn.SessionFunctions(obj, 'LearningShapelets'); end
        function v = get.LeaveOneGroupOut(obj), v = mojolearn.SessionFunctions(obj, 'LeaveOneGroupOut'); end
        function v = get.LeaveOneOut(obj), v = mojolearn.SessionFunctions(obj, 'LeaveOneOut'); end
        function v = get.LeavePGroupsOut(obj), v = mojolearn.SessionFunctions(obj, 'LeavePGroupsOut'); end
        function v = get.LeavePOut(obj), v = mojolearn.SessionFunctions(obj, 'LeavePOut'); end
        function v = get.LedoitWolf(obj), v = mojolearn.SessionFunctions(obj, 'LedoitWolf'); end
        function v = get.Leiden(obj), v = mojolearn.SessionFunctions(obj, 'Leiden'); end
        function v = get.Linear(obj), v = mojolearn.SessionFunctions(obj, 'Linear'); end
        function v = get.LinearDiscriminantAnalysis(obj), v = mojolearn.SessionFunctions(obj, 'LinearDiscriminantAnalysis'); end
        function v = get.LinearGauss(obj), v = mojolearn.SessionFunctions(obj, 'LinearGauss'); end
        function v = get.LinearLR(obj), v = mojolearn.SessionFunctions(obj, 'LinearLR'); end
        function v = get.LinearMixing(obj), v = mojolearn.SessionFunctions(obj, 'LinearMixing'); end
        function v = get.LinearRegression(obj), v = mojolearn.SessionFunctions(obj, 'LinearRegression'); end
        function v = get.LinearRegressionModel(obj), v = mojolearn.SessionFunctions(obj, 'LinearRegressionModel'); end
        function v = get.LinearSVC(obj), v = mojolearn.SessionFunctions(obj, 'LinearSVC'); end
        function v = get.LinearSVR(obj), v = mojolearn.SessionFunctions(obj, 'LinearSVR'); end
        function v = get.Lion(obj), v = mojolearn.SessionFunctions(obj, 'Lion'); end
        function v = get.LocalOutlierFactor(obj), v = mojolearn.SessionFunctions(obj, 'LocalOutlierFactor'); end
        function v = get.LocallyLinearEmbedding(obj), v = mojolearn.SessionFunctions(obj, 'LocallyLinearEmbedding'); end
        function v = get.Log1pTransformer(obj), v = mojolearn.SessionFunctions(obj, 'Log1pTransformer'); end
        function v = get.LogLogisticAFTFitter(obj), v = mojolearn.SessionFunctions(obj, 'LogLogisticAFTFitter'); end
        function v = get.LogNormalAFTFitter(obj), v = mojolearn.SessionFunctions(obj, 'LogNormalAFTFitter'); end
        function v = get.LogSigmoid(obj), v = mojolearn.SessionFunctions(obj, 'LogSigmoid'); end
        function v = get.LogSoftmax(obj), v = mojolearn.SessionFunctions(obj, 'LogSoftmax'); end
        function v = get.LogisticRegression(obj), v = mojolearn.SessionFunctions(obj, 'LogisticRegression'); end
        function v = get.LogisticRegressionCV(obj), v = mojolearn.SessionFunctions(obj, 'LogisticRegressionCV'); end
        function v = get.LogisticRegressionModel(obj), v = mojolearn.SessionFunctions(obj, 'LogisticRegressionModel'); end
        function v = get.LogisticRegressionPropensityModel(obj), v = mojolearn.SessionFunctions(obj, 'LogisticRegressionPropensityModel'); end
        function v = get.Louvain(obj), v = mojolearn.SessionFunctions(obj, 'Louvain'); end
        function v = get.MALA(obj), v = mojolearn.SessionFunctions(obj, 'MALA'); end
        function v = get.MCMC(obj), v = mojolearn.SessionFunctions(obj, 'MCMC'); end
        function v = get.MDS(obj), v = mojolearn.SessionFunctions(obj, 'MDS'); end
        function v = get.MLPClassifier(obj), v = mojolearn.SessionFunctions(obj, 'MLPClassifier'); end
        function v = get.MLPRegressor(obj), v = mojolearn.SessionFunctions(obj, 'MLPRegressor'); end
        function v = get.MSELoss(obj), v = mojolearn.SessionFunctions(obj, 'MSELoss'); end
        function v = get.MVLinearGauss(obj), v = mojolearn.SessionFunctions(obj, 'MVLinearGauss'); end
        function v = get.Mamba1Block(obj), v = mojolearn.SessionFunctions(obj, 'Mamba1Block'); end
        function v = get.Mamba1DecodeSession(obj), v = mojolearn.SessionFunctions(obj, 'Mamba1DecodeSession'); end
        function v = get.Mamba1State(obj), v = mojolearn.SessionFunctions(obj, 'Mamba1State'); end
        function v = get.Mamba2Block(obj), v = mojolearn.SessionFunctions(obj, 'Mamba2Block'); end
        function v = get.Mamba2DecodeSession(obj), v = mojolearn.SessionFunctions(obj, 'Mamba2DecodeSession'); end
        function v = get.Mamba2State(obj), v = mojolearn.SessionFunctions(obj, 'Mamba2State'); end
        function v = get.Mamba3Block(obj), v = mojolearn.SessionFunctions(obj, 'Mamba3Block'); end
        function v = get.Mamba3DecodeSession(obj), v = mojolearn.SessionFunctions(obj, 'Mamba3DecodeSession'); end
        function v = get.Mamba3State(obj), v = mojolearn.SessionFunctions(obj, 'Mamba3State'); end
        function v = get.Matern(obj), v = mojolearn.SessionFunctions(obj, 'Matern'); end
        function v = get.MaxAbsScaler(obj), v = mojolearn.SessionFunctions(obj, 'MaxAbsScaler'); end
        function v = get.MaxPool1d(obj), v = mojolearn.SessionFunctions(obj, 'MaxPool1d'); end
        function v = get.MaxPool2d(obj), v = mojolearn.SessionFunctions(obj, 'MaxPool2d'); end
        function v = get.MaxPool3d(obj), v = mojolearn.SessionFunctions(obj, 'MaxPool3d'); end
        function v = get.MeanShift(obj), v = mojolearn.SessionFunctions(obj, 'MeanShift'); end
        function v = get.MinCovDet(obj), v = mojolearn.SessionFunctions(obj, 'MinCovDet'); end
        function v = get.MinMaxKernel(obj), v = mojolearn.SessionFunctions(obj, 'MinMaxKernel'); end
        function v = get.MinMaxScaler(obj), v = mojolearn.SessionFunctions(obj, 'MinMaxScaler'); end
        function v = get.MiniBatchDictionaryLearning(obj), v = mojolearn.SessionFunctions(obj, 'MiniBatchDictionaryLearning'); end
        function v = get.MiniBatchKMeans(obj), v = mojolearn.SessionFunctions(obj, 'MiniBatchKMeans'); end
        function v = get.MiniBatchNMF(obj), v = mojolearn.SessionFunctions(obj, 'MiniBatchNMF'); end
        function v = get.MiniBatchSparsePCA(obj), v = mojolearn.SessionFunctions(obj, 'MiniBatchSparsePCA'); end
        function v = get.MiniRocket(obj), v = mojolearn.SessionFunctions(obj, 'MiniRocket'); end
        function v = get.Mish(obj), v = mojolearn.SessionFunctions(obj, 'Mish'); end
        function v = get.MissingIndicator(obj), v = mojolearn.SessionFunctions(obj, 'MissingIndicator'); end
        function v = get.MixedGLM(obj), v = mojolearn.SessionFunctions(obj, 'MixedGLM'); end
        function v = get.MixedLM(obj), v = mojolearn.SessionFunctions(obj, 'MixedLM'); end
        function v = get.MoEBlock(obj), v = mojolearn.SessionFunctions(obj, 'MoEBlock'); end
        function v = get.ModelPlan(obj), v = mojolearn.SessionFunctions(obj, 'ModelPlan'); end
        function v = get.MonteCarloMethod(obj), v = mojolearn.SessionFunctions(obj, 'MonteCarloMethod'); end
        function v = get.MultiLabelBinarizer(obj), v = mojolearn.SessionFunctions(obj, 'MultiLabelBinarizer'); end
        function v = get.MultiLabelSoftMarginLoss(obj), v = mojolearn.SessionFunctions(obj, 'MultiLabelSoftMarginLoss'); end
        function v = get.MultiMarginLoss(obj), v = mojolearn.SessionFunctions(obj, 'MultiMarginLoss'); end
        function v = get.MultiOutputClassifier(obj), v = mojolearn.SessionFunctions(obj, 'MultiOutputClassifier'); end
        function v = get.MultiOutputRegressor(obj), v = mojolearn.SessionFunctions(obj, 'MultiOutputRegressor'); end
        function v = get.MultiRocket(obj), v = mojolearn.SessionFunctions(obj, 'MultiRocket'); end
        function v = get.MultiStepLR(obj), v = mojolearn.SessionFunctions(obj, 'MultiStepLR'); end
        function v = get.MultiTaskElasticNet(obj), v = mojolearn.SessionFunctions(obj, 'MultiTaskElasticNet'); end
        function v = get.MultiTaskElasticNetCV(obj), v = mojolearn.SessionFunctions(obj, 'MultiTaskElasticNetCV'); end
        function v = get.MultiTaskLasso(obj), v = mojolearn.SessionFunctions(obj, 'MultiTaskLasso'); end
        function v = get.MultiTaskLassoCV(obj), v = mojolearn.SessionFunctions(obj, 'MultiTaskLassoCV'); end
        function v = get.MultiheadAttention(obj), v = mojolearn.SessionFunctions(obj, 'MultiheadAttention'); end
        function v = get.MultinomialNB(obj), v = mojolearn.SessionFunctions(obj, 'MultinomialNB'); end
        function v = get.MultinomialQMC(obj), v = mojolearn.SessionFunctions(obj, 'MultinomialQMC'); end
        function v = get.MultiplicativeLR(obj), v = mojolearn.SessionFunctions(obj, 'MultiplicativeLR'); end
        function v = get.MultivariateNormalModel(obj), v = mojolearn.SessionFunctions(obj, 'MultivariateNormalModel'); end
        function v = get.MultivariateNormalQMC(obj), v = mojolearn.SessionFunctions(obj, 'MultivariateNormalQMC'); end
        function v = get.NAdam(obj), v = mojolearn.SessionFunctions(obj, 'NAdam'); end
        function v = get.NLLLoss(obj), v = mojolearn.SessionFunctions(obj, 'NLLLoss'); end
        function v = get.NMF(obj), v = mojolearn.SessionFunctions(obj, 'NMF'); end
        function v = get.NUTS(obj), v = mojolearn.SessionFunctions(obj, 'NUTS'); end
        function v = get.NearestCentroid(obj), v = mojolearn.SessionFunctions(obj, 'NearestCentroid'); end
        function v = get.NearestNeighborMatch(obj), v = mojolearn.SessionFunctions(obj, 'NearestNeighborMatch'); end
        function v = get.NearestNeighbors(obj), v = mojolearn.SessionFunctions(obj, 'NearestNeighbors'); end
        function v = get.NeighborhoodComponentsAnalysis(obj), v = mojolearn.SessionFunctions(obj, 'NeighborhoodComponentsAnalysis'); end
        function v = get.Nested(obj), v = mojolearn.SessionFunctions(obj, 'Nested'); end
        function v = get.NonlinearConstraint(obj), v = mojolearn.SessionFunctions(obj, 'NonlinearConstraint'); end
        function v = get.NonlinearMixedEffects(obj), v = mojolearn.SessionFunctions(obj, 'NonlinearMixedEffects'); end
        function v = get.Normalizer(obj), v = mojolearn.SessionFunctions(obj, 'Normalizer'); end
        function v = get.NuSVC(obj), v = mojolearn.SessionFunctions(obj, 'NuSVC'); end
        function v = get.NuSVR(obj), v = mojolearn.SessionFunctions(obj, 'NuSVR'); end
        function v = get.Nystroem(obj), v = mojolearn.SessionFunctions(obj, 'Nystroem'); end
        function v = get.OAS(obj), v = mojolearn.SessionFunctions(obj, 'OAS'); end
        function v = get.OPTICS(obj), v = mojolearn.SessionFunctions(obj, 'OPTICS'); end
        function v = get.OneClassSVM(obj), v = mojolearn.SessionFunctions(obj, 'OneClassSVM'); end
        function v = get.OneCycleLR(obj), v = mojolearn.SessionFunctions(obj, 'OneCycleLR'); end
        function v = get.OneHotEncoder(obj), v = mojolearn.SessionFunctions(obj, 'OneHotEncoder'); end
        function v = get.OneVsOneClassifier(obj), v = mojolearn.SessionFunctions(obj, 'OneVsOneClassifier'); end
        function v = get.OneVsRestClassifier(obj), v = mojolearn.SessionFunctions(obj, 'OneVsRestClassifier'); end
        function v = get.OptimizedTheta(obj), v = mojolearn.SessionFunctions(obj, 'OptimizedTheta'); end
        function v = get.OrderedRMSE(obj), v = mojolearn.SessionFunctions(obj, 'OrderedRMSE'); end
        function v = get.OrdinalEncoder(obj), v = mojolearn.SessionFunctions(obj, 'OrdinalEncoder'); end
        function v = get.OrdinaryKriging(obj), v = mojolearn.SessionFunctions(obj, 'OrdinaryKriging'); end
        function v = get.OrdinaryKriging3D(obj), v = mojolearn.SessionFunctions(obj, 'OrdinaryKriging3D'); end
        function v = get.OrthogonalMatchingPursuit(obj), v = mojolearn.SessionFunctions(obj, 'OrthogonalMatchingPursuit'); end
        function v = get.OrthogonalMatchingPursuitCV(obj), v = mojolearn.SessionFunctions(obj, 'OrthogonalMatchingPursuitCV'); end
        function v = get.OutputCodeClassifier(obj), v = mojolearn.SessionFunctions(obj, 'OutputCodeClassifier'); end
        function v = get.PAGA(obj), v = mojolearn.SessionFunctions(obj, 'PAGA'); end
        function v = get.PCA(obj), v = mojolearn.SessionFunctions(obj, 'PCA'); end
        function v = get.PLSCanonical(obj), v = mojolearn.SessionFunctions(obj, 'PLSCanonical'); end
        function v = get.PLSRegression(obj), v = mojolearn.SessionFunctions(obj, 'PLSRegression'); end
        function v = get.PLSSVD(obj), v = mojolearn.SessionFunctions(obj, 'PLSSVD'); end
        function v = get.PReLU(obj), v = mojolearn.SessionFunctions(obj, 'PReLU'); end
        function v = get.PageRank(obj), v = mojolearn.SessionFunctions(obj, 'PageRank'); end
        function v = get.PairwiseKernel(obj), v = mojolearn.SessionFunctions(obj, 'PairwiseKernel'); end
        function v = get.ParallelTempering(obj), v = mojolearn.SessionFunctions(obj, 'ParallelTempering'); end
        function v = get.ParamGroup(obj), v = mojolearn.SessionFunctions(obj, 'ParamGroup'); end
        function v = get.ParameterGrid(obj), v = mojolearn.SessionFunctions(obj, 'ParameterGrid'); end
        function v = get.ParameterSampler(obj), v = mojolearn.SessionFunctions(obj, 'ParameterSampler'); end
        function v = get.ParticleFilter(obj), v = mojolearn.SessionFunctions(obj, 'ParticleFilter'); end
        function v = get.PartitionedProgram(obj), v = mojolearn.SessionFunctions(obj, 'PartitionedProgram'); end
        function v = get.PassiveAggressiveClassifier(obj), v = mojolearn.SessionFunctions(obj, 'PassiveAggressiveClassifier'); end
        function v = get.PassiveAggressiveRegressor(obj), v = mojolearn.SessionFunctions(obj, 'PassiveAggressiveRegressor'); end
        function v = get.PatchExtractor(obj), v = mojolearn.SessionFunctions(obj, 'PatchExtractor'); end
        function v = get.Pelt(obj), v = mojolearn.SessionFunctions(obj, 'Pelt'); end
        function v = get.Perceptron(obj), v = mojolearn.SessionFunctions(obj, 'Perceptron'); end
        function v = get.PermutationExplainer(obj), v = mojolearn.SessionFunctions(obj, 'PermutationExplainer'); end
        function v = get.PermutationMethod(obj), v = mojolearn.SessionFunctions(obj, 'PermutationMethod'); end
        function v = get.PhenoGraph(obj), v = mojolearn.SessionFunctions(obj, 'PhenoGraph'); end
        function v = get.Pipeline(obj), v = mojolearn.SessionFunctions(obj, 'Pipeline'); end
        function v = get.PixelShuffle(obj), v = mojolearn.SessionFunctions(obj, 'PixelShuffle'); end
        function v = get.PixelUnshuffle(obj), v = mojolearn.SessionFunctions(obj, 'PixelUnshuffle'); end
        function v = get.Poisson(obj), v = mojolearn.SessionFunctions(obj, 'Poisson'); end
        function v = get.PoissonDisk(obj), v = mojolearn.SessionFunctions(obj, 'PoissonDisk'); end
        function v = get.PoissonNLLLoss(obj), v = mojolearn.SessionFunctions(obj, 'PoissonNLLLoss'); end
        function v = get.PoissonRegressor(obj), v = mojolearn.SessionFunctions(obj, 'PoissonRegressor'); end
        function v = get.PolynomialCountSketch(obj), v = mojolearn.SessionFunctions(obj, 'PolynomialCountSketch'); end
        function v = get.PolynomialFeatures(obj), v = mojolearn.SessionFunctions(obj, 'PolynomialFeatures'); end
        function v = get.PolynomialLR(obj), v = mojolearn.SessionFunctions(obj, 'PolynomialLR'); end
        function v = get.PowerTransformer(obj), v = mojolearn.SessionFunctions(obj, 'PowerTransformer'); end
        function v = get.PredefinedSplit(obj), v = mojolearn.SessionFunctions(obj, 'PredefinedSplit'); end
        function v = get.Product(obj), v = mojolearn.SessionFunctions(obj, 'Product'); end
        function v = get.Program(obj), v = mojolearn.SessionFunctions(obj, 'Program'); end
        function v = get.ProphetForecaster(obj), v = mojolearn.SessionFunctions(obj, 'ProphetForecaster'); end
        function v = get.QNRegressor(obj), v = mojolearn.SessionFunctions(obj, 'QNRegressor'); end
        function v = get.QuadraticDiscriminantAnalysis(obj), v = mojolearn.SessionFunctions(obj, 'QuadraticDiscriminantAnalysis'); end
        function v = get.QuadraticProgram(obj), v = mojolearn.SessionFunctions(obj, 'QuadraticProgram'); end
        function v = get.QuantileRegressor(obj), v = mojolearn.SessionFunctions(obj, 'QuantileRegressor'); end
        function v = get.QuantileTransformer(obj), v = mojolearn.SessionFunctions(obj, 'QuantileTransformer'); end
        function v = get.RANSACRegressor(obj), v = mojolearn.SessionFunctions(obj, 'RANSACRegressor'); end
        function v = get.RAdam(obj), v = mojolearn.SessionFunctions(obj, 'RAdam'); end
        function v = get.RBF(obj), v = mojolearn.SessionFunctions(obj, 'RBF'); end
        function v = get.RBFSampler(obj), v = mojolearn.SessionFunctions(obj, 'RBFSampler'); end
        function v = get.RFE(obj), v = mojolearn.SessionFunctions(obj, 'RFE'); end
        function v = get.RFECV(obj), v = mojolearn.SessionFunctions(obj, 'RFECV'); end
        function v = get.RMSNorm(obj), v = mojolearn.SessionFunctions(obj, 'RMSNorm'); end
        function v = get.RMSprop(obj), v = mojolearn.SessionFunctions(obj, 'RMSprop'); end
        function v = get.RNN(obj), v = mojolearn.SessionFunctions(obj, 'RNN'); end
        function v = get.RNNClassifier(obj), v = mojolearn.SessionFunctions(obj, 'RNNClassifier'); end
        function v = get.RNNRegressor(obj), v = mojolearn.SessionFunctions(obj, 'RNNRegressor'); end
        function v = get.RadiusNeighborsClassifier(obj), v = mojolearn.SessionFunctions(obj, 'RadiusNeighborsClassifier'); end
        function v = get.RadiusNeighborsRegressor(obj), v = mojolearn.SessionFunctions(obj, 'RadiusNeighborsRegressor'); end
        function v = get.RadiusNeighborsTransformer(obj), v = mojolearn.SessionFunctions(obj, 'RadiusNeighborsTransformer'); end
        function v = get.RandomForestClassifier(obj), v = mojolearn.SessionFunctions(obj, 'RandomForestClassifier'); end
        function v = get.RandomForestRegressor(obj), v = mojolearn.SessionFunctions(obj, 'RandomForestRegressor'); end
        function v = get.RandomStream(obj), v = mojolearn.SessionFunctions(obj, 'RandomStream'); end
        function v = get.RandomSurvivalForest(obj), v = mojolearn.SessionFunctions(obj, 'RandomSurvivalForest'); end
        function v = get.RandomTreesEmbedding(obj), v = mojolearn.SessionFunctions(obj, 'RandomTreesEmbedding'); end
        function v = get.RandomWalkMetropolis(obj), v = mojolearn.SessionFunctions(obj, 'RandomWalkMetropolis'); end
        function v = get.RandomizedSearchCV(obj), v = mojolearn.SessionFunctions(obj, 'RandomizedSearchCV'); end
        function v = get.RationalQuadratic(obj), v = mojolearn.SessionFunctions(obj, 'RationalQuadratic'); end
        function v = get.ReLU(obj), v = mojolearn.SessionFunctions(obj, 'ReLU'); end
        function v = get.ReLU6(obj), v = mojolearn.SessionFunctions(obj, 'ReLU6'); end
        function v = get.RealSHT(obj), v = mojolearn.SessionFunctions(obj, 'RealSHT'); end
        function v = get.RealVectorSHT(obj), v = mojolearn.SessionFunctions(obj, 'RealVectorSHT'); end
        function v = get.ReduceLROnPlateau(obj), v = mojolearn.SessionFunctions(obj, 'ReduceLROnPlateau'); end
        function v = get.ReflectionPad1d(obj), v = mojolearn.SessionFunctions(obj, 'ReflectionPad1d'); end
        function v = get.ReflectionPad2d(obj), v = mojolearn.SessionFunctions(obj, 'ReflectionPad2d'); end
        function v = get.RegressOut(obj), v = mojolearn.SessionFunctions(obj, 'RegressOut'); end
        function v = get.RegressorChain(obj), v = mojolearn.SessionFunctions(obj, 'RegressorChain'); end
        function v = get.RepeatedKFold(obj), v = mojolearn.SessionFunctions(obj, 'RepeatedKFold'); end
        function v = get.RepeatedStratifiedKFold(obj), v = mojolearn.SessionFunctions(obj, 'RepeatedStratifiedKFold'); end
        function v = get.ReplicationPad1d(obj), v = mojolearn.SessionFunctions(obj, 'ReplicationPad1d'); end
        function v = get.ReplicationPad2d(obj), v = mojolearn.SessionFunctions(obj, 'ReplicationPad2d'); end
        function v = get.Ridge(obj), v = mojolearn.SessionFunctions(obj, 'Ridge'); end
        function v = get.RidgeCV(obj), v = mojolearn.SessionFunctions(obj, 'RidgeCV'); end
        function v = get.RidgeClassifier(obj), v = mojolearn.SessionFunctions(obj, 'RidgeClassifier'); end
        function v = get.RidgeClassifierCV(obj), v = mojolearn.SessionFunctions(obj, 'RidgeClassifierCV'); end
        function v = get.RobustScaler(obj), v = mojolearn.SessionFunctions(obj, 'RobustScaler'); end
        function v = get.Rocket(obj), v = mojolearn.SessionFunctions(obj, 'Rocket'); end
        function v = get.SAGEConv(obj), v = mojolearn.SessionFunctions(obj, 'SAGEConv'); end
        function v = get.SCVI(obj), v = mojolearn.SessionFunctions(obj, 'SCVI'); end
        function v = get.SELU(obj), v = mojolearn.SessionFunctions(obj, 'SELU'); end
        function v = get.SGD(obj), v = mojolearn.SessionFunctions(obj, 'SGD'); end
        function v = get.SGDClassifier(obj), v = mojolearn.SessionFunctions(obj, 'SGDClassifier'); end
        function v = get.SGDOneClassSVM(obj), v = mojolearn.SessionFunctions(obj, 'SGDOneClassSVM'); end
        function v = get.SGDRegressor(obj), v = mojolearn.SessionFunctions(obj, 'SGDRegressor'); end
        function v = get.SGHMC(obj), v = mojolearn.SessionFunctions(obj, 'SGHMC'); end
        function v = get.SGLD(obj), v = mojolearn.SessionFunctions(obj, 'SGLD'); end
        function v = get.SLearner(obj), v = mojolearn.SessionFunctions(obj, 'SLearner'); end
        function v = get.SPoC(obj), v = mojolearn.SessionFunctions(obj, 'SPoC'); end
        function v = get.STL(obj), v = mojolearn.SessionFunctions(obj, 'STL'); end
        function v = get.SVC(obj), v = mojolearn.SessionFunctions(obj, 'SVC'); end
        function v = get.SVGP(obj), v = mojolearn.SessionFunctions(obj, 'SVGP'); end
        function v = get.SVR(obj), v = mojolearn.SessionFunctions(obj, 'SVR'); end
        function v = get.SafetensorsFile(obj), v = mojolearn.SessionFunctions(obj, 'SafetensorsFile'); end
        function v = get.Scrublet(obj), v = mojolearn.SessionFunctions(obj, 'Scrublet'); end
        function v = get.SelectFdr(obj), v = mojolearn.SessionFunctions(obj, 'SelectFdr'); end
        function v = get.SelectFpr(obj), v = mojolearn.SessionFunctions(obj, 'SelectFpr'); end
        function v = get.SelectFromModel(obj), v = mojolearn.SessionFunctions(obj, 'SelectFromModel'); end
        function v = get.SelectFwe(obj), v = mojolearn.SessionFunctions(obj, 'SelectFwe'); end
        function v = get.SelectKBest(obj), v = mojolearn.SessionFunctions(obj, 'SelectKBest'); end
        function v = get.SelectPercentile(obj), v = mojolearn.SessionFunctions(obj, 'SelectPercentile'); end
        function v = get.SelfOrganizingMap(obj), v = mojolearn.SessionFunctions(obj, 'SelfOrganizingMap'); end
        function v = get.SelfTrainingClassifier(obj), v = mojolearn.SessionFunctions(obj, 'SelfTrainingClassifier'); end
        function v = get.Sequential(obj), v = mojolearn.SessionFunctions(obj, 'Sequential'); end
        function v = get.SequentialFeatureSelector(obj), v = mojolearn.SessionFunctions(obj, 'SequentialFeatureSelector'); end
        function v = get.SequentialLR(obj), v = mojolearn.SessionFunctions(obj, 'SequentialLR'); end
        function v = get.ShrunkCovariance(obj), v = mojolearn.SessionFunctions(obj, 'ShrunkCovariance'); end
        function v = get.ShuffleSplit(obj), v = mojolearn.SessionFunctions(obj, 'ShuffleSplit'); end
        function v = get.SiLU(obj), v = mojolearn.SessionFunctions(obj, 'SiLU'); end
        function v = get.Sigmoid(obj), v = mojolearn.SessionFunctions(obj, 'Sigmoid'); end
        function v = get.SimpleImputer(obj), v = mojolearn.SessionFunctions(obj, 'SimpleImputer'); end
        function v = get.SimpleKriging(obj), v = mojolearn.SessionFunctions(obj, 'SimpleKriging'); end
        function v = get.SingleCellData(obj), v = mojolearn.SessionFunctions(obj, 'SingleCellData'); end
        function v = get.SkewedChi2Sampler(obj), v = mojolearn.SessionFunctions(obj, 'SkewedChi2Sampler'); end
        function v = get.SliceSampler(obj), v = mojolearn.SessionFunctions(obj, 'SliceSampler'); end
        function v = get.SmoothL1Loss(obj), v = mojolearn.SessionFunctions(obj, 'SmoothL1Loss'); end
        function v = get.Sobol(obj), v = mojolearn.SessionFunctions(obj, 'Sobol'); end
        function v = get.SoftMarginLoss(obj), v = mojolearn.SessionFunctions(obj, 'SoftMarginLoss'); end
        function v = get.Softmax(obj), v = mojolearn.SessionFunctions(obj, 'Softmax'); end
        function v = get.Softmin(obj), v = mojolearn.SessionFunctions(obj, 'Softmin'); end
        function v = get.Softplus(obj), v = mojolearn.SessionFunctions(obj, 'Softplus'); end
        function v = get.Softshrink(obj), v = mojolearn.SessionFunctions(obj, 'Softshrink'); end
        function v = get.Softsign(obj), v = mojolearn.SessionFunctions(obj, 'Softsign'); end
        function v = get.SparseCoder(obj), v = mojolearn.SessionFunctions(obj, 'SparseCoder'); end
        function v = get.SparsePCA(obj), v = mojolearn.SessionFunctions(obj, 'SparsePCA'); end
        function v = get.SparseRandomProjection(obj), v = mojolearn.SessionFunctions(obj, 'SparseRandomProjection'); end
        function v = get.Sparsemax(obj), v = mojolearn.SessionFunctions(obj, 'Sparsemax'); end
        function v = get.SpectralBiclustering(obj), v = mojolearn.SessionFunctions(obj, 'SpectralBiclustering'); end
        function v = get.SpectralClustering(obj), v = mojolearn.SessionFunctions(obj, 'SpectralClustering'); end
        function v = get.SpectralCoclustering(obj), v = mojolearn.SessionFunctions(obj, 'SpectralCoclustering'); end
        function v = get.SpectralEmbedding(obj), v = mojolearn.SessionFunctions(obj, 'SpectralEmbedding'); end
        function v = get.SplineTransformer(obj), v = mojolearn.SessionFunctions(obj, 'SplineTransformer'); end
        function v = get.SplitConformalClassifier(obj), v = mojolearn.SessionFunctions(obj, 'SplitConformalClassifier'); end
        function v = get.SplitConformalRegressor(obj), v = mojolearn.SessionFunctions(obj, 'SplitConformalRegressor'); end
        function v = get.StackingClassifier(obj), v = mojolearn.SessionFunctions(obj, 'StackingClassifier'); end
        function v = get.StackingRegressor(obj), v = mojolearn.SessionFunctions(obj, 'StackingRegressor'); end
        function v = get.StandardScaler(obj), v = mojolearn.SessionFunctions(obj, 'StandardScaler'); end
        function v = get.StepLR(obj), v = mojolearn.SessionFunctions(obj, 'StepLR'); end
        function v = get.StochVol(obj), v = mojolearn.SessionFunctions(obj, 'StochVol'); end
        function v = get.StratifiedGroupKFold(obj), v = mojolearn.SessionFunctions(obj, 'StratifiedGroupKFold'); end
        function v = get.StratifiedKFold(obj), v = mojolearn.SessionFunctions(obj, 'StratifiedKFold'); end
        function v = get.StratifiedShuffleSplit(obj), v = mojolearn.SessionFunctions(obj, 'StratifiedShuffleSplit'); end
        function v = get.StudentTCopula(obj), v = mojolearn.SessionFunctions(obj, 'StudentTCopula'); end
        function v = get.Sum(obj), v = mojolearn.SessionFunctions(obj, 'Sum'); end
        function v = get.TLearner(obj), v = mojolearn.SessionFunctions(obj, 'TLearner'); end
        function v = get.TSNE(obj), v = mojolearn.SessionFunctions(obj, 'TSNE'); end
        function v = get.Tanh(obj), v = mojolearn.SessionFunctions(obj, 'Tanh'); end
        function v = get.Tanhshrink(obj), v = mojolearn.SessionFunctions(obj, 'Tanhshrink'); end
        function v = get.TanimotoKernel(obj), v = mojolearn.SessionFunctions(obj, 'TanimotoKernel'); end
        function v = get.TargetEncoder(obj), v = mojolearn.SessionFunctions(obj, 'TargetEncoder'); end
        function v = get.TensorInfo(obj), v = mojolearn.SessionFunctions(obj, 'TensorInfo'); end
        function v = get.TfidfTransformer(obj), v = mojolearn.SessionFunctions(obj, 'TfidfTransformer'); end
        function v = get.TfidfVectorizer(obj), v = mojolearn.SessionFunctions(obj, 'TfidfVectorizer'); end
        function v = get.TheilSenRegressor(obj), v = mojolearn.SessionFunctions(obj, 'TheilSenRegressor'); end
        function v = get.Theta(obj), v = mojolearn.SessionFunctions(obj, 'Theta'); end
        function v = get.Threshold(obj), v = mojolearn.SessionFunctions(obj, 'Threshold'); end
        function v = get.TimeSeriesKMeans(obj), v = mojolearn.SessionFunctions(obj, 'TimeSeriesKMeans'); end
        function v = get.TimeSeriesSplit(obj), v = mojolearn.SessionFunctions(obj, 'TimeSeriesSplit'); end
        function v = get.TokenBatches(obj), v = mojolearn.SessionFunctions(obj, 'TokenBatches'); end
        function v = get.TokenCrossEntropyLoss(obj), v = mojolearn.SessionFunctions(obj, 'TokenCrossEntropyLoss'); end
        function v = get.TokenizedCorpus(obj), v = mojolearn.SessionFunctions(obj, 'TokenizedCorpus'); end
        function v = get.Tokenizer(obj), v = mojolearn.SessionFunctions(obj, 'Tokenizer'); end
        function v = get.TotalCountNormalizer(obj), v = mojolearn.SessionFunctions(obj, 'TotalCountNormalizer'); end
        function v = get.TrainedBpeVocabulary(obj), v = mojolearn.SessionFunctions(obj, 'TrainedBpeVocabulary'); end
        function v = get.TransformedTargetRegressor(obj), v = mojolearn.SessionFunctions(obj, 'TransformedTargetRegressor'); end
        function v = get.TransformerBlock(obj), v = mojolearn.SessionFunctions(obj, 'TransformerBlock'); end
        function v = get.TransformerDecodeSession(obj), v = mojolearn.SessionFunctions(obj, 'TransformerDecodeSession'); end
        function v = get.TransformerDecoderLayer(obj), v = mojolearn.SessionFunctions(obj, 'TransformerDecoderLayer'); end
        function v = get.TransformerEncoderLayer(obj), v = mojolearn.SessionFunctions(obj, 'TransformerEncoderLayer'); end
        function v = get.TransformerState(obj), v = mojolearn.SessionFunctions(obj, 'TransformerState'); end
        function v = get.TreeExplainer(obj), v = mojolearn.SessionFunctions(obj, 'TreeExplainer'); end
        function v = get.TruncatedSVD(obj), v = mojolearn.SessionFunctions(obj, 'TruncatedSVD'); end
        function v = get.TunedThresholdClassifierCV(obj), v = mojolearn.SessionFunctions(obj, 'TunedThresholdClassifierCV'); end
        function v = get.TweedieRegressor(obj), v = mojolearn.SessionFunctions(obj, 'TweedieRegressor'); end
        function v = get.UMAP(obj), v = mojolearn.SessionFunctions(obj, 'UMAP'); end
        function v = get.UniversalKriging(obj), v = mojolearn.SessionFunctions(obj, 'UniversalKriging'); end
        function v = get.UnobservedComponents(obj), v = mojolearn.SessionFunctions(obj, 'UnobservedComponents'); end
        function v = get.UnscentedKalmanFilter(obj), v = mojolearn.SessionFunctions(obj, 'UnscentedKalmanFilter'); end
        function v = get.Upsample(obj), v = mojolearn.SessionFunctions(obj, 'Upsample'); end
        function v = get.UserModel(obj), v = mojolearn.SessionFunctions(obj, 'UserModel'); end
        function v = get.UserObjective(obj), v = mojolearn.SessionFunctions(obj, 'UserObjective'); end
        function v = get.UserStateSpace(obj), v = mojolearn.SessionFunctions(obj, 'UserStateSpace'); end
        function v = get.VAR(obj), v = mojolearn.SessionFunctions(obj, 'VAR'); end
        function v = get.VarianceThreshold(obj), v = mojolearn.SessionFunctions(obj, 'VarianceThreshold'); end
        function v = get.VariogramModel(obj), v = mojolearn.SessionFunctions(obj, 'VariogramModel'); end
        function v = get.VotingClassifier(obj), v = mojolearn.SessionFunctions(obj, 'VotingClassifier'); end
        function v = get.VotingRegressor(obj), v = mojolearn.SessionFunctions(obj, 'VotingRegressor'); end
        function v = get.WarmupCosineLR(obj), v = mojolearn.SessionFunctions(obj, 'WarmupCosineLR'); end
        function v = get.WarmupLinearLR(obj), v = mojolearn.SessionFunctions(obj, 'WarmupLinearLR'); end
        function v = get.WaveletPacket(obj), v = mojolearn.SessionFunctions(obj, 'WaveletPacket'); end
        function v = get.WeibullAFTFitter(obj), v = mojolearn.SessionFunctions(obj, 'WeibullAFTFitter'); end
        function v = get.WhiteKernel(obj), v = mojolearn.SessionFunctions(obj, 'WhiteKernel'); end
        function v = get.Worker(obj), v = mojolearn.SessionFunctions(obj, 'Worker'); end
        function v = get.XLearner(obj), v = mojolearn.SessionFunctions(obj, 'XLearner'); end
        function v = get.Xdawn(obj), v = mojolearn.SessionFunctions(obj, 'Xdawn'); end
        function v = get.ZeroPad1d(obj), v = mojolearn.SessionFunctions(obj, 'ZeroPad1d'); end
        function v = get.ZeroPad2d(obj), v = mojolearn.SessionFunctions(obj, 'ZeroPad2d'); end
        function v = get.make_scorer(obj), v = mojolearn.SessionFunctions(obj, 'make_scorer'); end

        function varargout = close(obj, varargin)
            %CLOSE  The Python method close. Release every tensor and device buffer the session holds.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('close', varargin{:});
        end

        function varargout = reset(obj, varargin)
            %RESET  The Python method reset. Drop every computed tensor and the recorded graph; the tensors you gave the session stay, ready for the next step. The session's random draws go on where they were, so a training loop that resets each step meets a fresh dropout mask each step: to start the draws again, open a new Session, or pass a `seed` to the calls that draw.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('reset', varargin{:});
        end

        function varargout = free(obj, varargin)
            %FREE  The Python method free (keywords: h). Release the tensor `h` and its storage; using it afterwards raises.
            %   h: The input tensor, a tensor of this session (int, required).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('free', varargin{:});
        end

        function varargout = gradient_report(obj, varargin)
            %GRADIENT_REPORT  The Python method gradient_report (keywords: handles, values). A report on the gradients of the tensors `handles` after a backward: per tensor the operation that made it, its shape and parents, whether it requires a gradient, a summary of its gradient (or why none is available) and, with `values=True`, a summary of its value.
            %   handles: The tensors to report on: one tensor of this session or a list of them; the report has one row
            %     per tensor, in this order (list, required).
            %   values: Also summarize each tensor's value (NaN, infinity, zeros and the squared L2 norm in float32);
            %     False leaves the row's value null (bool, default true).
            %   Returns report: A JSON list with one object per tensor: handle, node, operation, shape, parents,
            %     requires_grad, inference_value, stale, value (a summary or null), gradient (a summary, or null when
            %     none is available), available, and reason (why no gradient is available, else null).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('gradient_report', varargin{:});
        end

        function varargout = execution_profile_begin(obj, varargin)
            %EXECUTION_PROFILE_BEGIN  The Python method execution_profile_begin. Start counting the executor's work until `execution_profile_end`: device allocations and frees, live and retained bytes, uploads, downloads and synchronizations.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('execution_profile_begin', varargin{:});
        end

        function varargout = execution_profile_end(obj, varargin)
            %EXECUTION_PROFILE_END  The Python method execution_profile_end. Stop counting and return the executor's counters since `execution_profile_begin` as a JSON document (format 'mojolearn-execution-profile/1'): the device, whether the count is complete, allocations, frees, live and peak retained bytes, upload, download and synchronization calls and bytes, and the launches.
            %   Returns profile: A JSON object: format, device, complete (whether every operation was counted),
            %     opaque_external_calls, allocations, allocated_bytes, frees, freed_bytes, live_bytes, retained_bytes,
            %     peak_retained_bytes, upload_calls, upload_bytes, download_calls, download_bytes, launches (how many
            %     launches the executor took) and sync_calls.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('execution_profile_end', varargin{:});
        end

        function varargout = profile_reset(obj, varargin)
            %PROFILE_RESET  The Python method profile_reset. Clear the process's kernel launch counters that `profile_report` reads.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('profile_reset', varargin{:});
        end

        function varargout = profile_report(obj, varargin)
            %PROFILE_REPORT  The Python method profile_report. The process's kernel launch counters since the library loaded or since `profile_reset`, as text. The counters are kept only by a build made with launch profiling on; in other builds the report holds its header with zero launches.
            %   Returns report: The report text: a header line with the profiling level and the total launches, then one
            %     OP line per operation code (launches, elements and, at level 2, milliseconds), one SHAPE line per
            %     matrix product (route, M, N, K) and one KIND line per phase and node kind.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('profile_report', varargin{:});
        end

        function varargout = tensor(obj, varargin)
            %TENSOR  The Python method tensor (keywords: requires_grad, dtype). Copy the host array `x` into a new tensor of the session; with `requires_grad=True` gradients are recorded for it, so it can be a parameter. Returns the tensor.
            %   x: The host array to copy, of any shape up to eight dimensions (a 1-D array of n values keeps its shape
            %     (n,), as torch.tensor, and broadcasts as a row; a 0-D array is a (1, 1) tensor); float or integer
            %     values, stored as float32.
            %   requires_grad: Record gradients for this tensor, so that backward computes its gradient and step can
            %     train it; it takes effect in a recording session (bool, default false).
            %   dtype: None or 'float32' (the default): the values stored as float32. 'float64': a tensor of float64
            %     numbers, for the functions that compute in float64 (the solvers called with dtype='float64') and their
            %     gradients: a C-ordered float64 array is stored as it is; float32, float16, int8 and uint8 values are
            %     stored exactly; the wider integer dtypes are refused. Operations that compute in float32 refuse such a
            %     tensor: cast it with to(x, 'float32') (str|None, default null).
            %   Returns result: The new tensor, held by this session.
            %   With no argument, the functions of the module (s.tensor.<name>(x)).
            if nargin == 1
                varargout = {mojolearn.SessionFunctions(obj, 'tensor')};
                return;
            end
            [varargout{1:max(nargout, 1)}] = obj.apply_method('tensor', varargin{:});
        end

        function varargout = upload(obj, varargin)
            %UPLOAD  The Python method upload (keywords: x). Write the host array `a` into the existing tensor `x` in place (cast as `tensor` casts; an ids tensor takes integers) and return `x`. `a` must have the tensor's shape; a tensor computed by an operation is refused (its values belong to the recorded graph), as load_weights refuses it.
            %   a: The new values, a host array with x's shape: float or integer values for a float32 tensor, integer
            %     values for an ids tensor.
            %   x: The tensor to overwrite: one made with tensor, ids or state, never the result of an operation (int,
            %     required).
            %   Returns result: The tensor x itself, now holding the new values.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('upload', varargin{:});
        end

        function varargout = ids(obj, varargin)
            %IDS  The Python method ids. Copy the integer host array `x` into a new integer tensor of the session, for token ids, indices and class codes. Returns the tensor.
            %   x: The integer host array to copy, of any shape up to eight dimensions; its values are stored as int32.
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('ids', varargin{:});
        end

        function varargout = state(obj, varargin)
            %STATE  The Python method state (keywords: ids). Copy the host array `x` into a new state tensor of the session, a value carried between steps that gradients do not flow into (integer with `ids=True`). Returns the tensor.
            %   x: The host array of the state's initial value, of any shape up to eight dimensions; stored as float32,
            %     or as int32 with ids=True.
            %   ids: Store the state as integers (an ids tensor, for positions and counters) instead of float32 values
            %     (bool, default false).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('state', varargin{:});
        end

        function varargout = shape(obj, varargin)
            %SHAPE  The Python method shape (keywords: h). The shape of tensor `h`, as a tuple of ints.
            %   h: The input tensor, a tensor of this session (int, required).
            %   Returns shape: The tensor's dimensions in order, one int per axis.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('shape', varargin{:});
        end

        function varargout = numpy(obj, varargin)
            %NUMPY  The Python method numpy (keywords: h). The tensor's values as a host array, in the tensor's own dtype; a NaN or an infinity the tensor holds is returned as it is.
            %   h: The input tensor, a tensor of this session (int, required).
            %   Returns array: The tensor's values in its shape: float32, int32 for an ids tensor, or float64 for a
            %     tensor of float64 numbers.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('numpy', varargin{:});
        end

        function varargout = scalar(obj, varargin)
            %SCALAR  The Python method scalar (keywords: h). The value of the one-element tensor `h` as a Python float; a tensor with more than one element raises.
            %   h: The input tensor, a tensor of this session (int, required).
            %   Returns value: The tensor's one value, as a float.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('scalar', varargin{:});
        end

        function varargout = full(obj, varargin)
            %FULL  The Python method full (keywords: shape, value). A new float32 tensor of `shape` with every element `value`.
            %   shape: The new tensor's shape: one positive int, or a list of one to eight positive ints (int|list,
            %     required).
            %   value: The value of every element, stored as float32 (float, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('full', varargin{:});
        end

        function varargout = copy_(obj, varargin)
            %COPY_  The Python method copy (keywords: input). A new tensor holding a copy of `input`'s values; gradients flow back to `input`. Its core name is `copy`.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('copy', varargin{:});
        end

        function varargout = detach(obj, varargin)
            %DETACH  The Python method detach (keywords: input). A new tensor with `input`'s values that is cut from the graph: no gradient flows back through it.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('detach', varargin{:});
        end

        function varargout = to(obj, varargin)
            %TO  The Python method to (keywords: input, dtype). `input`'s values in another floating-point width, a new tensor, as torch.Tensor.to(dtype). 'float64': each float32 value as a float64 number, exactly, for the functions that compute in float64 and their gradients. 'float32': each float64 number as the nearest float32 value, which every operation of the session takes. Gradients flow back to `input`: exactly into a float64 tensor, and rounded to float32 once into a float32 one. A tensor that already has the asked width is copied.
            %   input: The input tensor, a tensor of this session holding float32 or float64 numbers (not ids) (int,
            %     required).
            %   dtype: The width to cast to: 'float64' or 'float32'; any other word raises (str, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('to', varargin{:});
        end

        function varargout = matmul(obj, varargin)
            %MATMUL  The Python method matmul (keywords: input, other). The matrix product input @ other, batched over leading axes as torch.matmul; a 1-D operand is a row (first) or a column (second) whose added dim is removed from the result, as torch. Returns a new tensor.
            %   input: The first operand, a tensor of this session (int, required).
            %   other: The second operand, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('matmul', varargin{:});
        end

        function varargout = add(obj, varargin)
            %ADD  The Python method add (keywords: input, other, alpha). The elementwise sum input + alpha * other, broadcast, as torch.add(input, other, *, alpha=1). Returns a new tensor.
            %   input: The first operand, a tensor of this session (int, required).
            %   other: The second operand: a tensor of this session that broadcasts with input, or a number (the result
            %     then has input's shape). Where a language's tensors are integer ids (every language but Python), give
            %     a number as a floating-point value (int|float, required).
            %   alpha: The multiplier of other, as torch's alpha; None (the default) is 1 (float|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('add', varargin{:});
        end

        function varargout = sub(obj, varargin)
            %SUB  The Python method sub (keywords: input, other). The elementwise difference input - other, broadcast. Returns a new tensor.
            %   input: The first operand, a tensor of this session (int, required).
            %   other: The second operand: a tensor of this session that broadcasts with input, or a number (the result
            %     then has input's shape). Where a language's tensors are integer ids (every language but Python), give
            %     a number as a floating-point value (int|float, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('sub', varargin{:});
        end

        function varargout = mul(obj, varargin)
            %MUL  The Python method mul (keywords: input, other). The elementwise product input * other, broadcast. Returns a new tensor.
            %   input: The first operand, a tensor of this session (int, required).
            %   other: The second operand: a tensor of this session that broadcasts with input, or a number (the result
            %     then has input's shape). Where a language's tensors are integer ids (every language but Python), give
            %     a number as a floating-point value (int|float, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('mul', varargin{:});
        end

        function varargout = div(obj, varargin)
            %DIV  The Python method div (keywords: input, other, rounding_mode). The elementwise quotient input / other, broadcast, as torch.div(input, other, *, rounding_mode=None). Returns a new tensor.
            %   input: The first operand, a tensor of this session (int, required).
            %   other: The second operand: a tensor of this session that broadcasts with input, or a number (the result
            %     then has input's shape). Where a language's tensors are integer ids (every language but Python), give
            %     a number as a floating-point value (int|float, required).
            %   rounding_mode: None (the default) the true quotient; 'floor' rounds it down and 'trunc' toward zero, as
            %     torch (no gradient through the rounding) (str|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('div', varargin{:});
        end

        function varargout = relu(obj, varargin)
            %RELU  The Python method relu (keywords: input). max(x, 0) elementwise. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('relu', varargin{:});
        end

        function varargout = sigmoid(obj, varargin)
            %SIGMOID  The Python method sigmoid (keywords: input). 1 / (1 + exp(-x)) elementwise. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('sigmoid', varargin{:});
        end

        function varargout = tanh(obj, varargin)
            %TANH  The Python method tanh (keywords: input). tanh(x) elementwise. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('tanh', varargin{:});
        end

        function varargout = exp(obj, varargin)
            %EXP  The Python method exp (keywords: input). exp(x) elementwise. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('exp', varargin{:});
        end

        function varargout = log(obj, varargin)
            %LOG  The Python method log (keywords: input). The natural logarithm of x elementwise. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('log', varargin{:});
        end

        function varargout = sqrt(obj, varargin)
            %SQRT  The Python method sqrt (keywords: input). The square root of x elementwise. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('sqrt', varargin{:});
        end

        function varargout = scale(obj, varargin)
            %SCALE  The Python method scale (keywords: input, factor). x multiplied by the constant `factor`. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   factor: The constant every element is multiplied by (as float32) (float, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('scale', varargin{:});
        end

        function varargout = transpose_(obj, varargin)
            %TRANSPOSE_  The Python method transpose (keywords: input, a, b). x with axes `a` and `b` swapped (by default the last two). Returns a new tensor. Its core name is `transpose`.
            %   input: The input tensor, a tensor of this session (int, required).
            %   a: The first axis to swap (negative counts from the end); the second to last by default (int, default
            %     -2).
            %   b: The second axis to swap (negative counts from the end); the last by default (int, default -1).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('transpose', varargin{:});
        end

        function varargout = permute(obj, varargin)
            %PERMUTE  The Python method permute (keywords: input, dims, axes). x with its axes reordered as `axes`. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dims: The new order of the axes, one entry per axis of x (negative counts from the end): output axis k
            %     is input axis dims[k]. Required (here or as axes) (list|None, default null).
            %   axes: NumPy's name for dims (the same parameter: give one of them) (list|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('permute', varargin{:});
        end

        function varargout = reshape_(obj, varargin)
            %RESHAPE_  The Python method reshape (keywords: input, shape). x with the same elements in row-major order and the new `shape` (one entry may be -1). Returns a new tensor. Its core name is `reshape`.
            %   input: The input tensor, a tensor of this session (int, required).
            %   shape: The new shape, one to eight ints whose product is x's element count; one entry may be -1, worked
            %     out from the others (list, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('reshape', varargin{:});
        end

        function varargout = flatten(obj, varargin)
            %FLATTEN  The Python method flatten (keywords: input, start_dim, end_dim). input with the axes `start_dim` to `end_dim` merged into one, as torch.flatten(input, start_dim=0, end_dim=-1): by default every axis, a 1-D tensor. Returns a new tensor (a view).
            %   input: The input tensor, a tensor of this session (int, required).
            %   start_dim: The first axis to merge (negative counts from the end); 0, the first axis, by default (int,
            %     default 0).
            %   end_dim: The last axis to merge, included (negative counts from the end); the last axis by default (int,
            %     default -1).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('flatten', varargin{:});
        end

        function varargout = squeeze(obj, varargin)
            %SQUEEZE  The Python method squeeze (keywords: input, dim, axis). x without the size-1 axis `axis` (every size-1 axis when None). Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The size-1 axis or axes to remove (negative counts from the end); an axis whose length is not 1
            %     raises. None removes every size-1 axis (int|list|None, default null).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|list|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('squeeze', varargin{:});
        end

        function varargout = unsqueeze(obj, varargin)
            %UNSQUEEZE  The Python method unsqueeze (keywords: input, dim, axis). x with a new size-1 axis inserted at `axis`. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The position of the new axis in the result, from 0 to x's rank (negative counts from the end of the
            %     result: -1 appends it). Required (here or as axis) (int|None, default null).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('unsqueeze', varargin{:});
        end

        function varargout = sum(obj, varargin)
            %SUM  The Python method sum (keywords: input, dim, keepdim, axis, keepdims). The sum of x over `dim` (every element when None), as torch: the reduced dims are dropped unless `keepdim=True` keeps them with size 1, so a reduction of every element is a 0-dim tensor. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The axis or axes to reduce (negative counts from the end); None reduces every axis (int|list|None,
            %     default null).
            %   keepdim: Keep each reduced axis with length 1 (True) or drop it (False), as torch's keepdim. None, the
            %     default, is torch's False: a reduction over a dim drops it, and a reduction over every element is a
            %     0-dim tensor (bool|None, default null).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|list|None, default null).
            %   keepdims: NumPy's name for keepdim (the same parameter: give one of them) (bool|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('sum', varargin{:});
        end

        function varargout = mean(obj, varargin)
            %MEAN  The Python method mean (keywords: input, dim, keepdim, axis, keepdims). The mean of x over `dim` (every element when None), as torch: the reduced dims are dropped unless `keepdim=True` keeps them with size 1, so a reduction of every element is a 0-dim tensor. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The axis or axes to reduce (negative counts from the end); None reduces every axis (int|list|None,
            %     default null).
            %   keepdim: Keep each reduced axis with length 1 (True) or drop it (False), as torch's keepdim. None, the
            %     default, is torch's False: a reduction over a dim drops it, and a reduction over every element is a
            %     0-dim tensor (bool|None, default null).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|list|None, default null).
            %   keepdims: NumPy's name for keepdim (the same parameter: give one of them) (bool|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('mean', varargin{:});
        end

        function varargout = max(obj, varargin)
            %MAX  The Python method max (keywords: input, dim, keepdim, axis, keepdims). The maximum of x over `dim` (every element when None), as torch: the reduced dims are dropped unless `keepdim=True` keeps them with size 1, so a reduction of every element is a 0-dim tensor. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The axis or axes to reduce (negative counts from the end); None reduces every axis (int|list|None,
            %     default null).
            %   keepdim: Keep each reduced axis with length 1 (True) or drop it (False), as torch's keepdim. None, the
            %     default, is torch's False: a reduction over a dim drops it, and a reduction over every element is a
            %     0-dim tensor (bool|None, default null).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|list|None, default null).
            %   keepdims: NumPy's name for keepdim (the same parameter: give one of them) (bool|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('max', varargin{:});
        end

        function varargout = softmax(obj, varargin)
            %SOFTMAX  The Python method softmax (keywords: input, dim, axis). The softmax of x over `axis`: exp(x) divided by its sum over that axis. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The axis to work along (negative counts from the end); None, the default, is the last axis (torch
            %     requires dim: ours defaults to the last axis) (int|None, default null).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('softmax', varargin{:});
        end

        function varargout = log_softmax(obj, varargin)
            %LOG_SOFTMAX  The Python method log_softmax (keywords: input, dim, axis). The log of the softmax of x over `axis`, computed stably as x minus its log-sum-exp. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The axis to work along (negative counts from the end); None, the default, is the last axis (torch
            %     requires dim: ours defaults to the last axis) (int|None, default null).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('log_softmax', varargin{:});
        end

        function varargout = cat_(obj, varargin)
            %CAT_  The Python method cat (keywords: tensors, dim, axis). The tensors joined along `dim`, as torch.cat(tensors, dim=0); the other axes must agree. Returns a new tensor. Its core name is `cat`.
            %   tensors: The tensors to join, at least one, in order; every axis but dim has the same length in each
            %     (list, required).
            %   dim: The axis to work along (negative counts from the end); None, the default, is the first axis,
            %     torch's dim=0 (int|None, default null).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('cat', varargin{:});
        end

        function varargout = split(obj, varargin)
            %SPLIT  The Python method split (keywords: input, sizes_or_sections, dim, axis). x cut along `axis` into pieces: equal sections when `sizes_or_sections` is an int, else pieces of the listed sizes. Returns the pieces as new tensors.
            %   input: The input tensor, a tensor of this session (int, required).
            %   sizes_or_sections: An int: the number of equal pieces, which must divide the axis length; or a list of
            %     positive piece lengths that sum to the axis length (int|list, required).
            %   dim: The axis to work along (negative counts from the end); None, the default, is the first axis,
            %     torch's dim=0 (int|None, default null).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|None, default null).
            %   Returns views: The pieces in order along the axis, each a new tensor of this session; gradients flow
            %     back to x.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('split', varargin{:});
        end

        function varargout = take(obj, varargin)
            %TAKE  The Python method take (keywords: input, index_tensor). The elements of input at the integer positions `index`, input read as one flat sequence, as torch.take(input, index): the result has index's shape. `index` is a host array or an integer tensor; each position must lie in [0, the number of elements); a position outside raises. Slices along an axis are Session.index_select.
            %   index: The integer positions in the flattened input, each in [0, its number of elements), as a host
            %     array; give this or index_tensor.
            %   input: The input tensor, a tensor of this session, read flat (int, required).
            %   index_tensor: The positions as an ids() tensor of this session, instead of an index array (int|None,
            %     default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('take', varargin{:});
        end

        function varargout = conv2d(obj, varargin)
            %CONV2D  The Python method conv2d (keywords: input, weight, bias, stride, padding, dilation, groups). A 2-D convolution of x (N, C, H, W) with `weight` (out, C / groups, kh, kw) and optional `bias`, with `stride`, `padding`, `dilation` and `groups` as torch.nn.functional.conv2d. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   weight: The kernels, an (out_channels, C / groups, kh, kw) tensor of this session, as
            %     torch.nn.functional.conv2d takes them (int, required).
            %   bias: An optional bias tensor of this session, added to the result; None adds none (int|None, default
            %     null).
            %   stride: The step between kernel positions, at least 1: one int for every spatial axis or one per axis
            %     (int|list, default 1).
            %   padding: Zeros added at both ends of each spatial axis: one int for every axis or one per axis; or
            %     'valid' (no padding) or 'same' (the output keeps the input's size, which needs stride 1 and dilation *
            %     (kernel size - 1) even on every axis) (int|list|str, default 0).
            %   dilation: Spacing between kernel elements: one int for every spatial axis or one per axis (int|list,
            %     default 1).
            %   groups: The number of channel groups, which must divide the input and output channels: each block of
            %     outputs sees only its block of inputs (groups equal to the input channels is a depthwise convolution)
            %     (int, default 1).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('conv2d', varargin{:});
        end

        function varargout = max_pool2d(obj, varargin)
            %MAX_POOL2D  The Python method max_pool2d (keywords: input, kernel_size, stride, padding, dilation, ceil_mode, return_indices). A 2-D max pool of x (N, C, H, W) as torch.nn.functional.max_pool2d: windows of `kernel_size` moved by `stride` (None: kernel_size), with `padding`, `dilation` and `ceil_mode`. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   kernel_size: The window size, at least 1: one int for every spatial axis or one per axis (int|list,
            %     required).
            %   stride: The step between windows, at least 1: one int for every spatial axis or one per axis; None uses
            %     kernel_size (int|list|None, default null).
            %   padding: Implicit padding (minus infinity) on both sides of each spatial axis: one int for every axis or
            %     one per axis, each non-negative and at most half of kernel_size (int|list, default 0).
            %   dilation: Spacing between kernel elements: one int for every spatial axis or one per axis (int|list,
            %     default 1).
            %   ceil_mode: Round the output length up instead of down, so a last partial window that starts inside the
            %     input or its left padding is kept, as torch does (bool, default false).
            %   return_indices: Also return the indices of the maxima, as torch: each output's flat position in its
            %     (sample, channel) plane of x, an ids tensor of the output's shape (bool, default false).
            %   Returns result: The new tensor, held by this session; with return_indices the values at the indices,
            %     whose gradient reaches those positions of x.
            %   Returns indices: The positions of the maxima, an ids tensor of the result's shape: each one's flat index
            %     in its (sample, channel) plane of x, as torch's return_indices.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('max_pool2d', varargin{:});
        end

        function varargout = avg_pool2d(obj, varargin)
            %AVG_POOL2D  The Python method avg_pool2d (keywords: input, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override). A 2-D average pool of x (N, C, H, W) as torch.nn.functional.avg_pool2d: windows of `kernel_size` moved by `stride` (None: kernel_size), with `padding`, `ceil_mode`, `count_include_pad` and `divisor_override`. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   kernel_size: The window size, at least 1: one int for every spatial axis or one per axis (int|list,
            %     required).
            %   stride: The step between windows, at least 1: one int for every spatial axis or one per axis; None uses
            %     kernel_size (int|list|None, default null).
            %   padding: Zeros added on both sides of each spatial axis, at least 0 and at most half of kernel_size: one
            %     int for every axis or one per axis (int|list, default 0).
            %   ceil_mode: Round the output length up instead of down, so a last partial window that starts inside the
            %     input or its left padding is kept, as torch does (bool, default false).
            %   count_include_pad: Count the zero padding in each window's divisor (True), or only the window's
            %     positions inside the input (False) (bool, default true).
            %   divisor_override: A positive int that divides every window's sum instead of the window's size; None
            %     divides by the size (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('avg_pool2d', varargin{:});
        end

        function varargout = erf(obj, varargin)
            %ERF  The Python method erf (keywords: input). The error function of x elementwise. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('erf', varargin{:});
        end

        function varargout = gelu(obj, varargin)
            %GELU  The Python method gelu (keywords: input, approximate). GELU of x elementwise, exact (x * Phi(x)) or with `approximate='tanh'` the tanh approximation. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   approximate: 'none' for the exact GELU x * Phi(x), or 'tanh' for 0.5 * x * (1 + tanh(sqrt(2 / pi) * (x +
            %     0.044715 * x^3))); any other word raises (str, default "none").
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('gelu', varargin{:});
        end

        function varargout = softplus(obj, varargin)
            %SOFTPLUS  The Python method softplus (keywords: input, beta, threshold). log(1 + exp(beta * x)) / beta elementwise, and x itself where beta * x is above threshold, as torch.nn.functional.softplus(input, beta=1.0, threshold=20.0). Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   beta: The sharpness, positive (float, default 1.0).
            %   threshold: Above it (beta * x), the result is x itself (float, default 20.0).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('softplus', varargin{:});
        end

        function varargout = silu(obj, varargin)
            %SILU  The Python method silu (keywords: input). x * sigmoid(x) elementwise. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('silu', varargin{:});
        end

        function varargout = leaky_relu(obj, varargin)
            %LEAKY_RELU  The Python method leaky_relu (keywords: input, negative_slope). x where x > 0, else `negative_slope` * x, elementwise, as torch.nn.functional.leaky_relu(input, negative_slope=0.01). Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   negative_slope: The slope for negative inputs (float, default 0.01).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('leaky_relu', varargin{:});
        end

        function varargout = elu(obj, varargin)
            %ELU  The Python method elu (keywords: input, alpha). x where x > 0, else `alpha` * (exp(x) - 1), elementwise. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   alpha: The scale of the negative part: the output tends to -alpha as x goes to minus infinity (float,
            %     default 1.0).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('elu', varargin{:});
        end

        function varargout = hardsigmoid(obj, varargin)
            %HARDSIGMOID  The Python method hardsigmoid (keywords: input, alpha, beta). clip(`alpha` * x + `beta`, 0, 1) elementwise, by default torch.nn.functional.hardsigmoid's relu6(x + 3) / 6 (alpha 1/6, beta 0.5); alpha=0.2 gives ONNX's HardSigmoid. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   alpha: The slope of the linear part, torch's 1/6 by default (ONNX's HardSigmoid: 0.2) (float, default
            %     0.16666666666666666).
            %   beta: The offset of the linear part, its value at x = 0 (float, default 0.5).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('hardsigmoid', varargin{:});
        end

        function varargout = hardswish(obj, varargin)
            %HARDSWISH  The Python method hardswish (keywords: input). x * relu6(x + 3) / 6 elementwise, as torch.nn.functional.hardswish. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('hardswish', varargin{:});
        end

        function varargout = abs(obj, varargin)
            %ABS  The Python method abs (keywords: input). |x| elementwise. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('abs', varargin{:});
        end

        function varargout = floor(obj, varargin)
            %FLOOR  The Python method floor (keywords: input). The largest integer not above x, elementwise. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('floor', varargin{:});
        end

        function varargout = ceil(obj, varargin)
            %CEIL  The Python method ceil (keywords: input). The smallest integer not below x, elementwise. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('ceil', varargin{:});
        end

        function varargout = round(obj, varargin)
            %ROUND  The Python method round (keywords: input, decimals). x rounded to `decimals` decimal places elementwise (the nearest integer by default), a half to the even one, as torch.round(input, *, decimals=0). Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   decimals: The decimal places, as torch: round(x * 10**decimals) / 10**decimals (a negative value rounds
            %     to tens, hundreds, ...) (int, default 0).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('round', varargin{:});
        end

        function varargout = sin(obj, varargin)
            %SIN  The Python method sin (keywords: input). sin(x) elementwise, x in radians. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('sin', varargin{:});
        end

        function varargout = cos(obj, varargin)
            %COS  The Python method cos (keywords: input). cos(x) elementwise, x in radians. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('cos', varargin{:});
        end

        function varargout = sign(obj, varargin)
            %SIGN  The Python method sign (keywords: input). The sign of x elementwise: -1, 0 or 1. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('sign', varargin{:});
        end

        function varargout = reciprocal(obj, varargin)
            %RECIPROCAL  The Python method reciprocal (keywords: input). 1 / x elementwise. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('reciprocal', varargin{:});
        end

        function varargout = pow(obj, varargin)
            %POW  The Python method pow (keywords: input, exponent). x raised to `exponent` elementwise, as torch.pow(input, exponent): the exponent is a tensor of this session that broadcasts with x, or a number (`s.pow(x, 2)`, `x ** 2`). Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   exponent: The exponents: a tensor of this session that broadcasts with x, or a number; with a number a
            %     negative x needs an integer exponent. Where a language's tensors are integer ids (every language but
            %     Python), give a number as a floating-point value (int|float, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('pow', varargin{:});
        end

        function varargout = minimum(obj, varargin)
            %MINIMUM  The Python method minimum (keywords: input, other). The elementwise minimum of input and other, broadcast. Returns a new tensor.
            %   input: The first operand, a tensor of this session (int, required).
            %   other: The second operand: a tensor of this session that broadcasts with input, or a number (the result
            %     then has input's shape). Where a language's tensors are integer ids (every language but Python), give
            %     a number as a floating-point value (int|float, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('minimum', varargin{:});
        end

        function varargout = maximum(obj, varargin)
            %MAXIMUM  The Python method maximum (keywords: input, other). The elementwise maximum of input and other, broadcast. Returns a new tensor.
            %   input: The first operand, a tensor of this session (int, required).
            %   other: The second operand: a tensor of this session that broadcasts with input, or a number (the result
            %     then has input's shape). Where a language's tensors are integer ids (every language but Python), give
            %     a number as a floating-point value (int|float, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('maximum', varargin{:});
        end

        function varargout = where(obj, varargin)
            %WHERE  The Python method where (keywords: condition, input, other). input where `condition` is nonzero, else other, elementwise and broadcast, as torch.where(condition, input, other). Returns a new tensor.
            %   condition: The selector, a tensor of this session: a nonzero element picks input, zero picks other; it
            %     broadcasts with both (int, required).
            %   input: The first operand, a tensor of this session (int, required).
            %   other: The second operand, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('where', varargin{:});
        end

        function varargout = eq_(obj, varargin)
            %EQ_  The Python method eq (keywords: input, other). 1 where input == other, else 0, elementwise and broadcast, as torch.eq (a float tensor of 0 and 1 where torch's is bool). Returns a new tensor with no gradient. One truth value for the whole tensors is Session.equal. Its core name is `eq`.
            %   input: The first operand, a tensor of this session (int, required).
            %   other: The second operand: a tensor of this session that broadcasts with input, or a number (the result
            %     then has input's shape). Where a language's tensors are integer ids (every language but Python), give
            %     a number as a floating-point value (int|float, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('eq', varargin{:});
        end

        function varargout = equal(obj, varargin)
            %EQUAL  The Python method equal (keywords: input, other). Whether input and other have the same shape and every element equal (a NaN equals nothing), as torch.equal(input, other): 1.0 for true, 0.0 for false, so `if s.equal(a, b):` reads as torch's. The elementwise comparison is Session.eq.
            %   input: The first tensor, a tensor of this session (int, required).
            %   other: The second tensor, a tensor of this session (int, required).
            %   Returns value: 1.0 when the tensors are equal, else 0.0.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('equal', varargin{:});
        end

        function varargout = not_equal(obj, varargin)
            %NOT_EQUAL  The Python method not_equal (keywords: input, other). 1 where input != other, else 0, elementwise and broadcast. Returns a new tensor with no gradient.
            %   input: The first operand, a tensor of this session (int, required).
            %   other: The second operand: a tensor of this session that broadcasts with input, or a number (the result
            %     then has input's shape). Where a language's tensors are integer ids (every language but Python), give
            %     a number as a floating-point value (int|float, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('not_equal', varargin{:});
        end

        function varargout = greater(obj, varargin)
            %GREATER  The Python method greater (keywords: input, other). 1 where input > other, else 0, elementwise and broadcast. Returns a new tensor with no gradient.
            %   input: The first operand, a tensor of this session (int, required).
            %   other: The second operand: a tensor of this session that broadcasts with input, or a number (the result
            %     then has input's shape). Where a language's tensors are integer ids (every language but Python), give
            %     a number as a floating-point value (int|float, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('greater', varargin{:});
        end

        function varargout = greater_equal(obj, varargin)
            %GREATER_EQUAL  The Python method greater_equal (keywords: input, other). 1 where input >= other, else 0, elementwise and broadcast. Returns a new tensor with no gradient.
            %   input: The first operand, a tensor of this session (int, required).
            %   other: The second operand: a tensor of this session that broadcasts with input, or a number (the result
            %     then has input's shape). Where a language's tensors are integer ids (every language but Python), give
            %     a number as a floating-point value (int|float, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('greater_equal', varargin{:});
        end

        function varargout = less(obj, varargin)
            %LESS  The Python method less (keywords: input, other). 1 where input < other, else 0, elementwise and broadcast. Returns a new tensor with no gradient.
            %   input: The first operand, a tensor of this session (int, required).
            %   other: The second operand: a tensor of this session that broadcasts with input, or a number (the result
            %     then has input's shape). Where a language's tensors are integer ids (every language but Python), give
            %     a number as a floating-point value (int|float, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('less', varargin{:});
        end

        function varargout = less_equal(obj, varargin)
            %LESS_EQUAL  The Python method less_equal (keywords: input, other). 1 where input <= other, else 0, elementwise and broadcast. Returns a new tensor with no gradient.
            %   input: The first operand, a tensor of this session (int, required).
            %   other: The second operand: a tensor of this session that broadcasts with input, or a number (the result
            %     then has input's shape). Where a language's tensors are integer ids (every language but Python), give
            %     a number as a floating-point value (int|float, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('less_equal', varargin{:});
        end

        function varargout = logical_not(obj, varargin)
            %LOGICAL_NOT  The Python method logical_not (keywords: input). 1 where x is zero, else 0, elementwise. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('logical_not', varargin{:});
        end

        function varargout = logical_and(obj, varargin)
            %LOGICAL_AND  The Python method logical_and (keywords: input, other). 1 where both input and other are nonzero, else 0, elementwise and broadcast. Returns a new tensor.
            %   input: The first operand, a tensor of this session (int, required).
            %   other: The second operand, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('logical_and', varargin{:});
        end

        function varargout = logical_or(obj, varargin)
            %LOGICAL_OR  The Python method logical_or (keywords: input, other). 1 where input or other is nonzero, else 0, elementwise and broadcast. Returns a new tensor.
            %   input: The first operand, a tensor of this session (int, required).
            %   other: The second operand, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('logical_or', varargin{:});
        end

        function varargout = expand(obj, varargin)
            %EXPAND  The Python method expand (keywords: input, shape). x broadcast to `shape` (size-1 axes repeated). Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   shape: The target shape, one to eight positive ints; each axis of x must have that length or length 1
            %     (repeated to it), as NumPy broadcasting aligns them from the last axis (list, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('expand', varargin{:});
        end

        function varargout = argmax(obj, varargin)
            %ARGMAX  The Python method argmax (keywords: input, dim, keepdim, int32, axis, keepdims). The position of the largest value of input, as torch.argmax(input, dim=None, keepdim=False): along `dim`, or with dim=None (the default) the index into the flattened input, a 0-dim tensor (the first among equal values; a NaN's position when the slice holds one). Returns a new tensor without gradient: the positions as float32 values, or as an int32 ids tensor with `int32=True`; `keepdim` keeps the reduced axis (with dim=None every axis) with length 1. NumPy's names axis and keepdims are accepted for dim and keepdim.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The axis to work along (negative counts from the end); None, the default, works over the flattened
            %     input (int|None, default null).
            %   keepdim: Keep the reduced axis with length 1 (with dim=None every axis, as torch); None and False drop
            %     it (bool|None, default null).
            %   int32: Return the positions as an int32 ids tensor (for gather, embedding and the other operations that
            %     take ids); False returns them as float32 values (bool, default false).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|None, default null).
            %   keepdims: NumPy's name for keepdim (the same parameter: give one of them) (bool|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('argmax', varargin{:});
        end

        function varargout = pad(obj, varargin)
            %PAD  The Python method pad (keywords: input, pad, mode, value). input padded as torch.nn.functional.pad(input, pad, mode='constant', value=None): `pad` lists (before, after) counts for the last axis, then for the one before it, and so on; with the constant `value` (None: 0), or with `mode` 'reflect', 'replicate' or 'circular'. Returns a new tensor. A 5-D reflection or replication raises.
            %   input: The input tensor, a tensor of this session (int, required).
            %   pad: (before, after) pairs of counts from the last axis backwards, as torch.nn.functional.pad: (left,
            %     right) pads only the last axis, (left, right, top, bottom) the last two; at most one pair per axis
            %     (list, required).
            %   mode: 'constant' (the default), 'reflect' (mirrored without repeating the edge) 'replicate' (the edge
            %     value repeated) or 'circular' (the axis wrapped around, any rank, each count at most the axis's
            %     length), as torch.nn.functional.pad (str, default "constant").
            %   value: The fill value of the 'constant' mode, None meaning 0; the other modes take none (a nonzero value
            %     with them raises) (float|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('pad', varargin{:});
        end

        function varargout = any(obj, varargin)
            %ANY  The Python method any (keywords: input, dim, keepdim, axis, keepdims). 1 where any element of x along `axis` (every axis when None) is nonzero, else 0. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The axis or axes to reduce (negative counts from the end); None reduces every axis (int|list|None,
            %     default null).
            %   keepdim: Keep each reduced axis with length 1 (True) or drop it (False), as torch's keepdim. None, the
            %     default, is torch's False: a reduction over a dim drops it, and a reduction over every element is a
            %     0-dim tensor (bool|None, default null).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|list|None, default null).
            %   keepdims: NumPy's name for keepdim (the same parameter: give one of them) (bool|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('any', varargin{:});
        end

        function varargout = all(obj, varargin)
            %ALL  The Python method all (keywords: input, dim, keepdim, axis, keepdims). 1 where every element of x along `axis` (every axis when None) is nonzero, else 0. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The axis or axes to reduce (negative counts from the end); None reduces every axis (int|list|None,
            %     default null).
            %   keepdim: Keep each reduced axis with length 1 (True) or drop it (False), as torch's keepdim. None, the
            %     default, is torch's False: a reduction over a dim drops it, and a reduction over every element is a
            %     0-dim tensor (bool|None, default null).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|list|None, default null).
            %   keepdims: NumPy's name for keepdim (the same parameter: give one of them) (bool|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('all', varargin{:});
        end

        function varargout = cumsum(obj, varargin)
            %CUMSUM  The Python method cumsum (keywords: input, dim, exclusive, reverse, axis). The running sum of x along `axis`; `exclusive=True` leaves out each element itself and `reverse=True` runs from the end. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The axis to work along (negative counts from the end). Required (here or as axis), as
            %     torch.cumsum's dim (int|None, default null).
            %   exclusive: Leave each element out of its own sum: the first result along the axis is 0 (bool, default
            %     false).
            %   reverse: Run from the end of the axis toward its start (bool, default false).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('cumsum', varargin{:});
        end

        function varargout = index(obj, varargin)
            %INDEX  The Python method index (keywords: input, indices, axes). x indexed by the integer index tensors `indices` on the axes `axes`, as advanced indexing does. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   indices: One to eight tensors of integer positions (float values; a negative one counts from the end of
            %     its axis), one per indexed axis; they broadcast together as NumPy's advanced indexing does (list,
            %     required).
            %   axes: The axis each index tensor indexes, one per tensor, in ascending order; None indexes the leading
            %     axes (list|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('index', varargin{:});
        end

        function varargout = linear(obj, varargin)
            %LINEAR  The Python method linear (keywords: input, weight, bias, activation). x @ weight.T + bias over the last axis, as torch.nn.functional.linear, followed by the named `activation` when one is given. `weight` is (outputs, inputs), torch.nn.Linear's weight layout, and `bias` an optional (1, outputs) tensor; an (..., inputs) x gives an (..., outputs) result. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   weight: The weight, an (outputs, inputs) tensor of this session, torch.nn.Linear's weight layout. A
            %     weight of another shape raises (int, required).
            %   bias: An optional bias tensor of this session, added to the result; None adds none (int|None, default
            %     null).
            %   activation: The activation applied to the result: None (none), 'relu', 'sigmoid', 'tanh' or 'softmax'
            %     (over the last axis); any other word raises (str|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('linear', varargin{:});
        end

        function varargout = layer_norm(obj, varargin)
            %LAYER_NORM  The Python method layer_norm (keywords: input, normalized_shape, weight, bias, eps). Layer normalization of input over its last axis, (input - mean) / sqrt(var + eps) with the biased variance, scaled by `weight` and shifted by `bias`, as torch.nn.functional.layer_norm(input, normalized_shape, weight, bias, eps). normalized_shape names the last axis's length; normalizing over more than the last axis raises (reshape so the normalized axes are one). Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   normalized_shape: The length of input's last axis, as an int or a list of one int (torch's
            %     normalized_shape for the last axis) (int|list, required).
            %   weight: The scale applied after normalizing, a tensor of this session holding one value per feature
            %     ((features,) or (1, features)); None scales by 1 (int|None, default null).
            %   bias: The shift added after scaling, a tensor of this session of weight's shape; None shifts by 0
            %     (int|None, default null).
            %   eps: A small positive number added to the variance before its square root, for numerical stability
            %     (float, default 1e-05).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('layer_norm', varargin{:});
        end

        function varargout = dropout(obj, varargin)
            %DROPOUT  The Python method dropout (keywords: input, p, seed, counter). Inverted dropout of x: each element zeroed with probability `p`, the rest scaled by 1 / (1 - p), the mask drawn from `seed` and `counter` so it can be drawn again, or, with neither, the session's next draw: another mask at each call, the same masks on every run. A captured program keeps the draw it was captured with, and its `fit` draws a fresh mask every step. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   p: The probability of zeroing each element, in [0, 1) (float, required).
            %   seed: The seed of the random draws; the same seed and counter give the same draws on every device. With
            %     no seed and no counter each call takes the session's next draws: they differ from call to call and are
            %     the same on every run and every device. Pass a seed for a chosen stream; a counter alone uses seed 0.
            %     Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ
            %     in a reproducible sequence (int|None|estimator, default null).
            %   counter: The draw counter: with the same seed, another counter gives fresh draws and the same counter
            %     repeats them; None with a seed is 0 (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('dropout', varargin{:});
        end

        function varargout = rms_norm(obj, varargin)
            %RMS_NORM  The Python method rms_norm (keywords: input, normalized_shape, weight, eps). RMS normalization of input over its last axis, input / sqrt(mean(input^2) + eps) * weight, as torch.nn.functional.rms_norm(input, normalized_shape, weight, eps). normalized_shape names the last axis's length; normalizing over more than the last axis raises. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   normalized_shape: The length of input's last axis, as an int or a list of one int (torch's
            %     normalized_shape for the last axis) (int|list, required).
            %   weight: The scale applied after normalizing, a tensor of this session holding one value per feature of
            %     input's last axis; None scales by 1 (int|None, default null).
            %   eps: A small positive number added to the mean of squares before its square root, for numerical
            %     stability; None, as torch, uses float32's machine epsilon (2**-23, about 1.19e-07) (float|None,
            %     default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('rms_norm', varargin{:});
        end

        function varargout = rotary(obj, varargin)
            %ROTARY  The Python method rotary (keywords: input, head_dim, offset, theta). Rotary position embedding of x: each head of size `head_dim` is rotated by its position plus `offset`, with frequencies from base `theta`. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   head_dim: The width of one head: positive, even and a divisor of x's last axis, which holds the heads
            %     side by side (int, required).
            %   offset: The position of x's first row along the sequence axis (the second to last axis), at least 0; use
            %     the count of earlier tokens when decoding (int, default 0).
            %   theta: The frequency base, positive and finite: frequency j of a head is theta^(-2j / head_dim); a
            %     rotation angle of 8192 or more raises (float, default 10000.0).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('rotary', varargin{:});
        end

        function varargout = mamba_block(obj, varargin)
            %MAMBA_BLOCK  The Python method mamba_block (keywords: version, batch_size, dt_limit, requires_grad). Build a Mamba block (version 1, 2 or 3) from the arrays `weights` for decoding `batch_size` sequences, its parameters trainable with `requires_grad=True`. Returns the block, for `mamba_step`.
            %   weights: The block's weight pieces, one float array each (read flat), in the version's field order:
            %     version 1 the norm weight, in_proj, conv weight, conv bias, x_proj, dt_proj weight, dt bias, A_log, D
            %     and out_proj; version 2 the norm weight, in_proj, conv weight, conv bias, dt bias, A_log, D, the gated
            %     norm weight and out_proj. The first piece's length is d_model.
            %   version: The Mamba version, 1, 2 or 3; any other value raises (int, default 1).
            %   batch_size: The number of sequences the block decodes side by side, at least 1; it sizes the block's
            %     state (int, default 1).
            %   dt_limit: The (lo, hi) range Mamba-2 clamps its step sizes to, with 0 <= lo < hi (hi may be infinite);
            %     the default (0, inf) clamps nothing (tuple, default null).
            %   requires_grad: Make the block's weights trainable, so a recording session's backward reaches them (bool,
            %     default false).
            %   Returns block: The block, as the int64 words mamba_step takes back: its weight, state and option handles
            %     and settings.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('mamba_block', varargin{:});
        end

        function varargout = mamba_step(obj, varargin)
            %MAMBA_STEP  The Python method mamba_step (keywords: input, block). One decoding step of the Mamba `block` on x, one token per sequence, advancing the block's state. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   block: The block mamba_block returned, unchanged; its state advances in place with each step (list,
            %     required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('mamba_step', varargin{:});
        end

        function varargout = attention_block(obj, varargin)
            %ATTENTION_BLOCK  The Python method attention_block (keywords: n_heads, max_positions, batch_size, n_kv_heads, window, requires_grad, rope_theta, rope_scaling, rope_dim, qkv_bias, o_bias, norm, norm_eps, norm_bias, mlp, mlp_bias, qk_norm, attn_softcap). Build a transformer block from the arrays `weights` with `n_heads` query and `n_kv_heads` key and value heads, a cache of `max_positions` per sequence for `batch_size` sequences and the given rotary, normalization and MLP options. Returns the block, for `attention_step`.
            %   weights: The block's weight pieces, one float array each (read flat), in packing order: the attention
            %     norm and MLP norm weights (d_model each), the query, key, value and output projections, the MLP's gate
            %     (gated MLPs only), up and down projections, then the query, key and value biases (qkv_bias), the
            %     output bias (o_bias), the two norm biases (norm_bias), the MLP's up and down biases and the gate bias
            %     (mlp_bias) and the query and key norm weights (qk_norm); a piece the options leave out takes no array.
            %     At least eight arrays; the first one's length is d_model.
            %   n_heads: The number of query heads, at least 1; the head size is d_model // n_heads (int, required).
            %   max_positions: The length of the key and value cache per sequence: the most tokens a sequence can hold,
            %     at least 1 (int, required).
            %   batch_size: The number of sequences the block decodes side by side, at least 1; it sizes the block's
            %     cache (int, default 1).
            %   n_kv_heads: The number of key and value heads, which the query heads share in groups (grouped-query
            %     attention); None uses n_heads (int|None, default null).
            %   window: A sliding attention window: each token attends to at most this many latest positions; 0 attends
            %     to every cached position (int, default 0).
            %   requires_grad: Make the block's weights trainable, so a recording session's backward reaches them (bool,
            %     default false).
            %   rope_theta: The rotary embedding's frequency base (float, default 10000.0).
            %   rope_scaling: The rotary scaling as a dict (or its JSON object text), TransformerBlock's rope_scaling:
            %     'type' or 'rope_type' 'linear' with 'factor'; 'llama3' with 'factor', 'low_freq_factor',
            %     'high_freq_factor' (above the low one) and 'original_max_position_embeddings'; 'dynamic', 'yarn' or
            %     'longrope' with their keys; None scales nothing (str|None, default null).
            %   rope_dim: The number of leading features of each head that rotate (partial rotary embedding): positive,
            %     even and at most the head size; None rotates the whole head (int|None, default null).
            %   qkv_bias: The query, key and value projections have biases (three more weight arrays) (bool, default
            %     false).
            %   o_bias: The output projection has a bias (one more weight array) (bool, default false).
            %   norm: The block's normalization: 'rmsnorm', 'layernorm' or 'rmsnorm_offset' (RMSNorm scaled by 1 +
            %     weight); any other word raises (str, default "rmsnorm").
            %   norm_eps: The small positive number the normalizations add before their square root (float, default
            %     1e-06).
            %   norm_bias: The two norms have biases (two more weight arrays); needs norm='layernorm' (bool, default
            %     false).
            %   mlp: The MLP form: 'swiglu', 'gelu', 'gelu_tanh', 'geglu' or 'geglu_tanh' (the gated forms take a gate
            %     projection); any other word raises (str, default "swiglu").
            %   mlp_bias: The MLP's projections have biases (more weight arrays) (bool, default false).
            %   qk_norm: Apply an RMSNorm over each head of the queries and keys before attention (two more weight
            %     arrays of the head size); not with norm='layernorm' (bool, default false).
            %   attn_softcap: Soft-cap the attention scores to cap * tanh(score / cap); None caps nothing (float|None,
            %     default null).
            %   Returns block: The block, as the int64 words attention_step takes back: its weight, cache and option
            %     handles and settings.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('attention_block', varargin{:});
        end

        function varargout = attention_step(obj, varargin)
            %ATTENTION_STEP  The Python method attention_step (keywords: input, block). One decoding step of the transformer `block` on x, one token per sequence, appending to the block's cache. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   block: The block attention_block returned, unchanged; its key and value cache grows in place with each
            %     step (list, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('attention_step', varargin{:});
        end

        function varargout = small_mlp(obj, varargin)
            %SMALL_MLP  The Python method small_mlp (keywords: input, weight1, bias1, weight2, bias2). A two-layer perceptron in one operation: relu(x @ weight1.T + bias1) @ weight2.T + bias2. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   weight1: The first layer's weight, (hidden, inputs) as torch.nn.Linear lays it out (int, required).
            %   bias1: The first layer's bias, hidden values (int, required).
            %   weight2: The second layer's weight, (outputs, hidden) (int, required).
            %   bias2: The second layer's bias, outputs values (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('small_mlp', varargin{:});
        end

        function varargout = lm_head_loss(obj, varargin)
            %LM_HEAD_LOSS  The Python method lm_head_loss (keywords: hidden, weight, codes, ignore_index). The mean cross-entropy of the language-model head in one operation: the logits hidden @ weight.T against the token `codes`, without materializing the logits; rows whose code is `ignore_index` train nothing and the mean is over the others, as torch. Returns a new scalar tensor.
            %   hidden: The hidden states, rows * width values (any shape whose last axis is width), one row per token
            %     (int, required).
            %   weight: The output head's weight, a tensor of this session, (vocabulary, width): one row of width values
            %     per token (int, required).
            %   codes: The target token of each row as a float class index, rows values (a (rows, 1) tensor); each in
            %     [0, vocabulary) or ignore_index; any other code is never used and the session's next read of a value
            %     (numpy, item, grad) raises, naming it and its row (int, required).
            %   ignore_index: A code whose rows train nothing (loss 0, out of the mean), as torch's ignore_index; pass
            %     -100 for torch's convention. None (the default) ignores no code: every code must be a token (int|None,
            %     default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('lm_head_loss', varargin{:});
        end

        function varargout = lstm(obj, varargin)
            %LSTM  The Python method lstm (keywords: input, weight_ih, weight_hh, bias_ih, bias_hh, h_0, c_0, lengths, reverse, return_state, weight_hr). One LSTM layer over the sequence x with the given weights and biases (PyTorch's layout and gate order), from the initial states `h_0` and `c_0` (zeros when None); `lengths` stops each sequence at its length and `reverse=True` runs backwards. Returns the output sequence and, with `return_state=True`, the final (h, c).
            %   input: The sequence, a (steps, batch, inputs) tensor of this session, time first (as torch.nn.LSTM takes
            %     it by default) (int, required).
            %   weight_ih: The input-to-hidden weight, (G * hidden, inputs) in PyTorch's layout and gate order: G is 4
            %     for lstm (input, forget, cell, output), 3 for gru (reset, update, new) and 1 for rnn (int, required).
            %   weight_hh: The hidden-to-hidden weight, (G * hidden, hidden), G as for weight_ih (with lstm's weight_hr,
            %     (4 * hidden, proj_size)) (int, required).
            %   bias_ih: The input-to-hidden bias, a (1, G * hidden) tensor, G as for weight_ih (int, required).
            %   bias_hh: The hidden-to-hidden bias, a (1, G * hidden) tensor, G as for weight_ih (int, required).
            %   h_0: The initial hidden state, (batch, hidden) values (lstm with weight_hr: (batch, proj_size)); None
            %     starts from zeros. One that requires a gradient receives it in a recording session, as torch's does
            %     (int|None, default null).
            %   c_0: The initial cell state, (batch, hidden) values; None starts from zeros. One that requires a
            %     gradient receives it in a recording session, as torch's does (int|None, default null).
            %   lengths: A float tensor of one length per sequence (batch values), each in [1, steps]: at and past its
            %     length a sequence carries its state forward unchanged, so its later outputs repeat its last state;
            %     None runs every sequence to the end (int|None, default null).
            %   reverse: Run the sequence from its last step to its first (each sequence from its own length with
            %     lengths); the output stays in time order (bool, default false).
            %   return_state: Also return the final state (state); False returns only the output sequence (bool, default
            %     false).
            %   weight_hr: The hidden-state projection of a projected LSTM, (proj_size, hidden) as
            %     torch.nn.LSTM(proj_size=...) holds it: the hidden state and the outputs are proj_size wide; None
            %     projects nothing (int|None, default null).
            %   Returns output: Every step's hidden state, a new (steps, batch, hidden) tensor in time order (also with
            %     reverse).
            %   Returns state: The final state, taken after the last step walked (each sequence's last valid step with
            %     lengths): [h_n] for gru and rnn, [h_n, c_n] for lstm, each (batch, hidden); both carry gradient, as
            %     torch's do.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('lstm', varargin{:});
        end

        function varargout = gru(obj, varargin)
            %GRU  The Python method gru (keywords: input, weight_ih, weight_hh, bias_ih, bias_hh, h_0, lengths, reverse, return_state). One GRU layer over the sequence x with the given weights and biases (PyTorch's layout and gate order), from the initial state `h_0` (zeros when None); `lengths` and `reverse` as for lstm. Returns the output sequence and, with `return_state=True`, the final state.
            %   input: The sequence, a (steps, batch, inputs) tensor of this session, time first (as torch.nn.LSTM takes
            %     it by default) (int, required).
            %   weight_ih: The input-to-hidden weight, (G * hidden, inputs) in PyTorch's layout and gate order: G is 4
            %     for lstm (input, forget, cell, output), 3 for gru (reset, update, new) and 1 for rnn (int, required).
            %   weight_hh: The hidden-to-hidden weight, (G * hidden, hidden), G as for weight_ih (with lstm's weight_hr,
            %     (4 * hidden, proj_size)) (int, required).
            %   bias_ih: The input-to-hidden bias, a (1, G * hidden) tensor, G as for weight_ih (int, required).
            %   bias_hh: The hidden-to-hidden bias, a (1, G * hidden) tensor, G as for weight_ih (int, required).
            %   h_0: The initial hidden state, (batch, hidden) values (lstm with weight_hr: (batch, proj_size)); None
            %     starts from zeros. One that requires a gradient receives it in a recording session, as torch's does
            %     (int|None, default null).
            %   lengths: A float tensor of one length per sequence (batch values), each in [1, steps]: at and past its
            %     length a sequence carries its state forward unchanged, so its later outputs repeat its last state;
            %     None runs every sequence to the end (int|None, default null).
            %   reverse: Run the sequence from its last step to its first (each sequence from its own length with
            %     lengths); the output stays in time order (bool, default false).
            %   return_state: Also return the final state (state); False returns only the output sequence (bool, default
            %     false).
            %   Returns output: Every step's hidden state, a new (steps, batch, hidden) tensor in time order (also with
            %     reverse).
            %   Returns state: The final state, taken after the last step walked (each sequence's last valid step with
            %     lengths): [h_n] for gru and rnn, [h_n, c_n] for lstm, each (batch, hidden); both carry gradient, as
            %     torch's do.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('gru', varargin{:});
        end

        function varargout = rnn(obj, varargin)
            %RNN  The Python method rnn (keywords: input, weight_ih, weight_hh, bias_ih, bias_hh, h_0, lengths, reverse, return_state). One Elman recurrent layer over the sequence x with the given weights and biases, from the initial state `h_0` (zeros when None); `lengths` and `reverse` as for lstm. Returns the output sequence and, with `return_state=True`, the final state.
            %   input: The sequence, a (steps, batch, inputs) tensor of this session, time first (as torch.nn.LSTM takes
            %     it by default) (int, required).
            %   weight_ih: The input-to-hidden weight, (G * hidden, inputs) in PyTorch's layout and gate order: G is 4
            %     for lstm (input, forget, cell, output), 3 for gru (reset, update, new) and 1 for rnn (int, required).
            %   weight_hh: The hidden-to-hidden weight, (G * hidden, hidden), G as for weight_ih (with lstm's weight_hr,
            %     (4 * hidden, proj_size)) (int, required).
            %   bias_ih: The input-to-hidden bias, a (1, G * hidden) tensor, G as for weight_ih (int, required).
            %   bias_hh: The hidden-to-hidden bias, a (1, G * hidden) tensor, G as for weight_ih (int, required).
            %   h_0: The initial hidden state, (batch, hidden) values (lstm with weight_hr: (batch, proj_size)); None
            %     starts from zeros. One that requires a gradient receives it in a recording session, as torch's does
            %     (int|None, default null).
            %   lengths: A float tensor of one length per sequence (batch values), each in [1, steps]: at and past its
            %     length a sequence carries its state forward unchanged, so its later outputs repeat its last state;
            %     None runs every sequence to the end (int|None, default null).
            %   reverse: Run the sequence from its last step to its first (each sequence from its own length with
            %     lengths); the output stays in time order (bool, default false).
            %   return_state: Also return the final state (state); False returns only the output sequence (bool, default
            %     false).
            %   Returns output: Every step's hidden state, a new (steps, batch, hidden) tensor in time order (also with
            %     reverse).
            %   Returns state: The final state, taken after the last step walked (each sequence's last valid step with
            %     lengths): [h_n] for gru and rnn, [h_n, c_n] for lstm, each (batch, hidden); both carry gradient, as
            %     torch's do.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('rnn', varargin{:});
        end

        function varargout = conv_block(obj, varargin)
            %CONV_BLOCK  The Python method conv_block (keywords: input, weight, bias, padding, pool_size). A convolution block in one operation: a 2-D convolution of x with `weight`, `bias` and `padding`, a ReLU, and a max pool of `pool_size` when given. Returns a new tensor.
            %   input: The images, an (N, C, H, W) tensor of this session (int, required).
            %   weight: The kernels, an (out_channels, C, k, k) tensor of this session: square, over every channel of x
            %     (no groups or dilation) (int, required).
            %   bias: The convolution's bias, out_channels values (int, required).
            %   padding: Zeros added on every side of the height and width before the convolution (stride 1), at least 0
            %     (int, default 0).
            %   pool_size: A p by p max pool with stride p after the ReLU; None leaves the pool out (int|None, default
            %     null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('conv_block', varargin{:});
        end

        function varargout = conv_linear(obj, varargin)
            %CONV_LINEAR  The Python method conv_linear (keywords: input, weight, bias). The flatten of a convolution output x followed by a linear layer, x.flatten(1) @ weight.T + bias, in one operation. Returns a new tensor.
            %   input: The input tensor, a tensor of this session, read as rows of the weight's inputs width (an (N, C,
            %     H, W) output flattens to (N, C * H * W)) (int, required).
            %   weight: The linear layer's weight, an (outputs, inputs) tensor of this session as torch.nn.Linear holds
            %     it (int, required).
            %   bias: The linear layer's bias, outputs values (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('conv_linear', varargin{:});
        end

        function varargout = lm_embedding(obj, varargin)
            %LM_EMBEDDING  The Python method lm_embedding (keywords: table, ids, padding_idx). The rows of the embedding `table` for the token `ids`; the row of `padding_idx` gets no gradient. Returns a new tensor.
            %   table: The embedding table, a (vocabulary, width) tensor of this session (int, required).
            %   ids: The token ids, an ids tensor of this session made with ids, each in [0, vocabulary) (int,
            %     required).
            %   padding_idx: A row of the table, at least 0, that is still picked but gets a zero gradient (the padding
            %     token); None: every row trains (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('lm_embedding', varargin{:});
        end

        function varargout = lm_rows(obj, varargin)
            %LM_ROWS  The Python method lm_rows (keywords: batch_size, eos_token_id). A generation state for `batch_size` sequences that tracks which sequences have produced `eos_token_id`, for `lm_pick` and `lm_alive`.
            %   batch_size: The number of sequences generated side by side, at least 1 (int, required).
            %   eos_token_id: The token id, or list of ids, that ends a sequence, each a non-negative int32; None: no
            %     sequence ends early (int|list|None, default null).
            %   Returns rows: The generation state, an int32 state tensor of this session that lm_pick updates in place
            %     and lm_alive reads.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('lm_rows', varargin{:});
        end

        function varargout = lm_pick(obj, varargin)
            %LM_PICK  The Python method lm_pick (keywords: logits, rows, pad_token_id, do_sample, temperature, top_k, top_p, seed). The next token of each sequence from its `logits`: the largest logit, or with `do_sample=True` a draw (from `seed`) after `temperature`, top-k and top-p filtering; finished sequences get `pad_token_id`, and `rows` records the end-of-sequence tokens. Returns an integer tensor.
            %   logits: The next-token scores, (batch_size, vocabulary) or (batch_size, tokens, vocabulary); the last
            %     position of each sequence is read (int, required).
            %   rows: The generation state lm_rows made; updated in place with the tokens picked (int, required).
            %   pad_token_id: The token a finished sequence gets (int, default 0).
            %   do_sample: Draw the token at random after temperature, top_k and top_p; False takes the largest logit
            %     and ignores those three (bool, default false).
            %   temperature: The divisor of the logits before sampling, positive and finite: below 1 sharpens the
            %     distribution, above 1 flattens it (float, default 1.0).
            %   top_k: Sample only among the k largest logits and those equal to the smallest of them, k in [0,
            %     vocabulary]; 0 keeps every token (int, default 0).
            %   top_p: Sample only among the most likely tokens whose probabilities add up to top_p (nucleus sampling),
            %     in (0, 1]; 1 keeps every token (float, default 1.0).
            %   seed: The seed of the sampling draws (with do_sample=True): each call draws afresh at the sequence
            %     position the generation state counts, and the same seed gives the same tokens on every device. Also
            %     takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ in a
            %     reproducible sequence (int|estimator, default 0).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('lm_pick', varargin{:});
        end

        function varargout = lm_alive(obj, varargin)
            %LM_ALIVE  The Python method lm_alive (keywords: ids, rows). Whether any sequence of the generation state `rows` is still unfinished after the tokens `ids`, a tensor that is 1 while generation should go on.
            %   ids: The tokens lm_pick returned, one per sequence (int, required).
            %   rows: The generation state lm_rows made and lm_pick updated (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('lm_alive', varargin{:});
        end

        function varargout = randperm(obj, varargin)
            %RANDPERM  The Python method randperm (keywords: n, seed, epoch). A random permutation of 0 .. n - 1 drawn from `seed` and `epoch`, the same on every device, as torch.randperm(n) draws one, as a new 1-D (n,) integer tensor without gradient, the Session's integer dtype int32 where torch's is int64: it indexes directly, so `s.index_select(x, 0, s.randperm(n))` shuffles the rows of x (and a slice of it a minibatch).
            %   n: The number of positions to permute, at least 1 (int, required).
            %   seed: The seed of the permutation; the same seed and epoch give the same order on every device. With no
            %     seed and no epoch each call takes the session's next draw: the orders differ from call to call and are
            %     the same on every run and every device. Pass a seed for a chosen order; an epoch alone uses seed 0.
            %     Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ
            %     in a reproducible sequence (int|None|estimator, default null).
            %   epoch: The epoch counter, at least 0: another epoch gives another order with the same seed; None with a
            %     seed is 0 (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('randperm', varargin{:});
        end

        function varargout = embedding(obj, varargin)
            %EMBEDDING  The Python method embedding (keywords: input_tensor, weight, padding_idx, max_norm, norm_type, scale_grad_by_freq, sparse). The rows of the embedding table `weight` for the integer ids `input` (a host array or an integer tensor), as torch.nn.functional.embedding(input, weight, padding_idx, max_norm, norm_type, scale_grad_by_freq, sparse); the row of `padding_idx` gets no gradient. The ids are read flat and each must lie in [0, rows of weight); an id outside raises. Returns a new tensor of input's shape plus the table's row length, as torch's (a 1-D input of n ids gives (n, width), a (b, t) input (b, t, width)). With max_norm the picked rows of `weight` whose norm is larger are rescaled in place first, outside the gradient.
            %   input: The row numbers to pick from weight, as an integer host array of any shape, each in [0, rows of
            %     weight); give this or input_tensor.
            %   input_tensor: The ids as an ids() tensor of this session, instead of an id array (int|None, default
            %     null).
            %   weight: The embedding table, a (rows, width) tensor of this session (int, required).
            %   padding_idx: A row of the table, at least 0, that is still picked but gets a zero gradient (the padding
            %     token); None: every row trains (int|None, default null).
            %   max_norm: A positive number: every picked row of `weight` whose norm (see norm_type) is larger is
            %     rescaled in the table itself to max_norm / (norm + 1e-7) of itself before the lookup, as torch does.
            %     None leaves the table as it is (float|None, default null).
            %   norm_type: The p of the p-norm that max_norm compares: 2 (the default), 1, inf, -inf, 0 or any other
            %     number. Read only with max_norm (float, default 2.0).
            %   scale_grad_by_freq: True divides the gradient of each row by how often its id occurs in `input`
            %     (padding_idx positions are not counted) (bool, default false).
            %   sparse: True holds the optimizers to torch's rule for a sparse gradient: `step`, and `fit`, `distribute`
            %     and `partition` of a program captured with it, update the table with 'sgd' or 'adagrad' (the rows no
            %     id picked do not move without momentum) and raise for every other optimizer, and for either of these
            %     with weight_decay. The gradient is stored dense, with the same values (bool, default false).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('embedding', varargin{:});
        end

        function varargout = mse_loss(obj, varargin)
            %MSE_LOSS  The Python method mse_loss (keywords: input, target, reduction, weight). The squared error (input - target)^2, as torch.nn.functional.mse_loss, optionally weighted by `weight` (one value per element of input, or one per row of its (rows, last axis) view), reduced by `reduction` ('mean', 'sum' or 'none'). Returns a new (1, 1) tensor, or with reduction='none' the weighted losses in input's shape.
            %   input: The predictions, a tensor of this session (int, required).
            %   target: The targets, a tensor of this session with the predictions' shape (int, required).
            %   reduction: How the losses are combined: 'mean' (the default) or 'sum' give a one-element result; 'none'
            %     gives the losses themselves, one per element of the input (cross_entropy and nll_loss: one per
            %     position) (str, default "mean").
            %   weight: One value per element of prediction, or one per row of its (rows, last axis) view, a tensor of
            %     this session: each loss is multiplied by its weight, and 'mean' divides the weighted sum by the
            %     weights' sum. None weighs every element 1 (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('mse_loss', varargin{:});
        end

        function varargout = l1_loss(obj, varargin)
            %L1_LOSS  The Python method l1_loss (keywords: input, target, reduction, weight). The absolute error |input - target|, as torch.nn.functional.l1_loss, optionally weighted by `weight` (one value per element of input, or one per row of its (rows, last axis) view), reduced by `reduction` ('mean', 'sum' or 'none'). Returns a new (1, 1) tensor, or with reduction='none' the weighted losses in input's shape.
            %   input: The predictions, a tensor of this session (int, required).
            %   target: The targets, a tensor of this session with the predictions' shape (int, required).
            %   reduction: How the losses are combined: 'mean' (the default) or 'sum' give a one-element result; 'none'
            %     gives the losses themselves, one per element of the input (cross_entropy and nll_loss: one per
            %     position) (str, default "mean").
            %   weight: One value per element of prediction, or one per row of its (rows, last axis) view, a tensor of
            %     this session: each loss is multiplied by its weight, and 'mean' divides the weighted sum by the
            %     weights' sum. None weighs every element 1 (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('l1_loss', varargin{:});
        end

        function varargout = huber_loss(obj, varargin)
            %HUBER_LOSS  The Python method huber_loss (keywords: input, target, reduction, delta, weight). The Huber loss with threshold `delta`, as torch.nn.functional.huber_loss(input, target, reduction, delta, weight): squared below delta, linear above, optionally weighted by `weight`, reduced by `reduction` ('mean', 'sum' or 'none'). Returns a new (1, 1) tensor, or with reduction='none' the weighted losses in input's shape.
            %   input: The predictions, a tensor of this session (int, required).
            %   target: The targets, a tensor of this session with input's shape (int, required).
            %   reduction: How the losses are combined: 'mean' (the default) or 'sum' give a one-element result; 'none'
            %     gives the losses themselves, one per element of the input (str, default "mean").
            %   delta: The threshold, positive: an error below delta in size costs 0.5 * error^2, above it delta *
            %     (|error| - 0.5 * delta) (float, default 1.0).
            %   weight: One value per element of input, or one per row of its (rows, last axis) view, a tensor of this
            %     session: each loss is multiplied by its weight, and 'mean' divides the weighted sum by the weights'
            %     sum. None weighs every element 1 (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('huber_loss', varargin{:});
        end

        function varargout = cross_entropy(obj, varargin)
            %CROSS_ENTROPY  The Python method cross_entropy (keywords: input, target, weight, size_average, ignore_index, reduce, reduction, label_smoothing, probabilities, position_weight). The softmax cross-entropy of `input` (rows of class scores) against the classes `target`, or against class probabilities with `probabilities=True`, reduced by `reduction`, as torch.nn.functional.cross_entropy, with its per-class `weight`, `ignore_index` (-100 by default) and `label_smoothing`: an ignored target adds no loss and no gradient and is left out of the mean, which divides by the kept targets' weights; with every target ignored the mean is NaN, as torch. Mojolearn's keyword-only `position_weight` (one value per position) makes the mean sum(position_weight * loss) / sum(position_weight * weight of the target). Returns a new (1, 1) tensor, or with reduction='none' one loss per position in the shape of the input's leading axes.
            %   input: The class scores, a (..., classes) tensor of this session: one row of scores per position of the
            %     leading axes (int, required).
            %   target: The class of each position, one per row of input ((rows, 1) or (rows,) for (rows, classes)
            %     scores): a float class index or Session.ids; with probabilities=True, a target distribution with the
            %     input's shape instead. A class that is not in [0, classes) and not ignore_index is never used; the
            %     session's next read of a value (numpy, item, grad) raises, naming its value and position (int,
            %     required).
            %   weight: One weight per class (C values), a tensor of this session, torch's weight: each position's loss
            %     is scaled by its target's weight, and 'mean' divides by the kept positions' weights (with
            %     probabilities, by the positions). None weighs every class 1 (int|None, default null).
            %   size_average: PyTorch's deprecated word for reduction: False is 'sum', True 'mean' (None is True when
            %     reduce is given). Give reduction or this, not both (bool|None, default null).
            %   ignore_index: A class whose positions add nothing (loss 0, out of the mean's denominator), torch's -100
            %     by default; every position ignored gives a 'mean' of NaN, as torch. Any other class outside [0,
            %     classes) raises at the session's next read of a value, naming it. It applies to class targets only, as
            %     torch's (not with probabilities=True). None: every class must be in [0, classes), the fused route of a
            %     call without weight or label_smoothing (int|None, default -100).
            %   reduce: PyTorch's deprecated word for reduction: False is 'none', True what size_average says. Give
            %     reduction or this, not both (bool|None, default null).
            %   reduction: How the losses are combined: 'mean' (the default) or 'sum' give a one-element result; 'none'
            %     gives the losses themselves, one per position (str, default "mean").
            %   label_smoothing: Torch's label smoothing in [0, 1]: the target becomes (1 - label_smoothing) times the
            %     class (or the given probabilities) plus label_smoothing / classes on every class (float, default 0.0).
            %   probabilities: Read target as class probabilities (soft labels) of the input's shape: each position's
            %     loss is -sum(target * log_softmax(input)) over the classes (torch reads a floating target of the
            %     input's shape so) (bool, default false).
            %   position_weight: Mojolearn's per-position weight (the input's leading axes), a tensor of this session:
            %     each position's loss is multiplied by its weight, and 'mean' divides the weighted sum by the sum over
            %     the kept positions of position_weight times the class weight. None weighs every position 1 (int|None,
            %     default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('cross_entropy', varargin{:});
        end

        function varargout = accuracy(obj, varargin)
            %ACCURACY  The Python method accuracy (keywords: y_true, prediction). The fraction of rows whose `prediction` equals `y_true`, a float.
            %   y_true: The true class codes, an (n, 1) tensor of this session (int, required).
            %   prediction: The predicted class codes (n, 1), or class scores (n, classes) of which the first highest in
            %     each row is the prediction (int, required).
            %   Returns value: The fraction of rows predicted correctly, in [0, 1].
            [varargout{1:max(nargout, 1)}] = obj.apply_method('accuracy', varargin{:});
        end

        function varargout = log_loss(obj, varargin)
            %LOG_LOSS  The Python method log_loss (keywords: y_true, probability). The mean negative log-likelihood of the labels `y_true` under the predicted `probability`, a float, as sklearn.metrics.log_loss.
            %   y_true: The true class codes, an (n, 1) tensor of this session (int, required).
            %   probability: The predicted probabilities, (n, classes), or (n, 1) holding the positive class's
            %     probability for two classes (int, required).
            %   Returns value: The mean negative log-likelihood, a float.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('log_loss', varargin{:});
        end

        function varargout = roc_auc(obj, varargin)
            %ROC_AUC  The Python method roc_auc (keywords: y_true, scores). The area under the ROC curve of the binary labels `y_true` ranked by `scores`, a float, as sklearn.metrics.roc_auc_score.
            %   y_true: The binary labels, an (n, 1) tensor of this session with 1 for the positive class (int,
            %     required).
            %   scores: The scores that rank the rows, (n, 1); higher means more likely positive (int, required).
            %   Returns value: The area under the ROC curve, in [0, 1].
            [varargout{1:max(nargout, 1)}] = obj.apply_method('roc_auc', varargin{:});
        end

        function varargout = backward(obj, varargin)
            %BACKWARD  The Python method backward (keywords: loss, create_graph). Backpropagate from the scalar tensor `loss`: the gradient of every tensor that requires one is computed and ADDED to its stored gradient, as torch's backward accumulates into .grad; `zero_grad` clears the stored gradients, so a training loop calls it before each backward as with torch. `reset` also clears them: it drops the graph and each uploaded tensor starts the next graph with no gradient (torch's tensors keep .grad until zero_grad). With `create_graph=True` the backward itself is recorded so it can be differentiated again; its gradients replace the stored ones (the session's form of torch.autograd.grad).
            %   loss: The scalar to differentiate, a (1, 1) tensor of this recording session (int, required).
            %   create_graph: Record the backward itself, so the gradients (from grad_tensor) can be differentiated
            %     again; they replace the stored gradients (torch's create_graph=True adds them to .grad: call zero_grad
            %     first to have the same values) (bool, default false).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('backward', varargin{:});
        end

        function varargout = grad(obj, varargin)
            %GRAD  The Python method grad (keywords: h). The stored gradient of tensor `h` after a backward, as a host array of h's shape. Where the slope of the function is infinite, the gradient is infinite.
            %   h: The input tensor, a tensor of this session (int, required).
            %   Returns array: The gradient as an array of h's shape: float32, or float64 for a tensor of float64
            %     numbers.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('grad', varargin{:});
        end

        function varargout = grad_tensor(obj, varargin)
            %GRAD_TENSOR  The Python method grad_tensor (keywords: h). The stored gradient of tensor `h` as a new tensor of the session, kept on the device. After `backward(create_graph=True)` it is part of the graph and can be differentiated again. After any other backward it is a constant copy: a later backward that adds to the stored gradient, or `zero_grad`, does not change it (PyTorch's `x.grad` does change).
            %   h: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('grad_tensor', varargin{:});
        end

        function varargout = vjp(obj, varargin)
            %VJP  The Python method vjp (keywords: output, inputs, v, create_graph). The vector-Jacobian product: the gradient of sum(output * v) with respect to each tensor of `inputs`, returned as new tensors in that order; stored gradients are not touched. With `create_graph=True` the result can be differentiated again.
            %   output: The tensor to differentiate, a tensor of this recording session (int, required).
            %   inputs: The tensors to differentiate with respect to, one or a list (list, required).
            %   v: The seed, a tensor with output's shape (int, required).
            %   create_graph: Record the product, so the gradients can be differentiated again (bool, default false).
            %   Returns gradients: One new tensor per input, in the order of inputs, each of its input's shape.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('vjp', varargin{:});
        end

        function varargout = jvp(obj, varargin)
            %JVP  The Python method jvp (keywords: output, inputs, u). The Jacobian-vector product: the directional derivative of `output` when `inputs` move along the tangents `u`, a new tensor of output's shape. Stored gradients are not touched.
            %   output: The tensor to differentiate, a tensor of this recording session (int, required).
            %   inputs: The tensors that move, one or a list (list, required).
            %   u: The tangent of each input, one per input in the same order, each of its input's shape (list,
            %     required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('jvp', varargin{:});
        end

        function varargout = hvp(obj, varargin)
            %HVP  The Python method hvp (keywords: loss, params, v). The Hessian-vector product of the scalar `loss` with respect to `params` along the vectors `v`, one new tensor per parameter. Stored gradients are not touched. The loss may call functions of the library whose derivative can itself be differentiated (catalog.describe's facet twice_differentiable): `x = s.linalg.solve(A, b); s.hvp((x * x).sum(), [A], [V])`.
            %   loss: The scalar, a tensor of one element of this recording session, whatever its axes: what sum or mean
            %     of everything answers (int, required).
            %   params: The parameters the Hessian is taken over together, one or a list (list, required).
            %   v: The vector, one tensor per parameter in the same order, each of its parameter's shape (list,
            %     required).
            %   Returns products: One new tensor per parameter, of its shape: that parameter's block of H v, H the
            %     Hessian of loss over all of params.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('hvp', varargin{:});
        end

        function varargout = capture(obj, varargin)
            %CAPTURE  The Python method capture (keywords: inputs, outputs). Capture the recorded operations between the tensors `inputs` and `outputs` as a Program that can be run again on new inputs with `run`, saved and loaded. This is how a function of yours is written for a solver, a fit or an integrator: in Session(record=False) make each argument as a tensor of its shape (`s.full([2], 1.0)`; the values do not matter), compute the answer, capture the arguments and the answer, save the program to a path and give optimize.UserObjective(path) where the function is asked for. An input the answer does not use, the time of an equation without one, is captured like any other.
            %   inputs: The tensors that become the program's inputs, in order: each run replaces their values with new
            %     arrays (list, required).
            %   outputs: The tensors computed from the inputs that the program returns, in order (list, required).
            %   Returns program: The captured Program, tied to this session; other tensors the outputs depend on become
            %     its parameters.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('capture', varargin{:});
        end

        function varargout = run(obj, varargin)
            %RUN  The Python method run (keywords: program, dynamic_shapes, optimize). Run the captured `program` on the host arrays `arrays`, one per program input in order, and return its outputs; `dynamic_shapes=True` accepts inputs whose sizes differ from the captured ones and `optimize=True` runs the program's optimized form.
            %   arrays: The program's inputs as host arrays, one per program input, in order.
            %   program: The Program to run, captured by this session (a Program of another session raises) (estimator,
            %     required).
            %   dynamic_shapes: Accept inputs whose dimensions differ from the captured ones (same ranks) and work out
            %     every shape from them; False requires the captured shapes (bool, default false).
            %   optimize: Run the program's optimization passes before it runs (bool, default false).
            %   Returns outputs: The program's outputs as float32 arrays, one per program output, in order, each in its
            %     own shape.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('run', varargin{:});
        end

        function varargout = scan(obj, varargin)
            %SCAN  The Python method scan (keywords: cell, xs, init_state, params, reverse, lengths, counter, checkpoint_every). Run the captured program `cell` along the leading axis of `xs`, carrying the state from `init_state` with the parameters `params` (in reverse with `reverse=True`, each sequence stopped at its length with `lengths`). Returns the stacked per-step outputs and the final state; with `checkpoint_every` only every that many states are kept and the rest recomputed in the backward.
            %   cell: One step of the recurrence: a Program captured with inputs [state_1, ..., state_k, x_t] and
            %     outputs [next_state_1, ..., next_state_k, y_t], each output computed by the cell (not an input or
            %     parameter returned unchanged) (estimator, required).
            %   xs: The sequence, a tensor whose leading axis is time: step t reads xs[t] (int, required).
            %   init_state: The initial state: one tensor, or a list of k tensors in the cell's state order (int|list,
            %     required).
            %   params: Tensors of this session to use for the cell's parameters, in the cell's parameter order; None
            %     uses the cell's own parameters, which must then belong to this session (list|None, default null).
            %   reverse: Run from the last step to the first (bool, default false).
            %   lengths: A float tensor of one length per sequence: each sequence's state stops changing after its
            %     length; it takes no gradient. None runs every step (int|None, default null).
            %   counter: The draw counter for random operations inside the cell (dropout): another counter gives fresh
            %     draws and the same counter repeats them. None takes the session's next draw: other masks at every
            %     call, the same on every run and every device (int|None, default null).
            %   checkpoint_every: In a recording session, keep the state only every this many steps (a positive int) and
            %     recompute the steps between during backward; None keeps every state (int|None, default null).
            %   Returns ys: Every step's output y_t, stacked along a new leading time axis, in time order.
            %   Returns final_state: The state after the last step: one tensor when init_state was one tensor, else a
            %     list in the cell's state order.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('scan', varargin{:});
        end

        function varargout = checkpoint(obj, varargin)
            %CHECKPOINT  The Python method checkpoint (keywords: segment, inputs, params, counter, recompute). Run the captured program `segment` on `inputs` and `params` without keeping its intermediate values; with `recompute=True` they are computed again during the backward. Returns the segment's outputs.
            %   segment: The segment to run, a captured Program (estimator, required).
            %   inputs: The segment's inputs, tensors of this session in the segment's input order (list, required).
            %   params: Tensors of this session to use for the segment's parameters, in its parameter order; None uses
            %     the segment's own parameters (list|None, default null).
            %   counter: The draw counter for random operations inside the segment (dropout): another counter gives
            %     fresh draws and the same counter repeats them. None takes the session's next draw: other masks at
            %     every call, the same on every run and every device (int|None, default null).
            %   recompute: Recompute the segment's intermediate values during backward instead of keeping them
            %     (activation checkpointing); False keeps them (bool, default true).
            %   Returns outputs: The segment's outputs, new tensors of this session in its output order.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('checkpoint', varargin{:});
        end

        function varargout = load_control(obj, varargin)
            %LOAD_CONTROL  The Python method load_control (keywords: path). Load a saved control-flow program from `path`: its body, condition and otherwise programs, its kind, the most iterations, and the optimizer and seed saved with it.
            %   path: The file to read, as the matching save wrote it (str, required).
            %   Returns body: The program that was saved (the loop's body, or the if's selected branch), a new Program
            %     of this session.
            %   Returns condition: The condition program, a new Program of this session.
            %   Returns otherwise: The other branch of an 'if', a new Program of this session; absent (None) for a
            %     'while'.
            %   Returns kind: 'while' for a while loop, 'if' for a choice between two branches.
            %   Returns max_iterations: The loop's iteration limit; absent (None) for an 'if'.
            %   Returns optimizer: A new optimizer of this session restored from the file; absent (None) when none was
            %     saved.
            %   Returns seed: The seed saved with the program (its 64 bits).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('load_control', varargin{:});
        end

        function varargout = load_training(obj, varargin)
            %LOAD_TRAINING  The Python method load_training (keywords: path, source). Load a training checkpoint that `Program.save_training` or `Program.fit(checkpoint_every=...)` wrote to `path`: the program, its optimizer and its parameters, ready to continue training at the next batch. With the BatchSource `source` (sealed, over the same data with the same settings) the source is moved to the saved position too.
            %   path: The file to read, as the matching save wrote it (str, required).
            %   source: The BatchSource the checkpointed fit trained from, sealed and opened with the same settings; it
            %     is moved to the last batch trained. None for a fit on arrays (estimator|None, default null).
            %   Returns program: The saved Program, a new Program of this session; its next fit continues at the saved
            %     position.
            %   Returns optimizer: The restored optimizer, a new optimizer of this session with its groups, schedule and
            %     state.
            %   Returns parameters: The program's parameters, new tensors of this session in the program's parameter
            %     order.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('load_training', varargin{:});
        end

        function varargout = load_program(obj, varargin)
            %LOAD_PROGRAM  The Python method load_program (keywords: path). Load a Program saved with `Program.save` from `path` into this session, which must be an inference session (Session(record=False)); a recording session raises. The estimators the file carries are made once, on this session's device, and are freed with the program or its session; one that the program fits goes on from run to run, starting as it was saved. A file that carries estimators written by another Mojolearn release is refused before anything is made.
            %   path: The file to read, as the matching save wrote it (str, required).
            %   Returns program: The loaded Program, a new Program of this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('load_program', varargin{:});
        end

        function varargout = load_partitioned(obj, varargin)
            %LOAD_PARTITIONED  The Python method load_partitioned (keywords: path, devices). Restore a complete partitioned program onto physical devices.
            %   path: The file to read, as the matching save wrote it (str, required).
            %   devices: The physical device IDs the workers run on: at least one, nonnegative and distinct, and no more
            %     than the logical shards or stages. The results depend on the logical layout only, so another device
            %     list gives the same results (list, default [0]).
            %   Returns program: The PartitionedProgram, its stages running on devices.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('load_partitioned', varargin{:});
        end

        function varargout = load_distributed(obj, varargin)
            %LOAD_DISTRIBUTED  The Python method load_distributed (keywords: path, devices). Restore a complete distributed program onto the given devices.
            %   path: The file to read, as the matching save wrote it (str, required).
            %   devices: The physical device IDs the workers run on: at least one, nonnegative and distinct, and no more
            %     than the logical shards or stages. The results depend on the logical layout only, so another device
            %     list gives the same results (list, default [0]).
            %   Returns program: The DistributedProgram, its workers running on devices.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('load_distributed', varargin{:});
        end

        function varargout = save_state(obj, varargin)
            %SAVE_STATE  The Python method save_state (keywords: path, params, optimizer, seed, epoch, step). Save the parameter tensors `params`, the state of `optimizer` and the `seed`, `epoch` and `step` counters to `path`, so that `load_state` continues training with the same bits. The session's place in its unseeded random draws is saved too.
            %   path: The file to write (str, required).
            %   params: The parameter tensors to save, one or a list of at least one, in the order load_state returns
            %     them (list, required).
            %   optimizer: An optimizer of this session whose state for params is saved word for word; None saves no
            %     optimizer state (int|None, default null).
            %   seed: Your training loop's seed, an integer in [0, 2**64), saved for load_state to return. Also takes a
            %     `RandomStream`: each call draws its next seed from the stream, so repeated calls differ in a
            %     reproducible sequence (int|estimator, default 0).
            %   epoch: Your training loop's epoch counter, at least 0, saved for load_state to return (int, default 0).
            %   step: Your training loop's step counter, at least 0, saved for load_state to return (int, default 0).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('save_state', varargin{:});
        end

        function varargout = load_state(obj, varargin)
            %LOAD_STATE  The Python method load_state (keywords: path, optimizer, requires_grad). Load a state saved with `save_state` from `path`: new parameter tensors (trainable with `requires_grad=True`), the optimizer's state restored into `optimizer`, and the seed, epoch and step. The session's random draws without a seed go on from where the saved session's stood, so a resumed loop meets the dropout masks the interrupted one would have.
            %   path: The file to read, as the matching save wrote it (str, required).
            %   optimizer: An optimizer of this session, made with the same settings as the saved one, into which the
            %     saved state is written; None restores no optimizer state (int|None, default null).
            %   requires_grad: Make the loaded parameters trainable (in a recording session) (bool, default true).
            %   Returns params: The saved parameters as new tensors of this session, in the order they were saved.
            %   Returns seed: The saved seed (its 64 bits).
            %   Returns epoch: The saved epoch counter.
            %   Returns step: The saved step counter.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('load_state', varargin{:});
        end

        function varargout = load_weights(obj, varargin)
            %LOAD_WEIGHTS  The Python method load_weights (keywords: path, names, source). Fill existing tensors of the session in place from the named tensors of a safetensors checkpoint at `path`, or of a mapping of names to tensors with `source='torch'`: each (handle, name) pair of `names` writes the source tensor `name` into tensor `handle`. Every pair is checked before any tensor is written. Returns the handles in the order of `names`.
            %   path: A .safetensors file or a checkpoint directory (model.safetensors, or model.safetensors.index.json
            %     and its shards); or, with source='torch', a mapping of names to tensors (a torch state_dict), which
            %     through C is None with the tensors as the named arrays (str|None, required).
            %   names: One (handle, name) pair per tensor to fill: handle a tensor of this session made with tensor,
            %     name the source tensor, of the same shape (size-1 axes aside); a third item 'transpose' writes a 2-D
            %     (a, b) source into a (b, a) tensor (torch.nn.Linear's weight into a linear weight) (list, required).
            %   source: The source's format: 'safetensors' (a path only) or 'torch' (a mapping only); None takes
            %     'safetensors' for a path and 'torch' for a mapping (str|None, default null).
            %   Returns handles: The filled tensors' handles, in the order of names.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('load_weights', varargin{:});
        end

        function varargout = zero_grad(obj, varargin)
            %ZERO_GRAD  The Python method zero_grad (keywords: set_to_none). Clear every stored gradient of the session, as torch's zero_grad: the next backward starts each from zero.
            %   set_to_none: True (torch's default): forget the gradients, so reading one (grad, grad_tensor) raises
            %     until the next backward reaches it, where torch's .grad reads None. False: set them to zeros, so grad
            %     reads zeros, as torch's .grad does after zero_grad(set_to_none=False) (bool, default true).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('zero_grad', varargin{:});
        end

        function varargout = optimizer(obj, varargin)
            %OPTIMIZER  The Python method optimizer (keywords: kind, lr, momentum, nesterov, beta1, beta2, eps, weight_decay, schedule, step_size, gamma, alpha, centered, lr_decay, initial_accumulator_value, clip_grad_norm, clip_grad_value). Create an optimizer of the session (`kind` 'adam' by default; SGD with momentum, AdamW, RMSprop, Adagrad and the others by name) with its learning rate, its own options and a learning-rate schedule. Returns the optimizer, for `step`.
            %   kind: The optimizer: 'sgd', 'adam', 'adamw', 'rmsprop', 'adagrad', 'lion', 'adamax' or 'nadam', as
            %     torch.optim names them; any other name raises (str, default "adam").
            %   lr: The learning rate before any schedule, positive (float, default 0.001).
            %   momentum: The momentum factor of 'sgd' and 'rmsprop', in [0, 1); 0 turns momentum off (float, default
            %     0.0).
            %   nesterov: Use Nesterov momentum: 'sgd' with a positive momentum only, any other setting raises (bool,
            %     default false).
            %   beta1: The first decay rate of the Adam family and Lion (the first-moment average), in [0, 1) (float,
            %     default 0.9).
            %   beta2: The second decay rate of the Adam family and Lion (the second-moment average; Adamax's infinity
            %     norm), in [0, 1) (float, default 0.999).
            %   eps: The small number added to the update's denominator for numerical stability (the Adam family,
            %     'rmsprop' and 'adagrad'), positive (float, default 1e-08).
            %   weight_decay: The weight decay, at least 0, applied as the matching torch.optim optimizer applies it
            %     (decoupled for 'adamw' and 'lion', an L2 term on the gradient for the others); 0 turns it off (float,
            %     default 0.0).
            %   schedule: The learning-rate schedule over epochs (each scheduler_step is one epoch): 'constant', 'step'
            %     (the rate times gamma every step_size epochs) or 'exponential' (times gamma every epoch); any other
            %     name raises (str, default "constant").
            %   step_size: The epochs between decays of the 'step' schedule, at least 1 (int, default 1).
            %   gamma: The decay factor of the 'step' and 'exponential' schedules, positive (float, default 0.1).
            %   alpha: The smoothing constant of RMSprop's squared-gradient average, in [0, 1) (float, default 0.99).
            %   centered: 'rmsprop' divides by the centered second moment (an estimate of the gradient's variance)
            %     instead of the plain one; True with any other kind raises (bool, default false).
            %   lr_decay: Adagrad's learning-rate decay, at least 0: step t uses lr / (1 + (t - 1) * lr_decay) (float,
            %     default 0.0).
            %   initial_accumulator_value: The starting value of Adagrad's sum of squared gradients, at least 0 (float,
            %     default 0.0).
            %   clip_grad_norm: A positive bound on the L2 norm of all the step's gradients together: larger gradients
            %     are scaled down to it before the update, as torch.nn.utils.clip_grad_norm_; None does not clip
            %     (float|None, default null).
            %   clip_grad_value: A positive bound on each gradient element: elements are clipped to [-bound, bound]
            %     before the update, as torch.nn.utils.clip_grad_value_; None does not clip (float|None, default null).
            %   Returns optimizer: The new optimizer's handle, for step, scheduler_step and the other optimizer methods.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('optimizer', varargin{:});
        end

        function varargout = step(obj, varargin)
            %STEP  The Python method step (keywords: optimizer, params). One step of `optimizer` on the parameter tensors `params` from their stored gradients, updating them in place.
            %   optimizer: The optimizer, as `Session.optimizer` returned it (int, required).
            %   params: The tensors to update, one or a list, each made with requires_grad=True; each keeps its own
            %     optimizer state (list, required).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('step', varargin{:});
        end

        function varargout = scheduler_step(obj, varargin)
            %SCHEDULER_STEP  The Python method scheduler_step (keywords: optimizer). Advance the learning-rate schedule of `optimizer` by one step.
            %   optimizer: The optimizer, as `Session.optimizer` returned it (int, required).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('scheduler_step', varargin{:});
        end

        function varargout = learning_rate(obj, varargin)
            %LEARNING_RATE  The Python method learning_rate (keywords: optimizer). The learning rate `optimizer` uses at its next step, a float.
            %   optimizer: The optimizer, as `Session.optimizer` returned it (int, required).
            %   Returns value: The learning rate of the optimizer's next step, after its schedule, as a float.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('learning_rate', varargin{:});
        end

        function varargout = optimizer_state(obj, varargin)
            %OPTIMIZER_STATE  The Python method optimizer_state (keywords: optimizer, param). The state `optimizer` keeps for the parameter tensor `param`, as a dict: its step count, its moment powers, and its buffers (for example the moment estimates) as tensor handles of this session that stay on the device.
            %   optimizer: The optimizer, as `Session.optimizer` returned it (int, required).
            %   param: The parameter tensor whose state is read, one the optimizer has stepped (int, required).
            %   Returns state: The state as a dict (JSON text in C): 'step', the number of updates applied, and the
            %     optimizer's buffers as tensor handles of this session ('momentum_buffer' for SGD; 'square_avg' or
            %     'sum', 'momentum_buffer' and 'grad_avg' for RMSprop and Adagrad; 'exp_avg' and 'exp_avg_sq' or
            %     'exp_inf' with 'beta1_power' and 'beta2_power' (and NAdam's 'mu_product') for the Adam family and
            %     Lion).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('optimizer_state', varargin{:});
        end

        function varargout = load_optimizer_state(obj, varargin)
            %LOAD_OPTIMIZER_STATE  The Python method load_optimizer_state (keywords: optimizer, param, state). Replace the state `optimizer` keeps for `param` with `state`, as `optimizer_state` returned it.
            %   optimizer: The optimizer, as `Session.optimizer` returned it (int, required).
            %   param: The parameter tensor whose state is replaced (int, required).
            %   state: The state with the keys optimizer_state returns: 'step' (an integer, at least 0), the powers as
            %     numbers and each buffer a tensor handle of this session with param's shape; a missing key raises
            %     (dict, required).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('load_optimizer_state', varargin{:});
        end

        function varargout = attention(obj, varargin)
            %ATTENTION  The Python method attention (keywords: query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa). Scaled dot-product attention softmax(query @ key^T * scale + attn_mask) @ value, as torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask, dropout_p, is_causal, scale, enable_gqa): an optional `attn_mask`, a causal mask with `is_causal=True`, and `scale` defaulting to 1 / sqrt(head size). Returns a new tensor. Unlike torch, a query whose every key is masked gives a row of zeros, not NaN. As in torch, dropout_p drops attention weights at every call that gives it, whatever the mode; the draw is the session's next, so a new session repeats it.
            %   query: The queries, a float tensor (batch, heads, Lq, d), or (batch, Lq, d) for one head (int,
            %     required).
            %   key: The keys, (batch, kv_heads, Lk, d) with query's rank; kv_heads equals the query heads unless
            %     enable_gqa=True (int, required).
            %   value: The values, (batch, kv_heads, Lk, dv) with key's heads and length (int, required).
            %   attn_mask: An optional mask that broadcasts to the (batch, heads, Lq, Lk) scores: an ids tensor is a
            %     boolean mask (nonzero attends, PyTorch's boolean mask), a float tensor is added to the scaled scores;
            %     None masks nothing. A query whose every key is left out gives a row of zeros, not NaN (int|None,
            %     default null).
            %   dropout_p: The probability, in [0, 1), that an attention weight is set to zero; the weights kept are
            %     divided by 1 - dropout_p. 0.0 drops none. Session.multihead_attention takes dropout_p with a seed
            %     (float, default 0.0).
            %   is_causal: Let each query attend only to keys at or before its position; with attn_mask both apply (a
            %     key is attended when both let it) (bool, default false).
            %   scale: The finite factor applied to query @ key^T; None uses 1 / sqrt(d) (float|None, default null).
            %   enable_gqa: Grouped-query attention: with True the query heads may be a multiple of the key/value heads,
            %     each group of query heads reading one key/value head; with False, as torch, they must be equal (bool,
            %     default false).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('attention', varargin{:});
        end

        function varargout = param_group_optimizer(obj, varargin)
            %PARAM_GROUP_OPTIMIZER  The Python method param_group_optimizer (keywords: param_groups, kind, lr, momentum, nesterov, beta1, beta2, eps, weight_decay, schedule, step_size, gamma, alpha, centered, lr_decay, initial_accumulator_value, clip_grad_norm, clip_grad_value). Create an optimizer over several parameter groups, each with its own options overriding the ones given here, as torch's param_groups. Returns the optimizer.
            %   param_groups: The groups, a list of dicts as torch.optim takes them: each holds 'params' (a tensor or a
            %     list of tensors) and any of 'lr', 'weight_decay', 'momentum', 'nesterov', 'dampening', 'betas',
            %     'beta1', 'beta2', 'eps', 'alpha', 'centered', 'lr_decay' and 'initial_accumulator_value', overriding
            %     the options given here for that group (estimator_list, required).
            %   kind: The optimizer: 'sgd', 'adam', 'adamw', 'rmsprop', 'adagrad', 'lion', 'adamax' or 'nadam', as
            %     torch.optim names them; any other name raises (str, default "adam").
            %   lr: The learning rate before any schedule, positive (float, default 0.001).
            %   momentum: The momentum factor of 'sgd' and 'rmsprop', in [0, 1); 0 turns momentum off (float, default
            %     0.0).
            %   nesterov: Use Nesterov momentum: 'sgd' with a positive momentum only, any other setting raises (bool,
            %     default false).
            %   beta1: The first decay rate of the Adam family and Lion (the first-moment average), in [0, 1) (float,
            %     default 0.9).
            %   beta2: The second decay rate of the Adam family and Lion (the second-moment average; Adamax's infinity
            %     norm), in [0, 1) (float, default 0.999).
            %   eps: The small number added to the update's denominator for numerical stability (the Adam family,
            %     'rmsprop' and 'adagrad'), positive (float, default 1e-08).
            %   weight_decay: The weight decay, at least 0, applied as the matching torch.optim optimizer applies it
            %     (decoupled for 'adamw' and 'lion', an L2 term on the gradient for the others); 0 turns it off (float,
            %     default 0.0).
            %   schedule: The learning-rate schedule over epochs (each scheduler_step is one epoch): 'constant', 'step'
            %     (the rate times gamma every step_size epochs) or 'exponential' (times gamma every epoch); any other
            %     name raises (str, default "constant").
            %   step_size: The epochs between decays of the 'step' schedule, at least 1 (int, default 1).
            %   gamma: The decay factor of the 'step' and 'exponential' schedules, positive (float, default 0.1).
            %   alpha: The smoothing constant of RMSprop's squared-gradient average, in [0, 1) (float, default 0.99).
            %   centered: 'rmsprop' divides by the centered second moment (an estimate of the gradient's variance)
            %     instead of the plain one; True with any other kind raises (bool, default false).
            %   lr_decay: Adagrad's learning-rate decay, at least 0: step t uses lr / (1 + (t - 1) * lr_decay) (float,
            %     default 0.0).
            %   initial_accumulator_value: The starting value of Adagrad's sum of squared gradients, at least 0 (float,
            %     default 0.0).
            %   clip_grad_norm: A positive bound on the L2 norm of all the step's gradients together: larger gradients
            %     are scaled down to it before the update, as torch.nn.utils.clip_grad_norm_; None does not clip
            %     (float|None, default null).
            %   clip_grad_value: A positive bound on each gradient element: elements are clipped to [-bound, bound]
            %     before the update, as torch.nn.utils.clip_grad_value_; None does not clip (float|None, default null).
            %   Returns optimizer: The new optimizer's handle, for step, scheduler_step and the other optimizer methods.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('param_group_optimizer', varargin{:});
        end

        function varargout = learning_rates(obj, varargin)
            %LEARNING_RATES  The Python method learning_rates (keywords: optimizer). The learning rate of each parameter group of `optimizer`, in group order.
            %   optimizer: The optimizer, as `Session.optimizer` returned it (int, required).
            %   Returns learning_rates: One learning rate per parameter group, in group order, as a list of floats.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('learning_rates', varargin{:});
        end

        function varargout = optimizer_state_dict(obj, varargin)
            %OPTIMIZER_STATE_DICT  The Python method optimizer_state_dict (keywords: optimizer). The whole state of `optimizer` (every parameter's buffers, the step count and the groups' options) as a dict, for `load_optimizer_state_dict`.
            %   optimizer: The optimizer, as `Session.optimizer` returned it (int, required).
            %   Returns state_dict: The state in torch's layout: 'state' maps each parameter's index to its step and
            %     buffer handles (and powers), 'param_groups' lists each group's parameter indices and options, and
            %     'epoch' is the schedule's epoch.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('optimizer_state_dict', varargin{:});
        end

        function varargout = load_optimizer_state_dict(obj, varargin)
            %LOAD_OPTIMIZER_STATE_DICT  The Python method load_optimizer_state_dict (keywords: optimizer, state_dict). Restore the whole state of `optimizer` from `state_dict`, as `optimizer_state_dict` returned it.
            %   optimizer: The optimizer, as `Session.optimizer` returned it (int, required).
            %   state_dict: The dict optimizer_state_dict returned, from an optimizer built with the same groups (as
            %     many groups, each with as many parameters); its buffers are tensor handles of this session (dict,
            %     required).
            %   Returns none: Nothing; the optimizer's state is replaced in place.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('load_optimizer_state_dict', varargin{:});
        end

        function varargout = scatter_add(obj, varargin)
            %SCATTER_ADD  The Python method scatter_add (keywords: input, dim, index, src). x with the values of `src` added at the positions `index` along `dim`, as torch.scatter_add. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The axis to work along (negative counts from the end) (int, required).
            %   index: The positions along the axis, an integer tensor made with ids (a float tensor raises) (int,
            %     required).
            %   src: The values to scatter, a float tensor of this session with index's shape (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('scatter_add', varargin{:});
        end

        function varargout = embedding_bag(obj, varargin)
            %EMBEDDING_BAG  The Python method embedding_bag (keywords: input, weight, offsets, max_norm, norm_type, scale_grad_by_freq, mode, sparse, per_sample_weights, include_last_offset, padding_idx). The sums, means or maxima of bags of rows of the embedding table `weight`, as torch.nn.functional.embedding_bag: `input` names the rows, (bags, n) ids for bags of n rows each or a flat list of ids cut into bags at `offsets`. An empty bag gives zeros. The ids of `padding_idx` are left out of their bag, and of its mean's count, and take no gradient. Returns a new (bags, width) tensor.
            %   input: The row numbers, an integer tensor made with ids, each in [0, rows of weight): (bags, n), every
            %     row one bag, or (n,), cut into bags at offsets (int, required).
            %   weight: The embedding table, a (rows, width) tensor of this session (int, required).
            %   offsets: With a (n,) input: the position each bag starts at, an integer tensor made with ids whose first
            %     value is 0 and whose values never decrease (two equal ones make an empty bag). None with a (bags, n)
            %     input (int|None, default null).
            %   max_norm: A positive number: every picked row of `weight` whose norm (see norm_type) is larger is
            %     rescaled in the table itself before the lookup, as Session.embedding does. None leaves the table as it
            %     is (float|None, default null).
            %   norm_type: The p of the p-norm that max_norm compares. Read only with max_norm (float, default 2.0).
            %   scale_grad_by_freq: True divides the gradient of each row by how often its id occurs in `input`; not
            %     with mode='max' (bool, default false).
            %   mode: What is made of each bag's rows: 'sum', 'mean' (the default) or 'max', column by column (str,
            %     default "mean").
            %   sparse: True holds the optimizers to torch's rule for a sparse gradient, as Session.embedding's sparse;
            %     not with mode='max' (bool, default false).
            %   per_sample_weights: One weight per id, a tensor of input's shape that each picked row is multiplied by
            %     before the sum, and that takes a gradient; with mode='sum' only. None weighs every row 1 (int|None,
            %     default null).
            %   include_last_offset: True: the last value of offsets is the end of the last bag, not the start of one
            %     more (the row pointers of a CSR matrix). It does nothing with a (bags, n) input (bool, default false).
            %   padding_idx: A row of the table, in [-rows, rows), whose ids are left out of every bag. None leaves out
            %     none (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('embedding_bag', varargin{:});
        end

        function varargout = segment_sum(obj, varargin)
            %SEGMENT_SUM  The Python method segment_sum (keywords: data, segment_ids, num_segments). The sum of the rows of `data` per segment id, `num_segments` rows in all (an empty segment gives zeros). Returns a new tensor.
            %   data: The rows to combine, an (n, ...) float tensor of this session (int, required).
            %   segment_ids: The segment of each row of data, an integer tensor made with ids holding n values, each in
            %     [0, num_segments), in any order (int, required).
            %   num_segments: The number of segments, at least 1: the result is (num_segments, ...) (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('segment_sum', varargin{:});
        end

        function varargout = segment_mean(obj, varargin)
            %SEGMENT_MEAN  The Python method segment_mean (keywords: data, segment_ids, num_segments). The mean of the rows of `data` per segment id, `num_segments` rows in all. Returns a new tensor.
            %   data: The rows to combine, an (n, ...) float tensor of this session (int, required).
            %   segment_ids: The segment of each row of data, an integer tensor made with ids holding n values, each in
            %     [0, num_segments), in any order (int, required).
            %   num_segments: The number of segments, at least 1: the result is (num_segments, ...) (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('segment_mean', varargin{:});
        end

        function varargout = segment_max(obj, varargin)
            %SEGMENT_MAX  The Python method segment_max (keywords: data, segment_ids, num_segments). The elementwise maximum of the rows of `data` per segment id, `num_segments` rows in all. Returns a new tensor.
            %   data: The rows to combine, an (n, ...) float tensor of this session (int, required).
            %   segment_ids: The segment of each row of data, an integer tensor made with ids holding n values, each in
            %     [0, num_segments), in any order (int, required).
            %   num_segments: The number of segments, at least 1: the result is (num_segments, ...) (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('segment_max', varargin{:});
        end

        function varargout = custom_op(obj, varargin)
            %CUSTOM_OP  The Python method custom_op (keywords: forward, backward, saved, outputs). Define a differentiable operation from two captured programs: `forward` computes the outputs and `backward` their gradients, with the tensors `saved` passed from the forward to the backward. Returns the operation, for `custom`.
            %   forward: The forward computation, a captured Program without parameters: its first outputs are the
            %     operation's results, the others tensors saved for backward (estimator, required).
            %   backward: The backward computation, a captured Program without parameters: its inputs are the saved
            %     tensors, then one incoming gradient per result; its outputs are the gradients of the forward's float
            %     inputs, in order and of their shapes (estimator, required).
            %   saved: The indices of the forward outputs passed tobackward, in backward's input order; every forward
            %     output must be a result or saved (list, default []).
            %   outputs: How many leading forward outputs are the operation's results, from 1 to the forward's output
            %     count; None: all of them (int|None, default null).
            %   Returns op: The operation's handle, for custom.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('custom_op', varargin{:});
        end

        function varargout = custom(obj, varargin)
            %CUSTOM  The Python method custom (keywords: op, inputs). Apply the operation `op` made by `custom_op` to the tensors `inputs`, recording it so that backward runs its backward program. Returns its outputs as new tensors.
            %   op: The operation custom_op returned in this session (int, required).
            %   inputs: The operation's inputs, tensors of this session in the forward program's input order, each of
            %     its captured rank (list, required).
            %   Returns outputs: The operation's results, new tensors of this session in order.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('custom', varargin{:});
        end

        function varargout = function_value(obj, varargin)
            %FUNCTION_VALUE  The Python method function_value (keywords: h). The values of tensor `h` in the width the function that made it answered them in: a function's float64, int64 or complex128 output exactly as the function returned it (the session's operations read the same output as float32). For the state of an estimator, the saved state as whole numbers, which function takes as '@state' in any session or language. For a tensor no function made, its values as numpy(h).
            %   h: The tensor, a tensor of this session (int, required).
            %   Returns array: The values in the function's own dtype and shape.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('function_value', varargin{:});
        end

        function varargout = function_report(obj, varargin)
            %FUNCTION_REPORT  The Python method function_report (keywords: fields). What each function of the library called in this session since its graph was last reset did (`reset` clears the list), with the functions of the last program run: where it ran, how each input reached it and how each output became a tensor.
            %   fields: The members of each call's record to answer, by name (for example ['function', 'copies']); None
            %     answers every member. 'total' answers one object instead, with the function '*': the uploads and
            %     downloads of every function this session has run, those that derivative rules call included, and the
            %     blocks that the steps of a pipeline inside one of them passed through host memory. It counts the
            %     functions' own copies only: an array given to the session from host memory (tensor, ids), one read
            %     back from it (numpy, item, grad, function_value) and what an operation of the session itself moves are
            %     not in it (list|tuple|str|None, default null).
            %   Returns report: A JSON list with one object per function call, in order: function (its path), ran ('cpu'
            %     or 'gpu'), why (the reason a call asked of a GPU library ran on the CPU, else empty), copies
            %     (conversions made to give session operations a float32 tensor, and one for each tensor whose numbers
            %     were read as an argument's value), uploads and downloads (copies to and from the device), inputs (per
            %     array argument its name and 'from': 'field' the earlier function's own values with no copy, 'tensor'
            %     the tensor's own values with no copy, 'download' one copy from the device), outputs (per output its
            %     name, 'as': 'alias' the same memory, 'upload' one copy to the device, 'cast' one conversion, 'field'
            %     kept only as the function answered it, nothing copied because no session operation has read it, 'none'
            %     not a tensor; its dtype code and, for text, its value) and notices (the call's warnings).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('function_report', varargin{:});
        end

        function varargout = interpolate(obj, varargin)
            %INTERPOLATE  The Python method interpolate (keywords: input, size, scale_factor, mode, align_corners, recompute_scale_factor, antialias). x resized to `size` or by `scale_factor` (give exactly one) as torch.nn.functional.interpolate, with `mode` 'nearest', 'nearest-exact', 'area', 'linear' (N, C, L), 'bilinear' or 'bicubic' (N, C, H, W) or 'trilinear' (N, C, D, H, W), `align_corners` and `antialias`. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   size: The output length, height and width, or depth, height and width: one positive int for every
            %     spatial axis or one per axis; give this or scale_factor, not both (int|list|None, default null).
            %   scale_factor: The positive scale of each spatial axis, one number or one per axis: the output size is
            %     floor(input size * scale_factor); give this or size, not both (float|list|None, default null).
            %   mode: 'nearest', 'nearest-exact' (torch's index floor((o + 0.5) * scale)), 'area' (adaptive average
            %     windows), 'linear' (for (N, C, L)), 'bilinear' or 'bicubic' (for (N, C, H, W)) or 'trilinear' (for (N,
            %     C, D, H, W)) (str, default "nearest").
            %   align_corners: Map the corner samples of input and output onto each other ('linear', 'bilinear',
            %     'bicubic' and 'trilinear' only; with 'nearest', 'nearest-exact' or 'area' it raises); None means False
            %     (bool|None, default null).
            %   recompute_scale_factor: Compute the sampling scale from the output size instead of using scale_factor
            %     directly, as torch does; needs scale_factor (bool|None, default null).
            %   antialias: Antialiased resampling as torch ('bilinear' and 'bicubic'): when downsampling, the filter
            %     widens with the scale and each output averages every input it covers (bool, default false).
            %   Returns result: The new tensor, held by this session.
            %   With no argument, the functions of the module (s.interpolate.<name>(x)).
            if nargin == 1
                varargout = {mojolearn.SessionFunctions(obj, 'interpolate')};
                return;
            end
            [varargout{1:max(nargout, 1)}] = obj.apply_method('interpolate', varargin{:});
        end

        function varargout = pixel_shuffle(obj, varargin)
            %PIXEL_SHUFFLE  The Python method pixel_shuffle (keywords: input, upscale_factor). x of shape (N, C * r^2, H, W) rearranged to (N, C, H * r, W * r), r = `upscale_factor`. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   upscale_factor: The factor r, at least 1: the channels must be a multiple of r * r (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('pixel_shuffle', varargin{:});
        end

        function varargout = pixel_unshuffle(obj, varargin)
            %PIXEL_UNSHUFFLE  The Python method pixel_unshuffle (keywords: input, downscale_factor). x of shape (N, C, H * r, W * r) rearranged to (N, C * r^2, H, W), r = `downscale_factor`. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   downscale_factor: The factor r, at least 1: the height and width must be multiples of r (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('pixel_unshuffle', varargin{:});
        end

        function varargout = conv1d(obj, varargin)
            %CONV1D  The Python method conv1d (keywords: input, weight, bias, stride, padding, dilation, groups). A 1-D convolution of x (N, C, L) with `weight` and optional `bias`, `stride`, `padding`, `dilation` and `groups` as torch.nn.functional.conv1d. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   weight: The kernels, an (out_channels, C / groups, k) tensor of this session, as
            %     torch.nn.functional.conv1d takes them (int, required).
            %   bias: An optional bias tensor of this session, added to the result; None adds none (int|None, default
            %     null).
            %   stride: The step between kernel positions, at least 1: one int for every spatial axis or one per axis
            %     (int|list, default 1).
            %   padding: Zeros added at both ends of each spatial axis: one int for every axis or one per axis; or
            %     'valid' (no padding) or 'same' (the output keeps the input's size, which needs stride 1 and dilation *
            %     (kernel size - 1) even on every axis) (int|list|str, default 0).
            %   dilation: Spacing between kernel elements: one int for every spatial axis or one per axis (int|list,
            %     default 1).
            %   groups: The number of channel groups, which must divide the input and output channels: each block of
            %     outputs sees only its block of inputs (groups equal to the input channels is a depthwise convolution)
            %     (int, default 1).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('conv1d', varargin{:});
        end

        function varargout = conv3d(obj, varargin)
            %CONV3D  The Python method conv3d (keywords: input, weight, bias, stride, padding, dilation, groups). A 3-D convolution of x (N, C, D, H, W) with `weight` and optional `bias`, `stride`, `padding`, `dilation` and `groups` as torch.nn.functional.conv3d. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   weight: The kernels, an (out_channels, C / groups, kd, kh, kw) tensor of this session, as
            %     torch.nn.functional.conv3d takes them (int, required).
            %   bias: An optional bias tensor of this session, added to the result; None adds none (int|None, default
            %     null).
            %   stride: The step between kernel positions, at least 1: one int for every spatial axis or one per axis
            %     (int|list, default 1).
            %   padding: Zeros added at both ends of each spatial axis: one int for every axis or one per axis; or
            %     'valid' (no padding) or 'same' (the output keeps the input's size, which needs stride 1 and dilation *
            %     (kernel size - 1) even on every axis) (int|list|str, default 0).
            %   dilation: Spacing between kernel elements: one int for every spatial axis or one per axis (int|list,
            %     default 1).
            %   groups: The number of channel groups, which must divide the input and output channels: each block of
            %     outputs sees only its block of inputs (groups equal to the input channels is a depthwise convolution)
            %     (int, default 1).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('conv3d', varargin{:});
        end

        function varargout = conv_transpose1d(obj, varargin)
            %CONV_TRANSPOSE1D  The Python method conv_transpose1d (keywords: input, weight, bias, stride, padding, output_padding, groups, dilation). A 1-D transposed convolution of x (N, C, L) as torch.nn.functional.conv_transpose1d, with `stride`, `padding`, `output_padding`, `groups` and `dilation`. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   weight: The kernels, a (C, out_channels / groups, k) tensor of this session, as
            %     torch.nn.functional.conv_transpose1d takes them (int, required).
            %   bias: An optional bias tensor of this session, added to the result; None adds none (int|None, default
            %     null).
            %   stride: The step between kernel positions, at least 1: one int for every spatial axis or one per axis
            %     (int|list, default 1).
            %   padding: The positions taken off both ends of each spatial axis of the output, at least 0 (torch's
            %     padding of a transposed convolution): one int for every axis or one per axis (int|list, default 0).
            %   output_padding: Extra size added to one side of each spatial axis of the output, smaller than stride:
            %     one int for every axis or one per axis (it picks among the output sizes a strided convolution maps to
            %     the same input size) (int|list, default 0).
            %   groups: The number of channel groups, which must divide the input and output channels: each block of
            %     outputs sees only its block of inputs (groups equal to the input channels is a depthwise convolution)
            %     (int, default 1).
            %   dilation: Spacing between kernel elements: one int for every spatial axis or one per axis (int|list,
            %     default 1).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('conv_transpose1d', varargin{:});
        end

        function varargout = conv_transpose2d(obj, varargin)
            %CONV_TRANSPOSE2D  The Python method conv_transpose2d (keywords: input, weight, bias, stride, padding, output_padding, groups, dilation). A 2-D transposed convolution of x (N, C, H, W) as torch.nn.functional.conv_transpose2d, with `stride`, `padding`, `output_padding`, `groups` and `dilation`. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   weight: The kernels, a (C, out_channels / groups, kh, kw) tensor of this session, as
            %     torch.nn.functional.conv_transpose2d takes them (int, required).
            %   bias: An optional bias tensor of this session, added to the result; None adds none (int|None, default
            %     null).
            %   stride: The step between kernel positions, at least 1: one int for every spatial axis or one per axis
            %     (int|list, default 1).
            %   padding: The positions taken off both ends of each spatial axis of the output, at least 0 (torch's
            %     padding of a transposed convolution): one int for every axis or one per axis (int|list, default 0).
            %   output_padding: Extra size added to one side of each spatial axis of the output, smaller than stride:
            %     one int for every axis or one per axis (it picks among the output sizes a strided convolution maps to
            %     the same input size) (int|list, default 0).
            %   groups: The number of channel groups, which must divide the input and output channels: each block of
            %     outputs sees only its block of inputs (groups equal to the input channels is a depthwise convolution)
            %     (int, default 1).
            %   dilation: Spacing between kernel elements: one int for every spatial axis or one per axis (int|list,
            %     default 1).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('conv_transpose2d', varargin{:});
        end

        function varargout = conv_transpose3d(obj, varargin)
            %CONV_TRANSPOSE3D  The Python method conv_transpose3d (keywords: input, weight, bias, stride, padding, output_padding, groups, dilation). A 3-D transposed convolution of x (N, C, D, H, W) as torch.nn.functional.conv_transpose3d, with `stride`, `padding`, `output_padding`, `groups` and `dilation`. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   weight: The kernels, a (C, out_channels / groups, kd, kh, kw) tensor of this session, as
            %     torch.nn.functional.conv_transpose3d takes them (int, required).
            %   bias: An optional bias tensor of this session, added to the result; None adds none (int|None, default
            %     null).
            %   stride: The step between kernel positions, at least 1: one int for every spatial axis or one per axis
            %     (int|list, default 1).
            %   padding: The positions taken off both ends of each spatial axis of the output, at least 0 (torch's
            %     padding of a transposed convolution): one int for every axis or one per axis (int|list, default 0).
            %   output_padding: Extra size added to one side of each spatial axis of the output, smaller than stride:
            %     one int for every axis or one per axis (it picks among the output sizes a strided convolution maps to
            %     the same input size) (int|list, default 0).
            %   groups: The number of channel groups, which must divide the input and output channels: each block of
            %     outputs sees only its block of inputs (groups equal to the input channels is a depthwise convolution)
            %     (int, default 1).
            %   dilation: Spacing between kernel elements: one int for every spatial axis or one per axis (int|list,
            %     default 1).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('conv_transpose3d', varargin{:});
        end

        function varargout = max_pool1d(obj, varargin)
            %MAX_POOL1D  The Python method max_pool1d (keywords: input, kernel_size, stride, padding, dilation, ceil_mode, return_indices). A 1-D max pool of x (N, C, L) as torch.nn.functional.max_pool1d. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   kernel_size: The window size, at least 1: one int for every spatial axis or one per axis (int|list,
            %     required).
            %   stride: The step between windows, at least 1: one int for every spatial axis or one per axis; None uses
            %     kernel_size (int|list|None, default null).
            %   padding: Implicit padding (minus infinity) on both sides of each spatial axis: one int for every axis or
            %     one per axis, each non-negative and at most half of kernel_size (int|list, default 0).
            %   dilation: Spacing between kernel elements: one int for every spatial axis or one per axis (int|list,
            %     default 1).
            %   ceil_mode: Round the output length up instead of down, so a last partial window that starts inside the
            %     input or its left padding is kept, as torch does (bool, default false).
            %   return_indices: Also return the indices of the maxima, as torch: each output's flat position in its
            %     (sample, channel) plane of x, an ids tensor of the output's shape (bool, default false).
            %   Returns result: The new tensor, held by this session; with return_indices the values at the indices,
            %     whose gradient reaches those positions of x.
            %   Returns indices: The positions of the maxima, an ids tensor of the result's shape: each one's flat index
            %     in its (sample, channel) plane of x, as torch's return_indices.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('max_pool1d', varargin{:});
        end

        function varargout = avg_pool1d(obj, varargin)
            %AVG_POOL1D  The Python method avg_pool1d (keywords: input, kernel_size, stride, padding, ceil_mode, count_include_pad). A 1-D average pool of x (N, C, L) as torch.nn.functional.avg_pool1d. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   kernel_size: The window size, at least 1: one int for every spatial axis or one per axis (int|list,
            %     required).
            %   stride: The step between windows, at least 1: one int for every spatial axis or one per axis; None uses
            %     kernel_size (int|list|None, default null).
            %   padding: Zeros added on both sides of each spatial axis, at least 0 and at most half of kernel_size: one
            %     int for every axis or one per axis (int|list, default 0).
            %   ceil_mode: Round the output length up instead of down, so a last partial window that starts inside the
            %     input or its left padding is kept, as torch does (bool, default false).
            %   count_include_pad: Count the zero padding in each window's divisor (True), or only the window's
            %     positions inside the input (False) (bool, default true).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('avg_pool1d', varargin{:});
        end

        function varargout = max_pool3d(obj, varargin)
            %MAX_POOL3D  The Python method max_pool3d (keywords: input, kernel_size, stride, padding, dilation, ceil_mode, return_indices). A 3-D max pool of x (N, C, D, H, W) as torch.nn.functional.max_pool3d. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   kernel_size: The window size, at least 1: one int for every spatial axis or one per axis (int|list,
            %     required).
            %   stride: The step between windows, at least 1: one int for every spatial axis or one per axis; None uses
            %     kernel_size (int|list|None, default null).
            %   padding: Implicit padding (minus infinity) on both sides of each spatial axis: one int for every axis or
            %     one per axis, each non-negative and at most half of kernel_size (int|list, default 0).
            %   dilation: Spacing between kernel elements: one int for every spatial axis or one per axis (int|list,
            %     default 1).
            %   ceil_mode: Round the output length up instead of down, so a last partial window that starts inside the
            %     input or its left padding is kept, as torch does (bool, default false).
            %   return_indices: Also return the indices of the maxima, as torch: each output's flat position in its
            %     (sample, channel) plane of x, an ids tensor of the output's shape (bool, default false).
            %   Returns result: The new tensor, held by this session; with return_indices the values at the indices,
            %     whose gradient reaches those positions of x.
            %   Returns indices: The positions of the maxima, an ids tensor of the result's shape: each one's flat index
            %     in its (sample, channel) plane of x, as torch's return_indices.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('max_pool3d', varargin{:});
        end

        function varargout = avg_pool3d(obj, varargin)
            %AVG_POOL3D  The Python method avg_pool3d (keywords: input, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override). A 3-D average pool of x (N, C, D, H, W) as torch.nn.functional.avg_pool3d. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   kernel_size: The window size, at least 1: one int for every spatial axis or one per axis (int|list,
            %     required).
            %   stride: The step between windows, at least 1: one int for every spatial axis or one per axis; None uses
            %     kernel_size (int|list|None, default null).
            %   padding: Zeros added on both sides of each spatial axis, at least 0 and at most half of kernel_size: one
            %     int for every axis or one per axis (int|list, default 0).
            %   ceil_mode: Round the output length up instead of down, so a last partial window that starts inside the
            %     input or its left padding is kept, as torch does (bool, default false).
            %   count_include_pad: Count the zero padding in each window's divisor (True), or only the window's
            %     positions inside the input (False) (bool, default true).
            %   divisor_override: A positive int that divides every window's sum instead of the window's size; None
            %     divides by the size (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('avg_pool3d', varargin{:});
        end

        function varargout = adaptive_avg_pool1d(obj, varargin)
            %ADAPTIVE_AVG_POOL1D  The Python method adaptive_avg_pool1d (keywords: input, output_size). An adaptive average pool of x (N, C, L) to length `output_size`. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   output_size: The output size of the pooled axes: one positive int for every axis, or one per axis where
            %     None (-1 through C) keeps that axis's input size (int|list, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('adaptive_avg_pool1d', varargin{:});
        end

        function varargout = adaptive_avg_pool2d(obj, varargin)
            %ADAPTIVE_AVG_POOL2D  The Python method adaptive_avg_pool2d (keywords: input, output_size). An adaptive average pool of x (N, C, H, W) to the size `output_size`. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   output_size: The output size of the pooled axes: one positive int for every axis, or one per axis where
            %     None (-1 through C) keeps that axis's input size (int|list, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('adaptive_avg_pool2d', varargin{:});
        end

        function varargout = adaptive_avg_pool3d(obj, varargin)
            %ADAPTIVE_AVG_POOL3D  The Python method adaptive_avg_pool3d (keywords: input, output_size). An adaptive average pool of x (N, C, D, H, W) to the size `output_size`. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   output_size: The output size of the pooled axes: one positive int for every axis, or one per axis where
            %     None (-1 through C) keeps that axis's input size (int|list, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('adaptive_avg_pool3d', varargin{:});
        end

        function varargout = adaptive_max_pool1d(obj, varargin)
            %ADAPTIVE_MAX_POOL1D  The Python method adaptive_max_pool1d (keywords: input, output_size, return_indices). An adaptive max pool of x (N, C, L) to length `output_size`. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   output_size: The output size of the pooled axes: one positive int for every axis, or one per axis where
            %     None (-1 through C) keeps that axis's input size (int|list, required).
            %   return_indices: Also return the indices of the maxima, as torch: each output's flat position in its
            %     (sample, channel) plane of x, an ids tensor of the output's shape (bool, default false).
            %   Returns result: The new tensor, held by this session; with return_indices the values at the indices,
            %     whose gradient reaches those positions of x.
            %   Returns indices: The positions of the maxima, an ids tensor of the result's shape: each one's flat index
            %     in its (sample, channel) plane of x, as torch's return_indices.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('adaptive_max_pool1d', varargin{:});
        end

        function varargout = adaptive_max_pool2d(obj, varargin)
            %ADAPTIVE_MAX_POOL2D  The Python method adaptive_max_pool2d (keywords: input, output_size, return_indices). An adaptive max pool of x (N, C, H, W) to the size `output_size`. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   output_size: The output size of the pooled axes: one positive int for every axis, or one per axis where
            %     None (-1 through C) keeps that axis's input size (int|list, required).
            %   return_indices: Also return the indices of the maxima, as torch: each output's flat position in its
            %     (sample, channel) plane of x, an ids tensor of the output's shape (bool, default false).
            %   Returns result: The new tensor, held by this session; with return_indices the values at the indices,
            %     whose gradient reaches those positions of x.
            %   Returns indices: The positions of the maxima, an ids tensor of the result's shape: each one's flat index
            %     in its (sample, channel) plane of x, as torch's return_indices.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('adaptive_max_pool2d', varargin{:});
        end

        function varargout = sequence_mask(obj, varargin)
            %SEQUENCE_MASK  The Python method sequence_mask (keywords: lengths, max_length). A (batch, max_length) float mask that is 1 at the positions below each sequence's length in `lengths` and 0 from it on; `max_length` is required. Returns a new tensor.
            %   lengths: A float tensor of one length per sequence (any shape holding batch values, as scan takes them)
            %     (int, required).
            %   max_length: The number of positions, the mask's second axis (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('sequence_mask', varargin{:});
        end

        function varargout = topk(obj, varargin)
            %TOPK  The Python method topk (keywords: input, k, dim, largest, sorted, axis). The `k` largest (or smallest with `largest=False`) values of x along `axis` and their positions, as torch.topk. The values always come in sorted order (largest first, or smallest first), which is also a valid answer for `sorted=False`. Returns two new tensors, values and indices.
            %   input: The input tensor, a tensor of this session (int, required).
            %   k: How many values to take, from 1 to the axis length (int, required).
            %   dim: The axis to work along (negative counts from the end); None, the default, is the last axis, torch's
            %     dim=-1 (int|None, default null).
            %   largest: Take the largest values; False takes the smallest (bool, default true).
            %   sorted: Accepted for torch's signature; the values are sorted either way (bool, default true).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|None, default null).
            %   Returns values: The k values along the axis, a new tensor with x's shape and k at the axis; the gradient
            %     reaches x.
            %   Returns indices: Their positions along the axis, a new ids tensor of the values' shape.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('topk', varargin{:});
        end

        function varargout = gather(obj, varargin)
            %GATHER  The Python method gather (keywords: input, dim, index, axis). The values of x at the positions `index` along `axis`, as torch.gather. Returns a new tensor of index's shape.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The axis to work along (negative counts from the end). Required (here or as axis), as
            %     torch.gather's dim (int|None, default null).
            %   index: The positions along the axis, an integer tensor made with ids (a float tensor raises) (int,
            %     required).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('gather', varargin{:});
        end

        function varargout = logsumexp(obj, varargin)
            %LOGSUMEXP  The Python method logsumexp (keywords: input, dim, keepdim, axis, keepdims). log(sum(exp(x))) over `axis`, computed stably. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The one axis to reduce (negative counts from the end); a list of axes raises. Required (here or as
            %     axis) (int|None, default null).
            %   keepdim: Keep the reduced axis with length 1; None and False, the default as torch's, drop it
            %     (bool|None, default null).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|None, default null).
            %   keepdims: NumPy's name for keepdim (the same parameter: give one of them) (bool|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('logsumexp', varargin{:});
        end

        function varargout = flip(obj, varargin)
            %FLIP  The Python method flip (keywords: input, dims). x reversed along the axes `dims`. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dims: The axis or axes to reverse (negative counts from the end) (int|list, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('flip', varargin{:});
        end

        function varargout = einsum(obj, varargin)
            %EINSUM  The Python method einsum (keywords: equation, operands). The Einstein summation of `operands` given by `equation`, as numpy.einsum. Returns a new tensor.
            %   equation: The subscripts, as numpy.einsum takes them: letters a-z and A-Z name each operand's axes
            %     ('ij,jk->ik'), one '...' per term stands for the axes its letters leave, and without '->' the output
            %     takes every letter used once, in alphabetical order (str, required).
            %   operands: The operands, at least one tensor of this session, one per term of the equation (list,
            %     required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('einsum', varargin{:});
        end

        function varargout = stack(obj, varargin)
            %STACK  The Python method stack (keywords: tensors, dim, axis). The tensors of the same shape stacked along a new axis `axis`. Returns a new tensor.
            %   tensors: The tensors to stack, at least one, all of one shape (list, required).
            %   dim: The position of the new axis (negative counts from the end); None, the default, is the first,
            %     torch's dim=0 (int|None, default null).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('stack', varargin{:});
        end

        function varargout = slice(obj, varargin)
            %SLICE  The Python method slice (keywords: input, dim, start, stop, step, axis). x[start:stop:step] along `axis`. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The axis to work along (negative counts from the end). Required (here or as axis) (int|None,
            %     default null).
            %   start: The first position (negative counts from the end, clamped to the axis); None starts at 0
            %     (int|None, default null).
            %   stop: The position to stop before (negative counts from the end, clamped to the axis); None runs to the
            %     end (int|None, default null).
            %   step: The distance between taken positions, at least 1 (reverse an axis with flip); an empty slice
            %     raises (int, default 1).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('slice', varargin{:});
        end

        function varargout = index_select(obj, varargin)
            %INDEX_SELECT  The Python method index_select (keywords: input, dim, index). The entries of input at the integer `index` (read flat) along `dim`, as torch.index_select(input, dim, index). Returns a new tensor: input's shape with that axis the number of positions. torch.take's flat reading is Session.take.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The axis to work along (negative counts from the end) (int, required).
            %   index: The positions along dim, an integer tensor of this session made with ids (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('index_select', varargin{:});
        end

        function varargout = roll(obj, varargin)
            %ROLL  The Python method roll (keywords: input, shifts, dims). x shifted cyclically by `shifts` along `dims` (the flattened tensor when dims is None), as torch.roll. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   shifts: How many places each axis of dims moves toward its end (negative moves toward its start): one
            %     int, or one per axis of dims (int|list, required).
            %   dims: The axis or axes to roll (negative counts from the end); None rolls x as one flat sequence and
            %     keeps its shape (int|list|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('roll', varargin{:});
        end

        function varargout = tile(obj, varargin)
            %TILE  The Python method tile (keywords: input, reps). x repeated `reps` times along each axis, as numpy.tile. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   reps: The number of copies along each axis, each at least 1: one int or a list of at most four; a list
            %     longer than x's axes gives x leading axes, a shorter one repeats the last axes only (the leading axes
            %     take 1), as numpy.tile does (int|list, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('tile', varargin{:});
        end

        function varargout = repeat(obj, varargin)
            %REPEAT  The Python method repeat (keywords: input, sizes). x repeated `sizes` times along each axis, as torch.Tensor.repeat. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   sizes: The number of copies along each axis, each at least 1, as torch.Tensor.repeat takes them: one per
            %     axis of x, or more (x gains leading axes), at most four; a shorter list repeats the last axes only, as
            %     tile does (int|list, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('repeat', varargin{:});
        end

        function varargout = repeat_interleave(obj, varargin)
            %REPEAT_INTERLEAVE  The Python method repeat_interleave (keywords: input, repeats, dim). Each entry of x along `dim` repeated `repeats` times in place, as torch.repeat_interleave. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   repeats: How many times each element is repeated, at least 1 (one count for every element) (int,
            %     required).
            %   dim: The axis to work along (negative counts from the end) (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('repeat_interleave', varargin{:});
        end

        function varargout = tril(obj, varargin)
            %TRIL  The Python method tril (keywords: input, diagonal). The lower triangle of the last two axes of x, entries above the `diagonal` set to zero. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   diagonal: The diagonal that bounds the kept triangle: 0 the main diagonal, positive above it, negative
            %     below it (int, default 0).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('tril', varargin{:});
        end

        function varargout = triu(obj, varargin)
            %TRIU  The Python method triu (keywords: input, diagonal). The upper triangle of the last two axes of x, entries below the `diagonal` set to zero. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   diagonal: The diagonal that bounds the kept triangle: 0 the main diagonal, positive above it, negative
            %     below it (int, default 0).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('triu', varargin{:});
        end

        function varargout = masked_fill(obj, varargin)
            %MASKED_FILL  The Python method masked_fill (keywords: input, mask, value). x with `value` written where `mask` is nonzero (mask broadcast to x). Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   mask: Where to write, a float tensor (such as a comparison's 0.0 / 1.0 result, not an ids tensor) that
            %     broadcasts against x; nonzero writes value (int, required).
            %   value: The value written where mask is nonzero; the gradient reaches x only where mask is zero (float,
            %     required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('masked_fill', varargin{:});
        end

        function varargout = clamp(obj, varargin)
            %CLAMP  The Python method clamp (keywords: input, min, max). x clamped elementwise to [`min`, `max`] (either may be None), as torch.clamp. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   min: The lower bound: a tensor of this session that broadcasts with x, or a number (where a language's
            %     tensors are integer ids, every language but Python, a floating-point value); None leaves values
            %     unbounded below (int|float|None, default null).
            %   max: The upper bound, a tensor or a number as min; None leaves values unbounded above; min and max both
            %     None raises. When min is greater than max every element becomes max, as torch.clamp. A NaN in x or a
            %     bound gives NaN (int|float|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('clamp', varargin{:});
        end

        function varargout = logical_xor(obj, varargin)
            %LOGICAL_XOR  The Python method logical_xor (keywords: input, other). 1 where exactly one of input and other is nonzero, else 0, elementwise and broadcast. Returns a new tensor.
            %   input: The first operand, a tensor of this session (int, required).
            %   other: The second operand, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('logical_xor', varargin{:});
        end

        function varargout = one_hot(obj, varargin)
            %ONE_HOT  The Python method one_hot (keywords: codes, num_classes). The one-hot encoding of the integer `codes`: a new last axis of length `num_classes` with 1 at each code. Returns a new tensor.
            %   codes: The class codes, a tensor of this session with at most 7 axes: an ids tensor (a code outside [0,
            %     num_classes) raises) or float codes (a value that is no class gives a row of zeros) (int, required).
            %   num_classes: The length of the new last axis, the number of classes, at least 1 (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('one_hot', varargin{:});
        end

        function varargout = min(obj, varargin)
            %MIN  The Python method min (keywords: input, dim, keepdim, axis, keepdims). The minimum of x over `dim` (every element when None), as torch: the reduced dims are dropped unless `keepdim=True` keeps them with size 1, so a reduction of every element is a 0-dim tensor. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The axis or axes to reduce (negative counts from the end); None reduces every axis (int|list|None,
            %     default null).
            %   keepdim: Keep each reduced axis with length 1 (True) or drop it (False), as torch's keepdim. None, the
            %     default, is torch's False: a reduction over a dim drops it, and a reduction over every element is a
            %     0-dim tensor (bool|None, default null).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|list|None, default null).
            %   keepdims: NumPy's name for keepdim (the same parameter: give one of them) (bool|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('min', varargin{:});
        end

        function varargout = argmin(obj, varargin)
            %ARGMIN  The Python method argmin (keywords: input, dim, keepdim, int32, axis, keepdims). The position of the smallest value of input, as torch.argmin(input, dim=None, keepdim=False): along `dim`, or with dim=None (the default) the index into the flattened input, a 0-dim tensor (the first among equal values; a NaN's position when the slice holds one). Returns a new tensor without gradient: the positions as float32 values, or as an int32 ids tensor with `int32=True`; `keepdim` keeps the reduced axis (with dim=None every axis) with length 1. NumPy's names axis and keepdims are accepted for dim and keepdim.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The axis to work along (negative counts from the end); None, the default, works over the flattened
            %     input (int|None, default null).
            %   keepdim: Keep the reduced axis with length 1 (with dim=None every axis, as torch); None and False drop
            %     it (bool|None, default null).
            %   int32: Return the positions as an int32 ids tensor (for gather, embedding and the other operations that
            %     take ids); False returns them as float32 values (bool, default false).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|None, default null).
            %   keepdims: NumPy's name for keepdim (the same parameter: give one of them) (bool|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('argmin', varargin{:});
        end

        function varargout = var(obj, varargin)
            %VAR  The Python method var (keywords: input, dim, correction, keepdim, axis, keepdims). The variance of x over `axis`, dividing by the count minus `correction` (1: the unbiased estimate). Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The axis or axes to reduce (negative counts from the end); None reduces every axis (int|list|None,
            %     default null).
            %   correction: Subtracted from the count of reduced elements in the divisor, which must stay above it: 1
            %     (the default) gives the unbiased estimate, 0 the population value (int, default 1).
            %   keepdim: Keep each reduced axis with length 1 (True) or drop it (False), as torch's keepdim. None, the
            %     default, is torch's False: a reduction over a dim drops it, and a reduction over every element is a
            %     0-dim tensor (bool|None, default null).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|list|None, default null).
            %   keepdims: NumPy's name for keepdim (the same parameter: give one of them) (bool|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('var', varargin{:});
        end

        function varargout = std(obj, varargin)
            %STD  The Python method std (keywords: input, dim, correction, keepdim, axis, keepdims). The standard deviation of x over `axis`, dividing by the count minus `correction`. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The axis or axes to reduce (negative counts from the end); None reduces every axis (int|list|None,
            %     default null).
            %   correction: Subtracted from the count of reduced elements in the divisor, which must stay above it: 1
            %     (the default) gives the unbiased estimate, 0 the population value (int, default 1).
            %   keepdim: Keep each reduced axis with length 1 (True) or drop it (False), as torch's keepdim. None, the
            %     default, is torch's False: a reduction over a dim drops it, and a reduction over every element is a
            %     0-dim tensor (bool|None, default null).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|list|None, default null).
            %   keepdims: NumPy's name for keepdim (the same parameter: give one of them) (bool|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('std', varargin{:});
        end

        function varargout = sort_(obj, varargin)
            %SORT_  The Python method sort (keywords: input, dim, descending, axis). x sorted along `axis` (descending with `descending=True`) and the indices that sort it. Returns two new tensors, values and indices. Its core name is `sort`.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The axis to work along (negative counts from the end); None, the default, is the last axis, torch's
            %     dim=-1 (int|None, default null).
            %   descending: Sort from largest to smallest; equal values keep their order either way (bool, default
            %     false).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|None, default null).
            %   Returns values: x sorted along the axis, a new tensor of x's shape; the gradient reaches x.
            %   Returns indices: The positions that sort x, a new ids tensor of x's shape.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('sort', varargin{:});
        end

        function varargout = argsort(obj, varargin)
            %ARGSORT  The Python method argsort (keywords: input, dim, descending, axis). The indices that sort x along `axis` (descending with `descending=True`). Returns a new integer tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The axis to work along (negative counts from the end); None, the default, is the last axis, torch's
            %     dim=-1 (int|None, default null).
            %   descending: Order from largest to smallest; equal values keep their order either way (bool, default
            %     false).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('argsort', varargin{:});
        end

        function varargout = cumprod(obj, varargin)
            %CUMPROD  The Python method cumprod (keywords: input, dim, reverse, axis). The running product of x along `axis` (from the end with `reverse=True`). Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The axis to work along (negative counts from the end). Required (here or as axis), as torch's dim
            %     (int|None, default null).
            %   reverse: Run from the end of the axis toward its start (bool, default false).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('cumprod', varargin{:});
        end

        function varargout = cummax(obj, varargin)
            %CUMMAX  The Python method cummax (keywords: input, dim, reverse, axis). The running maximum of x along `axis` (from the end with `reverse=True`). Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The axis to work along (negative counts from the end). Required (here or as axis), as torch's dim
            %     (int|None, default null).
            %   reverse: Run from the end of the axis toward its start (bool, default false).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('cummax', varargin{:});
        end

        function varargout = cummin(obj, varargin)
            %CUMMIN  The Python method cummin (keywords: input, dim, reverse, axis). The running minimum of x along `axis` (from the end with `reverse=True`). Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The axis to work along (negative counts from the end). Required (here or as axis), as torch's dim
            %     (int|None, default null).
            %   reverse: Run from the end of the axis toward its start (bool, default false).
            %   axis: NumPy's name for dim (the same parameter: give one of them) (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('cummin', varargin{:});
        end

        function varargout = scatter(obj, varargin)
            %SCATTER  The Python method scatter (keywords: input, dim, index, src, reduce). x with the values of `src` written at the positions `index` along `dim`, or combined by `reduce` ('add' or 'multiply'), as torch.scatter. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The axis to work along (negative counts from the end) (int, required).
            %   index: The positions along dim, an integer tensor of this session made with ids (int, required).
            %   src: The values to scatter, a float tensor of this session with index's shape (int, required).
            %   reduce: None writes src's values over x's, 'add' adds them and 'multiply' multiplies them in; any other
            %     word raises (str|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('scatter', varargin{:});
        end

        function varargout = scatter_reduce(obj, varargin)
            %SCATTER_REDUCE  The Python method scatter_reduce (keywords: input, dim, index, src, reduce, include_self). x with the values of `src` reduced into the positions `index` along `dim` by `reduce` ('sum', 'prod', 'mean', 'amax' or 'amin'), including x's own value when `include_self=True`, as torch.scatter_reduce. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   dim: The axis to work along (negative counts from the end) (int, required).
            %   index: The positions along dim, an integer tensor of this session made with ids (int, required).
            %   src: The values to scatter, a float tensor of this session with index's shape (int, required).
            %   reduce: How the values meeting at a position combine: 'sum', 'prod', 'mean', 'amax' or 'amin', folded in
            %     row-major order of index from x's value (include_self=True) or from the reduction's identity (False);
            %     any other word raises (str, required).
            %   include_self: True: x's own value takes part in each reduction. False: a position that receives a value
            %     from src is the reduction of those values alone (x's value and its gradient there are not used), every
            %     other position keeps x, as torch (bool, default true).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('scatter_reduce', varargin{:});
        end

        function varargout = neg(obj, varargin)
            %NEG  The Python method neg (keywords: input). -x elementwise. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('neg', varargin{:});
        end

        function varargout = square(obj, varargin)
            %SQUARE  The Python method square (keywords: input). x * x elementwise. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('square', varargin{:});
        end

        function varargout = rsqrt(obj, varargin)
            %RSQRT  The Python method rsqrt (keywords: input). 1 / sqrt(x) elementwise. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('rsqrt', varargin{:});
        end

        function varargout = outer(obj, varargin)
            %OUTER  The Python method outer (keywords: input, vec2). The outer product of the vectors input and vec2 (each read flat), a matrix of shape (len(input), len(vec2)), as torch.outer(input, vec2). Returns a new tensor.
            %   input: The first operand, a tensor of this session (int, required).
            %   vec2: The second operand, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('outer', varargin{:});
        end

        function varargout = arange(obj, varargin)
            %ARANGE  The Python method arange (keywords: start, stop, step). The values start, start + step, ... below `stop`, as torch.arange. Returns a new 1-D tensor of shape (n,).
            %   start: The first value; when stop is None this is the stop and the values count from 0, as arange(n)
            %     (float, required).
            %   stop: The end, not included; None makes start the end (float|None, default null).
            %   step: The spacing between values, nonzero (a negative step counts down); a range that holds no value
            %     raises (float, default 1.0).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('arange', varargin{:});
        end

        function varargout = eye(obj, varargin)
            %EYE  The Python method eye (keywords: n, m). The identity matrix of `n` rows and `m` columns (m None: n). Returns a new tensor.
            %   n: The number of rows, at least 1 (int, required).
            %   m: The number of columns, at least 1; None uses n (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('eye', varargin{:});
        end

        function varargout = scatter_nd(obj, varargin)
            %SCATTER_ND  The Python method scatter_nd (keywords: data, indices, updates, reduction). data with the slices `updates` written at the index tuples `indices` (or combined by `reduction`), as ONNX ScatterND. Returns a new tensor.
            %   data: The tensor to update, a tensor of this session; the result is a copy of it (int, required).
            %   indices: The index tuples, an integer tensor (..., k) whose last axis holds k leading coordinates of
            %     data; each tuple names a slice of data (int, required).
            %   updates: The new slices, shape indices.shape[:-1] + data.shape[k:] (int, required).
            %   reduction: 'none' replaces each slice, 'add', 'mul', 'min' or 'max' combine it with the update, as ONNX
            %     ScatterND; any other word raises (str, default "none").
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('scatter_nd', varargin{:});
        end

        function varargout = non_max_suppression(obj, varargin)
            %NON_MAX_SUPPRESSION  The Python method non_max_suppression (keywords: boxes, scores, max_output_boxes_per_class, iou_threshold, score_threshold, center_point_box). Non-maximum suppression of `boxes` by `scores` as ONNX NonMaxSuppression: per batch and class, boxes are kept in score order when they overlap a kept box by at most `iou_threshold` and score above `score_threshold`, at most `max_output_boxes_per_class` of them. Returns the selected (batch, class, box) indices and their count.
            %   boxes: The boxes, (num_batches, num_boxes, 4): [y1, x1, y2, x2] corners (either diagonal) with
            %     center_point_box=0, or [x_center, y_center, width, height] with center_point_box=1 (int, required).
            %   scores: The scores, (num_batches, num_classes, num_boxes) (int, required).
            %   max_output_boxes_per_class: The most boxes kept per batch and class; 0 (the default, as in ONNX) keeps
            %     none (int, default 0).
            %   iou_threshold: A box whose intersection over union with a box kept before it is above this is suppressed
            %     (float, default 0.0).
            %   score_threshold: A box whose score is not above this is never kept; None keeps any score (float|None,
            %     default null).
            %   center_point_box: The box format: 0 corners, 1 center and size (int, default 0).
            %   Returns selected: An (R, 3) ids tensor of [batch, class, box] rows, R = num_batches * num_classes *
            %     min(max_output_boxes_per_class, num_boxes) (at least 1): the selected rows first, in ONNX's order,
            %     then [-1, -1, -1] padding.
            %   Returns count: The number of selected rows, a (1,) ids tensor.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('non_max_suppression', varargin{:});
        end

        function varargout = lgamma(obj, varargin)
            %LGAMMA  The Python method lgamma (keywords: input). The log of the absolute gamma function of x, elementwise. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('lgamma', varargin{:});
        end

        function varargout = digamma(obj, varargin)
            %DIGAMMA  The Python method digamma (keywords: input). The digamma function (the derivative of lgamma) of x, elementwise. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('digamma', varargin{:});
        end

        function varargout = randn_like(obj, varargin)
            %RANDN_LIKE  The Python method randn_like (keywords: input, seed, counter). Standard normal draws in the shape of x from `seed` and `counter`, the same on every device. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   seed: The seed of the random draws; the same seed and counter give the same draws on every device. With
            %     no seed and no counter each call takes the session's next draws: they differ from call to call and are
            %     the same on every run and every device. Pass a seed for a chosen stream; a counter alone uses seed 0.
            %     Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ
            %     in a reproducible sequence (int|None|estimator, default null).
            %   counter: The draw counter: with the same seed, another counter gives fresh draws and the same counter
            %     repeats them; None with a seed is 0 (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('randn_like', varargin{:});
        end

        function varargout = nb_log_prob(obj, varargin)
            %NB_LOG_PROB  The Python method nb_log_prob (keywords: input, mu, theta, eps). The log-probability of the counts x under a negative binomial with mean `mu` and inverse dispersion `theta` (eps guards the logarithms). Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   mu: The mean, a positive tensor with x's shape; the gradient reaches it (int, required).
            %   theta: The inverse dispersion, a positive tensor with x's shape (expand a per-feature theta first); the
            %     gradient reaches it (int, required).
            %   eps: A small positive number added inside the logarithms, so a zero mean or dispersion gives a finite
            %     value (float, default 1e-08).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('nb_log_prob', varargin{:});
        end

        function varargout = zinb_log_prob(obj, varargin)
            %ZINB_LOG_PROB  The Python method zinb_log_prob (keywords: input, mu, theta, pi_logits, eps). The log-probability of the counts x under a zero-inflated negative binomial with mean `mu`, inverse dispersion `theta` and zero-inflation logits `pi_logits`. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   mu: The mean, a positive tensor with x's shape; the gradient reaches it (int, required).
            %   theta: The inverse dispersion, a positive tensor with x's shape (expand a per-feature theta first); the
            %     gradient reaches it (int, required).
            %   pi_logits: The logits of the zero-inflation probability, a tensor with x's shape; the gradient reaches
            %     it (int, required).
            %   eps: A small positive number added inside the logarithms, so a zero mean or dispersion gives a finite
            %     value (float, default 1e-08).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('zinb_log_prob', varargin{:});
        end

        function varargout = poisson_log_prob(obj, varargin)
            %POISSON_LOG_PROB  The Python method poisson_log_prob (keywords: input, rate). The log-probability of the counts x under a Poisson distribution with `rate`. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   rate: The Poisson rate, a positive tensor with x's shape; the gradient reaches it (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('poisson_log_prob', varargin{:});
        end

        function varargout = gamma_sample(obj, varargin)
            %GAMMA_SAMPLE  The Python method gamma_sample (keywords: concentration, rate, seed, counter). Gamma draws with `concentration` and `rate` from `seed` and `counter`, the same on every device. Returns a new tensor.
            %   concentration: The gamma shape, a positive tensor; the result has its shape (int, required).
            %   rate: The gamma rate (inverse scale), a positive tensor with concentration's shape (int, required).
            %   seed: The seed of the random draws; the same seed and counter give the same draws on every device. With
            %     no seed and no counter each call takes the session's next draws: they differ from call to call and are
            %     the same on every run and every device. Pass a seed for a chosen stream; a counter alone uses seed 0.
            %     Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ
            %     in a reproducible sequence (int|None|estimator, default null).
            %   counter: The draw counter: with the same seed, another counter gives fresh draws and the same counter
            %     repeats them; None with a seed is 0 (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('gamma_sample', varargin{:});
        end

        function varargout = poisson_sample(obj, varargin)
            %POISSON_SAMPLE  The Python method poisson_sample (keywords: rate, seed, counter). Poisson draws with `rate` from `seed` and `counter`, the same on every device. Returns a new tensor.
            %   rate: The Poisson rate of each draw, a nonnegative tensor; the result has its shape and takes no
            %     gradient (int, required).
            %   seed: The seed of the random draws; the same seed and counter give the same draws on every device. With
            %     no seed and no counter each call takes the session's next draws: they differ from call to call and are
            %     the same on every run and every device. Pass a seed for a chosen stream; a counter alone uses seed 0.
            %     Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ
            %     in a reproducible sequence (int|None|estimator, default null).
            %   counter: The draw counter: with the same seed, another counter gives fresh draws and the same counter
            %     repeats them; None with a seed is 0 (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('poisson_sample', varargin{:});
        end

        function varargout = fft(obj, varargin)
            %FFT  The Python method fft (keywords: input, n, dim, norm). The 1-D discrete Fourier transform of `input` along `dim`, padded or cut to `n` points, with `norm` as torch.fft.fft. Returns a new complex tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   n: The signal length, at least 1: the axis is zero-padded or cut to n points (for irfft, the output
            %     length); None keeps the axis length (irfft: 2 * (m - 1) for m input terms) (int|None, default null).
            %   dim: The axis to transform, the last by default (negative counts from the end); a complex tensor's last
            %     axis of 2 (real, imaginary) is not counted (int, default -1).
            %   norm: The scaling, as torch.fft: 'backward' (None; the inverse divides by the size), 'ortho' (both
            %     divide by its square root) or 'forward' (the forward divides) (str|None, default null).
            %   Returns result: The new tensor, held by this session.
            %   With no argument, the functions of the module (s.fft.<name>(x)).
            if nargin == 1
                varargout = {mojolearn.SessionFunctions(obj, 'fft')};
                return;
            end
            [varargout{1:max(nargout, 1)}] = obj.apply_method('fft', varargin{:});
        end

        function varargout = ifft(obj, varargin)
            %IFFT  The Python method ifft (keywords: input, n, dim, norm). The inverse 1-D discrete Fourier transform of `input` along `dim`, as torch.fft.ifft. Returns a new complex tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   n: The signal length, at least 1: the axis is zero-padded or cut to n points (for irfft, the output
            %     length); None keeps the axis length (irfft: 2 * (m - 1) for m input terms) (int|None, default null).
            %   dim: The axis to transform, the last by default (negative counts from the end); a complex tensor's last
            %     axis of 2 (real, imaginary) is not counted (int, default -1).
            %   norm: The scaling, as torch.fft: 'backward' (None; the inverse divides by the size), 'ortho' (both
            %     divide by its square root) or 'forward' (the forward divides) (str|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('ifft', varargin{:});
        end

        function varargout = rfft(obj, varargin)
            %RFFT  The Python method rfft (keywords: input, n, dim, norm). The 1-D Fourier transform of the real `input` along `dim`, keeping the n // 2 + 1 non-negative frequencies, as torch.fft.rfft. Returns a new complex tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   n: The signal length, at least 1: the axis is zero-padded or cut to n points (for irfft, the output
            %     length); None keeps the axis length (irfft: 2 * (m - 1) for m input terms) (int|None, default null).
            %   dim: The axis to transform, the last by default (negative counts from the end); a complex tensor's last
            %     axis of 2 (real, imaginary) is not counted (int, default -1).
            %   norm: The scaling, as torch.fft: 'backward' (None; the inverse divides by the size), 'ortho' (both
            %     divide by its square root) or 'forward' (the forward divides) (str|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('rfft', varargin{:});
        end

        function varargout = irfft(obj, varargin)
            %IRFFT  The Python method irfft (keywords: input, n, dim, norm). The inverse of rfft along `dim`: a real signal of `n` points from its non-negative frequencies, as torch.fft.irfft. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   n: The signal length, at least 1: the axis is zero-padded or cut to n points (for irfft, the output
            %     length); None keeps the axis length (irfft: 2 * (m - 1) for m input terms) (int|None, default null).
            %   dim: The axis to transform, the last by default (negative counts from the end); a complex tensor's last
            %     axis of 2 (real, imaginary) is not counted (int, default -1).
            %   norm: The scaling, as torch.fft: 'backward' (None; the inverse divides by the size), 'ortho' (both
            %     divide by its square root) or 'forward' (the forward divides) (str|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('irfft', varargin{:});
        end

        function varargout = fftn(obj, varargin)
            %FFTN  The Python method fftn (keywords: input, s, dim, norm). The N-D discrete Fourier transform of `input` over the axes `dim` with sizes `s`, as torch.fft.fftn. Returns a new complex tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   s: The signal size along each transformed axis (the input is zero-padded or cut to it; for the inverse
            %     real transforms, the output sizes); None keeps the input's sizes (list|None, default null).
            %   dim: The axes to transform, at most three (negative counts from the end, a complex tensor's last axis of
            %     2 not counted); None transforms the last len(s) axes, or every axis when s is None too (list|None,
            %     default null).
            %   norm: The scaling, as torch.fft: 'backward' (None; the inverse divides by the size), 'ortho' (both
            %     divide by its square root) or 'forward' (the forward divides) (str|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('fftn', varargin{:});
        end

        function varargout = ifftn(obj, varargin)
            %IFFTN  The Python method ifftn (keywords: input, s, dim, norm). The inverse N-D discrete Fourier transform over the axes `dim`, as torch.fft.ifftn. Returns a new complex tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   s: The signal size along each transformed axis (the input is zero-padded or cut to it; for the inverse
            %     real transforms, the output sizes); None keeps the input's sizes (list|None, default null).
            %   dim: The axes to transform, at most three (negative counts from the end, a complex tensor's last axis of
            %     2 not counted); None transforms the last len(s) axes, or every axis when s is None too (list|None,
            %     default null).
            %   norm: The scaling, as torch.fft: 'backward' (None; the inverse divides by the size), 'ortho' (both
            %     divide by its square root) or 'forward' (the forward divides) (str|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('ifftn', varargin{:});
        end

        function varargout = rfftn(obj, varargin)
            %RFFTN  The Python method rfftn (keywords: input, s, dim, norm). The N-D Fourier transform of the real `input` over the axes `dim`, the last axis halved, as torch.fft.rfftn. Returns a new complex tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   s: The signal size along each transformed axis (the input is zero-padded or cut to it; for the inverse
            %     real transforms, the output sizes); None keeps the input's sizes (list|None, default null).
            %   dim: The axes to transform, at most three (negative counts from the end, a complex tensor's last axis of
            %     2 not counted); None transforms the last len(s) axes, or every axis when s is None too (list|None,
            %     default null).
            %   norm: The scaling, as torch.fft: 'backward' (None; the inverse divides by the size), 'ortho' (both
            %     divide by its square root) or 'forward' (the forward divides) (str|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('rfftn', varargin{:});
        end

        function varargout = irfftn(obj, varargin)
            %IRFFTN  The Python method irfftn (keywords: input, s, dim, norm). The inverse of rfftn over the axes `dim` with output sizes `s`, as torch.fft.irfftn. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   s: The signal size along each transformed axis (the input is zero-padded or cut to it; for the inverse
            %     real transforms, the output sizes); None keeps the input's sizes (list|None, default null).
            %   dim: The axes to transform, at most three (negative counts from the end, a complex tensor's last axis of
            %     2 not counted); None transforms the last len(s) axes, or every axis when s is None too (list|None,
            %     default null).
            %   norm: The scaling, as torch.fft: 'backward' (None; the inverse divides by the size), 'ortho' (both
            %     divide by its square root) or 'forward' (the forward divides) (str|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('irfftn', varargin{:});
        end

        function varargout = fft2(obj, varargin)
            %FFT2  The Python method fft2 (keywords: input, s, dim, norm). fftn over the last two axes (by default), as torch.fft.fft2. Returns a new complex tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   s: The signal size along each transformed axis (the input is zero-padded or cut to it; for the inverse
            %     real transforms, the output sizes); None keeps the input's sizes (list|None, default null).
            %   dim: The two axes to transform, the last two by default (negative counts from the end, a complex
            %     tensor's last axis of 2 not counted) (list|None, default [-2, -1]).
            %   norm: The scaling, as torch.fft: 'backward' (None; the inverse divides by the size), 'ortho' (both
            %     divide by its square root) or 'forward' (the forward divides) (str|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('fft2', varargin{:});
        end

        function varargout = ifft2(obj, varargin)
            %IFFT2  The Python method ifft2 (keywords: input, s, dim, norm). ifftn over the last two axes (by default), as torch.fft.ifft2. Returns a new complex tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   s: The signal size along each transformed axis (the input is zero-padded or cut to it; for the inverse
            %     real transforms, the output sizes); None keeps the input's sizes (list|None, default null).
            %   dim: The two axes to transform, the last two by default (negative counts from the end, a complex
            %     tensor's last axis of 2 not counted) (list|None, default [-2, -1]).
            %   norm: The scaling, as torch.fft: 'backward' (None; the inverse divides by the size), 'ortho' (both
            %     divide by its square root) or 'forward' (the forward divides) (str|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('ifft2', varargin{:});
        end

        function varargout = rfft2(obj, varargin)
            %RFFT2  The Python method rfft2 (keywords: input, s, dim, norm). rfftn over the last two axes (by default), as torch.fft.rfft2. Returns a new complex tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   s: The signal size along each transformed axis (the input is zero-padded or cut to it; for the inverse
            %     real transforms, the output sizes); None keeps the input's sizes (list|None, default null).
            %   dim: The two axes to transform, the last two by default (negative counts from the end, a complex
            %     tensor's last axis of 2 not counted) (list|None, default [-2, -1]).
            %   norm: The scaling, as torch.fft: 'backward' (None; the inverse divides by the size), 'ortho' (both
            %     divide by its square root) or 'forward' (the forward divides) (str|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('rfft2', varargin{:});
        end

        function varargout = irfft2(obj, varargin)
            %IRFFT2  The Python method irfft2 (keywords: input, s, dim, norm). irfftn over the last two axes (by default), as torch.fft.irfft2. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   s: The signal size along each transformed axis (the input is zero-padded or cut to it; for the inverse
            %     real transforms, the output sizes); None keeps the input's sizes (list|None, default null).
            %   dim: The two axes to transform, the last two by default (negative counts from the end, a complex
            %     tensor's last axis of 2 not counted) (list|None, default [-2, -1]).
            %   norm: The scaling, as torch.fft: 'backward' (None; the inverse divides by the size), 'ortho' (both
            %     divide by its square root) or 'forward' (the forward divides) (str|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('irfft2', varargin{:});
        end

        function varargout = afno2d(obj, varargin)
            %AFNO2D  The Python method afno2d (keywords: input, w1, b1, w2, b2, num_blocks, sparsity_threshold, hard_thresholding_fraction). An adaptive Fourier neural operator mixing of x (N, H, W, C): a 2-D Fourier transform, a block-diagonal two-layer MLP (`w1`, `b1`, `w2`, `b2`, `num_blocks` blocks) on the kept modes, soft shrinkage by `sparsity_threshold` and the inverse transform, added to x (FourCastNet's AFNO2D, the transforms with norm 'ortho'). Returns a new tensor of x's shape.
            %   input: The input tensor, a tensor of this session (int, required).
            %   w1: The first layer's complex weights, (2, num_blocks, block_size, hidden): plane 0 the real parts,
            %     plane 1 the imaginary parts; block_size is C / num_blocks (int, required).
            %   b1: The first layer's complex bias, (2, num_blocks, hidden) (int, required).
            %   w2: The second layer's complex weights, (2, num_blocks, hidden, block_size) (int, required).
            %   b2: The second layer's complex bias, (2, num_blocks, block_size) (int, required).
            %   num_blocks: The number of diagonal blocks, at least 1; it must divide C (int, default 8).
            %   sparsity_threshold: The soft-shrink threshold applied to the mixed modes, at least 0 (float, default
            %     0.01).
            %   hard_thresholding_fraction: The fraction of the H // 2 + 1 frequency modes kept, in [0, 1]; the rest
            %     pass as zero (float, default 1.0).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('afno2d', varargin{:});
        end

        function varargout = batch_norm(obj, varargin)
            %BATCH_NORM  The Python method batch_norm (keywords: input, running_mean, running_var, weight, bias, training, momentum, eps). Batch normalization of `input` over its channels as torch.nn.functional.batch_norm: with `training=True` the batch statistics are used and the running ones updated with `momentum`; otherwise `running_mean` and `running_var` are used. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   running_mean: The running mean, C values: a state tensor made with state (updated in place with
            %     training=True), or None together with running_var (training=True only) (int|None, required).
            %   running_var: The running variance, C values, given or None together with running_mean; updated in place
            %     with the unbiased batch variance when training (int|None, required).
            %   weight: The per-channel scale applied after normalizing, C values; given or None together with bias
            %     (None scales nothing) (int|None, default null).
            %   bias: The per-channel shift added after scaling, C values; given or None together with weight (None
            %     shifts nothing) (int|None, default null).
            %   training: Normalize with the batch's own mean and biased variance and update the running statistics;
            %     False normalizes with running_mean and running_var, which must then be given (bool, default false).
            %   momentum: The running statistics' update weight in [0, 1]: running = (1 - momentum) * running + momentum
            %     * statistic; None (a cumulative average) raises (float, default 0.1).
            %   eps: A small positive number added to the variance before its square root, for numerical stability
            %     (float, default 1e-05).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('batch_norm', varargin{:});
        end

        function varargout = group_norm(obj, varargin)
            %GROUP_NORM  The Python method group_norm (keywords: input, num_groups, weight, bias, eps). Group normalization of `input` with `num_groups` channel groups and optional per-channel `weight` and `bias`, as torch.nn.functional.group_norm. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   num_groups: The number of channel groups, at least 1; it must divide the channels C (int, required).
            %   weight: The per-channel scale applied after normalizing, C values; given or None together with bias
            %     (None scales nothing) (int|None, default null).
            %   bias: The per-channel shift added after scaling, C values; given or None together with weight (None
            %     shifts nothing) (int|None, default null).
            %   eps: A small positive number added to the variance before its square root, for numerical stability
            %     (float, default 1e-05).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('group_norm', varargin{:});
        end

        function varargout = instance_norm(obj, varargin)
            %INSTANCE_NORM  The Python method instance_norm (keywords: input, running_mean, running_var, weight, bias, use_input_stats, momentum, eps). Instance normalization of `input`, each channel of each sample by its own statistics (`use_input_stats=True`) or by the running ones, as torch.nn.functional.instance_norm. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   running_mean: An optional running mean, C values in a state tensor made with state, given or None
            %     together with running_var (int|None, default null).
            %   running_var: An optional running variance, C values in a state tensor, given or None together with
            %     running_mean (int|None, default null).
            %   weight: The per-channel scale applied after normalizing, C values; given or None together with bias
            %     (None scales nothing) (int|None, default null).
            %   bias: The per-channel shift added after scaling, C values; given or None together with weight (None
            %     shifts nothing) (int|None, default null).
            %   use_input_stats: Normalize each instance with its own statistics (and update the running ones when
            %     given); False normalizes with running_mean and running_var (bool, default true).
            %   momentum: The running statistics' update weight in [0, 1]: running = (1 - momentum) * running + momentum
            %     * statistic; None (a cumulative average) raises (float, default 0.1).
            %   eps: A small positive number added to the variance before its square root, for numerical stability
            %     (float, default 1e-05).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('instance_norm', varargin{:});
        end

        function varargout = prelu(obj, varargin)
            %PRELU  The Python method prelu (keywords: input, weight). PReLU of `input`: x where x > 0, else `weight` * x, with one weight or one per channel. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   weight: The slopes for negative inputs, a tensor of this session: one value shared by every element, or
            %     one per channel (input's axis 1) (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('prelu', varargin{:});
        end

        function varargout = mish(obj, varargin)
            %MISH  The Python method mish (keywords: input). x * tanh(softplus(x)) elementwise. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('mish', varargin{:});
        end

        function varargout = multihead_attention(obj, varargin)
            %MULTIHEAD_ATTENTION  The Python method multihead_attention (keywords: query, key, value, num_heads, in_proj_weight, in_proj_bias, out_proj_weight, out_proj_bias, key_lengths, attn_mask, is_causal, dropout_p, training, seed, counter). Multi-head attention as torch.nn.MultiheadAttention with batch_first=True: `query`, `key` and `value` projected by `in_proj_weight` and `in_proj_bias` (torch's layouts: a torch module's in_proj_weight and out_proj.weight are given as they are), attention per head with an optional `attn_mask`, causal mask (`is_causal`) and key padding (`key_lengths`), any of them together, dropout `dropout_p` while training, and the output projection. `value` may be another tensor than `key`, of the key's shape (query itself is the key for self-attention). Returns a new (batch, L, embed_dim) tensor.
            %   query: The queries, a (batch, L, embed_dim) tensor of this session (int, required).
            %   key: The keys: query itself for self-attention, or another (batch, S, kdim) sequence for cross-attention
            %     (int, required).
            %   value: The values, usually key itself; another tensor must have the key's shape ((batch, L, embed_dim)
            %     for self-attention, (batch, S, kdim) for cross-attention) and is projected by the value rows of the
            %     same weights (the last embed_dim rows of in_proj_weight, or of the key/value weight). A value of
            %     another width raises: it needs a projection weight of its own (int, required).
            %   num_heads: The number of heads, at least 1; it must divide embed_dim (int, required).
            %   in_proj_weight: Self-attention: one (3 * embed_dim, embed_dim) tensor with the query, key and value rows
            %     in that order, torch's in_proj_weight; cross-attention: a pair (query weight (embed_dim, embed_dim),
            %     key and value weight (2 * embed_dim, kdim), the key rows then the value rows), torch's (out, in)
            %     layout (int|list, required).
            %   in_proj_bias: Self-attention: 3 * embed_dim values; cross-attention: a pair of embed_dim and 2 *
            %     embed_dim values; None (together with out_proj_bias) for no biases (int|list|None, required).
            %   out_proj_weight: The output projection, (embed_dim, embed_dim): torch's out_proj.weight, (out, in) (int,
            %     required).
            %   out_proj_bias: The output projection's bias, embed_dim values; None together with in_proj_bias
            %     (int|None, required).
            %   key_lengths: One float length per batch row: keys at or after a row's length are masked out (torch's
            %     key_padding_mask True on the padded tail); None masks no key (int|None, default null).
            %   attn_mask: Torch's attn_mask, (L, S) or (batch * num_heads, L, S): an ids tensor is a boolean mask whose
            %     nonzero (True) words are left out, as torch.nn.MultiheadAttention; a float tensor is added to the
            %     scaled scores. It applies together with is_causal and key_lengths; None masks nothing. A query whose
            %     every key is left out gives a row of zeros, not NaN (int|None, default null).
            %   is_causal: Let each query attend only to keys at or before its position (bool, default false).
            %   dropout_p: The dropout probability on the attention weights, in [0, 1); it applies only with
            %     training=True (float, default 0.0).
            %   training: Apply dropout, with the mask of seed and counter (another at every call with neither given;
            %     with a seed, use a new counter every step); False applies none (bool, default true).
            %   seed: The seed of the random draws; the same seed and counter give the same draws on every device. With
            %     no seed and no counter each call takes the session's next draws: they differ from call to call and are
            %     the same on every run and every device. Pass a seed for a chosen stream; a counter alone uses seed 0.
            %     Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ
            %     in a reproducible sequence (int|None|estimator, default null).
            %   counter: The draw counter: with the same seed, another counter gives fresh draws and the same counter
            %     repeats them; None with a seed is 0 (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('multihead_attention', varargin{:});
        end

        function varargout = positional_encoding(obj, varargin)
            %POSITIONAL_ENCODING  The Python method positional_encoding (keywords: input, dropout_p, training, seed, counter). x plus the fixed sinusoidal positional encoding over its sequence axis, followed by dropout `dropout_p` while training. Returns a new tensor.
            %   input: The sequences, a (batch, length, features) tensor of this session; the length is at most 8192
            %     (int, required).
            %   dropout_p: The dropout probability after adding the encoding, in [0, 1); it applies only with
            %     training=True (float, default 0.0).
            %   training: Apply dropout, with the mask of seed and counter (another at every call with neither given;
            %     with a seed, use a new counter every step); False applies none (bool, default true).
            %   seed: The seed of the random draws; the same seed and counter give the same draws on every device. With
            %     no seed and no counter each call takes the session's next draws: they differ from call to call and are
            %     the same on every run and every device. Pass a seed for a chosen stream; a counter alone uses seed 0.
            %     Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ
            %     in a reproducible sequence (int|None|estimator, default null).
            %   counter: The draw counter: with the same seed, another counter gives fresh draws and the same counter
            %     repeats them; None with a seed is 0 (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('positional_encoding', varargin{:});
        end

        function varargout = smooth_l1_loss(obj, varargin)
            %SMOOTH_L1_LOSS  The Python method smooth_l1_loss (keywords: input, target, reduction, beta). The smooth L1 loss of `input` against `target` with threshold `beta`, reduced by `reduction`, as torch.nn.functional.smooth_l1_loss. Returns a new tensor.
            %   input: The input tensor, a tensor of this session (int, required).
            %   target: The targets, a float tensor with input's shape (int, required).
            %   reduction: How the losses are combined: 'mean' (the default) or 'sum' give a one-element result; 'none'
            %     gives the losses themselves, one per element of the input (cross_entropy and nll_loss: one per
            %     position) (str, default "mean").
            %   beta: The threshold, at least 0: a difference d below beta in size costs 0.5 * d^2 / beta, above it |d|
            %     - 0.5 * beta (float, default 1.0).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('smooth_l1_loss', varargin{:});
        end

        function varargout = nll_loss(obj, varargin)
            %NLL_LOSS  The Python method nll_loss (keywords: input, target, weight, ignore_index, reduction). The negative log-likelihood loss of the log-probabilities `input` at the class `target`, reduced by `reduction`, as torch.nn.functional.nll_loss, with its class weights `weight` and `ignore_index`. Returns a new (1, 1) tensor, or with reduction='none' the N losses.
            %   input: The (N, C) log-probabilities, a tensor of this session (log_softmax of the scores, as torch)
            %     (int, required).
            %   target: The class of each row, N ids made with ids, each in [0, C) or ignore_index; any other id is
            %     never used and the session's next read of a value (numpy, item, grad) raises, naming it and its
            %     position (int, required).
            %   weight: One weight per class (C values), a tensor of this session: each row's loss is scaled by its
            %     target's weight and 'mean' divides by the kept rows' weights, as torch. None weighs every class 1
            %     (int|None, default null).
            %   ignore_index: A target id whose rows add nothing (loss 0, out of the mean's denominator), torch's -100
            %     by default (int, default -100).
            %   reduction: How the losses are combined: 'mean' (the default) or 'sum' give a one-element result; 'none'
            %     gives the losses themselves, one per element of the input (cross_entropy and nll_loss: one per
            %     position) (str, default "mean").
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('nll_loss', varargin{:});
        end

        function varargout = kl_div(obj, varargin)
            %KL_DIV  The Python method kl_div (keywords: input, target, reduction, log_target). The Kullback-Leibler divergence loss of the log-probabilities `input` against the probabilities `target`, each term target * (log(target) - input) (0 where target is 0), reduced by `reduction`, as torch.nn.functional.kl_div; with `log_target=True` the target is log-probabilities and each term is exp(target) * (target - input). Returns a new (1, 1) tensor, or with reduction='none' the terms.
            %   input: The input tensor, a tensor of this session (int, required).
            %   target: The target probabilities, a float tensor with input's shape (int, required).
            %   reduction: How the terms are combined into the one-element result: 'mean' (over every element), 'sum' or
            %     'batchmean' (the sum divided by the first axis's length, torch's mathematically correct form); 'none'
            %     gives the terms themselves in input's shape (str, default "mean").
            %   log_target: Read target as log-probabilities (torch's log_target); both input and target receive their
            %     gradients (bool, default false).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('kl_div', varargin{:});
        end

        function varargout = binary_cross_entropy_with_logits(obj, varargin)
            %BINARY_CROSS_ENTROPY_WITH_LOGITS  The Python method binary_cross_entropy_with_logits (keywords: input, target, weight, reduction, pos_weight). The binary cross-entropy of the logits `input` against `target` in [0, 1], with the positive-class weight `pos_weight`, reduced by `reduction`, as torch.nn.functional.binary_cross_entropy_with_logits, each element's loss scaled by `weight`. Returns a new (1, 1) tensor, or with reduction='none' the losses in input's shape.
            %   input: The input tensor, a tensor of this session (int, required).
            %   target: The targets in [0, 1], a float tensor with input's shape (int, required).
            %   weight: A rescaling weight broadcast to input (one value per element, per row, per class of the last
            %     axis, or one value), a tensor of this session; 'mean' still divides by the element count, as torch.
            %     None weighs every element 1 (int|None, default null).
            %   reduction: How the losses are combined: 'mean' (the default) or 'sum' give a one-element result; 'none'
            %     gives the losses themselves, one per element of the input (cross_entropy and nll_loss: one per
            %     position) (str, default "mean").
            %   pos_weight: The positive term's weight: -(pos_weight * y * log(sigmoid(x)) + (1 - y) * log(1 -
            %     sigmoid(x))). A float is one weight for every output; a tensor of this session holds one weight per
            %     class of input's last axis, as torch's; None means 1 (float|int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('binary_cross_entropy_with_logits', varargin{:});
        end

        function varargout = ctc_loss(obj, varargin)
            %CTC_LOSS  The Python method ctc_loss (keywords: log_probs, targets, input_lengths, target_lengths, blank, reduction, zero_infinity). The connectionist temporal classification loss of the log-probabilities `log_probs` (T, N, C) against `targets`, with each input's and target's length and the `blank` class, reduced by `reduction` (infinite losses set to zero with `zero_infinity=True`), as torch.nn.functional.ctc_loss. Returns a new tensor.
            %   log_probs: The log-probabilities, a (T, N, C) float tensor: T steps, N sequences, C classes with blank
            %     among them (int, required).
            %   targets: The labels, (N, S): each row's first target_lengths[n] entries are its labels (never blank);
            %     float values or an ids tensor (int, required).
            %   input_lengths: The number of valid steps of each sequence, N values in [1, T]; float values or an ids
            %     tensor (int, required).
            %   target_lengths: The number of labels of each sequence, N whole numbers from 0 to S; float values or an
            %     ids tensor (int, required).
            %   blank: The blank class, in [0, C) (int, default 0).
            %   reduction: 'mean' divides each sequence's loss by its target length and averages over the batch, as
            %     torch does; 'sum' adds the losses; 'none' gives each sequence's loss, shape (N,), not divided by its
            %     target length (str, default "mean").
            %   zero_infinity: Set infinite losses (a target too long for its input) and their gradients to zero (bool,
            %     default false).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('ctc_loss', varargin{:});
        end

        function varargout = selective_scan(obj, varargin)
            %SELECTIVE_SCAN  The Python method selective_scan (keywords: u, delta, A_log, B, C, D). The selective state-space scan of Mamba-1 over the sequence axis of `u`, with step sizes `delta`, the state matrix from `A_log`, input-dependent `B` and `C`, and the skip `D`. Returns a new tensor of u's shape.
            %   u: The input sequence, (..., length, dim) (int, required).
            %   delta: The step sizes, (..., length, dim), already positive (int, required).
            %   A_log: The log of minus the state matrix, (dim, state): A = -exp(A_log) (int, required).
            %   B: The input projections, (..., length, state), state 4, 8 or 16 (int, required).
            %   C: The output projections, (..., length, state) (int, required).
            %   D: The skip connection, dim values: D * u is added to the output (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('selective_scan', varargin{:});
        end

        function varargout = ssd_scan(obj, varargin)
            %SSD_SCAN  The Python method ssd_scan (keywords: input, dt, A_log, D). The state-space duality scan of Mamba-2 over the sequence axis of x, with step sizes `dt`, the decay from `A_log` and the skip `D`. Returns a new (..., length, heads * 64) tensor, y + D x.
            %   input: The packed inputs, (..., length, heads * 64 + 256): each row holds 64 values per head, then the
            %     128 B and the 128 C states the heads share (int, required).
            %   dt: The step sizes, (..., length, heads), already positive (for example after softplus) (int, required).
            %   A_log: The log of minus each head's decay, heads values: A = -exp(A_log) (int, required).
            %   D: Each head's skip connection, heads values (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('ssd_scan', varargin{:});
        end

        function varargout = trapezoid_scan(obj, varargin)
            %TRAPEZOID_SCAN  The Python method trapezoid_scan (keywords: v, k, q, dt, A, trap, D, heads). The trapezoidal state-space scan of Mamba-3 over the sequence axis, from values `v`, keys `k`, queries `q`, step sizes `dt`, the decay `A`, the trapezoid weights `trap` and the skip `D`, with `heads` heads. Returns a new tensor.
            %   v: The values, (..., length, heads * P) (int, required).
            %   k: The keys (the input projections), (..., length, heads * N) (int, required).
            %   q: The queries (the output projections), (..., length, heads * N) (int, required).
            %   dt: The step sizes, (..., length, heads) (int, required).
            %   A: The decay of each step and head, (..., length, heads) (int, required).
            %   trap: The trapezoid weights of each step and head, (..., length, heads) (int, required).
            %   D: Each head's skip connection, heads values (int, required).
            %   heads: The number of heads, at least 1; it divides the widths of v, k and q (int, required).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('trapezoid_scan', varargin{:});
        end

        function varargout = nn_conv(obj, varargin)
            %NN_CONV  The Python method nn_conv (keywords: x, src, dst, weight, aggr, root_weight, bias). An edge-conditioned graph convolution (NNConv): each edge from `src` to `dst` carries a matrix from `weight`, the messages are aggregated at the target by `aggr`, and an optional root weight and bias are added. Returns a new tensor of node features.
            %   x: The node features (nodes, in), or a pair (x_src, x_dst) of source and target node features for a
            %     bipartite graph (int|list, required).
            %   src: The source node of each edge, an ids tensor of E values (int, required).
            %   dst: The target node of each edge, an ids tensor of E values (int, required).
            %   weight: Each edge's (in, out) matrix W_e, as an (E, in, out) or (E, in * out) tensor: the output of the
            %     edge network you computed from the edge features (int, required).
            %   aggr: How a node combines its incoming messages x_src @ W_e: 'add' (or 'sum'), 'mean' or 'max'; any
            %     other word raises (str, default "add").
            %   root_weight: An (in, out) weight of the node's own features, x_i @ root_weight added to its aggregate;
            %     None adds none (int|None, default null).
            %   bias: An optional bias tensor of this session, added to the result; None adds none (int|None, default
            %     null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('nn_conv', varargin{:});
        end

        function varargout = dmpnn(obj, varargin)
            %DMPNN  The Python method dmpnn (keywords: atom_features, bond_features, src, dst, rev, batch, num_molecules, W_i, W_h, W_o, b_o, b_i, b_h, depth, activation, aggregation, aggregation_norm, atom_messages, undirected, dropout, training, seed, counter, ffn, ffn_activation, V_d, W_d, b_d, X_d, batch_norm, ffn_dropout, bn_weight, bn_bias, bn_running_mean, bn_running_var, bn_momentum, bn_eps). A directed message-passing neural network (as Chemprop's) over molecules: bond messages from the atom and bond features are updated for `depth` steps with `W_h`, read out per atom with `W_o` and aggregated per molecule by `aggregation`. Returns a new tensor with one row per molecule.
            %   atom_features: The atom features V, (atoms, atom feature width), every molecule's atoms in one tensor
            %     (int, required).
            %   bond_features: The directed bond features E, (bonds, bond feature width), one row per directed bond
            %     (int, required).
            %   src: The source atom of each directed bond, an ids tensor (int, required).
            %   dst: The target atom of each directed bond, an ids tensor (int, required).
            %   rev: The reverse of each directed bond (the bond from dst to src), an ids tensor; None only with
            %     atom_messages=True and undirected=False, which do not use it (int|None, required).
            %   batch: The molecule of each atom, an ids tensor of values in [0, num_molecules) (int, required).
            %   num_molecules: The number of molecules, at least 1: the result has one row per molecule (int, required).
            %   W_i: The input layer's weight, (in, hidden), applied to [V[src], E] (bond messages) or V[src] (atom
            %     messages) (int, required).
            %   W_h: The message update's weight, (hidden, hidden) (atom messages: (hidden + bond feature width,
            %     hidden)) (int, required).
            %   W_o: The output layer's weight, (atom feature width + hidden, hidden), applied to [V, M_v] (int,
            %     required).
            %   b_o: The output layer's bias, (1, hidden) (int, required).
            %   b_i: The input layer's optional bias, (1, hidden); None adds none (chemprop's bias=False) (int|None,
            %     default null).
            %   b_h: The message update's optional bias, (1, hidden); None adds none (int|None, default null).
            %   depth: The number of message-passing steps, at least 1 (depth - 1 updates after the input layer) (int,
            %     default 3).
            %   activation: The activation: 'relu', 'leakyrelu', 'tanh', 'elu', 'selu', 'silu' ('swish'), 'gelu' or
            %     'sigmoid'; 'prelu' raises (str, default "relu").
            %   aggregation: How a molecule combines its atoms' vectors: 'mean', 'sum' or 'norm' (the sum divided by
            %     aggregation_norm) (str, default "mean").
            %   aggregation_norm: The divisor of the 'norm' aggregation, positive (float, default 100.0).
            %   atom_messages: Pass messages between atoms (chemprop's AtomMessagePassing) instead of between bonds
            %     (bool, default false).
            %   undirected: Average each bond's message with its reverse's at every step (bool, default false).
            %   dropout: The message passing's dropout probability, in [0, 1); it applies only with training=True
            %     (float, default 0.0).
            %   training: Apply dropout, with the mask of seed and counter (another at every call with neither given;
            %     with a seed, use a new counter every step); False applies none (bool, default false).
            %   seed: The seed of the random draws; the same seed and counter give the same draws on every device. With
            %     no seed and no counter each call takes the session's next draws: they differ from call to call and are
            %     the same on every run and every device. Pass a seed for a chosen stream; a counter alone uses seed 0.
            %     Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ
            %     in a reproducible sequence (int|None|estimator, default null).
            %   counter: The draw counter: with the same seed, another counter gives fresh draws and the same counter
            %     repeats them; None with a seed is 0 (int|None, default null).
            %   ffn: The feed-forward head as (weight, bias) pairs, weights (in, out): a linear layer, then activation,
            %     dropout and a linear layer for each further pair (chemprop's default head is two pairs); empty returns
            %     the fingerprints (list, default []).
            %   ffn_activation: The head's activation, one of activation's words; None uses activation (str|None,
            %     default null).
            %   V_d: Optional atom descriptors, (atoms, descriptor width), joined to each atom's vector after the output
            %     layer; needs W_d and b_d (int|None, default null).
            %   W_d: The atom-descriptor layer's weight, (hidden + descriptor width, hidden); only with V_d (int|None,
            %     default null).
            %   b_d: The atom-descriptor layer's bias, (1, hidden); only with V_d (int|None, default null).
            %   X_d: Optional molecule descriptors, (num_molecules, width), joined to each fingerprint before the head
            %     (int|None, default null).
            %   batch_norm: Batch-normalize each fingerprint after the readout and before X_d is joined, as chemprop's
            %     MPNN(batch_norm=True) (torch.nn.BatchNorm1d over the hidden width): with training=True the batch's
            %     statistics are used and bn_running_mean and bn_running_var updated in place, else the running ones.
            %     Needs bn_weight, bn_bias, bn_running_mean and bn_running_var (bool, default false).
            %   ffn_dropout: The head's dropout probability, in [0, 1); None uses dropout (float|None, default null).
            %   bn_weight: With batch_norm=True: the per-channel scale applied after normalizing, one value per hidden
            %     unit (W_o's width) (int|None, default null).
            %   bn_bias: With batch_norm=True: the per-channel shift added after scaling, one value per hidden unit
            %     (int|None, default null).
            %   bn_running_mean: With batch_norm=True: the running mean, one value per hidden unit, a state tensor made
            %     with state (updated in place with training=True) (int|None, default null).
            %   bn_running_var: With batch_norm=True: the running variance, one value per hidden unit, a state tensor
            %     made with state; updated in place with the unbiased batch variance when training (int|None, default
            %     null).
            %   bn_momentum: The running statistics' update weight in [0, 1]: running = (1 - bn_momentum) * running +
            %     bn_momentum * statistic (float, default 0.1).
            %   bn_eps: A small positive number added to the variance before its square root, for numerical stability
            %     (float, default 1e-05).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('dmpnn', varargin{:});
        end

        function varargout = mesh_block(obj, varargin)
            %MESH_BLOCK  The Python method mesh_block (keywords: grid_nodes, mesh_nodes, grid2mesh, mesh, mesh2grid, weights, activation, eps, gnn_msg_steps). An encode-process-decode mesh graph network step (as GraphCast's): grid node features are encoded onto the mesh through `grid2mesh`, processed by `gnn_msg_steps` message-passing steps on `mesh`, and decoded back to the grid through `mesh2grid`, with the given weights. Returns a new tensor of grid node features.
            %   grid_nodes: The grid node features, (grid nodes, width) (int, required).
            %   mesh_nodes: The mesh node features, (mesh nodes, width) (int, required).
            %   grid2mesh: The grid-to-mesh edges as a (features, src, dst) triple: an edge feature tensor and the ids
            %     tensors of each edge's grid source and mesh target (list, required).
            %   mesh: The mesh-to-mesh edges as a (features, src, dst) triple (list, required).
            %   mesh2grid: The mesh-to-grid edges as a (features, src, dst) triple (list, required).
            %   weights: The block's weight tensors in order: six per MLP (W1, b1, W2, b2, layer-norm weight, layer-norm
            %     bias) for the five embedders, the three grid-to-mesh MLPs, two per processor step and the two
            %     mesh-to-grid MLPs, then the output MLP's W1, b1, W2 and b2; weights (in, out) (list, required).
            %   activation: The MLPs' activation: 'swish' ('silu'), 'relu', 'leakyrelu', 'tanh', 'elu', 'selu', 'gelu'
            %     or 'sigmoid'; 'prelu' raises (str, default "swish").
            %   eps: A small positive number added to the variance before its square root, for numerical stability
            %     (float, default 1e-05).
            %   gnn_msg_steps: The number of mesh processor steps, at least 1; None works it out from the number of
            %     weights (int|None, default null).
            %   Returns result: The new tensor, held by this session.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('mesh_block', varargin{:});
        end
    end
end
