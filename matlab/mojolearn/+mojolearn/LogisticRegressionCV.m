classdef LogisticRegressionCV < mojolearn.Model
%LOGISTICREGRESSIONCV  Logistic regression with the regularization chosen by cross-validation.
%
%   m = mojolearn.LogisticRegressionCV(Name, Value, ...) makes an unfitted model (the constructor's checks run now, in the core);
%   m.fit(X, y, ...) fits it in place; m.apply_method(method, ...) reaches any method by its Python name.
%   X may be a table of numeric and logical variables (a cell of numbers is read as its numbers; a text or categorical variable is refused).
%
%   Parameters (name-value; [] is Python's None):
%     Cs: An int m: m values of C log-spaced in [1e-4, 1e4]; or the values themselves (int|array, default 10).
%     l1_ratios: The elastic-net ratios to search, each in [0, 1]: 0 the l2 penalty, 1 the l1 penalty, a value between them a mix of the two; with an l1 part coefficients can be exactly 0. Every fold is fitted at each C and each ratio, and the pair with the best sum of scores is chosen, of equal ones the first (by the C's place in `Cs`, then the ratio's). The default, 'warn' (scikit-learn 1.9's), and None fit the l2 penalty alone, and the fitted tables then have no ratio axis. As in scikit-learn a list with a ratio above 0 needs solver='saga', or, for a list of ones, 'liblinear' (str|array|None, default "warn").
%     fit_intercept: Whether to fit an intercept (bool, default true).
%     cv: None: 5 stratified folds; an int: that many; also one of mojolearn's splitters or a list of (train, test) index pairs (int|estimator|None, default null).
%     dual: True asks for the dual formulation, which as in scikit-learn only solver='liblinear' with the l2 penalty takes (leave `l1_ratios` out, or pass penalty='l2'). The primal and the dual problem have the same solution, so the fitted model is the same either way (bool, default false).
%     penalty: The default, 'deprecated' (scikit-learn 1.9's): the penalty follows `l1_ratios`. 'l2' and 'l1' fit every path with that penalty, whatever `l1_ratios` holds; 'elasticnet' needs `l1_ratios`. As in scikit-learn 'l1' needs solver='saga' or 'liblinear', 'elasticnet' solver='saga' (str, default "deprecated").
%     scoring: The name of the scorer that scores each fold's held-out rows and chooses C and the ratio ('accuracy', 'neg_log_loss', 'neg_brier_score', 'balanced_accuracy', 'f1_macro', 'roc_auc', 'roc_auc_ovr', ...). `score` answers it too. The default, 'warn' (scikit-learn 1.9's), and None are the accuracy. A regression scorer ('r2', 'neg_mean_absolute_error', ...) compares the predicted labels with the true ones as numbers, as in scikit-learn. In the folds a scorer of a positive class reads the second of two classes; `score` reads the label 1, as scikit-learn's do. Sample weights are handed to the scorer; one that takes none raises TypeError with them (str|None, default "warn").
%     solver: How every model is fitted, and with it which penalties the fit takes, as in scikit-learn. 'lbfgs' (the default), for the l2 penalty: L-BFGS. 'newton-cg' and 'newton-cholesky', for the l2 penalty: Newton's method, its steps found by conjugate gradients on products with the Hessian or by the Hessian's Cholesky factor (see LogisticRegression). 'sag', for the l2 penalty, and 'saga', for any `l1_ratios`: stochastic average gradient and its unbiased form, a step for one row after another in an order drawn from `random_state` (see LogisticRegression); a fold's fit draws from the fold's training rows. 'liblinear', for the l1 or the l2 penalty and two classes, names scikit-learn's solver of those penalties: the solution is the penalized objective's one minimizer, which this library finds by L-BFGS, or OWL-QN, its form for the l1 penalty. As in scikit-learn 'liblinear' penalizes the intercept with the coefficients, so its solution differs from the others' where an intercept is fitted; the others do not penalize it (str, default "lbfgs").
%     tol: The stopping tolerance (float, default 0.0001).
%     max_iter: Maximum number of solver iterations per fit; with 'sag' and 'saga' an iteration is one pass of n_samples steps, and a fold's or the last fit that reaches it warns (int, default 100).
%     class_weight: Weights per class; 'balanced' weighs classes inversely to their frequency (dict|str|None, default null).
%     n_jobs: Accepted for scikit-learn compatibility; ignored (int|None, default null).
%     verbose: Accepted for scikit-learn compatibility; ignored (int, default 0).
%     refit: True (the default): the C and the elastic-net ratio of the best mean score over the folds are chosen and the model is fitted again on all rows with them. False: no final fit; `coef_` and `intercept_` are the average over the folds of each fold's own fit at that fold's best pair, and `C_` and `l1_ratio_` are the averages of those values (bool, default true).
%     intercept_scaling: Read by the 'liblinear' solver only, with `fit_intercept`: the intercept is this number, s, times the weight of a column added to X whose every value is s, a weight penalized as the others, so a larger s penalizes the intercept less; it must then be above 0. With any other solver it has no effect, as in scikit-learn (float, default 1.0).
%     random_state: The seed of the order in which 'sag' and 'saga' visit the rows; None is 0. The other solvers draw no random numbers. Also takes a `RandomStream`: each fit draws its next seed from the stream, so repeated fits differ in a reproducible sequence, and inside a search, a cross-validation function or a meta-estimator every fit draws its own seed (an integer gives every fit the same seed). IterativeImputer, the conformal classes and the causal estimators give every fit of their estimator within one of their calls the same seed, as the per-step and per-fold copies of the libraries they follow each start from a copy of the generator; a Bagging sets its members' seeds from its own (int|None|estimator, default null).
%     use_legacy_attributes: The layout of five fitted attributes. The default, 'warn' (scikit-learn 1.9's), and True: `C_` and `l1_ratio_` hold their value once per row of `coef_` (`l1_ratio_` is None without an `l1_ratios` list), `scores_` and `coefs_paths_` are dicts keyed by class label and `n_iter_` has shape (1, n_folds, n_cs); with an `l1_ratios` list these three have one more axis, the ratios, after the Cs. False, scikit-learn 1.10's default: `C_` and `l1_ratio_` are floats, `scores_` and `n_iter_` have shape (n_folds, n_l1_ratios, n_cs) and `coefs_paths_` (n_folds, n_l1_ratios, n_cs, n_classes, n_dof), with one row in place of n_classes for two classes. The model is the same (str|bool, default "warn").
%     numeric_mode: The numeric mode for this estimator; None uses the process default (see `mojolearn.set_numeric_mode`) (str|None, default null). Kernels exist for: identical, fast.
%     device: Where the model is fitted and predicts: None uses this installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU installation (str|None, default null). Kernels exist for: cpu, gpu; the loaded library runs one column (mojolearn.Model.column()).
%   Methods: decision_function, sparsify, densify, predict_log_proba
%   Fitted attributes (properties): coef_, intercept_, C_, n_iter_, classes_, n_features_in_, scores_, coefs_paths_, Cs_, l1_ratio_, l1_ratios_
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.

    properties (Dependent)
        coef_  % Coefficients: one row for two classes, one row per class for more.
        intercept_  % Intercepts, one per row of `coef_`.
        C_  % The chosen C (the Cs entry nearest the best), once per row of `coef_`; one float in scikit-learn 1.10's layout (use_legacy_attributes=False).
        n_iter_  % The number of iterations of each fold's fit at each C, shape (1, n_folds, n_cs), with an `l1_ratios` list (1, n_folds, n_cs, n_l1_ratios), or (n_folds, n_l1_ratios, n_cs) in scikit-learn 1.10's layout (use_legacy_attributes=False).
        classes_  % The sorted class labels.
        n_features_in_  % The number of features seen in `fit`.
        scores_  % The held-out score of each fold and C, the accuracy or the `scoring`'s (one table every class label shares; Python: {class label: that table}, the first label left out for two classes), with an `l1_ratios` list of shape (n_folds, n_cs, n_l1_ratios); with use_legacy_attributes=False one array of shape (n_folds, n_l1_ratios, n_cs).
        coefs_paths_  % The coefficients fitted on each fold for each C: {class label: array of shape (n_folds, n_cs, n_features + 1)} (n_features without an intercept, the intercept last), with an `l1_ratios` list (n_folds, n_cs, n_l1_ratios, n_features + 1), only the second label for two classes; with use_legacy_attributes=False one array of shape (n_folds, n_l1_ratios, n_cs, n_classes, n_features + 1), with one row in place of n_classes for two classes.
        Cs_  % The grid of C values searched.
        l1_ratio_  % The chosen elastic-net ratio, once per row of `coef_`; None without an `l1_ratios` list (scikit-learn holds an array of None there). After a fit with refit=False the average over the folds of each fold's own best ratio: 0.0 for the l2 penalty, 1.0 for the l1 penalty (scikit-learn 1.9.1 answers 0.0 there). With use_legacy_attributes=False one float.
        l1_ratios_  % The elastic-net ratios searched, `l1_ratios` as given; None without a list (scikit-learn holds an array of None there).
    end

    methods
        function obj = LogisticRegressionCV(varargin)
            obj@mojolearn.Model('LogisticRegressionCV', varargin{:});
        end

        function v = get.coef_(obj), v = obj.attribute('coef_'); end
        function v = get.intercept_(obj), v = obj.attribute('intercept_'); end
        function v = get.C_(obj), v = obj.attribute('C_'); end
        function v = get.n_iter_(obj), v = obj.attribute('n_iter_'); end
        function v = get.classes_(obj), v = obj.attribute('classes_'); end
        function v = get.n_features_in_(obj), v = obj.attribute('n_features_in_'); end
        function v = get.scores_(obj), v = obj.attribute('scores_'); end
        function v = get.coefs_paths_(obj), v = obj.attribute('coefs_paths_'); end
        function v = get.Cs_(obj), v = obj.attribute('Cs_'); end
        function v = get.l1_ratio_(obj), v = obj.attribute('l1_ratio_'); end
        function v = get.l1_ratios_(obj), v = obj.attribute('l1_ratios_'); end

        function varargout = decision_function(obj, varargin)
            %DECISION_FUNCTION  The Python method decision_function.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('decision_function', varargin{:});
        end

        function varargout = sparsify(obj, varargin)
            %SPARSIFY  The Python method sparsify. Make `coef_` a sparse matrix in CSR form (data, indices, indptr, shape), its zeros left out: smaller where an l1 penalty made more than half of the coefficients zero. Every prediction stays the same, and a fit makes `coef_` dense again. Returns the estimator. Raises NotFittedError before fit.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('sparsify', varargin{:});
        end

        function varargout = densify(obj, varargin)
            %DENSIFY  The Python method densify. Make `coef_` a dense array again after `sparsify`; nothing otherwise. Returns the estimator. Raises NotFittedError before fit.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('densify', varargin{:});
        end

        function varargout = predict_log_proba(obj, varargin)
            %PREDICT_LOG_PROBA  The Python method predict_log_proba. The logarithm of predict_proba; -inf where a probability is exactly 0.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('predict_log_proba', varargin{:});
        end
    end
end
