classdef LogisticRegression < mojolearn.Model
%LOGISTICREGRESSION  Logistic regression classifier, solved by a quasi-Newton method.
%
%   m = mojolearn.LogisticRegression(Name, Value, ...) makes an unfitted model (the constructor's checks run now, in the core);
%   m.fit(X, y, ...) fits it in place; m.apply_method(method, ...) reaches any method by its Python name.
%   X may be a table of numeric and logical variables (a cell of numbers is read as its numbers; a text or categorical variable is refused).
%
%   Parameters (name-value; [] is Python's None):
%     penalty: The regularization term. The default, 'deprecated', takes it from l1_ratio and C as scikit-learn does: l1_ratio=0 an 'l2' penalty, l1_ratio=1 'l1', any other l1_ratio 'elasticnet', and C=inf none. 'l1', 'l2', 'elasticnet' and None name it directly. As in scikit-learn an 'l1' penalty needs solver='saga' or 'liblinear' and an 'elasticnet' one solver='saga', or either solver=None; 'liblinear' takes two classes only (str|None, default "deprecated").
%     C: Inverse regularization strength, > 0; otherwise `ValueError` (float, default 1.0).
%     l1_ratio: The elastic-net mixing, in [0, 1]: 0 a pure l2 penalty, 1 a pure l1 penalty, between them both. With the default penalty it chooses the penalty; with penalty='elasticnet' it is required; with penalty 'l1', 'l2' or None it is not read (float|None, default 0.0).
%     dual: True asks for the dual formulation, which as in scikit-learn only solver='liblinear' with the l2 penalty takes. The primal and the dual problem have the same solution, so the fitted model is the same either way (bool, default false).
%     tol: Convergence tolerance (float, default 0.0001).
%     fit_intercept: Whether to fit an intercept. The 'liblinear' solver alone penalizes it (see `intercept_scaling`) (bool, default true).
%     intercept_scaling: Read by the 'liblinear' solver only, with `fit_intercept`: the intercept is this number, s, times the weight of a column added to X whose every value is s, a weight penalized as the others, so a larger s penalizes the intercept less; it must then be above 0. With any other solver it has no effect, as in scikit-learn (float, default 1).
%     class_weight: Weights per class: row i of class c has its loss multiplied by class_weight[c]; 'balanced' uses n_samples / (n_classes * count(c)) (dict|str|None, default null).
%     random_state: The seed of the order in which 'sag' and 'saga' visit the rows; None is 0. The other solvers draw no random numbers. Also takes a `RandomStream`: each fit draws its next seed from the stream, so repeated fits differ in a reproducible sequence, and inside a search, a cross-validation function or a meta-estimator every fit draws its own seed (an integer gives every fit the same seed). IterativeImputer, the conformal classes and the causal estimators give every fit of their estimator within one of their calls the same seed, as the per-step and per-fold copies of the libraries they follow each start from a copy of the generator; a Bagging sets its members' seeds from its own (int|None|estimator, default null).
%     solver: How the model is fitted, and with it which penalties the fit takes, as in scikit-learn. None, which scikit-learn does not have, leaves the choice to the library, for every penalty: L-BFGS, or OWL-QN, its form for an l1 part, without a penalty on the intercept. 'lbfgs' (the default), for the l2 penalty or none: L-BFGS with 5 stored updates (scikit-learn's keeps 10). 'newton-cg', for the same penalties: Newton's method, each step found by conjugate gradients on products with the Hessian, so nothing larger than the coefficients is stored. 'newton-cholesky', for the same penalties: Newton's method with the Hessian formed and factored, few and exact steps, at a memory cost of the square of n_features * n_classes (n_features for two classes); a step whose Hessian is singular to float32 is found by conjugate gradients. 'sag', for the same penalties, and 'saga', for every penalty: stochastic average gradient and its unbiased form, a step for one row after another in an order drawn from `random_state`; an iteration is one pass of n_samples steps, and the fit stops when a pass moves no coefficient by more than `tol` times the largest one (the intercept is not part of the test, as in scikit-learn). The steps follow one another, so on a GPU they are slower than the other solvers', and a sparse X is read a row at a time but every step updates all the coefficients. 'liblinear', for the l1 or the l2 penalty and two classes, names scikit-learn's solver of those penalties: the solution is the penalized objective's one minimizer, which this library finds by L-BFGS, or OWL-QN, its form for the l1 penalty. As in scikit-learn 'liblinear' penalizes the intercept with the coefficients (see `intercept_scaling`), so its solution differs from the others' where an intercept is fitted; the others do not penalize it (str|None, default "lbfgs").
%     max_iter: Maximum number of solver iterations; with 'sag' and 'saga' an iteration is one pass of n_samples steps, and a fit that reaches it warns (int, default 100).
%     verbose: Accepted for scikit-learn compatibility; nothing is printed (int, default 0).
%     warm_start: When True, fit starts from the previous fit's coefficients and intercept (the intercept starts at zero when the previous fit had none); a refit with a different number of features or classes raises `ValueError`. Otherwise, or before the first fit, it starts from zeros (bool, default false).
%     n_jobs: Accepted for scikit-learn compatibility; the fit's own parallel kernels use the device (int|None, default null).
%     linesearch_max_iter: A Mojolearn parameter scikit-learn does not have (cuML's): the maximum number of line-search steps per iteration. 'sag' and 'saga' search no line and do not read it (int, default 50).
%     store_history: A Mojolearn parameter scikit-learn does not have: when True, fit keeps one row per solver iteration in `history_`. With False (the default) nothing is kept and the fit does no extra work (bool, default false).
%     numeric_mode: The numeric mode for this estimator; None uses the process default (see `mojolearn.set_numeric_mode`) (str|None, default null). Kernels exist for: identical, fast.
%     device: Where the model is fitted and predicts: None uses this installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU installation (str|None, default null). Kernels exist for: cpu, gpu; the loaded library runs one column (mojolearn.Model.column()).
%     devices: Distinct GPU indices to spread this estimator's fit and predictions over (the first the root); None runs on one device. The answers are the one-device answers. A CPU library does not read it (list|tuple|None, default null).
%   Methods: sparsify, densify, decision_function, predict_log_proba
%   Fitted attributes (properties): coef_, intercept_, n_iter_, objective_, retcode_, history_, classes_, n_features_in_, input_copied_
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.

    properties (Dependent)
        coef_  % Coefficients: one row for two classes, one row per class (in `classes_` order) for more.
        intercept_  % Intercepts; zeros when `fit_intercept` is False.
        n_iter_  % The number of solver iterations run.
        objective_  % The final value of the minimized objective.
        retcode_  % The solver's return code: 0 converged, 1 numeric error, 2 line search failed, 3 maximum iterations reached, 4 invalid arguments.
        history_  % With `store_history=True`, one row per solver iteration (n_iter_ rows) and four columns: the objective after the iteration, the gradient norm the convergence test compares with tol (the largest absolute value of the gradient, of the pseudo-gradient with an l1 penalty), the accepted line-search step, and the number of objective evaluations the line search made. With 'sag' and 'saga' an iteration is a pass over the rows, the step is the one size every step has and the last column is 1: the objective is evaluated once a pass, for the history alone. None when `store_history` is False.
        classes_  % The sorted class labels.
        n_features_in_  % The number of features seen in `fit`.
        input_copied_  % Whether `fit` had to copy `X` to float32 C order.
    end

    methods
        function obj = LogisticRegression(varargin)
            obj@mojolearn.Model('LogisticRegression', varargin{:});
        end

        function v = get.coef_(obj), v = obj.attribute('coef_'); end
        function v = get.intercept_(obj), v = obj.attribute('intercept_'); end
        function v = get.n_iter_(obj), v = obj.attribute('n_iter_'); end
        function v = get.objective_(obj), v = obj.attribute('objective_'); end
        function v = get.retcode_(obj), v = obj.attribute('retcode_'); end
        function v = get.history_(obj), v = obj.attribute('history_'); end
        function v = get.classes_(obj), v = obj.attribute('classes_'); end
        function v = get.n_features_in_(obj), v = obj.attribute('n_features_in_'); end
        function v = get.input_copied_(obj), v = obj.attribute('input_copied_'); end

        function varargout = sparsify(obj, varargin)
            %SPARSIFY  The Python method sparsify. Make `coef_` a sparse matrix in CSR form (data, indices, indptr, shape), its zeros left out: smaller where an l1 penalty made more than half of the coefficients zero. Every prediction stays the same, and a fit makes `coef_` dense again. Returns the estimator. Raises NotFittedError before fit.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('sparsify', varargin{:});
        end

        function varargout = densify(obj, varargin)
            %DENSIFY  The Python method densify. Make `coef_` a dense array again after `sparsify`; nothing otherwise. Returns the estimator. Raises NotFittedError before fit.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('densify', varargin{:});
        end

        function varargout = decision_function(obj, varargin)
            %DECISION_FUNCTION  The Python method decision_function. The linear score of each row of `X`: X times coef_ transposed plus intercept_, float32. With two classes it is one value per row, the log-odds of classes_[1]; with more classes it has one column per class in the order of classes_, the largest for the predicted class. Raises NotFittedError before fit.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('decision_function', varargin{:});
        end

        function varargout = predict_log_proba(obj, varargin)
            %PREDICT_LOG_PROBA  The Python method predict_log_proba. The logarithm of predict_proba; -inf where a probability is exactly 0.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('predict_log_proba', varargin{:});
        end
    end
end
