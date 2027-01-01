classdef SGDClassifier < mojolearn.Model
%SGDCLASSIFIER  Linear classifier fitted by stochastic gradient descent.
%
%   m = mojolearn.SGDClassifier(Name, Value, ...) makes an unfitted model (the constructor's checks run now, in the core);
%   m.fit(X, y, ...) fits it in place; m.apply_method(method, ...) reaches any method by its Python name.
%   X may be a table of numeric and logical variables (a cell of numbers is read as its numbers; a text or categorical variable is refused).
%
%   Parameters (name-value; [] is Python's None):
%     loss: The loss; 'log_loss' also gives `predict_proba`. The regression losses 'squared_error', 'huber', 'epsilon_insensitive' and 'squared_epsilon_insensitive' are fitted to the targets 1 and -1 (str, default "hinge").
%     penalty: The regularization term (str|None, default "l2").
%     alpha: The regularization strength (float, default 0.0001).
%     l1_ratio: The l1 share of the elastic-net penalty (float, default 0.15).
%     fit_intercept: Whether to fit an intercept (bool, default true).
%     max_iter: Maximum number of epochs (int, default 1000).
%     tol: The stopping tolerance; None never stops early (float|None, default 0.001).
%     shuffle: Whether to shuffle the rows each epoch (bool, default true).
%     verbose: Accepted for scikit-learn compatibility: nothing is printed, and the answer is the same at every value (int, default 0).
%     epsilon: The width of the insensitive zone of the losses 'epsilon_insensitive' and 'squared_epsilon_insensitive' and the threshold of 'huber'; the other losses have none (float, default 0.1).
%     n_jobs: Accepted for scikit-learn compatibility: the fit already uses every core or the device, and the answer is the same at every value (int|None, default null).
%     random_state: The seed of the row shuffle; None is seed 0. Also takes a `RandomStream`: each fit draws its next seed from the stream, so repeated fits differ in a reproducible sequence, and inside a search, a cross-validation function or a meta-estimator every fit draws its own seed (an integer gives every fit the same seed). IterativeImputer, the conformal classes and the causal estimators give every fit of their estimator within one of their calls the same seed, as the per-step and per-fold copies of the libraries they follow each start from a copy of the generator; a Bagging sets its members' seeds from its own (int|None|estimator, default null).
%     learning_rate: The learning-rate schedule (str, default "optimal").
%     eta0: The initial learning rate of the 'constant', 'invscaling' and 'adaptive' schedules (float, default 0.01).
%     power_t: The exponent of the 'invscaling' schedule (float, default 0.5).
%     early_stopping: When True, set `validation_fraction` of the training rows aside, score the model on them after every epoch, and stop when that score has not improved by at least `tol` for `n_iter_no_change` epochs in a row. The rows are drawn from `random_state`, keeping each class's share; the model never trains on them. The score is the accuracy (for more than two classes, of each class's one-vs-rest problem, which stops on its own). Not available with `partial_fit` (bool, default false).
%     validation_fraction: The share of the training rows set aside for early stopping (rounded up to a whole number of rows). Read only with `early_stopping=True` (float, default 0.1).
%     n_iter_no_change: Epochs without improvement (of the objective, or of the validation score with `early_stopping=True`) before stopping; at least 1 (int, default 5).
%     class_weight: Weights per class; 'balanced' uses n_samples / (n_classes * count(c)) (dict|str|None, default null).
%     warm_start: When True, fit starts from the previous fit's coef_ and intercept_ (where coef_init and intercept_init are not given); otherwise from zeros (bool, default false).
%     average: When True, `coef_` and `intercept_` are the averages of the weights over all updates; an int k starts averaging once k samples have been seen (the last weights are kept while fewer have). `partial_fit` continues both the averages and the last weights. With a minibatch each step's weights count for the rows it read. With an L1 penalty and `batch_size=0` each step's weights are averaged before the penalty truncates them (bool|int, default false).
%     batch_size: A Mojolearn parameter scikit-learn does not have: rows per step, 'auto' the fixed-order minibatch, 0 or None one row at a time, else that many rows (int|str|None, default "auto").
%     store_history: A Mojolearn parameter scikit-learn does not have: when True, fit keeps each epoch's mean objective in `history_`. With False (the default) nothing is kept and the fit does no extra work (bool, default false).
%     numeric_mode: The numeric mode for this estimator; None uses the process default (see `mojolearn.set_numeric_mode`) (str|None, default null). Kernels exist for: identical, fast.
%     device: Where the model is fitted and predicts: None uses this installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU installation (str|None, default null). Kernels exist for: cpu, gpu; the loaded library runs one column (mojolearn.Model.column()).
%   Methods: sparsify, densify, decision_function, predict_log_proba
%   Fitted attributes (properties): coef_, intercept_, n_iter_, history_, t_, fit_loop_, classes_, n_features_in_
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.

    properties (Dependent)
        coef_  % Coefficients: one row for two classes, one row per class for more.
        intercept_  % Intercepts, one per row of `coef_`.
        n_iter_  % The number of epochs run.
        history_  % With `store_history=True` and `tol` not None, one row per epoch holding the epoch's mean objective (the mean loss plus the penalty, the value the `tol` stopping test compares). With `early_stopping=True` the value is the epoch's validation score instead, which the test compares. SGDClassifier, Perceptron and PassiveAggressiveClassifier add a second column, the index in `classes_` of the class the row's one-vs-rest problem separates (each problem's rows in turn; one problem, for classes_[1], with two classes). None when `store_history` is False, when `tol` is None (the fit then computes no per-epoch objective) and after `partial_fit`.
        t_  % The number of weight updates performed.
        fit_loop_  % The epochs run and the fit loop's milliseconds.
        classes_  % The sorted class labels.
        n_features_in_  % The number of features seen in `fit`.
    end

    methods
        function obj = SGDClassifier(varargin)
            obj@mojolearn.Model('SGDClassifier', varargin{:});
        end

        function v = get.coef_(obj), v = obj.attribute('coef_'); end
        function v = get.intercept_(obj), v = obj.attribute('intercept_'); end
        function v = get.n_iter_(obj), v = obj.attribute('n_iter_'); end
        function v = get.history_(obj), v = obj.attribute('history_'); end
        function v = get.t_(obj), v = obj.attribute('t_'); end
        function v = get.fit_loop_(obj), v = obj.attribute('fit_loop_'); end
        function v = get.classes_(obj), v = obj.attribute('classes_'); end
        function v = get.n_features_in_(obj), v = obj.attribute('n_features_in_'); end

        function varargout = sparsify(obj, varargin)
            %SPARSIFY  The Python method sparsify. Make `coef_` a sparse matrix in CSR form (data, indices, indptr, shape), its zeros left out: smaller where an l1 penalty made more than half of the coefficients zero. Every prediction stays the same, and a fit makes `coef_` dense again. Returns the estimator. Raises NotFittedError before fit.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('sparsify', varargin{:});
        end

        function varargout = densify(obj, varargin)
            %DENSIFY  The Python method densify. Make `coef_` a dense array again after `sparsify`; nothing otherwise. Returns the estimator. Raises NotFittedError before fit.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('densify', varargin{:});
        end

        function varargout = decision_function(obj, varargin)
            %DECISION_FUNCTION  The Python method decision_function.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('decision_function', varargin{:});
        end

        function varargout = predict_log_proba(obj, varargin)
            %PREDICT_LOG_PROBA  The Python method predict_log_proba. The logarithm of predict_proba, computed in its stable form from the decision (log-sigmoid), so it stays finite where a float32 probability would round to 0. Available with loss='log_loss'.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('predict_log_proba', varargin{:});
        end
    end
end
