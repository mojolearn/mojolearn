classdef NuSVC < mojolearn.Model
%NUSVC  Nu-support vector classification: SVC with nu, a bound on the fraction of margin errors, in the place of C.
%
%   m = mojolearn.NuSVC(Name, Value, ...) makes an unfitted model (the constructor's checks run now, in the core);
%   m.fit(X, y, ...) fits it in place; m.apply_method(method, ...) reaches any method by its Python name.
%   X may be a table of numeric and logical variables (a cell of numbers is read as its numbers; a text or categorical variable is refused).
%
%   Parameters (name-value; [] is Python's None):
%     nu: An upper bound on the fraction of margin errors and a lower bound on the fraction of support vectors, in (0, 1]. A fit whose smaller class cannot carry nu / 2 of the pair's rows (or of their sample weights) raises "specified nu is infeasible". With probability=True, a pair in which one of the five internal folds is too small for nu gets one constant probability from its class counts (probA_ 0), as in scikit-learn (float, default 0.5).
%     kernel: The kernel: 'linear', 'poly', 'rbf', 'sigmoid', 'precomputed' (X is the kernel matrix), or 'tanimoto' / 'minmax' on fingerprint rows (bit-packed bytes for 'tanimoto', non-negative counts for 'minmax'; the n x n training kernel is evaluated once at fit) (str, default "rbf").
%     degree: Degree of the 'poly' kernel, an integer in [0, 32]. Ignored by the other kernels, as in scikit-learn (int, default 3).
%     gamma: Kernel coefficient: 'scale' (the default) is 1 / (n_features * X.var()), 'auto' is 1 / n_features, or a non-negative float (str|float, default "scale").
%     coef0: Independent term of the 'poly' and 'sigmoid' kernels. Ignored by the other kernels, as in scikit-learn (float, default 0.0).
%     shrinking: Accepted for scikit-learn compatibility; it has no effect here. scikit-learn's shrinking heuristic changes how fast its solver runs, not the optimum it stops at: either value gives the same solution within tol. This solver has no shrinking step (bool, default true).
%     probability: Fit Platt's sigmoid per class pair so that predict_proba is available (bool, default false).
%     tol: Tolerance of the stopping criterion, positive and finite: the solver stops once the gap of the maximal violating pair (scikit-learn's libsvm criterion) is below tol (float, default 0.001).
%     cache_size: The prediction buffer in MiB. In scikit-learn cache_size (default 200) is the training kernel cache; here it sets how many rows one prediction pass holds, so it never changes a result, and the larger default keeps prediction passes large (float, default 1024.0).
%     class_weight: Accepted for scikit-learn compatibility; it has no effect, as in scikit-learn: a class weight multiplies C, which the nu problem does not have. Pass sample_weight to weight rows (dict|str|None, default null).
%     verbose: Accepted for scikit-learn compatibility; nothing is printed and it does not change the result (bool, default false).
%     max_iter: A positive cap on the solver's iterations, or -1 for no limit (int, default -1).
%     decision_function_shape: 'ovr' (one column per class) or 'ovo' (one column per class pair) for decision_function (str, default "ovr").
%     break_ties: With 'ovr', predict by the argmax of the decision function instead of the vote (bool, default false).
%     random_state: Seed of probability's fold shuffle, an int in [0, 2**64); read only with probability=True. None uses a fixed seed (0), so an unseeded fit gives the same result every run (scikit-learn's None draws a new one). Also takes a `RandomStream`: each fit draws its next seed from the stream, so repeated fits differ in a reproducible sequence, and inside a search, a cross-validation function or a meta-estimator every fit draws its own seed (an integer gives every fit the same seed). IterativeImputer, the conformal classes and the causal estimators give every fit of their estimator within one of their calls the same seed, as the per-step and per-fold copies of the libraries they follow each start from a copy of the generator; a Bagging sets its members' seeds from its own (int|None|estimator, default null).
%     nochange_steps: Stop when the objective has not changed for this many steps (int, default 1000).
%     output_type: Only None is accepted: results are mojolearn Arrays (None, default null).
%     numeric_mode: The numeric mode for this estimator; None uses the process default (str|None, default null). Kernels exist for: identical, fast.
%     devices: Distinct GPU indices to spread this estimator's fit and predictions over (the first the root); None runs on one device. The answers are the one-device answers. A CPU library does not read it (list|tuple|None, default null).
%   Methods: decision_function, predict_log_proba
%   Fitted attributes (properties): classes_, support_, support_vectors_, dual_coef_, intercept_, coef_, n_support_, n_iter_, probA_, probB_, n_gamma, fit_status_, shape_fit_, class_weight_, n_features_in_
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.

    properties (Dependent)
        classes_  % The distinct labels, sorted ascending.
        support_  % Indices of the support vectors in the training data.
        support_vectors_  % The support vectors; under 'tanimoto' and 'minmax' the support rows of X as float32 (packed bytes as their values 0 to 255).
        dual_coef_  % Dual coefficients, in scikit-learn's layout.
        intercept_  % Intercepts of the decision functions.
        coef_  % Primal weights, only for kernel='linear'.
        n_support_  % Number of support vectors per class.
        n_iter_  % Inner SMO iterations per class pair.
        probA_  % Platt sigmoid slope per class pair, when probability=True.
        probB_  % Platt sigmoid offset per class pair, when probability=True.
        n_gamma  % The kernel coefficient the fit used (gamma='scale' and 'auto' resolved). Its core name is `_gamma`.
        fit_status_  % 1 when `max_iter` is positive and a class pair's solve stopped at it (scikit-learn's "solver terminated early"); 0 otherwise.
        shape_fit_  % The shape (n_samples, n_features) of the training X.
        class_weight_  % The weight of each class (in the order of classes_) multiplying C; 1.0 each when class_weight is None.
        n_features_in_  % Number of features seen during fit.
    end

    methods
        function obj = NuSVC(varargin)
            obj@mojolearn.Model('NuSVC', varargin{:});
        end

        function v = get.classes_(obj)
            v = obj.attribute('classes_');
        end

        function v = get.support_(obj)
            v = obj.attribute('support_');
        end

        function v = get.support_vectors_(obj)
            v = obj.attribute('support_vectors_');
        end

        function v = get.dual_coef_(obj)
            v = obj.attribute('dual_coef_');
        end

        function v = get.intercept_(obj)
            v = obj.attribute('intercept_');
        end

        function v = get.coef_(obj)
            v = obj.attribute('coef_');
        end

        function v = get.n_support_(obj)
            v = obj.attribute('n_support_');
        end

        function v = get.n_iter_(obj)
            v = obj.attribute('n_iter_');
        end

        function v = get.probA_(obj)
            v = obj.attribute('probA_');
        end

        function v = get.probB_(obj)
            v = obj.attribute('probB_');
        end

        function v = get.n_gamma(obj)
            v = obj.attribute('_gamma');
        end

        function v = get.fit_status_(obj)
            v = obj.attribute('fit_status_');
        end

        function v = get.shape_fit_(obj)
            v = obj.attribute('shape_fit_');
        end

        function v = get.class_weight_(obj)
            v = obj.attribute('class_weight_');
        end

        function v = get.n_features_in_(obj)
            v = obj.attribute('n_features_in_');
        end

        function varargout = decision_function(obj, varargin)
            %DECISION_FUNCTION  The Python method decision_function. The signed distance of each row of `X` to the separating surfaces. With two classes: float32 of length n_samples, positive for classes_[1]. With more classes and decision_function_shape='ovr': float64 of shape (n_samples, n_classes), one column per class in the order of classes_, built from the one-vs-one decisions (each class's votes plus a bounded confidence term), the largest for the predicted class. With decision_function_shape='ovo': float32 of shape (n_samples, n_classes * (n_classes - 1) / 2), one column per pair of classes. Raises NotFittedError before fit.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('decision_function', varargin{:});
        end

        function varargout = predict_log_proba(obj, varargin)
            %PREDICT_LOG_PROBA  The Python method predict_log_proba. The natural log of predict_proba(X): float64 of shape (n_samples, n_classes), columns in the order of classes_. The method exists only when probability=True. Raises NotFittedError before fit.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('predict_log_proba', varargin{:});
        end
    end
end
