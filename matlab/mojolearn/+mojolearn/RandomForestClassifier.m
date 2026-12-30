classdef RandomForestClassifier < mojolearn.Model
%RANDOMFORESTCLASSIFIER  Random forest classifier with cuML's defaults.
%
%   m = mojolearn.RandomForestClassifier(Name, Value, ...) makes an unfitted model (the constructor's checks run now, in the core);
%   m.fit(X, y, ...) fits it in place; m.apply_method(method, ...) reaches any method by its Python name.
%   X may be a table of numeric and logical variables (a cell of numbers is read as its numbers; a text or categorical variable is refused).
%
%   Parameters (name-value; [] is Python's None):
%     n_estimators: Number of trees (int, default 100).
%     criterion: Split criterion; 'log_loss' is a second spelling of 'entropy' (str, default "gini").
%     max_depth: Maximum tree depth (int|None, default null).
%     min_samples_split: Minimum rows needed to split a node (int, default 2).
%     min_samples_leaf: Minimum rows in a leaf (int, default 1).
%     min_weight_fraction_leaf: Minimum fraction of the total sample weight (of all rows when no weights are given) required in each leaf, in [0.0, 0.5] (float, default 0.0).
%     max_features: Features considered per split: a name, a count in [1, n_features], a fraction in (0, 1], or None for all features (str|int|float|None, default "sqrt").
%     max_leaf_nodes: Grow each tree best-first to at most this many leaves: the node whose split most reduces impurity, scaled by its share of the tree's rows (of the tree's sample weight on a weighted fit), is split first (ties: the earlier node). None grows level by level without a leaf limit (int|None, default null).
%     min_impurity_decrease: Minimum impurity decrease required to split (float, default 0.0).
%     bootstrap: Sample rows with replacement for each tree (bool, default true).
%     oob_score: Compute the out-of-bag score during `fit`; requires `bootstrap=True` (bool, default false).
%     n_jobs: Accepted for scikit-learn compatibility; it does not change the result. The library decides how the fit is spread over the device or the cores, the same way whatever its value (int|None, default null).
%     random_state: Seed; None means 0. Also takes a `RandomStream`: each fit draws its next seed from the stream, so repeated fits differ in a reproducible sequence, and inside a search, a cross-validation function or a meta-estimator every fit draws its own seed (an integer gives every fit the same seed). IterativeImputer, the conformal classes and the causal estimators give every fit of their estimator within one of their calls the same seed, as the per-step and per-fold copies of the libraries they follow each start from a copy of the generator; a Bagging sets its members' seeds from its own (int|None|estimator, default null).
%     verbose: Accepted for scikit-learn compatibility; nothing is printed and it does not change the result (int, default 0).
%     warm_start: When True, reuse the solution of the previous call to fit and add more estimators to the ensemble: a fit grows n_estimators - len(estimators_) new trees and keeps the fitted ones; otherwise, or before the first fit, fit a whole new forest. Each tree's draws come from random_state and the tree's index, so a forest grown to n_estimators trees by warm fits holds the same trees as one fitted cold with that n_estimators and the same random_state. A smaller n_estimators raises ValueError and an unchanged one warns and fits no tree, as in scikit-learn; a refit on data with another number of features, classes or outputs raises ValueError. oob_score=True scores every tree; set for a refit that adds none, it is computed over the fitted trees (bool, default false).
%     class_weight: Per-class weights; for a 2-D `y`, a list of one dict per output or 'balanced' (each output's weights multiplied together) (str|dict|list|None, default null).
%     ccp_alpha: Complexity parameter of minimal cost-complexity pruning, applied to each tree after it is grown (the weakest split is collapsed into a leaf while its effective alpha is at most ccp_alpha). 0.0 prunes nothing. A fit on several outputs is pruned by the mean of the outputs' impurities. The out-of-bag score is of the pruned trees (float, default 0.0).
%     max_samples: Rows drawn per tree when bootstrap=True: None means as many as the fit has, an int is a count (at most the fit's rows), a float in (0, 1] is a fraction of the fit's rows. Given with bootstrap=False it raises ValueError (int|float|None, default null).
%     monotonic_cst: The monotonicity constraint to enforce on each feature, one value a feature, applied to every tree: 1 the predicted probability of the positive class may only rise with the feature, -1 only fall, 0 no constraint. None applies no constraint. Not supported for multiclass classification (more than two classes) or for a fit on several outputs. The children's values are compared in float32 (array|list|None, default null).
%     max_leaves: cuML's leaf cap on a level-order grower; -1 (or None) means unlimited (int, default -1).
%     n_bins: Number of per-feature quantile bins searched for splits (int, default 128).
%     n_streams: How many trees a GPU fit keeps in flight at once (cuML's parameter), at least 1. It changes the fit's speed and memory only: every tree is the same whatever its value, and a CPU fit spreads the trees over the cores (int, default 4).
%     max_batch_size: cuML's node batch size for the tree builder (int, default 4096).
%     device: Where the model is fitted and predicts (str|None, default null). Kernels exist for: cpu, gpu; the loaded library runs one column (mojolearn.Model.column()).
%     inference_engine: How `predict` reduces over trees (str, default "auto").
%     numeric_mode: Numeric mode for this estimator; None uses the package default (str|None, default null). Kernels exist for: identical, fast.
%     devices: Distinct GPU indices to spread this estimator's fit and predictions over (the first the root): the fit grows whole ranges of trees_per_shard trees on each device; predict and predict_proba deal the groves to the devices, with inference_engine='parallel_groves' (another engine's fold order is one device's and is refused with devices), from a copy of the fitted forest made once per fit and reused by every later call. None runs on one device. The answers are the one-device answers. A CPU library does not read it (list|tuple|None, default null).
%     trees_per_shard: With devices given: the trees each device task fits (whole global tree-ID ranges); None: 1 (int|None, default null).
%   Methods: apply, decision_path, predict_log_proba, staged_predict, predict_with_leaves
%   predict_log_proba: When the fitted `n_classes_per_output_` is not None (a fit on several outputs) the answer is a list of one array per output, output j's having `n_classes_per_output_[j]` columns; otherwise one array.
%   Fitted attributes (properties): n_trees, model_sha256, n_offsets, n_colid, n_quesval, n_left_child, n_leaves, n_n_node_samples, n_missing_go_to_left, n_outputs_, estimator_, estimators_samples_, estimators_, fit_loop_, inference_engine_, n_features_in_, feature_importances_, n_classes_, classes_, n_classes_per_output_, oob_score_, oob_decision_function_
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.

    properties (Dependent)
        n_trees  % Number of trees in the model.
        model_sha256  % SHA-256 hex digest of the model arrays' bytes, in save order: identifies the exact model used for a prediction.
        n_offsets  % Each tree's first node (trees + 1 values, int32). Its core name is `_offsets`.
        n_colid  % Each node's split feature (int32). Its core name is `_colid`.
        n_quesval  % Each node's split threshold (float32). Its core name is `_quesval`.
        n_left_child  % Each node's left child, the node index within its tree (int32; the right child is the next node; -1 for a leaf). Its core name is `_left_child`.
        n_leaves  % Each node's leaf values, nodes x outputs (float32). Its core name is `_leaves`.
        n_n_node_samples  % Each node's number of training samples (int32), bootstrap draws counted with their multiplicity: scikit-learn's `tree_.weighted_n_node_samples` of a fit without sample weights. After a fit whose sample_weight or class_weight enter the trees' sums (a fit without bootstrap): each node's summed sample weight, in the fit's integer weight units. Its core name is `_n_node_samples`.
        n_missing_go_to_left  % For each node, 1 when rows with a missing value (NaN) in the node's split feature go to its left child, else 0. Present when the training data held a missing value. A node that saw no missing value in training sends them to the child with more training rows. Its core name is `_missing_go_to_left`.
        n_outputs_  % The number of outputs of the fitted y: 1 for a 1-D y, else its columns.
        estimator_  % The unfitted decision tree, with its default settings, that the forest's trees are made from.
        estimators_samples_  % The rows each tree was grown on, one int array per tree: with bootstrap=True its draws, in draw order (repeats kept), else every row. Drawn again from the seed with the fit's own draw at the read. Raises AttributeError when sample or class weights chose the rows, since the fit does not keep the weights.
        estimators_  % The fitted trees, one fitted DecisionTreeClassifier per tree, each predicting as that tree does inside the forest.
        fit_loop_  % The number of trees the last fit's loop built and the time in milliseconds the loop took.
        inference_engine_  % The engine predict runs: 'sequential' or 'parallel_groves'.
        n_features_in_  % Number of features seen in `fit`.
        feature_importances_  % The impurity-based feature importances of the fitted forest, float32: each split's gain times the rows it saw, summed per feature, normalized per tree and over the forest.
        n_classes_  % Number of classes (a list, one count per output, for a fit on a 2-D `y`).
        classes_  % Class labels in sorted order (numbers by value, strings by code point).
        n_classes_per_output_  % The number of classes of each output column of a fit on a 2-D `y` (None for a 1-D `y`).
        oob_score_  % Out-of-bag score; present when `oob_score=True`.
        oob_decision_function_  % Out-of-bag class probabilities, `(n_samples, n_classes)` float64 (for a fit on a 2-D `y` of binary outputs, `(n_samples, 2 * n_outputs)`: scikit-learn's `(n_samples, 2, n_outputs)` array in C order); present when `oob_score=True`.
    end

    methods
        function obj = RandomForestClassifier(varargin)
            obj@mojolearn.Model('RandomForestClassifier', varargin{:});
        end

        function v = get.n_trees(obj)
            v = obj.attribute('n_trees');
        end

        function v = get.model_sha256(obj)
            v = obj.attribute('model_sha256');
        end

        function v = get.n_offsets(obj)
            v = obj.attribute('_offsets');
        end

        function v = get.n_colid(obj)
            v = obj.attribute('_colid');
        end

        function v = get.n_quesval(obj)
            v = obj.attribute('_quesval');
        end

        function v = get.n_left_child(obj)
            v = obj.attribute('_left_child');
        end

        function v = get.n_leaves(obj)
            v = obj.attribute('_leaves');
        end

        function v = get.n_n_node_samples(obj)
            v = obj.attribute('_n_node_samples');
        end

        function v = get.n_missing_go_to_left(obj)
            v = obj.attribute('_missing_go_to_left');
        end

        function v = get.n_outputs_(obj)
            v = obj.attribute('n_outputs_');
        end

        function v = get.estimator_(obj)
            v = obj.attribute('estimator_');
        end

        function v = get.estimators_samples_(obj)
            v = obj.attribute('estimators_samples_');
        end

        function v = get.estimators_(obj)
            v = obj.attribute('estimators_');
        end

        function v = get.fit_loop_(obj)
            v = obj.attribute('fit_loop_');
        end

        function v = get.inference_engine_(obj)
            v = obj.attribute('inference_engine_');
        end

        function v = get.n_features_in_(obj)
            v = obj.attribute('n_features_in_');
        end

        function v = get.feature_importances_(obj)
            v = obj.attribute('feature_importances_');
        end

        function v = get.n_classes_(obj)
            v = obj.attribute('n_classes_');
        end

        function v = get.classes_(obj)
            v = obj.attribute('classes_');
        end

        function v = get.n_classes_per_output_(obj)
            v = obj.attribute('n_classes_per_output_');
        end

        function v = get.oob_score_(obj)
            v = obj.attribute('oob_score_');
        end

        function v = get.oob_decision_function_(obj)
            v = obj.attribute('oob_decision_function_');
        end
    end

    methods (Static)
        function obj = from_arrays(varargin)
            %FROM_ARRAYS  Make a fitted RandomForestClassifier from its model arrays in the flat forest layout (the arrays its _offsets, _colid, _quesval, _left_child and _leaves attributes give, or another library's trees written in that layout), on the device chosen by device. predict, predict_proba and TreeExplainer give the same values as the RandomForestClassifier the arrays came from, on the CPU and on a GPU alike. A model file is read with load_model.
            obj = mojolearn.RandomForestClassifier(mojolearn.Model.construct_named('RandomForestClassifier.from_arrays', varargin));
        end
    end

    methods

        function varargout = apply(obj, varargin)
            %APPLY  The Python method apply. The leaf each row of X reaches in every tree: an int64 array of shape (n_samples, n_estimators), each value the leaf's node index within its tree (a position: counted from 1 where positions count from 1). X has the fit's n_features columns. Raises NotFittedError before fit.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('apply', varargin{:});
        end

        function varargout = decision_path(obj, varargin)
            %DECISION_PATH  The Python method decision_path. The nodes each row of X passes through in every tree: scikit-learn's indicator matrix of shape (n_samples, total nodes) in CSR form, `indptr` (n_samples + 1 row starts) and `indices` (the node columns each row passes, tree after tree, root first), with `n_nodes_ptr`, where tree t's nodes are columns n_nodes_ptr[t] to n_nodes_ptr[t + 1]. Raises before fit.
            %   Returns indptr: Row starts: row i's nodes are entries indptr[i] to indptr[i + 1] of indices (n_samples +
            %     1 values).
            %   Returns indices: The node columns each row passes, row after row.
            %   Returns n_nodes_ptr: Tree t's nodes are columns n_nodes_ptr[t] to n_nodes_ptr[t + 1] (n_estimators + 1
            %     values).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('decision_path', varargin{:});
        end

        function varargout = predict_log_proba(obj, varargin)
            %PREDICT_LOG_PROBA  The Python method predict_log_proba. The natural logarithm of predict_proba(X), float64 of the same shape; -inf where a probability is exactly 0. Raises before fit.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('predict_log_proba', varargin{:});
        end

        function varargout = staged_predict(obj, varargin)
            %STAGED_PREDICT  The Python method staged_predict. The ensemble's raw output after each number of trees: for every k from 1 to n_estimators, the mean of the first k trees' raw outputs for each row of X (the class vote fractions of a classifier, the values of a regressor). Returns a float32 array of shape (n_samples, n_estimators, n_outputs), flattened to (n_samples, n_estimators * n_outputs) through C. Raises NotFittedError before fit.
            %   Returns staged: The mean of the first k trees' raw outputs for every k, rows x (trees x outputs):
            %     Python's (rows, trees, outputs) array in the same order.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('staged_predict', varargin{:});
        end

        function varargout = predict_with_leaves(obj, varargin)
            %PREDICT_WITH_LEAVES  The Python method predict_with_leaves. The ensemble's mean raw output and every tree's leaf for the rows of X, in one pass: (prediction, leaves), prediction a float32 array of shape (n_samples, n_outputs) (a classifier's class vote fractions in the order of classes_, not decoded to labels) and leaves the int64 array apply gives. Raises NotFittedError before fit.
            %   Returns prediction: Ordered raw mean scores (undecoded class votes).
            %   Returns leaves: Leaf node indices, rows x trees, as `apply` returns them.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('predict_with_leaves', varargin{:});
        end
    end
end
