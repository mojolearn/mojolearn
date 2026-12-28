classdef GradientBoosting < mojolearn.Model
%GRADIENTBOOSTING  Gradient-boosted decision trees with CatBoost's GPU defaults.
%
%   m = mojolearn.GradientBoosting(Name, Value, ...) makes an unfitted model (the constructor's checks run now, in the core);
%   m.fit(X, y, ...) fits it in place; m.apply_method(method, ...) reaches any method by its Python name.
%   X may be a table: numeric and logical variables as numbers, cellstr, string and categorical variables as categories (cat_features).
%
%   Parameters (name-value; [] is Python's None):
%     loss: One of LOSSES (str, default "RMSE").
%     n_estimators: CatBoost's iterations; None is 1000 under SymmetricTree, else 100 (int|None, default null).
%     max_depth: CatBoost's depth (int|None, default 6).
%     learning_rate: None under SymmetricTree is CatBoost's GPU auto-selection (float|None, default null).
%     l2_leaf_reg: None takes the loss's CatBoost default: 3.0, and 0 for YetiRank (float|None, default null).
%     border_count: Quantization bins per numeric feature (int, default 128).
%     random_state: Random seed. Also takes a `RandomStream`: each fit draws its next seed from the stream, so repeated fits differ in a reproducible sequence, and inside a search, a cross-validation function or a meta-estimator every fit draws its own seed (an integer gives every fit the same seed). IterativeImputer, the conformal classes and the causal estimators give every fit of their estimator within one of their calls the same seed, as the per-step and per-fold copies of the libraries they follow each start from a copy of the generator; a Bagging sets its members' seeds from its own (int|estimator, default 0).
%     loss_alpha: Quantile level for Quantile and LogLinQuantile (default 0.5), Expectile's alpha. Refused with any other loss (float|None, default null).
%     loss_q: Lq's q. Refused with any other loss (float|None, default null).
%     loss_delta: Huber's delta. Refused with any other loss (float|None, default null).
%     loss_variance_power: Tweedie's variance power. Refused with any other loss (float|None, default null).
%     loss_border: Logloss's target threshold, default 0.5. Refused with any other loss (float|None, default null).
%     leaf_estimation_method: None lets the loss decide, as in CatBoost (str|None, default null).
%     leaf_estimation_iterations: None lets the loss decide (int|None, default null).
%     bootstrap_type: None under SymmetricTree is 'Bayesian' (CatBoost's GPU default) (str|None, default null).
%     bagging_temperature: Read by bootstrap_type='Bayesian' only (float, default 1.0).
%     subsample: Read by Bernoulli and Poisson only (default 0.66) (float|None, default null).
%     cat_features: Column indices of the categorical features. Their values may be numbers, text, bytes or missing values (None, NaN): each distinct value is one category, a missing value is a category of its own, and a value a predict meets that the fit did not see is an unseen category. X may then be an object, unicode or bytes array, a list of rows, a pandas DataFrame (object, string, category and Arrow-backed columns) or a pyarrow Table (array|tuple|None, default null). A position, counted from 1 as MATLAB counts (0 and negative values are refused).
%     one_hot_features: Column indices to one-hot encode (array|tuple|None, default null). A position, counted from 1 as MATLAB counts (0 and negative values are refused).
%     od_type: The overfitting detector (str|None, default null).
%     od_pvalue: IncToDec's threshold (float|None, default null).
%     od_wait: Iterations without a new best before stopping, default 20 (int|None, default null).
%     use_best_model: Truncate the fitted ensemble to the best held-out iteration (bool|None, default null).
%     best_model_min_trees: The truncation never keeps fewer than this many trees (int, default 1).
%     score_function: The split score (str|None, default null).
%     nan_mode: Where a NaN sorts against the borders (str, default "Min").
%     random_strength: CatBoost's score noise (float|None, default null).
%     use_pointwise_searcher: Grow with CatBoost's doc-parallel oblivious searcher (bool, default false).
%     boost_from_average: Start every row at the loss's optimal constant, stored as bias_ (bool|None, default null).
%     border_build_max_samples: Rows subsampled for the border search only (int, default 200000).
%     class_weights: One weight per class, multiplied into each row's weight (array|tuple|None, default null).
%     permutation_count: CatBoost's permutation_count (int|None, default null).
%     ctr_estimation_permutation_id: Which permutation estimates the CTRs (int|None, default null).
%     grow_policy: None chooses SymmetricTree, or Depthwise when a split constraint is set (str|None, default null).
%     max_leaves: The Lossguide leaf budget (CatBoost's default 31, cap 65536) (int|None, default null).
%     min_data_in_leaf: A leaf with fewer than this many rows is not split, as CatBoost's parameter reference states it. With bootstrap_type 'Bernoulli' or 'Poisson' the rows are those its tree drew, as in CatBoost's GPU training (int, default 1).
%     min_split_gain: Strict lower bound on a split's improvement in the selected score (float|None, default null).
%     min_child_hessian: Minimum weighted Hessian sum in each candidate child under a Newton score (NewtonL2, NewtonCosine); under a first-order score (Cosine, L2) the minimum summed sample weight, the row count when the rows are unweighted. Depthwise and Lossguide only (float|None, default null).
%     feature_fraction: Per-tree numeric feature subsampling in (0, 1] (float, default 1.0).
%     feature_border_type: How numeric borders are chosen (str, default "GreedyLogSum").
%     boosting_type: None under SymmetricTree is CatBoost's data-dependent GPU default (str|None, default null).
%     fold_len_multiplier: Ordered only: the fold growth factor, greater than 1 (float, default 2.0).
%     fold_permutation_block: Ordered only: the permutation block size (int|None, default null).
%     max_ctr_complexity: The largest number of features one feature combination may hold (int|None, default null).
%     monotone_constraints: Force the prediction to move in one direction with a feature: one sign per feature (1 rising, -1 falling, 0 free), or a dict from a column index, or from a column name of an X fitted with column names, to its sign (array|tuple|dict|str|None, default null).
%     interaction_constraints: Groups of features that may interact: one group of feature positions per row (counted as the language counts: from 1 in R, Julia and MATLAB), or XGBoost's text form '[[0, 1], [2, 3]]', which counts from 0 and is taken from Python, C and the other languages that count from 0 (array|str|None, default null). A position, counted from 1 as MATLAB counts (0 and negative values are refused).
%     reg_alpha: L1 penalty on leaf values (float|None, default null).
%     max_delta_step: Largest absolute value a leaf may take before the learning rate is applied (float|None, default null).
%     scale_pos_weight: Weight of the positive class in a binary 'Logloss' fit (float|None, default null).
%     monotone_constraints_method: How monotone constraints are enforced, by LightGBM's names (str|None, default "basic").
%     monotone_penalty: LightGBM's monotone_penalty (float, default 0.0).
%     numeric_mode: Numeric mode for this estimator (str|None, default null). Kernels exist for: identical, fast.
%     device: Where the model is fitted and predicts (str|None, default null). Kernels exist for: cpu, gpu; the loaded library runs one column (mojolearn.Model.column()).
%     devices: Distinct GPU indices to spread this estimator's fit and predictions over (the first the root); None runs on one device. The answers are the one-device answers. A CPU library does not read it (list|tuple|None, default null).
%   Methods: predict_classes, get_tree_leaf_counts, get_leaf_values
%   Fitted attributes (properties): n_features_in_, feature_importances_, bias_, best_iteration_, stopped_early_, learning_rate_, loss_curve_, test_loss_curve_, boosting_type_, fit_loop_, model_, approx_dim_, n_classes_, n_trees, model_sha256
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.

    properties (Dependent)
        n_features_in_  % Number of features seen in `fit`.
        feature_importances_  % The impurity-based feature importances of the fitted model.
        bias_  % The starting constant (0.0 unless boost_from_average).
        best_iteration_  % Index of the lowest test_loss_curve_ entry; None for a loaded model whose file holds none.
        stopped_early_  % Whether the detector stopped before n_estimators.
        learning_rate_  % The learning rate the fit used.
        loss_curve_  % The training loss after each iteration.
        test_loss_curve_  % The held-out loss after each iteration.
        boosting_type_  % The boosting type the fit ran.
        fit_loop_  % The fit loop's iterations and milliseconds.
        model_  % The fitted model text.
        approx_dim_  % Number of raw outputs per row.
        n_classes_  % Number of classes; None for a regression model.
        n_trees  % Number of trees in the model.
        model_sha256  % The SHA-256 hex digest of the model: its text (UTF-8), followed for a model with a category map by the map's int64 words.
    end

    methods
        function obj = GradientBoosting(varargin)
            obj@mojolearn.Model('GradientBoosting', varargin{:});
        end

        function v = get.n_features_in_(obj)
            v = obj.attribute('n_features_in_');
        end

        function v = get.feature_importances_(obj)
            v = obj.attribute('feature_importances_');
        end

        function v = get.bias_(obj)
            v = obj.attribute('bias_');
        end

        function v = get.best_iteration_(obj)
            v = obj.attribute('best_iteration_');
        end

        function v = get.stopped_early_(obj)
            v = obj.attribute('stopped_early_');
        end

        function v = get.learning_rate_(obj)
            v = obj.attribute('learning_rate_');
        end

        function v = get.loss_curve_(obj)
            v = obj.attribute('loss_curve_');
        end

        function v = get.test_loss_curve_(obj)
            v = obj.attribute('test_loss_curve_');
        end

        function v = get.boosting_type_(obj)
            v = obj.attribute('boosting_type_');
        end

        function v = get.fit_loop_(obj)
            v = obj.attribute('fit_loop_');
        end

        function v = get.model_(obj)
            v = obj.attribute('model_');
        end

        function v = get.approx_dim_(obj)
            v = obj.attribute('approx_dim_');
        end

        function v = get.n_classes_(obj)
            v = obj.attribute('n_classes_');
        end

        function v = get.n_trees(obj)
            v = obj.attribute('n_trees');
        end

        function v = get.model_sha256(obj)
            v = obj.attribute('model_sha256');
        end
    end

    methods (Static)
        function obj = from_text(varargin)
            %FROM_TEXT  Make a fitted GradientBoosting from a saved model's text and fields (its model_, n_features_in_, approx_dim_, n_classes_, bias_ and category_map_), on the device chosen by `device`. predict and predict_proba give the same values as the GradientBoosting that saved them, on the CPU and on a GPU alike. A model file is read with load_model.
            obj = mojolearn.GradientBoosting(mojolearn.Model.construct_named('GradientBoosting.from_text', varargin));
        end
    end

    methods

        function varargout = predict_classes(obj, varargin)
            %PREDICT_CLASSES  The Python method predict_classes. The predicted class code of each row of `X`, an int64 array of length n_samples: the column of the largest predict_proba value (the first such column on a tie), so codes run from 0 to n_classes - 1. Only a classification loss (Logloss, CrossEntropy, MultiClass, MultiClassOneVsAll) has classes; any other loss raises an error naming it. Raises NotFittedError before fit.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('predict_classes', varargin{:});
        end

        function varargout = get_tree_leaf_counts(obj, varargin)
            %GET_TREE_LEAF_COUNTS  The Python method get_tree_leaf_counts. The number of leaves of each tree of the fitted model, in the order the trees were grown: a uint32 array of length n_trees. A symmetric tree of depth k has 2**k leaves. Takes no input; raises NotFittedError before fit.
            %   Returns leaf_counts: The number of leaves of each tree.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('get_tree_leaf_counts', varargin{:});
        end

        function varargout = get_leaf_values(obj, varargin)
            %GET_LEAF_VALUES  The Python method get_leaf_values. Every leaf value of the fitted model as one float64 array: tree after tree in growing order, leaf after leaf within a tree, and for a model with several outputs per row (approx_dim) that many consecutive values per leaf. The values are the stored float32 ones widened exactly; the length is the sum of get_tree_leaf_counts() times approx_dim. Takes no input; raises NotFittedError before fit.
            %   Returns leaf_values: The stored leaf values, tree-major then leaf-major.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('get_leaf_values', varargin{:});
        end
    end
end
