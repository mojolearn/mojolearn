classdef GradientBoosting < mojolearn.Model
%GRADIENTBOOSTING  Gradient-boosted decision trees with CatBoost's parameters, by CatBoost's names. A parameter's documented synonyms are taken as aliases, one of them at a time; get_params answers the first name.
%
%   m = mojolearn.GradientBoosting(Name, Value, ...) makes an unfitted model (the constructor's checks run now, in the core);
%   m.fit(X, y, ...) fits it in place; m.apply_method(method, ...) reaches any method by its Python name.
%   X may be a table: numeric and logical variables as numbers, cellstr, string and categorical variables as categories (cat_features).
%
%   Parameters (name-value; [] is Python's None):
%     iterations: The number of trees, 1000 under every grow_policy. Also taken as `num_boost_round`, `n_estimators`, `num_trees`, `num_tree`, `num_iterations`, `num_iteration`, `n_iter`, `num_round`, `num_rounds`, `nrounds`, `max_iter` (int|None, default 1000).
%     learning_rate: What each tree's values are multiplied by. None under SymmetricTree with 'RMSE', 'Logloss' or 'MultiClass' is CatBoost's automatic rate, a formula of the number of rows and of iterations (its constants depend on the loss, use_best_model and boost_from_average), so it is the same number on every device and every run. None is 0.03, as in CatBoost, when leaf_estimation_iterations, leaf_estimation_method or l2_leaf_reg is given, for every other loss and under the other grow policies. The fitted model answers the rate it used as learning_rate_. Also taken as `eta`, `shrinkage_rate` (float|None, default null).
%     depth: The depth of each tree, at most 16. None is 6, and 16 under grow_policy='Lossguide', whose trees max_leaves bounds. Also taken as `max_depth` (int|None, default null).
%     l2_leaf_reg: The L2 penalty on leaf values. None is CatBoost's 3.0, and 0 for 'YetiRank'. Also taken as `reg_lambda`, `lambda`, `lambda_l2`, `l2_regularization` (float|None, default null).
%     rsm: The fraction of the features drawn anew, without replacement, at each split selection, among the features that have borders: max(1, round(rsm x their count)) of them. A 'SymmetricTree' selects one split a level, so each of its levels takes one draw, which every leaf of the level shares; each leaf of a 'Depthwise' or 'Lossguide' tree takes its own draw. None and 1 use every feature. The draw is fixed by random_seed, the tree, the depth and (for a leaf's own draw) the leaf, the same on every device; feature_fraction draws features once a tree, and with both the split's draw is among the tree's features. With feature combinations (cat_features and max_ctr_complexity above 1) a level draws among its own candidates, the combinations made for that level included. Also taken as `colsample_bylevel` (float|None, default null).
%     loss_function: The loss to minimize, written as CatBoost writes it: its name, then a colon and its parameter where it has one. 'RMSE', 'MAE', 'MAPE', 'Poisson', 'Quantile:alpha=0.5' and 'LogLinQuantile:alpha=0.5' (alpha 0.5 when left out), 'Expectile:alpha=<level>', 'Lq:q=<exponent of at least 1>', 'Huber:delta=<threshold>' and 'Tweedie:variance_power=<above 1 and below 2>' (these four need their parameter), 'Logloss:border=0.5' (a target above border is class 1; 0.5 when left out), 'CrossEntropy', 'MultiClass', 'MultiClassOneVsAll', 'MultiRMSE', and the ranking losses 'QueryRMSE', 'QuerySoftMax', 'PairLogit' and 'YetiRank'. 'lambdarank' and 'rank_xendcg' are LightGBM's. A parameter the loss does not have is refused by name. Also taken as `objective` (str, default "RMSE").
%     border_count: The number of split borders of a numeric feature, 128 by default on every device (int, default 128).
%     random_seed: The seed of every draw of the fit, 0 by default, so an unseeded fit gives the same model every run. Also takes a `RandomStream`: each fit draws its next seed from the stream, so repeated fits differ in a reproducible sequence, and inside a search, a cross-validation function or a meta-estimator every fit draws its own seed (an integer gives every fit the same seed). IterativeImputer, the conformal classes and the causal estimators give every fit of their estimator within one of their calls the same seed, as the per-step and per-fold copies of the libraries they follow each start from a copy of the generator; a Bagging sets its members' seeds from its own. Also taken as `random_state`, `seed` (int|estimator, default 0).
%     leaf_estimation_method: None lets the loss decide, as in CatBoost (str|None, default null).
%     leaf_estimation_iterations: The steps that estimate a tree's leaf values. None takes the number CatBoost uses for the loss (int|None, default null).
%     bootstrap_type: How each tree draws its rows. None is the same on every device and for every number of rows: 'Bayesian' under SymmetricTree ('No' for 'lambdarank' and 'rank_xendcg'), and no draw under the other grow policies. CatBoost's own default depends on the objective, the device and the rows: 'Bayesian' on its GPU, 'MVS' at 0.8 on its CPU for most losses (str|None, default null).
%     bagging_temperature: How far the Bayesian row weights spread: 0 weighs every row 1, the default 1.0 draws exponential weights. Read by bootstrap_type='Bayesian' only (float, default 1.0).
%     subsample: The share of the rows a tree draws, read by bootstrap_type 'Bernoulli' and 'Poisson' only. None is 0.66 for every number of rows; CatBoost's default is 1 below 100 rows and depends on the device. Also taken as `bagging_fraction`, `sub_row` (float|None, default null).
%     cat_features: Column indices of the categorical features. Their values may be numbers, text, bytes or missing values (None, NaN): each distinct value is one category, a missing value is a category of its own, and a value a predict meets that the fit did not see is an unseen category. X may then be an object, unicode or bytes array, a list of rows, a pandas DataFrame (object, string, category and Arrow-backed columns) or a pyarrow Table. Also taken as `categorical_feature`, `categorical_features`, `cat_feature`, `categorical_column`, `cat_column` (array|tuple|None, default null). A position, counted from 1 as MATLAB counts (0 and negative values are refused).
%     one_hot_features: Column indices to one-hot encode (array|tuple|None, default null). A position, counted from 1 as MATLAB counts (0 and negative values are refused).
%     od_type: The overfitting detector over the held-out curve: 'Iter' stops after od_wait iterations without a new best; 'IncToDec' and 'Wilcoxon' stop once their p-value, read after that wait, is below od_pvalue ('Wilcoxon': the signed-rank test of the curve's steps since its best iteration). 'None' never stops (str|None, default null).
%     od_pvalue: The threshold of 'IncToDec' and 'Wilcoxon'; None is 0, which never stops. Also taken as `od_pval` (float|None, default null).
%     od_wait: Iterations without a new best before stopping, default 20 (int|None, default null).
%     eval_metric: The metric of the held-out queries of a ranking loss, written as CatBoost writes it: 'PFound', or 'PFound:top=<positions>;decay=<probability>' (top -1, every position, and decay 0.85 when left out). test_loss_curve_, the overfitting detector and use_best_model then read 1 - PFound, the mean over the queries. The eval_set's relevances must be from 0 to 1, and its fourth item may name each row's subgroup: a document whose subgroup stands higher in its query is passed over. None uses the loss's own metric (str|None, default null).
%     use_best_model: Truncate the fitted ensemble to the best held-out iteration (bool|None, default null).
%     best_model_min_trees: The truncation never keeps fewer than this many trees (int, default 1).
%     score_function: The split score: 'Cosine' (the default), 'L2', 'NewtonCosine' or 'NewtonL2'; with use_pointwise_searcher=True and a loss of one output, 'SolarL2', 'LOOL2' and 'SatL2' too. With g a leaf's gradient sum and w its weight, SolarL2 adds g^2 (1 + 2 log(w + 1)) / w, LOOL2 g^2 / w times (w / (w - 1))^2 (0 at w of 1 or less) and SatL2 g^2 / w times w (w - 2) / (w^2 - 3 w + 1) (0 at w of 2 or less) (str|None, default null).
%     nan_mode: Where a NaN sorts against the borders (str, default "Min").
%     random_strength: How much noise is added to the split scores, drawn from random_seed. None is 1 under grow_policy 'SymmetricTree' with the scores Cosine and NewtonCosine, as CatBoost's default, and 0 under 'Depthwise' and 'Lossguide', where CatBoost's default is 1: on those two policies the noise does not change which split has the best gain except by rounding, and a 'Lossguide' fit with noise grows one leaf at a time. Pass random_strength=1 for CatBoost's default there. L2 and NewtonL2 add none, and refuse a value above 0 (float|None, default null).
%     use_pointwise_searcher: Grow with CatBoost's doc-parallel oblivious searcher (bool, default false).
%     boost_from_average: Start every row at the loss's optimal constant, stored as bias_ (with 'MultiRMSE', one constant a target, each target's mean; bias_ is the first). None is CatBoost's rule: True for 'RMSE', 'MAE', 'Quantile', 'MAPE' and 'MultiRMSE' (bool|None, default null).
%     border_build_max_samples: Rows subsampled for the border search only. Also taken as `bin_construct_sample_cnt`, `subsample_for_bin` (int, default 200000).
%     class_weights: One weight per class, multiplied into each row's weight (array|tuple|None, default null).
%     permutation_count: CatBoost's permutation_count (int|None, default null).
%     ctr_estimation_permutation_id: Which permutation estimates the CTRs (int|None, default null).
%     grow_policy: How a tree grows: 'SymmetricTree' splits a whole level by one test, 'Depthwise' splits every leaf of a level by its own, 'Lossguide' splits the leaf that gains most until max_leaves, and 'Region' splits one of the two leaves the last split made, the one that gains more, so a tree is a single path of depth splits and depth + 1 leaves. None chooses SymmetricTree, or Depthwise when a split constraint is set (str|None, default null).
%     max_leaves: The most leaves a tree of grow_policy='Lossguide' grows; None is 31, the most is 65536. Also taken as `num_leaves`, `max_leaf`, `max_leaf_nodes` (int|None, default null).
%     min_data_in_leaf: A leaf with fewer than this many rows is not split, as CatBoost's parameter reference states it (LightGBM's min_child_samples bounds each child's rows instead). With bootstrap_type 'Bernoulli' or 'Poisson' the rows are those its tree drew, as in CatBoost's GPU training. Also taken as `min_child_samples` (int, default 1).
%     min_split_gain: LightGBM's min_split_gain (its alias is min_gain_to_split): a split is taken only when it improves the selected score by more than this. CatBoost has none. Depthwise and Lossguide only; None sets no bound (float|None, default null).
%     min_child_weight: XGBoost's min_child_weight: the least weighted Hessian sum of each candidate child under a Newton score (NewtonL2, NewtonCosine); under a first-order score (Cosine, L2) the least summed sample weight, the row count when the rows are unweighted. CatBoost has none. Depthwise and Lossguide only; None sets no bound. Also taken as `min_sum_hessian_in_leaf`, `min_sum_hessian_per_leaf`, `min_sum_hessian`, `min_hessian` (float|None, default null).
%     feature_fraction: LightGBM's feature_fraction: the share of the features drawn once a tree, in (0, 1]; a categorical feature is one feature of the draw, and the feature combinations of a tree are made of the features it drew. CatBoost's rsm draws at each split selection. Also taken as `colsample_bytree`, `sub_feature` (float, default 1.0).
%     feature_border_type: How numeric borders are chosen (str, default "GreedyLogSum").
%     boosting_type: 'Plain' or 'Ordered'. None is CatBoost's GPU rule, which reads the rows and iterations and never the device: under SymmetricTree 'Ordered' below 50000 rows with 500 iterations or more where the loss and the other options allow it, else 'Plain'. The fitted model answers what it used as boosting_type_ (str|None, default null).
%     fold_len_multiplier: Ordered only: the fold growth factor, greater than 1 (float, default 2.0).
%     fold_permutation_block: Ordered only: the permutation block size (int|None, default null).
%     model_size_reg: CatBoost's model size regularizer: a candidate split on a category statistic that neither a tree of the model nor an earlier level of the tree being grown has used has its score multiplied by (1 + its distinct values / the most over the statistics the level may split on) ** -model_size_reg, its distinct values being the categories of its feature or the value tuples of its feature combination in the training rows, so a larger value keeps more of the trees on numeric features. Left unset (None) no score is changed, which is Mojolearn's default; CatBoost's own default is 0.5, and a value given, 0.5 included, runs its rule. Read by 'SymmetricTree' fits of CatBoost's losses of one output (every loss_function but 'MultiClass', 'MultiClassOneVsAll', 'MultiRMSE', 'lambdarank' and 'rank_xendcg') with boosting_type 'Plain' or 'Ordered' or with use_pointwise_searcher, with or without feature combinations, rsm, feature_fraction and monotone_constraints; the ranking losses take it with boosting_type 'Plain' and the default searcher. Read by 'Depthwise' and 'Lossguide' fits of the same losses but the ranking ones, without rsm, feature_fraction, the split constraints and bootstrap_type 'Poisson': there a statistic any leaf of the tree has split on is used in every other branch, and such a tree is grown one leaf at a time (float|None, default null).
%     max_ctr_complexity: The largest number of features one feature combination may hold (int|None, default null).
%     simple_ctr: The statistics made of each categorical feature with more than two categories, a list of CatBoost's texts '<type>[:CtrBorderCount=<n>][:TargetBorderCount=<n>][:TargetBorderType=<type>][:Prior=<value>]...'. The types: 'Borders' (for each target border, the share of the category's earlier rows whose target lies above it), 'Buckets' (for each class the target borders cut, the share of the earlier rows in it; with one border only the class below it), 'BinarizedTargetMeanValue' (the earlier rows' mean class, the highest class counting 1), 'Counter' (the category's rows over the largest category's) and 'FeatureFreq' (the category's rows over all rows). CtrBorderCount (15, at most 255) is the number of borders the statistic's column is cut at; TargetBorderCount (1) and TargetBorderType ('MinEntropy') cut the target and must be the same in every description of the fit; Prior may be repeated, one column each (0, 0.5 and 1 when left out, 0 for the two counts). None is ['Borders', 'FeatureFreq'], the same on every run and device (list|None, default null).
%     combinations_ctr: The statistics made of each feature combination, written as simple_ctr's. Read by fits whose max_ctr_complexity is above 1. When simple_ctr asks for other target borders than the default, give the same ones here (or max_ctr_complexity=1). None is ['Borders', 'FeatureFreq'] (list|None, default null).
%     per_feature_ctr: The statistics of single categorical features in place of simple_ctr's: a list of CatBoost's texts '<column>:<description>', the column of X counted from 0 and the description written as simple_ctr's, such as '0:Counter:Prior=0.5/1'. A column it does not name keeps simple_ctr's statistics, and feature combinations keep combinations_ctr's. Each column takes one description and must be one of cat_features; a description that reads the target gives the same target borders as every other one of the fit. None describes no column (list|None, default null).
%     monotone_constraints: Force the prediction to move in one direction with a feature: one sign per feature (1 rising, -1 falling, 0 free), or a dict from a column index, or from a column name of an X fitted with column names, to its sign. With grow_policy left unset the trees are grown one split a leaf ('Depthwise') and a split that would break a constraint is not taken; with grow_policy='SymmetricTree' the trees are CatBoost's symmetric ones, every leaf value is held to the constraint as CatBoost holds it, for every loss_function but 'MultiClass', 'MultiClassOneVsAll', 'lambdarank' and 'rank_xendcg' (with 'MultiRMSE' the constraint decides the splits alone and the leaf values are not held to it, as in CatBoost; 'MAE', 'Quantile' and 'MAPE' take leaf_estimation_method='Gradient' here when it is left unset, not 'Exact') and numeric features (max_ctr_complexity left unset is 4 beside categorical features, as without a constraint), with boosting_type 'Plain' or 'Ordered' or with use_pointwise_searcher (the ranking losses: 'Plain' and the default searcher; 'MultiRMSE': the default searcher), and before every tree after the first the model so far is multiplied by 1 - 0.01 * learning_rate, as CatBoost does for a fit with monotone constraints (its model_shrink_rate of 0.01). Also taken as `mc`, `monotone_constraint`, `monotonic_cst` (array|tuple|dict|str|None, default null).
%     interaction_constraints: Groups of features that may interact: a list of groups, each a list of feature positions (counted as the language counts: from 1 in R, Julia and MATLAB) or of column names of an X fitted with column names; an array with one group per row; or XGBoost's text form '[[0, 1], [2, 3]]', which counts from 0 and is taken from Python, C and the other languages that count from 0 (array|list|str|None, default null). A position, counted from 1 as MATLAB counts (0 and negative values are refused).
%     reg_alpha: XGBoost's reg_alpha, which XGBoost also calls alpha: the L1 penalty on leaf values, as a soft threshold of one Newton step. CatBoost has none. None and 0 add no penalty. Also taken as `lambda_l1`, `l1_regularization` (float|None, default null).
%     max_delta_step: XGBoost's max_delta_step: the largest absolute value a leaf may take before the learning rate is applied. CatBoost has none. None and 0 set no limit. Also taken as `max_tree_output`, `max_leaf_output` (float|None, default null).
%     scale_pos_weight: Weight of the positive class in a binary 'Logloss' fit (float|None, default null).
%     monotone_constraints_method: How monotone constraints are enforced, by LightGBM's names. A word given is LightGBM's method, with LightGBM's gain (a candidate split is scored against what its leaf would gain with no bound); None, the default, bounds as 'basic' does and scores a candidate against the leaf's gain at its bounded value, the search a constrained fit has always run, the same on every run and device. 'basic' bounds the two sides of a split on a constrained feature by the mid-point of their values. 'intermediate' bounds each side by the other side's value and bounds again, and scores again, the leaves next to the split across an earlier constrained split: less constraining, one leaf split at a time, the leaf of the best gain. 'advanced' holds those bounds for each threshold of each feature, so a candidate split is bounded only by the leaves next to the side it would make. Under these two a leaf that a constraint bounds keeps the value its split was scored with. Under a method given by name the tree can still differ from LightGBM's where LightGBM stops scoring a feature below a leaf in which none of its candidates improved, which Mojolearn does not do: on the six rows (c, a, b) = (0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 0) with y = -20, 8, -10, 30, 1000, 1000, a constrained to rise and the features grouped [[0, 1], [1, 2]], LightGBM makes one split, on c, and Mojolearn splits its low side again on a. A word is read only with monotone_constraints and takes constraints on numeric features. Also taken as `monotone_constraining_method`, `mc_method` (str|None, default null).
%     monotone_penalty: LightGBM's monotone_penalty: splits on a constrained feature are penalized near the root, and forbidden on the first floor(monotone_penalty) levels. CatBoost has none. Read only with monotone_constraints; 0 penalizes nothing. Also taken as `monotone_splits_penalty`, `ms_penalty`, `mc_penalty` (float, default 0.0).
%     numeric_mode: Numeric mode for this estimator (str|None, default null). Kernels exist for: identical, fast.
%     device: Where the model is fitted and predicts. Also taken as `device_type` (str|None, default null). Kernels exist for: cpu, gpu; the loaded library runs one column (mojolearn.Model.column()).
%     devices: Distinct GPU indices to spread this estimator's fit and predictions over (the first the root); None runs on one device. The answers are the one-device answers. A CPU library does not read it (list|tuple|None, default null).
%   Methods: get_tree_leaf_counts, get_leaf_values, calc_leaf_indexes
%   Fitted attributes (properties): n_features_in_, feature_importances_, bias_, best_iteration_, stopped_early_, learning_rate_, loss_curve_, test_loss_curve_, boosting_type_, fit_loop_, model_, approx_dim_, n_classes_, n_trees, model_sha256
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.

    properties (Dependent)
        n_features_in_  % Number of features seen in `fit`.
        feature_importances_  % The impurity-based feature importances of the fitted model.
        bias_  % The starting constant (0.0 unless boost_from_average).
        best_iteration_  % Index of the lowest test_loss_curve_ entry; None for a loaded model whose file holds none.
        stopped_early_  % Whether the detector stopped before iterations trees.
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

        function v = get.n_features_in_(obj), v = obj.attribute('n_features_in_'); end
        function v = get.feature_importances_(obj), v = obj.attribute('feature_importances_'); end
        function v = get.bias_(obj), v = obj.attribute('bias_'); end
        function v = get.best_iteration_(obj), v = obj.attribute('best_iteration_'); end
        function v = get.stopped_early_(obj), v = obj.attribute('stopped_early_'); end
        function v = get.learning_rate_(obj), v = obj.attribute('learning_rate_'); end
        function v = get.loss_curve_(obj), v = obj.attribute('loss_curve_'); end
        function v = get.test_loss_curve_(obj), v = obj.attribute('test_loss_curve_'); end
        function v = get.boosting_type_(obj), v = obj.attribute('boosting_type_'); end
        function v = get.fit_loop_(obj), v = obj.attribute('fit_loop_'); end
        function v = get.model_(obj), v = obj.attribute('model_'); end
        function v = get.approx_dim_(obj), v = obj.attribute('approx_dim_'); end
        function v = get.n_classes_(obj), v = obj.attribute('n_classes_'); end
        function v = get.n_trees(obj), v = obj.attribute('n_trees'); end
        function v = get.model_sha256(obj), v = obj.attribute('model_sha256'); end
    end

    methods (Static)
        function obj = from_text(varargin)
            %FROM_TEXT  Make a fitted GradientBoosting from a saved model's text and fields (its model_, n_features_in_, approx_dim_, n_classes_, bias_ and category_map_), on the device chosen by `device`. predict and predict_proba give the same values as the GradientBoosting that saved them, on the CPU and on a GPU alike. A model file is read with load_model.
            obj = mojolearn.GradientBoosting(mojolearn.Model.construct_named('GradientBoosting.from_text', varargin));
        end
    end

    methods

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

        function varargout = calc_leaf_indexes(obj, varargin)
            %CALC_LEAF_INDEXES  The Python method calc_leaf_indexes. The leaf each row of X reaches in every tree of the fitted model, float64 of shape (n_samples, n_trees): the leaf's place among its tree's leaves, 0 first, as CatBoost's method of this name numbers them: in a symmetric tree the sum of 2**k over the splits k whose condition the row meets, the first split k = 0. It is the place of the leaf in get_leaf_values, after the leaves of the trees before it. For a model of numeric features and one output per row; raises NotFittedError before fit.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('calc_leaf_indexes', varargin{:});
        end
    end
end
