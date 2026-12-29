classdef GradientBoostingClassifier < mojolearn.Model
%GRADIENTBOOSTINGCLASSIFIER  Gradient-boosted tree classifier for two or more classes, with scikit-learn's parameters.
%
%   m = mojolearn.GradientBoostingClassifier(Name, Value, ...) makes an unfitted model (the constructor's checks run now, in the core);
%   m.fit(X, y, ...) fits it in place; m.apply_method(method, ...) reaches any method by its Python name.
%   X may be a table: numeric and logical variables as numbers, cellstr, string and categorical variables as categories (cat_features).
%
%   Parameters (name-value; [] is Python's None):
%     loss: 'log_loss', the binomial or multinomial deviance. 'exponential' is AdaBoost's loss, for two classes only: predict_proba is then the sigmoid of twice decision_function (str, default "log_loss").
%     learning_rate: Shrinks the contribution of each tree (float, default 0.1).
%     n_estimators: The number of boosting stages (int, default 100).
%     subsample: The fraction of rows used to fit each tree; below 1.0 this is stochastic gradient boosting. Each row is kept with this probability (Bernoulli sampling), where scikit-learn draws exactly this fraction of the rows (float, default 1.0).
%     criterion: Has no effect, as in scikit-learn 1.9, which deprecates it; the splits are scored on the squared error of the gradients (str, default "deprecated").
%     min_samples_split: The minimum number of rows a node needs to be split, of the rows its tree is fitted on: with subsample below 1 those it drew, and never a row of sample weight 0. A float in (0, 1] is a fraction of the fit's rows, rounded up to a count (1.0: every row). Above 2, a classifier of more than two classes grows one tree per class each stage, as scikit-learn does (int|float, default 2).
%     min_samples_leaf: The minimum number of rows in a leaf: a split is taken only when each child keeps at least this many rows (their summed sample weight when sample_weight is given). A float below 1 is a fraction of the fit's rows, rounded up to a count. Above 1, a classifier of more than two classes grows one tree per class each stage, as scikit-learn does (int|float, default 1).
%     min_weight_fraction_leaf: The minimum summed sample weight of a leaf, as a fraction of the weight the tree is fitted on (with subsample below 1, of the drawn rows); with min_samples_leaf the larger of the two bounds holds (float, default 0.0).
%     max_depth: The maximum depth of each tree. None is taken as 16 levels; give a number for deeper trees (int|None, default 3).
%     min_impurity_decrease: A node is split only if the split decreases the impurity (the squared error of the stage's gradients) by at least this value, weighted by the node's share of the training weight: N_t / N * (impurity - N_tR / N_t * right_impurity - N_tL / N_t * left_impurity). With subsample below 1 the counts and the total are those of the rows the tree was fitted on. A classifier of more than two classes then grows one tree per class each stage, as scikit-learn does, and the rule applies to each (float, default 0.0).
%     init: Where the boosting starts. None starts every row at the class frequencies, as scikit-learn does: their log-odds (two classes) or the log of each class's frequency less the mean of those logs (more classes). 'zero' starts at zero. An estimator with `fit` and `predict_proba` (a classifier, a pipeline that ends in one, a search over one) is copied and fitted on the training rows, and every row starts at the raw score of its class probabilities; the copy is `init_`, and it stays part of the model at predict time. With `sample_weight`, the estimator must take sample weights too. With `warm_start=True`, a later `fit` keeps the fitted copy (str|estimator|None, default null).
%     random_state: The seed of the row subsampling, the feature subsampling and the validation split. None uses the fixed seed 0, so an unseeded fit gives the same model every run (scikit-learn draws a new seed). Also takes a `RandomStream`: each fit draws its next seed from the stream, so repeated fits differ in a reproducible sequence, and inside a search, a cross-validation function or a meta-estimator every fit draws its own seed (an integer gives every fit the same seed). IterativeImputer, the conformal classes and the causal estimators give every fit of their estimator within one of their calls the same seed, as the per-step and per-fold copies of the libraries they follow each start from a copy of the generator; a Bagging sets its members' seeds from its own (int|None|estimator, default null).
%     max_features: The number of features each tree may split on: an int count, a float fraction of the features, 'sqrt', 'log2', or None for all. The features are drawn once per tree, where scikit-learn draws them at every split (int|float|str|None, default null).
%     verbose: Accepted for scikit-learn compatibility; nothing is printed and it does not change the result (the per-stage losses are train_score_) (int, default 0).
%     max_leaf_nodes: Grow each tree best-first to at most this many leaves; None grows level by level to max_depth. Set, a classifier of more than two classes grows one such tree per class each stage, as scikit-learn does (int|None, default null).
%     warm_start: When True, a fit keeps the stages of the previous fit and adds n_estimators - n_estimators_ new ones; otherwise, or before the first fit, it fits a new model. On the same data the grown model holds the bits of one fit with that n_estimators (the row and feature draws continue where the kept stages left them). The features keep the bins of the first fit, and a changed loss applies to the new stages only. Early stopping starts afresh and scores the whole model after each new stage. The kept trees take the current learning_rate, as in scikit-learn. A smaller n_estimators, or data with another number of features or classes, raises ValueError; an unchanged n_estimators adds no stage (bool, default false).
%     validation_fraction: The fraction of the training rows set aside, stratified by class, to decide early stopping; read only when n_iter_no_change is set and the fit is given no eval_set (float, default 0.1).
%     n_iter_no_change: Stop early on the validation loss: a stage whose validation loss plus tol is not below any of the last n_iter_no_change accepted losses ends the fit (scikit-learn's rule); None never stops early. The fitted model keeps every tree it grew, the last included (int|None, default null).
%     tol: Early stopping's tolerance: with n_iter_no_change set, a stage counts as an improvement when its validation loss plus tol is below one of the last n_iter_no_change accepted losses, and the fit stops at the first stage that is not. Without n_iter_no_change it has no effect (float, default 0.0001).
%     ccp_alpha: Complexity parameter of minimal cost-complexity pruning, applied to each stage's tree after it is grown and before its leaves are estimated (the weakest split is collapsed into a leaf while its effective alpha is at most ccp_alpha; a node's impurity is the squared error of the stage's gradients). 0.0 prunes nothing. A classifier of more than two classes then grows one tree per class each stage, as scikit-learn does, and each is pruned (float, default 0.0).
%     numeric_mode: Numeric mode for this estimator ('fast' on Apple GPUs); None uses the process default (str|None, default null). Kernels exist for: identical, fast.
%     device: Where the model is fitted and predicts (str|None, default null). Kernels exist for: cpu, gpu; the loaded library runs one column (mojolearn.Model.column()).
%     devices: Distinct GPU indices to spread this estimator's fit and predictions over (the first the root); None runs on one device. The answers are the one-device answers. A CPU library does not read it (list|tuple|None, default null).
%   Methods: predict_log_proba, decision_function, staged_predict, staged_predict_proba, staged_decision_function, apply
%   Fitted attributes (properties): n_features_in_, n_classes_, classes_, feature_importances_, n_estimators_, n_trees_per_iteration_, oob_improvement_, oob_scores_, oob_score_, train_score_, max_features_, test_loss_curve_, numeric_mode_, fit_loop_, model_, estimators_, init_
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.

    properties (Dependent)
        n_features_in_  % Number of features seen in `fit`.
        n_classes_  % Number of classes.
        classes_  % The class labels, sorted.
        feature_importances_  % The impurity-based feature importances of the fitted model.
        n_estimators_  % The number of boosting stages fitted: n_estimators, or fewer when early stopping ended the fit.
        n_trees_per_iteration_  % The trees each stage grows: 1 for two classes, n_classes for more (one tree per class, as scikit-learn grows).
        oob_improvement_  % With subsample < 1: the improvement in loss on the out-of-bag rows of each stage, relative to the previous stage (the initial prediction for the first), as scikit-learn computes it. Absent otherwise.
        oob_scores_  % With subsample < 1: the loss on the out-of-bag rows of each stage (a stage whose draw left no row out holds the loss of the stage before it, or, before the first stage that left one out, that stage's; NaN when none did). Absent otherwise.
        oob_score_  % With subsample < 1: the last value of oob_scores_. Absent otherwise.
        train_score_  % The training loss after each stage in scikit-learn's units: the binomial deviance (twice the mean log loss) for two classes, the multinomial log loss for more, averaged with sample_weight over the training rows, or with subsample < 1 over the rows drawn for that stage's trees, as scikit-learn's (a stage that drew no row holds the loss of the stage before it).
        max_features_  % The number of features each tree could split on, max_features resolved against the fitted data.
        test_loss_curve_  % The loss on the fit's eval_set (or on the validation_fraction rows with n_iter_no_change) after each stage; None when there was none.
        numeric_mode_  % The numeric mode used by the fit.
        fit_loop_  % The fit loop's iterations and milliseconds.
        model_  % The fitted model text.
        estimators_  % The fitted trees, one DecisionTreeRegressor per stage (for more than two classes, one per stage and class, stage after stage: each class's own tree, fitted for that class's score). Each predicts the raw score its stage adds before the learning rate, as scikit-learn's trees do; a missing value goes to the right child.
        init_  % The starting point of the boosting as a one-leaf DecisionTreeRegressor whose prediction is the starting raw score: the log-odds of the class frequencies for two classes; for more, one score per class, the log of its frequency less the mean of those logs over the classes; 0 with init='zero'. scikit-learn holds a DummyClassifier there. With init=<an estimator>, the fitted copy of that estimator.
    end

    methods
        function obj = GradientBoostingClassifier(varargin)
            obj@mojolearn.Model('GradientBoostingClassifier', varargin{:});
        end

        function v = get.n_features_in_(obj)
            v = obj.attribute('n_features_in_');
        end

        function v = get.n_classes_(obj)
            v = obj.attribute('n_classes_');
        end

        function v = get.classes_(obj)
            v = obj.attribute('classes_');
        end

        function v = get.feature_importances_(obj)
            v = obj.attribute('feature_importances_');
        end

        function v = get.n_estimators_(obj)
            v = obj.attribute('n_estimators_');
        end

        function v = get.n_trees_per_iteration_(obj)
            v = obj.attribute('n_trees_per_iteration_');
        end

        function v = get.oob_improvement_(obj)
            v = obj.attribute('oob_improvement_');
        end

        function v = get.oob_scores_(obj)
            v = obj.attribute('oob_scores_');
        end

        function v = get.oob_score_(obj)
            v = obj.attribute('oob_score_');
        end

        function v = get.train_score_(obj)
            v = obj.attribute('train_score_');
        end

        function v = get.max_features_(obj)
            v = obj.attribute('max_features_');
        end

        function v = get.test_loss_curve_(obj)
            v = obj.attribute('test_loss_curve_');
        end

        function v = get.numeric_mode_(obj)
            v = obj.attribute('numeric_mode_');
        end

        function v = get.fit_loop_(obj)
            v = obj.attribute('fit_loop_');
        end

        function v = get.model_(obj)
            v = obj.attribute('model_');
        end

        function v = get.estimators_(obj)
            v = obj.attribute('estimators_');
        end

        function v = get.init_(obj)
            v = obj.attribute('init_');
        end

        function varargout = predict_log_proba(obj, varargin)
            %PREDICT_LOG_PROBA  The Python method predict_log_proba. The natural logarithm of predict_proba(X): float32 of shape (n_samples, n_classes); -inf where a probability is exactly 0. Raises NotFittedError before fit.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('predict_log_proba', varargin{:});
        end

        function varargout = decision_function(obj, varargin)
            %DECISION_FUNCTION  The Python method decision_function. The raw score of the model for each row of `X`, float32: with two classes one value per row, the log-odds of classes_[1], so a positive value predicts classes_[1]; with more classes one column per class in the order of classes_, scikit-learn's raw scores: each class starts at the log of its frequency less the mean of those logs and takes the trees fitted for it, and the largest score is the predicted class's. Raises NotFittedError before fit.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('decision_function', varargin{:});
        end

        function varargout = staged_predict(obj, varargin)
            %STAGED_PREDICT  The Python method staged_predict. The predicted class of each row of X after each boosting stage: for every k from 1 to n_estimators, the class the first k trees predict, of shape (n_samples, n_estimators, 1). A fit that stopped early has fewer stages (n_estimators_). Raises NotFittedError before fit.
            %   Returns staged: The predicted class after each stage, rows x stages.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('staged_predict', varargin{:});
        end

        function varargout = staged_predict_proba(obj, varargin)
            %STAGED_PREDICT_PROBA  The Python method staged_predict_proba. The class probabilities of each row of X after each boosting stage, float32 of shape (n_samples, n_estimators, n_classes): stage k is predict_proba of the first k trees. A fit that stopped early has fewer stages (n_estimators_). Raises NotFittedError before fit.
            %   Returns staged: The probabilities after each stage, rows x (stages x classes).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('staged_predict_proba', varargin{:});
        end

        function varargout = staged_decision_function(obj, varargin)
            %STAGED_DECISION_FUNCTION  The Python method staged_decision_function. The raw scores of each row of X after each boosting stage, float32 of shape (n_samples, n_estimators, k), k 1 for two classes and n_classes for more: stage k is decision_function of the first k trees. A fit that stopped early has fewer stages (n_estimators_). Raises NotFittedError before fit.
            %   Returns staged: The raw scores after each stage, rows x (stages x k).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('staged_decision_function', varargin{:});
        end

        function varargout = apply(obj, varargin)
            %APPLY  The Python method apply. The leaf each row of X reaches in every tree of estimators_: the node number in that tree, float64 of shape (n_samples, n_estimators, K), K 1 for two classes or a regressor and n_classes for more (each class's own tree of the stage). A fit that stopped early has fewer trees (n_estimators_). Raises NotFittedError before fit.
            %   Returns leaves: The leaf node of each row in each tree, rows x (n_estimators x K).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('apply', varargin{:});
        end
    end
end
