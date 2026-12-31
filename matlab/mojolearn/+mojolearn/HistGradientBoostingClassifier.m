classdef HistGradientBoostingClassifier < mojolearn.Model
%HISTGRADIENTBOOSTINGCLASSIFIER  Histogram gradient-boosted tree classifier with scikit-learn's parameters: best-first trees on binned features.
%
%   m = mojolearn.HistGradientBoostingClassifier(Name, Value, ...) makes an unfitted model (the constructor's checks run now, in the core);
%   m.fit(X, y, ...) fits it in place; m.apply_method(method, ...) reaches any method by its Python name.
%   X may be a table: numeric and logical variables as numbers, cellstr, string and categorical variables as categories (cat_features).
%
%   Parameters (name-value; [] is Python's None):
%     loss: 'log_loss', the binomial or multinomial deviance (str, default "log_loss").
%     learning_rate: The learning rate, the shrinkage of each tree's leaf values (float, default 0.1).
%     max_iter: The most boosting iterations, one tree each (with more than two classes one tree per class) (int, default 100).
%     max_leaf_nodes: The most leaves of each tree, grown best-first; None has no limit (int|None, default 31).
%     max_depth: The most edges from a tree's root to a leaf; None has no limit (int|None, default null).
%     min_samples_leaf: The fewest rows a leaf may hold: a split is taken only when each child keeps at least this many (their summed sample weight when sample_weight is given) (int, default 20).
%     l2_regularization: The L2 penalty on the leaf values (the learner's l2_leaf_reg) (float, default 0.0).
%     max_features: The fraction of the features each tree may split on (at least one), drawn once per tree, where scikit-learn draws them at every split (float, default 1.0).
%     max_bins: The most bins a feature's present values are put in (max_bins - 1 borders); a missing value has its own (int, default 255).
%     categorical_features: The categorical features of X: 'from_dtype' (the columns a data frame gives as categoricals: a pandas or Polars categorical column, R's factor, Julia's CategoricalArray; an array has none), their column indices, a boolean mask with one flag per feature, or their column names when X has column names. None: no categorical feature. A split on a categorical feature sends a set of its categories to one child and every other category to the other, as scikit-learn's. A missing value is a category of its own; at predict a category the fit did not see is read as missing, and goes with the larger child where the fit saw no missing value. A feature holds at most max_bins categories, up to 255, and missing values beside them. A categorical feature takes no monotonic constraint. With warm_start=True the categories are the first fit's: one a later fit meets first is read as missing (array|list|str|None, default "from_dtype").
%     monotonic_cst: One constraint per feature: 1 the prediction may only rise with the feature, -1 only fall, 0 free; or a dict from a column name to its constraint, for an X fitted with column names (a feature the dict does not name is free). Every loss of HistGradientBoostingRegressor and a HistGradientBoostingClassifier of two classes take constraints. With loss='absolute_error' or 'quantile' they shape the trees, and each leaf is then the percentile of its own residuals, as in scikit-learn (array|dict|None, default null).
%     interaction_cst: Groups of features that may interact: a list of groups, each a list of feature positions (counted as the language counts: from 1 in R, Julia and MATLAB); an array with one group per row; or the text form '[[0, 1], [2, 3]]'. 'pairwise' is every pair of features, 'no_interactions' one group per feature (array|list|str|None, default null). A position, counted from 1 as MATLAB counts (0 and negative values are refused).
%     warm_start: When True, a fit keeps the iterations of the previous fit and adds up to max_iter - n_iter_ new ones; otherwise, or before the first fit, it fits a new model. On the same data the grown model holds the bits of one fit with that max_iter (the feature draws continue where the kept iterations left them). The features keep the bins of the first fit (scikit-learn bins the refit's X again and reads the kept trees on the new bins: the same model on the same X, another on other rows), a changed loss applies to the new iterations only, and early stopping reads the validation scores of the kept iterations too, as in scikit-learn. A smaller max_iter, or data with another number of features or classes, raises ValueError; an unchanged max_iter adds no iteration (bool, default false).
%     early_stopping: 'auto' stops early when the fit has more than 10000 rows or is given X_val and y_val; True always, False never (str|bool, default "auto").
%     scoring: What early stopping reads. 'loss': the loss. The name of a scorer (one of get_scorer_names(), such as 'accuracy', 'roc_auc' or 'neg_mean_absolute_error'): that scorer, higher being better. None: the estimator's own score, accuracy for the classifier and R^2 for the regressor. It is read before the first tree and after every iteration, on the validation rows and on the training rows; of more than 10000 training rows a scorer reads 10000, drawn from random_state (stratified by class for the classifier). A scorer whose metric takes no sample_weight raises TypeError in a weighted fit. make_scorer over one of the library's metrics is taken with its sign and the metric's keywords, scored on the response its metric reads. A callable of the caller's own is not taken (str|estimator|None, default "loss").
%     validation_fraction: The rows set aside for early stopping (stratified by class for the classifier): a fraction in (0, 1), a count of rows, or None for the training rows themselves. Read only when the fit stops early and is given no X_val (float|int|None, default 0.1).
%     n_iter_no_change: Early stopping: the fit stops when none of the last n_iter_no_change validation scores beats the score n_iter_no_change + 1 back by more than tol. The first score is the starting point's, before any tree (int, default 10).
%     tol: The least improvement of the validation score that counts in early stopping (float, default 1e-07).
%     verbose: Accepted for scikit-learn compatibility; nothing is printed and it does not change the result (the per-stage losses are train_score_) (int, default 0).
%     random_state: The seed of the feature subsampling and the validation split. None uses the fixed seed 0, so an unseeded fit gives the same model every run (scikit-learn draws a new seed). Also takes a `RandomStream`: each fit draws its next seed from the stream, so repeated fits differ in a reproducible sequence, and inside a search, a cross-validation function or a meta-estimator every fit draws its own seed (an integer gives every fit the same seed). IterativeImputer, the conformal classes and the causal estimators give every fit of their estimator within one of their calls the same seed, as the per-step and per-fold copies of the libraries they follow each start from a copy of the generator; a Bagging sets its members' seeds from its own (int|None|estimator, default null).
%     class_weight: None, 'balanced' (each row's weight is multiplied by n_samples / (n_classes * the count of its class)), or a dict from a class label to its weight (each row's weight is multiplied by its class's; a class the dict does not name weighs 1, and a dict that leaves a class of y out while it names a label y does not hold is refused). The keys are the labels of y themselves, whatever they are; scikit-learn's own fit reads them after it encodes y as 0 to n_classes - 1. The rows given as X_val keep the weights of sample_weight_val (dict|str|None, default null).
%     numeric_mode: Numeric mode for this estimator ('fast' on Apple GPUs); None uses the process default (str|None, default null). Kernels exist for: identical, fast.
%     device: Where the model is fitted and predicts (str|None, default null). Kernels exist for: cpu, gpu; the loaded library runs one column (mojolearn.Model.column()).
%   Methods: decision_function, leaf_nodes, staged_predict, staged_predict_proba, staged_decision_function
%   Fitted attributes (properties): n_features_in_, n_classes_, classes_, n_iter_, n_trees_per_iteration_, do_early_stopping_, train_score_, validation_score_, is_categorical_, numeric_mode_, model_
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.

    properties (Dependent)
        n_features_in_  % Number of features seen in `fit`.
        n_classes_  % Number of classes.
        classes_  % The class labels, sorted.
        n_iter_  % The number of iterations the fit ran: max_iter, or fewer when early stopping ended it.
        n_trees_per_iteration_  % The trees each iteration grows: 1 for two classes, n_classes for more.
        do_early_stopping_  % Whether the fit stopped early on validation rows (early_stopping, and 'auto' above 10000 rows).
        train_score_  % The scores of the training rows, of length n_iter_ + 1, when the fit stops early: the first before any tree, then one after each iteration. The negative loss (the log loss) with scoring='loss', else the scorer's values, over at most 10000 rows. Empty otherwise (a warm_start fit without early stopping keeps the scores it has).
        validation_score_  % The scores of the validation rows, of length n_iter_ + 1, when the fit stops early: the first before any tree, then one after each iteration. The negative loss with scoring='loss', else the scorer's values. Empty otherwise, and with validation_fraction=None, where the training rows decide.
        is_categorical_  % One flag per feature, True for a categorical feature of the fit; None when the fit had no categorical feature.
        numeric_mode_  % The numeric mode used by the fit.
        model_  % The fitted model as text: every tree's splits and leaf values (the leaf values with the learning rate applied).
    end

    methods
        function obj = HistGradientBoostingClassifier(varargin)
            obj@mojolearn.Model('HistGradientBoostingClassifier', varargin{:});
        end

        function v = get.n_features_in_(obj), v = obj.attribute('n_features_in_'); end
        function v = get.n_classes_(obj), v = obj.attribute('n_classes_'); end
        function v = get.classes_(obj), v = obj.attribute('classes_'); end
        function v = get.n_iter_(obj), v = obj.attribute('n_iter_'); end
        function v = get.n_trees_per_iteration_(obj), v = obj.attribute('n_trees_per_iteration_'); end
        function v = get.do_early_stopping_(obj), v = obj.attribute('do_early_stopping_'); end
        function v = get.train_score_(obj), v = obj.attribute('train_score_'); end
        function v = get.validation_score_(obj), v = obj.attribute('validation_score_'); end
        function v = get.is_categorical_(obj), v = obj.attribute('is_categorical_'); end
        function v = get.numeric_mode_(obj), v = obj.attribute('numeric_mode_'); end
        function v = get.model_(obj), v = obj.attribute('model_'); end

        function varargout = decision_function(obj, varargin)
            %DECISION_FUNCTION  The Python method decision_function. The raw score of the model for each row of `X`, float32: with two classes one value per row, the log-odds of classes_[1]; with more classes one column per class in the order of classes_, scikit-learn's raw scores: each class starts at the log of its frequency less the mean of those logs and takes the trees fitted for it. Raises NotFittedError before fit.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('decision_function', varargin{:});
        end

        function varargout = leaf_nodes(obj, varargin)
            %LEAF_NODES  The Python method leaf_nodes. The node each row of X ends at in every tree of the fitted model, float64 of shape (n_samples, trees): the root 0, the nodes counted level by level.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('leaf_nodes', varargin{:});
        end

        function varargout = staged_predict(obj, varargin)
            %STAGED_PREDICT  The Python method staged_predict. The predicted class of each row of X after each iteration, of shape (n_samples, max_iter, 1). A fit that stopped early has fewer iterations (n_iter_). Raises NotFittedError before fit.
            %   Returns staged: The predicted class after each iteration, rows x iterations.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('staged_predict', varargin{:});
        end

        function varargout = staged_predict_proba(obj, varargin)
            %STAGED_PREDICT_PROBA  The Python method staged_predict_proba. The class probabilities of each row of X after each iteration, float32 of shape (n_samples, max_iter, n_classes). A fit that stopped early has fewer iterations (n_iter_). Raises NotFittedError before fit.
            %   Returns staged: The probabilities after each iteration.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('staged_predict_proba', varargin{:});
        end

        function varargout = staged_decision_function(obj, varargin)
            %STAGED_DECISION_FUNCTION  The Python method staged_decision_function. The raw scores of each row of X after each iteration, float32 of shape (n_samples, max_iter, k), k 1 for two classes and n_classes for more. A fit that stopped early has fewer iterations (n_iter_). Raises NotFittedError before fit.
            %   Returns staged: The raw scores after each iteration.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('staged_decision_function', varargin{:});
        end
    end
end
