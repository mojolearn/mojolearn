classdef TSNE < mojolearn.Model
%TSNE  t-distributed Stochastic Neighbor Embedding (t-SNE) into two dimensions.
%
%   m = mojolearn.TSNE(Name, Value, ...) makes an unfitted model (the constructor's checks run now, in the core);
%   m.fit(X, y, ...) fits it in place; m.apply_method(method, ...) reaches any method by its Python name.
%   X may be a table of numeric and logical variables (a cell of numbers is read as its numbers; a text or categorical variable is refused).
%
%   Parameters (name-value; [] is Python's None):
%     n_components: Dimension of the embedded space (1 or 2) (int, default 2).
%     perplexity: Effective number of neighbors; must be below n_samples (float, default 30.0).
%     early_exaggeration: Exaggeration of the attractive forces in the early iterations (float, default 12.0).
%     learning_rate: Step size; 'auto' uses max(n_samples / early_exaggeration / 4, 50) (float|str, default "auto").
%     max_iter: Maximum number of optimization iterations (int, default 1000).
%     n_iter_without_progress: After the first 250 steps, stop when the Kullback-Leibler divergence has not fallen for more than this many steps. It is looked at every 50 steps (int, default 300).
%     min_grad_norm: Stop when the norm of the gradient is at most this. It is looked at every 50 steps; in the first 250 steps it ends the early exaggeration (float, default 1e-07).
%     metric: Distance between the rows of X for the affinities: any metric of `metrics.pairwise_distances` by name ('euclidean', the default, 'manhattan', 'chebyshev', 'minkowski', 'cosine', 'correlation', 'sqeuclidean', 'seuclidean', 'mahalanobis', 'canberra', 'braycurtis', 'hamming', 'haversine', 'nan_euclidean', and 'jaccard', 'dice', 'rogerstanimoto', 'russellrao', 'sokalsneath', 'yule', which read a value as true where it is not 0), or 'precomputed', which takes X as the square matrix of the distances and needs an `init` other than 'pca'. The affinities use the squares of the distances, as scikit-learn's do (str, default "euclidean").
%     metric_params: Keyword arguments of the metric: 'p' (minkowski's exponent, 2 when left out), 'V' (seuclidean: one variance per feature; X's own when left out), 'VI' (mahalanobis: the inverse covariance matrix; X's own when left out), and 'w' (one non-negative weight per feature) for 'minkowski', 'braycurtis', 'canberra', 'chebyshev', 'correlation', 'hamming', 'sqeuclidean' and the metrics of true and false. A language whose dicts hold single numbers names each element: 'w.0', 'w.1', 'VI.0.0'. 'precomputed' reads none (dict|None, default null).
%     init: Start of the embedding: 'pca', 'random' or an array of shape (n_samples, n_components) (str|array, default "pca").
%     verbose: Accepted for scikit-learn compatibility; ignored (int, default 0).
%     random_state: Seed of the random start and the optimization. None (the default) is the fixed seed 0, so an unseeded fit gives the same result on every run; scikit-learn draws a fresh seed for None. A RandomState instance is not taken: pass an int. Also takes a `RandomStream`: each fit draws its next seed from the stream, so repeated fits differ in a reproducible sequence, and inside a search, a cross-validation function or a meta-estimator every fit draws its own seed (an integer gives every fit the same seed). IterativeImputer, the conformal classes and the causal estimators give every fit of their estimator within one of their calls the same seed, as the per-step and per-fold copies of the libraries they follow each start from a copy of the generator; a Bagging sets its members' seeds from its own (int|None|estimator, default null).
%     method: 'barnes_hut' (scikit-learn's default): the affinities over each row's 3 * perplexity nearest neighbors, as scikit-learn's Barnes-Hut method computes them. 'exact': the affinities of every pair of rows, which takes memory for n_samples * (n_samples - 1) of them. The repulsive forces are summed exactly over every pair in a fixed order with either (scikit-learn's angle=0), so the result is the same on every device (str, default "barnes_hut").
%     angle: Accepted and checked as scikit-learn checks it (a float in [0, 1]). The repulsive forces are summed exactly over every pair (scikit-learn's angle=0, its most accurate setting), so angle does not change the result (float, default 0.5).
%     n_jobs: Accepted for scikit-learn compatibility; the work runs on every core (int|None, default null).
%     post_exaggeration_learning_rate_factor: Learning-rate factor after the early exaggeration (float, default 1.0).
%     store_history: A Mojolearn parameter scikit-learn does not have: when True, fit records the Kullback-Leibler divergence every 50 steps in `history_` (the cadence at which scikit-learn's optimizer checks its error). With False (the default) nothing is kept and the fit does no extra work (bool, default false).
%     device: Where the model is fitted: None uses this installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU installation (str|None, default null). Kernels exist for: cpu, gpu; the loaded library runs one column (mojolearn.Model.column()).
%     numeric_mode: Numeric mode for this estimator; None uses the package default set with `mojolearn.set_numeric_mode` (str|None, default null). Kernels exist for: identical, fast.
%   Methods: get_feature_names_out
%   Fitted attributes (properties): embedding_, kl_divergence_, history_, learning_rate_, n_iter_, fit_loop_, n_features_in_
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.

    properties (Dependent)
        embedding_  % The embedding of the training rows.
        kl_divergence_  % Kullback-Leibler divergence after optimization.
        history_  % With `store_history=True`, one row every 50 optimization steps (max_iter // 50 rows) and two columns: the Kullback-Leibler divergence of the embedding after that step and the number of steps run. When max_iter is a multiple of 50 the last row's divergence is `kl_divergence_`. None when `store_history` is False.
        learning_rate_  % The learning rate used, after resolving 'auto'.
        n_iter_  % Number of iterations run: `max_iter`, or fewer when n_iter_without_progress or min_grad_norm stopped the optimization.
        fit_loop_  % The number of iterations the last fit ran (gradient steps, n_iter_) and the time in milliseconds its iteration loop took, from the start of the first iteration to the end of the last.
        n_features_in_  % Number of features seen during `fit`.
    end

    methods
        function obj = TSNE(varargin)
            obj@mojolearn.Model('TSNE', varargin{:});
        end

        function v = get.embedding_(obj)
            v = obj.attribute('embedding_');
        end

        function v = get.kl_divergence_(obj)
            v = obj.attribute('kl_divergence_');
        end

        function v = get.history_(obj)
            v = obj.attribute('history_');
        end

        function v = get.learning_rate_(obj)
            v = obj.attribute('learning_rate_');
        end

        function v = get.n_iter_(obj)
            v = obj.attribute('n_iter_');
        end

        function v = get.fit_loop_(obj)
            v = obj.attribute('fit_loop_');
        end

        function v = get.n_features_in_(obj)
            v = obj.attribute('n_features_in_');
        end

        function varargout = get_feature_names_out(obj, varargin)
            %GET_FEATURE_NAMES_OUT  The Python method get_feature_names_out (keywords: input_features). The names of the embedding's columns, `tsne0`, `tsne1`, ... up to n_components - 1, as an array of str, as scikit-learn names them. `input_features` is only checked against the fitted features. Raises before fit.
            %   input_features: Accepted for scikit-learn compatibility: checked against the fitted features, never used
            %     (list|None, default null).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('get_feature_names_out', varargin{:});
        end
    end
end
