classdef KNeighborsClassifier < mojolearn.Model
%KNEIGHBORSCLASSIFIER  Classifier that votes among the k nearest training points.
%
%   m = mojolearn.KNeighborsClassifier(Name, Value, ...) makes an unfitted model (the constructor's checks run now, in the core);
%   m.fit(X, y, ...) fits it in place; m.apply_method(method, ...) reaches any method by its Python name.
%   X may be a table of numeric and logical variables (a cell of numbers is read as its numbers; a text or categorical variable is refused).
%
%   Parameters (name-value; [] is Python's None):
%     n_neighbors: Number of neighbors that vote (int, default 5).
%     weights: 'uniform' (or None) gives every neighbor one vote; 'distance' weighs a neighbor by the inverse of its distance (str|None, default "uniform").
%     algorithm: How the neighbours are searched; every choice returns the same exact neighbours and so the same predictions. 'brute' compares every query with every fitted row. 'kd_tree' and 'ball_tree' build that tree over the fitted rows (with `leaf_size`) and search it; a KD tree serves the euclidean, manhattan, chebyshev and minkowski metrics, a ball tree those and canberra, braycurtis and haversine. 'rbc' searches a random ball cover. 'auto' (the default) lets the library choose: the brute-force search; for `radius_neighbors` a random ball cover on a GPU, and a tree under canberra, braycurtis or minkowski with p below 1, which the ball cover does not bound ('brute' compares every row under them too). `execution_` says what answered the last search (str, default "auto").
%     leaf_size: The number of rows at which a tree of algorithm='kd_tree' or 'ball_tree' stops splitting. It changes the speed and memory of a tree search, not its result; the brute-force search does not read it (int, default 30).
%     p: Minkowski exponent of metric='minkowski' (or 'lp'). The other metrics have none: with them p is ignored, as in scikit-learn (float, default 2).
%     metric: Distance, by name, as `NearestNeighbors` takes it: the default 'minkowski' with p=2 is the euclidean distance; `effective_metric_` names the distance used. 'seuclidean' and 'mahalanobis' need metric_params. 'haversine' takes two features, latitude and longitude in radians. 'hamming' and the truth-value metrics 'dice', 'rogerstanimoto', 'russellrao', 'sokalsneath' and 'yule' (a feature is true where it is not 0) are searched by a ball tree, or with algorithm='brute', and for 'yule', by every row; 'jaccard' reads each row as a fingerprint, as 'tanimoto' does (str, default "minkowski").
%     metric_params: Keyword arguments of the metric, as scikit-learn passes them. 'minkowski' (or 'lp') takes 'p', the exponent, which wins over the parameter p, and 'w', one non-negative weight per feature: the distance is (sum of w_i |x_i - y_i|^p)^(1/p). 'seuclidean' needs 'V', one variance per feature. 'mahalanobis' needs 'V', the covariance matrix, or 'VI', its inverse (VI is used when both are given). A list or an array gives a vector or a matrix; a language whose dicts hold single numbers names each element: 'w.0', 'w.1' or 'VI.0.0', 'VI.0.1', row by row. No other metric takes a keyword (dict|None, default null).
%     n_jobs: Accepted for scikit-learn compatibility; ignored (int|None, default null).
%     query_tile: Queries processed per pass; it changes memory use only, never the answer (0 lets the library choose) (int, default 0).
%     device: Where the model is fitted and predicts: None uses this installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU installation (str|None, default null). Kernels exist for: cpu, gpu; the loaded library runs one column (mojolearn.Model.column()).
%     devices: Distinct GPU indices to spread this estimator's predict, predict_proba, kneighbors and radius_neighbors over: the query rows go to the devices in blocks of rows_per_shard rows, block r to device r mod the device count, each device answering from its own copy of the fit (made once per fit and reused by every later call); with reference_rows_per_shard the fitted rows are split instead. None runs on one device. The fit is the one-device fit, and the answers are the one-device answers. A CPU library does not read it (list|tuple|None, default null).
%     rows_per_shard: With devices given: the query rows each device answers at a time; None: 128 (int|None, default null).
%     reference_rows_per_shard: With devices given: split the fitted rows into blocks of this many rows, block r held only by device r mod the device count, so a fit larger than one GPU's memory can be searched; predict, predict_proba and kneighbors merge every block's candidates per query row (brute-force search only: algorithm 'auto' or 'brute'). None: every device holds the whole fit (int|None, default null).
%   Methods: kneighbors, kneighbors_graph, radius_neighbors, radius_neighbors_graph
%   Fitted attributes (properties): classes_, n_samples_fit_, execution_, n_fit_X, n_y, n_features_in_, used_query_tile_, effective_metric_, effective_metric_params_, n_candidate_distances_, outputs_2d_, n_classes_per_output_
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.

    properties (Dependent)
        classes_  % Sorted unique labels (one list per output for a 2-D `y`).
        n_samples_fit_  % Number of training samples.
        execution_  % Three integers about the last search since the fit: 1 when it ran on the device the estimator was asked to run on; what answered it (0 the brute-force search, 1 the random ball cover, 2 the KD tree, 3 the ball tree); and the route of a tree or a ball cover (0 it was walked, 1 every row was read, which is cheaper for a small tree or many features; the answer is the same). A tree search that could not run on the device asked for raises RuntimeError. Raises AttributeError before any search.
        n_fit_X  % The fitted rows (scikit-learn's private _fit_X). Its core name is `_fit_X`.
        n_y  % The fitted targets, one row per output (class codes for a classifier). Its core name is `_y`.
        n_features_in_  % Number of features seen at `fit`.
        used_query_tile_  % Query batch size the last query ran with.
        effective_metric_  % The distance the search uses: the metric, or 'euclidean' / 'manhattan' for metric='minkowski' with p=2 / p=1.
        effective_metric_params_  % The metric's extra parameters: {'p': p} for metric='minkowski' at a p other than 1 and 2, with metric_params' 'w', 'V' or 'VI' as given beside it, else empty.
        n_candidate_distances_  % Set by an ``algorithm='rbc'`` search: the number of distances the ball cover computed; absent before one.
        outputs_2d_  % Whether `y` was 2-D at `fit`.
        n_classes_per_output_  % The number of classes of each output column of a fit on a 2-D `y` (None for a 1-D `y`).
    end

    methods
        function obj = KNeighborsClassifier(varargin)
            obj@mojolearn.Model('KNeighborsClassifier', varargin{:});
        end

        function v = get.classes_(obj), v = obj.attribute('classes_'); end
        function v = get.n_samples_fit_(obj), v = obj.attribute('n_samples_fit_'); end
        function v = get.execution_(obj), v = obj.attribute('execution_'); end
        function v = get.n_fit_X(obj), v = obj.attribute('_fit_X'); end
        function v = get.n_y(obj), v = obj.attribute('_y'); end
        function v = get.n_features_in_(obj), v = obj.attribute('n_features_in_'); end
        function v = get.used_query_tile_(obj), v = obj.attribute('used_query_tile_'); end
        function v = get.effective_metric_(obj), v = obj.attribute('effective_metric_'); end
        function v = get.effective_metric_params_(obj), v = obj.attribute('effective_metric_params_'); end
        function v = get.n_candidate_distances_(obj), v = obj.attribute('n_candidate_distances_'); end
        function v = get.outputs_2d_(obj), v = obj.attribute('outputs_2d_'); end
        function v = get.n_classes_per_output_(obj), v = obj.attribute('n_classes_per_output_'); end

        function varargout = kneighbors(obj, varargin)
            %KNEIGHBORS  The Python method kneighbors (keywords: n_neighbors, return_distance). Find the `n_neighbors` nearest fitted rows of each row of `X` under the estimator's metric. Returns `(distances, indices)`, each of shape (n_queries, n_neighbors) with the nearest first: float32 distances and int64 row indices into the fitted data; with `return_distance=False` only `indices`. A query row equal to a fitted row finds that row as its own nearest neighbor; `X` None queries the fitted rows, each row left out of its own neighbors. Raises before fit and when `n_neighbors` is not between 1 and the number of fitted rows (below it when `X` is None).
            %   n_neighbors: Neighbors per query; None uses the constructor's `n_neighbors`. Must be between 1 and
            %     `n_samples_fit_` (int|None, default null).
            %   return_distance: Return the distances as well as the indices (bool, default true).
            %   Returns distances: Distance to each neighbor, nearest first, in the chosen metric; not returned when
            %     return_distance is False.
            %   Returns indices: Row indices of the neighbors into the fitted data, nearest first.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('kneighbors', varargin{:});
        end

        function varargout = kneighbors_graph(obj, varargin)
            %KNEIGHBORS_GRAPH  The Python method kneighbors_graph (keywords: n_neighbors, mode). The `n_neighbors` nearest fitted rows of each row of `X` as a sparse matrix of shape (n_queries, n_samples_fit_) in CSR form: `indptr` (n_queries + 1 values), `indices` (fitted-row columns, nearest first) and `data`, 1.0 for each neighbor with `mode='connectivity'` or its distance with `mode='distance'`. The neighbors are exactly those `kneighbors(X, n_neighbors)` returns; `X` None uses the fitted rows, each row left out of its own neighbors. Raises before fit and when `n_neighbors` is not between 1 and the number of fitted rows (below it when `X` is None).
            %   n_neighbors: Neighbors per query; None uses the constructor's `n_neighbors`. Must be between 1 and
            %     `n_samples_fit_` (int|None, default null).
            %   mode: 'connectivity' stores 1.0 for every neighbor, 'distance' its distance (str, default
            %     "connectivity").
            %   Returns data: 1.0 for every neighbor ('connectivity') or its distance ('distance').
            %   Returns indices: Column (fitted row) indices of the stored entries, nearest first.
            %   Returns indptr: Row starts of the CSR graph (n_queries + 1 values, row i's entries from i *
            %     n_neighbors).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('kneighbors_graph', varargin{:});
        end

        function varargout = radius_neighbors(obj, varargin)
            %RADIUS_NEIGHBORS  The Python method radius_neighbors (keywords: radius, return_distance, sort_results). Find every fitted row within `radius` of each query row. The answer is compressed by rows: `indptr` (n_queries + 1 int32 values), then `indices` (int64 fitted-row indices) and `distances` (float32, aligned with indices), where query i's neighbors are entries indptr[i] to indptr[i + 1]; with `return_distance=False` the distances are left out. Each row's entries are in index order unless `sort_results=True` sorts them by increasing distance. `X` None queries the fitted rows, each row left out of its own neighbors. Raises before fit and for a radius that is not positive and finite.
            %   radius: Search radius; None uses the constructor's `radius`. Must be positive and finite (float|None,
            %     default null).
            %   return_distance: Return the distances as well as the indices. `sort_results=True` requires it (bool,
            %     default true).
            %   sort_results: Sort each row by increasing distance (ties by the lower index) (bool, default false).
            %   Returns indptr: Row starts: query i's neighbors are entries indptr[i] to indptr[i + 1] of indices and
            %     distances (n_queries + 1 values).
            %   Returns indices: Row indices into the fitted data, row after row.
            %   Returns distances: The distances, aligned with indices; not returned when return_distance is False.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('radius_neighbors', varargin{:});
        end

        function varargout = radius_neighbors_graph(obj, varargin)
            %RADIUS_NEIGHBORS_GRAPH  The Python method radius_neighbors_graph (keywords: radius, mode, sort_results). The radius neighbors of each query row as a sparse matrix of shape (n_queries, n_fitted_rows) in CSR form: `indptr` (n_queries + 1 values), `indices` (fitted-row columns) and `data`, 1.0 for each neighbor with `mode='connectivity'` or its distance with `mode='distance'`. `X` None uses the fitted rows, each row left out of its own neighbors. Raises before fit and for a radius that is not positive and finite.
            %   radius: Search radius; None uses the constructor's `radius` (float|None, default null).
            %   mode: 'connectivity' stores 1.0 for every neighbor, 'distance' its distance (str, default
            %     "connectivity").
            %   sort_results: Store each row's entries by increasing distance (bool, default false).
            %   Returns data: 1.0 for every neighbor ('connectivity') or its distance ('distance').
            %   Returns indices: Column (fitted row) indices of the stored entries.
            %   Returns indptr: Row starts of the CSR graph (n_queries + 1 values).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('radius_neighbors_graph', varargin{:});
        end
    end
end
