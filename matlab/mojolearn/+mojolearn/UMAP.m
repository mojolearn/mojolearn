classdef UMAP < mojolearn.Model
%UMAP  Uniform Manifold Approximation and Projection (UMAP) embedding.
%
%   m = mojolearn.UMAP(Name, Value, ...) makes an unfitted model (the constructor's checks run now, in the core);
%   m.fit(X, y, ...) fits it in place; m.apply_method(method, ...) reaches any method by its Python name.
%   X may be a table of numeric and logical variables (a cell of numbers is read as its numbers; a text or categorical variable is refused).
%
%   Parameters (name-value; [] is Python's None):
%     n_neighbors: Size of the local neighborhood. A fit over no more rows than n_neighbors uses n_samples - 1 and warns, as umap-learn does; the neighbor graph needs each row and at least one other, so a fit of two rows uses 2 where umap-learn uses 1 (and warns only when n_neighbors is above 2). A fit of one row returns a zero embedding with no graph, as umap-learn does, and its transform is refused (int, default 15).
%     n_components: Embedding dimension (int, default 2).
%     metric: Distance metric of the neighbor graph: 'euclidean' ('l2'), 'sqeuclidean', 'cosine', 'correlation', 'manhattan' ('l1', 'cityblock', 'taxicab'), 'chebyshev' ('linf', 'linfinity', 'infinity'), 'minkowski', 'canberra', 'braycurtis', 'haversine' (two columns, latitude and longitude in radians), 'hamming', 'seuclidean' ('standardised_euclidean') and 'mahalanobis' (see metric_kwds), the metrics of truth values (a coordinate is true when it is not 0) 'jaccard', 'dice', 'rogerstanimoto' ('sokalmichener'), 'russellrao', 'sokalsneath' and 'yule', or 'precomputed', which takes the neighbors' distances as a sparse X (str, default "euclidean").
%     metric_kwds: Metric arguments: 'p' (above 0, default 2.0) for 'minkowski', 'sigma' (one variance per feature) for 'seuclidean', 'vinv' (the inverse covariance, n_features x n_features) for 'mahalanobis'. The two arrays may be left out with two features only, where they are ones and the identity (dict|None, default null).
%     output_metric: Metric of the embedding space, whose distance and gradient the layout and transform use. Any number of components: 'euclidean' ('l2'), 'manhattan' ('l1', 'taxicab'), 'chebyshev' ('linf', 'linfty', 'linfinity'), 'minkowski', 'seuclidean' ('standardised_euclidean'), 'wminkowski' ('weighted_minkowski'), 'mahalanobis', 'canberra', 'braycurtis', 'cosine', 'correlation', 'softmax_hellinger', 'hyperboloid', 'hellinger' (two rows whose coordinates differ in sign are at distance 0 and do not move each other) and 'symmetric_kl' (defined between rows of one sign; a layout that leaves them is refused as non-finite). A fixed number: 'haversine' (2: polar angle and azimuth in radians on the unit sphere), 'spherical_gaussian_energy' (3), 'diagonal_gaussian_energy' (4) and 'gaussian_energy' (5: a mean, two variances and an angle). The start of the layout lies in [0, 10] in each component (see init). densmap=True takes 'euclidean' only (str, default "euclidean").
%     output_metric_kwds: Keyword arguments of output_metric: 'p' (default 2.0) for 'minkowski' and 'wminkowski', 'w' (one weight per component) for 'wminkowski', 'sigma' (one variance per component) for 'seuclidean', 'vinv' (the inverse covariance, n_components x n_components) for 'mahalanobis', 'z' (default 1e-11, added to every coordinate) for 'symmetric_kl'. The arrays may be left out with n_components=2 only, where they are ones and the identity (dict|None, default null).
%     n_epochs: Optimization epochs of the fit; None runs 500 for at most 10,000 rows and 200 above, and 200 more with densmap=True. transform refines new rows for a third of the given epochs, and for 100 with None (int|None, default null).
%     learning_rate: Initial learning rate of the layout (float, default 1.0).
%     init: Start of the layout: 'spectral', 'multi_component', 'tswspectral', 'recursive', 'random', 'pca' or an array of shape (n_samples, n_components). 'tswspectral' is the start of 'spectral' found by LOBPCG from a truncated singular value decomposition of the graph; below 5 (n_components + 1) + 1 rows it takes a direct eigensolver. 'recursive' coarsens the graph by label propagation until at most 256 parts are left (few enough for a direct spectral start; the bound is this library's), lays out the coarsest graph from its spectral start with the settings of the fit, and then lays out each finer graph from the places of its parts; a graph too small to coarsen takes the spectral start. Each component of every start is rescaled to run from 0 to 10 before the layout, as umap-learn does; a component whose values are all equal starts at 0. A little normal noise, drawn from random_state and so the same on every run, is added before that to every start but 'random' and an array without equal rows; an array with two equal rows takes 0.001 times the mean distance of a row to its nearest other row (str|array, default "spectral").
%     min_dist: Minimum distance between embedded points (float, default 0.1).
%     spread: Scale of the embedded points (float, default 1.0).
%     low_memory: Accepted for umap-learn compatibility; the answer does not depend on it (bool, default true).
%     n_jobs: Accepted for umap-learn compatibility; the work is always parallel and the answer does not depend on it (int, default -1).
%     set_op_mix_ratio: Mix of fuzzy union (1) and intersection (0) (float, default 1.0).
%     local_connectivity: Number of nearest neighbors assumed connected (float, default 1.0).
%     repulsion_strength: Weight of the negative samples (float, default 1.0).
%     negative_sample_rate: Negative samples per positive sample (int, default 5).
%     transform_queue_size: Must be 4.0 (umap-learn's approximate search; `neighbors` chooses the search here) (float, default 4.0).
%     a: Curve parameter a; None fits it from min_dist and spread (float|None, default null).
%     b: Curve parameter b; None fits it from min_dist and spread (float|None, default null).
%     random_state: Seed of the layout. Also takes a `RandomStream`: each fit draws its next seed from the stream, so repeated fits differ in a reproducible sequence, and inside a search, a cross-validation function or a meta-estimator every fit draws its own seed (an integer gives every fit the same seed). IterativeImputer, the conformal classes and the causal estimators give every fit of their estimator within one of their calls the same seed, as the per-step and per-fold copies of the libraries they follow each start from a copy of the generator; a Bagging sets its members' seeds from its own (int|estimator, default 0).
%     angular_rp_forest: Must be False: no random projection forest is built (bool, default false).
%     target_n_neighbors: Neighbors of the target graph; -1 uses `n_neighbors` (int, default -1).
%     target_metric: How a supervised fit reads y. 'categorical': y holds one label per row, the label -1 marking an unlabeled row; an edge between two different labels is weakened by exp(-2.5 / (1 - target_weight)), and one with an unlabeled end by exp(-1). 'ordinal' and 'count': y holds one number per row, and an edge is weakened by exp(-2.5 d / (1 - target_weight)) with d the distance of its two numbers, on a scale where the least and the greatest value of y are 2 apart: their difference for 'ordinal', and for 'count' (whole numbers from 0 up) the sum of the Poisson log probabilities between them at the mean of y. 'string': y holds one text per row, and an edge is weakened by the same factor with d the edit distance of its two texts (the insertions, deletions and substitutions of one character that turn one into the other) divided by a third of the longest text's length, at most 1. Any other name: y is continuous, one row of numbers per sample, and a neighbor graph over y in that metric is intersected with the graph of X at target_weight: 'euclidean' ('l2'), 'manhattan' ('l1', 'cityblock', 'taxicab'), 'chebyshev' ('linf', 'linfty', 'linfinity', 'infinity'), 'minkowski', 'sqeuclidean' or 'cosine' (str, default "categorical").
%     target_metric_kwds: Keyword arguments of target_metric; only {'p': value} with target_metric='minkowski' (p > 0, default 2.0) (dict|None, default null).
%     target_weight: Weight of the target in the graph, in [0, 1] (float, default 0.5).
%     transform_seed: Seed of transform's draws, as umap-learn's; `random_state` seeds the fit alone. It may be changed after a fit (int, default 42).
%     transform_mode: Must be 'embedding' (str, default "embedding").
%     force_approximation_algorithm: Must be False: `neighbors='ivf'` asks for the approximate search (bool, default false).
%     verbose: Accepted for umap-learn compatibility; nothing is printed (bool, default false).
%     tqdm_kwds: Accepted for umap-learn compatibility; no progress bar is shown (dict|None, default null).
%     unique: Whether equal rows of X are fitted as one. The layout is then that of the distinct rows alone, in the order of their first appearance, each with the target of its first appearance, and equal rows have the same coordinates in `embedding_`; `graph_` and the graph's other attributes are the distinct rows'. An `init` array and `precomputed_knn` hold one row per distinct row. A graph given to `fit` is fitted as it is (bool, default false).
%     densmap: densMAP: with True the layout also preserves local density, by adding to the objective the correlation between the logarithms of each row's local radius in the input space and in the embedding (Narayan, Berger and Cho, 2021). The term is carried by the last dens_frac of the epochs at the weight dens_lambda; with n_epochs=None the layout runs 200 more epochs. The same seed gives the same embedding on every device. A model fitted with densmap=True does not transform new rows (bool, default false).
%     dens_lambda: densMAP: the weight of the density term, 0 or more; a larger value preserves density at the expense of the UMAP objective. Read only with densmap=True (float, default 2.0).
%     dens_frac: densMAP: the fraction of the epochs, counted from the end, whose objective carries the density term, in [0, 1]; the epochs before them optimize the UMAP objective alone. Read only with densmap=True (float, default 0.3).
%     dens_var_shift: densMAP: a small number added to the variance of the embedding's log radii in the density term, 0 or more, which keeps the term finite when the radii barely differ (float, default 0.1).
%     output_dens: With True the fit also computes the local radius of every row in the input space and in the embedding, read as rad_orig_ and rad_emb_ after the fit; it can be used with densmap=False to measure the density an ordinary UMAP embedding kept. In Python fit_transform then returns the tuple (embedding, rad_orig_, rad_emb_) (bool, default false).
%     disconnection_distance: A neighbor at this distance or farther is no edge of the graph. A row left without an edge has NaN coordinates in `embedding_`, and so has a new row of transform; `_knn_indices` and `_knn_dists` hold -1 and infinity for such a neighbor. None cuts at the metric's greatest distance, 2 for 'cosine' and 'correlation' and 1 for 'jaccard' and 'dice', and nowhere with the other metrics. With metric='precomputed' only a given value cuts (float|None, default null).
%     precomputed_knn: The k nearest rows of each row of X, found before the fit, which then searches none: (indices, distances), two matrices of the same shape with one row per sample and at least n_neighbors columns, nearest first, each row itself among its neighbors. More columns than n_neighbors are left unread. A third entry must be None. `metric` still names the distance they were measured by: transform searches the training rows with it. In a language without nested values, one matrix with the indices above the distances (tuple|array|None, default null).
%     compatibility_layout: Must be None: there is one layout (None, default null).
%     optimizer: Must be None: there is one layout (None, default null).
%     negative_selection_range: Must be 200000 (a setting of umap-learn's own layouts) (int, default 200000).
%     negative_sample_scale: Must be None (a setting of umap-learn's own layouts) (None, default null).
%     exclude_graph_neighbors: Must be False (a setting of umap-learn's own layouts) (bool, default false).
%     negative_sample_scale_adaptation_samples: Must be 128 (a setting of umap-learn's own layouts) (int, default 128).
%     recursive_coarsening_ratio: How many times fewer rows each coarser graph of init='recursive' has, about: 2, 3 or 4. One row in that many, drawn from random_state, begins a part, and the others join the part of their heaviest neighbor; at 1 nothing would be coarser, and above 4 too few rows would begin a part for most rows to have one beside them. No other start reads it (int, default 4).
%     nearest_neighbor_backend: Must be 'auto': `neighbors` chooses the search (str, default "auto").
%     coarse_layout_weights: The weights a coarser graph of init='recursive' is laid out by. 'fuzzy_union' takes the sum of the weights between two parts; 'transition' the mean of that sum over each of the two parts' whole weight to the others. No other start reads it (str, default "transition").
%     coarsen_on_layout_weights: Whether the next coarser graph of init='recursive' is made from the weights the last one is laid out by; False makes it from the sums of 'fuzzy_union'. No other start reads it (bool, default true).
%     init_rescale: Cannot be changed: every component of a start is rescaled to run from 0 to 10 (str, default "isotropic").
%     init_scale_factor: Must be 1.0: every component of a start is rescaled to run from 0 to 10 (float, default 1.0).
%     recursive_init_kwds: Must be None: `recursive_coarsening_ratio`, `coarse_layout_weights` and `coarsen_on_layout_weights` set the recursive start (None, default null).
%     neighbors: 'exact' neighbor search, or 'ivf' (approximate, euclidean only) (str, default "exact").
%     numeric_mode: Numeric mode for this estimator; None uses the package default (str|None, default null). Kernels exist for: identical, fast.
%     device: Where the model is fitted and predicts: None uses this installation's device, 'cpu' runs on the CPU and 'gpu' requires a GPU installation (str|None, default null). Kernels exist for: cpu, gpu; the loaded library runs one column (mojolearn.Model.column()).
%     devices: Distinct GPU indices to spread this estimator's fit and predictions over (the first the root); None runs on one device. The answers are the one-device answers. A CPU library does not read it (list|tuple|None, default null).
%   Methods: get_feature_names_out
%   Fitted attributes (properties): embedding_, n_raw_data, a_, b_, n_n_neighbors, n_knn_indices, n_knn_dists, n_sigmas, n_rhos, rad_orig_, rad_emb_, n_features_in_, input_copied_, graph_
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.

    properties (Dependent)
        embedding_  % The embedding of the training rows.
        n_raw_data  % The training rows transform embeds new rows against (umap-learn's private _raw_data). Its core name is `_raw_data`.
        a_  % Curve parameter a the layout used (given, or derived from min_dist and spread).
        b_  % Curve parameter b the layout used (given, or derived from min_dist and spread).
        n_n_neighbors  % The n_neighbors the fit used (umap-learn's name): n_neighbors, or n_samples - 1 (at least 2) when that is smaller; after a fit of one row, n_neighbors. Its core name is `_n_neighbors`.
        n_knn_indices  % The nearest neighbors of each training row that the neighbor graph was built from, an int32 array of shape (n_samples, n_neighbors) with n_neighbors as the fit used it: each row first (at distance 0), then its neighbors from nearest to farthest (umap-learn's _knn_indices). Raises AttributeError for a model fitted from a supplied graph or on one row. Its core name is `_knn_indices`.
        n_knn_dists  % The distances to the neighbors in _knn_indices under the fit's metric, a float32 array of shape (n_samples, n_neighbors), each row ascending from 0 (umap-learn's _knn_dists). Raises AttributeError for a model fitted from a supplied graph or on one row, as _knn_indices. Its core name is `_knn_dists`.
        n_sigmas  % The bandwidth of each training row from the smooth k-nearest-neighbor search: the sigma at which the row's memberships exp(-(d - rho) / sigma) over its other neighbors sum to log2(n_neighbors), a float32 array of shape (n_samples,) (umap-learn's _sigmas). Taken from the data's graph, before a supervised target is mixed in. Raises AttributeError for a model fitted from a supplied graph or on one row, as _knn_indices. Its core name is `_sigmas`.
        n_rhos  % The local connectivity distance of each training row: the local_connectivity-th smallest positive distance among its neighbors, interpolated between two of them for a fractional local_connectivity, a float32 array of shape (n_samples,) (umap-learn's _rhos). Taken from the data's graph, before a supervised target is mixed in. Raises AttributeError for a model fitted from a supplied graph or on one row, as _knn_indices. Its core name is `_rhos`.
        rad_orig_  % The logarithm of each training row's local radius in the input space, a float32 array of shape (n_samples,): the mean of the squared distances to the row's graph neighbors, weighted by their memberships, plus 1e-8. A neighbor whose membership is below the largest one over the number of epochs is left out (over the default number when 10 or fewer are asked), as in the layout. NaN for a row without a neighbor. Set only by a fit with output_dens=True; AttributeError otherwise.
        rad_emb_  % The logarithm of each training row's local radius in the embedding, a float32 array of shape (n_samples,), from the embedding's own nearest-neighbor graph with the n_neighbors the fit used: the mean of the distances (not squared, as in umap-learn) to the row's graph neighbors, weighted by their memberships, plus 1e-8. NaN for a row without a neighbor. Set only by a fit with output_dens=True; AttributeError otherwise.
        n_features_in_  % Number of features seen during `fit`.
        input_copied_  % Whether X had to be copied to C-order float32.
        graph_  % The fuzzy simplicial set of the training rows in CSR form (data, indices, indptr).
    end

    methods
        function obj = UMAP(varargin)
            obj@mojolearn.Model('UMAP', varargin{:});
        end

        function v = get.embedding_(obj), v = obj.attribute('embedding_'); end
        function v = get.n_raw_data(obj), v = obj.attribute('_raw_data'); end
        function v = get.a_(obj), v = obj.attribute('a_'); end
        function v = get.b_(obj), v = obj.attribute('b_'); end
        function v = get.n_n_neighbors(obj), v = obj.attribute('_n_neighbors'); end
        function v = get.n_knn_indices(obj), v = obj.attribute('_knn_indices'); end
        function v = get.n_knn_dists(obj), v = obj.attribute('_knn_dists'); end
        function v = get.n_sigmas(obj), v = obj.attribute('_sigmas'); end
        function v = get.n_rhos(obj), v = obj.attribute('_rhos'); end
        function v = get.rad_orig_(obj), v = obj.attribute('rad_orig_'); end
        function v = get.rad_emb_(obj), v = obj.attribute('rad_emb_'); end
        function v = get.n_features_in_(obj), v = obj.attribute('n_features_in_'); end
        function v = get.input_copied_(obj), v = obj.attribute('input_copied_'); end
        function v = get.graph_(obj), v = obj.attribute('graph_'); end

        function varargout = get_feature_names_out(obj, varargin)
            %GET_FEATURE_NAMES_OUT  The Python method get_feature_names_out (keywords: input_features). The names of the embedding's columns, `umap0`, `umap1`, ... up to n_components - 1, as an array of str. `input_features` is only checked against the fitted features. Raises before fit.
            %   input_features: Accepted for scikit-learn compatibility: checked against the fitted features, never used
            %     (list|None, default null).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('get_feature_names_out', varargin{:});
        end
    end
end
