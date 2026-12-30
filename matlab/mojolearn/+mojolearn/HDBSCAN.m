classdef HDBSCAN < mojolearn.Model
%HDBSCAN  Hierarchical density-based clustering (HDBSCAN).
%
%   m = mojolearn.HDBSCAN(Name, Value, ...) makes an unfitted model (the constructor's checks run now, in the core);
%   m.fit(X, y, ...) fits it in place; m.apply_method(method, ...) reaches any method by its Python name.
%   X may be a table of numeric and logical variables (a cell of numbers is read as its numbers; a text or categorical variable is refused).
%
%   Parameters (name-value; [] is Python's None):
%     min_cluster_size: Smallest group of points that counts as a cluster (int, default 5).
%     min_samples: Number of neighbors used for the core distance; None means `min_cluster_size` (int|None, default null).
%     cluster_selection_epsilon: A selected cluster born below this distance is merged into its first parent above it (float, default 0.0).
%     max_cluster_size: Largest cluster the excess-of-mass selection may return; None (the default, as scikit-learn's) means no limit, as does 0 (int|None, default null).
%     metric: Distance metric: 'euclidean' (or 'l2', the default), 'manhattan' ('cityblock', 'l1'), 'chebyshev' ('infinity'), 'minkowski' (the power 'p', 2 when not given, and the weights 'w' in metric_params), 'seuclidean' (the variances 'V' in metric_params), 'mahalanobis' (the covariance 'V' or its inverse 'VI' in metric_params), 'cosine', 'correlation', 'sqeuclidean', 'canberra', 'braycurtis', 'haversine' (two columns, latitude and longitude in radians), the metrics of truth values 'hamming', 'jaccard', 'dice', 'rogerstanimoto', 'russellrao', 'sokalsneath' and 'yule' ('hamming' compares the values, the others read a value as nonzero or zero), or 'precomputed': X is then the square, symmetric matrix of the distances between the rows, not negative, infinite (or, in a sparse matrix, not stored) where two rows have no distance (core_distances_ and minimum_spanning_tree_ may then hold infinities, and the fit warns when the tree does). 'nan_euclidean' is the euclidean distance, X being finite. 'precomputed' keeps no centers, and prediction_data=True needs a metric other than 'precomputed', 'cosine', 'correlation', 'sqeuclidean' and 'yule' (str|int, default "euclidean").
%     metric_params: Keyword arguments of the metric, as scikit-learn passes them. 'seuclidean' needs 'V', one variance per feature. 'mahalanobis' needs 'V', the covariance matrix, or 'VI', its inverse (VI is used when both are given). 'minkowski' takes 'p', a power above 0 (at least 1 with algorithm='kd_tree' or 'ball_tree'), 2 when not given, and 'w', one non-negative weight per feature: the distance is the p-th root of the sum of w_i |x_i - y_i|^p. A list or an array gives a vector or a matrix; a language whose dicts hold single numbers names each element: 'w.0', 'w.1' or 'VI.0.0', 'VI.0.1', row by row. The other metrics take no keyword (dict|None, default null).
%     alpha: Distance scaling in the robust single linkage (float, default 1.0).
%     algorithm: How the core distances are found: 'auto' (the default) and 'brute' run the exact brute-force search; 'kd_tree' and 'ball_tree' build that tree over the rows (with `leaf_size`) and take each row's core distance from one k-nearest-neighbors query of it. The spanning tree of the mutual reachability is built the same way whatever the word. 'kd_tree' searches 'euclidean', 'manhattan', 'chebyshev', 'minkowski', 'seuclidean' and 'mahalanobis'; 'ball_tree' also 'canberra', 'braycurtis', 'haversine', 'hamming', 'jaccard', 'dice', 'rogerstanimoto', 'russellrao' and 'sokalsneath'; the other metrics need 'auto' or 'brute' (str, default "auto").
%     leaf_size: The leaf size of the tree of algorithm='kd_tree' or 'ball_tree', >= 1. It changes how the tree is searched, never the clusters. 'auto' and 'brute' do not read it (int, default 40).
%     n_jobs: Accepted for scikit-learn compatibility; the fit runs on every core of the device (int|None, default null).
%     cluster_selection_method: 'eom' selects by excess of mass; 'leaf' selects the leaves of the condensed tree (str|int, default "eom").
%     allow_single_cluster: Allow the result to be a single cluster (bool, default false).
%     store_centers: Which cluster centers the fit keeps: 'centroid' (centroids_: each cluster's mean weighted by probabilities_), 'medoid' (medoids_: the point of each cluster with the smallest probability-weighted sum of distances, in the metric, to its points), 'both', or None (neither). Not with metric='precomputed' (str|None, default null).
%     copy: Accepted for scikit-learn compatibility: the fit never writes into X, so copying it changes nothing (bool|str, default "warn").
%     prediction_data: Keep the condensed tree and build prediction data during `fit` (bool, default false).
%     gen_min_span_tree: Keep the minimum spanning tree of the mutual reachability graph that the fit builds, as minimum_spanning_tree_ (the hdbscan package's parameter). The tree is the one the clustering is computed from; keeping it costs n - 1 edges and no extra computation (bool, default false).
%     numeric_mode: Numeric mode for this estimator (str|None, default null). Kernels exist for: identical, fast.
%     device: Where the model is fitted: None uses this installation's device (str|None, default null). Kernels exist for: cpu, gpu; the loaded library runs one column (mojolearn.Model.column()).
%     devices: Distinct GPU indices to spread this estimator's fit and predictions over (the first the root); None runs on one device. The answers are the one-device answers. A CPU library does not read it (list|tuple|None, default null).
%   Methods: approximate_predict, membership_vector, dbscan_clustering, all_points_membership_vectors
%   Fitted attributes (properties): labels_, core_distances_, probabilities_, centroids_, medoids_, minimum_spanning_tree_, n_clusters_, n_outliers_, n_boruvka_rounds_, n_condensed_clusters_, n_features_in_, n_raw_data, condensed_parents_, condensed_lambdas_, exemplars_, deaths_, selected_clusters_, exemplar_label_offsets_, index_into_children_
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.

    properties (Dependent)
        labels_  % Cluster of each training point, or -1 for noise.
        core_distances_  % Distance from each point to its min_samples-th nearest neighbor.
        probabilities_  % Strength of each point's membership in its cluster, 0 for noise.
        centroids_  % Each cluster's mean, weighted by probabilities_, (n_clusters, n_features); present only with store_centers='centroid' or 'both'.
        medoids_  % Each cluster's medoid: its point, a row of X as given, with the smallest probability-weighted sum of distances, in the metric, to the cluster's points, (n_clusters, n_features); present only with store_centers='medoid' or 'both'.
        minimum_spanning_tree_  % The minimum spanning tree of the mutual reachability graph the clusters were computed from, present only with gen_min_span_tree=True, as the hdbscan package's minimum_spanning_tree_.to_numpy() gives it: a float64 array of shape (n_samples - 1, 3), one row per edge holding the two rows it joins (the lower row first) and their mutual reachability distance, sorted by distance with ties in row order. The distances are float32 values.
        n_clusters_  % Number of clusters found.
        n_outliers_  % Number of noise points.
        n_boruvka_rounds_  % Number of Boruvka rounds the minimum spanning tree took.
        n_condensed_clusters_  % Number of clusters in the condensed tree.
        n_features_in_  % Number of features seen during `fit`.
        n_raw_data  % The training rows (prediction_data=True). Its core name is `_raw_data`.
        condensed_parents_  % The condensed tree's parent of each edge (prediction_data=True).
        condensed_lambdas_  % The condensed tree's lambda of each edge (prediction_data=True).
        exemplars_  % The exemplar rows of the selected clusters (prediction_data=True).
        deaths_  % Each cluster's death lambda (prediction_data=True).
        selected_clusters_  % The selected clusters (prediction_data=True).
        exemplar_label_offsets_  % Where each cluster's exemplars start in exemplars_ (prediction_data=True).
        index_into_children_  % Each tree node's index into the condensed tree's children (prediction_data=True).
    end

    methods
        function obj = HDBSCAN(varargin)
            obj@mojolearn.Model('HDBSCAN', varargin{:});
        end

        function v = get.labels_(obj)
            v = obj.attribute('labels_');
        end

        function v = get.core_distances_(obj)
            v = obj.attribute('core_distances_');
        end

        function v = get.probabilities_(obj)
            v = obj.attribute('probabilities_');
        end

        function v = get.centroids_(obj)
            v = obj.attribute('centroids_');
        end

        function v = get.medoids_(obj)
            v = obj.attribute('medoids_');
        end

        function v = get.minimum_spanning_tree_(obj)
            v = obj.attribute('minimum_spanning_tree_');
        end

        function v = get.n_clusters_(obj)
            v = obj.attribute('n_clusters_');
        end

        function v = get.n_outliers_(obj)
            v = obj.attribute('n_outliers_');
        end

        function v = get.n_boruvka_rounds_(obj)
            v = obj.attribute('n_boruvka_rounds_');
        end

        function v = get.n_condensed_clusters_(obj)
            v = obj.attribute('n_condensed_clusters_');
        end

        function v = get.n_features_in_(obj)
            v = obj.attribute('n_features_in_');
        end

        function v = get.n_raw_data(obj)
            v = obj.attribute('_raw_data');
        end

        function v = get.condensed_parents_(obj)
            v = obj.attribute('condensed_parents_');
        end

        function v = get.condensed_lambdas_(obj)
            v = obj.attribute('condensed_lambdas_');
        end

        function v = get.exemplars_(obj)
            v = obj.attribute('exemplars_');
        end

        function v = get.deaths_(obj)
            v = obj.attribute('deaths_');
        end

        function v = get.selected_clusters_(obj)
            v = obj.attribute('selected_clusters_');
        end

        function v = get.exemplar_label_offsets_(obj)
            v = obj.attribute('exemplar_label_offsets_');
        end

        function v = get.index_into_children_(obj)
            v = obj.attribute('index_into_children_');
        end

        function varargout = approximate_predict(obj, varargin)
            %APPROXIMATE_PREDICT  The Python method approximate_predict (keywords: device). Assign new points to the clusters of the fitted clusterer without refitting: each point of `points_to_predict` (one row per point, the features the fit saw) takes the cluster of its nearest training point in mutual reachability distance, or -1 (noise) when that neighbor is noise or the point falls outside its cluster's lambda range. Returns (labels, probabilities): int32 labels and float32 membership strengths, one each per point. Needs a clusterer fitted with prediction_data=True; raises ValueError for an empty input, a non-finite value or another number of features.
            %   device: Where the computation runs: None where the clusterer runs; 'gpu' or 'cpu' must name that same
            %     side (str|None, default null).
            %   Returns labels: Cluster of each point, -1 where its nearest mutual-reachability neighbor is noise or it
            %     falls outside its cluster's lambda range.
            %   Returns probabilities: Strength of each point's membership in its predicted cluster.
            [varargout{1:max(nargout, 1)}] = obj.apply_method('approximate_predict', varargin{:});
        end

        function varargout = membership_vector(obj, varargin)
            %MEMBERSHIP_VECTOR  The Python method membership_vector (keywords: batch_size, device). The soft cluster membership of new points: a float32 array with one row per point of `points_to_predict` and one column per cluster (n_clusters_ columns, none when the fit found no cluster). Each row combines the point's distance to every cluster's exemplars with its outlier membership along the condensed tree, scaled so the row sums to the point's probability of being in some cluster. Each row is computed alone, so batch_size does not change the result. Needs a clusterer fitted with prediction_data=True; raises ValueError for an empty input, a non-finite value, another number of features or a batch_size below 1.
            %   batch_size: Maximum number of points computed per call; rows are independent, so it does not change the
            %     result. Must be positive (int, default 4096).
            %   device: Where the computation runs: None where the clusterer runs; 'gpu' or 'cpu' must name that same
            %     side (str|None, default null).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('membership_vector', varargin{:});
        end

        function varargout = dbscan_clustering(obj, varargin)
            %DBSCAN_CLUSTERING  The Python method dbscan_clustering (keywords: cut_distance, min_cluster_size). The clusters of the training points when the fitted hierarchy is cut at one distance, as DBSCAN without border points would give them: points joined by a chain of mutual reachability distances below `cut_distance` share a cluster. An int32 array with one label per row the fit saw, -1 for the points of a cluster smaller than `min_cluster_size`. Clusters are numbered from 0 in the order of their first rows; scikit-learn forms the same clusters and may number them in another order. Needs a clusterer fitted with gen_min_span_tree=True; raises ValueError otherwise.
            %   cut_distance: The mutual reachability distance at which the hierarchy is cut; merges at this distance or
            %     above it are undone (float, required).
            %   min_cluster_size: Clusters of fewer points are noise, -1 (int, default 5).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('dbscan_clustering', varargin{:});
        end

        function varargout = all_points_membership_vectors(obj, varargin)
            %ALL_POINTS_MEMBERSHIP_VECTORS  The Python method all_points_membership_vectors (keywords: batch_size, device). The soft cluster membership of every training point: a float32 array with one row per row the fit saw and one column per cluster (n_clusters_ columns, none when the fit found no cluster), computed as membership_vector computes it for new points, with the training points' own outlier memberships. Takes no points. Needs a clusterer fitted with prediction_data=True; raises ValueError for a batch_size below 1.
            %   batch_size: Maximum number of training rows computed per call; rows are independent, so it does not
            %     change the result. Must be positive (int, default 4096).
            %   device: Where the computation runs: None where the clusterer runs; 'gpu' or 'cpu' must name that same
            %     side (str|None, default null).
            [varargout{1:max(nargout, 1)}] = obj.apply_method('all_points_membership_vectors', varargin{:});
        end
    end
end
