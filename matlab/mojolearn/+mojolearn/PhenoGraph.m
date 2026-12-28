classdef PhenoGraph < mojolearn.Model
%PHENOGRAPH  PhenoGraph clustering of single-cell or cytometry data.
%
%   m = mojolearn.PhenoGraph(Name, Value, ...) makes an unfitted model (the constructor's checks run now, in the core);
%   m.fit(X, y, ...) fits it in place; m.apply_method(method, ...) reaches any method by its Python name.
%   X may be a table of numeric and logical variables (a cell of numbers is read as its numbers; a text or categorical variable is refused).
%
%   Parameters (name-value; [] is Python's None):
%     clustering_algo: Community detection on the graph: 'louvain' or 'leiden' (str, default "louvain").
%     k: Number of nearest neighbors of each sample, at least 1 and fewer than the number of samples. Not read for a precomputed kNN graph (int, default 30).
%     directed: False makes the neighbor graph symmetric before clustering, as prune says. True clusters it as a directed graph, each sample pointing at its own neighbors: Louvain then reads every edge in both directions (an edge and its reverse add up), and Leiden uses the directed form of its partition type (for modularity, the null model in which an edge from i to j is expected in proportion to the out-weight of i times the in-weight of j). `graph_` is then the directed graph. Ignored when prune is True, as in phenograph. phenograph's Leiden visits the nodes in a seeded random order; here the order is fixed by `seed`, so the same call always returns the same labels (bool, default false).
%     prune: False keeps every edge of either direction at the mean of its two weights (a missing direction counts as 0); True keeps only mutual edges at the product of the two weights, and takes precedence over directed (bool, default false).
%     min_cluster_size: Samples in a community of this many samples or fewer are labelled -1 (int, default 10).
%     jaccard: True weighs each edge by the Jaccard index of the two samples' neighbor lists. False weighs it by a Gaussian kernel of the distance d between the two samples (primary_metric's), exp(-d^2 / 2) / sqrt(2 pi) (phenograph's kernel, whose width is fixed at 1). With a precomputed neighbor graph the distances are its stored values, which False requires (bool, default true).
%     primary_metric: Distance of the nearest-neighbor search: 'euclidean', 'manhattan', 'correlation' (1 minus the Pearson correlation of the two rows) or 'cosine' (1 minus their cosine similarity). 'minkowski' is the euclidean distance, as in phenograph. With jaccard=False the Gaussian kernel weighs this distance. Not used for a precomputed kNN graph (str, default "euclidean").
%     n_jobs: Accepted for compatibility; the computation always uses the whole device (or every core of the CPU) (int|None, default -1).
%     q_tol: Louvain: the minimum modularity gain for another level (float, default 0.001).
%     louvain_time_limit: Accepted for compatibility; Louvain runs until it converges (int, default 2000).
%     nn_method: Accepted for compatibility: 'kdtree' and 'brute' both name the one exact search (str, default "kdtree").
%     partition_type: Leiden: the leidenalg partition type, by name (None: RBConfigurationVertexPartition). A short name is the same quality as the full one: 'modularity' and 'RBConfiguration' are 'RBConfigurationVertexPartition' (modularity with a resolution), 'CPM', 'RBER', 'Significance' and 'Surprise' are leidenalg's names without 'VertexPartition'.'ModularityVertexPartition' has no resolution, as in leidenalg, and raises ValueError when `resolution_parameter` is given and is not 1 (str|None, default null).
%     resolution_parameter: Leiden: the resolution of the quality function; None is 1 (float|int|None, default 1).
%     n_iterations: Leiden: iterations of the whole algorithm; a negative value runs until the quality stops improving (int, default -1).
%     use_weights: Leiden: cluster the weighted graph; False gives every edge weight 1 (bool, default true).
%     seed: Leiden: seed of the node coloring that fixes the order of the moves (None is 0). Also takes a `RandomStream`: each fit draws its next seed from the stream, so repeated fits differ in a reproducible sequence, and inside a search, a cross-validation function or a meta-estimator every fit draws its own seed (an integer gives every fit the same seed). IterativeImputer, the conformal classes and the causal estimators give every fit of their estimator within one of their calls the same seed, as the per-step and per-fold copies of the libraries they follow each start from a copy of the generator; a Bagging sets its members' seeds from its own (int|None|estimator, default null).
%     numeric_mode: Numeric mode for this estimator. None uses the process default (str|None, default null). Kernels exist for: identical, fast.
%     device: Where the computation runs: None uses this installation's device, 'cpu' the CPU and 'gpu' requires a GPU installation (str|None, default null). Kernels exist for: cpu, gpu; the loaded library runs one column (mojolearn.Model.column()).
%   Fitted attributes (properties): labels_, n_communities_, Q_, n_iterations_, graph_
%
% GENERATED by tools/ops/gen_adapters.py --lang matlab from capi/mojolearn_api.json; do not edit.

    properties (Dependent)
        labels_  % Community of each sample, numbered by size; -1 for a sample of a community of min_cluster_size samples or fewer.
        n_communities_  % Number of communities kept (labelled 0 and up).
        Q_  % Modularity (Louvain) or quality (Leiden) of the partition before the cut, computed in float32.
        n_iterations_  % Louvain levels or Leiden iterations run.
        graph_  % The weighted graph that was clustered, as a CSR graph (data, indices, indptr), columns sorted within each row: symmetric, or with directed=True the directed graph, row i holding the edges from sample i to its neighbors.
    end

    methods
        function obj = PhenoGraph(varargin)
            obj@mojolearn.Model('PhenoGraph', varargin{:});
        end

        function v = get.labels_(obj)
            v = obj.attribute('labels_');
        end

        function v = get.n_communities_(obj)
            v = obj.attribute('n_communities_');
        end

        function v = get.Q_(obj)
            v = obj.attribute('Q_');
        end

        function v = get.n_iterations_(obj)
            v = obj.attribute('n_iterations_');
        end

        function v = get.graph_(obj)
            v = obj.attribute('graph_');
        end
    end
end
