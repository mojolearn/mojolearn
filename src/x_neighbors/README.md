# x_neighbors: the neighbors + kernel expansion lane

LocalOutlierFactor, NearestCentroid, OneClassSVM, KernelPCA,
PolynomialCountSketch, AdditiveChi2Sampler, SkewedChi2Sampler,
LabelPropagation, LabelSpreading, KNNImputer, PageRank,
sparse.csgraph (connected_components, laplacian, shortest_path, dijkstra, minimum_spanning_tree), Louvain, Leiden, shared_neighbors_graph, PAGA and SVGP
(`bindings/mojolearn/_expansion_neighbors.py`).

## How it is built

Every floating-point operation is an ITEM FUNCTION in `items.mojo`: the work
of one output cell, one row, or one whole sequential solve, written once.
`gen.py` generates, from its one op table, the GPU driver (`device_ops.mojo`:
upload, one thread per item, download), the host driver (`host_ops.mojo`: a
plain loop over the same items) and both bindings
(`bindings/_mojolearn_x_neighbors.mojo`, `bindings/_mojolearn_x_neighbors_host.mojo`),
so the GPU column and the CPU column run the same statements over the same
address contract. The dense symmetric eigenproblem (KernelPCA) is the host
Jacobi of `spectral/checks/symmetric_eig_host.mojo` in both bindings. Python
only moves buffers and keeps exact integer bookkeeping.

## Seams (IDENTITY_PATHS.md rows 120-129)

| DEVIATION | seam | move | check / sabotage arm |
|---|---|---|---|
| 5200 | one-class SMO (`ocsvm_smo_item`) | float32; the host column one sequential item, the GPU its scans and updates over the grid (`ocsvm_dev.mojo`); libsvm's `>=` / `<=` scans, the LAST index on a tie | `checks/model_check.mojo`, `5200_smo_first_index.patch` |
| 5201 | NearestCentroid shrink scale m*s == 0 | deviation 0 instead of a computed NaN | `model_check.mojo`, `5201_shrink_centroid_fold_reversed.patch` |
| 5202 | KernelPCA centering order, svd_flip sign row; every eigen_solver served by the dense Jacobi | their subtract-subtract-add order; the FIRST row of largest magnitude | `model_check.mojo`, `5202_svd_flip_last_row.patch` |
| 5203 | PolynomialCountSketch convolution | summed directly, shift ascending (no FFT) | `checks/sketch_check.mojo`, `5203_pcs_shift_reversed.patch` |
| 5204 | Louvain | parallel local moving by graph colouring (x_neighbors/graph_par.mojo), the strictly larger gain in ascending community id, so ties go to the lowest community (networkx shuffles by seed) | `checks/graph_check.mojo`, `5204_louvain_tie_high.patch` |
| 5205 | SVGP | q(u) at its closed-form optimum for the caller's hyperparameters; Cholesky columns left to right (a launch per column, a thread per row), folds ascending; y^T y blocked | none: the op_svgp ops and their check were deleted (4e93405d15, lane/round2-fixes) |
| 5206 | distances (sqdist, nan_euclidean, L1) | the one distance body (neighbors/impl/distance/detail/distance_cells.mojo, lane w530-t3): features ascending on the pinned fma; `/present` then `*d` | `checks/dist_check.mojo`, `neighbors/sabotage/distance_sqeuclidean_fold_descending.patch` |
| 5207 | k-NN selection | strict `<` insertion: equal values keep the lower column | `dist_check.mojo`, `5207_select_tie_high.patch` |
| 5208 | kernel epilogues | the one pairwise kernel body (kernel_methods/kernel_cells.mojo `pair_kernel_kind`, lane w530-t4): the pinned fold, portable exp / tanh / sqrt; the RBF / Laplacian distances are the one distance body | `dist_check.mojo`, `neighbors/sabotage/distance_sqeuclidean_fold_descending.patch` |
| 5209 | dense folds (matmul, sums, group means, variance, normalize, softmax) | inner index ascending, one thread per cell; whole-array folds (variance, sum abs difference) blocked by `XN_FOLD_BLOCK`, partials ascending | `checks/fold_check.mojo`, `5209_matmul_fold_reversed.patch` |
| 5210 | LOF densities | ranks ascending | `fold_check.mojo`, `5210_lrd_ranks_reversed.patch` |
| 5212 | NearestCentroid std / shrink / discriminant | rows ascending; the distance square-rooted then squared, as theirs | `model_check.mojo`, `5212_nc_std_rows_reversed.patch` |
| 5213 | chi-squared samplers | cosh as the mean of two exps, tan as sin / cos, sqrt(step / cosh) | `sketch_check.mojo`, `5213_sech_factor_split.patch` |
| 5214 | label propagation / spreading | soft clamp as product then add; Laplacian `/ w_j` then `/ w_i` | `checks/semi_check.mojo`, `5214_laplacian_deg_divide_wi_first.patch` |
| 5215 | KNNImputer donors | nearest first, the lower row on a tie | `semi_check.mojo`, `5215_donor_tie_high.patch` |
| 5216 | PageRank step | x @ Q ascending, the dangling mass, the teleport, pinned fmas | `graph_check.mojo`, `5216_pagerank_fold_reversed.patch` |
| 5217 | connected components | the MIN label (integers) | `graph_check.mojo`, `5217_cc_max_label.patch` |
| 5220 | Leiden | Louvain's colour-batched local moving (sweeps, no threshold), then the refinement: one pass over the colours, a still-singleton well-connected node merges into the well-connected refined community of the largest strictly positive gain (ties: the lowest id), greedy where leidenalg draws with randomness theta; `random_state` seeds the colouring's priority hash, not a random stream; an iteration that does not raise the quality is dropped (x_neighbors/graph_par.mojo `ld_drive`) | `checks/native_tests/x_neighbors_leiden_check.mojo`; arms `leiden_refine_gain_gpu.patch` / `leiden_refine_gain_cpu.patch` |
| 5221 | shared-nearest-neighbor graph | Seurat's ComputeSNN as one k-way merge per row of the transposed neighbor lists (PageRank's CSR transpose stages): the Jaccard index s / (\|N(i)\| + \|N(j)\| - s) as one float32 quotient of exact integers (Seurat: a double), kept from `prune_snn` up; rows of unequal length allowed (Seurat: k for every row) (x_neighbors/graph_par.mojo `sn_drive`) | `checks/native_tests/x_neighbors_snn_paga_check.mojo`; arms `snn_jaccard_union_gpu.patch` / `snn_jaccard_union_cpu.patch` |
| 5222 | PAGA v1.2 | group edge counts by integer atomics; the connectivity min(1, v / E) in float32 from exact int64 counts (Scanpy: double); the tree is the maximum spanning forest of the edge counts by a widest-path closure over unique keys, ties to the pair of lower indices (scipy's MST of 1 / v leaves ties to its sort), both directions stored (Scanpy: one) (x_neighbors/graph_par.mojo `pg_drive`) | `checks/native_tests/x_neighbors_snn_paga_check.mojo`; arms `paga_null_model_gpu.patch` / `paga_null_model_cpu.patch` |
| 5230 | spatial_neighbors | Squidpy gr.spatial_neighbors (generic coordinates). Delaunay: the Delaunay SUBDIVISION by an exact per-point wrap (exact 256-bit integer orientation and in-circle signs on the float32 coordinates as exact integers, x_neighbors/spatial_exact.mojo): chords of a cocircular polygon are not edges (Qhull: an arbitrary triangulation of them), collinear input gives the path (Qhull: refused), repeated points refused; kNN through `knn_sq_item` (ties to the lower index); radius inclusive on the cell grid; distances float32 (Squidpy: float64) with every bound compared exactly against them; the percentile interpolated in float64 as numpy on the two float32 order statistics (x_neighbors/spatial_par.mojo `sp_drive`) | `checks/native_tests/x_neighbors_spatial_check.mojo`; arms `spatial_delaunay_tie_gpu.patch` / `spatial_delaunay_tie_cpu.patch`, `spatial_spectral_row_gpu.patch` / `spatial_spectral_row_cpu.patch` |
| 5223 | PhenoGraph | the exact euclidean kNN with the query left out (`knn_sq_tiled`), or under primary_metric 'manhattan', 'cosine' or 'correlation' NearestNeighbors' own search (cluster/xneighbors_member.mojo THE METRIC'S SEARCH); the Jaccard weight s / (\|N(i)\| + \|N(j)\| - s) of every kNN edge as one float32 quotient of exact integer counts (phenograph: float64 s / (2k - s)), the average (W + W^T) / 2 or, under prune, W .* W^T as one exact halving or one pinned product (`ph_row_item`); with jaccard=False the Gaussian kernel exp(-d^2 / 2) / sqrt(2 pi) of each edge's float32 distance in its place (phenograph's sigma 1; `_ph_gauss`, `ph_gauss_row_item`); this package's Louvain (deterministic, no restarts or time limit) or Leiden on the symmetric CSR, or with directed=True on the kernel's graph as it is: Louvain on the symmetrised weights W + W^T (its program's reading of a directed edge list) and Leiden with the directed form of its partition type (the directed modularity of Leicht and Newman 2008; `_ldd_symmetrize` and the LDD items of graph_par.mojo), in Leiden's fixed order where leidenalg's is seeded and random; communities by size with ties to the first member, those of min_cluster_size members or fewer -1 (`sr_cut_drive`) | `x_neighbors_phenograph_check.mojo`, `phenograph_jaccard_union_{gpu,cpu}.patch` |

Run one check: `tools/with_identical_mode.sh pixi run mojo run -I . x_neighbors/checks/<name>_check.mojo`.
All of them with their arms: `python3 tools/ops/native_fault_runner.py --checks tools/identity_lanes/neighbors.checks` (listing:
`tools/identity_lanes/neighbors.checks`). What is not carried: `NOT_IMPLEMENTED.tsv`.
