# UMAP

The Python API is `mojolearn.UMAP(...).fit(X)` / `.fit_transform(X)` / `.transform(X)`.
It uses the existing metrics/spectral extension in all three numeric modes.
`embedding_`, `n_features_in_`, and `input_copied_` describe a completed fit.
Options: n_components 1 to 32, any `local_connectivity`, the
sqeuclidean / cosine / manhattan / chebyshev / minkowski k-NN metrics,
`init` 'random' / 'pca' / an array, `a` and `b` given directly, and
supervised `fit(X, y)` (categorical or euclidean targets); `densmap` and a
non-euclidean `output_metric` are refused by name.

The host-list estimator composes exact k-NN, fuzzy graph construction,
spectral initialization, curve fitting and layout optimization.
IDENTICAL uses serial layout updates; FAST uses the GPU Jacobi trajectory
at 1,024 samples and above, with the existing serial crossover below that.
Graph edges are stored in CSR.

## Identity fixtures

The named `umap.identical.8x1.2d.e4.seed19.v1` fixture exports Float32 bit
patterns across input, rho, sigma, directed memberships, fuzzy weights,
curve parameters, spectral initialization and final layout. It also compares
the composed pipeline with the public estimator bit for bit.

Run on each device from matching source and build settings:

```sh
tools/with_build_lock.sh pixi run mojo run \
  -D MOJOLEARN_NUMERIC_IDENTICAL=1 -I . \
  umap/checks/identity_check.mojo > umap.identity.log
python3 tools/umap_identity_compare.py first.identity.log second.identity.log
```

Keep each capture with its source revision/dirty patch, compiler, numeric
mode, device and driver information. The comparator requires every stage
cell and completion marker, rejects non-finite data, and compares uint32
patterns without a tolerance. A cross-vendor comparison needs matching
captures from the named hardware; it does not transfer to other shapes or
installed wheels.

The curve check separately compares default and custom fits with numerical
references. These tolerances validate parameter accuracy, not bit identity.
`checks/finite_params_check.mojo` checks rejection of NaN and infinities
at the parameter, curve and fuzzy-graph surfaces.

Both optimizer entries also reject non-finite learning rates, repulsion,
curve parameters, graph weights and initial coordinates. The public
`fuzzy_graph_from_data_reference` and `fit_transform` entries reject non-finite input
coordinates before uploading data or running k-NN. The direct FAST check
bypasses the small-layout serial fallback so the GPU entry's validation is
covered independently.

Run the refusal checks in the main testing lane:

```sh
tools/with_build_lock.sh pixi run check-umap-finite-params
tools/with_build_lock.sh pixi run check-umap-finite-optimizer
tools/with_build_lock.sh pixi run check-umap-finite-optimizer-identical
```

The latter two tasks each cover 42 cases: NaN, positive infinity and negative
infinity across six arguments in each optimizer and the two public data
entries. `check-umap-stage-identity` captures the named IDENTICAL fixture for
comparison with the command above.

## Quality and broader stage capture

`tools/umap_quality_check.py` evaluates two exact-input 64x3 synthetic
fixtures against scikit-learn's independent trustworthiness metric at k=5.
The predefined gate requires a score of at least 0.90 and a margin of at
least 0.20 over a fixed row-permutation control. This is a small synthetic
quality check, not reference coordinate parity, a general quality benchmark,
or a performance measure.

Run in an environment with the wheel, NumPy and scikit-learn installed:

```sh
tools/with_build_lock.sh python tools/umap_quality_check.py \
  --mode identical --device 'actual device name' --output quality.json
```

The second native identity profile,
`umap.identical.16x3.3d.e12.seed7.mix05.v1`, varies neighbors, seed,
min_dist, spread and graph mixing as well as input/output dimensionality,
over eight stages with a composed/public comparison. Its final layout cells
are also pinned in the installed Python IDENTICAL gate.

```sh
tools/with_build_lock.sh pixi run check-umap-stage-identity-broader > broader.log
python3 tools/umap_identity_compare.py broader.log other-broader.log
```

The comparator accepts only registered profiles and complete finite captures,
and refuses comparisons between the original and broader fixtures. Its
negative controls cover a changed bit, signed zero, missing/duplicate cells,
unknown stages, non-finite values and incomplete runs.

## Transform and sparse graph

`transform(X)` works against a frozen fitted embedding. It retains private
training/model copies and requires refitting after parameter or mode changes.
Query batching does not change results: the sigma floor's mean, the
edge-weight scale, the negative-sample counter and the refinement epoch count
are all per row, so a batch of N returns the same bytes as N calls of one row.

Public `fit_transform` delegates to the sparse estimator, which builds CSR
directly from neighbors and shares the existing spectral solver. The dense
graph helper remains available for stage certificates and the independent
dense comparison.

Graph storage is O(n_samples*n_neighbors), linear when neighbors are bounded.
For 2D/3D output the Lanczos basis has at most 20 vectors. Exact neighbor
computation still compares quadratically many pairs, using bounded query-tile
workspace. Transform additionally retains copies of training data and the
fitted embedding, using O(n_samples*n_features + n_samples*n_components)
storage. These are storage-complexity statements, not measured peak-memory
or performance claims.

## Optimizer controls

`learning_rate` (positive, default 1), `repulsion_strength` (nonnegative,
default 1), and `negative_sample_rate` (nonnegative integer, default 5)
propagate through the Python binding and native parameters to both
serial and GPU fit optimizers. Transform uses one quarter of the learning
rate and the same repulsion and negative-sampling settings. Changing these
settings after fitting requires a refit. The default parameter lists retain
the legacy binding ABI; extended lists require the updated metrics extension.
The identity fixtures pin the default trajectory; the custom-control API
checks cover finite output, repeatability and parameter mutation.

## The optimizer's update order, and DEVIATION 2668

The device optimizer's fold order decides embedding quality more than the
graph, the init or any parameter. The serial host loop is a Gauss-Seidel
sweep: a vertex sees every earlier vertex's move of the same epoch. cuML's
spectral fit selects a per-vertex SERIAL kernel (`umap.pyx:562-570`), which
updates a vertex's position after every edge and every negative sample
(`optimize_batch_kernel.cuh:569-577, 608-616`). The shipped IDENTICAL device
optimizer sums every move of an epoch from one snapshot, so a vertex with
many eligible edges applies several undamped moves computed from the same
point and can overshoot; lowering the learning rate damps exactly that.

DEVIATION 2668 is the smallest change in cuML's direction that keeps the
identity contract: within a vertex's fold its own attractive and repulsive
moves land on its running position as the fold visits them, and only the
mirror edge's tail move is still deferred to the epilogue. It is still a
pure function of the epoch snapshot with one writer per vertex, so the bits
stay independent of launch width and vendor; they differ from the snapshot
fold, which is a re-baseline of the UMAP cards. Kernel-matrix row
`umap_device_optimizer_live_row_for`;
`-D MOJOLEARN_UMAP_IDENTICAL_SNAPSHOT_FOLD=1` restores the snapshot fold.
A trial arm that also applies the mirror move live is
`-D MOJOLEARN_UMAP_LIVE_BOTH_ARM=1`.

The live row is OFF BY DEFAULT because its effect on quality depends on the
dataset, and CONTRIBUTING.md (Performance claims) gates quality per dataset
rather than on the average. It is opt-in behind
`-D MOJOLEARN_UMAP_IDENTICAL_LIVE_ROW=1`, and the shipped default UMAP bits
do not move. The order ACROSS vertices of the host loop has no parallel form
whose bits are a function of the inputs alone.

`tools/umap_lane_pod_run.sh` gates a fold change by fingerprinting the
20,000-row embedding at launch widths 64, 128 and 256 (one fingerprint is
required across widths) and running `umap/checks/identity_check.mojo` and
`identity_broader_check.mojo` on the build.
