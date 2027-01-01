# Machine learning on time series (`mojolearn.tsml`)

Distances that warp time, averages and clusters under them, convolution kernels and shapelets as features, and the matrix profile, with the
names of tslearn, sktime and stumpy. Code: `src/tsml/`; schema: `src/core/schema/functions/tsml.json` (the functions) and
`src/core/schema/tsml.json` (the estimators); verify tests: `tsml_w1361.json`, `tsml_w1393.json`, `tsml_estimators_w1393.json`, `tsml_w1403.json`, `tsml_w1409.json` and `tsml_w1412.json` in
`src/core/schema/verify_lanes.d/`; the unit `tsml`.

| public name | what it answers |
|---|---|
| `dtw`, `dtw_path`, `cdist_dtw` | dynamic time warping: a distance, its alignment, the matrix over two sets |
| `soft_dtw`, `soft_dtw_alignment`, `cdist_soft_dtw`, `cdist_soft_dtw_normalized` | soft-DTW, its expected alignment, the matrix, the divergence |
| `gak`, `cdist_gak` | the global alignment kernel, normalized |
| `lb_envelope`, `lb_keogh` | a series' envelope; Keogh's bound |
| `euclidean_barycenter`, `dtw_barycenter_averaging`, `softdtw_barycenter` | averages of series |
| `TimeSeriesKMeans`, `KNeighborsTimeSeriesClassifier` | clusters and neighbours under these distances |
| `time_series_scaler_mean_variance`, `time_series_scaler_min_max`, `time_series_resampler` | series scaled one by one, or (`per_timeseries=False`) by the numbers of all; brought to one length |
| `Rocket`, `MiniRocket`, `MultiRocket` | features by convolution kernels, for a linear classifier |
| `shapelet_transform`, `LearningShapelets` | distances to shapelets; shapelets learned with a classifier |
| `stump`, `mass`, `motifs`, `discords` | the matrix profile, one query's distances, what repeats, what does not |
| `allc`, `atsc`, `snippets` | windows that lead one to the next; the pieces that stand best for a series |
| `cdist_vjp`, `lb_keogh_vjp`, `dtw_barycenter_vjp`, `softdtw_barycenter_vjp`, `rocket_vjp`, `mini_rocket_fit_vjp`, `multi_rocket_vjp`, `shapelet_vjp` | the gradients of the above carried back |

The six classes are estimators (`src/tsml/tsml_member.mojo`, the member family TimeSeries): steps of a `Pipeline`, candidates of a search,
saved and cloned. The methods of each are functions too (`rocket_fit`, `rocket_transform`, ...), and an estimator's method is that
function's own body: it is given a request made of the estimator's settings and the fitted arrays, and writes its answer where the caller wants it. On a
GPU the fitted arrays lie in the device's memory from the fit on, X and y are read where they lie and the answers stay there; an attribute
comes to the host when it is read. A tensor of int32 series is brought to the host first and made float32 there.

In a recorded `Session` the functions carry every gradient below, and the estimators' methods carry their function's:
`TimeSeriesKMeans.transform`, `fit_transform`, `cluster_centers_` and `inertia_`; `KNeighborsTimeSeriesClassifier.kneighbors`' distances,
`predict_proba` with `weights='distance'` and `X_fit_`; `LearningShapelets.predict_proba`, `shapelets_`, `coef_`, `intercept_` and `loss_`;
`transform` and `fit_transform` of `Rocket` and `MultiRocket`, and the biases of `MiniRocket` and `MultiRocket`. Where the estimator was
fitted on a tensor that requires a gradient, the gradient goes on into that tensor too (`src/tsml/rule_rows_series.mojo`).

## What it stands on

| need | whose it is |
|---|---|
| the lists and matrices of a call, their folds, the answers left on the device | `src/formats/list_arena.mojo`, `src/formats/list_cells.mojo` |
| that arena's words, its growth, the stable sort | `src/formats/sparse_make_run.mojo` |
| the kernel that runs a step a thread an item, and the host's split of the same items | `src/core/step_run.mojo` |
| float64 arithmetic that is the same word on the host and on every GPU | `src/core/d64_words.mojo` |
| the draws | `src/randstreams/stream.mojo` |
| a ridge classifier on ROCKET's features | `RidgeClassifier`, `RidgeClassifierCV` |
| a support vector machine on series | `SVC(kernel='precomputed')` on `cdist_gak` |
| another optimizer for shapelets, another model on top | a recording `Session`: `shapelet_transform` carries gradients |

Sets of series are (n, times, d), a shorter series padded at its end with NaN; the convolution kernels take (n, channels, times), all of one
length. Everything but the kernels' sums is made in float64 words; the kernels' sums are float32 with one rounding a term. Every step is a
launch on the library's one column. The host reads a few numbers between launches: whether an iteration has ended, how long a path is.

## Alignments

The cost of the best alignment obeys r(i, j) = c(i, j) + min(r(i-1, j-1), r(i-1, j), r(i, j-1)) with c the squared distance. Soft-DTW puts
-gamma log(sum exp(-. / gamma)) in the place of the minimum. The global alignment kernel is the same recurrence again: its logarithm is a
soft-DTW with gamma = 1 and the cost s + log(2 - exp(-s)), s = |x - y|^2 / (2 sigma^2). So there is one body.

It is run in tiles of 16 by 16 cells. The tiles of one anti-diagonal do not read each other, so a launch makes all of them, of every pair at
once; a tile keeps its last row, its last column and its corner for the next. Every cell is kept only where an alignment is asked for.

The band is Sakoe-Chiba's, as wide as the radius beside the difference of the two lengths, or Itakura's parallelogram. `'euclidean'` is the
band of radius 0. Where the band leaves no alignment the distance is infinite.

**Gradients.** Let E(i, j) be the share of the alignments through a cell: backward from E(m, n) = 1, each cell gives its predecessors its
share times their weights in the soft minimum (Cuturi and Blondel 2017). Then d soft_dtw / d x_i = sum_j E(i, j) 2 (x_i - y_j). For dtw, E is
the best alignment and the answer a root: the same sum over 2 dtw, 0 at a distance of 0. `cdist_vjp` runs all pairs in the same launches and
adds a series' parts in the order of its pairs. The kernel's cost is an exponential and a logarithm, made once a cell on the way forward and
once on the way back.

## Averages

`dtw_barycenter_averaging` alternates: align every series with the present center, then put each time of it at the weighted mean of the numbers
aligned with it. Between two jumps the alignments stand still, so the gradient in a series' number is its share of that mean.

`softdtw_barycenter` does the same with the expected alignment. Soft-DTW is concave in the costs, so at the present center its tangent in the
costs lies above it; that tangent is a sum of weighted squares, and its least point is the weighted mean. The sum therefore never rises, and no
step size is chosen.

**Gradients.** At the least point z of F(z, x, w) = sum_i w_i soft_dtw(z, x_i) the slope F_z is 0, so dz = -F_zz^-1 (F_zx dx + F_zw dw). For a
gradient g in z, `softdtw_barycenter_vjp` solves F_zz u = g by conjugate gradients, whose products with F_zz are two more passes of the
recurrence, and sends -u through F_zx and F_zw. F_zz must be positive there: a barycenter that is not settled, or is no least point, is refused.
The DTW barycenter's time j is z_j = sum w_i x_it / sum w_i over the numbers aligned with it, so a weight moves it by (the sum of series i's
aligned numbers less their count times z_j) over the whole weight. Where a series has two best alignments the two sides differ: refused.
k-means' centers are barycenters of their own series with the labels held, and the inertia moves with a series by the slope of its own
distance alone, for at the centers it has none.

`TimeSeriesKMeans` puts many centers in one launch. A center that loses its series stays. Of equal distances the first center is taken.

## Convolution kernels

ROCKET's kernel k reads the streams 3k, 3k + 1 and 3k + 2 of the seed and nothing else. So the first kernels of a larger set are those of a
smaller one, and a run on another device has the same ones. A greatest sum moves with the numbers under its kernel by the weights, which is
`rocket_vjp`; with `normalise` the gradient goes on through each channel's mean and deviation.

MiniROCKET's 84 kernels are the choices of three places of nine. A bias is a quantile, at the fractions of the multiples of the golden ratio,
of the kernel's sums over one drawn series. MultiROCKET adds the longest stretch above the bias, the mean excess and the mean place, and the
same four of the first differences.

**Gradients.** A bias between the sorted sums at places p and p + 1 is (1 - t) s_p + t s_(p+1), so it moves with the numbers under both sums by
the kernel's weights, those shares apart (`mini_rocket_fit_vjp`). The mean excess above a bias b is the mean of s - b over the c sums above
it: it moves with the numbers under them by the weights over c, and with b by -1 (`multi_rocket_vjp`). Shares, stretches and places are counts.

## Shapelets

The distance of a series to a shapelet is the least mean squared distance to a window, and it moves with that window alone.
`LearningShapelets` goes down the gradient of the mean cross-entropy of a softmax over these distances. It begins at windows drawn from the
series, or at `init_shapelets`.

**Gradient of a fit.** Where the fit has settled at a least point of its loss, what it learnt moves with the series by the implicit function
theorem on the loss' own slope, as the barycenter does; the second derivatives are written out, for at most 64 learnt numbers. A fit that
has not settled is refused.

The share of a class among neighbours weighted by distance is sum_c (1 / d) / sum (1 / d): it moves with the distances, and they with both
sets. Equal votes do not move. Where the band leaves no alignment with any fitted series, every neighbour is infinitely far and 1 / d says
nothing: each of them then has one vote, the first ones in the order of the fit.

## The matrix profile

The distance of two windows less their means and over their deviations is sqrt(2 m (1 - r)), r their correlation. Along a diagonal of the
matrix of windows the product of two windows follows from the one before by two terms (Zhu et al. 2016). A tile makes its first products
whole and goes 64 rows down by that recurrence, so an error has 64 steps to grow and tiles do not wait for each other. Each window keeps its
greatest correlation by an atomic operation on ordered bits; a second pass finds the least place that has it, so the answer does not hang on
the order of the threads. A constant window is at 0 from another constant one and at sqrt(m) from any other.

**Gradient.** With the neighbours found held, v = 2 m (1 - r) is a formula in the two windows and the distance moves by dv / (2 P); at a
distance of 0 the slope is taken as 0.

`normalize=False` compares the windows as they are, by the root of order p of sum |x - y|^p. That sum follows along a diagonal too, by one term
that enters and one that leaves, under the same 64 rows. Its gradient is d^(1 - p) / p times the sum's.

**Chains** (Zhu et al. 2017): window i leads to j = `right_I[i]` where `left_I[j]` is i again. The links are followed by doubling, so a chain
of n windows takes log2 n launches. **Snippets** (Imani et al. 2018): the distance of two pieces is the one at a given rank among the least
distances of each one's parts to the other's; the pieces are taken one by one, each the one that leaves the least area under the least
distance to those taken so far.

## What has no gradient here

Counts, places, labels, chains and stretches have none: they are constant between two jumps. `src/core/schema/gradient_reasons.tsv` says so of
each.

## Where it differs from the references

- `softdtw_barycenter` takes `method='mm'`, the iteration above, and not L-BFGS.
- `random_state=None` is the seed 0: the same answer on every run.
- `stump` answers its four columns as four arrays.
- `LearningShapelets` begins at drawn windows, and two classes have a column each. `n_shapelets_per_size` holds rows (length, number), not a
  dict.
- `p` other than 2 beside `normalize=True` is refused.
