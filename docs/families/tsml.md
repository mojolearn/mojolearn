# Machine learning on time series (`mojolearn.tsml`)

Distances that warp time, averages and clusters under them, convolution kernels and shapelets as features, and the matrix profile, with the
names of tslearn, sktime and stumpy. Code: `src/tsml/`; schema: `src/core/schema/functions/tsml.json`; verify tests:
`src/core/schema/verify_lanes.d/tsml_w1361.json`; the unit `tsml`.

| public name | what it answers |
|---|---|
| `dtw`, `dtw_path`, `cdist_dtw` | dynamic time warping: a distance, its alignment, the matrix over two sets |
| `soft_dtw`, `soft_dtw_alignment`, `cdist_soft_dtw`, `cdist_soft_dtw_normalized` | soft-DTW, its expected alignment, the matrix, the divergence |
| `gak`, `cdist_gak` | the global alignment kernel, normalized |
| `lb_envelope`, `lb_keogh` | a series' envelope; Keogh's bound |
| `euclidean_barycenter`, `dtw_barycenter_averaging`, `softdtw_barycenter` | averages of series |
| `TimeSeriesKMeans`, `KNeighborsTimeSeriesClassifier` | clusters and neighbours under these distances |
| `time_series_scaler_mean_variance`, `time_series_scaler_min_max`, `time_series_resampler` | series scaled one by one; brought to one length |
| `Rocket`, `MiniRocket`, `MultiRocket` | features by convolution kernels, for a linear classifier |
| `shapelet_transform`, `LearningShapelets` | distances to shapelets; shapelets learned with a classifier |
| `stump`, `mass`, `motifs`, `discords` | the matrix profile, one query's distances, what repeats, what does not |
| `cdist_vjp`, `lb_keogh_vjp`, `dtw_barycenter_vjp`, `rocket_vjp`, `shapelet_vjp` | the gradients of the above carried back |

The methods of each class are functions too (`rocket_fit`, `rocket_transform`, ...).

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
adds a series' parts in the order of its pairs.

## Averages

`dtw_barycenter_averaging` alternates: align every series with the present center, then put each time of it at the weighted mean of the numbers
aligned with it. Between two jumps the alignments stand still, so the gradient in a series' number is its share of that mean.

`softdtw_barycenter` does the same with the expected alignment. Soft-DTW is concave in the costs, so at the present center its tangent in the
costs lies above it; that tangent is a sum of weighted squares, and its least point is the weighted mean. The sum therefore never rises, and no
step size is chosen.

`TimeSeriesKMeans` puts many centers in one launch. A center that loses its series stays. Of equal distances the first center is taken.

## Convolution kernels

ROCKET's kernel k reads the streams 3k, 3k + 1 and 3k + 2 of the seed and nothing else. So the first kernels of a larger set are those of a
smaller one, and a run on another device has the same ones. A greatest sum moves with the numbers under its kernel by the weights, which is
`rocket_vjp`; with `normalise` the gradient goes on through each channel's mean and deviation.

MiniROCKET's 84 kernels are the choices of three places of nine. A bias is a quantile, at the fractions of the multiples of the golden ratio,
of the kernel's sums over one drawn series. MultiROCKET adds the longest stretch above the bias, the mean excess and the mean place, and the
same four of the first differences.

## Shapelets

The distance of a series to a shapelet is the least mean squared distance to a window, and it moves with that window alone.
`LearningShapelets` goes down the gradient of the mean cross-entropy of a softmax over these distances. It begins at windows drawn from the
series.

## The matrix profile

The distance of two windows less their means and over their deviations is sqrt(2 m (1 - r)), r their correlation. Along a diagonal of the
matrix of windows the product of two windows follows from the one before by two terms (Zhu et al. 2016). A tile makes its first products
whole and goes 64 rows down by that recurrence, so an error has 64 steps to grow and tiles do not wait for each other. Each window keeps its
greatest correlation by an atomic operation on ordered bits; a second pass finds the least place that has it, so the answer does not hang on
the order of the threads. A constant window is at 0 from another constant one and at sqrt(m) from any other.

**Gradient.** With the neighbours found held, v = 2 m (1 - r) is a formula in the two windows and the distance moves by dv / (2 P); at a
distance of 0 the slope is taken as 0.

## What has no gradient here

Counts, places and labels have none. Defined and not written: the soft-DTW barycenter and the fits that end in one, the biases of MiniROCKET and
MultiROCKET (quantiles) and MultiROCKET's means, the shares of neighbours weighted by distance, a whole fit of `LearningShapelets`, and the
DTW barycenter in its weights. `src/core/schema/gradient_reasons.tsv` lists them.

## Where it differs from the references

- `softdtw_barycenter` takes `method='mm'`, the iteration above, and not L-BFGS.
- `random_state=None` is the seed 0: the same answer on every run.
- `stump` answers its four columns as four arrays.
- `LearningShapelets` begins at drawn windows, and two classes have a column each.
- `normalize=False` and `p` other than 2 of the matrix profile are refused.
