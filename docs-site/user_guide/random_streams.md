# Random streams and quasi-random sequences

Mojolearn draws random numbers from counter-based streams. A stream is named by a seed and a stream id, and
every device returns the same values for the same name, so a simulation gives the same numbers on a
laptop's GPU and on a server's. The quasi-random generators follow `scipy.stats.qmc`.

| Need | Use |
|---|---|
| Random numbers with NumPy's `Generator` methods | `RandomStream` |
| Points that fill a cube evenly | `Sobol`, `Halton`, `LatinHypercube` |
| Points that keep a distance from one another | `PoissonDisk` |
| Normal or multinomial samples from such points | `MultivariateNormalQMC`, `MultinomialQMC` |

## Random streams

```python
import mojolearn

rng = mojolearn.RandomStream(seed=7, stream=0)
u = rng.random(size=5)                   # uniform on [0, 1)
z = rng.normal(loc=0.0, scale=1.0, size=(2, 3))
k = rng.integers(0, 10, size=4)
```

Streams with the same seed and different stream ids are independent: give each worker, chain or path its
own id. `RandomStream()` with no seed is `RandomStream(0)`: the same draws on every run and every device, where
`numpy.random.default_rng()` takes a new seed each time. Give a seed of your own for different draws. The methods are `random`, `uniform`, `normal`, `standard_normal`, `exponential`,
`standard_exponential`, `gamma`, `standard_gamma`, `integers` and `permutation`. `state_dict()` and
`load_state_dict(state)` save and restore the position in a stream.

The draws are float32 (`dtype='float32'` is the default here; NumPy's float64 is not drawn), and they are returned as
new arrays (`out=` takes only None). `standard_exponential` draws by the inverse transform, `method='inv'`, its
default here; NumPy's default `method='zig'` (its ziggurat) raises `ValueError`. `permutation` takes an integer or an array: `rng.permutation(a, axis=1)` returns
`a` with its columns shuffled, in `a`'s own element type.

The draws with parameters (`beta`, `binomial`, `poisson`, `dirichlet`, `multivariate_normal`, `choice`, `standard_t`,
`lognormal`) take NumPy Generator's arguments. A parameter may be an array of any number of dimensions; it is
broadcast against the other parameters and `size` by NumPy's rule. `choice` of an array samples along `axis` and
returns the array's own element type:

```python
import numpy as np

lam = np.array([[[1.0]], [[40.0]]])            # shape (2, 1, 1)
counts = rng.poisson(lam, size=(2, 3, 1))      # int64, shape (2, 3, 1)
picks = rng.choice(np.array([10, 20, 30], dtype=np.int32), size=4)   # int32
```

## A stream as `random_state`

Every `random_state` (and `seed` or `rng`) takes a `RandomStream`, in every language:

| Given | Splits of `KFold(shuffle=True, random_state=...)` |
|---|---|
| `None` | fresh randomness: a new split every call |
| `42` | the same split every call |
| `RandomStream(42)` | different splits in a reproducible sequence |

```python
rng = mojolearn.RandomStream(42)
folds = mojolearn.KFold(n_splits=5, shuffle=True, random_state=rng)
first = list(folds.split(X))
second = list(folds.split(X))        # other folds; running the program again gives the same two
```

Each call that needs a seed takes one from the stream: the value `rng.integers(0, 2**31)` would have returned next. A
split, a fit, `GaussianMixture.sample` or `train_test_split(X, random_state=rng)` moves the stream on by one call. A
call that raises has still used its seed. The seeds are the same on the CPU and on Apple, NVIDIA and AMD GPUs.

Inside `GridSearchCV`, `RandomizedSearchCV`, the halving searches, `cross_validate`, `cross_val_score`,
`cross_val_predict`, `validation_curve`, `learning_curve` and `permutation_test_score`, an estimator given a stream draws
a new seed for every fit, as scikit-learn's clones do from a shared generator. The folds' seed comes first, then one seed
per fit in the order the fits would run one after another (candidate, then fold), then the refit's. All of them are drawn
before any work starts, so the result does not depend on `n_jobs`. An integer gives every fit the same seed. A clone
shares its original's stream. A saved model holds the last seed as an integer, not the stream.

A meta-estimator does the same for the estimators inside it: `OneVsRestClassifier` fits each class, `MultiOutput*` each
output, `CalibratedClassifierCV` each fold, `StackingClassifier` each member on each fold, `RFE` each elimination round,
each with its own seed from the stream, in the order those fits would run one after another. A meta-estimator inside
another fit (a `Pipeline` step inside a search, a `OneVsRestClassifier` inside a stack) takes one seed for that fit, and
the fits inside it take theirs from a stream started from that seed, so the result still does not depend on `n_jobs` or
on the number of devices. `BaggingClassifier`, `BaggingRegressor` and the AdaBoost classes set their members' seeds from
their own `random_state`, as scikit-learn does, so a stream given to their member is not used.

Threads may share one stream: each call gets its own place in the sequence, in the order the calls arrive, and no seed
is lost or handed out twice. For a result that does not depend on timing, give each thread its own stream id:
`RandomStream(42, stream=i)`. An estimator keeps its stream alive, so the stream may be closed once it is given.

Every language takes the stream object itself where it takes the integer. Go, Rust and Mojo write `random_state` as a
value of several kinds:

```go
folds, err := mojolearn.NewKFold(mojolearn.KFoldParams{Shuffle: mojolearn.Some(true),
	RandomState: mojolearn.Some(mojolearn.Nested(rng))})
```

```rust
let folds = KFold::builder().shuffle(true).random_state(&rng).build()?;
```

```mojo
var folds = KFold(5, shuffle=True, random_state=Value.estimator(rng.core_words()))
```

## Sobol and Halton points

```python
sobol = mojolearn.stats.qmc.Sobol(d=2, scramble=False)
points = sobol.random(16)      # 16 points in the unit square, shape (16, 2)

sobol.reset()
print(sobol.random(1))         # [[0. 0.]]: the first point again
```

`scramble=True` (the default) randomizes the sequence with `rng=`, an integer seed, as SciPy names it (`seed=` is
still taken, as SciPy takes it). With no `rng` the scrambling is seed 0's, the same points on every run (SciPy's
change each time); give `rng` a seed of your own for a different scrambling. `fast_forward(n)` skips `n` points, and `Halton(d=...)` has
the same methods. Both live in `mojolearn.stats.qmc`, where SciPy keeps them.

`stats.qmc.LatinHypercube(d=...)` is there too: of the `n` points of one `random(n)`, exactly one lies in each of the `n`
equal intervals of every column. With `strength=2`, `n` must be the square of a prime, and the points spread evenly over
every two columns as well.

Each engine takes `optimization=`: `'random-cd'` exchanges coordinates of its points where that lowers the centered
discrepancy, and `'lloyd'` moves the points toward the centres of their Voronoi cells (2 to 6 dimensions). `integrate.qmc_quad`
takes any of these engines, with an `optimization` or without.

`stats.qmc.PoissonDisk(d=..., radius=...)` draws points no two of which are nearer than the radius, in the unit cube or in
the box of `l_bounds` and `u_bounds`; `fill_space()` draws until there is no room. `stats.qmc.MultivariateNormalQMC(mean, cov)`
and `stats.qmc.MultinomialQMC(pvals, n_trials)` turn an engine's points into samples of those distributions; `engine=` takes
any engine of this page. The samples of
these three are float64.

The points of the first three are float32: a Sobol coordinate is its sequence word truncated to 24 bits, so the first `2**24` points keep
their balance in every coordinate. A Sobol sequence has up to 21,201 dimensions, as SciPy's. `bits=` (1 to 64, 30 by default as in SciPy) bounds the sequence to `2**bits`
points (`2**53` at most); with up to 24 bits every coordinate is a multiple of `2**-bits`. `random(n, workers=-1)` takes SciPy's
`workers` keyword: the points are always computed on every core (or on the GPU), and the count does not change them.
