# Random streams and quasi-random sequences

Mojolearn draws random numbers from counter-based streams. A stream is named by a seed and a stream id, and
every device returns the same values for the same name, so a simulation gives the same numbers on a
laptop's GPU and on a server's. The quasi-random generators follow `scipy.stats.qmc`.

| Need | Use |
|---|---|
| Random numbers with NumPy's `Generator` methods | `RandomStream` |
| Points that fill a cube evenly | `Sobol`, `Halton` |

## Random streams

```python
import mojolearn

rng = mojolearn.RandomStream(seed=7, stream=0)
u = rng.random(size=5)                   # uniform on [0, 1)
z = rng.normal(loc=0.0, scale=1.0, size=(2, 3))
k = rng.integers(0, 10, size=4)
```

Streams with the same seed and different stream ids are independent: give each worker, chain or path its
own id. The methods are `random`, `uniform`, `normal`, `standard_normal`, `exponential`,
`standard_exponential`, `gamma`, `standard_gamma`, `integers` and `permutation`. `state_dict()` and
`load_state_dict(state)` save and restore the position in a stream.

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
split, a fit, `GaussianMixture.sample` or `train_test_split(X, random_state=rng)` moves the stream on by one call, and
a call that raises leaves it where it was. The seeds are the same on the CPU and on Apple, NVIDIA and AMD GPUs.

`GridSearchCV.fit` and `cross_validate` take one seed for the folds and one for the estimator before they start, so
their result does not depend on `n_jobs`; every fold fits the estimator with the same seed, as with an integer. A clone
shares its original's stream. A saved model holds the last seed as an integer, not the stream.

Threads may share one stream: each call gets its own place in the sequence, in the order the calls arrive. For a result
that does not depend on timing, give each thread its own stream id: `RandomStream(42, stream=i)`.

R, Julia, MATLAB, C++ and Lean take the stream where they take the integer. Go, Rust and Mojo type `random_state` as an
integer, so the stream is given by name:

```go
folds, err := mojolearn.NewKFold(mojolearn.KFoldParams{Shuffle: mojolearn.Some(true)},
	mojolearn.Set("random_state", mojolearn.Nested(rng)))
```

```rust
let folds = KFold::builder().shuffle(true).set("random_state", &rng).build()?;
```

```mojo
var folds = KFold(n_splits=5, shuffle=True)
var keys: List[String] = ["random_state"]
var values: List[SchemaValue] = [rng.member.estimator_value()]
folds.member.set_params(keys, values)
```

## Sobol and Halton points

```python
sobol = mojolearn.Sobol(d=2, scramble=False)
points = sobol.random(16)      # 16 points in the unit square, shape (16, 2)

sobol.reset()
print(sobol.random(1))         # [[0. 0.]]: the first point again
```

`scramble=True` (the default) randomizes the sequence with `seed=`. `fast_forward(n)` skips `n` points,
and `Halton(d=...)` has the same methods.
