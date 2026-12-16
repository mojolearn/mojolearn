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

## Sobol and Halton points

```python
sobol = mojolearn.Sobol(d=2, scramble=False)
points = sobol.random(16)      # 16 points in the unit square, shape (16, 2)

sobol.reset()
print(sobol.random(1))         # [[0. 0.]]: the first point again
```

`scramble=True` (the default) randomizes the sequence with `seed=`. `fast_forward(n)` skips `n` points,
and `Halton(d=...)` has the same methods.
