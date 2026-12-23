# Random streams (family `randstreams`)

Lane nf-randstreams, 2026-12-01. Plan: `~/CascadeProjects/mlsys/FUTURE_FAMILIES_PLAN.md`, group 2, first row
("Counter-based random streams exposed as a public interface"). The contract other families code against is
[src/randstreams/INTERFACE.md](../../src/randstreams/INTERFACE.md).

## Methods

| Public name | Reference | What it is | Where it runs |
|---|---|---|---|
| `RandomStream(seed=None, stream, *, device)` | `numpy.random.Generator(numpy.random.Philox(seed))` | a seeded stream; each call draws from its own sub-stream `(stream << 32) \| call`; seed None the fixed seed 0 (core/seed_none.mojo SEED_NONE_SAMPLER; `default_rng(None)` takes a new one) | both |
| `.random`, `.uniform`, `.normal`, `.standard_normal`, `.exponential`, `.standard_exponential`, `.gamma`, `.standard_gamma` | the `Generator` methods of the same names | float32 draws; `dtype` float32 (float64 refused), `out` only None, `standard_exponential(method)` 'inv' (the inverse transform, the default here), 'zig' refused (audit w680a) | both |
| `.integers(low, high, size, dtype, endpoint)` | `Generator.integers` | int64, `high - low <= 2**32` | both |
| `.permutation(x, axis=0)` | `Generator.permutation` | int x: int64 positions; array x: its copy shuffled along `axis` in its own dtype, choice's body over `x.shape[axis]` taken whole (the int form's permutation; lane w680) | both |
| `.beta`, `.standard_t`, `.lognormal`, `.dirichlet`, `.multivariate_normal` | the `Generator` methods of the same names and signatures (parameters broadcast, at most two dimensions) | float32 draws (lane w530-t18) | both |
| `.binomial`, `.poisson` | `Generator.binomial`, `Generator.poisson` | int64 counts, n and lam at most 2**24 | both |
| `.choice(a, size, replace, p, axis, shuffle)` | `Generator.choice` | int64 indices, or an array's entries in its own element type (lane w560-array-params); `shuffle=True` honoured (random order), `shuffle=False` takes the same answer | both |
| `.state_dict()`, `.load_state_dict()` | `mojolearn.Generator` | `{seed, stream, counter}` | host |
| `stats.qmc.Sobol(d, *, scramble, bits, rng, optimization, seed, device)` | `scipy.stats.qmc.Sobol` | d <= 21201 (past 37 from the packaged `sobol_directions.bin`, `src/randstreams/sobol_numbers.mojo`), `random(n, *, workers=-1)` (any valid count: every core always runs), `random_base2`, `reset`, `fast_forward`, `num_generated`; `rng` (SciPy's `seed` taken too, both refused), None the fixed seed 0 when scrambled; `optimization` 'random-cd' or 'lloyd' (`randstreams/qmc_improve.mojo`, audit w769); `bits` 1 to 64 (None 30): the table masked to `bits` bits once, 2**bits points; past 32 a table of 53 digits (lane w788) | both |
| `stats.qmc.Halton(d, *, scramble, optimization, rng, seed, device)` | `scipy.stats.qmc.Halton` | d <= 10000, `random(n, *, workers=-1)` (as Sobol's), `reset`, `fast_forward`; `rng` and `optimization` as Sobol's | both |
| `stats.qmc.LatinHypercube(d, *, scramble, strength, optimization, rng, seed, device)` | `scipy.stats.qmc.LatinHypercube` | one hypercube a call (lane w765b); `optimization` as Sobol's | both |
| `stats.qmc.MultivariateNormalQMC(mean, cov, *, cov_root, inv_transform, engine, rng, seed, device)`, `stats.qmc.MultinomialQMC(pvals, n_trials, *, engine, rng, seed, device)` | the classes of the same names | float64 samples of an engine's own points (`randstreams/qmc_laws.mojo`, audit w769) | both |
| `stats.qmc.PoissonDisk(d, *, radius, hypersphere, ncandidates, optimization, rng, l_bounds, u_bounds, seed, device)` | `scipy.stats.qmc.PoissonDisk` | float64 points; a round tries many points' candidates at once, the walk's rule kept (`randstreams/qmc_disk.mojo`, audit w769) | both |

"Both": a batched GPU kernel (one thread per Philox block or per point) and the host column (the same unit body over
the host cores), from one source (`src/randstreams/fill.mojo`, `src/randstreams/qmc.mojo`). No cpu-only method.

The generator is the tree's Philox4x32-10 (`src/core/philox.mojo`, the forests', the bootstrap's and
`mojolearn.Generator`'s); the family adds one layout over it (key = seed, counter = (block, stream)), so draw i of
stream s is a pure function of (seed, s, i). No second generator was written.

## Pinned decisions (the family's rows for the paper's hazards table)

| Row | Decision | Pinned how |
|---|---|---|
| uniform map | word -> float | `(w >> 8) * 2^-24`, exact; `fma(u, high - low, low)`, one rounding; `high - low` rounded once per call on the host |
| normal transform | Box-Muller, cosine branch | portable `log`, `sqrt`, `cos` (`identical_*`), every product pinned, `ftz`; the one body `neural_normal_words` |
| exponential | `0 - log(u)`, u in (0, 1] | portable `log`; `0 - x` so u = 1 gives +0 |
| gamma accept / reject | Marsaglia-Tsang | the squeeze `u < 1 - 0.0331 z^4`, else `log(u) < 0.5 z^2 + d ((1 - v) + log v)` in that order; equality rejects; `1 + c z <= 0` rejects; one block per attempt (`i * 256 + a`); 256 attempts then `d * scale`; `d`, `c` computed once per call |
| gamma boost | shape < 1 | `x * exp(log(ub) / shape)`, ub from word 3 of the accepted attempt |
| integers | Lemire multiply-shift | integer words only; reject iff low word < `(2^64 - r) mod r`; two tries per block, then the second try |
| permutation | Feistel bijection + cycle walking | 4 rounds on 2h bits, Philox round function, `while y >= n`; no sort, no tie, no float |
| Sobol order and scramble | Gray code; linear matrix scramble + digital shift | integer xor only; the scramble applied to the direction words once per object |
| Halton digits and scramble | K digits with `b^K <= 2^40`; `digit' = (a digit + c) mod b` | integer division once: `floor(N 2^24 / b^K)`; exact |
| float output | float32 | QMC points: the 24 high bits of the 32-bit point (Sobol) or of the exact radical inverse (Halton) |

Growth of a one-bit difference (plan's column): the draws stay small (no decision on a float except the gamma
acceptance, which is pinned), and the streams are the foundation that keeps the families above them (particle
filters, Monte Carlo, MCMC) from diverging.

## Comparison against the reference (when measured later; not run here)

- Correctness, not bit equality: `numpy.random.Generator(numpy.random.Philox(...))` uses a different counter layout
  and the Ziggurat normal, so values differ by design. Compare distributions: two-sample Kolmogorov-Smirnov of
  1e6 draws per method against `numpy` 2.x (`uniform`, `normal`, `exponential`, `gamma(0.4)`, `gamma(2.5)`), the
  chi-square of `integers(0, 12)`, and the moments at 5 standard errors.
- Sobol unscrambled: equal to `scipy.stats.qmc.Sobol(d, scramble=False).random(n)` truncated to 24 bits, point for
  point, for d <= 37 (scipy 1.11+, Joe-Kuo directions, Gray-code order; this also checks the transcribed table).
  Scrambled: the discrepancy `scipy.stats.qmc.discrepancy(..., method="CD")` of 2^12 points, ours against scipy's
  scrambled points averaged over 16 seeds.
- Halton unscrambled: equal to `scipy.stats.qmc.Halton(d, scramble=False).random(n)` to 2^-24. Scrambled: the same
  discrepancy comparison (scipy permutes digits; we apply a linear digit map).
- Cost: draws per second for 2^26 normals and 2^26 uniforms on the L40S against `torch.randn` / `torch.rand` (Philox
  in `torch.cuda`) and `cupy.random` at float32, and on the host against `numpy` `Generator(Philox)` with the
  thread count pinned to the box's cores; Sobol 2^20 x 32 against `scipy.stats.qmc.Sobol` and
  `torch.quasirandom.SobolEngine`.

## Files

- Mojo: `src/randstreams/stream.mojo` (layout, draw bodies), `src/randstreams/fill.mojo` (batched fills, kernels),
  `src/randstreams/qmc.mojo` (Sobol, Halton), `src/randstreams/run.mojo` (request words, host column),
  `src/randstreams/device.mojo` (device column).
- Interfaces: the C library (`src/capi/`, schema entries in `src/core/schema/`) and the adapters generated over it. (The old
  bindings, door, build scripts and Python modules, `bindings/*randstreams*` and `python/mojolearn/*randstreams*`,
  are deleted with the old Python package, 2026-12-08.)
- Verify: the core verify, `src/core/schema/verify_lanes.d/G7.json` (the old `tools/identity_lanes/randstreams.py`
  lanes `fn-randstreams-draws`, `fn-randstreams-qmc` and `bindings/lane_tests/randstreams.json` are deleted),
  `src/randstreams/sabotage/*.patch`.
- Tests: `src/randstreams/checks/randstreams_suite.mojo` (+ `randstreams_main.mojo`).
