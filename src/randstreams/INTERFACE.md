# randstreams: the interface other families call (lane nf-randstreams, 2026-12-01)

This file is the contract. Lanes nf-particle-hmm, nf-montecarlo, nf-mcmc and nf-pde code against the names below;
they may land before the code compiles. A name here changes only with a note in this file.

## The generator: the tree's own, no second one

`core/philox.mojo` `philox4x32_10(ctr, key)` (Philox4x32-10, the cuRAND / Random123 block function the forests,
the bootstrap and `mojolearn.Generator` already use) is a pure function of a 128-bit counter and a 64-bit key.
randstreams adds no generator. It fixes ONE LAYOUT over that function:

    key     = (seed_lo, seed_hi)                       the 64-bit seed
    counter = (block_lo, block_hi, stream_lo, stream_hi)  a 64-bit block index, a 64-bit stream id

So draw i of stream s is a pure function of (seed, s, i): it never depends on the thread, the launch geometry, the
order of launches or the device. With `stream_hi = 0` a block is exactly `core/philox_neural.mojo` `neural_block`
(the `mojolearn.Generator` layout), so the two agree where they overlap.

Rule for callers: ONE stream, ONE distribution. Different kinds read the blocks of a stream in different patterns
(below); two kinds on one stream are correlated. Give each use its own stream id (for example
`stream = (path << 20) | step`, or `rs_stream(seed, family_tag, unit)`).

## Draw map (draw index i >= 0, 64-bit)

| kind | blocks read by draw i | words | transform (float32, every product pinned, `ftz` on every result) |
|---|---|---|---|
| u32 | block i // 4 | word i % 4 | the word |
| uniform(low, span) | block i // 4 | word i % 4 | `unit(w) = (w >> 8) * 2^-24` in [0, 1), exact; `fma(unit, span, low)` (`identical_mul_add`) |
| normal(loc, scale) | block i // 2 | words 2(i%2), 2(i%2)+1 | Box-Muller, cosine branch: `core/philox_neural.mojo` `neural_normal_words` (the ONE body); then `fma(scale, z, loc)` |
| exponential(scale) | block i // 4 | word i % 4 | `0 - log(unit_open(w))` with `unit_open(w) = ((w >> 8) + 1) * 2^-24` in (0, 1]; times scale |
| gamma(shape, scale) | blocks i*256 + a, attempt a = 0..255 | 4 per attempt | Marsaglia-Tsang (below) |
| integers(low, range) | block i | words (0,1), then (2,3) | Lemire's 64-bit multiply-shift with rejection, two tries (below) |
| permutation(n) | blocks (x + r * 2^32) | word 0 | 4-round Feistel bijection on 2h bits, cycle-walked into [0, n) (below) |

Why the bits are the same on every device: the block function is integer arithmetic only (32 x 32 -> 64 products,
xor, add), exact everywhere. `unit` and `unit_open` are a 24-bit integer times a power of two: exact. Every
floating step after that is one IEEE operation correctly rounded (add, multiply, `fma`) or a pinned portable
function from `checks/numerics.mojo` (`identical_log`, `identical_sqrt`, `identical_cos`, `identical_exp`,
`identical_div`): in an `identical` build those are software implementations of fixed operation order, not the
vendor's math library, so Apple, NVIDIA, AMD and the CPU column round the same way. Subnormal results are flushed
to their signed zero by `ftz` on every column. In a `fast` build the same seams take the vendor's math (no promise).

The normal transform is Box-Muller (cosine branch only, one normal per two words), not the Ziggurat (numpy) or the
inverse CDF: Box-Muller has no table lookups whose index is decided by a floating comparison and no rejection, so
a draw is one fixed sequence of log, sqrt, cos and three products. It is the transform `mojolearn.Generator`
already ships, read through its one body.

Gamma (Marsaglia and Tsang 2000), `shape > 0`, `scale > 0`. `k = shape` if `shape >= 1`, else `shape + 1`
(the boost). `d = k - 1/3`, `c = 1 / sqrt(9 d)` (computed ONCE per call by `rs_gamma_consts` and handed to every
draw, the same float32 words on both columns). Attempt a reads block `i*256 + a`: words 0, 1 -> z (Box-Muller as
above), word 2 -> `u = unit_open`, word 3 -> `ub = unit_open` (the boost). `t = 1 + c z`; reject if `t <= 0`;
`v = t^3`. DECISION (pinned words, stated tie rules): accept iff `u < 1 - 0.0331 (z z)^2` (the squeeze, strict,
evaluated as `1 - 0.0331*((z*z)*(z*z))`) or else `log(u) < 0.5 z^2 + d (1 - v + log v)`, evaluated as
`rhs = 0.5*(z*z) + d*((1 - v) + log v)` in that order; equality REJECTS. The squeeze (audit w530-t18a; until then "no
squeeze test") saves the two logarithms on about nine attempts in ten: the samplers this body replaced (scVI's counts,
LDA's start) had it, and a folded caller pays no more than its copy did. Both tests are fixed statements on pinned
words, so every column takes the same decision.
Result `d * v * scale`, times `exp(log(ub) / shape)` when boosted. After 256 rejections (probability below
0.05^256) the draw returns `d * scale`: pinned, never a loop of unknown length.

Integers in `[low, low + range)`, `1 <= range <= 2^32`: `x` = the 64-bit word `w0 | w1 << 32`; `m = x * range`
(96 bits, from two exact 64-bit products); result `m >> 64`; DECISION: reject iff `m mod 2^64 < (2^64 - range) mod
range` (Lemire 2019), then try `w2 | w3 << 32`; after the second rejection (probability at most 2^-64) the second
try's result is returned. No floating value is involved.

Permutation of `[0, n)`, `1 <= n <= 2^32`: `h = max(1, ceil(bits(n - 1) / 2))`, a balanced Feistel network on
`2h` bits, 4 rounds, round function `F_r(x) = philox4x32_10((x, r, stream_lo, stream_hi), key)[0] & (2^h - 1)`;
element `j` is `E(j)`, re-applied while the value is `>= n` (cycle walking: a bijection of `[0, n)`, at most 4
expected steps). No floating value, no sort, no tie: element j is a pure function of (seed, stream, n, j).

## Mojo interface (`from randstreams.stream import ...`)

```mojo
@fieldwise_init
struct RandStream(ImplicitlyCopyable, Movable):
    var seed_lo: UInt32
    var seed_hi: UInt32
    var stream_lo: UInt32
    var stream_hi: UInt32

def rs_stream(seed: UInt64, stream: UInt64) -> RandStream
def rs_block(s: RandStream, block: UInt64) -> SIMD[DType.uint32, 4]          # the four words of one block
def rs_unit(w: UInt32) -> Float32                                             # [0, 1), exact
def rs_unit_open(w: UInt32) -> Float32                                        # (0, 1], exact

# one draw: every function is @always_inline, takes values only (no reference, no pointer), so it inlines into
# a GPU kernel, a host loop, or a fused kernel of another family
def rs_u32_at(s: RandStream, i: UInt64) -> UInt32
def rs_uniform_at(s: RandStream, i: UInt64, low: Float32, span: Float32) -> Float32
def rs_normal_at(s: RandStream, i: UInt64, loc: Float32, scale: Float32) -> Float32
def rs_exponential_at(s: RandStream, i: UInt64, scale: Float32) -> Float32
def rs_gamma_consts(shape: Float32) -> SIMD[DType.float32, 2]                 # (d, c), once per call, host side
def rs_gamma_at(s: RandStream, i: UInt64, shape: Float32, scale: Float32,
                d: Float32, c: Float32) -> Float32
def rs_integer_at(s: RandStream, i: UInt64, low: Int64, range: UInt64) -> Int64
def rs_permutation_at(s: RandStream, n: UInt64, j: UInt64) -> UInt64

# the word-to-value transforms, for a caller that already holds the words of a block
def rs_normal_words(w0: UInt32, w1: UInt32) -> Float32                       # = neural_normal_words
```

Batched fill (`from randstreams.fill import ...`). Draws `first .. first + n - 1` of the stream, so a slice equals
the same elements of the whole stream, on either column. Parallel by block (one device thread, or one host unit,
per Philox block: 4 uniforms or 2 normals from one block call).

```mojo
comptime RS_UNIFORM = 1      # a = low, b = span (high - low)
comptime RS_NORMAL = 2       # a = loc, b = scale
comptime RS_EXPONENTIAL = 3  # a = scale, b unused
comptime RS_GAMMA = 4        # a = shape, b = scale

def rs_fill_host(dst: MutPointer[Float32, MutUntrackedOrigin], n: Int, s: RandStream, first: UInt64,
                 kind: Int, a: Float32, b: Float32) raises
def rs_fill_device(ctx: DeviceContext, dst: MutPointer[Float32, MutAnyOrigin], n: Int, s: RandStream,
                   first: UInt64, kind: Int, a: Float32, b: Float32) raises     # enqueue only, no synchronize
def rs_fill_int_host(dst: MutPointer[Int64, MutUntrackedOrigin], n: Int, s: RandStream, first: UInt64,
                     low: Int64, range: UInt64) raises
def rs_fill_int_device(ctx: DeviceContext, dst: MutPointer[Int64, MutAnyOrigin], n: Int, s: RandStream,
                       first: UInt64, low: Int64, range: UInt64) raises
def rs_permutation_host(dst: MutPointer[Int64, MutUntrackedOrigin], n: Int, s: RandStream) raises
def rs_permutation_device(ctx: DeviceContext, dst: MutPointer[Int64, MutAnyOrigin], n: Int,
                          s: RandStream) raises
```

The device fills only enqueue on the caller's context: the caller owns the buffer, the stream order and the
synchronization (hold the `DeviceBuffer` in a `var` and name it again after the last launch that reads it).
Refusals (`n < 0`, a non-finite or out-of-range parameter, `range` outside [1, 2^32], a gamma draw index at or
above 2^56) raise `Error("ValueError: randstreams: ...")` before any launch.

## Quasi-random sequences (`from randstreams.qmc import ...`)

Sobol: dimensions 1..21201 (Joe and Kuo's `new-joe-kuo-6.21201`: 2..37 compiled in, the rest the package's data file
models/sobol_directions.bin, read once per process by randstreams/sobol_numbers.mojo), 32-bit points (53-bit ones for
`bits` past 32: a table twice as wide and `sobol_wide_at`) in Gray-code order (point i is `XOR` of the direction words of the set bits of
`i ^ (i >> 1)`, the order scipy and Joe-Kuo use), so point i is a pure function of i. Scrambling, pinned: Matousek's
linear matrix scramble plus a digital shift (scipy's `scramble=True` method): per dimension a random lower
unit-triangular 32 x 32 bit matrix applied to the direction words, and a random 32-bit shift xored into every point; the
matrix rows and the shift are the u32 words of stream `rs_stream(seed, RS_TAG_SOBOL)`. The recurrence and the scramble
are one body, `sobol_expand_at`: the host's cores run it once per sequence object, and for more than 37 dimensions drawn
on a device the engine's first draw runs it there once (`QmcTable.place`), a thread a dimension, from the sequence's plan (`on_device`).

Halton: dimension j uses the j-th prime `b`; `K = max k with b^k <= 2^40`; the radical inverse of the K low digits
of i, as the integer `N = sum digit'_k b^(K-1-k)`, then `floor(N * 2^24 / b^K) * 2^-24`: integer arithmetic only,
exact. Scrambling, pinned: a random linear digit scramble `digit' = (a * digit + c) mod b` per (dimension, digit
position), `a` in [1, b-1], `c` in [0, b-1], from stream `rs_stream(seed, RS_TAG_HALTON)`. Points beyond `b^K` for
some dimension are refused.

Both return float32 in [0, 1), row-major (n, d): `dst[r * d + j]` is dimension j of point `first + r`.

```mojo
comptime RS_TAG_SOBOL: UInt64 = 0x50B0_1000_0000_0001
comptime RS_TAG_HALTON: UInt64 = 0x4A17_0000_0000_0001
comptime SOBOL_MAX_DIM = 21201

struct QmcTable(Copyable):         # built once per sequence object, on the host; a copy shares the words
    var kind: Int                  # QMC_SOBOL or QMC_HALTON
    var d: Int
    var placed: Optional[DeviceBuffer[DType.uint32]]  # the table on the device, set once by its owner (`place`, `keep`)
    var words: ArcPointer[List[UInt32]]  # Sobol: d*32 direction words, then d shifts; past 32 bits d*53 and d high halves,
                                   # then the low halves; or the plan of either, 4 + 19 (d - 1) words (`on_device`)
                                   # Halton: per dimension HALTON_STRIDE = 82 words: base, K, then 40 (a, c) pairs
    var limit: UInt64              # points available (2^min(bits, 53) for Sobol, min over j of b_j^K_j for Halton)

def sobol_table(d: Int, scramble: Bool, seed: UInt64, bits: Int = 32, on_device: Bool = False) raises -> QmcTable
def halton_table(d: Int, scramble: Bool, seed: UInt64) raises -> QmcTable
def sobol_word_at(words: MutPointer[UInt32, MutAnyOrigin], d: Int, j: Int, i: UInt64) -> UInt32
# W: a number's word, float32 (the default) or uint64, the bits of the float64 of the same integers
def halton_at[W](words: MutPointer[UInt32, MutAnyOrigin], j: Int, i: UInt64) -> Scalar[W]
def qmc_fill_host[W](t: QmcTable, first: UInt64, n: Int, dst: MutPointer[Scalar[W], MutUntrackedOrigin]) raises
def qmc_fill_device[W](ctx: DeviceContext, t: QmcTable, first: UInt64, n: Int,
                       dst: MutPointer[Scalar[W], MutAnyOrigin]) raises  # reads the placed table, else sends it; synchronizes
```

## Python (public, `mojolearn.randstreams`)

`RandomStream(seed=None, stream=0, *, device=None)` with numpy `Generator` method names and parameters (seed None:
the fixed seed 0, core/seed_none.mojo SEED_NONE_SAMPLER, where `default_rng(None)` takes a new one):
`random(size, dtype, out)`, `uniform(low, high, size)`, `normal(loc, scale, size)`, `standard_normal(size, dtype,
out)`, `exponential(scale, size)`, `standard_exponential(size, dtype, method, out)`, `gamma(shape, scale, size)`,
`standard_gamma(shape, size, dtype, out)`, `integers(low, high, size, dtype, endpoint)`, `permutation(x, axis=0)`,
`state_dict()`, `load_state_dict()` (`dtype` float32 only, `out` None only, `method` 'inv' only and its default:
'zig' refused by name; audit w680a). Call k of an object draws from stream id
`(stream << 32) | k` (so calls never overlap); results are float32 (int64 for `integers` and an int `permutation`; an
array `permutation` in its own element type, choice's body without replacement over `x.shape[axis]` taken whole).
`stats.qmc.Sobol(d, *, scramble=True, bits=None, rng=None, optimization=None, seed=None)` and
`stats.qmc.Halton(d, *, scramble=True, optimization=None, rng=None, seed=None)` with scipy.stats.qmc's `random(n, *,
workers=-1)` (every core always runs: a valid count changes no answer; 0 and below -1 refused; audit w769),
`random_base2(m)` (Sobol), `fast_forward(n)`, `reset()` (`seed` SciPy 1.18's legacy keyword of `rng`;
rng None the fixed seed 0 when scrambled; Sobol's `bits` 1 to 64, None 30: 2**bits points, 2**53 at most).

## Parameterised draws (lane w530-t18, task T18)

`RandomStream.beta(a, b, size=None)`, `binomial(n, p, size=None)`, `poisson(lam=1.0, size=None)`,
`dirichlet(alpha, size=None)`, `multivariate_normal(mean, cov, size=None, check_valid='warn', tol=1e-8, *,
method='svd')`, `choice(a, size=None, replace=True, p=None, axis=0, shuffle=True)`, `standard_t(df, size=None)`,
`lognormal(mean=0.0, sigma=1.0, size=None)`: NumPy Generator's names, signatures, broadcasting (parameters of at most
two dimensions) and refusal words (randstreams/stream_admit.mojo). Queries 13 .. 20 of the member
(randstreams/stream_member.mojo); one `RsDraw` each, run by randstreams/draws.mojo (host column) or
randstreams/device.mojo `rsd_run_device` (device column), the same unit bodies, the draw kind a compile-time parameter.
The stream is this family's own: the distribution is the contract, never NumPy's numbers.

| draw | the one body (randstreams/stream.mojo) | blocks read by draw i of the call's stream |
|---|---|---|
| gamma parts | `rs_gamma_parts` (value `rs_gamma_at`, log `rs_gamma_log_at`) | i*256 + a, as gamma |
| beta | `rs_beta_at`: Ga / (Ga + Gb) from the logs | gamma draws 2i (a) and 2i + 1 (b) |
| standard_t | `rs_standard_t_at`: N sqrt(df/2) / sqrt(G), G ~ Gamma(df/2) | gamma draw 2i; N from block (2i+1)*256 |
| poisson | `rs_poisson_at`: inversion below 10, PTRS (Loader's log mass) | i*64 + a, a < 64 |
| binomial | `rs_binomial_at`: inversion below n p' = 10, BTRS | i*64 + a, a < 64 |
| lognormal | `rs_lognormal_value` of the normal draw | as normal (i/2, two per block) |
| dirichlet row r | `rs_dirichlet_row`: softmax of k gamma logs | gamma draws r*k + j |
| multivariate_normal | normal fill of rows x k, then `rs_mvn_cell` (fma, j ascending) | as normal |
| choice, replace | `rs_integer_at` (no p); `rs_cdf_index` of NumPy's table (p) | i (integers); u32 draw i (p) |
| choice, no replace | first draws of `rs_permutation_walk` (no p); `rs_weighted_key` + stable sort (p) | Feistel; u32 draw j per entry |

DECISIONS (every column the same rule): PTRS and BTRS accept or reject by the stated tests with the integer part of
the count kept apart (exact counts; BTRS rejects a count outside [0, n] before its quick acceptance, Hormann's order),
at most 64 attempts (each accepts with probability about 0.7 or more: the cap is reached with probability below
1e-33) then the pinned value, floor(lam) for Poisson and the mode floor((n + 1) p') for binomial; the inversion arms
stop at 1024 terms or when the float32 sum stops growing. The gamma (and so beta, standard_t, Dirichlet) takes
Marsaglia and Tsang's squeeze before the logarithmic test, at most 256 attempts (never reached: each accepts with
probability >= 0.951). Counts are exact float32 integers: lam and n are at most 2^24 here. A parameter array has at most
two dimensions because the C interface's array value is a matrix: a deeper array reaches the member as its first axis
by the rest (randstreams/stream_member.mojo, RANK).
Hoisted once per call: gamma consts per shape element, Poisson consts per lam element, multivariate_normal's factor
(x_decomp's host eigensolver or Cholesky, float32), choice's cumulative table and log weights.

## Folded sites (lane w530-t18)

The library sites that drew these distributions with private copies now call the bodies above:
`autograd/special_fn.mojo` spf_gamma_draw and spf_poisson_draw (scVI's predictive counts), `x_decomp/cells.mojo`
gamma_cell (LatentDirichletAllocation's random start), `seqmc/hmm_em.mojo` _dirichlet_draw (the HMM's random start),
`mcrisk/sampling.mojo` mc_gamma (the Monte Carlo Student t scenarios and the copulas' mixing draws: gamma draw 0 of
the (seed, purpose, unit) stream; folded by audit w530-t18a, its callers' own draws start at index 1024).
Kept, a different operation: `gbdt/gpu_util/kernel/random_gen.mojo` next_poisson_f (CatBoost's own Poisson bootstrap
on its multiply-with-carry stream, Gaussian above 20). The per-site record is in the lane's evidence file.
