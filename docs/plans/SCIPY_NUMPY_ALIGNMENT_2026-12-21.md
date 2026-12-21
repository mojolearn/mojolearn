# SciPy and NumPy alignment of what Mojolearn serves (2026-12-21)

Agent task w593, a reading task under `docs/plans/REFERENCE_ALIGNMENT_2026-12-21.md` and AGENTS.md part 2, "The
interface hierarchy". The table is [scipy_numpy_alignment_2026-12-21.tsv](scipy_numpy_alignment_2026-12-21.tsv): one
row per public name of ours in the SciPy and NumPy area, 249 rows, 18 columns. This document summarises it, ranks the
differences, cuts them into agent tasks, and lists what only Andrew can decide and what reading could not settle.

Base: lane/w506 at d9ef419c7d (this branch was cut there). References: SciPy 1.18.1 (`scipy/version.py:5`) and NumPy
2.5.3 (`numpy/version.py:5`) under `~/mojolearn-wt/w506/.pixi/envs/test/lib/python3.14/site-packages/`, read as source,
never imported. Nothing was compiled, run or measured. Working extractions (grep and sed output only) are under
`~/mojolearn-evidence/w593/`.

What this does not redo: coverage (what is missing) is the capability audit's, `CAPABILITY_AUDIT_2026-12-21.md`; its
task numbers (C1..C26) are cited where a fix here belongs to one of them. This audit is about the INTERFACE and the
BEHAVIOUR of what is served or partly served.

## How it was read

- Our signature is the generated Python function (`python_capi/mojolearn_capi/_generated_functions.py`, the `def`
  line, its defaults tuple `_FD_F_<name>` on the line above, and its `Returns` line), because that is what a Python
  caller meets. Every row also cites the schema row it is generated from (`src/core/schema/functions/<file>:<line>`)
  for the fix. How results are packed (bunch, kept pair, hidden output, result object) was read from the function's
  `_F_<name> = _Function(...)` line and `python_capi/mojolearn_capi/_runtime.py:8360-8420`.
- The reference is the `def` line and its docstring's Parameters / Returns. Compiled SciPy modules (csgraph,
  `linear_sum_assignment`) carry their signature only in the embedded docstring; those rows cite the `.so` and the
  docstring's line inside it. The special functions are ufuncs; they cite `scipy/special/_ufuncs.pyi`.
- Verify reach is `src/core/verify_coverage.tsv` (the generated table of which verify tests execute each name); a
  fault arm is a row of `tools/identity_lanes/coverage_sabotage.tsv` whose column 5 names one of those tests or the
  name itself (with `core:` stripped). Arms of native checks (`tools/identity_lanes/*.checks`) are not counted (part e).

### Path keys and rule codes used in the table

Paths: `S` = `src/core/schema/functions/`, `S0` = `src/core/schema/`, `G` = the generated Python functions file,
`GE` = `python_capi/mojolearn_capi/_generated_estimators.py`, `RT` = `python_capi/mojolearn_capi/_runtime.py`,
`SP` / `NP` = `scipy/` / `numpy/` under the site-packages directory above, `VC` = verify coverage, `ARM` = the
sabotage table.

- **R-F32IN** (linalg): every array is read as float32; float64 and int32 / int64 are cast once
  (`S linalg.json` rows: 7 `a` rows and 3 `b` rows with `"cast": "F32", "cast_from": ["F64", "I32", "I64"]`).
  Results are float32 where both references answer float64 for float64 input. Expected difference: about 6e-8
  relative for well-conditioned work, about cond(a) times that for solves and inverses.
- **R-UFUNC** (special): `S special.json:3`: any rank, NumPy broadcasting, float32 in gives float32 out, float64 and
  every integer dtype give float64 (SciPy's ufunc loops do the same for these three cases); `where` and `casting` are
  accepted and refused unless default; `order`, `dtype`, `subok`, `signature` are not accepted (TypeError).
- **R-DIST** (`stats.<dist>.*`): `S stats_norm.json:3` (the same note in the other five files): float64 always,
  NumPy broadcasting, absent loc / scale are 0 / 1, a non-positive scale or q outside [0, 1] gives NaN, as SciPy.
- **R-TEST** (`stats` tests): float64 statistics and p-values (`S stats.json` outputs), `nan_policy` and `keepdims`
  keyword-only, as SciPy's `_axis_nan_policy` decorator adds them.
- **R-FFT**: real input cast once to float32, complex results complex64 (`S fft.json:3` note, row docs).
- **R-SIG**: signals float32, times and frequencies float64 (`S signal_spectral.json:3`, `S signal_cross.json:3`).
- **R-NOTREAD**: that column was not read to the body for that row; it is listed in part (e), never guessed.

### The three verdicts

Each row carries three verdicts, never merged (Andrew, 2026-12-21):
1. `v1_correctness`: do we compute the mathematically right answer consistent with the reference? `ok` (float64),
   `ok-f32` (the same mathematics, float32 rounding of the size stated in `accuracy`), `differs` (another answer for
   the same call), `n/a` (no reference).
2. `v2_identity`: `verify:N arm:<tests>` (N verify tests execute it and a fault arm covers one of them), `verify:N
   NO-ARM`, or `NOT-IN-VERIFY`.
3. `v3_api`: `identical` (existing code migrates unchanged), `differs` (it does not), `forced` (the difference is
   one our guarantees require: float32, fixed order, fixed seeds; the row says whether the docstring states it),
   `no-reference` (no SciPy or NumPy name: another library's, or ours).

## (a) Summary counts

Rows per module, the API verdict (v3), the identity verdict (v2: an arm or not), and the correctness verdict (v1).
fft's 14 rows marked "as fft" in the table count as `differs` (NumPy's signature in SciPy's module, plus float32).

| module | rows | identical | differs | forced | no reference | armed | no arm / not in verify | v1 differs |
|---|---|---|---|---|---|---|---|---|
| NumPy level (`quantile` .. `cumprod`) | 8 | 0 | 2 | 6 | 0 | 8 | 0 | 0 |
| `linalg` | 37 | 12 | 8 | 6 | 11 | 23 | 14 | 1 (`solve`) |
| `linalg_fast` | 4 | 0 | 0 | 0 | 4 | 0 | 4 | 0 |
| `special` | 42 | 42 | 0 | 0 | 0 | 27 | 15 | 0 |
| `stats` (tests, summaries) | 21 | 15 | 2 | 1 | 3 | 13 | 8 | 0 |
| `stats.<dist>` (6 x 6 methods) | 36 | 36 | 0 | 0 | 0 | 6 | 30 | 0 |
| `fft` | 18 | 3 | 14 | 1 | 0 | 4 | 14 | 0 |
| `signal` | 43 | 12 | 8 | 7 | 16 | 26 | 17 | 0 |
| `optimize` | 4 | 1 | 2 | 0 | 1 | 3 | 1 | 0 |
| `integrate` | 3 | 3 | 0 | 0 | 0 | 0 | 3 | 0 |
| `cluster.hierarchy` | 5 | 0 | 5 | 0 | 0 | 0 | 5 | 0 |
| `sparse.csgraph` | 5 | 0 | 4 | 1 | 0 | 5 | 0 | 0 |
| `spatial.distance` | 3 | 1 | 0 | 2 | 0 | 3 | 0 | 0 |
| `image` (the four `scipy.ndimage` names) | 4 | 0 | 4 | 0 | 0 | 0 | 4 | 0 |
| `medimg` (the seven `scipy.ndimage` names) | 7 | 0 | 6 | 0 | 1 | 7 | 0 | 0 |
| `resample` | 5 | 0 | 2 | 0 | 3 | 5 | 0 | 1 (`bootstrap`) |
| `isotonic.isotonic_regression` | 1 | 0 | 0 | 0 | 1 | 1 | 0 | 0 |
| `RandomStream`, `Sobol`, `Halton` | 3 | 0 | 3 | 0 | 0 | 3 | 0 | 0 |
| **total** | **249** | **125** | **60** | **24** | **40** | **134** | **115** | **2** |

Read plainly: where a SciPy name exists, the argument names, order and defaults are SciPy's in most of `special`,
`stats`, `stats.<dist>`, `signal` and the SciPy-convention part of `linalg`. The large gaps are not syntax: they
are two answers that differ by default (`bootstrap`, `solve` on a singular matrix), defaults and refusals that stop
common SciPy code (`minimize` with bounds, `cumsum` of float64, SciPy 1.18's window spellings), two modules that
follow NumPy where the module is SciPy's (`fft`, part of `linalg`), and 115 served names with no fault arm, so the
same bits are not proven to be caught when they break (30 of them the distribution methods).

Duplicate named by the brief: `linalg.to_bf16` / `from_bf16` / `matmul_bf16` (`S linalg.json:71`, `:89`, `:145`)
beside `linalg_fast.to_bf16` / `from_bf16` / `matmul_bf16` (`S linalg_fast.json:19`, `:36`, `:53`). Neither has a
NumPy or SciPy reference (NumPy has no bfloat16). They are not the same answer today: `linalg.to_bf16` flushes
subnormals before rounding (`S linalg.json:72`), `linalg_fast.to_bf16` rounds without the flush (`S
linalg_fast.json:20`). The one that should stay is `linalg.*`: it is the identical route on every column, takes
`device`, and is in verify with an arm (`matmul_bf16`: `fn-linalg-matmul-bf16`, `gemm-bf16`); `linalg_fast.*` is
refused on every build without the Apple fast candidate (`S linalg_fast.json:3`) and is in no verify test. The
Apple kernel becomes the `numeric_mode='fast'` route of the same three names, and `has_bf16` a field of
`linalg.profile` (decision D5, because it removes a public module).

SciPy names outside SciPy's modules (the brief's list), with where SciPy has them:

| ours | SciPy's | interface |
|---|---|---|
| `image.zoom`, `image.map_coordinates`, `image.spline_filter`, `image.spline_filter1d` (`S image.json:72`, `:100`, `:126`, `:149`) | `scipy.ndimage.*` (`SP ndimage/_interpolation.py:764`, `:375`, `:137`, `:49`) | SciPy's arguments; float32 output where SciPy keeps the input dtype or (spline filters) answers float64 |
| `medimg.affine_transform`, `binary_erosion`, `binary_dilation`, `binary_opening`, `binary_closing`, `binary_fill_holes` (`S medimg.json:414`, `:232`, `:257`, `:282`, `:307`, `:211`) | `scipy.ndimage.*` (`SP ndimage/_interpolation.py:480`; `_morphology.py:305`, `:407`, `:546`, `:676`, `:1083`) | SciPy's order and defaults; SciPy's keyword-only `axes` missing |
| `medimg.label` (`S medimg.json:152`) | `scipy.ndimage.label(input, structure=None, output=None)` (`SP ndimage/_measurements.py:43`) | NOT SciPy's: ours is scikit-image's `measure.label(label_image, background, return_num, connectivity)` |
| `resample.bootstrap`, `resample.permutation_test` (`S resample.json:7`, `:47`) | `scipy.stats.bootstrap`, `permutation_test` (`SP stats/_resampling.py:300`, `:1679`) | another signature and another default (part b, items 1 and 8) |
| `Sobol`, `Halton` (top level, `S0 randstream.json:212`, `:261`) | `scipy.stats.qmc.Sobol`, `Halton` (`SP stats/_qmc.py:1761`, `:1225`) | `seed` where SciPy names it `rng` |
| `linalg.expm_multiply` (`S linalg.json:408`) | `scipy.sparse.linalg.expm_multiply` (`SP sparse/linalg/_expm_multiply.py:109`) | SciPy's positional part |
| `signal.dpss` (`S signal_spectral.json:7`) | `scipy.signal.windows.dpss` (`SP signal/windows/_windows.py:1971`) | identical |
| `isotonic.isotonic_regression` (`S isotonic.json:7`) | `scipy.optimize.isotonic_regression(y, *, weights, increasing)` returning an OptimizeResult (`SP optimize/_isotonic.py:15`) | ours is scikit-learn's (identical to it); SciPy's form is capability task 20 |

## (b) The differences, ranked

Ranked by Andrew's order: reference correctness first (a call that returns another answer, or silently changes
results), then API compatibility (code that stops working: a refusal, a wrong position, a missing argument), with
error wording last. Inside each band, by how much common code it reaches.

### Band 1: another answer for the same call (v1 differs, or a default that changes results)

1. **`resample.bootstrap` gives another confidence interval by default.** Our default `method='percentile'`
   (`S resample.json:25`) where SciPy's is `'BCa'` (`SP stats/_resampling.py:302`); our `paired=True` default
   (`S resample.json:31`) where SciPy's is `paired=False` (`SP stats/_resampling.py:301`). A user who moves a
   default `bootstrap` call gets a different interval with no error. Fix: T2.
2. **`linalg.solve` on an exactly singular matrix returns non-finite values with a warning** (`S linalg.json:549`,
   `:565`) where SciPy raises `LinAlgError` (`SP linalg/_basic.py:42`, `:246`) and so does NumPy. Code that catches
   `LinAlgError` to fall back to `lstsq` silently carries infinities on. Fix: T3.
3. **`linalg.qr(a)` returns the reduced Q (M, K), SciPy's returns the full Q (M, M)** (ours `mode='reduced'`, NumPy's,
   `S linalg.json:254`, `G:5752`; SciPy `mode='full'`, `SP linalg/_decomp_qr.py:32`). Shapes differ, so most code
   fails loudly downstream, but `Q.T @ b` on a tall matrix changes length silently. Our R also has a non-negative
   diagonal where LAPACK leaves signs (`S linalg.json:255`): a valid QR, documented, other signs. Decision D1; T3.
4. **`linalg.cholesky` returns the UPPER factor (SciPy's) where `numpy.linalg.cholesky` returns the LOWER** (`S
   linalg.json:621` follows `SP linalg/_decomp_cholesky.py:58`; `NP linalg/_linalg.py:790`). Right for SciPy users,
   silently the other triangle for NumPy users of `mojolearn.linalg`. No code change if D1 confirms SciPy; the
   docstring says which reference the module follows.
5. **`optimize.linprog` with defaults runs our revised simplex where SciPy runs HiGHS** (`S optimize.json:72`,
   `SP optimize/_linprog.py:179`). The optimum value agrees; on a degenerate problem another optimal vertex can come
   back. Decision D7.
6. **float32 where the reference answers float64, with no identity need**: `stats.rankdata` (float32 ranks, `S
   stats.json:278`: exact below 2**23 elements, rounded above), `stats.iqr`, `stats.zscore` (`S stats.json:550`,
   `:572`, while their neighbours `sem` and `describe` answer float64). Fix: T9.
7. Everything float32 by our contract (`linalg`, `fft`, `signal`, `spatial.distance`, `sparse.csgraph`, the NumPy
   level, `RandomStream`): `forced`; the expected size of the difference is in each row's `accuracy` column. Where it
   is visible: `linalg.cond` saturates near 1e7 instead of 4.5e15; `signal.lfilter` with high-order `ba` filters
   whose poles are near the unit circle (prefer `sosfilt`, which is well conditioned); `minimize`'s x agrees to about
   1e-4 relative, not 1e-8 (`S optimize.json:128`). Each such docstring must state float32 ("Parameters are what
   people expect"); `cdist`, `pdist`, `csgraph`, `quantile`, `matmul` already do (rows cite where).

### Band 2: existing code stops working (API, by reach)

8. **`optimize.minimize`**: the default method is always `'L-BFGS-B'` (`S optimize.json:120`) where SciPy chooses
   BFGS, L-BFGS-B or SLSQP from bounds and constraints (`SP optimize/_minimize.py:599-606`); and our L-BFGS-B
   REFUSES bounds (`src/optimize/optimize_fn_entry.mojo:990-992`), so `minimize(fun, x0, bounds=b)`, the most common
   bounded call, is refused. From the 6th position ours means `bounds` where SciPy means `hess` (`G:13270` vs `SP
   optimize/_minimize.py:54`); `hess`, `hessp`, `callback` are not accepted; `OptimizeResult` has no `hess_inv`
   (`SP optimize/_optimize.py:133`). `fun` must be a built-in name or a saved ops program (`S optimize.json:140`):
   that one is by design (no Python callback) and refused in words. Fix: T1.
9. **`cumsum` and `cumprod` refuse float64 and every integer dtype** (`S array_stats.json:159`, `:180`), NumPy's most
   common inputs (`NP _core/fromnumeric.py:2877`, `:3451`). Fix: T4.
10. **`mojolearn.fft` has NumPy's signature in SciPy's module name** (`G:3914`: `(a, n, axis, norm, out, *, device,
    pairs)` = `NP fft/_pocketfft.py:121`; SciPy `(x, n, axis, norm, overwrite_x, workers, *, plan)`, `SP
    fft/_basic.py:27`). `fft(x=...)`, `overwrite_x`, `workers`, `plan` fail; a 5th positional `True` lands in `out`.
    NumPy callers migrate unchanged. Decision D2; T5.
11. **SciPy 1.18's own window spellings are refused**: `'hann_periodic'`, `('tukey_periodic', .25)` and any
    `_periodic` / `_symmetric` suffix (`SP signal/windows/_windows.py:2408`, `:2560`) give "Unknown window type."
    (`src/signal/windows.mojo:45`, `src/signal/fn_entry.mojo:470-473`). They are SciPy 1.18's DEFAULTS for `welch`,
    `csd`, `stft`, `istft`, `spectrogram`, `coherence` (`SP signal/_spectral_py.py:515`, `:690`, `:975`, `:1431`,
    `:1622`); ours default to `'hann'` / `('tukey', 0.25)` (`G:15805`, `:15960`), the same numbers. Code copied from
    SciPy 1.18's documentation fails. Fix: T6.
12. **`resample.bootstrap` / `permutation_test` have another argument form** besides band 1: `statistic` is a name
    (`'mean'`, ...) not a callable (`S resample.json:22`, `:62`); `permutation_test(x, y, ...)` where SciPy takes
    `data` (a sequence of samples); SciPy's keyword-only block (`n_resamples` ... `rng`) is positional in ours, with
    `random_state` for `rng`; `BootstrapResult.distribution` where SciPy's attribute is `bootstrap_distribution`
    (`G:14602`, `SP stats/_resampling.py:283`); and they live in `resample`, not `stats`. Fix: T2; decision D3.
13. **linalg arguments SciPy callers pass**: `lu_solve`'s `trans` is keyword-only (`G:6117`) where SciPy's 3rd
    positional is `trans` (`SP linalg/_decomp_lu.py:134`); `solve` lacks `lower`, `assume_a`, `transposed` (`SP
    linalg/_basic.py:57`); `lstsq` takes NumPy's `rcond`, not SciPy's `cond` and `lapack_driver`; `svd`'s 4th
    positional is NumPy's `hermitian`, SciPy's `overwrite_a`; `lu_factor`, `svdvals` lack `overwrite_a` /
    `check_finite`. Fix: T3 (after D1).
14. **Mojolearn's own parameters in positional places** (rule 5 of the hierarchy: optional, keyword-only, last):
    `device` positional in all five `cluster.hierarchy` functions (`G:4870`, `:4909`, `:4944`, `:4969`, `:4990`);
    `numeric_mode` positional in `connected_components`, `shortest_path`, `dijkstra`, `minimum_spanning_tree`
    (`G:3157`, `:3225`, `:3263`, `:3298`); `numeric_mode`, `r_first`, `q_or_prop`, `i_first` positional in
    `resample.*` (`G:14566`, `:14610`, `:14650`, `:14686`). No SciPy call breaks today (they come after SciPy's
    arguments), but SciPy adding a positional argument would collide. Fix: T7, T2.
15. **`optimize.linprog`'s `method='highs'` (SciPy's default and its own recommendation) is refused** (`S
    optimize.json:94`). Decision D7.
16. **The stats distributions are functions, not objects**: `stats.norm.cdf(x, loc, scale)` works; the frozen
    form `stats.norm(loc=1).cdf(x)`, and `rvs`, `logcdf`, `logsf`, `fit`, `stats`, `interval` do not (capability task
    C9 adds the methods). Decision D4 for the frozen form.
17. **ndimage names in `image` / `medimg`**, `medimg.label` with scikit-image's signature, and the missing `axes`
    keyword of the morphology functions (part a table). Decision D3; T12.
18. **`RandomStream`**: NumPy Generator's method names, argument order and defaults (`GE:36400-36455`), but
    `random`, `standard_normal`, `standard_exponential`, `standard_gamma` lack `dtype` and `out`, `permutation` lacks
    `axis` (`NP random/_generator.pyi:64`, `:80`, `:678`); draws are float32; `RandomStream(seed=0)` where NumPy's
    `default_rng(seed=None)` draws fresh entropy (decision D8). Values differ from NumPy by design (another generator:
    `src/randstreams/INTERFACE.md:43`, `:187`). `Sobol` / `Halton` take `seed` where SciPy names it `rng`. Fix: T11.
19. **`signal.lombscargle(normalize='amplitude')`** returns a float64 array of 2 f interleaved values (`S
    signal_spectral.json:98`) where SciPy returns a complex array of f. Fix: T6.
20. **The special ufuncs** accept `out`, `where`, `casting` but not `order`, `dtype`, `subok`, `signature`
    (TypeError for an unknown keyword). Rare. Fix: T8.
21. **Two generated docstrings say the wrong thing**: `linalg.solve`'s Returns says "a tuple of its outputs (x,
    singular)" (`G:6171`) while Python returns `x` alone (`RT:8373`); `stats.f_oneway`'s says "a list: for each array
    its , in order" (`G:18747`). The generator, not the schema: `tools/ops/adapter_templates/python_template.py:3218`.
    Fix: T13.

### Band 3: identity (verify and fault arms)

22. **115 served names have no fault arm (6 of them are in no verify test at all)** (part a). By family: the 30 `stats.<dist>`
    methods other than `cdf` (only `beta.sf` and the six `cdf` are armed); 15 `special` functions (`ndtri`,
    `expit`, `logit`, `log_expit`, `log1p`, `expm1`, `entr`, `softplus`, `i0`, `betainccinv`, `gammainccinv`,
    `stdtrit`, `chdtrc`, `chdtri`, `fdtri`); 14 of 18 `fft` names; the five `cluster.hierarchy` functions; the three
    `integrate` functions; `linalg.lu_factor`, `lu_solve`, `solve`, `lstsq` and the int8 / int15 / bf16 conversion
    functions; `signal.detrend`, `convolve`, `correlate`, `zpk2tf`, `zpk2sos`, `sos2tf`, `dpss`, `lombscargle*` and
    the multitaper family; `stats.ranksums`, `wilcoxon`, `ttest_rel`, `ttest_1samp`, `rankdata`, `ks_2samp`,
    `multipletests`, `ttest_confidence_interval`; `optimize.linear_sum_assignment`; the four `image` ndimage names.
    Not in verify at all: `linalg.profile`, `linalg.require_identical` and the four `linalg_fast` names (fast, not an
    identical test). Fix: T10.

### Band 4: words

Refusal and error TEXT was not ranked; where an error TYPE differs it is in band 1 or 2 (`solve`'s warning for
SciPy's `LinAlgError`). Our refusal texts name the supported alternative throughout the rows read.

## (c) Agent tasks, lane-sized, no two editing one file

Common to every task (not repeated): the reference's convention on the ONE canonical name (AGENTS.md "The interface
hierarchy"); an additional form only for a genuinely different workflow, building the same request and calling the
one body; never an alias. Care: every new argument is read once per call at admission, outside every loop; no
existing caller pays anything. Bits change wherever a default changes (every column together; no older bits are
kept). Each changed behaviour gets a CASE in the row's existing verify test (`conformance.verify` of the schema row
or its `S0 verify_lanes.d/` file) with its expected value from a REFERENCE FIXTURE pinned offline (an offline tool
calls the reference once and stores its output with the library name and version; the reference never runs in a
test), and its fault arm (a row of `tools/identity_lanes/coverage_sabotage.tsv` plus its patch). Because every task
would add arm rows to that one file, the arm rows of T1..T9, T11, T12 are written by T10, which runs LAST and takes
each task's list of new verify cases from its report. The unit (library compile unit) of each task is the capability
audit's assignment (`CAPABILITY_AUDIT_2026-12-21.md:167-201`); the orchestrator confirms it with
`tools/ops/capi_split.py plan` (part e).

| # | Task | Files (schema; bodies) | What changes | Verify cases and fixtures | Unit |
|---|---|---|---|---|---|
| T1 | optimize: SciPy's `minimize` and `linprog` interface | `S optimize.json`; `src/optimize/optimize_fn_entry.mojo` | `minimize`: SciPy's positional order (fun, x0, args, method, jac, hess, hessp, bounds, constraints, tol, callback, options), ours keyword-only after; `method=None` with SciPy's rule (`SP optimize/_minimize.py:599-606`, BFGS where we have no BFGS: the capability task C5 order, until then L-BFGS-B without bounds is BFGS's answer and is stated); L-BFGS-B WITH bounds (the projected step of the existing L-BFGS-B body; remove the refusal at `:990-992`); `hess`, `hessp`, `callback` accepted by name and refused unless None, in words; `hess_inv` returned where the body has it. `linprog`: as decided in D7. Also `optimize.isotonic_regression` (SciPy's form on the isotonic body, capability task 20) since it is the same schema file | `fn-optimize-minimize` cases: bounded rosenbrock with the default method, the auto rule with constraints; fixtures from SciPy 1.18.1 `minimize` | stats |
| T2 | stats.bootstrap and stats.permutation_test (SciPy's) | `S resample.json`; `src/resample/fn_entry.mojo` | SciPy's signatures (`SP stats/_resampling.py:300`, `:1679`): `statistic` second and required, everything after keyword-only, `method='BCa'`, `paired=False`, `axis`, `rng` (an int seed; our `random_state` spelling removed, no alias), `bootstrap_distribution` as the field name; `numeric_mode`, `r_first`, `q_or_prop`, `i_first` keyword-only; a named statistic stays the C form and a Python callable is refused in words. Placement as D3 decides (recommended: `stats.bootstrap`, `stats.permutation_test`, the `resample` names removed with their tombstone and CHANGELOG line) | cases of `fn-resample-bootstrap` (default call, BCa) and `fn-resample-permutation-test` (SciPy's data form); fixtures from SciPy's documented examples, pinned offline | the unit of resample's rows (capi_units) |
| T3 | linalg: SciPy's arguments and errors | `S linalg.json`; `src/gemm/linalg_fn_entry.mojo` | after D1: `qr` SciPy's (`mode='full'`, 'economic', `overwrite_a`, `pivoting` refused unless False, `check_finite`); `svd`, `svdvals`, `lu_factor` `overwrite_a`, `check_finite`, `lapack_driver` accepted (no copy is made; drivers refused unless default); `lu_solve`'s `trans` third positional; `solve` SciPy's signature with `assume_a` on inv's existing `assume_a` reading (`S linalg.json:717`), and `LinAlgError` for an exactly singular a (both references); `lstsq` `cond`. Docstrings state the module follows SciPy and float32 | cases of `linalg.solve` (singular refusal), `fn-linalg-qr` (full mode), `linalg.lu_solve` (trans=1); fixtures from SciPy 1.18.1 | decomposition |
| T4 | NumPy level: cumsum / cumprod dtypes, quantile weights | `S array_stats.json`; `src/autograd/array_cum_entry.mojo`, `src/x_prep/order_stats_entry.mojo` | `cumsum` / `cumprod` accept float64 and integers (cast once to float32 in identical, the docstring says so; `dtype=` NumPy's meaning, refusing only dtypes not built, in words); `weights=` for `method='inverted_cdf'` (NumPy's only weighted method) on the order-statistics body | cases of `cumsum` (float64, int64 input), `quantile` (weights); fixtures from NumPy 2.5.3 | prep / metricsfn (capi_units) |
| T5 | fft: the reference D2 decides | `S fft.json`; `src/x_fft/fn_entry.mojo` | with D2 = SciPy: first argument `x`, 5th `overwrite_x` (accepted, no copy is made), `workers` accepted and refused unless None or the column's, `plan` refused unless None; `out` and `pairs` keyword-only after; `fftfreq` / `rfftfreq` accept `xp=None` by name. Docstrings state complex64 | cases of `fn-fft-c2c` (keyword `x=`, positional overwrite_x) | series |
| T6 | signal: windows and lombscargle | `S signal.json`, `S signal_spectral.json`; `src/signal/windows.mojo`, `src/signal/fn_entry.mojo` | `window_code` strips a `_periodic` / `_symmetric` suffix and sets `sym` from it (SciPy's rule: the suffix overrides `fftbins`, `SP signal/windows/_windows.py:2533-2561`); default spellings `'hann_periodic'` and `('tukey_periodic', .25)` as SciPy 1.18 (the same numbers); `lombscargle` returns complex128 for `'amplitude'`; docstrings of `lfilter` and the spectral functions state float32 | cases of `fn-signal-design` (`'hann_periodic'`, `'blackman_symmetric'`) and `fn-signal-spectral` (default spelling); fixtures from SciPy 1.18.1 `get_window` | series |
| T7 | Mojolearn parameters keyword-only (hierarchy, csgraph) | `S hierarchy_fn.json`, `S csgraph.json` | move `device` (hierarchy, five rows) and `numeric_mode` (csgraph, four rows) behind `*` in `signature`; no body changes | the existing cases, called by keyword | cluster / decomposition |
| T8 | special: the remaining ufunc keywords | `S special.json`, `S special_lse.json`, `S special_tails.json` | `order`, `dtype`, `subok`, `signature` accepted by name and refused unless default, in words (as `where` / `casting`, `S special.json:18-19`) | one refusal case per keyword on `special.erf` | series / metricsfn |
| T9 | stats: float64 answers and the frozen distribution form | `S stats.json`; `S stats_<dist>.json` (six files); `src/x_prep/stats_entry.mojo`, `src/core/special_tails_entry.mojo` | `rankdata`, `iqr`, `zscore` answer float64 (or, if a float32 body must stay, the docstring says so); the frozen form per D4 as an additional form building the same call | cases of `stats.rankdata`, `stats.iqr`, `stats.zscore` | metricsfn |
| T10 | fault arms for every unarmed served name (runs last) | `tools/identity_lanes/coverage_sabotage.tsv`; new patches under `src/core/sabotage/` (or the family's `sabotage/`) | one arm per BODY (one body, one arm: a name on an armed body adds its tests to that arm's row): the 115 rows marked NO-ARM / NOT-IN-VERIFY in the table, plus every new case T1-T9, T11, T12 report; `linalg.profile` / `require_identical` get their verify cases first | each arm must move its tests (native_fault_runner) | none (tooling) |
| T11 | RandomStream and QMC | `S0 randstream.json`; `src/randstreams/run.mojo`, `src/randstreams/qmc.mojo` | `dtype` and `out` on `random`, `standard_normal`, `standard_exponential`, `standard_gamma` (float32 served; float64 served or refused in words); `permutation(x, axis=0)`; `Sobol` / `Halton` `rng=` (SciPy's name; `seed` removed) and placement under `stats.qmc` (decided D.0, capability audit part c item 2); D8 for seed=None | cases of `fn-randstreams-draws` (`permutation(axis=1)`), `fn-randstreams-qmc` (`rng=`) | the randstream unit (capi_units) |
| T12 | ndimage names | `S image.json`, `S medimg.json` (and a new `S ndimage.json` if D3 says so); `src/medimg/fn_entry.mojo`, `src/image/` entry | per D3: `ndimage.zoom`, `map_coordinates`, `spline_filter(1d)`, `affine_transform`, `binary_*`, `label` (SciPy's `(input, structure, output)`, returning `(labeled, num_features)`) on the same bodies, the reason beside both rows (two references, one body: image follows scikit-image, medimg MONAI); the morphology functions' `axes` | `fn-ndimage-<name>` cases on the existing bodies | series |
| T13 | the Python docstring generator's Returns line | `tools/ops/adapter_templates/python_template.py` (around `:3218`) | leave out `python_hidden` outputs; fix the `star` list form's sentence (`G:18747`) | the adapter forms test (`tools/ops/adapter_forms.sh`) | none (generator; the orchestrator regenerates) |

Overlap check: T1 alone edits `optimize.json` and `optimize_fn_entry.mojo`; T2 alone `resample.json`; T3 alone
`linalg.json` and `linalg_fn_entry.mojo`; T6 alone the signal files; T9 alone the stats files; T8 alone the special
files; T10 alone the sabotage table. Already owned elsewhere and not repeated here: linkage's 13 missing metrics and
`optimal_ordering` (capability task C25, `CAPABILITY_AUDIT_2026-12-21.md:201`), negative weights in `shortest_path`
(C18, `:181`), the missing distribution methods (C9, `:170`), `minimize`'s other methods (C5, `:168`).

## (d) Decisions only Andrew can make

- **D1. Which reference `mojolearn.linalg` follows where SciPy and NumPy disagree** (`qr`, `svd`, `solve`, `lstsq`,
  `cholesky`'s triangle). Options: (a) SciPy throughout, NumPy only for names SciPy lacks (`slogdet`, `cond`,
  `matmul`); (b) NumPy where the w530-t13 lane chose it (status quo: `qr`, `svd`, `solve`, `lstsq` NumPy's, the rest
  SciPy's); (c) a second module `mojolearn.numpy.linalg` with NumPy's forms on the same bodies. Recommendation: (a).
  The module is named after `scipy.linalg`, the interface hierarchy names SciPy for scientific computing, and today a
  user of either reference meets a mixture (a NumPy user gets SciPy's upper Cholesky, a SciPy user NumPy's reduced
  QR). (a) changes `qr`'s default output (bits and shapes change).
- **D2. Which reference `mojolearn.fft` follows.** Options: (a) SciPy's `scipy.fft` (argument `x`, `overwrite_x`,
  `workers`, `plan`); (b) NumPy's `numpy.fft` (status quo, `out`). Recommendation: (a), for the same reason as D1;
  the common NumPy call (`fft(a, n, axis, norm)` positionally) still works unchanged under (a).
- **D3. Placement of SciPy names served in other modules**: `ndimage` names (image, medimg), `stats.bootstrap` /
  `permutation_test` (resample), `stats.qmc.Sobol` / `Halton` (top level), `sparse.linalg.expm_multiply` (linalg),
  `signal.windows.dpss` (signal). Options per name: (a) move to SciPy's module (a public-interface change, listed
  for you by "No duplicates"); (b) add the SciPy name beside the existing one under "Two references, two names, one
  body" where the existing module follows ANOTHER reference (image: scikit-image; medimg: MONAI); (c) leave.
  Recommendation: (b) for image / medimg (they have their own references), (a) for resample's two, the QMC engines,
  `expm_multiply` and `dpss` (their current modules have no other reference, so a second name would be a duplicate).
- **D4. The frozen distribution form** (`stats.norm(loc, scale).cdf(x)`): add it as an additional form (a different
  workflow: parameters fixed once, many calls) that builds the same call of the same body? Recommendation: yes.
- **D5. The bf16 duplicate**: keep `linalg.to_bf16` / `from_bf16` / `matmul_bf16` and make the Apple fast kernel
  their `numeric_mode='fast'` route, removing the `linalg_fast` module (tombstone, CHANGELOG), `has_bf16` becoming a
  field of `linalg.profile`? And which rounding (with or without the subnormal flush) both routes use.
  Recommendation: yes, and one rounding rule (the identical one, with the flush), since a `fast` route may relax the
  order of a sum, not the definition of a conversion.
- **D6. Non-SciPy functions under `signal`** (PyWavelets' `dwt` family, MNE's multitaper family, astropy's
  Lomb-Scargle model and false-alarm probability, pyriemann's `covariances`, `cusum`, the Bayesian changepoint
  detector): keep them in `signal` (status quo) or move each to its reference's module? Recommendation: keep, and
  audit them against their own references in the next audit round (PyWavelets and MNE are not installed in the test
  environment, so this audit could not read them).
- **D7. `linprog`'s default and SciPy's method names.** Options: (a) keep `method='simplex'` as our default, the
  docstring stating the difference, `'highs*'` refused in words (status quo); (b) accept `'highs'` as a name for our
  default solver (an alias of another algorithm: against "No duplicates"); (c) implement or bind HiGHS's methods
  (a capability, task C8). Recommendation: (a) now, (c) when C8 lands.
- **D8. `RandomStream()` with no seed**: today a fixed 0 (`S0 randstream.json:8` params, `GE:36472`); NumPy's
  `default_rng()` draws fresh entropy, and AGENTS.md "Unseeded calls" says a sampler with no seed draws a new one.
  Options: (a) `seed=None` default joining the splitter group of `core/seed_none.mojo`; (b) keep 0 and state it.
  Recommendation: (a), since the rule already places samplers there.

## (e) What reading could not settle

1. Every `R-NOTREAD` cell of the table: NaN and infinity handling, empty and one-element input, ties, zero variance
   and singular input for the rows marked so. These were read for `quantile`'s family, `cdist`/`pdist`, `solve`,
   `lu_factor`, `solve_triangular`, `linkage`, the csgraph tie rules, `erf`, the distribution functions' parameter
   domains and `stats.<dist>` dtypes; not for the others. The next step is the body of each row
   (`entry.host` in its schema row), not a guess.
2. Whether `linalg.inv` and `linalg.cholesky` refuse a singular / non-positive-definite matrix with SciPy's
   `LinAlgError` (`S linalg.json:717`, `:621`; the doc of `inv` was read only to `assume_a`).
3. Whether a bool array is refused by the special functions (`S special.json:14` lists no BOOL in `cast_from`), and
   which loop SciPy's ufuncs pick for bool (float32 or float64).
4. `pinv`'s default tolerance: SciPy's `atol`/`rtol` defaults scale with float64 eps; whether ours uses float32 eps
   (the row reads `S linalg.json:692` only to its signature).
5. Fault arms are matched by verify-test name and by `core:<name>` in column 5 of
   `tools/identity_lanes/coverage_sabotage.tsv`. Arms of native checks (`tools/identity_lanes/*.checks`) protect
   bodies by check program and are not counted, so some NO-ARM rows may be protected
   (`tools/ops/native_fault_runner.py` `lane_arms` is the authority). One mismatch seen: the table names arm test
   `fn-linalg-dequantize-int8`, but `src/core/verify_coverage.tsv` lists no such test for `linalg.dequantize_int8`.
6. The generated Python file (`G`) was read as it is at the base commit; that it is in step with the schema was not
   checked (the generator's `--check` would; the orchestrator runs it).
7. The library unit of T2, T4 and T11 (`tools/ops/capi_units.json`; `tools/ops/capi_split.py plan` decides).
8. The `statsmodels` (`stats.multipletests`), PyWavelets, MNE, astropy and pyriemann references are not installed
   under the test environment; their rows carry the reference's documented name but no reference file:line.
9. `mannwhitneyu`, `wilcoxon`, `ks_2samp`, `kendalltau` and `permutation_test` choose an exact or asymptotic method
   (`method='auto'`); whether our rule for that choice is SciPy's (sample-size thresholds, ties) was not read.
10. `simpson`'s rule for an even number of samples (SciPy 1.18 changed it) and `linprog`'s status codes for
    infeasible and unbounded problems against SciPy's.
