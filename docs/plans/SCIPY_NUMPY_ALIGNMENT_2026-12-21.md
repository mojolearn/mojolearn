# SciPy and NumPy alignment of what Mojolearn serves (2026-12-21)

Agent task w593, a reading task under `docs/plans/REFERENCE_ALIGNMENT_2026-12-21.md` and AGENTS.md part 2, "The
interface hierarchy"; completed by agent task w596 the same day (every behaviour cell read, every row classed, the
L-BFGS-B and HiGHS readings, the fix tasks updated for Andrew's decisions of 2026-12-21). The table is
[scipy_numpy_alignment_2026-12-21.tsv](scipy_numpy_alignment_2026-12-21.tsv): one row per public name of ours in the
SciPy and NumPy area, 249 rows, 19 columns (w596 added `class`). This document summarises it, ranks the differences,
cuts them into agent tasks, and lists what is decided, what only Andrew can still decide and what reading cannot
settle.

Base: lane/w506 at d9ef419c7d (w593's branch point; w596 read the same tree at ae17506376). References: SciPy 1.18.1
(`scipy/version.py:5`) and NumPy 2.5.3 (`numpy/version.py:5`) under
`~/mojolearn-wt/w506/.pixi/envs/test/lib/python3.14/site-packages/`, read as source, never imported. Nothing was
compiled, run or measured. Working extractions (grep and sed output only) are under `~/mojolearn-evidence/w593/` and
`~/mojolearn-evidence/w596/`.

What this does not redo: coverage (what is missing) is the capability audit's, `CAPABILITY_AUDIT_2026-12-21.md`; its
task numbers (C1..C26) are cited where a fix here belongs to one of them. This audit is about the INTERFACE and the
BEHAVIOUR of what is served or partly served.

## How it was read

- Our signature is the generated Python function (`python_capi/mojolearn_capi/_generated_functions.py`, the `def`
  line, its defaults tuple `_FD_F_<name>` on the line above, and its `Returns` line), because that is what a Python
  caller meets. Every row also cites the schema row it is generated from (`src/core/schema/functions/<file>:<line>`)
  for the fix. How results are packed (bunch, kept pair, hidden output, result object) was read from the function's
  `_F_<name> = _Function(...)` line and `python_capi/mojolearn_capi/_runtime.py:8360-8420`.
- The behaviour cells (w596) were read from the schema row's own `doc` (which states edge values for most rows), the
  file note of the schema, and the entry or body the row's `entry.host` names, to the line that decides; the
  reference's side from its Python source.
- How a refusal becomes a Python exception was read in the adapter: `_exception` (`RT:652-682`) raises the builtin
  class the core's class word names, the three classes of `_EXCEPTION_CLASSES` (`RT:596-597`), and otherwise
  `MojolearnError`, a `RuntimeError` subclass (`RT:525-533`). This decides two of the new defects (R-LAE, R-EMPTY-RT).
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
  (`S linalg.json`: 7 `a` rows and 3 `b` rows with `"cast": "F32", "cast_from": ["F64", "I32", "I64"]`).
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

Added by w596:

- **R-IEEE**: the entry has no finite scan; NaN and infinities follow IEEE arithmetic through the body, as the
  reference's float arithmetic does (no refusal, no warning).
- **R-EMPTY-RT**: an empty input is refused in words that carry no Python class word (`gemm/linalg_fn_entry.mojo:393-399`,
  `x_decomp/fn_entry.mojo:193-198`, `resample/fn_entry.mojo:169-175`: "mojolearn: a is empty, shape ...: Found array
  with 0 ..."), so Python raises `MojolearnError`, a `RuntimeError` (`RT:670-674`), where SciPy 1.18 returns empty
  results (`SP linalg/_basic.py:237-239`, `SP linalg/_decomp_qr.py:186-207`, `SP linalg/_decomp_lu.py:111-113`,
  `:207-210`) or raises `ValueError`.
- **R-LAE**: the core's refusals worded `LinAlgError: ...` (SciPy's words) reach Python as `MojolearnError` (a
  `RuntimeError`), not as `numpy.linalg.LinAlgError` (a `ValueError` subclass): "LinAlgError" is neither a builtin nor
  in `_EXCEPTION_CLASSES` (`RT:596-597`, `:665-674`), and the adapter's own test asserts it
  (`python_capi/tests/test_stub_forms.py:883-884`). `except np.linalg.LinAlgError:` and `except ValueError:` both miss it.
- **R-2D**: 2-D only; a stack (..., M, N) is refused (`gemm/linalg_fn_entry.mojo:389-392`) where SciPy 1.18 batches
  (`SP linalg/_decomp_qr.py:186-197`, `_apply_over_batch` elsewhere).
- **R-BOOL**: a bool array is refused with TypeError (no bool dtype in `cast_from`: `S special.json:14` and every row of
  `S special_lse.json` and `S special_tails.json`). SciPy's ufuncs accept bool; which loop NumPy picks for it is
  decided in compiled code (`SP special/_ufuncs.cpython-314-darwin.so`), so the result dtype is pinned by T8's offline
  fixture, not read.
- **R-SPEC**: the special function's row doc states SciPy's edge values (the line is cited in the cell).
- **R-TAILS**: `core/tails_d64.mojo:50-59`: NaN for a NaN argument or one outside the domain; series stop at relative
  step 1e-16, continued fractions when the factor is within 2^-52 of 1 (`:77-78`), Halley steps at 1e-8, or at a term
  bound that follows the shapes (`:32-34`); no warning, as SciPy's default `sf_error` behaviour returns silently.
- **R-DEDGE**: the support rule of the distribution file's note (`S stats_<d>.json:3-4`) and the row doc: cdf 0 / sf 1
  below the support, pdf 0 / logpdf -inf there, ppf / isf at q = 0 and 1 the support's ends, the density at z = 0 by
  the shape; as SciPy.
- **R-F32S** (stats tests and measures): the samples are cast to float32 at admission (`S stats.json:17-18` and every
  test's arrays, `"cast": "F32"`); float64 data closer than 2^-24 relative become ties or equal values; the
  statistics and p-values are finished in float64.
- **R-NOTINST**: the reference package is not installed in the test environment (its site-packages holds none of
  pywt, mne, astropy, statsmodels, osqp, pyriemann, bayesian_changepoint_detection): it cannot be read; the row keeps
  the reference's documented name.

### The three verdicts and the class

Each row carries three verdicts, never merged (Andrew, 2026-12-21):
1. `v1_correctness`: do we compute the mathematically right answer consistent with the reference? `ok` (float64),
   `ok-f32` (the same mathematics, float32 rounding of the size stated in `accuracy`), `differs` (another answer for
   the same call), `n/a` (no reference).
2. `v2_identity`: `verify:N arm:<tests>` (N verify tests execute it and a fault arm covers one of them), `verify:N
   NO-ARM`, or `NOT-IN-VERIFY`.
3. `v3_api`: `identical` (existing code migrates unchanged), `differs` (it does not), `forced` (the difference is
   one our guarantees require: float32, fixed order, fixed seeds; the row says whether the docstring states it),
   `no-reference` (no SciPy or NumPy name: another library's, or ours).

And one `class` per row (w596), the row's most serious difference:
- **DEFECT**: a wrong answer, or a call that fails (or raises another exception type) though the reference serves it.
  A defect is fixed; it is never documented as a difference.
- **INTENTIONAL**: a deliberate, legitimate choice (another reference followed on purpose, a sign convention, a
  generator); documented per name in the public docs.
- **FORCED**: required by our guarantees (float32, a fixed reduction order, fixed seeds); the parameter keeps the
  reference's name and the docstring states the difference.
- **SAME**: no difference found. **NO-REF**: no SciPy or NumPy name to differ from.

A row whose worst difference is a defect may also carry forced or intentional differences; those are listed in part
(b) "Forced" and "Intentional" by difference, not by row.

## (a) Summary counts

Rows per module, the class (w596), the API verdict (v3), the identity verdict (v2) and the correctness verdict (v1).

| module | rows | DEFECT | INTENTIONAL | FORCED | SAME | NO-REF | armed | no arm / not in verify | v1 differs |
|---|---|---|---|---|---|---|---|---|---|
| NumPy level (`quantile` .. `cumprod`) | 8 | 2 | 0 | 6 | 0 | 0 | 8 | 0 | 0 |
| `linalg` | 37 | 16 | 0 | 8 | 2 | 11 | 23 | 14 | 2 (`solve`, `expm` above 17 x 17) |
| `linalg_fast` | 4 | 0 | 0 | 0 | 0 | 4 | 0 | 4 | 0 |
| `special` | 42 | 42 | 0 | 0 | 0 | 0 | 27 | 15 | 0 |
| `stats` (tests, summaries) | 21 | 1 | 0 | 16 | 1 | 3 | 13 | 8 | 1 (`rankdata` above 2**23) |
| `stats.<dist>` (6 x 6 methods) | 36 | 0 | 0 | 0 | 36 | 0 | 6 | 30 | 0 |
| `fft` | 18 | 18 | 0 | 0 | 0 | 0 | 4 | 14 | 2 (`fftshift`, `ifftshift`) |
| `signal` | 43 | 12 | 0 | 6 | 9 | 16 | 26 | 17 | 2 (`convolve`, `correlate` of integers) |
| `optimize` | 4 | 2 | 0 | 0 | 1 | 1 | 3 | 1 | 1 (`linprog` on NaN data) |
| `integrate` | 3 | 0 | 0 | 0 | 3 | 0 | 0 | 3 | 0 |
| `cluster.hierarchy` | 5 | 5 | 0 | 0 | 0 | 0 | 0 | 5 | 0 |
| `sparse.csgraph` | 5 | 4 | 0 | 1 | 0 | 0 | 5 | 0 | 0 |
| `spatial.distance` | 3 | 0 | 0 | 2 | 1 | 0 | 3 | 0 | 0 |
| `image` (the four `scipy.ndimage` names) | 4 | 4 | 0 | 0 | 0 | 0 | 0 | 4 | 0 |
| `medimg` (the seven `scipy.ndimage` names) | 7 | 6 | 1 | 0 | 0 | 0 | 7 | 0 | 5 (bool results as uint8) |
| `resample` | 5 | 2 | 0 | 0 | 0 | 3 | 5 | 0 | 2 (`bootstrap`, `permutation_test`) |
| `isotonic.isotonic_regression` | 1 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 |
| `RandomStream`, `Sobol`, `Halton` | 3 | 3 | 0 | 0 | 0 | 0 | 3 | 0 | 0 |
| **total** | **249** | **117** | **1** | **39** | **53** | **39** | **134** | **115** | **16** |

Read plainly. Most rows class as DEFECT because a few causes reach many names, not because many algorithms are
wrong: R-BOOL alone makes all 42 `special` rows defects, the decided SciPy signature of `fft` 18, the decided module
moves and keyword-only Mojolearn parameters 20 more, R-LAE 8 linalg rows. The WRONG ANSWERS are few and named in
band 1 of part (b): `bootstrap`'s default interval, `permutation_test` without SciPy's exact test, `solve` on a
singular matrix, binary morphology returning uint8 (`~mask` is 254 / 255), `fftshift` casting to float32, `linprog`
answering on NaN data, `convolve` of large integers, `rankdata` above 2**23 elements. Where a SciPy name exists the
mathematics is SciPy's: the special functions, the distributions and the integration rules state and follow SciPy's
edge values, and the exact-or-asymptotic rules of `mannwhitneyu`, `wilcoxon`, `ks_2samp` and `kendalltau` are
SciPy's to the threshold (rows cite both sides).

Duplicate named by the brief: `linalg.to_bf16` / `from_bf16` / `matmul_bf16` (`S linalg.json:71`, `:89`, `:145`)
beside `linalg_fast.to_bf16` / `from_bf16` / `matmul_bf16` (`S linalg_fast.json:19`, `:36`, `:53`). Decided
(2026-12-21): consolidate after the rounding difference is resolved. The rounding: see T3 in part (c).

SciPy names outside SciPy's modules, with where SciPy has them (decided 2026-12-21: move to SciPy's module, no alias
kept; "two references, two names, one body" only where our module follows another reference):

| ours | SciPy's | what happens (task) |
|---|---|---|
| `image.zoom`, `image.map_coordinates`, `image.spline_filter`, `image.spline_filter1d` (`S image.json:72`, `:100`, `:126`, `:149`) | `scipy.ndimage.*` (`SP ndimage/_interpolation.py:764`, `:375`, `:137`, `:49`) | moved to `ndimage` (they have SciPy's signatures, not scikit-image's) (T12) |
| `medimg.affine_transform`, `binary_erosion`, `binary_dilation`, `binary_opening`, `binary_closing`, `binary_fill_holes` (`S medimg.json:414`, `:232`, `:257`, `:282`, `:307`, `:211`) | `scipy.ndimage.*` (`SP ndimage/_interpolation.py:480`; `_morphology.py:305`, `:407`, `:546`, `:676`, `:1083`) | moved to `ndimage`, bool results, `axes` (T12) |
| `medimg.label` (`S medimg.json:152`) | `scipy.ndimage.label(input, structure=None, output=None)` (`SP ndimage/_measurements.py:43`) | stays (scikit-image's `measure.label`); `ndimage.label` added with SciPy's form on the same body (T12) |
| `resample.bootstrap`, `resample.permutation_test` (`S resample.json:7`, `:47`) | `scipy.stats.bootstrap`, `permutation_test` (`SP stats/_resampling.py:300`, `:1679`) | moved to `stats` with SciPy's signatures (T2) |
| `Sobol`, `Halton` (top level, `S0 randstream.json:212`, `:261`) | `scipy.stats.qmc.Sobol`, `Halton` (`SP stats/_qmc.py:1761`, `:1225`) | moved to `stats.qmc`, `rng=` (T11) |
| `linalg.expm_multiply` (`S linalg.json:408`) | `scipy.sparse.linalg.expm_multiply` (`SP sparse/linalg/_expm_multiply.py:109`) | moved to `sparse.linalg` (T3) |
| `signal.dpss` (`S signal_spectral.json:7`) | `scipy.signal.windows.dpss` (`SP signal/windows/_windows.py:1971`) | moved to `signal.windows` (T6) |
| `isotonic.isotonic_regression` (`S isotonic.json:7`) | `scipy.optimize.isotonic_regression(y, *, weights, increasing)` returning an OptimizeResult (`SP optimize/_isotonic.py:15`) | stays (scikit-learn's, identical to it); SciPy's form added on the body (capability task 20, in T1's file) |

## (b) The differences, ranked

Defects first. Inside defects: reference correctness first (a call that returns another answer, or silently changes
results), then API compatibility (code that stops working: a refusal, another exception type, a wrong position, a
missing argument), by how much common code each reaches; error wording last. Then the forced and the intentional
differences, which are documented, not fixed. "NEW" marks a defect w596 found; the others are w593's.

### Defects, band 1: another answer for the same call

1. **`resample.bootstrap` gives another confidence interval by default.** Our default `method='percentile'`
   (`S resample.json:25`) where SciPy's is `'BCa'` (`SP stats/_resampling.py:302`); our `paired=True` default
   (`S resample.json:31`) where SciPy's is `paired=False` (`SP stats/_resampling.py:301`). Fix: T2.
2. **NEW: `resample.permutation_test` has no exact test.** SciPy enumerates every distinct permutation when
   `n_resamples` is at least their number and then reports the exact p-value (`SP stats/_resampling.py:1461-1471`,
   `:1521-1525`); ours always draws `n_resamples` random permutations (no enumeration anywhere under `src/resample/`).
   For small samples, the common case of a permutation test, the p-value differs from SciPy's. Fix: T2.
3. **`linalg.solve` on an exactly singular matrix returns non-finite values with a warning** (`S linalg.json:549`,
   `:565`) where SciPy and NumPy raise `LinAlgError` (`SP linalg/_basic.py:42`, `:246`). Fix: T3, T14.
4. **NEW: binary morphology returns uint8 0 / 1 where SciPy returns bool** (`medimg.binary_erosion`, `_dilation`,
   `_opening`, `_closing`, `_fill_holes`: output dtype `U8`, `S medimg.json:211-331`). `~binary_erosion(x)` gives 254
   / 255, not the inverted mask; `mask.dtype == bool` checks fail; indexing with the result selects by integer
   position, not by mask. Fix: T12.
5. **NEW: `fft.fftshift` / `ifftshift` cast to float32** (`S fft.json:374-415`: x cast to F32 from F64, I32, I64,
   C128; output F32). Both references only roll the array and keep its dtype; an int64 or float64 value float32
   cannot hold comes back changed. Nothing is computed, so identity needs no float32. Fix: T5.
6. **NEW: `optimize.linprog` answers on NaN or infinite data.** No finite check on `c`, `A_ub`, `b_ub`, `A_eq`,
   `b_eq` (only the bounds are checked, `src/optimize/optimize_fn_entry.mojo:514-520`); SciPy raises `ValueError`
   "... must not contain values inf, nan, or None" (`SP optimize/_linprog_util.py:305-347`). In the simplex every
   comparison with NaN is false, so a NaN cost never enters and a "solution" is returned. Fix: T1.
7. **NEW: `signal.convolve` / `correlate` of integer or bool input return float32** (doc `S signal.json:694`, `:716`).
   SciPy's direct method sums integers exactly and returns the inputs' type (bool for two bools); ours rounds results
   above 2**24. An integer sum is order-free, so identity does not need float32. Fix: T6.
8. **`stats.rankdata` returns float32 ranks** (`S stats.json:278`): exact below 2**23 elements, rounded above. Fix: T9.
9. **`linalg.qr(a)` returns the reduced Q (M, K), SciPy's the full Q (M, M)** (`S linalg.json:254`, `G:5752`; SciPy
   `mode='full'`, `SP linalg/_decomp_qr.py:32`). Decided: the module follows SciPy. Fix: T3.
10. **NEW: `linalg.expm` refuses matrices above 17 x 17** (`gemm/linalg_fn_entry.mojo:1717-1719`, `PK_MMAX = 17` at
    `pkpd/codes.mojo:12-14`): SciPy's `expm` takes any size. Fix: T3.

### Defects, band 2: existing code stops working (by reach)

11. **NEW: every `LinAlgError` arrives in Python as `MojolearnError` (a RuntimeError)** (R-LAE): `inv`, `cholesky`,
    `cho_factor`, `solve_triangular`, `slogdet`, `cond` and, after T3, `solve`. Code written for SciPy or NumPy
    (`except np.linalg.LinAlgError:` to fall back to `lstsq`, `except ValueError:`) does not catch it. Fix: T14.
12. **`optimize.minimize`** (T1):
    - the default method is always `'L-BFGS-B'` (`S optimize.json:120`) where SciPy chooses BFGS, L-BFGS-B or SLSQP
      from bounds and constraints (`SP optimize/_minimize.py:599-606`);
    - L-BFGS-B REFUSES bounds (`src/optimize/optimize_fn_entry.mojo:990-992`), so the most common bounded call,
      `minimize(fun, x0, bounds=b)`, is refused (what is missing: see "L-BFGS-B with bounds" below);
    - NEW: Nelder-Mead refuses bounds by the same test, where SciPy clips its simplex into them
      (`SP optimize/_optimize.py:789`, `:843`, `:876`);
    - NEW: `options={'maxfun': ...}` is refused "unknown key in options" (`optimize_fn_entry.mojo:831-832`) and
      `maxfun` (SciPy 15000) is never enforced for L-BFGS (`maxfev` is read only for Nelder-Mead, `:781-830`);
      `'eps'`, `'finite_diff_rel_step'`, `'workers'` are refused too, and an unknown key is a `ValueError` where
      SciPy only warns (`OptimizeWarning`, `SP optimize/_optimize.py:176-182`);
    - from the 6th position ours means `bounds` where SciPy means `hess` (`G:13270` vs `SP optimize/_minimize.py:54`);
      `hess`, `hessp`, `callback` are not accepted; `OptimizeResult` has no `hess_inv` (`SP optimize/_optimize.py:133`);
      x0 is not clipped into the bounds (SciPy: `SP optimize/_lbfgsb_py.py:357-358`).
    `fun` must be a built-in name or a saved ops program (`S optimize.json:140`): that one is intentional (no Python
    callback; below).
13. **`cumsum` and `cumprod` refuse float64 and every integer dtype** (`S array_stats.json:159`, `:180`). Fix: T4.
14. **`mojolearn.fft` has NumPy's signature in SciPy's module** (`G:3914` = `NP fft/_pocketfft.py:121`; SciPy `(x, n,
    axis, norm, overwrite_x, workers, *, plan)`, `SP fft/_basic.py:27`). Decided: SciPy's. `fftfreq` / `rfftfreq` lack
    `xp` and answer float32. Fix: T5.
15. **NEW: empty input refused across `linalg`** (R-EMPTY-RT: `matmul`, `qr`, `svd`, `svdvals`, `lu_factor`,
    `lu_solve`, `solve`, `lstsq`), and **stacks refused** by `matmul`, `qr`, `svd`, `svdvals`, `lu_factor`, `solve`
    (R-2D), where SciPy 1.18 answers both. Fix: T3.
16. **SciPy 1.18's own window spellings are refused**: `'hann_periodic'`, `('tukey_periodic', .25)` and any
    `_periodic` / `_symmetric` suffix (`SP signal/windows/_windows.py:2408`, `:2560`) give "Unknown window type."
    (`src/signal/windows.mojo:45`, `src/signal/fn_entry.mojo:470-473`); they are SciPy 1.18's defaults for `welch`,
    `csd`, `stft`, `istft`, `spectrogram` (`SP signal/_spectral_py.py:515`, `:690`, `:975`, `:1431`, `:1622`). Fix: T6.
17. **NEW: `signal.filtfilt(method='gust')` refused** (`src/signal/fn_entry.mojo:631-633`) and **`signal.istft(...,
    input_onesided=False)` refused** (`:1200`); SciPy serves both. `istft` also skips SciPy's NOLA warning. Fix: T6.
18. **linalg arguments SciPy callers pass**: `lu_solve`'s `trans` is keyword-only (`G:6117`) where SciPy's 3rd
    positional is `trans` (`SP linalg/_decomp_lu.py:134`); `solve` lacks `lower`, `assume_a`, `transposed`; `lstsq`
    takes NumPy's `rcond`, not SciPy's `cond` and `lapack_driver`; `svd`'s 4th positional is NumPy's `hermitian`,
    SciPy's `overwrite_a`; `lu_factor`, `svdvals` lack `overwrite_a` / `check_finite`. Fix: T3.
19. **`optimize.linprog`**: `method='highs'` (SciPy's default) refused (`S optimize.json:94`); NEW: the result has no
    `lower` / `upper` (residual, marginals) that SciPy's HiGHS result carries (`SP optimize/_linprog_highs.py:399-405`).
    Decided: `'simplex'` stays the explicit default until HiGHS is properly served (see "HiGHS" below). Fix: T1, C8.
20. **`resample.bootstrap` / `permutation_test` argument form**: a named `statistic` (`S resample.json:22`, `:62`),
    `permutation_test(x, y, ...)` where SciPy takes `data`, the keyword-only block positional, `random_state` for
    `rng`, `distribution` for `bootstrap_distribution` (`G:14602`, `SP stats/_resampling.py:283`); NEW: empty input
    refused as a RuntimeError (R-EMPTY-RT). Fix: T2.
21. **Module placements (decided: move, no alias)**: the table in part (a). Fix: T2, T3, T6, T11, T12.
22. **Mojolearn's own parameters in positional places** (rule 5 of the hierarchy): `device` in the five
    `cluster.hierarchy` functions (`G:4870`, `:4909`, `:4944`, `:4969`, `:4990`); `numeric_mode` in
    `connected_components`, `shortest_path`, `dijkstra`, `minimum_spanning_tree` (`G:3157`, `:3225`, `:3263`, `:3298`);
    `numeric_mode`, `r_first`, `q_or_prop`, `i_first` in `resample.*` (`G:14566`, `:14610`, `:14650`, `:14686`). Fix:
    T7, T2.
23. **`RandomStream`**: `random`, `standard_normal`, `standard_exponential`, `standard_gamma` lack `dtype` and `out`,
    `permutation` lacks `axis` (`NP random/_generator.pyi:64`, `:80`, `:678`); `RandomStream()` is seed 0 where
    NumPy's `default_rng()` draws fresh entropy (kept at seed 0: D8 as superseded on 2026-12-22). `Sobol` / `Halton` take `seed` for `rng`.
    Fix: T11.
24. **`signal.lombscargle(normalize='amplitude')`** returns a float64 array of 2 f interleaved values (`S
    signal_spectral.json:98`) where SciPy returns a complex array of f. Fix: T6.
25. **NEW: the special functions refuse bool arrays** (R-BOOL), and accept `out`, `where`, `casting` but not `order`,
    `dtype`, `subok`, `signature`. Fix: T8.
26. **The stats distributions are functions, not objects**: the frozen form `stats.norm(loc=1).cdf(x)` is missing
    (decided: add it as an additional form). Fix: T9 (schema), T13 (the form in the Python adapter).
27. **`medimg` morphology lacks SciPy's keyword-only `axes`.** Fix: T12.
28. **Two generated docstrings say the wrong thing**: `linalg.solve`'s Returns says "a tuple of its outputs (x,
    singular)" (`G:6171`) while Python returns `x` alone (`RT:8373`); `stats.f_oneway`'s says "a list: for each array
    its , in order" (`G:18747`). The generator: `tools/ops/adapter_templates/python_template.py:3218`. Fix: T13.
29. Warnings the reference gives and we do not (no class change; fixed with their rows' tasks, each a result notice
    once per call): numpy's RuntimeWarning for `median` of an empty slice and for an all-NaN slice of the nan*
    functions (T4); SciPy's ConstantInputWarning of `pearsonr` (T9); the NOLA warning of `istft` (T6).

### L-BFGS-B with bounds: what our body lacks, and the fix on the one body

Our `'L-BFGS-B'` is plain L-BFGS (`src/optimize/min_body.mojo:9-13`, `_opt_lbfgs` at `:68-167`): the two-loop
recursion over the last `maxcor` pairs (`:92-117`), a backtracking Armijo search (`:128-142`), the stop on
`|g|_inf <= gtol` or the relative decrease (`:87`, `:154-161`). The entry refuses bounds because nothing in it keeps an
iterate in the box (`optimize_fn_entry.mojo:990-992`: "without them L-BFGS-B is L-BFGS"). What SciPy's L-BFGS-B
(Byrd, Lu, Nocedal and Zhu 1995; Morales and Nocedal 2011, the code `_lbfgsb.setulb`, `SP optimize/_lbfgsb_py.py:412`)
does that ours does not, in iteration order:

1. **x0 is clipped into the box** (`SP optimize/_lbfgsb_py.py:357-358`). Ours: no bounds, no clip.
2. **The stop tests the projected gradient**, `max |proj g_i| <= gtol` with `proj g = P(x - g) - x`
   (`SP optimize/_lbfgsb_py.py:290-292`); ours tests `|g|_inf`, which never reaches 0 at a solution on a bound.
3. **The generalized Cauchy point**: the first local minimiser of the quadratic model `m(x) = f + g'(x - x_k) + 1/2
   (x - x_k)' B (x - x_k)` along the projected steepest-descent path `P(x_k - t g)`, found segment by segment between
   the sorted breakpoints `t_i` (`(x_i - u_i) / g_i` for `g_i < 0`, `(x_i - l_i) / g_i` for `g_i > 0`), with `B` in
   the COMPACT form `theta I - W M W'`, `W = [Y, theta S]` (n x 2m), `M` the inverse of the 2m x 2m matrix
   `[[-D, L'], [L, theta S'S]]` (D the diagonal of `S'Y`, L its strict lower triangle). Ours has the two-loop form
   only, which gives `H g` but not `B` restricted to a segment: the compact matrices are missing.
4. **The variables at a bound at the Cauchy point are fixed; the subspace minimisation** minimises the model over the
   free variables (the direct primal method: the reduced system solved through the 2m x 2m middle matrix by
   Sherman-Morrison-Woodbury), then the step is projected back into the box (the 2011 variant). Ours: none.
5. **The line search runs along `d = x_bar - x_k` with a step capped so the iterate stays in the box** (1 after the
   first iteration, where the subspace point is feasible). Ours searches along `-H g` with no cap.

The fix, on the ONE body (`_opt_lbfgs`, called by the host task and the device kernel through `opt_min_problem`,
`min_body.mojo:297-317`):
- the problem's int words carry a has-bounds flag and the block of lower / upper words (as SLSQP's constraint block
  `Cb` reaches `opt_slsqp`, `:309-311`), set once at admission (`_minimize`, `optimize_fn_entry.mojo:959-1080`, which
  already reads the `(n, 2)` bounds for SLSQP, `_sqp_block` `:845-...`);
- with bounds: steps 1 to 5 above inside `_opt_lbfgs` (the compact matrices from the stored S, Y and rho, an
  insertion or heap sort of the at most n breakpoints per iteration in the problem's own thread, the subspace step,
  the capped Armijo search: the pinned decisions M1-M3 stay, with "M3 on the projected gradient"); the scratch of
  `opt_min_scratch` grows by `2n` (bounds) `+ 2n` (breakpoints and order) `+ 2 maxcor n` (W) `+ 4 maxcor^2` (M) only
  for a problem with bounds;
- without bounds every variable is free, there is no breakpoint, the Cauchy point is the model minimiser along `-g`
  and the subspace step is the full quasi-Newton step `-H g`: the direction the two-loop recursion computes. So an
  unbounded call keeps the two-loop branch as it is (no new work, no new words: Care), and the same function serves
  both; this is one body with a once-per-problem branch, not a second minimiser;
- the entry removes the refusal at `:990-992`, clips x0, and `maxfun` becomes an L-BFGS stop (one integer compare per
  iteration, `nfev > maxfun` as SciPy's `SP optimize/_lbfgsb_py.py:432-434`, with its message 502 "TOTAL NO. OF F,G
  EVALUATIONS EXCEEDS LIMIT", `:70`);
- bits change for every call with bounds (a new answer) and for none without them.
- Verify: cases of `fn-optimize-minimize`: Rosenbrock with bounds that bind at the optimum (SciPy 1.18.1's
  `minimize(rosen, x0, method='L-BFGS-B', bounds=...)`, pinned offline: x, fun, nit, status), one with bounds that do
  not bind (must equal the unbounded answer's x to float32), and `method=None` with bounds (the auto rule). Fault arm:
  a patch that drops the projection (an iterate leaves the box) must move the binding case.

### HiGHS: what we have, what SciPy's default runs, what "properly served" needs

What we serve (`S optimize.json:56-96`): `'simplex'`, the two-phase revised simplex with Bland's rule
(`src/optimize/simplex_body.mojo:4-45`): an explicit dense inverse of the basis (M x M) updated by elementary row
operations, every number a float64 word, one problem per GPU thread; and `'pdlp'`, the restarted averaged PDHG in
float32 (`src/optimize/lp_body.mojo:4-35`), a first-order method whose answer is not a vertex.

What SciPy's default runs: `method='highs'` passes `solver=None` to HiGHS (`SP optimize/_linprog.py:653-661`), which
chooses; `'highs-ds'` is HiGHS's dual revised simplex and `'highs-ipm'` its interior-point method with a crossover to a
basic solution (`SP optimize/_linprog.py:436-441`). HiGHS's choice for an LP is made inside the compiled `_highspy`
(not readable here); its documented default for an LP is the dual simplex after presolve. The options SciPy passes
(`SP optimize/_linprog_highs.py:89-100`, `:324-340`): `maxiter`, `disp`, `presolve`, `time_limit`,
`dual_feasibility_tolerance`, `primal_feasibility_tolerance`, `ipm_optimality_tolerance`,
`simplex_dual_edge_weight_strategy` ('dantzig', 'devex', 'steepest-devex', 'steepest'), `mip_rel_gap`, `mip_max_nodes`.
The result adds `lower` and `upper` (residual, marginals) to `ineqlin` / `eqlin`, with HiGHS's sign convention, and
`crossover_nit`, `mip_node_count`, `mip_dual_bound`, `mip_gap` (`:272-280`, `:368-419`). `integrality` is served only
with `'highs'` (`SP optimize/_linprog.py:638-646`). SciPy's own `'simplex'` and `'interior-point'` are deprecated
(`:669-671`).

What "properly served" needs (decided: work toward the HiGHS default; `'simplex'` explicit until then). The core is
Mojo only, so HiGHS is never bound as a library; its methods are implemented natively (capability task C8, which comes
after C5-C7 in `functions/optimize.json`, so after T1):
1. **`'highs-ds'`: a dual revised simplex on a sparse LU factor of the basis** (with an update between
   refactorisations: Forrest-Tomlin or product form), dual steepest-edge pricing (and the other three
   `simplex_dual_edge_weight_strategy` choices), a bound-flipping ratio test with Harris's two passes, every tie
   broken by a fixed rule and every number a float64 word, so every column gives the same words. Our dense explicit
   inverse (O(M^2) words and work per pivot) is the exact-vertex reference for small problems, not the large sparse
   method HiGHS is; sparse `A_ub` / `A_eq` input (SciPy accepts CSC/CSR, `SP optimize/_linprog_highs.py:319-321`)
   comes with it.
2. **`'highs-ipm'`: a primal-dual interior point (Mehrotra predictor-corrector) on the normal equations** (the
   identical Cholesky of `A D A'`) **with a crossover to a basic solution**, so its answer is a vertex as HiGHS's is.
3. **A presolve and postsolve** (singleton rows, fixed and free columns, dominated bounds), deterministic.
4. **The result HiGHS gives**: `lower` / `upper` marginals, HiGHS's marginal signs, `crossover_nit`; status and
   message words; the `options` above by name (`time_limit` refused in words: no decision reads a clock, AGENTS.md
   "No route is ever picked at run time by timing").
5. **`integrality`**: branch and bound with a fixed node order (the `mip_*` fields), or `integrality` stays refused in
   words for `'highs'` until it lands.
6. **What will still differ, documented**: on a degenerate LP the optimal vertex returned depends on presolve and
   pricing internals; the contract is the optimal value, an optimal basic solution and valid marginals, never
   HiGHS's vertex.
Then `'highs'` (choosing `'highs-ds'` for an LP, `'highs-ipm'` beyond a size rule from cost, never a board shape)
becomes the default, the change of default is a migration-guide row, and `'simplex'` stays as the explicit
Bland's-rule method. Verify: LP cases with fixtures from SciPy 1.18.1's HiGHS (optimum, status, marginals at a
non-degenerate optimum, the vertex only where it is unique); fault arm: a patch that flips one pricing tie must move a
degenerate case's vertex and leave the optimum.

### Forced (documented, never fixed by dropping the guarantee)

- float32 across `linalg` (R-F32IN), `fft` (R-FFT), `signal` (R-SIG), the stats tests and measures (R-F32S),
  `spatial.distance`, `sparse.csgraph`, the NumPy level, `special.logsumexp` / `softmax` / `log_softmax`,
  `RandomStream`, `Sobol` (24-bit points, `src/randstreams/qmc.mojo:8-9`), `Halton`. The size of the difference is
  each row's `accuracy` cell. Visible cases: `linalg.cond` saturates near 1e7 instead of 4.5e15; `signal.lfilter` with
  high-order `ba` filters whose poles are near the unit circle (prefer `sosfilt`); `minimize`'s x agrees to about 1e-4
  relative, not 1e-8 (`S optimize.json:128`); rank tests on float64 data closer than 2^-24 relative see ties.
- `linalg.pinv`'s default `rtol` is `max(M, N)` times float32's eps for every input dtype
  (`x_decomp/pinv_cell.mojo:51-53`; SciPy uses the input dtype's eps, `SP linalg/_basic.py:1587`): the right cut for
  float32 singular values.
- Fixed orders: `cumsum` beyond 64 values, `cumprod`'s doubling tree, every fold in one order (last-bit differences).
- Subnormals flushed in the float32 families (`quantile`'s docs, `cumsum`'s).
- Docstrings that do not yet state their float32: `lfilter`, `sosfilt`, `filtfilt`, `sosfiltfilt`, `upfirdn`,
  `periodogram` (T6), the stats tests (T9), `pinv`'s default for float64 input (T3), `fftfreq` (T5), `Sobol` (T11).

### Intentional (documented per name in the public docs)

- `medimg.label` follows scikit-image's `measure.label` (another reference on purpose; `ndimage.label` is added).
- `scipy.ndimage` 1.18.1, each a defect of the reference (lane w753a, 2026-12-23; `SN` = scipy/ndimage):
  - `axes` out of order, `axes=(2, 0)`, with a footprint, structure or weights array: its axis i lies on `axes[i]`. SciPy
    lays it on the sorted axes (`SN/_filters.py:528`) while it lays the same call's `origin`, `mode` and `size`, and a
    footprint without a 0, on `axes[i]` (`:516`, `:1784`), which is what its documentation says of them.
  - `gaussian_gradient_magnitude(axes=...)` smooths the filtered axes only. SciPy hands sigma to a filter over every
    axis (`:1242`), so a sigma for each filtered axis, which its documentation asks for, raises; `gaussian_laplace` sets
    the other axes to 0 (`:1129`).
  - `gaussian_laplace` and `gaussian_gradient_magnitude` refuse a sigma of 0 on a filtered axis: SciPy skips the axis, so
    that term is no derivative. A window of size below 1 is refused by `uniform_filter`, `minimum_filter` and
    `maximum_filter` over a box, as by their 1-D forms; SciPy's box forms return the input.
  - `iterations` below 1 with a structure that repeats a cycle of images: refused once the cycle is met; SciPy never
    returns (`SN/_morphology.py:293`).
  - `distance_transform_edt` of an array without a 0: +inf and the index -1. SciPy measures to an index it never set.
  - `fourier_uniform` and `fourier_ellipsoid` with a size of 0 leave the transform (sin x / x is 1 at 0); SciPy sets
    every element but the first to 0.
  - The measurements by label: NumPy's rule for a NaN with an index as without one (SciPy sorts it out of `minimum` and
    `median` with an index only), and position -1 for a label that is not there (SciPy: the position of the array's
    first element).
  - `label` refuses a structure that is not centrosymmetric, which SciPy's documentation requires and does not check.
  - `watershed_ift` tests a neighbour's place on every axis, so no element is reached across the end of a row.
  Not defects, forms: `find_objects` answers arrays of (start, stop) for slices and no row for None; float32 arithmetic in
  the filters.
- Tie orders (lane w762, 2026-12-23; `SP` signal/_peak_finding.py, ndimage/_morphology.py, ndimage/_measurements.py read).
  Each is one fixed rule, the same on every machine. "Ours": SciPy's documentation and Python code name no order and its
  compiled code decides, so agreement with SciPy at a tie is not claimed.
  - `distance_transform_edt` indices: tie order: ours. The first zero along the last axis, of those the first along the
    axis before it, and so on. The indices printed in SciPy's docstring agree at each of their ties.
  - `distance_transform_bf` indices: tie order: ours. The last zero in row-major order.
  - `distance_transform_cdt` indices: SciPy's Python code gives the two passes and each element's start at its own number;
    which of several equal neighbours a pass keeps, the first in the structure's row-major order: tie order: ours.
  - `watershed_ift`: SciPy's documentation puts negative markers after the others; among elements of one cost, positive
    markers' last in first out, negative ones' first in first out: tie order: ours.
  - `find_peaks` with `distance`: SciPy documents that smaller peaks are removed first; of two peaks of one height the later
    is kept: tie order: ours. A flat peak is its middle sample, rounded down, as SciPy documents.
- Sign conventions: `qr`'s R diagonal non-negative (`S linalg.json:255`), `svd`'s sign rule (`:363`), `eigh` and
  `eigh_tridiagonal` eigenvectors with their largest entry positive (`:280`, `:438`); valid factorizations, other signs
  than LAPACK's.
- LAPACK drivers (`eigh`'s 'ev' .. 'gvx', `eigh_tridiagonal`'s 'stemr' ..) refused after SciPy's own checks: the
  answer is our Jacobi / bisection; `eigh_tridiagonal`'s `tol` never coarsens the answer.
- No Python callable runs inside a product operation: `minimize`'s `fun` is a built-in name or a saved ops program,
  `bootstrap` / `permutation_test` take a named statistic, `cdist` no callable metric (AGENTS.md "The core is Mojo
  only").
- `RandomStream` is another generator (Philox4x32-10): the distributions are the contract, never NumPy's numbers
  (`src/randstreams/INTERFACE.md:43`, `:187`).
- L-BFGS's line search is a pinned backtracking Armijo search where SciPy's runs More-Thuente
  (`src/optimize/min_body.mojo:9-13`); Nelder-Mead sorts ties stably (`:24-26`): the path differs, the optimum does not.
- `linprog`'s default `'simplex'` until the HiGHS methods are served (decided 2026-12-21), and, once served, a vertex
  that may differ from HiGHS's on a degenerate problem.
- `eigh` refuses an infinity or NaN even with `check_finite=False` (SciPy's LAPACK answer is undefined there).
- Defects of SciPy 1.18.1 in `scipy.integrate` that are not copied (lanes w751, w751a): `cubature` over `(-inf, b]` reads
  the integrand at `-b + (1 - t) / t` (`_cubature.py` `_InfiniteLimitsTransform`), not at the `b - (1 - t) / t` of its own
  docstring, which is what runs here; `solve_bvp` may answer `status` 0 with a residual that is NaN (every comparison
  with it is false), where this one answers 2; QUADPACK's qelg leaves its mark in the table's last place when three sums
  agree, so a later sum would be extrapolated against 1.8e308.
- `scipy.integrate`: the quadrature functions and `solve_bvp` evaluate their programs in 64-bit words (lane w763), so the
  default tolerances are met as SciPy's are; a number written in a program keeps its float64 digits and `qmc_quad`'s
  points are float64 (lane w763a). `cubature` answers 'not_converged' at once where only rounding is left (an integral of
  0 with `atol=0`), where SciPy cuts its 10000 times first and answers the same. `odeint` runs
  LSODA (lane w787), in float32: its tolerances are at least ten roundings.
- `special.hyp2f1` at a real z above 1 (lane w769): the real part of the function's two conjugate values on either side of
  its cut. SciPy 1.18.1's docstring of `hyp2f1` is in its compiled module and not in the installed Python sources, which
  call it Gauss's hypergeometric function (`special/__init__.py:593`) and name no value on the cut; the rule taken is the
  one `special/_add_newdocs.py` states for `chi` and `ci` on theirs (`:6722`, `:6834`: "for real arguments .. the real
  part"). Lane w766a's reading that SciPy's real form answers inf there is not confirmed by a run.
- `stats.qmc.PoissonDisk` (lane w769): SciPy looks for near points two grid cells away (`stats/_qmc.py`, `in_neighborhood`),
  which is less than the radius from five dimensions on, so its sample may hold two points nearer than the radius; here
  the search reaches as far as the radius does. `MultivariateNormalQMC` of a semidefinite covariance takes the Cholesky
  factor with pivots of 0 where SciPy takes the eigenvectors: another factor of the same matrix.
- `stats.invwishart.entropy` (lane w769): SciPy's term (d + 1) / 2 (log det S - log 2) is right in one dimension only; the
  definition gives (d + 1) / 2 (log det S - d log 2) in d (log det (S / 2)), and that is what runs here, judged by hand in
  two dimensions (`capi/tests/function_conformance_stats_matrices.json`).
- `scipy.interpolate.BarycentricInterpolator.add_xi` (lane w785), a defect of SciPy 1.18.1 (`interpolate/_polyint.py:836`):
  it multiplies the old nodes' products by (new - old) and the new node's by (old - new), so with an even number of nodes
  there the new weight has the wrong sign against the others and the interpolant is not the polynomial. Here the weights
  are the formula's for all the nodes, judged by hand (`capi/tests/function_conformance_w785.json`).
- `scipy.interpolate` (lanes w764, w764a), where the rule is this library's own:
  - The knots of a smoothing spline (`splrep` with `s` above 0, `univariate_spline_fit`): every interval whose part of the
    residual is above the mean allowed gets a knot at its middle data site (`interpolate/spline_run.mojo`, THE RULE).
    FITPACK's order of adding knots is in its compiled code and is not copied; the documented property is kept and
    judged: the weighted sum of squared residuals is at most `s`, within a thousandth of it.
  - `make_smoothing_spline` without `lam` searches the same cross-validation score on a stated grid in the logarithm,
    refined eight times, not by Brent's bounded method; the score has often more than one minimum, and the least found
    on the grid is taken.
  - `barycentric_interpolate`'s order of products is drawn from the fixed seed 0 without `rng`, not from entropy.
  - `make_lsq_spline` checks Schoenberg and Whitney's condition before the fit (LinAlgError), where SciPy may answer
    coefficients that the data do not determine.
  - The nearest points (`griddata`, `nearest_nd_interpolator`, `rbf_interpolator` with `neighbors`) are found on float32
    coordinates measured from the points' least ones, ties to the lower row.

## (c) Agent tasks, lane-sized, no two editing one file

Common to every task (not repeated): the reference's convention on the ONE canonical name (AGENTS.md "The interface
hierarchy"); an additional form only for a genuinely different workflow, building the same request and calling the
one body; never an alias. A MOVED name is removed from its old module outright in the same task, with its tombstone,
its CHANGELOG line and its migration-guide row; every caller, test, verify case, doc page, adapter name and example
moves with it (`rg` the old name across `src/`, `python_capi/`, `tools/`, `docs/`, `docs-site/`, `r/`, `mojo_api/` and
every adapter tree; the generated files are regenerated by the orchestrator, never edited). Care: every new argument
is read once per call at admission, outside every loop; no existing caller pays anything. Bits change wherever a
default or a result changes (every column together; no older bits are kept). Each changed behaviour gets a CASE in the
row's existing verify test (`conformance.verify` of the schema row or its `S0 verify_lanes.d/` file) with its expected
value from a REFERENCE FIXTURE pinned offline (an offline tool calls the reference once and stores its output with the
library name and version; the reference never runs in a test), and its fault arm. The arm rows all go into
`tools/identity_lanes/coverage_sabotage.tsv`, so they are written by T10, which runs LAST, after lane w597 reconciles
the native-check arms with verify coverage (`REFERENCE_ALIGNMENT_2026-12-21.md` "Before alignment is called
complete"), and takes each task's list of new cases and the arm each needs from its report. The unit of each task is
the capability audit's assignment (`CAPABILITY_AUDIT_2026-12-21.md:167-201`); the orchestrator confirms it with
`tools/ops/capi_split.py plan` (part e).

In the order the fixes are taken (`REFERENCE_ALIGNMENT_2026-12-21.md` "Order of the fixes", item 2: the two wrong
answers, then qr, minimize bounds, cumsum, fft, the module moves, Mojolearn's parameters, frozen distributions, bf16;
the new defects placed by the same rule):

| # | Task | Files (schema; bodies) | What changes | Verify cases; fixtures; fault arm (written by T10) | Unit |
|---|---|---|---|---|---|
| T2 | stats.bootstrap and stats.permutation_test (moved) | NEW `S stats_resampling.json` (module `stats`); `S resample.json` (the two rows removed; `numeric_mode`, `r_first`, `q_or_prop`, `i_first` keyword-only in the three rows that stay); `src/resample/fn_entry.mojo`; the permutation bodies under `src/resample/` (the exact enumeration) | SciPy's signatures (`SP stats/_resampling.py:300`, `:1679`): `statistic` second, everything after keyword-only, `method='BCa'`, `paired=False`, `axis`, `rng` (an int seed; `random_state` removed), `bootstrap_distribution`; `permutation_test(data, statistic, ...)`; SciPy's exact test when the distinct permutations number at most `n_resamples` (`:1461-1471`, `:1521-1525`); the empty refusal as ValueError in SciPy's words. A named statistic stays the C form, a callable refused in words | `fn-resample-bootstrap` (default call = BCa), `fn-resample-permutation-test` (SciPy's data form; a 2 x 4 sample: exact p-value); fixtures from SciPy 1.18.1's documented examples; arms: BCa replaced by percentile, the enumeration replaced by sampling | the resample unit (capi_units) |
| T3 | linalg follows SciPy (decided), with the bf16 consolidation and expm_multiply's move | `S linalg.json`; `S linalg_fast.json` (removed); NEW `S sparse_linalg.json` (module `sparse.linalg`: `expm_multiply`); `src/gemm/linalg_fn_entry.mojo`; `src/x_decomp/fn_entry.mojo`; the expm kernel's frame sizes (`src/pkpd/codes.mojo` and the expm body it bounds); the Apple fast bf16 kernel's entry | `qr` SciPy's (`mode='full'` default, 'economic', 'r', 'raw'; `overwrite_a`; `pivoting` refused unless False; `check_finite` with its scan); `svd`: SciPy's positional order (`overwrite_a` 4th), `hermitian` keyword-only after; `svdvals`, `lu_factor`: `overwrite_a`, `check_finite`; `lu_solve` `trans` third positional; `solve` SciPy's signature (`assume_a` on inv's reading, `S linalg.json:717`) and `LinAlgError` for an exactly singular a; `lstsq` `cond`, `lapack_driver` (refused unless default); stacks and empty input as SciPy 1.18 (R-2D, R-EMPTY-RT); `matmul` stacks and the degenerate shapes of contract section 8; `expm` beyond 17 x 17 (the kernel's per-thread words moved to a launch-sized workspace, AGENTS.md part 6); docstrings say the module follows SciPy and state float32 (and `pinv`'s float32 default `rtol`). BF16: ONE rounding, round-to-nearest-even on the bits WITH SUBNORMALS KEPT, a NaN to a quiet NaN (`linalg_fast`'s rule, PyTorch's `Tensor.to(torch.bfloat16)`): a conversion is defined by correct rounding, the rule is integer arithmetic on the bits (the same words on every column with no flush-to-zero dependency, so identity does not need the flush), and bf16 has float32's exponent range, so a flush throws away values the format holds; `linalg.to_bf16` / `from_bf16` / `matmul_bf16` keep their names, `numeric_mode='fast'` chooses the Apple kernel, `has_bf16` becomes a field of `linalg.profile`, the `linalg_fast` module is removed (tombstone, CHANGELOG). Bits change for subnormal inputs of `to_bf16` | `linalg.solve` (singular: LinAlgError), `fn-linalg-qr` (full mode; a stack; an empty a), `linalg.lu_solve` (trans=1 positional), `fn-pkpd-expm` (a 20 x 20 A), `linalg.to_bf16` (a subnormal input); fixtures from SciPy 1.18.1 (and PyTorch for the bf16 words); arms: the singular refusal skipped, mode default flipped, the subnormal path flushed | decomposition |
| T1 | optimize: minimize, linprog | `S optimize.json`; `src/optimize/optimize_fn_entry.mojo`; `src/optimize/min_body.mojo`; `src/optimize/opt_run.mojo` (messages); `src/optimize/words.mojo` (the bounds words) | `minimize`: L-BFGS-B with bounds on the one body (part b, "L-BFGS-B with bounds"); Nelder-Mead with bounds by SciPy's clip (`SP optimize/_optimize.py:789`, `:843`, `:876`); x0 clipped; `maxfun` accepted and enforced; `eps`, `finite_diff_rel_step`, `workers` accepted and unused (the gradients are analytic), an unknown key an OptimizeWarning as SciPy; `method=None` with SciPy's rule (`SP optimize/_minimize.py:599-606`; BFGS where we have none yet: L-BFGS-B without bounds, stated, until capability task C5); SciPy's positional order (fun, x0, args, method, jac, hess, hessp, bounds, constraints, tol, callback, options), ours keyword-only after; `hess`, `hessp`, `callback` accepted by name and refused unless None, in words; `hess_inv` where the body has it. `linprog`: non-finite `c`, `A_ub`, `b_ub`, `A_eq`, `b_eq` refused in SciPy's words; `lower` / `upper` marginals from the simplex's final prices; `'simplex'` stays the explicit default (decided), `'highs*'` refused in words naming `'simplex'` and `'pdlp'` until C8. Also `optimize.isotonic_regression` (SciPy's form on the isotonic body, capability task 20): same schema file | `fn-optimize-minimize`: bounded Rosenbrock binding and not binding, `method=None` with bounds and with constraints, `options={'maxfun': 5}`; `fn-optimize-lp-simplex`: a NaN in c (refused), `res.lower.marginals`; fixtures from SciPy 1.18.1; arms: the projection dropped, the finite check skipped | stats |
| T12 | ndimage (moved), bool results | NEW `S ndimage.json` (module `ndimage`); `S image.json` (the four rows removed); `S medimg.json` (six rows removed; `label` stays); `src/medimg/fn_entry.mojo`; `src/image/fn_entry.mojo` | `ndimage.zoom`, `map_coordinates`, `spline_filter`, `spline_filter1d`, `affine_transform`, `binary_erosion`, `binary_dilation`, `binary_opening`, `binary_closing`, `binary_fill_holes` with SciPy's signatures on the same bodies; the binary results BOOL (a bool result dtype of the C interface; if none exists in `core/member_abi.mojo`, the uint8 words flagged as bool so every adapter returns its language's bool), `axes` keyword-only; interpolation output the input's float dtype; `ndimage.label(input, structure=None, output=None)` returning `(labeled, num_features)` on medimg.label's body (two references, one body, the reason beside both rows) | `fn-ndimage-<name>` cases on the existing bodies (dtype bool asserted; `~result` equal to the complement); fixtures from SciPy 1.18.1; arm: the result written as uint8 | series |
| T5 | fft follows SciPy (decided) | `S fft.json`; `src/x_fft/fn_entry.mojo` | first argument `x`, 5th `overwrite_x` (accepted: no copy is made), `workers` accepted and refused unless None or the column's, `plan` refused unless None; `out` and `pairs` keyword-only after; `fftfreq` / `rfftfreq` accept `xp=None` by name and state float32; `fftshift` / `ifftshift` move bytes of ANY dtype with no cast (a permutation computes nothing). Docstrings state complex64 | `fn-fft-c2c` (keyword `x=`, positional `overwrite_x`), `fn-fft-helpers` (an int64 array above 2**24 shifted exactly); fixtures from SciPy 1.18.1; arm: the shift cast to float32 | series |
| T4 | NumPy level: cumsum / cumprod dtypes, quantile weights, the warnings | `S array_stats.json`; `src/autograd/array_cum_entry.mojo`; `src/x_prep/order_stats_entry.mojo` | `cumsum` / `cumprod` accept float64 and integers (cast once to float32 in identical, the docstring says so; or an exact integer scan, which is order-free; `dtype=` NumPy's meaning, refusing only dtypes not built, in words); `weights=` for `method='inverted_cdf'` on the order-statistics body; numpy's RuntimeWarnings (empty slice, all-NaN slice) as result notices, once per call | `cumsum` (float64, int64 input), `quantile` (weights), `nanmedian` (an all-NaN line: the notice); fixtures from NumPy 2.5.3 | prep / metricsfn (capi_units) |
| T6 | signal: windows, filtfilt gust, istft, convolve exactness, lombscargle, dpss moved | `S signal.json`; `S signal_spectral.json` (dpss removed; lombscargle); NEW `S signal_windows.json` (module `signal.windows`: `dpss`); `src/signal/windows.mojo`; `src/signal/fn_entry.mojo`; `src/signal/sig_decide.mojo`; the filtfilt and convolve bodies in `src/signal/sig_body.mojo` | `window_code` strips a `_periodic` / `_symmetric` suffix and sets `sym` from it (`SP signal/windows/_windows.py:2533-2561`); defaults spelled `'hann_periodic'`, `('tukey_periodic', .25)` (the same numbers); `filtfilt(method='gust')` (Gustafsson's initial conditions on the lfilter body); `istft(input_onesided=False)`; the NOLA warning as a notice; `convolve` / `correlate` of integer and bool inputs summed exactly in int64 on the direct body and returned in the reference's dtype (bool for two bools); `lombscargle` complex128 for `'amplitude'`; `signal.windows.dpss`; docstrings of `lfilter`, `sosfilt`, `filtfilt`, `sosfiltfilt`, `upfirdn`, `periodogram` state float32 | `fn-signal-design` (`'hann_periodic'`, `'blackman_symmetric'`), `fn-signal-spectral` (the default spelling), `fn-signal-filtfilt` (gust), `fn-signal-stft` (two-sided input), a convolve case of int64 values above 2**24; fixtures from SciPy 1.18.1; arms: the suffix ignored, the integer path through float32 | series |
| T7 | Mojolearn parameters keyword-only (hierarchy, csgraph) | `S hierarchy_fn.json`, `S csgraph.json` | move `device` (hierarchy, five rows) and `numeric_mode` (csgraph, four rows) behind `*` in `signature`; no body changes | the existing cases, called by keyword | cluster / decomposition |
| T9 | stats: float64 ranks, the frozen form's schema, the float32 statements | `S stats.json`; `S stats_<dist>.json` (six files); `src/x_prep/stats_entry.mojo`; `src/x_prep/stats_measures_entry.mojo` | `rankdata` float64 ranks (exact everywhere); `iqr`, `zscore`: a float64 result field (the float32 values widen exactly) or the statement kept; the docstrings of the tests state their float32 samples (R-F32S); `pearsonr`'s ConstantInputWarning as a notice; each distribution file declares its frozen form (the parameters a frozen object holds, its methods' rows) for T13 to generate (decided: add) | `stats.rankdata` (the result dtype float64 asserted; the rounding itself needs more than 2**23 elements, beyond verify's light fixtures, so the case checks the dtype and a half-integer tie rank), `stats.norm` frozen `cdf`; fixtures from SciPy 1.18.1 | metricsfn |
| T11 | RandomStream and QMC (moved) | `S0 randstream.json` (the Sobol and Halton rows' module `stats.qmc`); `src/randstreams/run.mojo`; `src/randstreams/qmc.mojo`; `src/core/seed_none.mojo` (the stream's group) | `dtype` and `out` on `random`, `standard_normal`, `standard_exponential`, `standard_gamma` (float32 served; float64 served or refused in words); `permutation(x, axis=0)`; `RandomStream(seed=None)` is the fixed seed of the sampler group of `core/seed_none.mojo` (D8 as superseded on 2026-12-22); `stats.qmc.Sobol` / `Halton` with `rng=` (`seed` removed; AMENDED by lane w680 and its audit w680a, 2026-12-23: `seed` is KEPT because SciPy 1.18.1 keeps it: `stats/_qmc.py` decorates each engine's `__init__` with `_transition_to_rng('seed', replace_doc=False)`, and `scipy/_lib/_util.py:142` with no `end_version` passes `seed=` on as `rng` with no warning and raises SciPy's TypeError ("__init__() got multiple values for argument now known as rng ...") when both are given; the engines take `rng` keyword-only, so the decorator's positional rule never applies. "Parameters are what people expect": the reference's accepted spelling of one mechanism stays accepted); the docstrings state float32 and Sobol's 24-bit points | `fn-randstreams-draws` (`permutation(axis=1)`; two unseeded streams agree), `fn-randstreams-qmc` (`rng=`); fixtures: NumPy / SciPy shapes and dtypes only (the values are ours by design) | the randstream unit (capi_units) |
| T8 | special: bool input and the remaining ufunc keywords | `S special.json`, `S special_lse.json`, `S special_tails.json` | bool added to `cast_from` (the dtype SciPy's loop answers for bool, pinned by the fixture); `order`, `dtype`, `subok`, `signature` accepted by name and refused unless default, in words (as `where` / `casting`, `S special.json:18-19`) | one bool case and one refusal case per keyword on `special.erf`; fixture: SciPy 1.18.1's `erf(np.array([True, False]))` with its dtype | series / metricsfn |
| T14 | the Python adapter's exception classes | `python_capi/mojolearn_capi/_runtime.py` (`_EXCEPTION_CLASSES`, `RT:596-597`); `python_capi/tests/test_stub_forms.py` (`:883-885`) | "LinAlgError" maps to `numpy.linalg.LinAlgError` (a ValueError subclass) when numpy is importable (the adapter imports it optionally, `RT:76-79`), else to a `mojolearn.LinAlgError(ValueError)` of the same name, the test asserting it; every other language adapter's mapping of the same class word read and aligned by its forms test | the adapter forms test (`tools/ops/adapter_forms.sh`): `_exception("LinAlgError: ...")` is a `numpy.linalg.LinAlgError` | none (adapter) |
| T13 | the Python generator: Returns lines and the frozen distributions | `tools/ops/adapter_templates/python_template.py` (around `:3218`) | leave out `python_hidden` outputs; fix the `star` list form's sentence (`G:18747`); generate the frozen form T9's schema declares (`stats.norm(loc, scale)` an object whose methods call the same entry with the stored parameters: an additional form for the workflow of fixed parameters and many calls) | the adapter forms test | none (generator; the orchestrator regenerates) |
| T10 | fault arms for every unarmed served name (runs last, after w597) | `tools/identity_lanes/coverage_sabotage.tsv`; new patches under `src/core/sabotage/` (or the family's `sabotage/`) | one arm per BODY (a name on an armed body adds its tests to that arm's row): the 115 rows marked NO-ARM / NOT-IN-VERIFY in the table, minus what w597 finds protected by a native-check arm, plus every new case of T1-T9, T11, T12, T14; `linalg.profile` / `require_identical` get their verify cases first | each arm must move its tests (native_fault_runner) | none (tooling) |

Overlap check (files): T1 alone `optimize.json` and `src/optimize/*`; T2 alone `resample.json`, `stats_resampling.json`
and `src/resample/*`; T3 alone `linalg.json`, `linalg_fast.json`, `sparse_linalg.json`, `gemm/linalg_fn_entry.mojo`,
`x_decomp/fn_entry.mojo` and the expm frame; T4 alone `array_stats.json`; T5 alone `fft.json`, `x_fft/fn_entry.mojo`;
T6 alone the signal files; T7 alone `hierarchy_fn.json`, `csgraph.json`; T8 alone the special files; T9 alone
`stats.json`, `stats_<dist>.json`, `x_prep/stats_*`; T11 alone `randstream.json`, `randstreams/*`,
`core/seed_none.mojo`; T12 alone `image.json`, `medimg.json`, `ndimage.json`, their entries; T13 alone the template;
T14 alone `_runtime.py` and its test; T10 alone the sabotage table. One dependency that is not a shared file: T13
generates what T9 declares (the frozen form's schema key is named in both briefs; T13 runs after T9 merges). HiGHS
(capability task C8) edits `optimize.json` and runs after T1. Already owned elsewhere and not repeated here: linkage's
13 missing metrics and `optimal_ordering` (C25, `CAPABILITY_AUDIT_2026-12-21.md:201`), negative weights in
`shortest_path` (C18, `:181`), the missing distribution methods (C9, `:170`), `minimize`'s other methods (C5, `:168`).

### The intentional differences to document

Each goes into the public docs of its name (AGENTS.md part 7: in user voice, no status words): the list under (b)
"Intentional", and every "Forced" item whose docstring does not yet state it (named there with its task).

### Migration guide rows, 0.9.1 -> 0.9.2 (this area)

| kind | 0.9.1 | 0.9.2 | task |
|---|---|---|---|
| moved | `mojolearn.resample.bootstrap(data, statistic='mean', ..., random_state=0, ...)` | `mojolearn.stats.bootstrap(data, statistic, *, n_resamples=9999, ..., rng=None)` | T2 |
| changed default | `bootstrap(method='percentile', paired=True)` | `method='BCa'`, `paired=False` (SciPy's) | T2 |
| renamed field | `BootstrapResult.distribution` | `bootstrap_distribution` | T2 |
| moved | `mojolearn.resample.permutation_test(x, y=None, ...)` | `mojolearn.stats.permutation_test(data, statistic, *, ..., rng=None)` (data a sequence of samples) | T2 |
| changed result | permutation p-values always Monte Carlo | exact when the distinct permutations number at most `n_resamples` | T2 |
| keyword-only | `resample.monte_carlo_integrate` / `resample_indices`'s `numeric_mode`, `i_first` positional | keyword-only | T2 |
| moved | `mojolearn.Sobol`, `mojolearn.Halton` (`seed=`) | `mojolearn.stats.qmc.Sobol`, `Halton` (`rng=`) | T11 |
| default kept | `RandomStream()` seed 0 | `RandomStream()` seed 0 (D8 as superseded on 2026-12-22) | T11 |
| moved | `mojolearn.linalg.expm_multiply` | `mojolearn.sparse.linalg.expm_multiply` | T3 |
| removed module | `mojolearn.linalg_fast.to_bf16` / `from_bf16` / `matmul_bf16` / `has_bf16` | `linalg.to_bf16(..., numeric_mode='fast')` (and the others); `linalg.profile().has_bf16` | T3 |
| changed result | `linalg.to_bf16` flushes subnormals | subnormals rounded to nearest even, kept | T3 |
| changed default | `linalg.qr(a)` reduced Q (M, K); modes 'reduced', 'complete' | `mode='full'` (Q (M, M)); SciPy's 'full', 'economic', 'r', 'raw' | T3 |
| changed order | `linalg.svd(a, full_matrices, compute_uv, hermitian)` | `svd(a, full_matrices, compute_uv, overwrite_a, check_finite, lapack_driver, *, hermitian)` | T3 |
| renamed argument | `linalg.lstsq(a, b, rcond)` | `lstsq(a, b, cond, ...)` | T3 |
| changed order | `linalg.lu_solve(..., *, trans)` | `lu_solve(lu_and_piv, b, trans=0, ...)` | T3 |
| changed behaviour | `linalg.solve` on a singular a: a warning and non-finite x | raises `LinAlgError` | T3 |
| changed exception | linalg's `LinAlgError` refusals raised `MojolearnError` (RuntimeError) | `numpy.linalg.LinAlgError` (a ValueError) | T14 |
| renamed argument | `fft.fft(a, n, axis, norm, out, ...)` and the other transforms | `fft(x, n, axis, norm, overwrite_x, workers, *, plan, out, ...)` | T5 |
| changed result | `fft.fftshift` / `ifftshift` return float32 | the input's dtype | T5 |
| moved | `mojolearn.signal.dpss` | `mojolearn.signal.windows.dpss` | T6 |
| changed default | spectral functions' window `'hann'` / `('tukey', 0.25)` | `'hann_periodic'` / `('tukey_periodic', .25)` (the same numbers) | T6 |
| changed result | `signal.lombscargle(normalize='amplitude')` a float64 (2 f,) array | complex128 (f,) | T6 |
| changed result | `signal.convolve` / `correlate` of integer or bool input: float32 | the reference's dtype, integers exact | T6 |
| moved | `mojolearn.image.zoom`, `map_coordinates`, `spline_filter`, `spline_filter1d` | `mojolearn.ndimage.*` | T12 |
| moved | `mojolearn.medimg.affine_transform`, `binary_erosion`, `binary_dilation`, `binary_opening`, `binary_closing`, `binary_fill_holes` | `mojolearn.ndimage.*`, binary results bool | T12 |
| added | (none) | `mojolearn.ndimage.label(input, structure, output)`; `medimg.label` unchanged | T12 |
| keyword-only | `cluster.hierarchy.*`'s `device`; `sparse.csgraph.*`'s `numeric_mode` positional | keyword-only | T7 |
| changed default | `optimize.minimize(method='L-BFGS-B')` | `method=None` (SciPy's rule) | T1 |
| changed order | `minimize(fun, x0, args, method, jac, bounds, tol, options, ...)` | SciPy's: `(fun, x0, args, method, jac, hess, hessp, bounds, constraints, tol, callback, options, *, ...)` | T1 |
| changed result | `stats.rankdata` float32 ranks | float64 | T9 |
| changed input | `cumsum` / `cumprod` refuse float64 and integers | accepted | T4 |

## (d) Decisions

Made by Andrew on 2026-12-21 (`REFERENCE_ALIGNMENT_2026-12-21.md` "Decisions"), and how this document applies them:

| was | decision | applied in |
|---|---|---|
| D1 linalg's reference | follow SciPy's conventions | T3 (`qr`, `svd`, `solve`, `lstsq`, `lu_solve`; `cholesky` stays upper) |
| D2 fft's reference | follow SciPy's signatures | T5 |
| D3 module placement | move to the corresponding SciPy module, no alias | T2, T3, T6, T11, T12 (the table in part a) |
| D4 frozen distributions | add them | T9 (schema), T13 (the generated form) |
| D5 bf16 duplicate | consolidate after the rounding difference is resolved | T3 (the rounding: round-to-nearest-even with subnormals kept) |
| D6 non-SciPy signal functions | keep them | no task (their own references when installed: part e) |
| D7 linprog | work toward the HiGHS default; `'simplex'` explicit until then | T1 (the interim), C8 (part b, "HiGHS") |
| D8 `RandomStream(seed=None)` | SUPERSEDED 2026-12-22 (was: fresh entropy). Andrew: "our defaults should be ... deterministic"; "i was thinking the SYNTAX should align not necessarily the defaults". The fixed seed 0; so are `Sobol` / `Halton` `rng=None`, `bootstrap` and `permutation_test` (core/seed_none.mojo SEED_NONE_SAMPLER) | T11, lane w710 |
| `minimize` bounds | a deficiency to fix, not a difference | T1 (part b, "L-BFGS-B with bounds") |

Still for Andrew (new):

- **D9. `special` and bool input.** Options: (a) accept bool, cast once to the dtype SciPy's loop answers (pinned by
  the fixture); (b) keep refusing and document it. Recommendation: (a); it is one cast at admission and code that
  passes a mask to `expit` or `xlogy` migrates unchanged.
- **D10. linalg on empty input.** Options: (a) answer empty arrays as SciPy 1.18 does (and `det` 1, `slogdet` (1, 0),
  as now); (b) refuse with a ValueError (SciPy's class, our words). Recommendation: (a), the reference's behaviour;
  (b) at least, because a RuntimeError for an empty input matches neither reference.
- **D11. HiGHS sequencing.** C8 is capability task 20 in the capability audit's order. Options: (a) keep that order
  (the interim `'simplex'` default stays documented for longer); (b) pull `'highs-ds'` forward to follow T1 directly,
  since SciPy's default call `linprog(c, A_ub, b_ub)` is the commonest LP call. Recommendation: (b).

## (e) What reading could not settle

1. `eigh`'s sweep cap: the entry dispatches through the column's x_decomp table (`gemm/linalg_fn_entry.mojo:1171-1176`,
   `:1415`); which constant a call reaches (`x_decomp/rr.mojo:238` 60 sweeps on the host, `x_decomp/jacobi_eigh_device.mojo:101`
   15 in the device kernel) is the table's choice and is not readable from the entry. Either way there is no
   non-convergence error.
2. SciPy's result dtype for a bool argument to a special function, and SciPy's ndimage behaviour on size-0 arrays:
   both are decided in compiled code (`_ufuncs`, `_nd_image`). T8's and T12's offline fixtures pin them.
3. `eigh_tridiagonal` with n = 0: no branch for it in `decomposition/tridiag_fn_run.mojo` (`rg 'n == 0'` finds none);
   the answer is decided by a run; T3's fixture pins SciPy's.
4. HiGHS's own choice between its simplex and its IPM for `method='highs'` is made inside `_highspy`
   (`SP optimize/_linprog.py:657-661` passes `solver=None`); the documented default for an LP is the dual simplex.
5. Fault arms are matched by verify-test name and by `core:<name>` in column 5 of
   `tools/identity_lanes/coverage_sabotage.tsv`. Arms of native checks (`tools/identity_lanes/*.checks`) protect
   bodies by check program and are not counted, so some NO-ARM rows may be protected
   (`tools/ops/native_fault_runner.py` `lane_arms` is the authority; lane w597 reconciles them). One mismatch seen: the
   table names arm test `fn-linalg-dequantize-int8`, but `src/core/verify_coverage.tsv` lists no such test for
   `linalg.dequantize_int8`.
6. The generated Python file (`G`) was read as it is at the base commit; that it is in step with the schema was not
   checked (the generator's `--check` would; the orchestrator runs it).
7. The library unit of T2, T4 and T11 (`tools/ops/capi_units.json`; `tools/ops/capi_split.py plan` decides).
8. The `statsmodels` (`stats.multipletests`), PyWavelets, MNE, astropy, osqp, pyriemann and
   bayesian_changepoint_detection references are not installed under the test environment (R-NOTINST); their rows
   carry the reference's documented name and no reference file:line. Decision D6 keeps those names; their audit needs
   the packages installed in a reference environment.
9. Whether a bool C result dtype exists for T12 (`core/member_abi.mojo` was not read for it): T12 reads it first.
