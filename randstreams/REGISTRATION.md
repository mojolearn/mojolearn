# randstreams: what the integrator adds to shared files (lane nf-randstreams, 2026-12-01)

The lane edited no existing file. Every line below is for the integrator, modelled on the survival family's rows
(grep `x_survival` in each file for the neighbour to copy). The family is an EXPANSION LANE named `randstreams`, so
`host_surface.py` fixes its names: host family `x_randstreams`, host binding `_mojolearn_x_randstreams_host`, GPU
binding `_mojolearn_x_randstreams`, fragment `python/mojolearn/_surface_randstreams.py`.

## Files this lane created outside the brief's literal list (names fixed by the existing machinery)

- `bindings/_mojolearn_x_randstreams.mojo`, `bindings/_mojolearn_x_randstreams_host.mojo`,
  `bindings/build_x_randstreams.sh`, `bindings/build_x_randstreams_host.sh`: `bindings/build_host_family.sh` and
  `host_surface.expansion_host_family` require `_mojolearn_x_<lane>_host` / `build_x_<lane>_host.sh`.
- `python/mojolearn/_surface_randstreams.py`, `python/mojolearn/_expansion_randstreams.py`:
  `host_surface.expansion_fragment_path` reads `_surface_<lane>.py`; the expansion door mirrors `_expansion_survival.py`.
All are new files no other lane can own.

## 1. Generated entries (run, do not hand-write)

    the per-binding build (tools/merged_bindings.py entry)     # writes build/entry/entry__mojolearn_x_randstreams.mojo and
                                                 # build/entry/entry__mojolearn_x_randstreams_host.mojo
    python3 tools/host_routes_table.py --write   # after step 2: python/mojolearn/_host_routes.py gains
                                                 # '_mojolearn_x_randstreams' in both route tuples and
                                                 # '_mojolearn_x_randstreams': '_mojolearn_x_randstreams_host' twice

## 2. python/mojolearn/host_surface.py

`EXPANSION_LANES`: append after `"stats"`:

```python
                   # lane nf-randstreams (2026-12-01): random streams (python/mojolearn/_surface_randstreams.py)
                   "randstreams",
```

## 3. python/mojolearn/__init__.py (the lazy name table, beside the `_expansion_survival` block)

```python
    # _expansion_randstreams (lane nf-randstreams: counter-based random streams, Sobol and Halton)
    "RandomStream": "._expansion_randstreams", "Sobol": "._expansion_randstreams", "Halton": "._expansion_randstreams",
```

and the same three names in `__all__` if that list is kept by hand.

## 4. bindings/merged_groups.json

- `_doc`: `"2026-12-01 (lane nf-randstreams): _mojolearn_native_randstreams holds the random-streams family's GPU binding _mojolearn_x_randstreams (darwin_metal1 like every family GPU binding); _mojolearn_native_x_randstreams_host holds _mojolearn_x_randstreams_host (release family randstreams); no build has recorded either peak."`
- In BOTH GPU group maps (beside `"_mojolearn_native_survival": ["_mojolearn_x_survival"]`):
  `"_mojolearn_native_randstreams": ["_mojolearn_x_randstreams"]`
- In the host group map (beside `"_mojolearn_native_x_survival_host"`):
  `"_mojolearn_native_x_randstreams_host": ["_mojolearn_x_randstreams_host"]`

## 5. bindings/development_groups.json

- GPU section (beside `"x_survival": ["_mojolearn_x_survival"]`): `"x_randstreams": ["_mojolearn_x_randstreams"]`
- host section (beside `"x_survival": ["_mojolearn_x_survival_host"]`): `"x_randstreams": ["_mojolearn_x_randstreams_host"]`

## 6. bindings/release_families.json

- `families`: `"randstreams": ["_mojolearn_x_randstreams", "_mojolearn_x_randstreams_host"]`
- `lanes`: regenerate with the tool that writes them (`tools/release_families.py`); with the declaration
  `bindings/lane_tests/randstreams.json` both lanes test `randstreams` only.

## 7. tools/release_github_build.py (the per-group job rows; start at the survival rows, no recorded peak)

```python
    # lane nf-randstreams (2026-12-01): the random-streams family's host group and GPU group (one binding each) start at
    # the survival rows; no RECORDED_UNIT_PEAK_GIB row until a build records its peak.
    ("host", "_mojolearn_native_x_randstreams_host", "cuda"): 14, ("host", "_mojolearn_native_x_randstreams_host", "hip"): 13,
    ("identical", "_mojolearn_native_randstreams", "cuda"): 13, ("identical", "_mojolearn_native_randstreams", "hip"): 13,
    ("fast", "_mojolearn_native_randstreams", "cuda"): 11, ("fast", "_mojolearn_native_randstreams", "hip"): 11,
```

## 8. tools/identity_break.py

`LANE_REVISIONS`:

```python
    "fn-randstreams-draws": "nf-randstreams-20261201-1",
    "fn-randstreams-qmc": "nf-randstreams-20261201-1",
```

`NON_SIZE_REVISIONS` (not a size: no @floor needed):

```python
    "fn-randstreams-draws": "2026-12-01 (lane nf-randstreams): new lane, the random-streams family's draws (RECORD OWED)",
    "fn-randstreams-qmc": "2026-12-01 (lane nf-randstreams): new lane, Sobol and Halton (RECORD OWED)",
```

## 9. tools/identity_lanes/coverage_sabotage.tsv (TAB separated: arm, patch, bindings, side, lanes, why)

```
coverage-randstreams-uniform	randstreams/sabotage/uniform_unit_open.patch	build_x_randstreams,build_x_randstreams_host	cpu+gpu	fn-randstreams-draws	randstreams/stream.mojo rs_uniform_word (the one uniform body) reads the open unit (w >> 8) + 1: every uniform and the scalar draw move on both columns. Not yet measured.
coverage-randstreams-gamma	randstreams/sabotage/gamma_attempt.patch	build_x_randstreams,build_x_randstreams_host	cpu+gpu	fn-randstreams-draws	randstreams/stream.mojo rs_gamma_at reads block i*256 + a + 1 for attempt a: both gamma parts move on both columns. Not yet measured.
coverage-randstreams-integers	randstreams/sabotage/integer_words.patch	build_x_randstreams,build_x_randstreams_host	cpu+gpu	fn-randstreams-draws	randstreams/stream.mojo rs_integer_words swaps the two words of the first try: both integer parts move. Not yet measured.
coverage-randstreams-permutation	randstreams/sabotage/feistel_rounds.patch	build_x_randstreams,build_x_randstreams_host	cpu+gpu	fn-randstreams-draws	randstreams/stream.mojo rs_feistel runs three rounds: the permutation part moves. Not yet measured.
coverage-randstreams-sobol	randstreams/sabotage/sobol_gray.patch	build_x_randstreams,build_x_randstreams_host	cpu+gpu	fn-randstreams-qmc	randstreams/qmc.mojo sobol_word_at uses the natural order in place of the Gray code: both Sobol parts move (point 2 onward). Not yet measured.
coverage-randstreams-halton	randstreams/sabotage/halton_scramble.patch	build_x_randstreams,build_x_randstreams_host	cpu+gpu	fn-randstreams-qmc	randstreams/qmc.mojo halton_at drops the digit shift c: the scrambled Halton part moves. Not yet measured.
coverage-randstreams-gpu	randstreams/sabotage/fill_device_first.patch	build_x_randstreams	gpu	fn-randstreams-draws	randstreams/fill.mojo rs_fill_kernel reads draw i + 1: every float draw part moves on the device; the host column is untouched. Not yet measured.
coverage-randstreams-cpu	randstreams/sabotage/fill_host_first.patch	build_x_randstreams_host	cpu	fn-randstreams-draws	randstreams/fill.mojo rs_fill_host reads draw i + 1: every float draw part moves on the host column; the device is untouched. Not yet measured.
coverage-randstreams-qmc-gpu	randstreams/sabotage/qmc_device_first.patch	build_x_randstreams	gpu	fn-randstreams-qmc	randstreams/qmc.mojo qmc_kernel reads point i + 1: every QMC part moves on the device; the host column is untouched. Not yet measured.
```

## 10. tools/identity_lanes/coverage_endpoints_declared.tsv

```
mojolearn.RandomStream.call	fn-randstreams-draws	called by the lane (nf-randstreams, 2026-12-01)
mojolearn.RandomStream.random	fn-randstreams-draws	called by the lane (nf-randstreams, 2026-12-01)
mojolearn.RandomStream.uniform	fn-randstreams-draws	called by the lane (nf-randstreams, 2026-12-01)
mojolearn.RandomStream.normal	fn-randstreams-draws	called by the lane (nf-randstreams, 2026-12-01)
mojolearn.RandomStream.standard_normal	fn-randstreams-draws	called by the lane (nf-randstreams, 2026-12-01)
mojolearn.RandomStream.exponential	fn-randstreams-draws	called by the lane (nf-randstreams, 2026-12-01)
mojolearn.RandomStream.gamma	fn-randstreams-draws	called by the lane (nf-randstreams, 2026-12-01)
mojolearn.RandomStream.integers	fn-randstreams-draws	called by the lane (nf-randstreams, 2026-12-01)
mojolearn.RandomStream.permutation	fn-randstreams-draws	called by the lane (nf-randstreams, 2026-12-01)
mojolearn.RandomStream.state_dict	fn-randstreams-draws	called by the lane (nf-randstreams, 2026-12-01)
mojolearn.RandomStream.load_state_dict	fn-randstreams-draws	called by the lane (nf-randstreams, 2026-12-01)
mojolearn.Sobol.call	fn-randstreams-qmc	called by the lane (nf-randstreams, 2026-12-01)
mojolearn.Sobol.random	fn-randstreams-qmc	called by the lane (nf-randstreams, 2026-12-01)
mojolearn.Sobol.random_base2	fn-randstreams-qmc	called by the lane (nf-randstreams, 2026-12-01)
mojolearn.Sobol.fast_forward	fn-randstreams-qmc	called by the lane (nf-randstreams, 2026-12-01)
mojolearn.Halton.call	fn-randstreams-qmc	called by the lane (nf-randstreams, 2026-12-01)
mojolearn.Halton.random	fn-randstreams-qmc	called by the lane (nf-randstreams, 2026-12-01)
```

`standard_exponential`, `standard_gamma` and `reset` are one-line aliases of methods the lane calls (the same op word
with fixed parameters); declare them the way the file declares aliases, or add one call each to the lane.

## 11. SUPPORT_MATRIX.md (beside the x_survival row)

```
| x_randstreams | `_mojolearn_x_randstreams_host.so` | `_mojolearn_x_randstreams` | fn-randstreams-draws, fn-randstreams-qmc | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |
```

## 12. README.md (the family table)

```
| random streams | counter-based Philox streams (uniform, normal, exponential, gamma, integers, permutations) with NumPy's method names, Sobol and Halton sequences with scrambling, the same bits on every device |
```

## 13. docs-site

Add `RandomStream`, `Sobol`, `Halton` to the API index under a "Random streams" section (module `mojolearn.randstreams`,
docstrings as written). Nothing goes to `docs-site/api_exclude.txt` unless the first compile or smoke fails.

## 14. Native checks

Run on the host column: `pixi run mojo run -D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_COLUMN_CPU=1 -I .
randstreams/checks/randstreams_main.mojo`. To put it in the native-check runner, a two-line wrapper
`checks/native_tests/randstreams_checks.mojo` (`# native-check: cpu`, `test_randstreams` calling `run_checks`,
`main` running `TestSuite.discover_tests`) is all that is needed; the lane did not create it (shared directory).

## Depends on nf-*

Nothing. Lanes nf-particle-hmm, nf-montecarlo, nf-mcmc and nf-pde depend on this lane (randstreams/INTERFACE.md).


## Coverage round (2026-12-01)

Lane cov-nf-a (code only, nothing run). The draws had arms on the uniform, gamma, integer, permutation, Sobol and Halton bodies but none on the normal and exponential transforms; two arms are added. The lane `fn-randstreams-qmc` gains a part `halton_forward` (Halton.fast_forward, the one public method no lane reached). Digest: RandomStream, Sobol and Halton are generators, not fitted models: no `digest_` (their draws are arrays a user compares directly; the shared public digest call of lane cov-audit-all covers them).

### tools/identity_lanes/coverage_sabotage.tsv

Append after the family's block (TAB separated: arm, patch, bindings, side, lanes, why). Until these rows are in, the
new patches read `SABPATCH ORPHAN` in `tools/sabotage_patches_apply_check.py`; every patch applies to
`lane/cov-nf-a` with `git apply --check`. Release only (built and run with the release's sabotage arms).

```
coverage-randstreams-normal	randstreams/sabotage/normal_loc_sign.patch	build_x_randstreams,build_x_randstreams_host	cpu+gpu	fn-randstreams-draws	randstreams/stream.mojo rs_normal_value (every normal draw, both columns) adds the location negated: the normal part moves (lane cov-nf-a, 2026-12-01). Not yet measured.
coverage-randstreams-exponential	randstreams/sabotage/exponential_unit.patch	build_x_randstreams,build_x_randstreams_host	cpu+gpu	fn-randstreams-draws	randstreams/stream.mojo rs_exponential_word (every exponential draw, both columns) takes the log of the closed unit [0, 1): the exponential and standard parts move (lane cov-nf-a, 2026-12-01). Not yet measured.
```

### tools/identity_break.py

Nothing: the family's lanes have never been recorded (RECORD OWED), so the parts this lane added need no
`LANE_REVISIONS` entry. Bits change for those lanes' digests (new parts); the kernels' bits do not change.
