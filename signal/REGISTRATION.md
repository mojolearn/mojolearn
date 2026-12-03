# Registration of the signal family (lane nf-signal, 2026-12-01): edits the integrator makes to shared files

The lane edited no existing file. Everything below mirrors the `fft` family's entries line for line (`git grep -n
'_mojolearn_x_fft\|"fn-fft-\|_surface_fft\|_expansion_fft'` finds each place); insert each signal entry right after
the fft one. Family name `signal`, host family `x_signal`, bindings `_mojolearn_x_signal` (GPU) and
`_mojolearn_x_signal_host` (CPU).

## Files this lane created whose names a shared convention fixes

These are new files (no existing file changed), outside the brief's name list because a tool fixes their names:
`bindings/_mojolearn_x_signal.mojo`, `bindings/_mojolearn_x_signal_host.mojo` (bindings/build_host_family.sh reads
`bindings/_mojolearn_<family>_host.mojo`), `bindings/build_x_signal.sh`, `bindings/build_x_signal_host.sh`,
`build/entry/entry__mojolearn_x_signal.mojo`, `build/entry/entry__mojolearn_x_signal_host.mojo` (the text
`tools/merged_bindings.py entry, at build time` writes; regenerate to confirm), `python/mojolearn/_surface_signal.py`,
`python/mojolearn/_expansion_signal.py` (host_surface's `_surface_<lane>` / `_expansion_<lane>` convention). The door
is `bindings/signal_door.mojo`.

## The public module's file: `python/mojolearn/_signal_api.py`, exposed as `mojolearn.signal`

No `signal.py` sits in the package directory. A file of that name would shadow the standard library's `signal` for any
interpreter whose `sys.path[0]` is `python/mojolearn/` (a script or a REPL started there; in an installed wheel,
`site-packages/mojolearn/`), and `subprocess`, `asyncio` and others import `signal`. So the file is `_signal_api.py`,
and the package binds the public name lazily; the module sets `signal = <itself>` (the attribute the lazy lookup
reads) and aliases `sys.modules["mojolearn.signal"]` when it loads, so `from mojolearn import signal`,
`mojolearn.signal.lfilter` and, after the first touch, `import mojolearn.signal` all work.

## Moves

    git mv signal/checks/signal_check.mojo checks/native_tests/signal_check.mojo

(tools/ops/native_testsuite.sh finds a check by `checks/native_tests/<name>.mojo` and its second line
`# native-check: cpu gpu`; the suite it imports stays at signal/checks/signal_suite.mojo.)

## Build and group registries

- `bindings/development_groups.json`: in the GPU groups beside `"x_fft": ["_mojolearn_x_fft"]` add
  `"x_signal": ["_mojolearn_x_signal"]`; in the host groups beside `"x_fft": ["_mojolearn_x_fft_host"]` add
  `"x_signal": ["_mojolearn_x_signal_host"]`.
- `bindings/merged_groups.json`: in both GPU directory sets that hold `"_mojolearn_native_fft": ["_mojolearn_x_fft"]`
  add `"_mojolearn_native_signal": ["_mojolearn_x_signal"]`; in the host set beside `"_mojolearn_native_x_fft_host"`
  add `"_mojolearn_native_x_signal_host": ["_mojolearn_x_signal_host"]`; in the list after `"_mojolearn_x_fft"`
  (the darwin_metal1 list: bindings/build_x_signal.sh passes `--target-accelerator metal:1` on macOS) add
  `"_mojolearn_x_signal"`.
- `bindings/release_families.json`: family `"signal": ["_mojolearn_x_signal", "_mojolearn_x_signal_host"]`; python
  rules `["_signal_api.py", "signal"]`, `["_surface_signal.py", "signal"]`, `["_expansion_signal.py", "signal"]`; then
  `python3 tools/release_families.py derive --write` (the lanes are DECLARED in `bindings/lane_tests/signal.json`,
  which this lane created: each fn-signal-* lane tests `signal` only).
- Packaging and smoke lists, build peak rows, GitHub build rows, the Linux qualification list: wherever
  `_mojolearn_x_fft` / `build_x_fft` is listed, list `_mojolearn_x_signal` / `build_x_signal` (and the `_host` pair).

## Python registries

- `python/mojolearn/_host_routes.py`: `'_mojolearn_x_signal'` after `'_mojolearn_x_fft'` in both tuples;
  `'_mojolearn_x_signal': '_mojolearn_x_signal_host'` after the fft pair in both dicts.
- `python/mojolearn/host_surface.py`: `EXPANSION_LANES` gains `# lane nf-signal (2026-12-01): mojolearn.signal,
  _surface_signal.py` / `"signal"`.
- `python/mojolearn/__init__.py`: the lazy name `"signal": "._signal_api",` beside `"fft": None,` (comment: lane
  nf-signal, 2026-12-01, scipy.signal / pywt / ruptures names, loaded on first touch; the file is `_signal_api.py`
  so no `signal.py` shadows the standard library) and `"signal",` in the list beside `"fft",` (line ~515).
- `python/mojolearn/_families.py`: `"_signal_api",` beside `"fft",` (the module `load_all()` imports).
- `python/mojolearn/tests/test_tier_coexistence.py`: nothing (the signal bindings register no type of their own; the
  admitted buffer pin is the shared one).

## Verify registries

- Lanes (fragment `tools/identity_lanes/signal.py`, loaded after `functions.py` by id order): `fn-signal-lfilter`,
  `fn-signal-sos`, `fn-signal-filtfilt`, `fn-signal-resample`, `fn-signal-design`, `fn-signal-spectral`,
  `fn-signal-stft`, `fn-signal-wavelet`, `fn-signal-changepoint` (declared one-sided in the fragment:
  `_one_sided("fn-signal-changepoint", "gpu", ...)`, PELT and BOCPD are CPU-only). New lanes: no `LANE_REVISIONS`
  entry (as the fn-fft lanes); floors derived (`tools/fixture_floors.py --list`). RECORD OWED at the release.
- `tools/identity_lanes/coverage_endpoints_declared.tsv` (TAB separated):

      mojolearn.signal.lfilter.call	fn-signal-lfilter	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.sosfilt.call	fn-signal-sos	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.filtfilt.call	fn-signal-filtfilt	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.sosfiltfilt.call	fn-signal-filtfilt	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.upfirdn.call	fn-signal-resample	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.resample_poly.call	fn-signal-resample	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.get_window.call	fn-signal-design	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.firwin.call	fn-signal-design	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.butter.call	fn-signal-design	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.cheby1.call	fn-signal-design	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.cheby2.call	fn-signal-design	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.lfilter_zi.call	fn-signal-design	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.sosfilt_zi.call	fn-signal-design	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.welch.call	fn-signal-spectral	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.periodogram.call	fn-signal-spectral	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.stft.call	fn-signal-stft	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.istft.call	fn-signal-stft	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.spectrogram.call	fn-signal-stft	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.csd.call	fn-signal-stft	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.dwt.call	fn-signal-wavelet	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.idwt.call	fn-signal-wavelet	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.wavedec.call	fn-signal-wavelet	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.waverec.call	fn-signal-wavelet	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.WaveletPacket.__init__	fn-signal-wavelet	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.WaveletPacket.reconstruct	fn-signal-wavelet	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.cwt.call	fn-signal-wavelet	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.cusum.call	fn-signal-wavelet	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.Pelt.fit	fn-signal-changepoint	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.Pelt.predict	fn-signal-changepoint	called by the lane (nf-signal, 2026-12-01)
      mojolearn.signal.online_changepoint_detection.call	fn-signal-changepoint	called by the lane (nf-signal, 2026-12-01)

- `tools/identity_lanes/coverage_sabotage.tsv` (TAB separated: arm, patch, bindings, side, lanes, why):

      coverage-signal-df2t	signal/sabotage/df2t_feedback.patch	build_x_signal,build_x_signal_host	cpu+gpu	fn-signal-lfilter,fn-signal-sos,fn-signal-filtfilt	signal/sig_body.mojo df2t_step (lfilter's DF2T form, sosfilt, filtfilt on both columns) adds the feedback a_k y instead of subtracting it (lane nf-signal)
      coverage-signal-fir	signal/sabotage/fir_chain_sign.patch	build_x_signal,build_x_signal_host	cpu+gpu	fn-signal-lfilter	signal/sig_body.mojo fir_chain (lfilter's FIR form and its final states, both columns) subtracts the nested sum (lane nf-signal)
      coverage-signal-upfirdn	signal/sabotage/upfirdn_offset.patch	build_x_signal,build_x_signal_host	cpu+gpu	fn-signal-resample	signal/sig_body.mojo upfirdn_point (upfirdn and resample_poly, both columns) reads every output one input step late (lane nf-signal)
      coverage-signal-ext-odd	signal/sabotage/ext_odd.patch	build_x_signal,build_x_signal_host	cpu+gpu	fn-signal-filtfilt	signal/sig_body.mojo ext_value (filtfilt / sosfiltfilt odd extension, both columns) drops the 2 x0 of the reflection (lane nf-signal)
      coverage-signal-bilinear	signal/sabotage/bilinear_gain.patch	build_x_signal,build_x_signal_host	cpu+gpu	fn-signal-design	signal/design.mojo _bilinear (every digital butter / cheby1 / cheby2 design, both bindings' door) inverts the gain (lane nf-signal)
      coverage-signal-window	signal/sabotage/cos_sum_sign.patch	build_x_signal,build_x_signal_host	cpu+gpu	fn-signal-design	signal/windows.mojo _cos_sum (hann, hamming, blackman, nuttall, blackmanharris, flattop, general_hamming; both bindings' door) adds the odd terms (lane nf-signal)
      coverage-signal-fir-gpu	signal/sabotage/fir_taps_gpu.patch	build_x_signal	gpu	fn-signal-lfilter	signal/device/sig_device.mojo sig_run_device launches the FIR kernel with one tap fewer, the GPU binding only (lane nf-signal)
      coverage-signal-welch	signal/sabotage/welch_dc_double.patch	build_x_signal,build_x_signal_host	cpu+gpu	fn-signal-spectral	signal/sig_body.mojo welch_power_point (welch and periodogram, both columns) doubles the one-sided spectrum's 0 Hz word too (lane nf-signal)
      coverage-signal-stft	signal/sabotage/stft_conj.patch	build_x_signal,build_x_signal_host	cpu+gpu	fn-signal-stft	signal/sig_body.mojo stft_out_point conjugates every STFT word, both columns (lane nf-signal)
      coverage-signal-istft	signal/sabotage/istft_overlap.patch	build_x_signal,build_x_signal_host	cpu+gpu	fn-signal-stft	signal/sig_body.mojo istft_point drops the first overlapping segment, both columns (lane nf-signal)
      coverage-signal-dwt	signal/sabotage/dwt_symmetric.patch	build_x_signal,build_x_signal_host	cpu+gpu	fn-signal-wavelet	signal/sig_body.mojo dwt_ext reads the symmetric extension whole-sample, both columns (lane nf-signal)
      coverage-signal-idwt	signal/sabotage/idwt_offset.patch	build_x_signal,build_x_signal_host	cpu+gpu	fn-signal-wavelet	signal/sig_body.mojo idwt_point reconstructs one sample late, both columns (lane nf-signal)
      coverage-signal-cwt	signal/sabotage/cwt_sign.patch	build_x_signal,build_x_signal_host	cpu+gpu	fn-signal-wavelet	signal/sig_body.mojo cwt_point reverses the difference, both columns (lane nf-signal)
      coverage-signal-cusum	signal/sabotage/cusum_slack.patch	build_x_signal,build_x_signal_host	cpu+gpu	fn-signal-wavelet	signal/sig_body.mojo cusum_line adds the upper sum's slack, both columns (lane nf-signal)
      coverage-signal-daubechies	signal/sabotage/daubechies_phase.patch	build_x_signal,build_x_signal_host	cpu+gpu	fn-signal-wavelet	signal/wavelets.mojo daubechies_rec_lo picks the maximum-phase roots, both bindings' door (lane nf-signal)
      coverage-signal-bocpd	signal/sabotage/bocpd_hazard.patch	build_x_signal_host	cpu	fn-signal-changepoint	signal/changepoint.mojo bocpd_run doubles the hazard, the host column (lane nf-signal)
      coverage-signal-iir-cpu	signal/sabotage/iir_lines_cpu.patch	build_x_signal_host	cpu	fn-signal-lfilter	signal/host/sig_host.mojo line_task runs lfilter's DF2T form without its initial states, the host binding only (lane nf-signal)

  Each patch applies to the lane head (`git apply --check`, static).
- The host gate's arm is the family manifest's `sabotage_define` `MOJOLEARN_HOST_SABOTAGE`
  (signal/host/sig_host.mojo `X_SIGNAL_HOST_SABOTAGE`: the first output word negated).

## Docs and tables

- `SUPPORT_MATRIX.md`, after the x_fft row:
  `| x_signal | `_mojolearn_x_signal_host.so` | `_mojolearn_x_signal` | fn-signal-lfilter, fn-signal-sos, fn-signal-filtfilt, fn-signal-resample, fn-signal-design, fn-signal-spectral, fn-signal-stft, fn-signal-wavelet, fn-signal-changepoint | no | tools/identity_break.py (cpu-identity-gate.yml) | yes |`
- docs-site: a page for `mojolearn.signal` from the module's docstrings (the 28 names of `signal.__all__`); nothing
  to add to `docs-site/api_exclude.txt` (no name is unfinished).
- README family table: `| Signal processing | mojolearn.signal | lfilter, sosfilt, filtfilt, sosfiltfilt, upfirdn,
  resample_poly, firwin, butter, cheby1, cheby2, get_window, welch, periodogram, stft, istft, spectrogram, csd |
  scipy.signal |`; `| Wavelets | mojolearn.signal | dwt, idwt, wavedec, waverec, WaveletPacket, cwt | PyWavelets |`;
  `| Change points | mojolearn.signal | cusum, Pelt, online_changepoint_detection | ruptures, bayesian_changepoint_detection |`.

## Depends on other nf lanes

None. Reuses the FFT family (imported, not copied): the twiddle rule (`x_fft/fft_plan.mojo fft_cos_sin64`) for
window and design angles, and the real FFT pass (`x_fft/host/fft_host.mojo fft_host_pass`,
`x_fft/device/fft_device.mojo fft_device_pass`) for welch / periodogram. So a change to x_fft/ changes the signal
family's binaries too: `tools/release_reuse.py` sees it through the source closure; nothing to declare.

## The FFT modules compiled into a second binary (AGENTS.md Care: its state, and why two copies are safe)

`_mojolearn_x_signal(_host)` compiles x_fft/host/fft_host.mojo and x_fft/device/fft_device.mojo. Their state:
the host table store (`SharedSlot` "MojolearnXFftHostTables..."), the device table store ("MojolearnXFftDeviceTables
IdenticalV1" / "...FastV1"), the spherical lease store and the FFT context slot. A `SharedSlot` is one value per
process per NAME with a layout word checked on every access, so both binaries use ONE store of the same struct
(a binary of another source stops the process with "mixed binary versions" instead of reading it). Its entries are
pure functions of (kind, length, direction): whichever binary made one, the words are the same. Device entries are
keyed by `ctx_cache_key` (the context's handle, not the device id), and the signal binding passes its OWN context
(slot "MojolearnXSignalContext..."), so an FFT-binding entry is a miss for it and is replaced, never used on
another context's stream. The spherical store and the FFT context slot are never touched by the signal calls.

## What to build and run (the orchestrator; the lane ran nothing)

1. Laptop `-O0` check: `bindings/build_x_signal_host.sh` and the GPU binding's host side, plus the native check
   `checks/native_tests/signal_check.mojo` (after the move) on the CPU column.
2. GitHub build: `build_x_signal` (sm_80, sm_89, gfx942, metal:1 on the laptop) and `build_x_signal_host`.
3. Tests: `pytest python/mojolearn/tests/test_signal_filters.py`; native check `signal_check` on both columns
   (the GPU column compares every filter's device words with the host column's).
4. GPU smoke: the nine fn-signal-* lanes once on the GPU (fn-signal-changepoint: n/a by declaration).
5. Release only: record the nine lanes; the seventeen sabotage arms.


## Coverage round (2026-12-01)

Lane cov-nf-a (code only, nothing run). Eight arms on bodies that had none (the Welch trend and windowing kernels, csd, PELT's cost, firwin, lfilter_zi / sosfilt_zi, zpk2sos's pole order, the Kaiser window). Digest: WaveletPacket and a fitted Pelt gain `digest_` (python/mojolearn/_digest_rows_signal.py). The wavelet lane reads `wp[path]` and both digests are parts of their lanes (read before and after the answer calls).

### tools/identity_lanes/coverage_sabotage.tsv

Append after the family's block (TAB separated: arm, patch, bindings, side, lanes, why). Until these rows are in, the
new patches read `SABPATCH ORPHAN` in `tools/sabotage_patches_apply_check.py`; every patch applies to
`lane/cov-nf-a` with `git apply --check`. Release only (built and run with the release's sabotage arms).

```
coverage-signal-welch-trend	signal/sabotage/welch_mean_count.patch	build_x_signal,build_x_signal_host	cpu+gpu	fn-signal-spectral,fn-signal-stft	signal/sig_body.mojo welch_stat_point (sig_wstat_kernel and the host column: the constant detrend of welch, periodogram, spectrogram and csd) divides by nperseg + 1 (lane cov-nf-a, 2026-12-01). Not yet measured.
coverage-signal-welch-segment	signal/sabotage/welch_segment_window.patch	build_x_signal,build_x_signal_host	cpu+gpu	fn-signal-spectral,fn-signal-stft	signal/sig_body.mojo welch_seg_point (sig_wseg_kernel and the host column: every windowed segment word) leaves the word unwindowed (lane cov-nf-a, 2026-12-01). Not yet measured.
coverage-signal-csd	signal/sabotage/csd_conjugate.patch	build_x_signal,build_x_signal_host	cpu+gpu	fn-signal-stft	signal/sig_body.mojo csd_point (sig_csd_kernel and the host column) does not conjugate X: the csd parts move (lane cov-nf-a, 2026-12-01). Not yet measured.
coverage-signal-pelt	signal/sabotage/pelt_cost_uncentred.patch	build_x_signal_host	cpu	fn-signal-changepoint	signal/changepoint.mojo _l2_cost (PELT, CPU only) is not centred, so every partition costs the same and the one-segment answer wins: the pelt parts move (lane cov-nf-a, 2026-12-01). Not yet measured.
coverage-signal-firwin	signal/sabotage/firwin_left_band.patch	build_x_signal,build_x_signal_host	cpu+gpu	fn-signal-design	signal/design.mojo firwin_design (both bindings' door) adds each band's left edge: the bandpass and highpass firwin parts move (lane cov-nf-a, 2026-12-01). Not yet measured.
coverage-signal-zi	signal/sabotage/lfilter_zi_sign.patch	build_x_signal,build_x_signal_host	cpu+gpu	fn-signal-design	signal/design.mojo lfilter_zi_design (lfilter_zi, sosfilt_zi and the filtfilt start; both bindings' door) adds B_i: the lfilter_zi and sosfilt_zi parts move (lane cov-nf-a, 2026-12-01). Not yet measured.
coverage-signal-zpk2sos	signal/sabotage/zpk2sos_worst_pole.patch	build_x_signal,build_x_signal_host	cpu+gpu	fn-signal-design	signal/design.mojo _idx_worst (zpk2sos's section order; both bindings' door) starts from the pole farthest from the unit circle: the sos parts move (lane cov-nf-a, 2026-12-01). Not yet measured.
coverage-signal-kaiser	signal/sabotage/kaiser_norm.patch	build_x_signal,build_x_signal_host	cpu+gpu	fn-signal-design	signal/windows.mojo _point (the Kaiser window; both bindings' door) is not normalized by I0(beta): the kaiser window part moves (lane cov-nf-a, 2026-12-01). Not yet measured.
```

### tools/identity_break.py

Nothing: the family's lanes have never been recorded (RECORD OWED), so the parts this lane added need no
`LANE_REVISIONS` entry. Bits change for those lanes' digests (new parts); the kernels' bits do not change.

### docs/api/DIGEST_FIELDS.md

Regenerate (`python tools/gen_digest_fields.py`): the family's digest rows module is new or changed. The module
matches the `_digest_rows_*.py` rule of bindings/release_families.json (shared): no family-map edit.


### GPU-gap round (2026-12-01): PELT and BOCPD on the GPU

`signal/changepoint.mojo` is now `pelt_body` / `bocpd_body` over float64 words (`core/d64_words.mojo`, cherry-picked
from lane cov-nf-c's commit 30f101c2d5 as 34e79e8f37, so the merge sees one copy; `core/d64_math.mojo` new, lgamma
and the trigonometric / Bessel / power functions); `sig_pelt_kernel` / `sig_bocpd_kernel` run one series per thread;
`SigProgram.host_only` and the door's `_route_cpu` are removed; the lane's `_one_sided` declaration is removed (both
sides recorded). Host bits unchanged (the same IEEE operations in the same order). CHANGE these two existing rows'
bindings and side to `build_x_signal,build_x_signal_host` / `cpu+gpu`: `coverage-signal-pelt`, `coverage-signal-bocpd`
(their patches were re-cut onto the new bodies). Append:

```
coverage-signal-pelt-gpu	signal/sabotage/pelt_device_pen.patch	build_x_signal	gpu	fn-signal-changepoint	signal/device/sig_device.mojo _changepoint_device launches sig_pelt_kernel with min_size as jump; the host column is untouched (lane cov-nf-a, GPU-gap round). Not yet measured.
coverage-signal-bocpd-gpu	signal/sabotage/bocpd_device_kappa.patch	build_x_signal	gpu	fn-signal-changepoint	signal/device/sig_device.mojo _changepoint_device launches sig_bocpd_kernel with beta as kappa; the host column is untouched (lane cov-nf-a). Not yet measured.
coverage-signal-lgamma	signal/sabotage/d64_lgamma_shift.patch	build_x_signal,build_x_signal_host	cpu+gpu	fn-signal-changepoint	core/d64_math.mojo dlgamma (BOCPD's D_r, both columns) starts Stirling's series at x >= 2: the bocpd part moves (lane cov-nf-a). Not yet measured.
```
