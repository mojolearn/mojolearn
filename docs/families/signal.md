# The signal family (`mojolearn.signal`)

Lane nf-signal, 2026-12-01 (post-release, code only; plan group 1, "signal processing beyond the FFT"). Names,
parameters, defaults and refusal words are scipy.signal's. No SciPy in the code.

## Methods

| Public name | What it computes | Where it runs |
|---|---|---|
| `lfilter(b, a, x, axis=-1, zi=None)` | IIR / FIR filter, direct form II transposed; `(y, zf)` with `zi` | GPU and CPU. `a` of one coefficient: one thread per output sample. Longer `a`: one thread per line (the recursion is sequential by nature), every line at once |
| `sosfilt(sos, x, axis=-1, zi=None)` | cascaded second-order sections | GPU and CPU, one thread per line |
| `filtfilt(b, a, x, axis=-1, padtype='odd', padlen=None, method='pad', irlen=None)` | zero-phase forward-backward filter, scipy's padding and `lfilter_zi` start | GPU and CPU, one thread per line |
| `sosfiltfilt(sos, x, axis=-1, padtype='odd', padlen=None)` | the same with sections | GPU and CPU, one thread per line |
| `upfirdn(h, x, up=1, down=1, axis=-1, mode='constant', cval=0)` | upsample, FIR, downsample | GPU and CPU, one thread per output sample |
| `resample_poly(x, up, down, axis=0, window=('kaiser', 5.0), padtype='constant', cval=None)` | polyphase resampling | GPU and CPU, one thread per output sample |
| `get_window(window, Nx, fftbins=True)` | 20 window families | host design (float64) |
| `firwin(numtaps, cutoff, *, width, window, pass_zero, scale, fs)` | FIR design by the window method | host design (float64) |
| `butter`, `cheby1`, `cheby2` `(N, [rp / rs,] Wn, btype, analog, output, fs)` | IIR design: prototype, frequency transform, bilinear transform; `ba`, `zpk`, `sos` | host design (float64) |
| `lfilter_zi(b, a)`, `sosfilt_zi(sos)` | steady-state initial conditions | host design (float64) |
| `welch(x, fs, window='hann_periodic', nperseg, noverlap, nfft, detrend='constant', return_onesided, scaling, axis, average='mean')` | Welch power spectral density | GPU and CPU: one thread per segment (trend), per segment word, the FFT family's real pass over every segment at once, one thread per output word (average) |
| `periodogram(x, fs, window='boxcar', nfft, detrend, return_onesided, scaling, axis)` | periodogram (one Welch segment) | as welch |
| `stft`, `spectrogram`, `csd` (scipy's parameters) | short-time transform (boundary, padding), per-segment PSD, cross spectral density | as welch; output one thread per word |
| `istft(Zxx, fs, window, nperseg, noverlap, nfft, input_onesided=True, boundary, time_axis=-1, freq_axis=-2, scaling)` | inverse STFT: inverse real pass (the complex pass for `input_onesided=False`, a complex64 signal), window, overlap-add / summed squared window; SciPy's NOLA warning | GPU and CPU: the FFT family's pass, one thread per output word (per word and part for a two-sided input) |
| `filtfilt(b, a, x, axis, padtype, padlen, method='pad', irlen)` | zero-phase filtering: `'pad'` (lfilter_zi's states on the extended signal) or `'gust'` (Gustafsson's initial conditions, lane w671) | GPU and CPU: one thread per line (the passes are sequential by nature); 'gust''s least-squares tables made once per call on the call's column (float64 words, the row products over chunks of rows; `src/signal/gust.mojo`): lstsq's minimum-norm operator pinv(M) with SciPy's default cutoff (Householder QR, Jacobi on R; audit w671a), so a rank-deficient M (a signal shorter than twice the order) is corrected as SciPy corrects it |
| `convolve`, `correlate(in1, in2, mode, method)` | N-d convolution; two integer / bool inputs summed exactly in int64, answered in NumPy's result type (lane w671); `method='fft'` and large inputs by an exact integer transform, O(L log L) (`src/signal/ntt_body.mojo`) | GPU and CPU, one thread per output word (the transform: one per 16-word group of a pass) |
| `windows.dpss(M, NW, Kmax, sym, norm, return_ratios)` (module `signal.windows`, SciPy's) | Slepian tapers | GPU and CPU (signal/dpss.mojo) |
| `dwt`, `idwt`, `wavedec`, `waverec` (pywt) | haar, db1..db38, sym2..sym20, coif1..coif17, the fifteen bior and rbio pairs (every filter derived: `src/signal/wavelets.mojo`); modes zero, constant, symmetric, reflect, periodic, antisymmetric, smooth, antireflect, periodization | GPU and CPU, one thread per output word; one program per level |
| `WaveletPacket(data, wavelet, mode, maxlevel, axis)` | the full packet tree, `[path]`, `get_level(order='natural' / 'freq')`, `reconstruct()` | as dwt / idwt, one program per node |
| `cwt(data, scales, wavelet, sampling_period, method='conv', axis, precision=12)` | morl, mexh | GPU and CPU, one thread per output word, one program per scale |
| `cusum(x, target, k, axis)` | Page's two-sided tabular CUSUM | GPU and CPU, one thread per line |
| `Pelt(model='l2', min_size, jump).fit(x).predict(pen)` (ruptures) | PELT with the L2 cost | GPU and CPU: one series per thread (the recursion is sequential by nature), float64 words (soft binary64 in kernels) |
| `online_changepoint_detection(data, lam, alpha, beta, kappa, mu)` | Bayesian online change points, Student-t model | GPU and CPU: one series per thread, float64 words |

Every function takes `device=`. Designs are tables of at most a few hundred float64 words, computed on the host by
pinned arithmetic (the same words on every host); filters read their float32 rounding.

Window names take SciPy 1.18's `'_periodic'` / `'_symmetric'` suffix (lane w671). Not built (refused in words,
naming the alternative): `upfirdn` / `resample_poly` extensions other than zeros; the windows `chebwin`, `taylor`,
`general_cosine`, `kaiser_bessel_derived`;
`output='sos'` with `analog=True`; filter order 0; a callable `detrend`. (`welch` / `csd` `average='median'` and `csd`
of x and y of different shapes are served since lane w678.) Left of the plan:
multitaper. Refused by name: the wavelet dmey (its filter is a table that no formula gives), cwt wavelets other than morl and mexh and
method='fft', istft along other axes than the last two, spectrogram modes other than 'psd', stft
detrending with a boundary, Pelt models other than 'l2' and custom costs.

## Gradients in a setting (lane w1228)

A setting given to a session's call as a tensor (`{"@value": i}`) that requires a gradient. The last two rows are `ndimage`'s,
which has no page of its own.

| function | settings that take a gradient | how |
|---|---|---|
| `whittaker_henderson` | `lamb` (beside the signal and the weights) | the answer x solves (W + lamb D'D) x = W y, so one solve with the same symmetric matrix, v = (W + lamb D'D)^-1 g, gives W v in y, v (y - x) in the weights and -(D v)'(D x) in lamb. Both solves are bands in float64 along the signal, of any length: without weights the function itself; with weights, which may be 0, `linalg.solve_banded` of v beside lamb D v (`_weighted_solve`). The penalty `'reml'` chooses is refused, as is lamb = 0 beside a weight of 0 |
| `freqs`, `freqs_zpk` | `worN` where it lists the frequencies (a 1-D tensor, of one element too), the gain `k` (a tensor of no axis) | the response written again and differentiated (`src/signal/rules_systems.mojo` `_response`) |
| `ndimage.gaussian_filter`, `gaussian_filter1d`, `gaussian_laplace`, `gaussian_gradient_magnitude` | `sigma`, one number or one a filtered axis | at the radius the call has: d y / d sigma = sigma (the pass two orders up, less c times the pass), c the sum of the weights of order 2 (`src/image/rules_ndimage.mojo` `_gaussian`) |
| `ndimage.fourier_gaussian` | `sigma`, one number or one an axis | y = x h: d y / d sigma_a = -4 pi^2 sigma_a f_a^2 y, f_a the frequency over the axis' length (`_fourier_width`) |

Where an axis has sigma 0, `gaussian_filter` leaves it as it is, as SciPy does. At an order above 0 that is a jump, so a gradient
in sigma is refused there; the gradient in the input is served.

The radius of a Gaussian is a whole number, `int(truncate * sigma + 0.5)`: where sigma passes a value at which it changes, the
answer jumps, and the gradient does not say so. A `radius` given stays.

## Pinned decisions (hazard rows)

| Decision | Rule |
|---|---|
| Every product feeding a sum | the pinned product (`identical_mul` / `identical_mul64`), no fused multiply-add on any vendor or host |
| Denormals | every float32 sum and product flushed (`ftz`) |
| DF2T order | `y = (b0 x) + z0`; `z_k = ((b_{k+1} x) + z_{k+1}) - (a_{k+1} y)`, k ascending; `z_{L-1} = (b_L x) - (a_L y)` |
| FIR order | the nested sum the DF2T recurrence forms with `a = [1]`, innermost term first (so chunked filtering with `zf -> zi` equals the whole, bit for bit) |
| upfirdn order | taps ascending, accumulator from +0 |
| sin, cos, tan of a design | `sinpi64` / `cospi64` (exact reduction, Taylor through x^18, pinned Horner); rational angles by the FFT family's twiddle rule; exp / log / pow the tree's portable float64 seams |
| zpk2sos pole choice | argmin `|1 - |p||`, tie -> lowest index |
| zpk2sos zero pairing | smallest `|z - p1|` among the admissible zeros, tie -> lowest index (a stable order) |
| _cplxreal | real when `|im| <= 100 eps |z|`; stable sort by (real, |imag|) |
| lfilter_zi | closed form `zi_0 = sum(B) / sum(a)`, `zi_{i+1} = (a_{i+1} zi_0 + zi_i) - B_i`: no pivot decision; `sum(a) == 0` refused |
| Kaiser I0 series | stops after the first term `<= sum * 2^-54` (ties stop), at most 1000 terms |
| Welch segment trend | mean = (sum ascending) / nperseg; linear slope = (sum (i - c) x_i ascending) / (nperseg (nperseg^2 - 1) / 12, host float64 rounded once) |
| Daubechies filters | derived (Q's roots by Durand-Kerner, fixed starts, a fixed number of sweeps: no decision); the root inside the unit circle |
| PELT argmin | admissible order, strictly smaller replaces: tie -> the earliest candidate; prune when total > best + pen |
| BOCPD MAP run length | argmax, tie -> the shortest run length |
| CUSUM | max(0, v): v when v > 0, else +0 |
| cwt central frequency | argmax of |DFT(psi)| over bins 1 .. n / 2 (float64 radix-2 FFT), tie -> the lowest bin |
| Welch average | `|X_k|^2` summed over the segments ascending, / nseg, then x scale (2 scale for the doubled one-sided words); the transform is the FFT family's pinned pass |
| Welch / csd median (lane w678) | per bin, its nseg values (csd: the real and the imaginary parts apart) written in place over its own words of the segment spectra (stride 2 keep; audit w678a: one copy; only csd of broadcast shapes takes a workspace of 2 nseg words an output bin), a partial heap sort down to the middle rank (one fixed order of compares), the middle word or (a + b) x 0.5; NaN if one is NaN; / the float32 rounding of SciPy's bias (float64, terms ascending, made once on the host), then x scale |
| csd of different shapes (lane w678) | each input's segments from its own lines, zeros past its end (the trend sums them in the same order); output line -> x line, y line by the broadcast strides (`csd_src_line`) |

## Comparison to run later (not run)

Reference: scipy.signal (pin the version, e.g. 1.14), float64 inputs cast from the same float32 fixtures.

- Filters: `lfilter`, `sosfilt`, `filtfilt`, `sosfiltfilt` with the same `b, a` / `sos` (from scipy's own design,
  passed to both), `axis`, `zi`, `padtype`, `padlen`; quality = max |difference| / max |scipy output|; expected at
  float32 rounding (the IIR `ba` form of high order is ill-conditioned in float32 on both sides; compare `sos`).
- `upfirdn`, `resample_poly`: same `h` / `window`, `up`, `down`, `axis`; same metric.
- Designs: `firwin`, `butter` / `cheby1` / `cheby2` in `ba` and `sos`, `get_window`: element-wise difference
  (expected near float64 rounding; `sos` row order equal to scipy's pairing).
- `welch`, `periodogram`: same window, `nperseg`, `noverlap`, `nfft`, `detrend`, `scaling`; relative difference of
  the spectrum, expected at float32 rounding.
- Wavelets: PyWavelets (pin the version, e.g. 1.6): `pywt.dwt/idwt/wavedec/waverec/WaveletPacket/cwt` with the
  same wavelet, mode, level, scales; the filters (`pywt.Wavelet(name).dec_lo`) element-wise.
- Change points: ruptures (`Pelt(model="l2", min_size, jump).fit(x).predict(pen)`: the breakpoints equal) and
  bayesian_changepoint_detection (`online_changepoint_detection` with `constant_hazard(lam)`, `StudentT(alpha, beta,
  kappa, mu)`: R to float64 rounding, maxes equal).
- Cost: time `welch` (4096 lines x 16384, nperseg 1024), `sosfiltfilt` and `resample_poly` on (lines x samples) = (4096 x 16384) float32 against scipy on the
  same host (scipy is CPU only), and our CPU column against scipy with pinned threads.
