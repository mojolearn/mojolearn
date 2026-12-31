# Signal processing

The `mojolearn.signal` module filters signals, estimates spectra, computes wavelet transforms and finds
change points. Function names and arguments follow `scipy.signal`, PyWavelets, MNE and `ruptures`, so code
written for them needs a new import and little else.

| Task | Functions |
|---|---|
| Design an IIR filter | `butter`, `cheby1`, `cheby2`, `ellip`, `bessel`, `iirfilter`, `iirdesign` |
| Choose its order | `buttord`, `cheb1ord`, `cheb2ord`, `ellipord` |
| Start from an analog prototype | `buttap`, `cheb1ap`, `cheb2ap`, `ellipap`, `besselap`, `bilinear`, `lp2lp`, `lp2hp`, `lp2bp`, `lp2bs`, and `bilinear_zpk`, `lp2lp_zpk`, `lp2hp_zpk`, `lp2bp_zpk`, `lp2bs_zpk` |
| Design an FIR filter | `firwin`, `firwin2`, `firls`, `remez`, `kaiserord`, `kaiser_beta`, `kaiser_atten`, `get_window`, `minimum_phase` |
| Convert a filter's form | `zpk2tf`, `zpk2sos`, `sos2tf`, `tf2zpk`, `tf2sos`, `sos2zpk`, `tf2ss`, `ss2tf`, `zpk2ss`, `ss2zpk`, `normalize` |
| Partial fractions | `residue`, `residuez`, `invres`, `invresz`, `unique_roots` |
| Apply a filter | `lfilter`, `sosfilt`, `filtfilt`, `sosfiltfilt`, `lfilter_zi`, `lfiltic`, `sosfilt_zi` |
| Look at a filter's response | `freqz`, `freqz_sos`, `freqz_zpk`, `freqs`, `freqs_zpk`, `group_delay` |
| Convolve, correlate, detrend | `convolve`, `correlate`, `fftconvolve`, `oaconvolve`, `deconvolve`, `convolve2d`, `correlate2d`, `sepfir2d`, `correlation_lags`, `detrend` |
| Smooth | `savgol_filter`, `savgol_coeffs`, `medfilt`, `medfilt2d`, `order_filter`, `wiener` |
| Find peaks | `find_peaks`, `peak_prominences`, `peak_widths`, `argrelextrema`, `argrelmin`, `argrelmax` |
| Envelope and phase | `hilbert`, `hilbert2`, `envelope` |
| Make a waveform or a sequence | `chirp`, `gausspulse`, `sawtooth`, `square`, `sweep_poly`, `unit_impulse`, `max_len_seq` |
| Change the sampling rate | `resample_poly`, `upfirdn`, `resample`, `decimate` |
| Spectra | `periodogram`, `welch`, `csd`, `coherence`, `spectrogram`, `stft`, `istft`, `lombscargle`, `check_COLA`, `check_NOLA` |
| Part of a spectrum | `czt`, `zoom_fft` |
| Windows | `mojolearn.signal.windows`, with SciPy's names (`hann`, `kaiser`, `taylor`, `chebwin`, ...) |
| Linear systems | `lsim`, `impulse`, `step`, `freqresp`, `bode`, `dlsim`, `dimpulse`, `dstep`, `cont2discrete` |
| Multitaper spectra | `windows.dpss` (in `mojolearn.signal.windows`, as SciPy), `psd_array_multitaper`, `csd_array_multitaper`, `coherence_multitaper`, `tfr_array_multitaper`, `multitaper_ftest` |
| Wavelets | `dwt`, `idwt`, `wavedec`, `waverec`, `cwt`, `WaveletPacket` |
| Change points | `cusum`, `online_changepoint_detection`, `Pelt` |

## Filter a signal

`lfilter(b, a, x)` applies the filter with numerator `b` and denominator `a` along the last axis. The
filter `1 / (1 - 0.5 z^-1)` halves an impulse at every step:

```python
import numpy as np
from mojolearn import signal

x = np.array([1, 0, 0, 0, 0, 0], dtype=np.float32)
y = signal.lfilter(np.array([1.0]), np.array([1.0, -0.5]), x)
print(y)   # [1.      0.5     0.25    0.125   0.0625  0.03125]
```

Pass `zi=` to start from a filter state; the call then returns the output and the final state, which
continues the filter on the next block. For a steep filter, design second-order sections
(`butter(..., output="sos")`) and apply them with `sosfilt`, or with `sosfiltfilt` for zero phase.

## Convolve, correlate and detrend

`convolve` and `correlate` take arrays of any rank, with SciPy's modes (`'full'`, `'same'`, `'valid'`) and
methods (`'direct'`, `'fft'`, and `'auto'`, which chooses by SciPy's rule for float arrays). Two integer or bool
arrays are summed exactly and come back in NumPy's result type, as SciPy's do: int64, int32, or bool for two bool
arrays. `detrend` removes the mean or the least-squares line, piece by piece between breakpoints. Each output is
summed in one fixed order, so the CPU and every GPU give the same bits; float answers are float32.

```python
import numpy as np
from mojolearn import signal

a = np.array([1.0, 2.0, 3.0])
v = np.array([0.0, 1.0, 0.5])
print(signal.convolve(a, v))                                 # [0.  1.  2.5 4.  1.5]
print(signal.correlate(a, v, "same"))                        # [2.  3.5 3. ]
print(signal.detrend(np.array([0.0, 1.0, 0.0, 1.0])))       # [-0.2  0.6 -0.6  0.2]
```

`zpk2tf`, `zpk2sos` and `sos2tf` convert between zeros and poles, transfer functions and second-order sections,
in float64, with the pairing `butter(..., output="sos")` uses.

## Peaks and linear systems

`find_peaks` takes SciPy's conditions and gives the properties of the ones used. A linear system is given by its
values, `(num, den)`, `(zeros, poles, gain)` or `(A, B, C, D)`, and a discrete one ends with its step `dt`.

```python
x = np.array([0.0, 1.0, 0.0, 3.0, 1.0, 2.0, 0.0])
peaks, properties = signal.find_peaks(x, width=1)
print(peaks, properties["prominences"])     # [1 3] [1. 3.]

t, y = signal.step(([1.0], [1.0, 1.0]), T=[0.0, 1.0])
print(y)                                    # [0.         0.63212056]
```

## Spectra

`welch` and `csd` average the segments' periodograms with `average='mean'` or, as SciPy, `average='median'`: for
each frequency the median over the segments (of the real and imaginary parts separately for `csd`), divided by
SciPy's median bias, which resists a few loud segments. `csd` takes `x` and `y` of different shapes as SciPy does:
the axes other than `axis` broadcast, and the shorter signal is zero-padded along `axis`.

```python
import numpy as np
from mojolearn import signal

x = np.array([0.0, 1.0, 3.0, 1.0, 2.0, 2.0])
f, p = signal.welch(x, window="boxcar", nperseg=2, noverlap=0, detrend=False, scaling="spectrum",
                    average="median")
print(p)                                                     # [4.8 0.3]
f, pxy = signal.csd(np.ones((3, 8)), np.ones(8), nperseg=4)  # y meets each of x's three rows
print(pxy.shape)                                             # (3, 3)
```

## Integrate sampled data

The `mojolearn.integrate` module has SciPy's `trapezoid`, `cumulative_trapezoid`, `simpson` and `cumulative_simpson` for
samples along any axis, with sample points `x` or a spacing `dx`, and `romb` for `2^k + 1` equally spaced ones. They answer in float64, and every sum is a compensated sum in
one fixed order, the same on the CPU and every GPU (`metrics.auc` runs the same trapezoid).

```python
import numpy as np
from mojolearn import integrate

y = np.array([1.0, 2.0, 3.0])
print(integrate.trapezoid(y, x=np.array([4.0, 6.0, 8.0])))          # 8.0
print(integrate.cumulative_trapezoid(y, initial=0))                 # [0.  1.5 4. ]
print(integrate.simpson(np.arange(10.0), x=np.arange(10.0)))        # 40.5
```

The module's `solve_ivp` integrates a system of differential equations, and `quad` and its relatives a function: see
[Optimization](optimize.md).

## Heartbeats

The `mojolearn.ecg` module works on electrocardiograms: `pan_tompkins_detect` finds the R peaks,
`correct_peaks` refines them, `calc_rr` and `calc_mean_hr` give the intervals and the heart rate, and
`hrv_time_domain` the time-domain measures of heart-rate variability.
