# Signal processing

The `mojolearn.signal` module filters signals, estimates spectra, computes wavelet transforms and finds
change points. Function names and arguments follow `scipy.signal`, PyWavelets, MNE and `ruptures`, so code
written for them needs a new import and little else.

| Task | Functions |
|---|---|
| Design a filter | `butter`, `cheby1`, `cheby2`, `firwin`, `get_window` |
| Apply a filter | `lfilter`, `sosfilt`, `filtfilt`, `sosfiltfilt`, `lfilter_zi`, `sosfilt_zi` |
| Change the sampling rate | `resample_poly`, `upfirdn` |
| Spectra | `periodogram`, `welch`, `csd`, `spectrogram`, `stft`, `istft`, `lombscargle` |
| Multitaper spectra | `dpss`, `psd_array_multitaper`, `csd_array_multitaper`, `coherence_multitaper`, `tfr_array_multitaper`, `multitaper_ftest` |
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

## Heartbeats

The `mojolearn.ecg` module works on electrocardiograms: `pan_tompkins_detect` finds the R peaks,
`correct_peaks` refines them, `calc_rr` and `calc_mean_hr` give the intervals and the heart rate, and
`hrv_time_domain` the time-domain measures of heart-rate variability.
