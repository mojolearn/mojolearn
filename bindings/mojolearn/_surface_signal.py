"""THE SIGNAL LANE'S HOST SURFACE FRAGMENT (lane nf-signal, 2026-12-01).

Owned by the `signal` expansion lane and merged by host_surface.py at import (`EXPANSION_LANES`). Literal data only:
no imports, no calls but dict(...). The lane's GPU binding is `_mojolearn_x_signal` (bindings/build_x_signal.sh)
and its host family `x_signal` (`_mojolearn_x_signal_host`, bindings/build_x_signal_host.sh): `mojolearn.signal`,
every filter on the device and on the host column from the same bodies (signal/).
"""
GPU_BINDINGS = ("_mojolearn_x_signal",)
FAMILIES = (
    dict(
        family="x_signal",
        binding="_mojolearn_x_signal_host",
        routes="_mojolearn_x_signal",
        loaded_by="_backend._HOST_MODULES",
        sabotage_define="MOJOLEARN_HOST_SABOTAGE",
        training_lanes=(
            "fn-signal-lfilter",
            "fn-signal-sos",
            "fn-signal-filtfilt",
            "fn-signal-resample",
            "fn-signal-design",
            "fn-signal-spectral",
            "fn-signal-stft",
            "fn-signal-wavelet",
            "fn-signal-changepoint",
        ),
        inference_lanes=(),
        forest_kinds=(),
        classes=(
            "signal.lfilter", "signal.sosfilt", "signal.filtfilt", "signal.sosfiltfilt", "signal.upfirdn",
            "signal.resample_poly", "signal.get_window", "signal.firwin", "signal.butter", "signal.cheby1",
            "signal.cheby2", "signal.lfilter_zi", "signal.sosfilt_zi", "signal.welch", "signal.periodogram",
            "signal.stft", "signal.istft", "signal.spectrogram", "signal.csd", "signal.dwt", "signal.idwt",
            "signal.wavedec", "signal.waverec", "signal.WaveletPacket", "signal.cwt", "signal.cusum", "signal.Pelt",
            "signal.online_changepoint_detection",
        ),
        display="the digital filters, filter designs, windows, resampling, spectral analysis, wavelets and change "
                "points of mojolearn.signal",
        host_modules=(
            "signal/sig_body.mojo", "signal/sig_plan.mojo", "signal/sig_math.mojo", "signal/windows.mojo",
            "signal/design.mojo", "signal/wavelets.mojo", "signal/changepoint.mojo", "signal/host/sig_host.mojo", "x_fft/fft_body.mojo", "x_fft/fft_plan.mojo",
            "x_fft/fft_tables.mojo", "x_fft/host/fft_host.mojo",
        ),
        exports=(
            "x_signal_host_numeric_mode", "x_signal_host_vendor", "x_signal_host_column", "x_signal_host_sabotage",
            "x_signal_call", "x_signal_run", "signal_native_api_v1", "x_signal_numeric_mode", "x_signal_vendor",
        ),
        gate="tools/identity_break.py (cpu-identity-gate.yml)",
        wheel_note="Ships: the CPU route of mojolearn.signal (every filter on an installed CPU).",
        ships_in_wheel=True,
    ),
)
TRAINING_LANE_NAMES = {
    "fn-signal-lfilter": "lfilter in its FIR form (one coefficient of a) and its DF2T form, an inner axis, initial and "
                         "final states",
    "fn-signal-sos": "sosfilt over a Butterworth and a Chebyshev cascade, with initial and final states",
    "fn-signal-filtfilt": "filtfilt and sosfiltfilt with the odd, even, constant and no extension",
    "fn-signal-resample": "upfirdn (up, down, both) and resample_poly (Kaiser default, a named window, given taps)",
    "fn-signal-design": "get_window (every window family), firwin (lowpass, bandpass, Kaiser width), butter, cheby1 "
                        "and cheby2 in ba, zpk and sos forms, lfilter_zi, sosfilt_zi",
    "fn-signal-stft": "stft (zero and odd boundary, padded and not, one- and two-sided), istft, spectrogram, csd",
    "fn-signal-wavelet": "dwt, idwt, wavedec, waverec, WaveletPacket, cwt (morl, mexh), cusum",
    "fn-signal-changepoint": "Pelt (l2) and online_changepoint_detection (CPU only)",
    "fn-signal-spectral": "welch (constant and linear detrend, density and spectrum, one- and two-sided, window "
                          "values, an inner axis) and periodogram (boxcar, zero-padded, cropped)",
}
PUBLIC_PENDING_LANES = {
    "fn-signal-lfilter": "no reference",
    "fn-signal-sos": "no reference",
    "fn-signal-filtfilt": "no reference",
    "fn-signal-resample": "no reference",
    "fn-signal-design": "no reference",
    "fn-signal-spectral": "no reference",
    "fn-signal-stft": "no reference",
    "fn-signal-wavelet": "no reference",
    "fn-signal-changepoint": "no reference",
}
