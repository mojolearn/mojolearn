# SPDX-License-Identifier: Apache-2.0
"""mojolearn.signal at the Python boundary: what the old package's bindings/mojolearn/tests/test_signal_filters.py
(last at e8b04101e1^) checked there and no current file did (audit parity-tests E, chunk 7): what each function
admits, refuses (scipy.signal's parameter names and refusal words, with their classes) and returns (shapes, dtypes,
tuples), and the values that are exact by construction (stored literals).

The numerics (closed forms, invariants, host column == device column) are the native check
src/checks/native_tests/signal_check.mojo (src/signal/checks/signal_suite.mojo). No expected value is computed with
NumPy: NumPy only lays out inputs; expected values are literals. PARALLEL PLAN: every test is independent
(`pytest -n <cores>`)."""
import inspect

import pytest

np = pytest.importorskip("numpy")

import mojolearn_capi as ml  # noqa: E402

signal = ml.signal

# the functions of mojolearn.signal the old package's test covered (its __all__ then)
_OLD_FUNCTIONS = ("lfilter", "sosfilt", "filtfilt", "sosfiltfilt", "upfirdn", "resample_poly", "get_window", "firwin",
                  "butter", "cheby1", "cheby2", "lfilter_zi", "sosfilt_zi", "welch", "periodogram", "stft", "istft",
                  "spectrogram", "csd", "dwt", "idwt", "wavedec", "waverec", "cwt", "cusum",
                  "online_changepoint_detection")


def _a(r):
    return np.asarray(r)


def test_lfilter_returns_float32_of_the_input_shape():
    x = np.zeros((3, 16), dtype=np.float64)
    y = _a(signal.lfilter([1.0, 0.5], [1.0, -0.2], x))
    assert y.dtype == np.float32 and y.shape == (3, 16)
    y0 = _a(signal.lfilter([1.0], [1.0], x.T, axis=0))
    assert y0.shape == (16, 3)


def test_lfilter_impulse_is_exact():
    imp = np.zeros(6, dtype=np.float32)
    imp[0] = 1.0
    assert _a(signal.lfilter([1.0], [1.0, -0.5], imp)).tolist() == [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125]
    assert _a(signal.lfilter([0.5, 0.5], [1.0], np.arange(4, dtype=np.float32))).tolist() == [0.0, 0.5, 1.5, 2.5]
    # both divided by a[0]
    assert _a(signal.lfilter([2.0], [2.0, -1.0], imp)).tolist() == [1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125]


def test_lfilter_zi_returns_the_final_states():
    x = np.ones((2, 10), dtype=np.float32)
    y, zf = signal.lfilter([0.2, 0.3, 0.1], [1.0, -0.6, 0.2], x, zi=np.zeros((2, 2), dtype=np.float32))
    assert _a(y).shape == (2, 10) and _a(zf).shape == (2, 2) and _a(zf).dtype == np.float32


def test_lfilter_refusals():
    x = np.ones(8, dtype=np.float32)
    with pytest.raises(ValueError, match="a\\[0\\] == 0"):
        signal.lfilter([1.0], [0.0, 1.0], x)
    with pytest.raises(ValueError, match="zi must have shape"):
        signal.lfilter([1.0, 1.0, 1.0], [1.0], x, zi=np.zeros(3, dtype=np.float32))
    with pytest.raises(ValueError, match="out of bounds"):
        signal.lfilter([1.0], [1.0], x, axis=1)
    with pytest.raises(TypeError):
        signal.lfilter([1.0], [1.0], x, axis=1.5)


def test_sosfilt_and_its_refusals():
    sos = _a(signal.butter(4, 0.25, output="sos"))
    assert sos.shape == (2, 6) and sos.dtype == np.float64
    x = np.ones((3, 20), dtype=np.float32)
    assert _a(signal.sosfilt(sos, x)).shape == (3, 20)
    y, zf = signal.sosfilt(sos, x, zi=np.zeros((2, 3, 2), dtype=np.float32))
    assert _a(zf).shape == (2, 3, 2)
    bad = sos.copy()
    bad[0, 3] = 2.0
    with pytest.raises(ValueError, match="sos\\[:, 3\\] should be all ones"):
        signal.sosfilt(bad, x)
    with pytest.raises(ValueError, match="n_sections, 6"):
        signal.sosfilt(np.ones((2, 5)), x)


def test_filtfilt_forms_and_refusals():
    b, a = signal.butter(3, 0.2)
    x = np.ones((2, 40), dtype=np.float32)
    for padtype in ("odd", "even", "constant", None):  # driver-loop: over four pad words
        assert _a(signal.filtfilt(b, a, x, padtype=padtype)).shape == (2, 40)
    with pytest.raises(ValueError, match="greater than padlen"):
        signal.filtfilt(b, a, np.ones(5, dtype=np.float32))
    with pytest.raises(ValueError, match="padtype"):
        signal.filtfilt(b, a, x, padtype="wrap")
    with pytest.raises(ValueError, match="gust"):
        signal.filtfilt(b, a, x, method="gust")
    sos = signal.butter(4, 0.2, output="sos")
    assert _a(signal.sosfiltfilt(sos, x)).shape == (2, 40)


def test_upfirdn_lengths_and_exact_values():
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    assert _a(signal.upfirdn([1.0], x, up=2)).tolist() == [1.0, 0.0, 2.0, 0.0, 3.0, 0.0, 4.0]
    assert _a(signal.upfirdn([1.0, 1.0], x, up=2)).tolist() == [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0]
    assert _a(signal.upfirdn([1.0], x, down=2)).tolist() == [1.0, 3.0]
    with pytest.raises(ValueError, match=">= 1"):
        signal.upfirdn([1.0], x, up=0)
    with pytest.raises(ValueError, match="constant"):
        signal.upfirdn([1.0], x, mode="symmetric")


def test_resample_poly_shapes():
    x = np.ones((30, 2), dtype=np.float32)
    assert _a(signal.resample_poly(x, 3, 2)).shape == (45, 2)            # axis 0 by default, as scipy
    assert _a(signal.resample_poly(x.T, 1, 3, axis=-1)).shape == (2, 10)
    assert _a(signal.resample_poly(x, 2, 2)).tolist() == x.tolist()      # up == down: a copy
    assert _a(signal.resample_poly(x, 2, 3, window="hann")).shape == (20, 2)
    assert _a(signal.resample_poly(x, 2, 3, window=[0.25, 0.5, 0.25])).shape == (20, 2)
    with pytest.raises(ValueError, match="constant"):
        signal.resample_poly(x, 2, 3, padtype="mean")


def test_get_window_forms_and_refusals():
    w = _a(signal.get_window("hann", 8))
    assert w.dtype == np.float64 and w.shape == (8,)
    assert _a(signal.get_window("hann", 5, fftbins=False)).tolist() == [0.0, 0.5, 1.0, 0.5, 0.0]
    assert _a(signal.get_window(("kaiser", 0.0), 4)).tolist() == [1.0, 1.0, 1.0, 1.0]
    assert _a(signal.get_window(4.0, 6)).shape == (6,)                  # a number is Kaiser's beta
    with pytest.raises(ValueError, match="needs one or more parameters"):
        signal.get_window("kaiser", 8)
    with pytest.raises(ValueError, match="Unknown window type"):
        signal.get_window("no-such-window", 8)
    with pytest.raises(ValueError, match="not available"):
        signal.get_window("dpss", 8)


def test_firwin_forms_and_refusals():
    h = _a(signal.firwin(31, 0.3))
    assert h.dtype == np.float64 and h.shape == (31,)
    assert _a(signal.firwin(31, [0.2, 0.5], pass_zero=False)).shape == (31,)
    assert _a(signal.firwin(41, 0.25, width=0.1)).shape == (41,)
    assert _a(signal.firwin(21, 300.0, pass_zero="highpass", fs=1000.0)).shape == (21,)
    with pytest.raises(ValueError, match="even number of coefficients"):
        signal.firwin(30, 0.3, pass_zero=False)
    with pytest.raises(ValueError, match="cutoff"):
        signal.firwin(31, 1.5)


def test_iir_designs_return_scipy_forms():
    b, a = signal.butter(1, 0.5)
    assert _a(b).dtype == np.float64 and _a(b).shape == (2,) and _a(a).shape == (2,)
    z, p, k = signal.cheby1(3, 1.0, 0.3, output="zpk")
    assert len(z) == 3 and len(p) == 3 and isinstance(k, float) and all(isinstance(v, complex) for v in p)
    sos = _a(signal.cheby2(4, 40.0, [0.2, 0.4], btype="bandstop", output="sos"))
    assert sos.shape == (4, 6)
    assert _a(signal.butter(3, 100.0, btype="hp", fs=1000.0)[0]).shape == (4,)
    with pytest.raises(ValueError, match="invalid bandtype"):
        signal.butter(2, 0.3, btype="notch")
    with pytest.raises(ValueError, match="0 < Wn < 1"):
        signal.butter(2, 1.2)
    with pytest.raises(ValueError, match="not a valid output form"):
        signal.butter(2, 0.3, output="ss")
    with pytest.raises(ValueError, match="single critical frequency"):
        signal.butter(2, [0.2, 0.3])


def test_initial_state_designs():
    zi = _a(signal.lfilter_zi([0.2, 0.3, 0.1], [1.0, -0.6, 0.2]))
    assert zi.dtype == np.float64 and zi.shape == (2,)
    assert _a(signal.sosfilt_zi(signal.butter(4, 0.2, output="sos"))).shape == (2, 2)


def test_every_function_takes_device():
    for name in _OLD_FUNCTIONS:  # driver-loop: over the module's functions
        assert "device" in inspect.signature(getattr(signal, name)).parameters, name
    with pytest.raises((ValueError, TypeError)):
        signal.lfilter([1.0], [1.0], np.ones(4, dtype=np.float32), device="tpu")


def test_welch_and_periodogram_shapes_and_refusals():
    x = np.zeros((2, 300), dtype=np.float32)
    f, pxx = signal.welch(x, fs=10.0, nperseg=64)
    assert _a(f).dtype == np.float64 and _a(f).shape == (33,)
    assert _a(pxx).dtype == np.float32 and _a(pxx).shape == (2, 33)
    fl = _a(f).tolist()
    assert fl[0] == 0.0 and all(fl[i + 1] > fl[i] for i in range(len(fl) - 1))
    f2, p2 = signal.welch(x, nperseg=64, return_onesided=False)
    assert _a(p2).shape == (2, 64)
    f3, p3 = signal.periodogram(x.T, axis=0, nfft=400)
    assert _a(p3).shape == (201, 2)
    assert _a(signal.welch(x, nperseg=64)[1]).tolist() == [[0.0] * 33, [0.0] * 33]   # a zero signal
    with pytest.raises(ValueError, match="noverlap must be less than nperseg"):
        signal.welch(x, nperseg=32, noverlap=32)
    with pytest.raises(ValueError, match="nfft must be greater than or equal to nperseg"):
        signal.welch(x, nperseg=64, nfft=32)
    with pytest.raises(ValueError, match="Unknown scaling"):
        signal.welch(x, scaling="power")
    with pytest.raises(ValueError, match="median"):
        signal.welch(x, average="median")
    with pytest.raises(ValueError, match="nperseg is different from length of window"):
        signal.welch(x, window=[1.0, 1.0, 1.0], nperseg=4)
    with pytest.raises(TypeError, match="callable"):
        signal.welch(x, detrend=lambda s: s)


def test_stft_family_shapes_and_refusals():
    x = np.zeros((3, 200), dtype=np.float32)
    f, t, z = signal.stft(x, nperseg=32)
    zz = np.asarray(z)
    assert zz.dtype == np.complex64 and zz.shape == (3, 17, len(np.asarray(t)))
    tt, back = signal.istft(zz, nperseg=32)
    assert np.asarray(back).dtype == np.float32 and np.asarray(back).shape[0] == 3
    f, t, sxx = signal.spectrogram(x.T, axis=0, nperseg=32)
    assert np.asarray(sxx).shape == (17, 3, len(np.asarray(t)))
    f, pxy = signal.csd(x, x, nperseg=32)
    assert np.asarray(pxy).dtype == np.complex64 and np.asarray(pxy).shape == (3, 17)
    with pytest.raises(ValueError, match="boundary"):
        signal.stft(x, boundary="wrap")
    with pytest.raises(ValueError, match="input_onesided"):
        signal.istft(zz, input_onesided=False)
    with pytest.raises(ValueError, match="mode"):
        signal.spectrogram(x, mode="magnitude")
    with pytest.raises(ValueError, match="same shape"):
        signal.csd(x, x[:2])


def test_wavelet_shapes_and_refusals():
    x = np.zeros((2, 37), dtype=np.float32)
    ca, cd = signal.dwt(x, "db2")
    assert np.asarray(ca).shape == (2, 20) and np.asarray(cd).shape == (2, 20)      # (n + 4 - 1) // 2
    assert np.asarray(signal.idwt(ca, cd, "db2")).shape == (2, 38)                 # 2 * 20 - 4 + 2
    assert np.asarray(signal.idwt(None, cd, "db2")).shape == (2, 38)
    coeffs = signal.wavedec(x, "haar", level=2)
    assert len(coeffs) == 3 and np.asarray(coeffs[0]).shape == (2, 10)
    assert np.asarray(signal.waverec(coeffs, "haar")).shape[0] == 2
    wp = signal.WaveletPacket(np.zeros(32, dtype=np.float32), "haar", maxlevel=2)
    assert [n.path for n in wp.get_level(2)] == ["aa", "ad", "da", "dd"]
    assert [n.path for n in wp.get_level(2, "freq")] == ["aa", "ad", "dd", "da"]
    node = wp["ad"]
    assert (node.path, node.node_name, node.level) == ("ad", "d", 2) and wp[""].level == 0
    with pytest.raises(ValueError, match="Invalid order"):
        wp.get_level(2, "bogus")
    with pytest.raises(ValueError, match="between 1 and maxlevel"):
        wp.get_level(3)
    with pytest.raises(IndexError, match="not a node"):
        wp["aaa"]
    rec = np.asarray(wp.reconstruct())
    assert rec.shape == (32,)
    # reconstruct(update=True) replaces the tree's data with the reconstruction (the old object identity is the
    # same words here)
    assert np.asarray(wp.data).reshape(-1).tobytes() == rec.reshape(-1).tobytes()
    assert np.asarray(wp[""].data).reshape(-1).tobytes() == rec.reshape(-1).tobytes()
    with pytest.raises(ValueError, match="call fit"):
        signal.Pelt().predict(pen=1.0)
    coefs, freqs = signal.cwt(np.zeros(40, dtype=np.float32), [1.0, 2.0], "morl")
    assert np.asarray(coefs).shape == (2, 40) and np.asarray(freqs).dtype == np.float64
    with pytest.raises(ValueError, match="not available"):
        signal.dwt(x, "sym8")
    with pytest.raises(ValueError, match="Unknown wavelet name"):
        signal.dwt(x, "db99x")
    with pytest.raises(ValueError, match="not available"):
        signal.dwt(x, "db2", mode="periodization")
    with pytest.raises(ValueError, match="too small"):
        signal.cwt(np.zeros(40, dtype=np.float32), [0.01], "morl")


def test_changepoint_forms_and_refusals():
    x = np.asarray([0.0] * 20 + [5.0] * 20 + [-2.0] * 20)
    assert list(signal.Pelt(model="l2", jump=5).fit(x).predict(pen=1.0)) == [20, 40, 60]
    s_pos, s_neg = signal.cusum(np.asarray([0.0] * 5 + [1.0] * 5, dtype=np.float32), k=0.25)
    assert np.asarray(s_pos).tolist() == [0.0] * 5 + [0.75, 1.5, 2.25, 3.0, 3.75]
    R, maxes = signal.online_changepoint_detection(x[:30], lam=50.0)
    assert np.asarray(R).shape == (31, 31) and np.asarray(maxes).dtype == np.int64
    with pytest.raises(ValueError, match="model"):
        signal.Pelt(model="rbf").fit(x)
    with pytest.raises(ValueError):
        signal.Pelt().fit(x).predict(pen=-1.0)
