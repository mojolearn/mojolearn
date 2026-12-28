# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The admission of the spectral estimators (lane new-signal, 2026-12-06): every refusal in the reference library's
words and order (scipy.signal.windows.dpss, scipy.signal.lombscargle, mne.time_frequency.psd_array_multitaper,
astropy's false-alarm probability), decided once per call before any word is computed. Host code only: no GPU import;
signal/design.mojo (get_window's 'dpss') and the spectral entry (signal/spectral_entry.mojo) call it. Reads the
caller's host arrays once where the reference checks their values (lombscargle's weights)."""
from std.math import isnan, isinf
from core.host_parallel import host_parallelize
from signal.design_words import LS_FAP_BOOTSTRAP, LS_NORM_FAP_LOG, LS_NORM_FAP_MODEL, LS_NORM_FAP_PSD

#: our refusal of an unknown frequency unit (the reference has no such parameter; module note of lombscargle.mojo)
comptime LS_UNIT_TEXT = "ValueError: lombscargle: frequency_unit must be 'angular' (radians per unit of x, SciPy's convention: pass 2*pi*f) or 'cycles' (cycles per unit of x, astropy's convention), got {repr}"


def dpss_nw_check(nw: Float64, m: Int) raises:
    """scipy.signal.windows.dpss: NW < M / 2, then NW > 0 (its order)."""
    if nw >= Float64(m) / 2.0:
        raise Error("ValueError: NW must be less than M/2.")
    if nw <= 0.0:
        raise Error("ValueError: NW must be positive")


def dpss_admit(m: Int, nw: Float64, kmax: Int, has_kmax: Bool) raises:
    """scipy.signal.windows.dpss's refusals in its order: the length (`_len_guards`; M <= 1 returns ones before any
    other check), Kmax, then NW. `norm` is an enum of the schema (its text: "norm must be one of (2, 'approximate',
    'subsample'), got {norm}")."""
    if m < 0:
        raise Error("ValueError: Window length M must be a non-negative integer")
    if m <= 1:
        return
    if has_kmax and not (0 < kmax and kmax <= m):
        raise Error("ValueError: Kmax must be greater than 0 and less than M")
    dpss_nw_check(nw, m)


def ls_admit_shapes(n_x: Int, n_y: Int, n_w: Int, has_w: Bool, n_f: Int) raises:
    """scipy.signal.lombscargle: x, y, weights 1-D of one non-zero length; freqs 1-D non-zero (the ranks are the
    schema's: one axis each)."""
    if n_x == 0 or n_x != n_y or (has_w and n_w != n_x):
        raise Error("ValueError: Parameters x, y, weights must be 1-D arrays of equal non-zero length!")
    if n_f == 0:
        raise Error("ValueError: Parameter freqs must be a 1-D array of non-zero length!")


def ls_admit_weights(w: MutPointer[Float64, MutUntrackedOrigin], n: Int) raises:
    """scipy.signal.lombscargle: every weight >= 0 and their sum > 0 (one pass over the caller's words, once per
    call; a NaN weight fails `>= 0` as numpy's does). Lane leftovers-a (care-trees-stats left item): chunks of the
    words across the host's cores (was one serial pass); with every weight >= 0 the sum is > 0 exactly when some
    weight is > 0 (an infinite sum is > 0 too), so each chunk answers two flags and no sum is kept."""
    var flags = _ls_flags(Int(w), n, False)
    if flags[0]:
        raise Error("ValueError: Parameter weights must have only non-negative entries which sum to a positive value!")
    if not flags[1]:
        raise Error("ValueError: Parameter weights must have only non-negative entries which sum to a positive value!")


def ls_admit_dy(dy: MutPointer[Float64, MutUntrackedOrigin], n: Int) raises:
    """The false-alarm probability's uncertainties: finite and positive (astropy divides by dy**2). Chunks across the
    host's cores (lane leftovers-a)."""
    if _ls_flags(Int(dy), n, True)[0]:
        raise Error("ValueError: lombscargle_false_alarm_probability: dy must be finite and positive")


comptime _LS_CHUNK = 65536


def _ls_flags(at: Int, n: Int, finite_positive: Bool) -> Tuple[Bool, Bool]:
    """Over the n float64 words at `at`, split in chunks across the host's cores: (some word is refused, some word is
    > 0). Refused: `not (v >= 0)` (a weight), or not finite and > 0 with `finite_positive` (an uncertainty)."""
    var tasks = (n + _LS_CHUNK - 1) // _LS_CHUNK
    if tasks == 0:
        return (False, False)
    var bad = List[Int64](length=tasks, fill=Int64(0))
    var pos = List[Int64](length=tasks, fill=Int64(0))
    var bad_at = Int(bad.unsafe_ptr())
    var pos_at = Int(pos.unsafe_ptr())

    def task(t: Int) {imm at, imm n, imm finite_positive, imm bad_at, imm pos_at}:
        var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)
        var lo = t * _LS_CHUNK
        var hi = min(n, lo + _LS_CHUNK)
        var b = Int64(0)
        var p = Int64(0)
        for i in range(lo, hi):  # the chunk's words
            var v = src[unsafe_offset=i]
            if finite_positive:
                if isnan(v) or isinf(v) or not (v > 0.0):
                    b = 1
            elif not (v >= 0.0):
                b = 1
            elif v > 0.0:
                p = 1
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=bad_at)[unsafe_offset=t] = b
        MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=pos_at)[unsafe_offset=t] = p

    host_parallelize(task, tasks, 4 * n)
    var any_bad = False
    var any_pos = False
    for t in range(tasks):  # small-loop(the chunks' flags)
        any_bad = any_bad or bad[t] != 0
        any_pos = any_pos or pos[t] != 0
    return (any_bad, any_pos)


def ls_admit_fap(n: Int, method: Int, norm: Int, has_y: Bool, boots: Int) raises:
    """The formulas of every normalization but 'psd' need N > 3 (NK = N - 3 degrees of freedom); the bootstrap has none, and
    needs the observations."""
    if method == LS_FAP_BOOTSTRAP:
        if not has_y:
            raise Error("ValueError: lombscargle_false_alarm_probability: method='bootstrap' resamples the observations: give y")
        if boots < 1:
            raise Error("ValueError: lombscargle_false_alarm_probability: n_bootstraps must be at least 1, got " + String(boots))
        return
    if n <= 3 and norm != LS_NORM_FAP_PSD:
        var name = String("log" if norm == LS_NORM_FAP_LOG else ("model" if norm == LS_NORM_FAP_MODEL else "standard"))
        raise Error("ValueError: lombscargle_false_alarm_probability: the '" + name + "' false-alarm probability needs "
                    + "more than 3 observations, got " + String(n))


def mt_admit(signals: Int, n_times: Int, sfreq: Float64, max_iter: Int) raises:
    """psd_array_multitaper's inputs: a non-empty time axis, a positive sampling frequency (MNE divides by it), a
    positive max_iter. MNE's own texts for the options are the schema's enum texts."""
    if n_times < 1:
        raise Error("ValueError: psd_array_multitaper: x must have at least one sample along its last axis")
    if not (sfreq > 0.0):
        raise Error("ValueError: psd_array_multitaper: sfreq must be positive, got " + String(sfreq))
    if max_iter < 1:
        raise Error("ValueError: psd_array_multitaper: max_iter must be a positive int, got " + String(max_iter))
    _ = signals
