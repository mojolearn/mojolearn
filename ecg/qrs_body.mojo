# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The ECG beat functions' arithmetic (lane NEW-BIOMED, 2026-12-06), written ONCE and called by the host column
(ecg/qrs.mojo, one line or one sample per task item) and the device column (ecg/qrs_device.mojo, one per thread).
Float32 words with the signal family's pins (signal/sig_body.mojo: every product `sig_mul`, never fused into an add;
every sum flushed by `ftz`), so the two columns write the same words; sample positions are integers.

THE LAYOUT: m lines (recordings or leads) of n samples, row-major (`line * n + t`); a padded index table holds each
line's indices left-aligned in its row of `cap` words, then -1 (the C form's batched spelling of wfdb's per-record
index arrays: an index is never negative, so -1 ends a row).

PAN-TOMPKINS (Pan and Tompkins 1985, as H. Sedghamiz's widely used implementation of it states the decisions; the
band-pass is the signal family's Butterworth sosfiltfilt, signal/sig_body.mojo `sosfiltfilt_line`):
  derivative   d_t = ((2 f_{t+1} + f_{t+2}) - (f_{t-2} + 2 f_{t-1})) fs / 8, zero outside the line (centred: no delay)
  squaring     s_t = d_t^2
  integration  w_t = (sum_{k = t - W/2}^{t + (W-1)/2} s_k) / W, W = round(0.150 fs), zero outside (numpy's
               convolve(..., 'same'): centred)
  candidates   the local maxima of w (w_{t-1} < w_t >= w_{t+1}), at least round(0.200 fs) apart (the larger of two
               closer candidates is kept: the refractory period)
  thresholds   (`pt_line_body`) learned on the first two seconds (signal: max / 3, noise: mean / 2) on w and on the
               band-passed signal f; updated per candidate with weights 0.125 (signal and noise levels), 0.25 after a
               search-back; THR = NOISE + 0.25 |SIGNAL - NOISE|, THR_NOISE = THR / 2; a candidate at or above THR is
               a beat unless it is within 360 ms of the previous beat with less than half its maximal slope (a T
               wave); an RR outside [0.92, 1.16] of the mean of the last eight halves the thresholds; when no beat
               came for 1.66 mean RR, the largest candidate of the gap above the noise threshold is taken (search-back)
  the beat     the sample of largest |f| in the 150 ms window CENTRED on the integrator's peak (the band-passed R
               peak; the reference implementation's causal integrator lags by half its width, so it searches the
               150 ms BEFORE its peak: the same samples)
The reference implementation divides the band-passed signal and the derivative by their maxima: a positive scaling,
under which every decision above is unchanged, so it is not done. It takes the signed maximum of the band-passed
signal; the absolute value here also finds a QRS of negative polarity (wfdb's correct_peaks picks the direction
afterwards). The candidates' order, the RR history and the
thresholds are SERIAL BY NATURE (each decision reads the previous ones): one line per task item or device thread.

wfdb.processing.correct_peaks (`cp_smooth_point`, `cp_shift_point`, `cp_line_choose`): the signal less its moving
average (numpy convolve 'same' with ones(w) / w), each peak moved to the maximum (peak_dir 'up'), the minimum
('down'), the maximum of the absolute value ('both') or, 'compare', whichever of up and down has the larger mean
|signal| at the moved peaks; the window [max(0, i - r), min(i + r, n - 1)) and wfdb's shift of the leading peaks
closer than r to the start kept as written.

wfdb.processing.compare_annotations (`cmp_line_body`): the Comparitor's greedy matching of each reference beat to
the closest unmatched test beat within the window (strictly less than window_width samples), its contested-sample
rule as wfdb writes it, then tp, fp, fn, sensitivity (wfdb's `specificity` field is tp / n_ref), positive
predictivity, false positive rate, and the timing error (mean |ref - test| and mean ref - test over the matches).

RR AND HRV (`rr_line_body`, `hrv_line_body`): wfdb.processing.calc_rr / calc_mean_hr and the standard time-domain
measures: mean NN, SDNN (ddof 1), RMSSD, SDSD (ddof 1), pNN50 (percent of successive differences above 50 ms) and
the mean heart rate 60 / mean(RR in seconds).
"""
from checks.numerics import ftz, identical_mul, identical_div
from core.d64_words import D64_ZERO, D64_NAN, dadd, dsub, dmul, ddiv, dsqrt, dabs, dlt, dle, dgt, dfrom_int
from signal.sig_body import SigPtr, sig_mul

comptime IP32 = MutPointer[Int32, MutAnyOrigin]
#: binary64 words (core/d64_words.mojo): the float64 statistics on every column, Apple's included
comptime W64 = MutPointer[UInt64, MutAnyOrigin]

comptime CP_UP = 0
comptime CP_DOWN = 1
comptime CP_BOTH = 2
comptime CP_COMPARE = 3

#: the statistics `cmp_line_body` writes per line
comptime CMP_WORDS = 8
#: the measures `hrv_line_body` writes per line
comptime HRV_WORDS = 6


@always_inline
def _at(x: SigPtr, line: Int, t: Int, n: Int) -> Float32:
    """Sample t of line `line`, 0 outside the line."""
    if t < 0 or t >= n:
        return Float32(0)
    return ftz(x[line * n + t])


@always_inline
def _add(a: Float32, b: Float32) -> Float32:
    return ftz(a + b)


@always_inline
def _sub(a: Float32, b: Float32) -> Float32:
    return ftz(a - b)


@always_inline
def pt_derivative_point(f: SigPtr, d: SigPtr, line: Int, t: Int, n: Int, scale: Float32):
    """The five-point derivative of the band-passed line at t (module note), times fs / 8."""
    var right = _add(_add(_at(f, line, t + 1, n), _at(f, line, t + 1, n)), _at(f, line, t + 2, n))
    var left = _add(_at(f, line, t - 2, n), _add(_at(f, line, t - 1, n), _at(f, line, t - 1, n)))
    d[line * n + t] = sig_mul(_sub(right, left), scale)


@always_inline
def pt_square_point(d: SigPtr, s: SigPtr, line: Int, t: Int, n: Int):
    var v = ftz(d[line * n + t])
    s[line * n + t] = sig_mul(v, v)


@always_inline
def pt_integrate_point(s: SigPtr, w: SigPtr, line: Int, t: Int, n: Int, width: Int, inv_width: Float32):
    """The centred moving-window integration at t (module note): the window's sum ascending, times 1 / W."""
    var acc = Float32(0)
    for k in range(t - width // 2, t + (width - 1) // 2 + 1):  # the window, ascending
        acc = _add(acc, _at(s, line, k, n))
    w[line * n + t] = sig_mul(acc, inv_width)


@always_inline
def _absf(x: Float32) -> Float32:
    return x if x >= Float32(0) else -x


@always_inline
def _ema(level: Float32, v: Float32, keep: Float32, take: Float32) -> Float32:
    """take * v + keep * level, each product pinned."""
    return _add(sig_mul(take, v), sig_mul(keep, level))


@always_inline
def _peak_abs(f: SigPtr, line: Int, lo: Int, hi: Int, n: Int) -> Tuple[Int, Float32]:
    """The first sample of largest |f| in [lo, hi] (clamped to the line) and that |f|."""
    var a = max(lo, 0)
    var b = min(hi, n - 1)
    var best = a
    var top = _absf(_at(f, line, a, n))
    for t in range(a + 1, b + 1):  # the window, ascending (the first maximum wins)
        var v = _absf(_at(f, line, t, n))
        if v > top:
            top = v
            best = t
    return (best, top)


@always_inline
def _slope(w: SigPtr, line: Int, t: Int, back: Int, n: Int) -> Float32:
    """mean(diff(w[t - back .. t])): (w_t - w_{t-back}) / back (the telescoped mean, clamped to the line)."""
    var a = max(t - back, 0)
    if t <= a:
        return Float32(0)
    return identical_div(_sub(_at(w, line, t, n), _at(w, line, a, n)), Float32(t - a))


@always_inline
def pt_line_body(line: Int, n: Int, fs: Float32, f: SigPtr, w: SigPtr, beats: IP32, mwi_beats: IP32, counts: IP32,
                 cap: Int):
    """Pan-Tompkins' decisions on one line (module note): the beats (band-passed R peaks) into row `line` of `beats`
    (cap words, -1 after the last), their count into counts[line]. `mwi_beats` is the line's workspace row (the
    integrator's beat positions the RR history reads)."""
    var row = line * cap
    for k in range(cap):  # the row starts empty
        beats[row + k] = Int32(-1)
    var refractory = Int(fs * Float32(0.2) + Float32(0.5))
    var half_win = Int(fs * Float32(0.15) + Float32(0.5))
    var tw = Int(fs * Float32(0.36) + Float32(0.5))
    var slope_back = Int(fs * Float32(0.075) + Float32(0.5))
    var learn = min(Int(fs * Float32(2.0) + Float32(0.5)), n)
    # the learning phase: the first two seconds
    var max_w = Float32(0)
    var sum_w = Float32(0)
    var max_f = Float32(0)
    var sum_f = Float32(0)
    for t in range(learn):  # the first two seconds, ascending
        var vw = _at(w, line, t, n)
        var vf = _absf(_at(f, line, t, n))
        if vw > max_w:
            max_w = vw
        if vf > max_f:
            max_f = vf
        sum_w = _add(sum_w, vw)
        sum_f = _add(sum_f, vf)
    var inv_learn = identical_div(Float32(1), Float32(max(learn, 1)))
    var thr_sig = sig_mul(max_w, Float32(1.0 / 3.0))
    var thr_noise = sig_mul(sig_mul(sum_w, inv_learn), Float32(0.5))
    var sig_lev = thr_sig
    var noise_lev = thr_noise
    var thr_sig1 = sig_mul(max_f, Float32(1.0 / 3.0))
    var thr_noise1 = sig_mul(sig_mul(sum_f, inv_learn), Float32(0.5))
    var sig_lev1 = thr_sig1
    var noise_lev1 = thr_noise1
    var n_qrs = 0
    var n_raw = 0
    var selected_rr = Float32(0)
    var mean_rr = Float32(0)
    var pending = -1
    var t = 1
    while t <= n:  # driver-loop: over the integrator's samples, then the last pending candidate (serial by nature)
        var cand = -1
        if t < n - 1:
            var prev = _at(w, line, t - 1, n)
            var cur = _at(w, line, t, n)
            var nxt = _at(w, line, t + 1, n)
            if prev < cur and cur >= nxt:
                cand = t
        var decide = -1
        if cand >= 0:
            if pending >= 0 and cand - pending < refractory:
                if _at(w, line, cand, n) > _at(w, line, pending, n):
                    pending = cand
            else:
                decide = pending
                pending = cand
        if t == n:
            decide = pending
        t += 1
        if decide < 0:
            continue
        # the decision of candidate `decide`
        var loc = decide
        var pk = _at(w, line, loc, n)
        var found = _peak_abs(f, line, loc - half_win // 2, loc + half_win // 2, n)
        var x_i = found[0]
        var y_i = found[1]
        if n_qrs >= 9:
            var first = Int(mwi_beats[row + n_qrs - 9])
            var last = Int(mwi_beats[row + n_qrs - 1])
            mean_rr = identical_div(Float32(last - first), Float32(8))
            var comp = Float32(last - Int(mwi_beats[row + n_qrs - 2]))
            if comp <= sig_mul(Float32(0.92), mean_rr) or comp >= sig_mul(Float32(1.16), mean_rr):
                thr_sig = sig_mul(Float32(0.5), thr_sig)
                thr_sig1 = sig_mul(Float32(0.5), thr_sig1)
            else:
                selected_rr = mean_rr
        var test_m = selected_rr if selected_rr != Float32(0) else mean_rr
        if test_m != Float32(0) and n_qrs > 0:
            var last_qrs = Int(mwi_beats[row + n_qrs - 1])
            if Float32(loc - last_qrs) >= sig_mul(Float32(1.66), test_m):
                # search-back: the largest integrator sample of the gap
                var lo = last_qrs + refractory
                var hi = loc - refractory
                if hi >= lo:
                    var locs_temp = lo
                    var pks_temp = _at(w, line, lo, n)
                    for q in range(lo + 1, hi + 1):  # the gap, ascending (the first maximum wins)
                        var v = _at(w, line, q, n)
                        if v > pks_temp:
                            pks_temp = v
                            locs_temp = q
                    if pks_temp > thr_noise and n_qrs < cap:
                        mwi_beats[row + n_qrs] = Int32(locs_temp)
                        n_qrs += 1
                        var back = _peak_abs(f, line, locs_temp - half_win // 2, locs_temp + half_win // 2, n)
                        if back[1] > thr_noise1 and n_raw < cap:
                            beats[row + n_raw] = Int32(back[0])
                            n_raw += 1
                            sig_lev1 = _ema(sig_lev1, back[1], Float32(0.75), Float32(0.25))
                        sig_lev = _ema(sig_lev, pks_temp, Float32(0.75), Float32(0.25))
        if pk >= thr_sig:
            var skip = False
            if n_qrs >= 3:
                var last_qrs = Int(mwi_beats[row + n_qrs - 1])
                if loc - last_qrs <= tw:
                    var slope1 = _slope(w, line, loc, slope_back, n)
                    var slope2 = _slope(w, line, last_qrs, slope_back, n)
                    if _absf(slope1) <= _absf(sig_mul(Float32(0.5), slope2)):
                        skip = True
                        noise_lev1 = _ema(noise_lev1, y_i, Float32(0.875), Float32(0.125))
                        noise_lev = _ema(noise_lev, pk, Float32(0.875), Float32(0.125))
            if not skip and n_qrs < cap:
                mwi_beats[row + n_qrs] = Int32(loc)
                n_qrs += 1
                if y_i >= thr_sig1 and n_raw < cap:
                    beats[row + n_raw] = Int32(x_i)
                    n_raw += 1
                    sig_lev1 = _ema(sig_lev1, y_i, Float32(0.875), Float32(0.125))
                sig_lev = _ema(sig_lev, pk, Float32(0.875), Float32(0.125))
        else:
            noise_lev1 = _ema(noise_lev1, y_i, Float32(0.875), Float32(0.125))
            noise_lev = _ema(noise_lev, pk, Float32(0.875), Float32(0.125))
        if noise_lev != Float32(0) or sig_lev != Float32(0):
            thr_sig = _add(noise_lev, sig_mul(Float32(0.25), _absf(_sub(sig_lev, noise_lev))))
            thr_noise = sig_mul(Float32(0.5), thr_sig)
        if noise_lev1 != Float32(0) or sig_lev1 != Float32(0):
            thr_sig1 = _add(noise_lev1, sig_mul(Float32(0.25), _absf(_sub(sig_lev1, noise_lev1))))
            thr_noise1 = sig_mul(Float32(0.5), thr_sig1)
    counts[line] = Int32(n_raw)


# ---------------------------------------------------------------- correct_peaks


@always_inline
def cp_smooth_point(x: SigPtr, y: SigPtr, line: Int, t: Int, n: Int, width: Int, inv_width: Float32):
    """The signal less its moving average at t (numpy convolve 'same' with ones(w) / w; the window ascending)."""
    var acc = Float32(0)
    for k in range(t - width // 2, t + (width - 1) // 2 + 1):  # the window, ascending
        acc = _add(acc, _at(x, line, k, n))
    y[line * n + t] = _sub(_at(x, line, t, n), sig_mul(acc, inv_width))


@always_inline
def cp_shift_point(y: SigPtr, peaks: IP32, line: Int, q: Int, cap: Int, n: Int, radius: Int, lead: Int, up: IP32,
                   down: IP32, both: IP32):
    """Peak q of line `line` moved up, down and by |y| (wfdb's shift_peaks, each direction); `lead` is the count of
    the line's leading peaks closer than `radius` to the start (wfdb adjusts those)."""
    var ind = Int(peaks[line * cap + q])
    if ind < 0:
        up[line * cap + q] = Int32(-1)
        down[line * cap + q] = Int32(-1)
        both[line * cap + q] = Int32(-1)
        return
    var a = max(0, ind - radius)
    var b = min(ind + radius, n - 1)
    var hi_i = 0
    var lo_i = 0
    var ab_i = 0
    if b > a:
        var hv = _at(y, line, a, n)
        var lv = hv
        var av = _absf(hv)
        for t in range(a + 1, b):  # the window [a, b), ascending (numpy's first argmax / argmin)
            var v = _at(y, line, t, n)
            if v > hv:
                hv = v
                hi_i = t - a
            if v < lv:
                lv = v
                lo_i = t - a
            if _absf(v) > av:
                av = _absf(v)
                ab_i = t - a
    var adjust = radius - ind if q < lead else 0
    up[line * cap + q] = Int32(ind + hi_i - adjust - radius)
    down[line * cap + q] = Int32(ind + lo_i - adjust - radius)
    both[line * cap + q] = Int32(ind + ab_i - adjust - radius)


@always_inline
def cp_lead_count(peaks: IP32, line: Int, cap: Int, radius: Int) -> Int:
    """wfdb's leading-peak rule: the peaks before the first one at or beyond `radius`."""
    for q in range(cap):  # the line's peaks, in order
        var ind = Int(peaks[line * cap + q])
        if ind < 0 or ind >= radius:
            return q
    return cap


@always_inline
def cp_line_choose(y: SigPtr, peaks: IP32, line: Int, cap: Int, n: Int, direction: Int, up: IP32, down: IP32,
                   both: IP32, dst: IP32):
    """The line's corrected peaks in the requested direction; 'compare' takes up when mean |y| at the up-moved peaks
    is at least that at the down-moved ones (wfdb: up_dist >= down_dist; the common count cancels, so the sums are
    compared). Indices outside the line read as 0 (numpy would wrap a negative index: wfdb's shift can move a
    leading peak below 0)."""
    var take_up = direction == CP_UP
    if direction == CP_COMPARE:
        var su = Float32(0)
        var sd = Float32(0)
        var count = _count(peaks + line * cap, cap)
        for q in range(count):  # the line's peaks, in order (a fixed fold)
            su = _add(su, _absf(_at(y, line, Int(up[line * cap + q]), n)))
            sd = _add(sd, _absf(_at(y, line, Int(down[line * cap + q]), n)))
        take_up = count == 0 or su >= sd
    for q in range(cap):  # the line's peaks
        if direction == CP_BOTH:
            dst[line * cap + q] = both[line * cap + q]
        elif take_up:
            dst[line * cap + q] = up[line * cap + q]
        else:
            dst[line * cap + q] = down[line * cap + q]


# ---------------------------------------------------------------- compare_annotations


@always_inline
def _count(row: IP32, cap: Int) -> Int:
    for q in range(cap):  # the row, up to its first -1
        if Int(row[q]) < 0:
            return q
    return cap


@always_inline
def _closest(ref: IP32, test: IP32, r: Int, start: Int, n_test: Int) -> Tuple[Int, Int]:
    """wfdb Comparitor._get_closest_samp_num: from test beat `start` on, the closest to reference beat r, stopping
    when the reference beat is first reached or passed."""
    var rs = Int(ref[r])
    var closest = start
    var best = abs(rs - Int(test[start]))
    for q in range(start, n_test):  # the test beats from `start`, ascending
        var diff = rs - Int(test[q])
        var ad = abs(diff)
        if ad < best:
            closest = q
            best = ad
        if diff <= 0:
            break
    return (closest, best)


@always_inline
def cmp_line_body(line: Int, ref_rows: IP32, ref_cap: Int, test_rows: IP32, test_cap: Int, window: Int,
                  matching: IP32, stats: W64, m: Int):
    """wfdb's Comparitor.compare on one line (module note): `matching` row = the matched test index of each
    reference beat or -1; the statistics, one block of m words each (stats[j * m + line]): tp, fp, fn, sensitivity,
    positive predictivity, false positive rate, mean |ref - test| and mean (ref - test) over the matches (samples)."""
    var ref = ref_rows + line * ref_cap
    var test = test_rows + line * test_cap
    var m_row = matching + line * ref_cap
    var n_ref = _count(ref, ref_cap)
    var n_test = _count(test, test_cap)
    for q in range(ref_cap):  # every reference beat starts unmatched
        m_row[q] = Int32(-1)
    var t = 0
    var r = 0
    while r < n_ref and t < n_test:  # the greedy matching (serial by nature: each match moves the test cursor)
        var c = _closest(ref, test, r, t, n_test)
        var closest = c[0]
        var diff = c[1]
        var closest_next = -1
        var diff_next = 0
        if r < n_ref - 1:
            var cn = _closest(ref, test, r + 1, t, n_test)
            closest_next = cn[0]
            diff_next = cn[1]
        if closest == closest_next:
            if diff_next < diff:
                # the contested test beat belongs to the next reference beat; take the one before it if free
                if closest != 0 and (r == 0 or closest - 1 != Int(m_row[r - 1])):
                    closest = closest - 1
                    diff = abs(Int(ref[r]) - Int(test[closest]))
                    if diff < window:
                        m_row[r] = Int32(closest)
                    t = closest + 1
            else:
                if diff < window:
                    m_row[r] = Int32(closest)
                t = closest + 1
        else:
            if diff < window:
                m_row[r] = Int32(closest)
            t = closest + 1
        r += 1
    var tp = 0
    var abs_sum = 0
    var signed_sum = 0
    for q in range(n_ref):  # the matched reference beats (integer sums: exact)
        var k = Int(m_row[q])
        if k >= 0:
            tp += 1
            var e = Int(ref[q]) - Int(test[k])
            abs_sum += abs(e)
            signed_sum += e
    stats[0 * m + line] = dfrom_int(tp)
    stats[1 * m + line] = dfrom_int(n_test - tp)
    stats[2 * m + line] = dfrom_int(n_ref - tp)
    stats[3 * m + line] = _ratio(tp, n_ref)
    stats[4 * m + line] = _ratio(tp, n_test)
    stats[5 * m + line] = _ratio(n_test - tp, n_test)
    stats[6 * m + line] = _ratio(abs_sum, tp)
    stats[7 * m + line] = _ratio(signed_sum, tp)


@always_inline
def _ratio(a: Int, b: Int) -> UInt64:
    """a / b as a binary64 word, NaN when b is 0 (correctly rounded on every column)."""
    if b == 0:
        return D64_NAN
    return ddiv(dfrom_int(a), dfrom_int(b))


# ---------------------------------------------------------------- RR and heart-rate variability


@always_inline
def rr_line_body(line: Int, beats: IP32, cap: Int, fs: UInt64, seconds: Bool, min_rr: UInt64, has_min: Bool,
                 max_rr: UInt64, has_max: Bool, rr: W64, counts: IP32):
    """wfdb.processing.calc_rr on one line: the successive differences of its beats, in samples or (`seconds`)
    divided by fs, those with rr < min_rr or rr > max_rr removed (wfdb's rule), left-aligned in row `line` (cap
    words, NaN after the last), their count into counts[line]. Binary64 words."""
    var row = beats + line * cap
    var dst = rr + line * cap
    var n_beats = _count(row, cap)
    for q in range(cap):  # the row starts empty
        dst[q] = D64_NAN
    var k = 0
    for q in range(1, n_beats):  # successive beats, in order
        var v = dfrom_int(Int(row[q]) - Int(row[q - 1]))
        if seconds:
            v = ddiv(v, fs)
        if has_min and dlt(v, min_rr):
            continue
        if has_max and dgt(v, max_rr):
            continue
        dst[k] = v
        k += 1
    counts[line] = Int32(k)


@always_inline
def mean_hr_line_body(line: Int, rr: W64, cap: Int, fs: UInt64, seconds: Bool, min_rr: UInt64, has_min: Bool,
                      max_rr: UInt64, has_max: Bool, dst: W64):
    """wfdb.processing.calc_mean_hr on one line's RR row (cap words, NaN after the last): the intervals with
    rr < min_rr or rr > max_rr dropped, then 60 / mean(RR in seconds); NaN with no RR left."""
    var k = 0
    var s = D64_ZERO
    for q in range(cap):  # the line's RR intervals, ascending, up to the first NaN
        var v = rr[line * cap + q]
        if not (dle(v, v)):
            break
        if has_min and dlt(v, min_rr):
            continue
        if has_max and dgt(v, max_rr):
            continue
        s = dadd(s, v)
        k += 1
    if k < 1:
        dst[line] = D64_NAN
        return
    var mean = ddiv(s, dfrom_int(k))
    if not seconds:
        mean = ddiv(mean, fs)
    dst[line] = ddiv(dfrom_int(60), mean)


@always_inline
def _rr_ms(row: IP32, q: Int, to_ms: UInt64) -> UInt64:
    """RR interval q (beats q - 1 .. q) in milliseconds."""
    return dmul(dfrom_int(Int(row[q]) - Int(row[q - 1])), to_ms)


@always_inline
def hrv_line_body(line: Int, beats: IP32, cap: Int, to_ms: UInt64, dst: W64, m: Int):
    """The time-domain heart-rate variability of one line (module note), in milliseconds (pNN50 in percent, the
    heart rate in beats per minute): HRV_WORDS measures [mean NN, SDNN, RMSSD, SDSD, pNN50, mean HR], one block of m
    binary64 words each (dst[j * m + line]), NaN where too few beats. `to_ms` = 1000 / fs. Every sum ascending."""
    var row = beats + line * cap
    var n_beats = _count(row, cap)
    for k in range(HRV_WORDS):  # the line's measures start undefined
        dst[k * m + line] = D64_NAN
    var n_rr = n_beats - 1
    if n_rr < 1:
        return
    var sum_rr = D64_ZERO
    for q in range(1, n_beats):  # the RR intervals, ascending
        sum_rr = dadd(sum_rr, _rr_ms(row, q, to_ms))
    var mean_rr = ddiv(sum_rr, dfrom_int(n_rr))
    dst[0 * m + line] = mean_rr
    dst[5 * m + line] = ddiv(dfrom_int(60000), mean_rr)
    if n_rr < 2:
        return
    var ss = D64_ZERO
    for q in range(1, n_beats):  # the deviations, ascending
        var e = dsub(_rr_ms(row, q, to_ms), mean_rr)
        ss = dadd(ss, dmul(e, e))
    dst[1 * m + line] = dsqrt(ddiv(ss, dfrom_int(n_rr - 1)))
    var n_d = n_rr - 1
    var sum_d = D64_ZERO
    var sum_d2 = D64_ZERO
    var over = 0
    var fifty = dfrom_int(50)
    for q in range(2, n_beats):  # the successive differences, ascending
        var dd = dsub(_rr_ms(row, q, to_ms), _rr_ms(row, q - 1, to_ms))
        sum_d = dadd(sum_d, dd)
        sum_d2 = dadd(sum_d2, dmul(dd, dd))
        if dgt(dabs(dd), fifty):
            over += 1
    dst[2 * m + line] = dsqrt(ddiv(sum_d2, dfrom_int(n_d)))
    dst[4 * m + line] = ddiv(dfrom_int(100 * over), dfrom_int(n_d))
    if n_d >= 2:
        var md = ddiv(sum_d, dfrom_int(n_d))
        var sv = D64_ZERO
        for q in range(2, n_beats):  # the successive differences' deviations, ascending
            var e = dsub(dsub(_rr_ms(row, q, to_ms), _rr_ms(row, q - 1, to_ms)), md)
            sv = dadd(sv, dmul(e, e))
        dst[3 * m + line] = dsqrt(ddiv(sv, dfrom_int(n_d - 1)))
