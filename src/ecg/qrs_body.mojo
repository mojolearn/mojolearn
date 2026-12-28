# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The ECG beat functions' arithmetic (lane NEW-BIOMED, 2026-12-06), written ONCE and called by the host column
(ecg/qrs.mojo, one line or one sample per task item) and the device column (ecg/qrs_device.mojo, one per thread).
Float32 words with the signal family's pins (signal/sig_body.mojo: every product `sig_mul`, never fused into an add;
every sum flushed by `ftz`), so the two columns write the same words; sample positions are integers.

THE LAYOUT: m lines (recordings or leads) of n samples, row-major (`line * n + t`); a padded index table holds each
line's indices left-aligned in its row of `cap` words, then -1 (the C form's batched spelling of wfdb's per-record
index arrays: an index is never negative, so -1 ends a row).

PAN-TOMPKINS (Pan J, Tompkins WJ. A real-time QRS detection algorithm. IEEE Trans Biomed Eng 32(3):230-236, 1985),
every window from fs (the paper's constants are times; nothing assumes 200 Hz):
  band-pass    5-15 Hz (lowcut / highcut), the signal family's Butterworth applied forward and backward
               (signal/sig_body.mojo `sosfiltfilt_line`). THE PAPER'S FORM DIFFERS HERE: its integer-coefficient
               low-pass and high-pass at 200 Hz are causal (a fixed delay); the zero-phase Butterworth has no delay at
               any fs, so beat positions need no delay correction
  derivative   d_t = ((2 f_{t+1} + f_{t+2}) - (f_{t-2} + 2 f_{t-1})) fs / 8, zero outside the line (the paper's
               five-point derivative, centred: no delay)
  squaring     s_t = d_t^2
  integration  w_t = (sum_{k = t - W/2}^{t + (W-1)/2} s_k) / W, W = round(0.150 fs), zero outside (numpy's
               convolve(..., 'same'): centred); each window summed ascending, so the words are the same on every column
THE DECISIONS (`pt_line_body`), the paper's section "Decision rules", both signal sets:
  candidates   the local maxima of w (w_{t-1} < w_t >= w_{t+1}); of two closer than the 200 ms refractory period the
               larger is kept, so no two decisions are closer than 200 ms
  learning     phase 1: the first two seconds set SPKI = max(w) / 3, NPKI = mean(w) / 2 and SPKF, NPKF likewise on
               |f|; phase 2: RR AVERAGE1 and 2 start at the second beat
  thresholds   THRESHOLD I1 = NPKI + 0.25 (SPKI - NPKI), I2 = 0.5 I1; F1, F2 likewise from SPKF, NPKF. A candidate
               is a QRS only when its integrator peak passes I1 AND its band-passed peak (largest |f| in the 150 ms
               window centred on it) passes F1; then SPKI = 0.125 PEAKI + 0.875 SPKI and SPKF likewise, else the
               noise levels NPKI, NPKF take the 0.125 update
  RR averages  RR AVERAGE1 = the mean of the eight most recent intervals; RR AVERAGE2 = the mean of the eight most
               recent intervals inside RR LOW LIMIT = 92 % and RR HIGH LIMIT = 116 % of RR AVERAGE2 (the first
               interval seeds it); integer sums, one pinned division
  irregular    when one of the eight most recent intervals is outside the limits, the first threshold of each set
               (I1, F1) is halved for the decision
  search-back  when no QRS came for RR MISSED LIMIT = 166 % of RR AVERAGE2, the largest integrator sample of the
               gap (200 ms after the last beat to 200 ms before the candidate) is a QRS when it passes I2 and its
               band-passed peak passes F2 and it is not a T wave (the rule below); SPKI = 0.25 PEAKI + 0.75 SPKI (and
               SPKF)
  T wave       a QRS candidate less than 360 ms after the previous QRS whose maximal slope (largest |d| in its 150 ms
               window) is under half the previous QRS's maximal slope is a T wave (a noise peak)
  the beat     the sample of largest |f| in the 150 ms window centred on the integrator's peak (the band-passed R
               peak; |f|, so a QRS of negative polarity is found too: wfdb's correct_peaks picks a direction afterwards)
DIFFERENCES FROM THE PAPER, each stated: the zero-phase band-pass above; candidates are the integrator's local maxima
over the whole line (the paper's real-time peak detector sees them in the same order); an irregular rhythm that stays
outside the limits for eight intervals re-seeds RR AVERAGE2 from AVERAGE1's intervals (the paper reads AVERAGE1 for
an irregular rhythm; without the re-seed AVERAGE2 could stay locked on a rate the rhythm has left). The candidates'
order, the RR history and the thresholds are SERIAL BY NATURE (each decision reads the previous ones): one line per
task item or device thread, the lines (recordings, leads) in parallel.

wfdb.processing.correct_peaks (`cp_smooth_point`, `cp_shift_point`, `cp_line_choose`): the signal less its moving
average (numpy convolve 'same' with ones(w) / w), each peak moved to the maximum (peak_dir 'up'), the minimum
('down'), the maximum of the absolute value ('both') or, 'compare', whichever of up and down has the larger mean
|signal| at the moved peaks; the window [max(0, i - r), min(i + r + 1, n)) as wfdb 6.x writes it (both ends of the
radius included; wfdb 4.x stopped one short and mis-shifted early peaks: fixed upstream).

wfdb.processing.compare_annotations (`cmp_line_body`, wfdb 6.x `Comparator.compare`): the greedy matching of each
reference beat to the closest test beat from the cursor on, a match when the distance is STRICTLY LESS than
window_width samples; a test beat closer to the next reference beat is left to it, and the current reference beat
then tries the test beat before it only when that one is after the last matched test beat (`last_matched_test_num`);
then tp = matched reference beats, fp = n_test - tp, fn = n_ref - tp, sensitivity = tp / (tp + fn) and positive
predictivity = tp / n_test (NaN on a zero denominator, as wfdb), the false positive rate fp / n_test (wfdb 3.x's
field; derived), and the timing error (mean |ref - test| and mean ref - test over the matches, in samples).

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
    return ftz(x[unsafe_offset=line * n + t])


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
    d[unsafe_offset=line * n + t] = sig_mul(_sub(right, left), scale)


@always_inline
def pt_square_point(d: SigPtr, s: SigPtr, line: Int, t: Int, n: Int):
    var v = ftz(d[unsafe_offset=line * n + t])
    s[unsafe_offset=line * n + t] = sig_mul(v, v)


@always_inline
def pt_integrate_point(s: SigPtr, w: SigPtr, line: Int, t: Int, n: Int, width: Int, inv_width: Float32):
    """The centred moving-window integration at t (module note): the window's sum ascending, times 1 / W."""
    var acc = Float32(0)
    for k in range(t - width // 2, t + (width - 1) // 2 + 1):  # the window, ascending
        acc = _add(acc, _at(s, line, k, n))
    w[unsafe_offset=line * n + t] = sig_mul(acc, inv_width)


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


#: Pan and Tompkins' RR history: the eight most recent intervals (RR AVERAGE1) and the eight most recent regular
#: ones (RR AVERAGE2)
comptime PT_RR_HISTORY = 8


@always_inline
def _thr(spk: Float32, npk: Float32) -> Float32:
    """THRESHOLD 1 = NPK + 0.25 (SPK - NPK) (Pan and Tompkins 1985, eqs. 15 and 20)."""
    return _add(npk, sig_mul(Float32(0.25), _sub(spk, npk)))


@always_inline
def _avg_rr(span: Int, count: Int) -> Float32:
    """The mean of `count` intervals whose integer sum is `span` (exact integers, one pinned division)."""
    return identical_div(Float32(span), Float32(count))


@always_inline
def _regular(rr: Int, avg2: Float32) -> Bool:
    """RR LOW LIMIT <= rr <= RR HIGH LIMIT: 92 and 116 percent of RR AVERAGE2."""
    var v = Float32(rr)
    return v >= sig_mul(Float32(0.92), avg2) and v <= sig_mul(Float32(1.16), avg2)


@always_inline
def pt_line_body(line: Int, n: Int, fs: Float32, f: SigPtr, d: SigPtr, w: SigPtr, beats: IP32, reg: IP32,
                 counts: IP32, cap: Int):
    """Pan-Tompkins' decisions on one line (module note, THE DECISIONS): the beats (band-passed R peaks) into row
    `line` of `beats` (cap words, -1 after the last), their count into counts[line]. `f` the band-passed line, `d` its
    derivative, `w` the integrator's output. `reg` is the line's workspace row of `cap` words (the regular RR intervals
    behind RR AVERAGE2). SERIAL BY NATURE: every decision reads the thresholds and RR history the previous ones
    left, so one line runs on one host task or device thread (the lines are the parallel units)."""
    var row = line * cap
    for k in range(cap):  # the row starts empty
        beats[unsafe_offset=row + k] = Int32(-1)
    # every window from fs (no 200 Hz constant): 200 ms refractory, 150 ms QRS window, 360 ms T-wave window, 2 s
    # learning phase
    # w95-census-c (2026-12-14): the window products pinned (`sig_mul`, as every product of this module); the
    # default build fused them into the + 0.5 on its own, NVIDIA in the kernel too (census sites k_pt_decide,
    # pt_detect_host's decide 4/0)
    var refractory = max(Int(sig_mul(fs, Float32(0.2)) + Float32(0.5)), 1)
    var half = Int(sig_mul(fs, Float32(0.15)) + Float32(0.5)) // 2
    var tw = Int(sig_mul(fs, Float32(0.36)) + Float32(0.5))
    var learn = min(max(Int(sig_mul(fs, Float32(2.0)) + Float32(0.5)), 1), n)
    # learning phase 1: the first two seconds (signal peak level a third of the maximum, noise level half the mean)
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
    var inv_learn = identical_div(Float32(1), Float32(learn))
    var spki = sig_mul(max_w, Float32(1.0 / 3.0))
    var npki = sig_mul(sig_mul(sum_w, inv_learn), Float32(0.5))
    var spkf = sig_mul(max_f, Float32(1.0 / 3.0))
    var npkf = sig_mul(sig_mul(sum_f, inv_learn), Float32(0.5))
    var thr_i1 = _thr(spki, npki)
    var thr_f1 = _thr(spkf, npkf)
    var n_beats = 0
    var n_reg = 0               # regular intervals in `reg`
    var irregular_run = 0       # consecutive intervals outside the RR limits
    var last_slope = Float32(0)  # the maximal |derivative| of the last beat's QRS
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
            # candidates closer than the refractory period: the larger is kept (no QRS within 200 ms of another)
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
        # ---- the decision of candidate `decide`: its integrator peak, its band-passed R peak and maximal slope
        var loc = decide
        var pk = _at(w, line, loc, n)
        var found = _peak_abs(f, line, loc - half, loc + half, n)
        var x_i = found[0]
        var y_i = found[1]
        var slope_i = _peak_abs(d, line, loc - half, loc + half, n)[1]
        # ---- the RR averages (beats are the history: their positions differ by exact integers)
        var avg1 = Float32(0)
        var avg2 = Float32(0)
        var irregular = False
        if n_beats >= 2:
            var k1 = min(PT_RR_HISTORY, n_beats - 1)
            avg1 = _avg_rr(Int(beats[unsafe_offset=row + n_beats - 1]) - Int(beats[unsafe_offset=row + n_beats - 1 - k1]), k1)
            if n_reg > 0:
                var k2 = min(PT_RR_HISTORY, n_reg)
                var s2 = 0
                for q in range(n_reg - k2, n_reg):  # the most recent regular intervals, ascending (integers)
                    s2 += Int(reg[unsafe_offset=row + q])
                avg2 = _avg_rr(s2, k2)
            else:
                avg2 = avg1
            # irregular heart rate: one of the eight most recent intervals outside the RR limits; then the first
            # threshold of each set is halved for this decision
            for q in range(n_beats - k1, n_beats):  # the most recent intervals, ascending
                if not _regular(Int(beats[unsafe_offset=row + q]) - Int(beats[unsafe_offset=row + q - 1]), avg2):
                    irregular = True
        # ---- search-back: no QRS for RR MISSED LIMIT = 166 percent of RR AVERAGE2: the largest integrator peak of the
        # gap above THRESHOLD I2, a beat when its band-passed peak is above THRESHOLD F2 (levels learned at 0.25)
        if n_beats >= 2:
            var last_b = Int(beats[unsafe_offset=row + n_beats - 1])
            if Float32(loc - last_b) >= sig_mul(Float32(1.66), avg2):
                var lo = last_b + refractory
                var hi = loc - refractory
                if hi >= lo:
                    var locs_temp = lo
                    var pks_temp = _at(w, line, lo, n)
                    for q in range(lo + 1, hi + 1):  # the gap, ascending (the first maximum wins)
                        var v = _at(w, line, q, n)
                        if v > pks_temp:
                            pks_temp = v
                            locs_temp = q
                    var back = _peak_abs(f, line, locs_temp - half, locs_temp + half, n)
                    var back_slope = _peak_abs(d, line, locs_temp - half, locs_temp + half, n)[1]
                    var thr_i2 = sig_mul(Float32(0.5), thr_i1)
                    var thr_f2 = sig_mul(Float32(0.5), thr_f1)
                    # native-fix3 (2026-12-09): the paper's T-wave identification holds for EVERY QRS identification
                    # whose RR interval is under 360 ms, the search-back's included (a waveform less than 360 ms after
                    # the previous QRS whose maximal slope is under half that QRS's is a T wave); the second reference,
                    # wfdb's XQRS, applies it in its back-search too (`_is_qrs(backsearch=True)` -> `_is_twave`). It
                    # was applied to the candidates only, so the largest integrator sample of a long gap after a beat
                    # (its T wave, which the same waveform as a candidate is refused for) could become a beat. The
                    # constants are the paper's (360 ms, one half), not chosen for any record. In principle a real QRS
                    # less than 360 ms after the previous one with under half its slope is now missed by the
                    # search-back as it already was by the candidate rule (sensitivity can only drop there; positive
                    # predictivity rises). Same words otherwise (the |d| scan the acceptance already made, moved
                    # before the test)
                    var t_wave = back[0] - last_b < tw and back_slope < sig_mul(Float32(0.5), last_slope)
                    if pks_temp > thr_i2 and back[1] > thr_f2 and back[0] > last_b and not t_wave and n_beats < cap:
                        var rr = back[0] - last_b
                        beats[unsafe_offset=row + n_beats] = Int32(back[0])
                        n_beats += 1
                        last_slope = back_slope
                        if (n_reg == 0 or _regular(rr, avg2)) and n_reg < cap:
                            reg[unsafe_offset=row + n_reg] = Int32(rr)
                            n_reg += 1
                            irregular_run = 0
                        else:
                            irregular_run += 1
                        spki = _ema(spki, pks_temp, Float32(0.75), Float32(0.25))
                        spkf = _ema(spkf, back[1], Float32(0.75), Float32(0.25))
                        thr_i1 = _thr(spki, npki)
                        thr_f1 = _thr(spkf, npkf)
        # ---- the candidate: a QRS when it passes THRESHOLD 1 on BOTH the integrated and the band-passed signal
        var use_i = sig_mul(Float32(0.5), thr_i1) if irregular else thr_i1
        var use_f = sig_mul(Float32(0.5), thr_f1) if irregular else thr_f1
        var is_beat = pk >= use_i and y_i >= use_f
        if is_beat and n_beats >= 1:
            var last_b = Int(beats[unsafe_offset=row + n_beats - 1])
            if x_i <= last_b:
                is_beat = False
            elif x_i - last_b < tw and slope_i < sig_mul(Float32(0.5), last_slope):
                # T-wave: within 360 ms of the previous QRS with less than half its maximal slope
                is_beat = False
        if is_beat and n_beats < cap:
            if n_beats >= 1:
                var rr = x_i - Int(beats[unsafe_offset=row + n_beats - 1])
                if (n_reg == 0 or _regular(rr, avg2)) and n_reg < cap:
                    reg[unsafe_offset=row + n_reg] = Int32(rr)
                    n_reg += 1
                    irregular_run = 0
                else:
                    irregular_run += 1
            beats[unsafe_offset=row + n_beats] = Int32(x_i)
            n_beats += 1
            last_slope = slope_i
            spki = _ema(spki, pk, Float32(0.875), Float32(0.125))
            spkf = _ema(spkf, y_i, Float32(0.875), Float32(0.125))
        else:
            npki = _ema(npki, pk, Float32(0.875), Float32(0.125))
            npkf = _ema(npkf, y_i, Float32(0.875), Float32(0.125))
        # a rhythm that stays outside the limits for eight intervals re-seeds RR AVERAGE2 from RR AVERAGE1's
        # intervals (the paper reads RR AVERAGE1 for an irregular rhythm; without this the regular list could lock on
        # an interval the rhythm has left)
        if irregular_run >= PT_RR_HISTORY and n_beats >= PT_RR_HISTORY + 1 and n_reg + PT_RR_HISTORY <= cap:
            for q in range(n_beats - PT_RR_HISTORY, n_beats):  # the eight most recent intervals, ascending
                reg[unsafe_offset=row + n_reg] = Int32(Int(beats[unsafe_offset=row + q]) - Int(beats[unsafe_offset=row + q - 1]))
                n_reg += 1
            irregular_run = 0
        thr_i1 = _thr(spki, npki)
        thr_f1 = _thr(spkf, npkf)
    counts[unsafe_offset=line] = Int32(n_beats)


# ---------------------------------------------------------------- correct_peaks


@always_inline
def cp_smooth_point(x: SigPtr, y: SigPtr, line: Int, t: Int, n: Int, width: Int, inv_width: Float32):
    """The signal less its moving average at t (numpy convolve 'same' with ones(w) / w; the window ascending)."""
    var acc = Float32(0)
    for k in range(t - width // 2, t + (width - 1) // 2 + 1):  # the window, ascending
        acc = _add(acc, _at(x, line, k, n))
    y[unsafe_offset=line * n + t] = _sub(_at(x, line, t, n), sig_mul(acc, inv_width))


@always_inline
def cp_shift_point(y: SigPtr, peaks: IP32, line: Int, q: Int, cap: Int, n: Int, radius: Int, up: IP32,
                   down: IP32, both: IP32):
    """Peak q of line `line` moved up, down and by |y| (wfdb 6.x `shift_peaks`, each direction): the window
    sig[max(0, ind - r) : min(ind + r + 1, n)] (both ends of the radius included), the first argmax / argmin in it;
    wfdb's early-peak adjustment (a window clipped at 0) makes every result window start + offset. The window is never
    empty (the entry refuses ind - r >= n, numpy's empty argmax)."""
    var ind = Int(peaks[unsafe_offset=line * cap + q])
    if ind < 0:
        up[unsafe_offset=line * cap + q] = Int32(-1)
        down[unsafe_offset=line * cap + q] = Int32(-1)
        both[unsafe_offset=line * cap + q] = Int32(-1)
        return
    var a = max(0, ind - radius)
    var b = min(ind + radius + 1, n)
    var hi_i = a
    var lo_i = a
    var ab_i = a
    var hv = _at(y, line, a, n)
    var lv = hv
    var av = _absf(hv)
    for t in range(a + 1, b):  # the window [a, b), ascending (numpy's first argmax / argmin)
        var v = _at(y, line, t, n)
        if v > hv:
            hv = v
            hi_i = t
        if v < lv:
            lv = v
            lo_i = t
        if _absf(v) > av:
            av = _absf(v)
            ab_i = t
    up[unsafe_offset=line * cap + q] = Int32(hi_i)
    down[unsafe_offset=line * cap + q] = Int32(lo_i)
    both[unsafe_offset=line * cap + q] = Int32(ab_i)


@always_inline
def cp_line_choose(y: SigPtr, peaks: IP32, line: Int, cap: Int, n: Int, direction: Int, up: IP32, down: IP32,
                   both: IP32, dst: IP32):
    """The line's corrected peaks in the requested direction; 'compare' takes up when mean |y| at the up-moved peaks
    is at least that at the down-moved ones (wfdb: up_dist >= down_dist; the common count cancels, so the sums are
    compared). Every moved index lies in the line."""
    var take_up = direction == CP_UP
    if direction == CP_COMPARE:
        var su = Float32(0)
        var sd = Float32(0)
        var count = _count(peaks.unsafe_offset(line * cap), cap)
        for q in range(count):  # the line's peaks, in order (a fixed fold)
            su = _add(su, _absf(_at(y, line, Int(up[unsafe_offset=line * cap + q]), n)))
            sd = _add(sd, _absf(_at(y, line, Int(down[unsafe_offset=line * cap + q]), n)))
        take_up = count == 0 or su >= sd
    for q in range(cap):  # the line's peaks
        if direction == CP_BOTH:
            dst[unsafe_offset=line * cap + q] = both[unsafe_offset=line * cap + q]
        elif take_up:
            dst[unsafe_offset=line * cap + q] = up[unsafe_offset=line * cap + q]
        else:
            dst[unsafe_offset=line * cap + q] = down[unsafe_offset=line * cap + q]


# ---------------------------------------------------------------- the admission of an index table


@always_inline
def index_line_refused(rows: IP32, line: Int, cap: Int, limit: Int, monotone: Bool) -> Bool:
    """Whether line `line` of an index table (`cap` words a line, up to its first -1) breaks its rule: with `monotone` an
    index below the one before it, with `limit` >= 0 an index not below `limit`. One body: ecg/qrs.mojo
    `ecg_rows_check` on the host, ecg/qrs_device.mojo `rows_refused_device` over a table lent on the device."""
    for q in range(cap):  # the line's indices, up to its first -1
        var v = Int(rows[unsafe_offset=line * cap + q])
        if v < 0:
            return False
        if (monotone and q > 0 and v < Int(rows[unsafe_offset=line * cap + q - 1])) or (limit >= 0 and v >= limit):
            return True
    return False


# ---------------------------------------------------------------- compare_annotations


@always_inline
def _count(row: IP32, cap: Int) -> Int:
    for q in range(cap):  # the row, up to its first -1
        if Int(row[unsafe_offset=q]) < 0:
            return q
    return cap


@always_inline
def _closest(ref_i: IP32, test: IP32, r: Int, start: Int, n_test: Int) -> Tuple[Int, Int]:
    """wfdb Comparitor._get_closest_samp_num: from test beat `start` on, the closest to reference beat r, stopping
    when the reference beat is first reached or passed."""
    var rs = Int(ref_i[unsafe_offset=r])
    var closest = start
    var best = abs(rs - Int(test[unsafe_offset=start]))
    for q in range(start, n_test):  # the test beats from `start`, ascending
        var diff = rs - Int(test[unsafe_offset=q])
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
    var ref_i = ref_rows.unsafe_offset(line * ref_cap)
    var test = test_rows.unsafe_offset(line * test_cap)
    var m_row = matching.unsafe_offset(line * ref_cap)
    var n_ref = _count(ref_i, ref_cap)
    var n_test = _count(test, test_cap)
    for q in range(ref_cap):  # every reference beat starts unmatched
        m_row[unsafe_offset=q] = Int32(-1)
    var t = 0
    var r = 0
    var last_matched = -1
    while r < n_ref and t < n_test:  # the greedy matching (serial by nature: each match moves the test cursor)
        var c = _closest(ref_i, test, r, t, n_test)
        var closest = c[0]
        var diff = c[1]
        var closest_next = -1
        var diff_next = 0
        if r < n_ref - 1:
            var cn = _closest(ref_i, test, r + 1, t, n_test)
            closest_next = cn[0]
            diff_next = cn[1]
        if closest == closest_next and diff_next < diff:
            # the contested test beat belongs to the next reference beat; the one before it, if not yet matched
            if closest - 1 > last_matched:
                closest = closest - 1
                diff = abs(Int(ref_i[unsafe_offset=r]) - Int(test[unsafe_offset=closest]))
                if diff < window:
                    m_row[unsafe_offset=r] = Int32(closest)
                    last_matched = closest
                t = closest + 1
        else:
            if diff < window:
                m_row[unsafe_offset=r] = Int32(closest)
                last_matched = closest
            t = closest + 1
        r += 1
    var tp = 0
    var abs_sum = 0
    var signed_sum = 0
    for q in range(n_ref):  # the matched reference beats (integer sums: exact)
        var k = Int(m_row[unsafe_offset=q])
        if k >= 0:
            tp += 1
            var e = Int(ref_i[unsafe_offset=q]) - Int(test[unsafe_offset=k])
            abs_sum += abs(e)
            signed_sum += e
    stats[unsafe_offset=0 * m + line] = dfrom_int(tp)
    stats[unsafe_offset=1 * m + line] = dfrom_int(n_test - tp)
    stats[unsafe_offset=2 * m + line] = dfrom_int(n_ref - tp)
    stats[unsafe_offset=3 * m + line] = _ratio(tp, n_ref)
    stats[unsafe_offset=4 * m + line] = _ratio(tp, n_test)
    stats[unsafe_offset=5 * m + line] = _ratio(n_test - tp, n_test)
    stats[unsafe_offset=6 * m + line] = _ratio(abs_sum, tp)
    stats[unsafe_offset=7 * m + line] = _ratio(signed_sum, tp)


@always_inline
def _ratio(a: Int, b: Int) -> UInt64:
    """a / b as a binary64 word, NaN when b is 0 (correctly rounded on every column)."""
    if b == 0:
        return D64_NAN
    return ddiv(dfrom_int(a), dfrom_int(b))


# ---------------------------------------------------------------- RR and heart-rate variability


@always_inline
def _count_places(row: W64, cap: Int) -> Int:
    """`_count` on binary64 words: the beats before the first negative (or NaN) one."""
    for q in range(cap):
        if not dle(D64_ZERO, row[unsafe_offset=q]):
            return q
    return cap


@always_inline
def rr_line_body[T: DType, TO_SAMPLES: Bool](
    line: Int, beats: MutPointer[Scalar[T], MutAnyOrigin], cap: Int, fs: UInt64, seconds: Bool, min_rr: UInt64,
    has_min: Bool, max_rr: UInt64, has_max: Bool, rr: W64, counts: IP32,
):
    """wfdb.processing.calc_rr on one line: the successive differences of its beats (T int32, or uint64: the
    binary64 words of beats in seconds or in fractions of a sample, lane w777), as they are, divided by fs
    (`seconds`: samples into seconds) or times fs (TO_SAMPLES: seconds into samples), only those with rr > min_rr
    and rr < max_rr kept (wfdb's `rr[rr > min_rr]`, `rr[rr < max_rr]`: both bounds exclusive), left-aligned in row `line` (cap words, NaN after the last), their count into
    counts[line]. Binary64 words."""
    var row = beats.unsafe_offset(line * cap)
    var dst = rr.unsafe_offset(line * cap)
    var n_beats: Int
    comptime if T == DType.int32:
        n_beats = _count(rebind[IP32](row), cap)
    else:
        n_beats = _count_places(rebind[W64](row), cap)
    for q in range(cap):  # the row starts empty
        dst[unsafe_offset=q] = D64_NAN
    var k = 0
    for q in range(1, n_beats):  # successive beats, in order
        var v: UInt64
        comptime if T == DType.int32:
            v = dfrom_int(Int(row[unsafe_offset=q]) - Int(row[unsafe_offset=q - 1]))
        else:
            v = dsub(rebind[UInt64](row[unsafe_offset=q]), rebind[UInt64](row[unsafe_offset=q - 1]))
        comptime if TO_SAMPLES:
            v = dmul(v, fs)
        if seconds:
            v = ddiv(v, fs)
        if has_min and not dgt(v, min_rr):
            continue
        if has_max and not dlt(v, max_rr):
            continue
        dst[unsafe_offset=k] = v
        k += 1
    counts[unsafe_offset=line] = Int32(k)


@always_inline
def mean_hr_line_body(line: Int, rr: W64, cap: Int, fs: UInt64, seconds: Bool, min_rr: UInt64, has_min: Bool,
                      max_rr: UInt64, has_max: Bool, dst: W64):
    """wfdb.processing.calc_mean_hr on one line's RR row (cap words, NaN after the last): only rr > min_rr and
    rr < max_rr kept (both exclusive, as calc_rr), then 60 / mean(rr), times fs when rr_units is 'samples' (wfdb's
    order of operations); 0 when no interval is left (wfdb returns 0, not NaN)."""
    var k = 0
    var s = D64_ZERO
    for q in range(cap):  # the line's RR intervals, ascending, up to the first NaN
        var v = rr[unsafe_offset=line * cap + q]
        if not (dle(v, v)):
            break
        if has_min and not dgt(v, min_rr):
            continue
        if has_max and not dlt(v, max_rr):
            continue
        s = dadd(s, v)
        k += 1
    if k < 1:
        dst[unsafe_offset=line] = D64_ZERO
        return
    var hr = ddiv(dfrom_int(60), ddiv(s, dfrom_int(k)))
    if not seconds:
        hr = dmul(hr, fs)
    dst[unsafe_offset=line] = hr


@always_inline
def _rr_ms(row: IP32, q: Int, to_ms: UInt64) -> UInt64:
    """RR interval q (beats q - 1 .. q) in milliseconds."""
    return dmul(dfrom_int(Int(row[unsafe_offset=q]) - Int(row[unsafe_offset=q - 1])), to_ms)


@always_inline
def hrv_line_body(line: Int, beats: IP32, cap: Int, to_ms: UInt64, dst: W64, m: Int):
    """The time-domain heart-rate variability of one line (module note), in milliseconds (pNN50 in percent, the
    heart rate in beats per minute): HRV_WORDS measures [mean NN, SDNN, RMSSD, SDSD, pNN50, mean HR], one block of m
    binary64 words each (dst[j * m + line]), NaN where too few beats. `to_ms` = 1000 / fs. Every sum ascending."""
    var row = beats.unsafe_offset(line * cap)
    var n_beats = _count(row, cap)
    for k in range(HRV_WORDS):  # the line's measures start undefined
        dst[unsafe_offset=k * m + line] = D64_NAN
    var n_rr = n_beats - 1
    if n_rr < 1:
        return
    var sum_rr = D64_ZERO
    for q in range(1, n_beats):  # the RR intervals, ascending
        sum_rr = dadd(sum_rr, _rr_ms(row, q, to_ms))
    var mean_rr = ddiv(sum_rr, dfrom_int(n_rr))
    dst[unsafe_offset=0 * m + line] = mean_rr
    dst[unsafe_offset=5 * m + line] = ddiv(dfrom_int(60000), mean_rr)
    if n_rr < 2:
        return
    var ss = D64_ZERO
    for q in range(1, n_beats):  # the deviations, ascending
        var e = dsub(_rr_ms(row, q, to_ms), mean_rr)
        ss = dadd(ss, dmul(e, e))
    dst[unsafe_offset=1 * m + line] = dsqrt(ddiv(ss, dfrom_int(n_rr - 1)))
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
    dst[unsafe_offset=2 * m + line] = dsqrt(ddiv(sum_d2, dfrom_int(n_d)))
    dst[unsafe_offset=4 * m + line] = ddiv(dfrom_int(100 * over), dfrom_int(n_d))
    if n_d >= 2:
        var md = ddiv(sum_d, dfrom_int(n_d))
        var sv = D64_ZERO
        for q in range(2, n_beats):  # the successive differences' deviations, ascending
            var e = dsub(dsub(_rr_ms(row, q, to_ms), _rr_ms(row, q - 1, to_ms)), md)
            sv = dadd(sv, dmul(e, e))
        dst[unsafe_offset=3 * m + line] = dsqrt(ddiv(sv, dfrom_int(n_d - 1)))
