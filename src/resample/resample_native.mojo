# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The resample binding's typed operations table ("mojolearn.resample.v1"), device
image (lane dw-decomp, 2026-11-21). Seven operations with addresses, integer
words and Float64 scalars, carried by the shared native descriptor transport
(core/native_descriptor_abi.mojo), so the public door
(bindings/linalg_ops_resample_door.mojo) calls no Python entry: it hands two
List[Int] and one List[Float64] to the table with the GIL released.
Typed Mojo only, no Python import. Each body is the former Python entry of
bindings/_mojolearn_resample.mojo (`*_binding`, deleted) with the same count checks and
refusals in the same order and words, then the same `_*_run` call; the words
are split by kind (the float parameters travel in the scalar span). The
kernels are untouched. This file reads no experiment define.

    op  operation            addresses                              ints                                   floats
    0   bootstrap            x, distribution, sorted, scalars,      n, d, statistic, n_resamples, seed,    confidence_level,
                             prior (0: none)                        method, alternative, r_first, x_slot,  q_or_prop
                                                                    n_prior
    1   bootstrap_unpaired   x, y, distribution, sorted, scalars,   n_x, n_y, n_resamples, seed, method,   confidence_level
                             prior (0: none)                        alternative, r_first, x_slot, y_slot,
                                                                    n_prior
    2   permutation_test     x, y, null, scalars                    n_x, n_y, statistic, n_resamples,
                                                                    seed, alternative, r_first, x_slot,    q_or_prop
                                                                    y_slot, exact (0: sampled), batch
    3   permutation_samples  x, y, null, scalars                    n, n_y, n_resamples, seed,
                                                                    alternative, r_first, x_slot, y_slot,  q_or_prop
                                                                    exact (0: sampled), batch, statistic,
                                                                    split (1: pearson 'independent')
    4   resample_indices     idx                                    n, n_samples, replace, seed (and 1: idx is
                                                                    device memory)
    5   monte_carlo          lower, upper, scalars                  f_id, n_samples, seed, i_first
    6   numeric mode         (none)                                 (none)                                 returns NUMERIC_* code
    7   store route          (none)                                 (none)                                 returns the store's
                                                                                                           route word, -1 none
    8   resample_rows        idx (0: not wanted), then per array    n, n_samples, replace, seed, then per
                             its source and its output              array its row words (0: not gathered
                                                                    here) and its store slot (-1: none)
    9   store slot           words, kept word                       scope, pin, count                      returns the slot
    10  lent slot            words on the device                    count, or 0 (no address): the end      returns the slot
                                                                    of the slot in the second int
    11  drawn_rows           op 8's idx, the n binary64 weights     n, n_samples, mode (2: weights, 4:
                             or int32 class codes, then per array   classes, 5: with replacement), seed,
                             as op 8                                the classes, then per array as op 8
    12  a program's          program_statistic.mojo               program_bootstrap's words              confidence_level
        bootstrap            program_bootstrap's words
    13  a program's          program_statistic.mojo                 program_permutation's words
        permutation test     program_permutation's words
    14  lent rows            source,destination                    resample/lent_rows.mojo's own words

SAMPLES ON THE DEVICE (lane w1280): ops 0 to 3 take one int more, 1, of a call whose samples lie there: every array address
(the prior's and the distributions' too) is then a device address, each sample is in its slot, and what the scalars are made
of is all that comes home.

LENT ARRAYS (lane w923): op 10 makes a slot over an array that lies on the device, on the session's queue
(core/device_store.mojo `lend`: no copy), for op 8; with count 0 it ends the slot once op 8 has returned.

RESIDENT FORMS (lane gd-rf-resample, 2026-11-25): inside a `resident()` scope the door keeps each input array
once in this image's store (resample/resample_store.mojo, reached through `resample_store_v1`; op 7 says whether
the image has one and gives its scope route word) and hands the input's slot id in the ints above (x_slot, y_slot;
-1 outside a scope, where the input is uploaded).

LANE w602 (2026-12-22, task T2): ops 0 and 1 take bootstrap_result's distribution (the prior: `n_prior` float32 words,
the first values of the distributions, which then hold n_prior + n_resamples; n_resamples may be 0); ops 2 and 3
take SciPy's exact test (`exact` > 0: every distinct rearrangement once, n_resamples equal to it, no seed read, the
p-value without the +1). One form each: the function entry (resample/fn_entry.mojo) is the only caller.
"""
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report, native_descriptor_entry
from core.hostptr import i32_ptr
from checks.numerics import GLOBAL_NUMERIC_MODE
from resample.monte_carlo_request import MonteCarloRequest
from resample.mojolearn_resample_run import (
    _f32_ptr,
    _f64_ptr,
    _bootstrap_run,
    _bootstrap_unpaired_run,
    _permutation_run,
    _permutation_samples_run,
    _mc_run,
)
from resample.program_statistic import program_bootstrap, program_permutation
from resample.program_statistic_device import StatisticDevice
from resample.drawn_rows import drawn_rows_device
from resample.lent_rows import lent_rows
from resample.lent_words import RS_OP_LENT_ROWS
from resample.estimator import (
    resample_indices_replace_into, resample_indices_permute_into, resample_indices_there, resample_rows_device,
)
from resample.resample_store import (
    resample_store_route, resample_store_v1, RESAMPLE_STORE, RESAMPLE_STORE_PREFIX, resample_store_ctx,
)
from core.scope_store_slot import ScopeInput, scope_store_slot, scope_store_ref  # lane doors-device (P1)

#: op 9: the resident store slot (lane doors-device); 10: a lent slot (w923); 11: drawn rows; 12, 13: a program's bootstrap and
#: permutation test (lane w1287: resample/program_statistic.mojo has their words); 14: the lent rows (lane w1280)
comptime RESAMPLE_NATIVE_OPERATION_COUNT = 15


def _resample_bootstrap(a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    # lane w602 (T2): the fifth address is bootstrap_result's distribution (0: none), the tenth int its count
    if len(a) != 5:
        raise Error(
            "bootstrap: addrs must contain 5 addresses (x, distribution_out,"
            + " sorted_out, scalars_out, prior), got "
            + String(len(a))
        )
    # p[8] the store slot of x (-1: none, module note), p[9] the prior's count; lane w602a: p[10] SciPy's batch
    # (0: None), the sort path's chunk bound
    if (len(p) != 11 and len(p) != 12) or len(f) != 2:
        raise Error(
            "bootstrap: params must contain 13 values (n, d, statistic,"
            + " n_resamples, seed, method, alternative, r_first, x_slot, n_prior,"
            + " batch, confidence_level, q_or_prop), got "
            + String(len(p) + len(f))
        )
    var xp = _f32_ptr(a[0])
    var dp = _f32_ptr(a[1])
    var sdp = _f32_ptr(a[2])
    var sp = _f64_ptr(a[3])
    var n = p[0]
    var d = p[1]
    var statistic = p[2]
    var n_resamples = p[3]
    var seed = UInt64(p[4])
    var method = p[5]
    var alternative = p[6]
    var r_first = p[7]
    var confidence_level = Float32(f[0])
    var q_or_prop = Float32(f[1])
    _bootstrap_run(
        xp, n, d, statistic, n_resamples, seed, method, confidence_level,
        alternative, q_or_prop, r_first, dp, sdp, sp, p[8], a[4], p[9], p[10], len(p) == 12,
    )
    return 0


def _resample_bootstrap_unpaired(a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    # lane w602 (T2): the sixth address is bootstrap_result's distribution (0: none), the tenth int its count
    if len(a) != 6:
        raise Error(
            "bootstrap(paired=False): addrs must contain 6 addresses (x, y,"
            + " distribution_out, sorted_out, scalars_out, prior), got " + String(len(a))
        )
    # p[7] / p[8] the store slots of x / y (-1: none, module note), p[9] the prior's count; lane w602a: p[10] SciPy's
    # batch, unread on the device: each replicate is one block over the samples in place (two means), nothing is
    # materialised per replicate, so any batch holds
    # p[11] the statistic ('diff_means' or 'pearson')
    if (len(p) != 12 and len(p) != 13) or len(f) != 1:
        raise Error(
            "bootstrap(paired=False): params must contain 13 values (n_x, n_y,"
            + " n_resamples, seed, method, alternative, r_first, x_slot, y_slot,"
            + " n_prior, batch, statistic, confidence_level), got " + String(len(p) + len(f))
        )
    var dp = _f32_ptr(a[2])
    var sdp = _f32_ptr(a[3])
    var sp = _f64_ptr(a[4])
    var n_x = p[0]
    var n_y = p[1]
    var n_resamples = p[2]
    var seed = UInt64(p[3])
    var method = p[4]
    var alternative = p[5]
    var r_first = p[6]
    var confidence_level = Float32(f[0])
    var xp = _f32_ptr(a[0])
    var yp = _f32_ptr(a[1])
    _bootstrap_unpaired_run(
        xp, n_x, yp, n_y, n_resamples, seed, method, confidence_level,
        alternative, r_first, dp, sdp, sp, p[7], p[8], a[5], p[9], p[11], len(p) == 13,
    )
    return 0


def _resample_permutation_test(a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    if len(a) != 4:
        raise Error(
            "permutation_test: addrs must contain 4 addresses (x, y,"
            + " null_out, scalars_out), got "
            + String(len(a))
        )
    # p[7] / p[8] the store slots of x / y (-1: none, module note); lane w602 (T2): p[9] the exact test's count
    # (0: sampled), which n_resamples then equals; lane w602a: p[10] SciPy's batch, unread on the device: one block per
    # rearrangement reads the pooled sample in place (nothing materialised per rearrangement), so any batch holds
    # lane w777: f[0] the order statistics' parameter (q_or_prop)
    if (len(p) != 11 and len(p) != 12) or len(f) != 1:
        raise Error(
            "permutation_test: params must contain 12 values (n_x, n_y,"
            + " statistic, n_resamples, seed, alternative, r_first, x_slot, y_slot, exact, batch, q_or_prop), got "
            + String(len(p) + len(f))
        )
    var n_x = p[0]
    var n_y = p[1]
    var statistic = p[2]
    var n_resamples = p[3]
    var seed = UInt64(p[4])
    var alternative = p[5]
    var r_first = p[6]
    if n_x <= 0 or n_y <= 0:
        raise Error(
            "permutation_test: both samples must be non-empty; got n_x="
            + String(n_x)
            + " n_y="
            + String(n_y)
        )
    var xp = _f32_ptr(a[0])
    var yp = _f32_ptr(a[1])
    var np_ = _f32_ptr(a[2])
    var sp = _f64_ptr(a[3])
    _permutation_run(
        xp, n_x, yp, n_y, statistic, n_resamples, seed, alternative, r_first, np_, sp, p[7], p[8], p[9],
        Float32(f[0]), len(p) == 12,
    )
    return 0


def _resample_permutation_samples(a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    # p[6] / p[7] the store slots of x / y (-1: none, module note); lane w602 (T2): p[8] the exact test's count;
    # lane w602a: p[9] SciPy's batch, unread on the device (one block per arrangement over the pairs in place)
    # lane w782: p[10] the statistic, p[11] 1 for pearson's 'independent' null, f[0] the order statistics' parameter
    # (q_or_prop)
    if len(a) != 4 or (len(p) != 12 and len(p) != 13) or len(f) != 1:
        raise Error(
            "permutation_test(samples): addrs must hold 4 addresses and params 13 values (n, n_y,"
            + " n_resamples, seed, alternative, r_first, x_slot, y_slot, exact, batch, statistic, split, q_or_prop)"
        )
    var np_ = _f32_ptr(a[2])
    var sp = _f64_ptr(a[3])
    var n = p[0]
    var n_y = p[1]
    var n_resamples = p[2]
    var seed = UInt64(p[3])
    var alternative = p[4]
    var r_first = p[5]
    var xp = _f32_ptr(a[0])
    # one sample (n_y == 0): y is unread and its address may be anything
    var yp = _f32_ptr(a[1]) if n_y > 0 else xp
    var y_slot = p[7] if n_y > 0 else -1
    _permutation_samples_run(
        xp, n, yp, n_y, n_resamples, seed, alternative, r_first, np_, sp, p[6], y_slot, p[8], p[10], Float32(f[0]),
        p[11] != 0, len(p) == 13,
    )
    return 0


def _resample_resample_indices(a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    # a fifth int: the address is device memory on the session's queue, and the indices stay there (lane w1327)
    if len(a) != 1 or (len(p) != 4 and len(p) != 5) or len(f) != 0:
        raise Error("resample: addrs must hold 1 address and params 4 values (n, n_samples, replace, seed)")
    if len(p) == 5:
        resample_indices_there(p[0], p[1], p[2] != 0, UInt64(p[3]), a[0])
        return 0
    var dst = i32_ptr(a[0])
    var n = p[0]
    var count = p[1]
    var replace = p[2] != 0
    var seed = UInt64(p[3])
    # lane ne2-b-rounds (N053): both arms write the caller's int32 buffer
    # directly on every tier (`*_into`: one device-to-host copy for replace;
    # for replace=False the device sorts the keys (lane vdf-misc3) and the
    # first n_samples positions come home in one copy). The same integers as
    # `resample_indices_host`.
    if replace:
        resample_indices_replace_into(n, count, seed, dst)
    else:
        resample_indices_permute_into(n, count, seed, dst)
    return 0


def _resample_rows(a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    """Operation 8 (lane gd-rf-resample, 2026-11-25): `resample(*arrays)`'s
    rows drawn and gathered on the device (resample/estimator.mojo
    `resample_rows_device`) into the caller's outputs; the row numbers into
    a[0] when it is not 0 (the door gathers an array the device cannot hold
    with them). A store slot (inside a `resident()` scope) is read in place.
    Returns 1."""
    var k = (len(a) - 1) // 2
    if k < 1 or len(a) != 2 * k + 1 or len(p) != 4 + 2 * k or len(f) != 0:
        raise Error("resample: rows addrs must hold idx and a source and an output per array, params"
                    + " n, n_samples, replace, seed and two words per array")
    var srcs = List[Int](capacity=k)
    var dsts = List[Int](capacity=k)
    var words = List[Int](capacity=k)
    var slots = List[Int](capacity=k)
    for j in range(k):  # small-loop(k: the arrays passed to resample, a handful): addresses and widths, no row data
        srcs.append(a[1 + 2 * j])
        dsts.append(a[2 + 2 * j])
        words.append(p[4 + 2 * j])
        slots.append(p[5 + 2 * j])
    resample_rows_device(p[0], p[1], p[2] != 0, UInt64(p[3]), a[0], srcs, dsts, words, slots)
    return 1


def _drawn_rows(a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    """Operation 11: operation 8 of rows drawn by weights or by classes (resample/drawn_rows.mojo). Returns 1."""
    var k = (len(a) - 2) // 2
    if k < 1 or len(a) != 2 * k + 2 or len(p) != 5 + 2 * k or len(f) != 0:
        raise Error("resample: drawn rows addrs must hold idx, the weights or codes and a source and an output per array,"
                    + " params n, n_samples, mode, seed, classes and two words per array")
    var srcs = List[Int](capacity=k)
    var dsts = List[Int](capacity=k)
    var words = List[Int](capacity=k)
    var slots = List[Int](capacity=k)
    for j in range(k):  # small-loop(k: the arrays passed to resample, a handful): addresses and widths, no row data
        srcs.append(a[2 + 2 * j])
        dsts.append(a[3 + 2 * j])
        words.append(p[5 + 2 * j])
        slots.append(p[6 + 2 * j])
    drawn_rows_device(p[0], p[1], p[2], UInt64(p[3]), p[4], a[1], a[0], srcs, dsts, words, slots)
    return 1


def _resample_monte_carlo(a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    var r = MonteCarloRequest(a, p, f)
    _mc_run(r.f_id, r.lower, r.upper, r.n_samples, r.seed, r.i_first, r.scalars_out)
    return 0


def resample_native_operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    if op == 0:
        return _resample_bootstrap(a, p, f)
    if op == 1:
        return _resample_bootstrap_unpaired(a, p, f)
    if op == 2:
        return _resample_permutation_test(a, p, f)
    if op == 3:
        return _resample_permutation_samples(a, p, f)
    if op == 4:
        return _resample_resample_indices(a, p, f)
    if op == 5:
        return _resample_monte_carlo(a, p, f)
    if op == 6:
        if len(a) != 0 or len(p) != 0 or len(f) != 0:
            raise Error("resample native ABI: metadata takes no descriptors")
        return GLOBAL_NUMERIC_MODE
    if op == 7:
        if len(a) != 0 or len(p) != 0 or len(f) != 0:
            raise Error("resample native ABI: metadata takes no descriptors")
        return resample_store_route()
    if op == 8:
        return _resample_rows(a, p, f)
    if op == 9:
        return _resample_store_slot(a, p, f)
    if op == 10:
        if len(a) != 1 or len(p) != 2 or len(f) != 0:
            raise Error("resample native ABI: the lent slot takes [words] and [count, slot]")
        if p[0] > 0:
            return RESAMPLE_STORE.get_or_create_ptr()[].lend(resample_store_ctx(), a[0], p[0])
        RESAMPLE_STORE.get_or_create_ptr()[].lent_back(resample_store_ctx(), p[1])
        return 0
    if op == 11:
        return _drawn_rows(a, p, f)
    if op == 12:
        return program_bootstrap[StatisticDevice](a, p, f)
    if op == 13:
        return program_permutation[StatisticDevice](a, p, f)
    if op == RS_OP_LENT_ROWS:
        return lent_rows(a, p, f)
    raise Error("resample native ABI: unknown operation")


def _resample_store_slot(a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    """Operation 9 (lane doors-device, P1; was the Python door's own scope put, bindings/arena_cache_run.mojo
    `arena_scope_store_put` with prefix `RESAMPLE_STORE_PREFIX`): the slot of this image's resident store holding the
    host words at a[0] (p[2] 4-byte words) in the calling thread's resident scope p[0] (found, or put once with the
    pin token p[1]; the kept word at a[1] set to 1 when the cache took it: core/scope_store_slot.mojo). The function
    entry (resample/fn_entry.mojo) hands the slot to operations 0 and 8, which read it in place. -1: this image keeps
    nothing resident (no GPU vendor). Once per input per call."""
    if len(a) != 2 or len(p) != 3 or len(f) != 0:
        raise Error("resample native ABI: the store slot takes [words, kept] addresses and [scope, pin, count]")
    var route = resample_store_route()
    if route < 0:
        return -1
    var store = scope_store_ref(resample_store_v1, Int(GLOBAL_NUMERIC_MODE), route & 0xFF)
    return scope_store_slot(store, String(RESAMPLE_STORE_PREFIX), ScopeInput(p[0], p[1], a[1]), a[0], p[2])


def resample_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                       result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    # the one entry body (core/native_descriptor_call.mojo native_descriptor_entry; lane dedup-core, 2026-12-10)
    return native_descriptor_entry(resample_native_operation, "resample", 2, op, aa, na, pp, np, ff, nf, result,
                                   context, sink)
