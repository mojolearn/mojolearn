# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed Holt-Winters host fit body moved word for word from bindings/_mojolearn_tsa_host.mojo."""
from std.memory import unsafe_memcpy
from core.hostptr import read_f32
from holtwinters.host.hw_oracle import oracle_fit
from holtwinters.impl.runner import (
    holtwinters_validate_data,
    holtwinters_validate_params,
)
from holtwinters.impl.tsa.holtwinters_params import seasonal_from_name


def holtwinters_fit_host_into(
    data_address: Int, n: Int, batch_size: Int, frequency: Int, start_periods: Int, eps: Float32,
    init_method: Int, sname: String,
    cp: MutPointer[Float32, MutUntrackedOrigin], sp: MutPointer[Float32, MutUntrackedOrigin],
    fp: MutPointer[Int32, MutUntrackedOrigin],
    initial_address: Int = 0,
) raises -> Int:
    """`initial_address` (lane w1116; 0: not asked, the fit as it was): `(frequency + 2) * batch_size` float32, the
    state the recurrence starts from, state-major `[k * batch_size + s]` (tsa/tsa_entry_table.mojo TSA_OP_HW_FIT)."""
    var components_len = 0
    # `holtwinters_fit_ptr`'s guards on the extents the read dereferences
    # (DEVIATION 931), in its words, before the read.
    if batch_size < 1:
        raise Error(
            "holtwinters fit: batch_size must be >= 1 (batch_size="
            + String(batch_size) + "); the input read is batch_size * n cells"
        )
    if n < 1:
        raise Error(
            "holtwinters fit: n must be >= 1 (n=" + String(n)
            + "); the input read is batch_size * n cells"
        )
    var cells = batch_size * n
    if cells < 0 or cells // batch_size != n:
        raise Error(
            "holtwinters fit: batch_size * n overflowed (batch_size="
            + String(batch_size) + ", n=" + String(n) + ")"
        )
    var data = read_f32(data_address, cells)
    # `holtwinters_fit_host_traced`'s validation, in its order.
    var st = seasonal_from_name(sname)
    holtwinters_validate_params(n, batch_size, frequency, start_periods, eps)
    holtwinters_validate_data(data, n, batch_size, st)
    # THE ONE CALL THAT COMPUTES ANYTHING. trace_iters is a record, not
    # an arithmetic input; 0 keeps no per-iteration trace.
    var fitted = oracle_fit[DType.float32](
        data, n, batch_size, frequency, start_periods, st, eps, 0,
        init_method=init_method,
    )
    components_len = len(fitted.level)
    if (
        components_len != (n - frequency) * batch_size
        or len(fitted.trend) != components_len
        or len(fitted.season) != components_len
        or len(fitted.sse) != batch_size
        or len(fitted.alpha) != batch_size
        or len(fitted.beta) != batch_size
        or len(fitted.gamma) != batch_size
        or len(fitted.niter) != batch_size
        or len(fitted.criterion) != batch_size
        or len(fitted.head) != 2 * frequency * batch_size
    ):
        raise Error(
            "holtwinters_fit: the host oracle returned components of an"
            " unexpected length; nothing written"
        )
    for i in range(components_len):
        cp[unsafe_offset=i] = fitted.level[i]
        cp[unsafe_offset=components_len + i] = fitted.trend[i]
        cp[unsafe_offset=2 * components_len + i] = fitted.season[i]
    for i in range(len(fitted.head)):  # the in-sample head after the three blocks (holtwinters_params `hw_packed_len`)
        cp[unsafe_offset=3 * components_len + i] = fitted.head[i]
    for b in range(batch_size):
        sp[unsafe_offset=b] = fitted.sse[b]
        sp[unsafe_offset=batch_size + b] = fitted.alpha[b]
        sp[unsafe_offset=2 * batch_size + b] = fitted.beta[b]
        sp[unsafe_offset=3 * batch_size + b] = fitted.gamma[b]
        fp[unsafe_offset=b] = Int32(fitted.niter[b])
        fp[unsafe_offset=batch_size + b] = Int32(fitted.criterion[b])
    if initial_address != 0:
        # lane w1116: the start states of a fit asked for them, the fit's own words, moved as they lie (no pass over
        # them): the estimated fit's chosen theta is [alpha, beta, gamma, l0, b0, s_0 .. s_(f-1)] at `[j * batch + s]`,
        # so its rows 3 .. f + 4 are the answer; the heuristic fit's seeds are its level, trend and first period's
        # seasons (`[s]`, `[s]`, `[s + phase * batch]`)
        var ip = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=initial_address)
        if init_method == 1:
            if len(fitted.theta) != (frequency + 5) * batch_size:
                raise Error("holtwinters_fit: the estimated fit kept no theta of (frequency + 5) x batch; no start states")
            unsafe_memcpy(dest=ip, src=fitted.theta.unsafe_ptr().unsafe_offset(3 * batch_size),
                          count=(frequency + 2) * batch_size)
        else:
            if (len(fitted.start_level) < batch_size or len(fitted.start_trend) < batch_size
                    or len(fitted.start_season) < frequency * batch_size):
                raise Error("holtwinters_fit: the heuristic fit kept no seeds; no start states")
            unsafe_memcpy(dest=ip, src=fitted.start_level.unsafe_ptr(), count=batch_size)
            unsafe_memcpy(dest=ip.unsafe_offset(batch_size), src=fitted.start_trend.unsafe_ptr(), count=batch_size)
            unsafe_memcpy(dest=ip.unsafe_offset(2 * batch_size), src=fitted.start_season.unsafe_ptr(),
                          count=frequency * batch_size)
        _ = len(fitted.theta)  # read through its address above
    return components_len
