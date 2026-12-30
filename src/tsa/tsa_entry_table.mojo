# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The Holt-Winters operations entry's operations and request layouts: one
`NativeDescriptorCall` per column (tsa/tsa_ops_device.mojo,
tsa/tsa_ops_host.mojo), dispatching on its operation id; the route rows
(tsa/forecast_x_rows.mojo, tsa/autoarima_rows.mojo) name it.

Request layouts (a: addresses, p: Int words, f: Float64 words). `seasonal` is
the SEASONAL_* code of holtwinters/impl/tsa/holtwinters_params.mojo.

  TSA_OP_FLAGS             -                                   -> TSA_HAS_* bits
  TSA_OP_VENDOR            -                                   -> 0 CPU, 1 Metal, 2 CUDA, 3 HIP
  TSA_OP_MODE              -                                   -> 1 identical, 0 fast
  TSA_OP_HW_FIT            a [data, comps, stats, flags] or (lane w1116) a [data, comps, stats, flags, initial]
                           p [n, batch, frequency, start_periods, init_method, seasonal]
                           f [eps]                             -> components_len
                           (initial, asked only for the attribute initial_state_: (frequency + 2) * batch float32, the
                           state the recurrence starts from, state-major [k * batch + s]: k 0 the level, 1 the trend,
                           2 + j the season of phase j. The estimated fit's own chosen l0, b0 and s_0 .. s_(f-1), at
                           t = 0; the heuristic fit's seeds, from which its recurrence starts at t = frequency. A
                           request of four addresses is the fit it was: nothing more is computed, copied or kept.)
                           (comps 0, lane w1142, the GPU image only: the packed components stay on the calling thread's
                           device                              -> their resident handle, not components_len)
  TSA_OP_HW_FORECAST       a [comps, out]
                           p [n, batch, frequency, h, seasonal]            -> h * batch
  TSA_OP_HW_PREDICT        a [comps, out]
                           p [n, batch, frequency, start, end, seasonal]   -> written
  TSA_OP_HW_RESIDENT_PREPARE  a [comps]  p [n, batch, frequency]           -> handle
  TSA_OP_HW_RESIDENT_RELEASE  -          p [handle]                        -> 0
  TSA_OP_HW_RESIDENT_COUNT    -                                            -> live handles
  TSA_OP_HW_QUERY_RESIDENT    a [out]    p [handle, start, end, seasonal] or [.., index]  -> written
                           (index, lane w1142: that one series' steps alone. out may be a hand-off slot's negative word)
  TSA_OP_KPSS_TEST         a [y, flags, stat]  p [batch, n_obs, d, D, s]      f [pval_threshold]  -> batch
                           (flags: batch uint8, 1 stationary, 0 not; stat: batch float32)
  TSA_OP_SELECT_D          a [y, out]          p [batch, n_obs, D, s, d_max]  f [pval_threshold]  -> batch
                           (both: an optional [scope block, layout] pair after p, GPU image only, lane
                           gd-resident-2: the series from the `resident()` scope's slot, C order when layout 1;
                           lane w923: layout TSA_LAYOUT_LENT with scope block 0, y a device address of C-order words)
  A MODEL WHOSE SERIES ARE SPLIT OVER SEVERAL DEVICES (lane w1142; holtwinters/series_parts_device.mojo; the GPU image
  only). firsts, widths, devices and handles are Int arrays, one word a series range; cells: the room's bound.
  TSA_OP_HW_QUERY_KEPT     -          p [handle, start, end, seasonal]     -> the answer's handle, on the calling
                           thread's device (freed as any handle)
  TSA_OP_HW_PARTS_JOIN     a [handles, firsts, out]  p [parts, rows, cols, cells]  -> words staged between AMD devices
                           (each handle's rows x its series, side by side into the host matrix rows x cols)
  TSA_OP_HW_PARTS_CUT      a [comps, firsts, widths, devices, handles]
                           p [parts, n, batch, frequency, cells]           -> the same (the handles are written)

The two stationarity operations (`kpss_test`, `select_d`) are functions with
no estimator (tsa/fn_entry.mojo); AutoARIMA's search calls them on the entry
of its own device.
"""

comptime TSA_OP_FLAGS = 0
comptime TSA_OP_VENDOR = 1
comptime TSA_OP_MODE = 2
comptime TSA_OP_HW_FIT = 3
comptime TSA_OP_HW_FORECAST = 4
comptime TSA_OP_HW_PREDICT = 5
comptime TSA_OP_HW_RESIDENT_PREPARE = 6
comptime TSA_OP_HW_RESIDENT_RELEASE = 7
comptime TSA_OP_HW_RESIDENT_COUNT = 8
comptime TSA_OP_HW_QUERY_RESIDENT = 9
comptime TSA_OP_KPSS_TEST = 10
comptime TSA_OP_SELECT_D = 11
comptime TSA_OP_HW_QUERY_KEPT = 12
comptime TSA_OP_HW_PARTS_JOIN = 13
comptime TSA_OP_HW_PARTS_CUT = 14
comptime TSA_OPERATION_COUNT = 15

#: The layout word of a stationarity request whose y lies on the device, on the session's queue, in C order.
comptime TSA_LAYOUT_LENT = 2

# TSA_OP_FLAGS bits.
comptime TSA_HAS_FIT = 1
comptime TSA_HAS_RESIDENT = 2


def tsa_hw_series_words(n: Int, frequency: Int) -> Int:
    """The words TSA_OP_HW_FIT writes at its components' address for one series of `n` values: level, trend and season,
    `n - frequency` each, then the `2 * frequency` first one-step predictions (holtwinters/impl/tsa/holtwinters_params.mojo
    `hw_packed_len`)."""
    return 3 * (n - frequency) + 2 * frequency


def tsa_ops_check_spans(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
                        ff: Int, nf: Int, result: Int) raises:
    """Refuse a request whose spans do not match the operation's layout
    before any word is read."""
    if not result:
        raise Error("tsa ops: null result word")
    if (na > 0 and not aa) or (np > 0 and not pp) or (nf > 0 and not ff) or na < 0 or np < 0 or nf < 0:
        raise Error("tsa ops: null or invalid request span")
    var want_a = 0
    var want_p = 0
    var want_f = 0
    if operation == TSA_OP_FLAGS or operation == TSA_OP_VENDOR or operation == TSA_OP_MODE:
        pass
    elif operation == TSA_OP_HW_FIT:
        want_a = 4
        want_p = 6
        want_f = 1
    elif operation == TSA_OP_HW_FORECAST:
        want_a = 2
        want_p = 5
    elif operation == TSA_OP_HW_PREDICT:
        want_a = 2
        want_p = 6
    elif operation == TSA_OP_HW_RESIDENT_PREPARE:
        want_a = 1
        want_p = 3
    elif operation == TSA_OP_HW_RESIDENT_RELEASE:
        want_p = 1
    elif operation == TSA_OP_HW_RESIDENT_COUNT:
        pass
    elif operation == TSA_OP_HW_QUERY_RESIDENT:
        want_a = 1
        want_p = 5 if np == 5 else 4
    elif operation == TSA_OP_HW_QUERY_KEPT:
        want_p = 4
    elif operation == TSA_OP_HW_PARTS_JOIN:
        want_a = 3
        want_p = 4
    elif operation == TSA_OP_HW_PARTS_CUT:
        want_a = 5
        want_p = 5
    elif operation == TSA_OP_KPSS_TEST:
        want_a = 3
        want_p = 5
        want_f = 1
    elif operation == TSA_OP_SELECT_D:
        want_a = 2
        want_p = 5
        want_f = 1
    else:
        raise Error("tsa ops: unknown operation " + String(operation))
    if (operation == TSA_OP_KPSS_TEST or operation == TSA_OP_SELECT_D) and np == want_p + 2:
        # lane gd-resident-2: the optional [scope block, layout] pair of a
        # GPU request inside `resident()` (bindings/tsa_public_native_door.mojo)
        want_p = np
    if operation == TSA_OP_HW_FIT and na == want_a + 1:
        # lane w1116: the optional fifth address `initial` of a fit asked for its start states (the layout note above)
        want_a = na
    if na != want_a or np != want_p or nf != want_f:
        raise Error("tsa ops: request spans differ from operation " + String(operation))
