# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STATIONARITY FUNCTIONS' ENTRY (lane P3-F9, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 7.1 row F9):
`mojolearn.tsa.stationarity.v1`, one Python-free `NativeDescriptorCall` for the public functions `kpss_test` and
`select_d` (bindings/mojolearn/_tsa_impl.py), the typed entry of the sequence their Python door holds today
(bindings/tsa_public_native_door.mojo `tsa_kpss` / `tsa_select_d`): the series laid out series-major, the request of
the tsa operations entry (core/tsa_entry_table.mojo TSA_OP_KPSS_TEST / TSA_OP_SELECT_D) on this library's column, the
same words, so the answers keep their bits. The Python door keeps its own sequence until the Python pass, which
switches it to this entry.

THE OPERATIONS ENTRY is a COMPANION named by address (core/function_route.mojo THE ROUTE ROWS): the route row of
core/function_rows_f9.mojo gives the host operations entry (tsa/tsa_ops_host.mojo `tsa_hw_ops_host_v1`) on the CPU
column and the device one (tsa/tsa_ops_device.mojo `tsa_hw_ops_device_v1`, which holds the device-work lock) on a GPU
column, as the Python door's `tsa_function_route` resolves them per tier. This file imports neither.

THE OPERATION WORD: TSA_FN_OP_KPSS (0) kpss_test, TSA_FN_OP_SELECT_D (1) select_d.
THE REQUEST (borrowed until return):
  addresses (TSA_FN_ADDRESSES): 0 y, float32 SERIES-MAJOR (column-major (n_obs, n_series), as the function call hands
            it: THE LAYOUT; a vector: one series), 1 kpss: the `stationary` flags out (n_series uint8), 2 kpss: the `statistic` out (n_series float32;
            0 when return_statistic is false: the entry keeps its own), 3 select_d: the orders out (n_series int32),
            4 the tsa operations entry (the address of a `NativeDescriptorCall`)
  ints (TSA_FN_INTS): 0 n_obs, 1 n_series, 2 d, 3 D, 4 s, 5 d_max (-1: None, 2 - D), 6 return_statistic (0 / 1),
            7 y's dtype word (float32; core/device_write.mojo DEVICE_ARRAY_BIT where y is lent on the device, lane w923:
            then C order (n_obs, n_series), laid out by the operation there, tsa/tsa_store.mojo `tsa_series_fill`)
  floats (TSA_FN_FLOATS): 0 pval_threshold
THE RESULT: n_series.

THE LAYOUT. The operations entry reads the series SERIES-MAJOR, which is the COLUMN-MAJOR float32 form of
(n_obs, n_series). The schema says so (core/schema/functions/tsa.json y `"order": "F"`), and the function call body
then hands this entry exactly that, as Python's door does (bindings/tsa_public_native_door.mojo `_series_major`): a
column-major float32 y (or a vector, one row or one column: either layout) is read in place, and every other y is cast
or copied ONCE, straight into column order, by the body's parallel cast. This entry makes no pass over y. (Audit
P3-F9: the lane's body handed row-major words and this entry transposed them, so a column-major y was copied twice and
a row-major float64 y passed over twice; the body's `order` support is the SHARED NEED of
~/mojolearn-evidence/briefs-20261206/audit-p3-f9-RESULT.md.)

Refusals in the Python door's words, with the class word its ladder raises (a text with no class word is a
ValueError: bindings/py_error_raise.mojo): an empty y; select_d's d_max bound. The device rule, the arrays' rank and
dtype and the scalar settings' kinds are refused before this entry, by the function's schema
(core/schema/functions/tsa.json). Non-finite values are the operations entry's own refusal, as under Python.
"""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report, native_descriptor_call
from core.device_write import on_device
from tsa.tsa_entry_table import TSA_LAYOUT_LENT, TSA_OP_KPSS_TEST, TSA_OP_SELECT_D
from core.resident_scope import resident_scope_block  # lane doors-device (P1): the series kept in the caller's scope

comptime TSA_FN_ABI = "mojolearn.tsa.stationarity.v1"
comptime TSA_FN_OP_KPSS = 0
comptime TSA_FN_OP_SELECT_D = 1
comptime TSA_FN_OPERATION_COUNT = 2
comptime TSA_FN_ADDRESSES = 5
comptime TSA_FN_INTS = 8
comptime TSA_FN_FLOATS = 1

#: The operation list a later tool reads to generate adapters (code, public name, the float word's parameter).
comptime TSA_FN_OPERATIONS_TEXT = "0 kpss_test pval_threshold; 1 select_d pval_threshold"

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def tsa_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != TSA_FN_ADDRESSES or np != TSA_FN_INTS or nf != TSA_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: tsa stationarity entry: the request layout differs")
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        if not a[unsafe_offset=4]:
            raise Error("RuntimeError: tsa stationarity entry: no operations entry on this column")
        var ops = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=4])[unsafe_offset=0]
        var n_obs = q[unsafe_offset=0]
        var batch = q[unsafe_offset=1]
        var name = String("kpss_test") if operation == TSA_FN_OP_KPSS else String("select_d")
        if operation != TSA_FN_OP_KPSS and operation != TSA_FN_OP_SELECT_D:
            raise Error("RuntimeError: unknown tsa stationarity operation " + String(operation))
        if n_obs * batch == 0:
            raise Error("ValueError: mojolearn " + name + ": y is empty")
        if not a[unsafe_offset=0]:
            raise Error("RuntimeError: tsa stationarity entry: y is not lent")
        var y = a[unsafe_offset=0]  # series-major float32, as the call body hands it (THE LAYOUT)
        # lane doors-device (P1): inside the calling thread's resident scope (core/resident_scope.mojo) the series is
        # the tsa store's resident slot of its words (tsa/tsa_store.mojo TsaSeriesIn: found, or put once), handed as
        # the operation's scope block and layout 0 (series-major), the old door's two optional words; none outside a
        # scope and on the CPU column (one atomic load), where the operations take their five words as before
        var scope_block = List[Int]()
        # (a lent y is device memory: no scope is asked for it)
        var lent = on_device(q[unsafe_offset=7])
        var block_at = 0 if lent else resident_scope_block(y, n_obs * batch, scope_block)
        var layout = TSA_LAYOUT_LENT if lent else 0
        if operation == TSA_FN_OP_KPSS:
            if not a[unsafe_offset=1]:
                raise Error("RuntimeError: tsa stationarity entry: the flags buffer is not lent")
            var own_stat = List[Float32]()
            var stat = a[unsafe_offset=2]
            if stat == 0:
                # return_statistic=False: the operation writes the statistics anyway (the door's own buffer)
                own_stat = List[Float32](length=batch, fill=0.0)
                stat = Int(own_stat.unsafe_ptr())
            var addresses: List[Int] = [y, a[unsafe_offset=1], stat]
            var words: List[Int] = [batch, n_obs, q[unsafe_offset=2], q[unsafe_offset=3], q[unsafe_offset=4]]
            if block_at != 0 or lent:
                words.append(block_at)
                words.append(layout)
            var floats: List[Float64] = [f[unsafe_offset=0]]
            _ = native_descriptor_call(ops, TSA_OP_KPSS_TEST, addresses, words, floats)
            _ = own_stat
        else:
            var seasonal = q[unsafe_offset=3]
            var d_max = 2 - seasonal if q[unsafe_offset=5] < 0 else q[unsafe_offset=5]
            if d_max < 0 or d_max + seasonal > 2:
                raise Error("ValueError: select_d: d_max must satisfy 0 <= d_max <= 2 - D (d_max=" + String(d_max)
                    + ", D=" + String(seasonal) + "), refused by name")
            if not a[unsafe_offset=3]:
                raise Error("RuntimeError: tsa stationarity entry: the orders buffer is not lent")
            var addresses: List[Int] = [y, a[unsafe_offset=3]]
            var words: List[Int] = [batch, n_obs, seasonal, q[unsafe_offset=4], d_max]
            if block_at != 0 or lent:
                words.append(block_at)
                words.append(layout)
            var floats: List[Float64] = [f[unsafe_offset=0]]
            _ = native_descriptor_call(ops, TSA_OP_SELECT_D, addresses, words, floats)
        _ = len(scope_block)  # read by the operation through `block_at`
        _IntP(unsafe_from_address=result)[] = batch
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
