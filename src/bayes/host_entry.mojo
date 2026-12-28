# SPDX-License-Identifier: Apache-2.0
"""THE BAYES FUNCTIONS' TYPED ENTRY (lane P3-F6B FN-BAYESCHEM, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4, the
"Ed" families: a host typed entry over the family's RUN): `mojolearn.bayes.rhat`, `ess`, `mcse` and `summary` of
ONE (chain, draw, *shape) array, called by the generic C function call (core/function_call.mojo) and by every
generated adapter. Python-free: it holds the sequence the door holds between its UNPACK and its PACK
(bindings/bayes_diag_door.mojo `bayes_diagnostic` / `bayes_summary` / `_draws` / `_prob_words` / `_run`) and CALLS
the family's own bodies (bayes/diagnostics.mojo `ess_prob_words`, `diag_run`; the device column's typed table
bayes/native_entry.mojo `bayes_native_v1` operation BAYES_OP_DEVICE_DIAG), never a copy. The door keeps its own
sequence until the Python pass, which switches it to this entry (p3-f6b-RESULT.md "Python pass").

ONE ENTRY, BOTH COLUMNS: the request names the column's device entry by address (slot BAYES_FN_DEVICE_SLOT, the
route row's companion on a GPU column: core/function_rows_f6b.mojo); 0 (the CPU column) runs `diag_run` on the host
cores. Both write the same words (bayes/diagnostics.mojo ONE BODY, TWO COLUMNS): bits as the door's on the same
column.

THE REQUEST (descriptor; every address borrowed for the call):
  addresses (BAYES_FN_ADDRESSES):
    0 data: m x n x k float64, C order (the chains, the draws, the parameters flattened; the core cast it once)
    1 the answer of rhat / ess / mcse: k float64
    2 .. 8 summary's columns, k float64 each: mean, sd, mcse_mean, mcse_sd, ess_bulk, ess_tail, r_hat
    9 ess's prob as a pair: its float64 values (0: not a pair)
   10 the column's device entry: the address of a `NativeDescriptorCall` (0: the host cores)
  ints (BAYES_FN_INTS): 0 m (chains), 1 n (draws), 2 k (parameters), 3 method (the RHAT_* / ESS_* / MCSE_* code),
    4 relative (0 / 1), 5 data's dtype word (float64; core/device_write.mojo DEVICE_ARRAY_BIT with float64 or float32 where
    it is lent on the device, lane w923: read there; the answers, a number a parameter, are the host's), 6 the pair's
    element count
  floats (BAYES_FN_FLOATS): 0 prob's form (ESS_PROB_NONE / _ONE / _PAIR, a float word; ess and mcse), 1 prob's one
    number
THE RESULT word: 0. A refusal is the door's text.
Module state: none (a second binary compiling this file holds nothing).
"""
from std.memory import bitcast
from core.device_lent import LENT_INFINITE, LENT_NAN, lent_marks
from core.device_write import DEVICE_ARRAY_BIT, on_device
from core.lent_operand import LENT_RECAST, lent_bit
from core.member_dtypes import MEMBER_F32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_call, native_descriptor_report
from core.host_finite_scan import host_all_finite_f64
from core.session_context import sequence_ctx
from bayes.native_abi import BAYES_OP_DEVICE_DIAG
from bayes.diagnostics import (
    diag_run, DIAG_SUMMARY, DIAG_RHAT, DIAG_ESS, DIAG_MCSE, ESS_PROB_NONE, ESS_PROB_ONE, ESS_PROB_PAIR, SUM_COUNT,
    ess_prob_words, MCSE_MEDIAN, MCSE_QUANTILE,
)

comptime BAYES_FN_ABI = "mojolearn.bayes.functions.v1"
comptime BAYES_FN_RHAT = 0
comptime BAYES_FN_ESS = 1
comptime BAYES_FN_MCSE = 2
comptime BAYES_FN_SUMMARY = 3
comptime BAYES_FN_OPERATION_COUNT = 4
comptime BAYES_FN_ADDRESSES = 11
comptime BAYES_FN_INTS = 7
comptime BAYES_FN_FLOATS = 2
#: the address slot of the column's device entry (core/function_rows_f6b.mojo names it on a GPU column)
comptime BAYES_FN_DEVICE_SLOT = 10
#: SHARED NEED S-SIZE (p3-f6b-RESULT.md): `operation + BAYES_FN_SIZE_OP` asks the entry for the shape symbols it
#: decides; this family decides none (every output is [k]), so the size call writes nothing. Equal to
#: core/function_call.mojo FUNCTION_SIZE_OPERATION once the shared need lands.
comptime BAYES_FN_SIZE_OP = 16777216
#: The device request's word count (bayes/native_entry.mojo `_bayes_diag_words`).
comptime _DIAG_WORDS = 10

#: The operation list GEN reads (code, public name, the parameter the float words carry).
comptime BAYES_FN_OPERATIONS = "0 rhat -;1 ess prob;2 mcse -;3 summary -"

comptime _API = MutPointer[Int, MutUntrackedOrigin]


def _who(op: Int) -> String:
    """The refusal's caller words, the door's (`_fname` / bayes_summary's `who`)."""
    if op == BAYES_FN_RHAT:
        return String("mojolearn.bayes.rhat")
    if op == BAYES_FN_ESS:
        return String("mojolearn.bayes.ess")
    if op == BAYES_FN_MCSE:
        return String("mojolearn.bayes.mcse")
    return String("mojolearn.bayes.summary")


def _which(op: Int) -> Int:
    if op == BAYES_FN_RHAT:
        return DIAG_RHAT
    if op == BAYES_FN_ESS:
        return DIAG_ESS
    if op == BAYES_FN_MCSE:
        return DIAG_MCSE
    return DIAG_SUMMARY


def _prob(f: MutPointer[Float64, MutUntrackedOrigin], a: _API, q: _API, method: Int) raises -> Tuple[UInt64, UInt64]:
    """ess's `prob` as the door reads it (bindings/bayes_diag_door.mojo `_prob_words`): None, one number, or a pair
    (exactly two numbers, else its words), then the family's own check and resolution `ess_prob_words`. Once per
    call."""
    var form = Int(f[unsafe_offset=0])
    if form == ESS_PROB_PAIR:
        if a[unsafe_offset=9] == 0 or q[unsafe_offset=6] != 2:
            raise Error("ValueError: mojolearn.bayes.ess: prob as a sequence must hold two probabilities (lower, "
                        + "upper)")
        var pair = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=9])
        return ess_prob_words(method, ESS_PROB_PAIR, pair[unsafe_offset=0], pair[unsafe_offset=1])
    if form == ESS_PROB_ONE:
        return ess_prob_words(method, ESS_PROB_ONE, f[unsafe_offset=1], 0.0)
    return ess_prob_words(method, ESS_PROB_NONE, 0.0, 0.0)


def _mcse_level(f: MutPointer[Float64, MutUntrackedOrigin], method: Int) raises -> UInt64:
    """mcse's quantile level as its word: `prob` for method='quantile' (ArviZ asks for it: no default), 1/2 for
    'median'; any other method refuses a prob. Once per call."""
    var given = Int(f[unsafe_offset=0]) != ESS_PROB_NONE
    if method != MCSE_QUANTILE:
        if given:
            raise Error("TypeError: mojolearn.bayes.mcse: prob is read only by method='quantile'")
        return bitcast[DType.uint64](Float64(0.5)) if method == MCSE_MEDIAN else UInt64(0)
    if not given:
        raise Error("TypeError: mojolearn.bayes.mcse: method='quantile' needs prob, the quantile's probability")
    var p = f[unsafe_offset=1]
    if not (p > 0.0 and p <= 1.0):
        raise Error("ValueError: mojolearn.bayes.mcse: the value of prob should be in the interval (0, 1] but got "
                    + String(p))
    return bitcast[DType.uint64](p)


def _lent_draws(dtype: Int) -> Int:
    """core/lent_operand.mojo's lent word of the draws: 0 for host words."""
    var word = lent_bit(dtype, 0)
    if word != 0 and (dtype & ~DEVICE_ARRAY_BIT) == MEMBER_F32:
        word |= 1 << LENT_RECAST  # widened where they lie
    return word


def _draws_finite(address: Int, count: Int, dtype: Int) raises -> Bool:
    """Whether every draw is finite: the host's one parallel scan, or one launch over draws lent on the device."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if on_device(dtype):
            var marks: Int
            if (dtype & ~DEVICE_ARRAY_BIT) == MEMBER_F32:
                marks = lent_marks[DType.uint32](sequence_ctx(), address, count)
            else:
                marks = lent_marks[DType.uint64](sequence_ctx(), address, count)
            return (marks & (LENT_NAN | LENT_INFINITE)) == 0
    return host_all_finite_f64(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address), count)


def _draws_check(a: _API, m: Int, n: Int, k: Int, dtype: Int, who: String, name: String) raises:
    """The door's `_draws` checks after the shape (bindings/bayes_diag_door.mojo:131-137), in its order and words:
    one chain and 4 draws, a parameter, every draw finite (one parallel scan over the cast words). `name` is the
    door's: "data" for rhat / ess / mcse (:253), "x" for summary, which wraps one array as the dict {"x": data}
    (:297-299, then :305) (audit-p3-f6b: the lane wrote "data" for summary too)."""
    if m < 1 or n < 4:
        raise Error("ValueError: " + who + ": " + name + " needs at least one chain and 4 draws, got shape ("
                    + String(m) + ", " + String(n) + ", ...)")
    if k < 1:
        raise Error("ValueError: " + who + ": " + name + " has no parameters")
    if not _draws_finite(a[unsafe_offset=0], m * n * k, dtype):
        raise Error("ValueError: " + who + ": " + name + " must be finite (NaN or infinity found)")


def _run(device: Int, which: Int, method: Int, relative: Bool, q_low: UInt64, q_high: UInt64, src: Int, m: Int,
         n: Int, k: Int, dst: Int, lent: Int) raises:
    """RUN on this library's column (the door's `_run`): the host cores (`diag_run`) when no device entry is named,
    else operation BAYES_OP_DEVICE_DIAG of the column's device entry over the same ten words. One call per call."""
    if device == 0:
        diag_run(which, method, relative, q_low, q_high, src, m, n, k, dst)
        return
    var words: List[Int64] = [Int64(which), Int64(method), Int64((1 if relative else 0) | (lent << 1)), Int64(src), Int64(m),
                              Int64(n), Int64(k), Int64(dst), bitcast[DType.int64](q_low),
                              bitcast[DType.int64](q_high)]
    var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=device)[unsafe_offset=0]
    _ = native_descriptor_call(call, BAYES_OP_DEVICE_DIAG, [Int(words.unsafe_ptr())], [_DIAG_WORDS], List[Float64]())
    _ = len(words)  # read in place by the device entry above


def _diagnostic(op: Int, a: _API, q: _API, f: MutPointer[Float64, MutUntrackedOrigin]) raises:
    var who = _who(op)
    var which = _which(op)
    var m = q[unsafe_offset=0]
    var n = q[unsafe_offset=1]
    var k = q[unsafe_offset=2]
    var method = q[unsafe_offset=3]
    var relative = q[unsafe_offset=4] != 0
    var q_low = UInt64(0)
    var q_high = UInt64(0)
    if op == BAYES_FN_ESS:
        var words = _prob(f, a, q, method)
        q_low = words[0]
        q_high = words[1]
    elif op == BAYES_FN_MCSE:
        q_low = _mcse_level(f, method)
        q_high = q_low
        if method == MCSE_MEDIAN:  # the quantile 1/2: one body
            method = MCSE_QUANTILE
    var lent = _lent_draws(q[unsafe_offset=5])
    _draws_check(a, m, n, k, q[unsafe_offset=5], who, String("x") if op == BAYES_FN_SUMMARY else String("data"))
    if op != BAYES_FN_SUMMARY:
        if a[unsafe_offset=1] == 0:
            raise Error("RuntimeError: bayes function entry: the request layout differs")
        _run(a[unsafe_offset=BAYES_FN_DEVICE_SLOT], which, method, relative, q_low, q_high, a[unsafe_offset=0], m, n, k, a[unsafe_offset=1], lent)
        return
    for c in range(SUM_COUNT):  # small-loop(the summary's seven column addresses)
        if a[unsafe_offset=2 + c] == 0:
            raise Error("RuntimeError: bayes function entry: the request layout differs")
    # summary: the family writes SUM_COUNT words per parameter, parameter-major; PACK's columns are read from them
    # (bindings/bayes_diag_door.mojo:306-312, the door's own split)
    var res = List[Float64](length=k * SUM_COUNT, fill=0.0)
    _run(a[unsafe_offset=BAYES_FN_DEVICE_SLOT], DIAG_SUMMARY, 0, False, UInt64(0), UInt64(0), a[unsafe_offset=0], m, n, k,
         Int(res.unsafe_ptr()), lent)
    for c in range(SUM_COUNT):  # small-loop(the seven columns)
        var col = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=2 + c])
        for j in range(k):  # a strided copy of k words (PACK's split; cheaper than a pool hop)
            col[unsafe_offset=j] = res[j * SUM_COUNT + c]
    _ = len(res)


def bayes_fn_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != BAYES_FN_ADDRESSES or np != BAYES_FN_INTS or nf != BAYES_FN_FLOATS or not aa or not pp or not ff
                or not result):
            raise Error("RuntimeError: bayes function entry: the request layout differs")
        var op = operation
        if op >= BAYES_FN_SIZE_OP:
            # the size call (SHARED NEED S-SIZE): this family decides no shape symbol
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
            return 0
        if op < 0 or op >= BAYES_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown bayes function " + String(op))
        var a = _API(unsafe_from_address=aa)
        var q = _API(unsafe_from_address=pp)
        var f = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
        if not a[unsafe_offset=0]:
            raise Error("RuntimeError: bayes function entry: the request layout differs")
        _diagnostic(op, a, q, f)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
