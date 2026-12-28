# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CAUSAL HOST COLUMN'S TYPED ENTRY (lane P3-F6a FN-CONFCAUSAL, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4:
"for the Ed families a host typed entry over the existing run_host(address, count) is written first"; the causal
family had none: table 1.5 "host R", the doors called the host bodies themselves). The host twin of the GPU image's
table (causal/native_entry.mojo `causal_native_v1`): the SAME one operation, RUN of one causal request (the
causal/request.mojo words a door writes, in the order causal/device.mojo reads them) at a [words address], p [word
count], answering 0, here on the host cores with the host bodies the doors' host column calls today:

  DOP_PREDICT  [x, coef, m, d, intercept, clip lower word, clip upper word, out p]
               causal/propensity.mojo `propensity_predict` (bindings/causal_ipw_door.mojo:200-202)
  DOP_TRIM     [p, n, rule (TRIM_*), lower word, upper word, out mask (uint8), out (kept, lower word, upper word)]
               `causal_trim_apply` below: the door's `apply_trim` (bindings/causal_ipw_door.mojo:115-124), moved here
  DOP_OVERLAP  [x (0: none), d, t, p, n, out res (11 + 2 d float64: causal/device.mojo OV_* layout)]
               causal/propensity.mojo `overlap` (bindings/causal_ipw_door.mojo:384)
  DOP_CURVE    [kind (CAUSAL_CURVE_*), y, u (0: none), t, n, negative, out x (n + 3), out y (n + 3), out count (int64)]
               causal/uplift.mojo `curve` / `perfect_uplift` / `perfect_qini` (bindings/causal_uplift_door.mojo:319-326)
  DOP_SCORE    [qini (0 / 1), y, u, t, n, negative, out score (float64)]
               causal/uplift.mojo `uplift_auc` / `qini_auc` (bindings/causal_uplift_door.mojo:385-388)
  DOP_IPW, DOP_MATCH, DOP_DR, DOP_X_IMPUTE, DOP_EFFECT: the estimators' requests (lane E3a's CAUSAL member family,
               spec 7.2), whose host column is still the doors' own sequence around member fits: refused here in words
               naming that lane (no function of this lane writes them).

Who calls it: the C function entry causal/fn_entry.mojo through the route row's companion slot on the CPU column
(core/function_rows_f6a.mojo); on a GPU column the same slot names `causal_native_v1`. The Python doors keep calling
the bodies directly until the Python pass, which switches their host column to this entry (one body: every row above
calls the door's body, never a copy; `causal_trim_apply` is the door's `apply_trim`, moved: the pass deletes the
door's copy). No module state; nothing Python. Each body splits its rows across the host cores itself.
"""
from std.memory import bitcast, unsafe_memcpy
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from causal.common import F64P, F32P, U8P
from causal.request import WordReader, DOP_PREDICT, DOP_TRIM, DOP_OVERLAP, DOP_CURVE, DOP_SCORE
from causal.propensity import propensity_predict, crump_alpha, trim_mask, overlap
from causal.causal_words import TRIM_CRUMP
from causal.uplift import Curve, curve, perfect_uplift, perfect_qini, uplift_auc, qini_auc
from causal.native_abi import CAUSAL_OP_DEVICE_RUN

#: The host column's table name (the device column's is causal/native_abi.mojo CAUSAL_NATIVE_ABI).
comptime CAUSAL_HOST_ABI = "mojolearn.causal.host.v1"
comptime CAUSAL_HOST_OPERATION_COUNT = 1
comptime CAUSAL_HOST_OPERATIONS = "0 run -"

#: The curve kinds of DOP_CURVE (causal/device.mojo DC_*; bindings/causal_uplift_door.mojo CURVE_*: the same codes).
comptime CAUSAL_CURVE_UPLIFT = 0
comptime CAUSAL_CURVE_QINI = 1
comptime CAUSAL_CURVE_PERFECT_UPLIFT = 2
comptime CAUSAL_CURVE_PERFECT_QINI = 3

#: The overlap result's words (causal/device.mojo OV_*: the same layout on both columns).
comptime CAUSAL_OV_MIN = 0
comptime CAUSAL_OV_MAX = 2
comptime CAUSAL_OV_MEAN = 4
comptime CAUSAL_OV_SUPPORT = 6
comptime CAUSAL_OV_ESS = 8
comptime CAUSAL_OV_OUTSIDE = 10
comptime CAUSAL_OV_SMD = 11


def causal_trim_apply(kind: Int, lower_in: Float64, upper_in: Float64, p: F64P, n: Int, mask: U8P) -> Tuple[Int, Float64, Float64]:
    """RUN of a trimming rule over n clipped propensities (the door's `apply_trim`, moved here): (kept count, lower,
    upper). TRIM_CRUMP takes its band from the Crump rule (causal/propensity.mojo `crump_alpha`); TRIM_BOUNDS and
    TRIM_NONE the given band ((0, 1) for none). The mask holds n words."""
    var lower = lower_in
    var upper = upper_in
    if kind == TRIM_CRUMP:
        var a = crump_alpha(p, n)
        lower = a
        upper = 1.0 - a
    var kept = trim_mask(p, n, lower, upper, mask)
    return (kept, lower, upper)


def _f64(address: Int) -> F64P:
    return F64P(unsafe_from_address=address)


def _predict(mut r: WordReader) raises:
    var x = r.int()
    var coef = r.int()
    var m = r.int()
    var d = r.int()
    var intercept = r.int() != 0
    var lo = bitcast[DType.float64](r.word())
    var hi = bitcast[DType.float64](r.word())
    var dst = r.int()
    propensity_predict(F32P(unsafe_from_address=x), F32P(unsafe_from_address=coef), m, d, intercept, lo, hi,
                       _f64(dst))


def _trim(mut r: WordReader) raises:
    var p = r.int()
    var n = r.int()
    var kind = r.int()
    var lower = bitcast[DType.float64](r.word())
    var upper = bitcast[DType.float64](r.word())
    var mask = r.int()
    var sc = r.int()
    var got = causal_trim_apply(kind, lower, upper, _f64(p), n, U8P(unsafe_from_address=mask))
    var words = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=sc)
    words[unsafe_offset=0] = Int64(got[0])
    words[unsafe_offset=1] = bitcast[DType.int64](got[1])
    words[unsafe_offset=2] = bitcast[DType.int64](got[2])


def _overlap(mut r: WordReader) raises:
    var x = r.int()
    var d = r.int()
    var t = r.int()
    var p = r.int()
    var n = r.int()
    var res = _f64(r.int())
    var o = overlap(F32P(unsafe_from_address=x), d if x != 0 else 0, _f64(t), _f64(p), n)
    for a in range(2):  # small-loop(the two arms: the result's words)
        res[unsafe_offset=CAUSAL_OV_MIN + a] = o.p_min[a]
        res[unsafe_offset=CAUSAL_OV_MAX + a] = o.p_max[a]
        res[unsafe_offset=CAUSAL_OV_MEAN + a] = o.p_mean[a]
        res[unsafe_offset=CAUSAL_OV_SUPPORT + a] = o.support[a]
        res[unsafe_offset=CAUSAL_OV_ESS + a] = o.ess[a]
    res[unsafe_offset=CAUSAL_OV_OUTSIDE] = bitcast[DType.float64](Int64(o.outside))
    if x != 0:
        for j in range(d):  # small-loop(the covariates' finished words: d)
            res[unsafe_offset=CAUSAL_OV_SMD + j] = o.smd[j]
            res[unsafe_offset=CAUSAL_OV_SMD + d + j] = o.smd_weighted[j]


def _curve(mut r: WordReader) raises:
    var kind = r.int()
    var y = _f64(r.int())
    var u = _f64(r.int())
    var t = _f64(r.int())
    var n = r.int()
    var negative = r.int() != 0
    var out_x = _f64(r.int())
    var out_y = _f64(r.int())
    var out_count = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=r.int())
    var c = Curve(List[Float64](), List[Float64]())
    if kind == CAUSAL_CURVE_UPLIFT:
        c = curve(y, u, t, n, False)
    elif kind == CAUSAL_CURVE_QINI:
        c = curve(y, u, t, n, True)
    elif kind == CAUSAL_CURVE_PERFECT_UPLIFT:
        c = perfect_uplift(y, t, n)
    elif kind == CAUSAL_CURVE_PERFECT_QINI:
        c = perfect_qini(y, t, n, negative)
    else:
        raise Error("RuntimeError: unknown causal curve kind " + String(kind))
    var m = len(c.x)
    if m > n + 3:
        raise Error("RuntimeError: causal host request: a curve of " + String(m) + " points exceeds its n + 3 words")
    if m > 0:
        # the curve's points into the caller's words: one copy each, as the door's PACK copies them
        unsafe_memcpy(dest=out_x, src=_f64(Int(c.x.unsafe_ptr())), count=m)
        unsafe_memcpy(dest=out_y, src=_f64(Int(c.y.unsafe_ptr())), count=m)
    out_count[unsafe_offset=0] = Int64(m)
    _ = len(c.x)  # read through their addresses above
    _ = len(c.y)


def _score(mut r: WordReader) raises:
    var qini = r.int() != 0
    var y = _f64(r.int())
    var u = _f64(r.int())
    var t = _f64(r.int())
    var n = r.int()
    var negative = r.int() != 0
    var dst = _f64(r.int())
    dst[unsafe_offset=0] = qini_auc(y, u, t, n, negative) if qini else uplift_auc(y, u, t, n)


def run_host(address: Int, count: Int) raises:
    """RUN of a causal request on the host column (the device column is causal/device.mojo `run_device`)."""
    var reader = WordReader(address, count)
    var op = reader.op()
    if op == DOP_PREDICT:
        _predict(reader)
    elif op == DOP_TRIM:
        _trim(reader)
    elif op == DOP_OVERLAP:
        _overlap(reader)
    elif op == DOP_CURVE:
        _curve(reader)
    elif op == DOP_SCORE:
        _score(reader)
    else:
        raise Error("NotImplementedError: mojolearn core: causal host request " + String(op) + " (an estimator's: "
                    + "inverse probability weighting, matching, the doubly robust and meta-learner fits) is not a "
                    + "function of this entry; call the causal estimator itself")


def causal_host_native_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                          result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """RUN of the request of p[0] words at a[0] on the host column (the device entry's checks, word for word)."""
    try:
        if operation != CAUSAL_OP_DEVICE_RUN or na != 1 or np != 1 or nf != 0 or aa == 0 or pp == 0 or result == 0:
            raise Error("causal native ABI: invalid request")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        run_host(a[0], p[0])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
