# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The door of propensity-score matching (lane nf-causal, 2026-12-01), reached from the causal family's entry
(bindings/causal_family_door.mojo `x_causal_c`) for CAUSAL_OP_MATCH.

UNPACK: the matcher's fields and the call's arguments (bindings/causal_unpack.mojo). RUN: causal/matching.mojo on
the host cores with the GIL released, or (the admitted device the GPU) one request to the GPU binding
`_mojolearn_x_causal` (causal/device_match.mojo; lane cov-nf-c-gpu-causal, 2026-12-01). PACK: the matched pairs and, with an outcome, the effect on the treated, on
the matcher; the call returns the pairs or the effect. No module state.
"""
from std.python import Python, PythonObject
from std.python._cpython import GILReleased
from bindings.native_loaded_module_door import NativeModules
from bindings.py_balanced import py_setattr
from bindings.py_attr import py_attr
from bindings.causal_unpack import (
    CVec, vec64, vec64_n, treatment64, i64_out, causal_device, causal_image, causal_run, as_float, as_int, as_bool,
)
from std.memory import bitcast
from causal.common import F64P, to_i64, count_treated, inference
from causal.matching import MatchResult, nn_match
from causal.request import Words, DOP_MATCH


def causal_match(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """NearestNeighborMatch.match(score, treatment) / estimate_att(y, score, treatment): args = (model, score,
    treatment, y or None, want_effect)."""
    # UNPACK
    var mods = NativeModules()
    var b = mods.module("builtins")
    var who = String("NearestNeighborMatch")
    var model = args[0]
    var device = causal_device(py_attr(model, "device"), "mojolearn." + who, context, b)
    var image = causal_image(device, context, "mojolearn." + who, b)
    var score = vec64(args[1], who, "score", context)
    var n = score.n
    var t = treatment64(args[2], n, who, context)
    var has_y = args[3] is not None
    var y = CVec(PythonObject(None), 0, 0)
    if has_y:
        y = vec64_n(args[3], n, who, "y", context)
    var want_effect = as_bool(args[4], b)
    var cal_word = py_attr(model, "caliper")
    var has_caliper = cal_word is not None
    var caliper = Float64(0.0)
    if has_caliper:
        caliper = as_float(cal_word, b)
        if not (caliper >= 0.0):
            raise Error("ValueError: NearestNeighborMatch: caliper must be None or a non-negative number")
    var replace = as_bool(py_attr(model, "replace"), b)
    var ratio = as_int(py_attr(model, "ratio"), b)
    if ratio < 1:
        raise Error("ValueError: NearestNeighborMatch: ratio must be an integer >= 1")
    var shuffle = as_bool(py_attr(model, "shuffle"), b)
    var seed_word = py_attr(model, "random_state")
    var seed = UInt64(0)
    if seed_word is not None:
        var s = as_int(seed_word, b)
        if s < 0:
            raise Error("ValueError: NearestNeighborMatch: random_state must be None or a non-negative integer")
        seed = UInt64(s)
    var jobs = py_attr(model, "n_jobs")
    if jobs is not None and as_int(jobs, b) != -1:
        raise Error("ValueError: NearestNeighborMatch: n_jobs must be -1 (the host's cores are always used)")
    var sp = score.ptr()
    var tp = t.ptr()
    var yp = y.ptr()
    # RUN
    var res = MatchResult()
    var tw = List[Int64]()
    var cw = List[Int64]()
    if image is None:
        try:
            with GILReleased(Python()):
                res = nn_match(sp, tp, n, caliper, has_caliper, replace, ratio, shuffle, seed, yp, has_y, 0.05)
                tw = to_i64(res.treated)
                cw = to_i64(res.control)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = mods
            _ = t
            _ = y
            _ = model
            _ = score
            _ = image
            raise released_error^
    else:
        var n1 = count_treated(tp, n)
        tw = List[Int64](length=max(n1 * ratio, 1), fill=Int64(0))
        cw = List[Int64](length=max(n1 * ratio, 1), fill=Int64(0))
        var sc = List[Int64](length=6, fill=Int64(0))  # pairs, matched, caliper word, ATT word, error word, pad
        var w = Words(DOP_MATCH)
        w.put(Int(sp))
        w.put(Int(tp))
        w.put(n)
        w.put(n1)
        w.put(1 if has_caliper else 0)
        w.put_word(caliper)
        w.put(1 if replace else 0)
        w.put(ratio)
        w.put(1 if shuffle else 0)
        w.put(Int(seed))
        w.put(Int(yp) if has_y else 0)
        w.put(Int(tw.unsafe_ptr()))
        w.put(Int(cw.unsafe_ptr()))
        w.put(Int(sc.unsafe_ptr()))
        causal_run(image, w)
        var pairs = Int(sc[0])
        tw.resize(pairs, Int64(0))
        cw.resize(pairs, Int64(0))
        res.n_matched = Int(sc[1])
        res.caliper = bitcast[DType.float64](sc[2])
        if has_y:
            # PACK formatting of the finished device words: the normal interval and p-value of (ATT, error)
            res.att = inference(bitcast[DType.float64](sc[3]), bitcast[DType.float64](sc[4]), 0.05)
        _ = len(sc)
    _ = score.address
    _ = t.address
    _ = y.address
    # PACK
    mods.released()
    var am = mods.module("array")
    var m = len(tw)
    var ti = i64_out(tw, Python.tuple(m), am, context)
    var ci = i64_out(cw, Python.tuple(m), am, context)
    py_setattr(model, "treated_index_", ti)
    py_setattr(model, "control_index_", ci)
    py_setattr(model, "n_matched_", PythonObject(res.n_matched))
    py_setattr(model, "caliper_", PythonObject(res.caliper))
    if has_y:
        py_setattr(model, "att_", PythonObject(res.att.estimate))
        py_setattr(model, "att_stderr_", PythonObject(res.att.stderr))
        py_setattr(model, "att_pvalue_", PythonObject(res.att.pvalue))
    if want_effect:
        if not has_y:
            raise Error("ValueError: NearestNeighborMatch: estimate_att needs the outcome y")
        return Python.tuple(PythonObject(res.att.estimate), PythonObject(res.att.stderr))
    return Python.tuple(ti, ci)
