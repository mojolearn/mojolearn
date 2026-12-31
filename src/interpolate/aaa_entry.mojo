# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE AAA APPROXIMATION, THE FUNCTIONS (lane w806, 2026-12-23): what scipy.interpolate's AAA (_bary_rational.py) makes at its
construction, its values, poles, residues, roots and clean_up. Each checks its request in scipy's words and hands pairs of
float64 words to interpolate/aaa_run.mojo.

DTYPES. An array of the request is real or complex128 (its own word says which); the support points, their values and the
weights are real where x and y are, a value where those and the point are; poles, residues and roots are complex, as
scipy's.

ON THE DEVICE: aaa_evaluate's arrays, all four (lanes w912, w1281), and the data of a fit and of a clean-up (lane w992) are read where a session
lends them; the data are put in order on the call's own column wherever they come from (interpolate/aaa_data.mojo). Every
other array and answer here holds at most a number a term. No state."""
from core.d64_words import ddiv, dexp, dfrom_int, dmul, dpow, dv, dw
from core.device_lent import LentAnswers
from core.fn_entry_kit import FN_C128, FN_F64, FnF64Ptr, FnIntPtr, FnResult, fn_numbers
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_RUNTIME
from core.z64_words import z_mul, z_size
from interpolate.aaa_run import (
    Aaa, aaa_fitted, aaa_lent_values, aaa_values, aaa_weights_again, number_at, residues_at, zeros_of_fractions,
)
from interpolate.aaa_data import AaaData
from interpolate.admit import IP_P, InterpArray, ip_field, ip_needed, ip_one, ip_write


def _pairs(a: FnIntPtr, q: FnIntPtr, k: Int, where: String, name: String, mut paired: Bool) raises -> List[Float64]:
    """Array k's numbers as pairs of words; `paired` becomes True where they are complex."""
    var array = InterpArray(a, q, k)
    ip_needed(array, where, name)
    var count = array.count()
    if array.pairs:
        paired = True
        return fn_numbers(array.address, 2 * count)
    var numbers = array.numbers()
    var made = List[Float64](length=2 * count, fill=0.0)
    for i in range(count):  # admission: real numbers as complex ones
        made[2 * i] = numbers[i]
    return made^


def _write_pairs(mut fields: FnResult, which: Int, words: List[Float64], shape: List[Int], paired: Bool) raises:
    """Pairs of words as a complex field, or their first words as a real one."""
    fields.dtypes[which] = FN_C128 if paired else FN_F64
    var dst = FnF64Ptr(unsafe_from_address=fields.alloc(which, shape))
    var step = 1 if paired else 2
    for i in range(len(words) // step):  # PACK: the numbers
        dst[unsafe_offset=i] = words[i * step]


def _fields_of(var names: List[String]) -> FnResult:
    var kinds = List[Int](length=len(names), fill=FN_F64)
    return FnResult(names^, kinds^)


def _cleaned[DEVICE: Bool](data: AaaData[DEVICE], paired: Bool, mut made: Aaa, tol: Float64) raises -> Int:
    """scipy's clean_up: of each pole whose residue over its distance to the data is below tol times the geometric mean of
    |y| the nearest support point is taken away, and the weights of the rest are found again. How many such poles. data: made
    with the logarithms."""
    var poles = zeros_of_fractions[DEVICE](made.points, made.weights, not paired)
    var found = residues_at[DEVICE](poles, data.points(), made.points, made.values, made.weights)
    var mean = 0.0 if data.nothing > 0 else dv(dexp(ddiv(data.logs, dfrom_int(data.count))))
    var limit = dv(dmul(dw(tol), dw(mean)))
    var m = len(made.points) // 2
    var gone = List[Bool](length=m, fill=False)
    var spurious = 0
    for k in range(len(poles) // 2):  # small-loop(the poles)
        var size = z_size(number_at(found, 2 * k))
        if dv(ddiv(size, dw(found[4 * k + 2]))) < limit:
            spurious += 1
            gone[Int(found[4 * k + 3])] = True
    if spurious == 0:
        return 0
    var points = List[Float64]()
    var values = List[Float64]()
    for j in range(m):  # small-loop(the support points)
        if not gone[j]:
            for e in range(2):  # small-loop(a pair)
                points.append(made.points[2 * j + e])
                values.append(made.values[2 * j + e])
    if len(points) == 0:  # (every one of them: the approximation stays)
        return spurious
    made.weights = aaa_weights_again[DEVICE](data, points, values)
    made.points = points^
    made.values = values^
    return spurious


def _doublets(mut fields: FnResult, spurious: Int):
    if spurious > 0:
        fields.notice(MEMBER_NOTICE_CATEGORY_RUNTIME, String(spurious) + " Froissart doublets detected.")


def _write_support(mut fields: FnResult, made: Aaa, paired: Bool) raises:
    var shape = ip_one(len(made.points) // 2)
    _write_pairs(fields, 0, made.points, shape, paired)
    _write_pairs(fields, 1, made.values, shape, paired)
    _write_pairs(fields, 2, made.weights, shape, paired)


def fn_aaa_fit[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """aaa_fit(x, y, rtol, max_terms, clean_up, clean_up_tol). Arrays x, y; 0 whether rtol is given, 1 max_terms, 2 clean_up;
    floats rtol, clean_up_tol."""
    var where = String("mojolearn.interpolate.AAA")
    if q[unsafe_offset=IP_P + 1] < 1:
        raise Error("ValueError: `max_terms` must be an integer value greater than or equal to one.")
    var data = AaaData[DEVICE](a, q, where, q[unsafe_offset=IP_P + 2] != 0)
    var rtol = f[unsafe_offset=0] if q[unsafe_offset=IP_P] != 0 else dv(dpow(dw(2.220446049250313e-16), dw(0.75)))
    if rtol != rtol or f[unsafe_offset=1] != f[unsafe_offset=1]:
        raise Error("ValueError: " + where + ": rtol and clean_up_tol must be numbers")
    var made = aaa_fitted[DEVICE](data, rtol, q[unsafe_offset=IP_P + 1])
    var names: List[String] = [String("support_points"), String("support_values"), String("weights"), String("errors")]
    var fields = _fields_of(names^)
    if not made.met and len(made.errors) == q[unsafe_offset=IP_P + 1]:
        fields.notice(MEMBER_NOTICE_CATEGORY_RUNTIME, "AAA failed to converge within " + String(q[unsafe_offset=IP_P + 1]) + " iterations.")
    if q[unsafe_offset=IP_P + 2] != 0:
        _doublets(fields, _cleaned[DEVICE](data, data.paired, made, f[unsafe_offset=1]))
    data.keep()  # the runs above copied its words
    _write_support(fields, made, data.paired)
    ip_write(fields, 3, made.errors, ip_one(len(made.errors)))
    return fields^


def _support(a: FnIntPtr, q: FnIntPtr, first: Int, with_values: Bool, where: String, mut paired: Bool) raises -> Aaa:
    """The support points, their values and the weights of a request, from array `first` on (without the values: two arrays)."""
    var made = Aaa()
    made.points = _pairs(a, q, first, where, String("support_points"), paired)
    var next_at = first + 1
    if with_values:
        made.values = _pairs(a, q, next_at, where, String("support_values"), paired)
        next_at += 1
    made.weights = _pairs(a, q, next_at, where, String("weights"), paired)
    if (len(made.points) == 0 or len(made.weights) != len(made.points)
            or (with_values and len(made.values) != len(made.points))):
        raise Error(_no_support(where))
    return made^


def _no_support(where: String) -> String:
    return "ValueError: " + where + ": a support point has one value and one weight, and there is one at least"


def fn_aaa_evaluate[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """aaa_evaluate(z, support_points, support_values, weights): z of any shape."""
    var where = String("mojolearn.interpolate.aaa_evaluate")
    var paired = False
    var asked = InterpArray(a, q, 0)
    var points = InterpArray(a, q, 1)
    var values = InterpArray(a, q, 2)
    var weights = InterpArray(a, q, 3)
    if asked.lent or points.lent or values.lent or weights.lent:  # (each is read where it lies, and the values stay there)
        ip_needed(asked, where, String("z"))
        ip_needed(points, where, String("support_points"))
        ip_needed(values, where, String("support_values"))
        ip_needed(weights, where, String("weights"))
        if points.count() == 0 or weights.count() != points.count() or values.count() != points.count():
            raise Error(_no_support(where))
        paired = asked.pairs or points.pairs or values.pairs or weights.pairs
        var kinds: List[String] = [String("r")]
        var there = _fields_of(kinds^)
        there.dtypes[0] = FN_C128 if paired else FN_F64
        var kept = LentAnswers(True)
        var found = aaa_lent_values[DEVICE](asked, points, values, weights, paired)
        found.write(kept, there, 0, asked.dims)
        kept.give(there)
        return there^
    var z = _pairs(a, q, 0, where, String("z"), paired)
    var made = _support(a, q, 1, True, where, paired)
    var fields = ip_field(String("r"))
    _write_pairs(fields, 0, aaa_values[DEVICE](z, made.points, made.values, made.weights), asked.dims, paired)
    return fields^


def fn_aaa_zeros[DEVICE: Bool](roots: Bool, a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """aaa_poles(support_points, weights), or (roots) aaa_roots(support_points, support_values, weights)."""
    var where = String("mojolearn.interpolate.") + ("aaa_roots" if roots else "aaa_poles")
    var paired = False
    var made = _support(a, q, 0, roots, where, paired)
    var above = made.weights.copy()
    if roots:
        for j in range(len(above) // 2):  # small-loop(the support points): the weights times the values
            var own = z_mul(number_at(made.weights, j), number_at(made.values, j))
            above[2 * j] = dv(own[0])
            above[2 * j + 1] = dv(own[1])
    var found = zeros_of_fractions[DEVICE](made.points, above, not paired)
    var fields = ip_field(String("roots") if roots else String("poles"))
    _write_pairs(fields, 0, found, ip_one(len(found) // 2), True)
    return fields^


def fn_aaa_residues[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr) raises -> FnResult:
    """aaa_residues(support_points, support_values, weights): one a pole, in the poles' order."""
    var where = String("mojolearn.interpolate.aaa_residues")
    var paired = False
    var made = _support(a, q, 0, True, where, paired)
    var poles = zeros_of_fractions[DEVICE](made.points, made.weights, not paired)
    var near = made.points.copy()
    var found = residues_at[DEVICE](poles, InterpArray(near, ip_one(len(near))), made.points, made.values, made.weights)
    _ = len(near)  # read through its address above, which waits
    var words = List[Float64](capacity=len(poles))
    for k in range(len(poles) // 2):  # PACK: the residues
        words.append(found[4 * k])
        words.append(found[4 * k + 1])
    var fields = ip_field(String("residues"))
    _write_pairs(fields, 0, words, ip_one(len(words) // 2), True)
    return fields^


def fn_aaa_clean_up[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr) raises -> FnResult:
    """aaa_clean_up(x, y, support_points, support_values, weights, cleanup_tol). Float 0 the tolerance."""
    var where = String("mojolearn.interpolate.aaa_clean_up")
    if f[unsafe_offset=0] != f[unsafe_offset=0]:
        raise Error("ValueError: " + where + ": cleanup_tol must be a number")
    var data = AaaData[DEVICE](a, q, where, True)
    var paired = data.paired
    var made = _support(a, q, 2, True, where, paired)
    var spurious = _cleaned[DEVICE](data, paired, made, f[unsafe_offset=0])
    data.keep()  # the runs above copied its words
    var names: List[String] = [String("support_points"), String("support_values"), String("weights")]
    var fields = _fields_of(names^)
    _doublets(fields, spurious)
    _write_support(fields, made, paired)
    return fields^
