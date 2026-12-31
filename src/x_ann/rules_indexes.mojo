# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DISTANCES AN INDEX ANSWERS, AS FORMULAS OF THE QUERY AND OF WHAT IT STORES (lane w1250), answered by
neighbors/rule_rows_searches.mojo. Which rows a search finds is its choice and constant between two choices; how far they are is, for
the query q, a stored row x of the list with centre c, and r = q - c

  CagraIndex, IVFIndex   |q - x|^2, or its root with IVFIndex(metric='euclidean'): in q, and in the rows the index was fitted on
  IVFSQIndex             |r - (vmin + code delta)|^2, the row as its eight-bit codes give it back
  IVFPQIndex             |r - (its codebook rows, one after another)|^2
  IVFRaBitQIndex         |r|^2 + N^2 - 2 (N / f) r . v, N the norm of the row's residual, f its correction factor, and
                         v = R' b / sqrt D the direction its D signs b stand for, R = H S the signed Walsh-Hadamard transform of x_ann/ivf_rabitq_core.mojo

The codes, the centres and the codebooks are held in the last three: in q alone. A place a search left empty (row -1, distance inf) is
constant. Two equal rows: the root of 0 has the slope 0.

CARE: once per node, output and set of shapes. A recorded call reads the index's arrays (an IVFIndex' rows from its device, once per
fit). State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall, RULE_GE
from autograd.function_rule_rows import _row
from autograd.function_rule_state import RuleStatement, stated_checked
from autograd.function_rule_steps import _counting, _index, _spread
from autograd.member_family import MEMBER_FIT_ROWS
from autograd.rule_sparse import sparse_lines
from x_ann.ivf_rabitq_core import rq_pow2, rq_sign

comptime _MOST_SIGNS = 4096


def indexes_reads(call: RuleCall, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
    """The rows found, then what the class keeps of its rows; False: no rule for these arguments."""
    var x = call.array("X")
    if x < 0 or call.in_shapes[x].ndim != 2 or call.out_shape.ndim != 2:
        return False
    var d = call.in_shapes[x].d[1]
    names.append(String("#@output 1"))
    dims.append(call.out_shape.dims())
    var fitted = call.array(MEMBER_FIT_ROWS)
    if call.name.startswith("CagraIndex."):
        var n = call.whole("#dataset_", 0)
        if fitted < 0:
            names.append(String("dataset_"))
            dims.append([n, d])
        return n > 0 and (fitted < 0 or call.in_shapes[fitted].d[0] == n)
    var n = call.whole("#list_indices_", 0)
    var lists = call.whole("#centers_", 0)
    if n < 1 or lists < 1:
        return False
    if call.name.startswith("IVFIndex."):
        if fitted >= 0:
            return call.in_shapes[fitted].d[0] == n  # (rows that extend added are no rows of the fit)
        names.append(String("#list_indices_"))
        dims.append([n])
        names.append(String("list_data_"))
        dims.append([n, d])
        return True
    names.append(String("#list_indices_"))
    dims.append([n])
    names.append(String("#list_offsets_"))
    dims.append([lists + 1])
    names.append(String("centers_"))
    dims.append([lists, d])
    if call.name.startswith("IVFSQIndex."):
        names.append(String("#codes_"))
        dims.append([n, d])
        names.append(String("sq_vmin_"))
        dims.append([1, d])
        names.append(String("sq_delta_"))
        dims.append([1, d])
        return True
    if call.name.startswith("IVFPQIndex."):
        var parts = call.whole("pq_dim", 4)
        names.append(String("#codes_"))
        dims.append([n, parts])
        names.append(String("codebooks_"))
        dims.append([parts * (1 << call.whole("pq_bits", 8)), (d + parts - 1) // parts])
        return True
    names.append(String("#_code_bytes"))
    dims.append([n, 4 * ((rq_pow2(d) + 31) // 32)])
    names.append(String("norms_"))
    dims.append([n, 1])
    names.append(String("ip_factors_"))
    dims.append([n, 1])
    return rq_pow2(d) <= _MOST_SIGNS and _seed(call) >= 0


def _seed(call: RuleCall) -> Int:
    """The low 32 bits of the fit's seed, all that its signs read; -1 for a seed a float64 does not hold."""
    var at = call.at("#whole seed_")
    if at < 0 or len(call.values[at].numbers) != 1 or abs(call.values[at].numbers[0]) > 9007199254740991.0:
        return -1
    return Int(call.values[at].numbers[0]) & 0xFFFFFFFF


def indexes_state(call: RuleCall, mut s: RuleStatement) raises -> Int:
    var x = s.arg(String("X"))
    var n = s.p.dim(x, 0)
    var d = s.p.dim(x, 1)
    var k = call.out_shape.d[1]
    var e = n * k
    var found = s.p.line(s.others[0])
    var none = s.p.full([e], Float32(0))
    var there = s.hold(s.p.compare(RULE_GE, found, none))
    var at = s.hold(s.p.pick(there, found, none))
    var asked = s.p.line(_spread(s.p, s.p.reshape(_counting(s.p, n), [n, 1]), [n, k]))
    var q = _index(s.p, x, [asked], [e])  # (e, d)
    var made: Int
    if call.name.startswith("CagraIndex.") or call.name.startswith("IVFIndex."):
        var rows = s.arg(String(MEMBER_FIT_ROWS))
        if rows < 0 and call.name.startswith("CagraIndex."):
            rows = s.others[1]
        elif rows < 0:
            var slots = _slots(s, s.others[1])  # (first: `s` is written by the call)
            rows = _index(s.p, s.others[2], [slots], [s.p.dim(s.others[2], 0)])
        made = _squares(s, s.p.sub(q, _index(s.p, rows, [at], [e])))
        if call.text("metric", String("sqeuclidean")) == "euclidean":
            made = s.formula(String("where(gt(q,0),sqrt(where(gt(q,0),q,1)),0)"), [String("q")], [made])
    else:
        made = _by_codes(call, s, q, at, e, d)
    # (an empty place holds inf, a constant; every other place is checked here)
    s.loose = True
    stated_checked(s, s.p.pick(there, made, none), s.p.pick(there, s.p.line(s.answer), none))
    return s.p.pick(there, made, s.p.line(s.answer))


def _squares(mut s: RuleStatement, apart: Int) raises -> Int:
    return s.p.line(s.p.sum(s.p.mul(apart, apart), [1]))


def _slots(mut s: RuleStatement, numbers: Int) raises -> Int:
    """Where each row stands among the lists: the inverse of the rows' numbers in the lists' order."""
    return s.p.line(s.places(_row(s, numbers), False))


def _by_codes(call: RuleCall, mut s: RuleStatement, q: Int, at: Int, e: Int, d: Int) raises -> Int:
    var numbers = s.others[1]
    var n = s.p.shapes[numbers].count()
    var lists = _index(s.p, s.hold(sparse_lines(s, s.others[2], n)), [_slots(s, numbers)], [n])
    var apart = s.p.sub(q, _index(s.p, s.others[3], [_index(s.p, lists, [at], [e])], [e]))
    var codes = _index(s.p, s.others[4], [at], [e])
    if call.name.startswith("IVFSQIndex."):
        return _squares(s, s.p.sub(apart, s.p.add(s.p.mul(codes, s.others[6]), s.others[5])))
    if call.name.startswith("IVFPQIndex."):
        var parts = s.p.dim(codes, 1)
        var length = s.p.dim(s.others[5], 1)
        var each = s.p.dim(s.others[5], 0) // parts
        var places = s.p.line(s.p.add(codes, s.p.scale(_row(s, _counting(s.p, parts)), Float32(each))))
        var given_back = s.p.reshape(_index(s.p, s.others[5], [places], [e * parts]), [e, parts * length])
        return _squares(s, s.p.sub(s.p.pad(apart, 1, 0, parts * length - d) if parts * length > d else apart, given_back))
    # RaBitQ: the signs, eight a byte, the lowest first
    var width = rq_pow2(d)
    var bytes = s.p.dim(codes, 1)
    var steps = List[Int]()
    var step = 1.0
    for _ in range(8):  # small-loop(a byte's bits)
        steps.append(s.p.full([1, 1, 1], Float32(step)))
        step *= 2.0
    var bits = s.formula(String("2*(floor(v/p)-2*floor(v/(2*p)))-1"), [String("v"), String("p")],
                         [s.p.reshape(codes, [e, bytes, 1]), s.p.join(steps, 2)])
    var signs = s.p.narrow(s.p.reshape(bits, [e, 8 * bytes]), 1, 0, width)
    # the transform by its butterflies, which is its own transpose
    var half = 1
    while half < width:  # small-loop(log2 of the columns)
        var pairs = s.p.reshape(signs, [e, width // (2 * half), 2, half])
        var a = s.p.narrow(pairs, 2, 0, 1)
        var b = s.p.narrow(pairs, 2, 1, 1)
        signs = s.p.reshape(s.p.join([s.p.add(a, b), s.p.sub(a, b)], 2), [e, width])
        half *= 2
    var flips = List[Int]()
    var seed = _seed(call)
    var j = 0
    while j < d:  # small-loop(runs of columns whose sign is the same, once a node)
        var first = j
        while j < d and rq_sign(seed, j) == rq_sign(seed, first):
            j += 1
        flips.append(s.p.full([1, j - first], Float32(-1.0 if rq_sign(seed, first) else 1.0)))
    var along = s.hold(s.p.mul(s.p.narrow(signs, 1, 0, d), s.p.join(flips, 1)))
    var norm = s.p.line(_index(s.p, s.others[5], [at], [e]))
    var factor = s.p.line(_index(s.p, s.others[6], [at], [e]))
    var by = s.p.line(s.p.sum(s.p.mul(apart, along), [1]))
    return s.formula(String("where(gt(f,0),r+n*n-2*n*t/(w*where(gt(f,0),f,1)),r)"),
                     [String("f"), String("r"), String("n"), String("t"), String("w")],
                     [factor, _squares(s, apart), norm, by, s.constant(Float64(width))])
