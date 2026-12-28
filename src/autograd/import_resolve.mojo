# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Static shape resolution of an ONNX import graph read by
autograd/import_reader.mojo: every value's shape and dtype from the inputs'
resolved shapes, with the integer shape subgraphs (`Shape`, `Gather` on
shapes, `Concat` of ints, `Range`, `ConstantOfShape`, integer
`Reshape`/`Slice`/`Unsqueeze`/`Cast`, integer arithmetic) folded into
description integers. The rules, their order of evaluation and the refusal
texts are importers/_graph.py `resolve`'s, so both readers give the same
`Resolved`.

`onnx_resolve(handle, names, flat)`: `names` the inputs given a shape,
`flat` their dims as (rank, d0 .. d(rank-1)) runs. Returns [words, strings]:
  MAGIC, VERSION, status (0, or 4 with a message string),
  n_shapes, (name, dtype, rank, dims ...) ...,
  n_folded, (name, count, values ...) ...,
  n_no_rule, names ...,
  n_problems, (name, op or -1, reason) ...
Never refuses a graph it cannot resolve: the problems (an input axis left
open, a data-dependent shape, inconsistent shapes) are listed and the nodes
with no shape rule named, for the lowering to report with its own refusals."""
# cpu-route: model file parsing. Resolving shapes is part of the explicit
# input step before the runtime: it walks nodes, dims and integer shape
# constants on the host, never tensor element values of floating type (one
# exception, lane onnx-ops-3: the three one-element bounds of a float Range,
# read for its length, which is a shape).

from std.memory import bitcast

from core.checked_size import checked_add, checked_count, checked_mul
from core.memory_room import memory_room

# lane w464a (2026-12-17): the folded integers a resolution may hold. Folding is an optimisation (the lowering computes
# an unfolded ConstantOfShape, Expand, Bernoulli or operator on the executor), so a fold whose result is far larger than
# the model's own bytes is left unfolded instead of being made from a few bytes of description (a ConstantOfShape of
# (10**12,) in a 100-byte file). The room is the model's bytes (every buffer the reader holds) plus FOLD_FLOOR_WORDS, so
# no model of any size is refused for its size; shape vectors (FOLD_SHAPE_WORDS or fewer integers: what Shape and Size
# give) are always kept, which bounds them by the node count, and so is an integer Range (`_r_range`).
comptime FOLD_FLOOR_WORDS = 1 << 24
comptime FOLD_SHAPE_WORDS = 64
from autograd.import_einsum import einsum_out_shape, einsum_spec
from autograd.import_reader import (
    AK_FLOAT, AK_FLOATS, AK_INT, AK_INTS, AK_STRING, AK_TENSOR, BUF_BLOB, BUF_MODEL, DT_BOOL, DT_F16, DT_F32, DT_F64,
    DT_I32, DT_I64,
    FATAL_PREFIX, TRec,
    GNode, GValue, ONNX_BAD_VALUE, ONNX_READ_MAGIC, ONNX_READ_VERSION, OnnxGraph, S_EMPTY, StrTab,
    _last_attr, dtype_name, fatal_text, fmt_list, fmt_tuple, ir_dtype, is_fatal, is_int_dtype,
    onnx_dtype_name, onnx_graph, py_repr,
)


@fieldwise_init
struct ROut(Copyable, Movable):
    """One output of a shape rule: static shape, dtype, folded integers."""
    var shape: List[Int]
    var dtype: Int
    var has_f: Bool
    var f: List[Int]


@fieldwise_init
struct MaybeInts(Copyable, Movable):
    var ok: Bool
    var v: List[Int]


def _out(shape: List[Int], dtype: Int) -> ROut:
    return ROut(shape.copy(), dtype, False, List[Int]())


def _outf(shape: List[Int], dtype: Int, f: MaybeInts) -> ROut:
    return ROut(shape.copy(), dtype, f.ok, f.v.copy())


def _fatal(msg: String) -> Error:
    return Error(String(FATAL_PREFIX) + msg)


struct RCtx(Movable):
    """What resolve knows: the shapes and dtypes (S, D) and the folded
    integers (F), each in Python dict order (first insertion keeps its place)."""
    var s_slot: Dict[Int, Int]
    var s_name: List[Int]
    var s_shape: List[List[Int]]
    var s_dtype: List[Int]
    var f_slot: Dict[Int, Int]
    var f_name: List[Int]
    var f_vals: List[List[Int]]
    # lane onnx-ops-5: a NonMaxSuppression node was resolved (its readers are analysed by the lowering)
    var has_nms: Bool
    # lane onnx-ops-5: the outputs of Bernoulli nodes that sample (a `seed` attribute and probabilities that are
    # not statically 0 or 1): their probabilities are data, not description
    var bern_sampled: Dict[Int, Bool]
    # lane w464a: the integers still foldable (FOLD_FLOOR_WORDS plus the model's bytes, set by `_resolve`)
    var fold_room: Int

    def __init__(out self):
        self.s_slot = Dict[Int, Int]()
        self.s_name = List[Int]()
        self.s_shape = List[List[Int]]()
        self.s_dtype = List[Int]()
        self.f_slot = Dict[Int, Int]()
        self.f_name = List[Int]()
        self.f_vals = List[List[Int]]()
        self.has_nms = False
        self.bern_sampled = Dict[Int, Bool]()
        self.fold_room = FOLD_FLOOR_WORDS

    def can_fold(self, count: Int) -> Bool:
        """A fold of `count` integers fits the room left (asked once per node, before the fold is made)."""
        return count <= self.fold_room

    def has(self, name: Int) -> Bool:
        return name in self.s_slot

    def set(mut self, name: Int, shape: List[Int], dtype: Int):
        var got = self.s_slot.get(name)
        if got:
            self.s_shape[got.value()] = shape.copy()
            self.s_dtype[got.value()] = dtype
        else:
            self.s_slot[name] = len(self.s_name)
            self.s_name.append(name)
            self.s_shape.append(shape.copy())
            self.s_dtype.append(dtype)

    def shape(self, name: Int) raises -> List[Int]:
        var got = self.s_slot.get(name)
        if not got:
            raise _fatal("no shape for value " + String(name))
        return self.s_shape[got.value()].copy()

    def dtype(self, name: Int) raises -> Int:
        var got = self.s_slot.get(name)
        if not got:
            raise _fatal("no dtype for value " + String(name))
        return self.s_dtype[got.value()]

    def set_f(mut self, name: Int, vals: List[Int]):
        var got = self.f_slot.get(name)
        if got:
            self.f_vals[got.value()] = vals.copy()
        else:
            self.f_slot[name] = len(self.f_name)
            self.f_name.append(name)
            self.f_vals.append(vals.copy())

    def maybe_ints(mut self, g: OnnxGraph, name: Int) -> MaybeInts:
        """The folded integers of `name` (an integer initializer's are
        recorded as folded on first use), or none."""
        var got = self.f_slot.get(name)
        if got:
            return MaybeInts(True, self.f_vals[got.value()].copy())
        var k = g.init_of(name)
        if k >= 0 and is_int_dtype(g.inits[k].dtype):
            self.set_f(name, g.inits[k].ints)
            return MaybeInts(True, g.inits[k].ints.copy())
        return MaybeInts(False, List[Int]())

    def ints(mut self, g: OnnxGraph, name: Int, what: String) raises -> List[Int]:
        var v = self.maybe_ints(g, name)
        if not v.ok:
            raise Error(what + " '" + g.st.text(name) + "' is computed from tensor values (a data-dependent shape)")
        return v.v.copy()


# ------------------------------------------------------------- attributes --

def _attr_ix(g: OnnxGraph, n: GNode, name: String) -> Int:
    return _last_attr(g.st, n.attrs, name)


def _has(g: OnnxGraph, n: GNode, name: String) -> Bool:
    return _attr_ix(g, n, name) >= 0


def _ai(g: OnnxGraph, n: GNode, name: String, default: Int) raises -> Int:
    var k = _attr_ix(g, n, name)
    if k < 0:
        return default
    if n.attrs[k].kind != AK_INT:
        raise _fatal("attribute '" + name + "' of " + g.st.text(n.name) + " is not an int")
    return n.attrs[k].i


def _ail(g: OnnxGraph, n: GNode, name: String, mut dst: List[Int]) raises -> Bool:
    """The ints attribute `name` into dst; False when absent."""
    var k = _attr_ix(g, n, name)
    if k < 0:
        return False
    if n.attrs[k].kind != AK_INTS:
        raise _fatal("attribute '" + name + "' of " + g.st.text(n.name) + " is not a list of ints")
    dst = n.attrs[k].ints.copy()
    return True


def _as(g: OnnxGraph, n: GNode, name: String, default: String) raises -> String:
    var k = _attr_ix(g, n, name)
    if k < 0:
        return default
    if n.attrs[k].kind != AK_STRING:
        raise _fatal("attribute '" + name + "' of " + g.st.text(n.name) + " is not a string")
    return g.st.text(n.attrs[k].s)


def _in(n: GNode, i: Int) raises -> Int:
    """Input i of n (Python's n.inputs[i])."""
    if i >= len(n.inputs):
        raise _fatal("node " + String(n.name) + " has no input " + String(i))
    return n.inputs[i]


def _has_in(n: GNode, i: Int) -> Bool:
    """`len(n.inputs) > i and n.inputs[i]`."""
    return len(n.inputs) > i and n.inputs[i] != S_EMPTY


# ----------------------------------------------------------------- shapes --

def _numel(s: List[Int]) raises -> Int:
    # lane w464 (2026-12-17): the shared checked product. The shapes come from the file (initializer dims, graph
    # input dims, Reshape / ConstantOfShape targets); a product that wrapped could match an element count and let a
    # shape far larger than its data through, and the folds and the lowering size their buffers and loops by it.
    # Once per node of the graph at import, never per element.
    return checked_count(s, "an ONNX value's shape")


def _slice(s: List[Int], a: Int, b: Int) -> List[Int]:
    """s[a:b] for 0 <= a, b clamped to len(s)."""
    var out = List[Int]()
    var e = b if b < len(s) else len(s)
    for i in range(a, e):  # cpu-route: model file parsing (one per axis)
        out.append(s[i])
    return out^


def _cat(a: List[Int], b: List[Int]) -> List[Int]:
    var out = a.copy()
    for i in range(len(b)):  # cpu-route: model file parsing (one per axis)
        out.append(b[i])
    return out^


def _norm_axis(a: Int, rank: Int, what: String = "axis") raises -> Int:
    var hi = rank if rank > 1 else 1
    if not (-rank <= a and a < hi):
        raise Error(what + " " + String(a) + " is out of range for rank " + String(rank))
    return a + rank if a < 0 else a


def _bcast(shapes: List[List[Int]]) raises -> List[Int]:
    var rank = 0
    for j in range(len(shapes)):  # cpu-route: model file parsing (the operands)
        if len(shapes[j]) > rank:
            rank = len(shapes[j])
    var out = List[Int]()
    for i in range(rank):  # cpu-route: model file parsing (one step per axis)
        var d = 1
        for j in range(len(shapes)):  # cpu-route: model file parsing (the operands)
            var k = i - (rank - len(shapes[j]))
            if k < 0 or shapes[j][k] == 1:
                continue
            if d != 1 and shapes[j][k] != d:
                var msg = String("shapes ")
                for q in range(len(shapes)):  # cpu-route: model file parsing (the operands)
                    if q > 0:
                        msg += ", "
                    msg += fmt_tuple(shapes[q])
                raise Error(msg + " do not broadcast")
            d = shapes[j][k]
        out.append(d)
    return out^


def _bcast2(a: List[Int], b: List[Int]) raises -> List[Int]:
    var s = List[List[Int]]()
    s.append(a.copy())
    s.append(b.copy())
    return _bcast(s)


def _strides(shape: List[Int]) -> List[Int]:
    var st = List[Int](length=len(shape), fill=1)
    var i = len(shape) - 2
    while i >= 0:  # cpu-route: model file parsing (one step per axis)
        st[i] = st[i + 1] * shape[i + 1]
        i -= 1
    return st^


def _bcast_values(vals: List[Int], shape: List[Int], out_shape: List[Int]) raises -> List[Int]:
    """Row-major folded integers of `vals` (shape `shape`) broadcast to `out_shape`."""
    if shape == out_shape:
        return vals.copy()
    var pad = List[Int]()
    for _ in range(len(out_shape) - len(shape)):  # cpu-route: model file parsing (one per axis)
        pad.append(1)
    for i in range(len(shape)):  # cpu-route: model file parsing (one per axis)
        pad.append(shape[i])
    var st = _strides(pad)
    for i in range(len(pad)):  # cpu-route: model file parsing (one per axis)
        if pad[i] == 1:
            st[i] = 0
    var ost = _strides(out_shape)
    var out = List[Int]()
    for flat in range(_numel(out_shape)):  # cpu-route: model file parsing (folded shape integers)
        var src = 0
        for i in range(len(ost)):  # cpu-route: model file parsing (one per axis)
            src += ((flat // ost[i]) % out_shape[i]) * st[i]
        if src >= len(vals):
            raise _fatal("folded values do not cover their shape")
        out.append(vals[src])
    return out^


def _int_div(a: Int, b: Int) raises -> Int:
    if b == 0:
        raise Error("integer division by zero in a shape computation")
    var q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


def _is_fold_bin(op: String) -> Bool:
    return (op == "Add" or op == "Sub" or op == "Mul" or op == "Div" or op == "Equal" or op == "Less"
            or op == "Greater" or op == "LessOrEqual" or op == "GreaterOrEqual" or op == "And" or op == "Or"
            or op == "Max" or op == "Min")


def _fold_bin(op: String, a: Int, b: Int) raises -> Int:
    if op == "Add":
        return a + b
    if op == "Sub":
        return a - b
    if op == "Mul":
        return a * b
    if op == "Div":
        return _int_div(a, b)
    if op == "Equal":
        return 1 if a == b else 0
    if op == "Less":
        return 1 if a < b else 0
    if op == "Greater":
        return 1 if a > b else 0
    if op == "LessOrEqual":
        return 1 if a <= b else 0
    if op == "GreaterOrEqual":
        return 1 if a >= b else 0
    if op == "And":
        return 1 if (a != 0 and b != 0) else 0
    if op == "Or":
        return 1 if (a != 0 or b != 0) else 0
    if op == "Max":
        return a if a >= b else b
    return a if a <= b else b


def _bool_result(op: String) -> Bool:
    return (op == "Equal" or op == "Less" or op == "Greater" or op == "LessOrEqual" or op == "GreaterOrEqual"
            or op == "And" or op == "Or" or op == "Not")


def _ceil_div(a: Int, b: Int) -> Int:
    """Python's -(-a // b)."""
    return -((-a) // b)


# ------------------------------------------------------------------ rules --

def _r_unary(mut c: RCtx, g: OnnxGraph, n: GNode, op: String) raises -> List[ROut]:
    var x = _in(n, 0)
    var dt = DT_BOOL if op == "Not" else c.dtype(x)
    var res = List[ROut]()
    var folded = MaybeInts(False, List[Int]())
    if op == "Identity" or op == "Neg" or op == "Abs" or op == "Not":
        var v = c.maybe_ints(g, x)
        if v.ok:
            folded.ok = True
            for i in range(len(v.v)):  # cpu-route: model file parsing (folded shape integers)
                var a = v.v[i]
                if op == "Identity":
                    folded.v.append(a)
                elif op == "Neg":
                    folded.v.append(-a)
                elif op == "Abs":
                    folded.v.append(abs(a))
                else:
                    folded.v.append(1 if a == 0 else 0)
    res.append(_outf(c.shape(x), dt, folded))
    return res^


def _r_dropout(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    var s = c.shape(_in(n, 0))
    var res = List[ROut]()
    res.append(_out(s, c.dtype(_in(n, 0))))
    res.append(_out(s, DT_BOOL))
    while len(res) > len(n.outputs):  # cpu-route: model file parsing (node outputs)
        _ = res.pop()
    return res^


def _r_binary(mut c: RCtx, g: OnnxGraph, n: GNode, op: String) raises -> List[ROut]:
    var ins = List[Int]()
    for i in range(len(n.inputs)):  # cpu-route: model file parsing (the operands)
        if n.inputs[i] != S_EMPTY:
            ins.append(n.inputs[i])
    if len(ins) == 0:
        raise Error("no inputs")
    var shapes = List[List[Int]]()
    for i in range(len(ins)):  # cpu-route: model file parsing (the operands)
        shapes.append(c.shape(ins[i]))
    var out_shape = _bcast(shapes)
    var dt = DT_BOOL if _bool_result(op) else c.dtype(ins[0])
    var vals = List[MaybeInts]()
    var all_ok = True
    for i in range(len(ins)):  # cpu-route: model file parsing (the operands)
        var v = c.maybe_ints(g, ins[i])
        all_ok = all_ok and v.ok
        vals.append(v^)
    var folded = MaybeInts(False, List[Int]())
    if _is_fold_bin(op) and all_ok and c.can_fold(_numel(out_shape)):
        var acc = _bcast_values(vals[0].v, shapes[0], out_shape)
        for j in range(1, len(ins)):  # cpu-route: model file parsing (the operands)
            var other = _bcast_values(vals[j].v, shapes[j], out_shape)
            var m = len(acc) if len(acc) < len(other) else len(other)
            var nxt = List[Int]()
            for k in range(m):  # cpu-route: model file parsing (folded shape integers)
                nxt.append(_fold_bin(op, acc[k], other[k]))
            acc = nxt^
        folded = MaybeInts(True, acc^)
    var res = List[ROut]()
    res.append(_outf(out_shape, dt, folded))
    return res^


def _r_where(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    if len(n.inputs) < 3:
        raise _fatal("Where needs three inputs")
    var cond = n.inputs[0]
    var a = n.inputs[1]
    var b = n.inputs[2]
    var shapes = List[List[Int]]()
    shapes.append(c.shape(cond))
    shapes.append(c.shape(a))
    shapes.append(c.shape(b))
    var out_shape = _bcast(shapes)
    var vc = c.maybe_ints(g, cond)
    var va = c.maybe_ints(g, a)
    var vb = c.maybe_ints(g, b)
    var folded = MaybeInts(False, List[Int]())
    if vc.ok and va.ok and vb.ok and c.can_fold(_numel(out_shape)):
        var xc = _bcast_values(vc.v, shapes[0], out_shape)
        var xa = _bcast_values(va.v, shapes[1], out_shape)
        var xb = _bcast_values(vb.v, shapes[2], out_shape)
        folded.ok = True
        var m = len(xc)
        if len(xa) < m:
            m = len(xa)
        if len(xb) < m:
            m = len(xb)
        for k in range(m):  # cpu-route: model file parsing (folded shape integers)
            folded.v.append(xa[k] if xc[k] != 0 else xb[k])
    var res = List[ROut]()
    res.append(_outf(out_shape, c.dtype(a), folded))
    return res^


def _r_same(mut c: RCtx, n: GNode) raises -> List[ROut]:
    var res = List[ROut]()
    res.append(_out(c.shape(_in(n, 0)), c.dtype(_in(n, 0))))
    return res^


def _r_matmul(mut c: RCtx, n: GNode) raises -> List[ROut]:
    var a = c.shape(_in(n, 0))
    var b = c.shape(_in(n, 1))
    if len(a) == 0 or len(b) == 0:
        raise Error("MatMul of a scalar")
    var sq_a = len(a) == 1
    var sq_b = len(b) == 1
    var a2 = a.copy()
    if sq_a:
        a2 = List[Int]()
        a2.append(1)
        a2.append(a[0])
    var b2 = b.copy()
    if sq_b:
        b2.append(1)
    if a2[len(a2) - 1] != b2[len(b2) - 2]:
        raise Error("inner dimensions differ: " + fmt_tuple(a) + " @ " + fmt_tuple(b))
    var out = _bcast2(_slice(a2, 0, len(a2) - 2), _slice(b2, 0, len(b2) - 2))
    out.append(a2[len(a2) - 2])
    out.append(b2[len(b2) - 1])
    if sq_a:
        var last = out[len(out) - 1]
        _ = out.pop()
        _ = out.pop()
        out.append(last)
    if sq_b:
        _ = out.pop()
    var res = List[ROut]()
    res.append(_out(out, c.dtype(_in(n, 0))))
    return res^


def _r_gemm(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    var a = c.shape(_in(n, 0))
    var b = c.shape(_in(n, 1))
    if len(a) != 2 or len(b) != 2:
        raise Error("Gemm needs 2-D operands, got " + fmt_tuple(a) + " and " + fmt_tuple(b))
    var ta = _ai(g, n, "transA", 0)
    var tb = _ai(g, n, "transB", 0)
    var m = a[1] if ta != 0 else a[0]
    var k = a[0] if ta != 0 else a[1]
    var k2 = b[1] if tb != 0 else b[0]
    var nn = b[0] if tb != 0 else b[1]
    if k != k2:
        raise Error("inner dimensions differ: " + fmt_tuple(a) + " and " + fmt_tuple(b) + " (transA="
                    + String(ta) + ", transB=" + String(tb) + ")")
    var mn = List[Int]()
    mn.append(m)
    mn.append(nn)
    if len(n.inputs) > 2 and n.inputs[2] != S_EMPTY:
        var bs = c.shape(n.inputs[2])
        if len(_bcast2(bs, mn)) != 2:
            raise Error("bias " + fmt_tuple(bs) + " does not broadcast to " + fmt_tuple(mn))
    var res = List[ROut]()
    res.append(_out(mn, c.dtype(_in(n, 0))))
    return res^


def _r_norm_last(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    var s = c.shape(_in(n, 0))
    var res = List[ROut]()
    res.append(_out(s, c.dtype(_in(n, 0))))
    if len(n.outputs) > 1:
        var ax = _norm_axis(_ai(g, n, "axis", -1), len(s))
        var stat = _slice(s, 0, ax)
        for _ in range(len(s) - ax):  # cpu-route: model file parsing (one per axis)
            stat.append(1)
        for _ in range(len(n.outputs) - 1):  # cpu-route: model file parsing (node outputs)
            res.append(_out(stat, DT_F32))
    return res^


def _r_batchnorm(mut c: RCtx, n: GNode) raises -> List[ROut]:
    var s = c.shape(_in(n, 0))
    var res = List[ROut]()
    res.append(_out(s, c.dtype(_in(n, 0))))
    if len(n.outputs) > 1:
        if len(s) < 2:
            raise Error("BatchNormalization needs a channel axis")
        var ch = List[Int]()
        ch.append(s[1])
        for _ in range(len(n.outputs) - 1):  # cpu-route: model file parsing (node outputs)
            res.append(_out(ch, c.dtype(_in(n, 0))))
    return res^


def _r_transpose(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    var s = c.shape(_in(n, 0))
    var r = len(s)
    var perm = List[Int]()
    if not _ail(g, n, "perm", perm):
        var i = r - 1
        while i >= 0:  # cpu-route: model file parsing (one per axis)
            perm.append(i)
            i -= 1
    var seen = List[Int](length=r, fill=0)
    var bad = len(perm) != r
    for i in range(len(perm)):  # cpu-route: model file parsing (one per axis)
        var p = _norm_axis(perm[i], r, "perm entry")
        if not bad:
            seen[p] += 1
    for i in range(r):  # cpu-route: model file parsing (one per axis)
        if seen[i] != 1:
            bad = True
    if bad:
        raise Error("perm " + fmt_tuple(perm) + " is not a permutation of rank " + String(r))
    var out = List[Int]()
    for i in range(len(perm)):  # cpu-route: model file parsing (one per axis)
        out.append(s[_norm_axis(perm[i], r)])
    var v = c.maybe_ints(g, _in(n, 0))
    var folded = MaybeInts(False, List[Int]())
    if v.ok and r <= 1:
        folded = v^
    var res = List[ROut]()
    res.append(_outf(out, c.dtype(_in(n, 0)), folded))
    return res^


def _r_reshape(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    var x = _in(n, 0)
    var s = c.shape(x)
    var target = c.ints(g, _in(n, 1), "the target shape")
    var allowzero = _ai(g, n, "allowzero", 0)
    var neg = List[Int]()
    for i in range(len(target)):  # cpu-route: model file parsing (one per axis)
        if target[i] == -1:
            neg.append(i)
    if len(neg) > 1:
        raise Error("target shape " + fmt_tuple(target) + " has more than one -1")
    for i in range(len(target)):  # cpu-route: model file parsing (one per axis)
        var d = target[i]
        if d == 0 and allowzero == 0:
            if i >= len(s):
                raise Error("target shape " + fmt_tuple(target) + ": 0 at axis " + String(i)
                            + " has no input axis to copy")
            target[i] = s[i]
        elif d < -1:
            raise Error("target shape " + fmt_tuple(target) + " has a negative size")
    var total = _numel(s)
    if len(neg) > 0:
        # the other axes' product, checked (lane w464): the -1 axis counts as 1 for it, then is put back for the words
        target[neg[0]] = 1
        var rest = _numel(target)
        target[neg[0]] = -1
        if rest == 0 or total % rest != 0:
            raise Error("cannot reshape " + fmt_tuple(s) + " to " + fmt_tuple(target))
        target[neg[0]] = total // rest
    if _numel(target) != total:
        raise Error("cannot reshape " + fmt_tuple(s) + " to " + fmt_tuple(target))
    var res = List[ROut]()
    res.append(_outf(target, c.dtype(x), c.maybe_ints(g, x)))
    return res^


def _r_flatten(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    var s = c.shape(_in(n, 0))
    var ax0 = _ai(g, n, "axis", 1)
    var ax = ax0 + len(s) if ax0 < 0 else ax0
    if not (0 <= ax and ax <= len(s)):
        raise Error("axis " + String(ax0) + " is out of range for rank " + String(len(s)))
    var out = List[Int]()
    out.append(_numel(_slice(s, 0, ax)))
    out.append(_numel(_slice(s, ax, len(s))))
    var res = List[ROut]()
    res.append(_outf(out, c.dtype(_in(n, 0)), c.maybe_ints(g, _in(n, 0))))
    return res^


def _axes_of(mut c: RCtx, g: OnnxGraph, n: GNode, mut axes: List[Int]) raises -> Bool:
    """Axes from the second input (opset 13+) or the attribute; False when absent."""
    if _has_in(n, 1):
        axes = c.ints(g, n.inputs[1], "axes")
        return True
    return _ail(g, n, "axes", axes)


def _r_squeeze(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    var s = c.shape(_in(n, 0))
    var axes = List[Int]()
    var keep = List[Int]()
    if not _axes_of(c, g, n, axes):
        for i in range(len(s)):  # cpu-route: model file parsing (one per axis)
            if s[i] != 1:
                keep.append(s[i])
    else:
        var mark = List[Bool](length=len(s), fill=False)
        for i in range(len(axes)):  # cpu-route: model file parsing (one per axis)
            mark[_norm_axis(axes[i], len(s))] = True
        var bad = List[Int]()
        for i in range(len(s)):  # cpu-route: model file parsing (one per axis)
            if mark[i] and s[i] != 1:
                bad.append(i)
        if len(bad) > 0:
            raise Error("cannot squeeze axes " + fmt_list(bad) + " of " + fmt_tuple(s) + " (not size 1)")
        for i in range(len(s)):  # cpu-route: model file parsing (one per axis)
            if not mark[i]:
                keep.append(s[i])
    var res = List[ROut]()
    res.append(_outf(keep, c.dtype(_in(n, 0)), c.maybe_ints(g, _in(n, 0))))
    return res^


def _r_unsqueeze(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    var s = c.shape(_in(n, 0))
    var axes = List[Int]()
    if not _axes_of(c, g, n, axes):
        raise Error("no axes")
    var r = len(s) + len(axes)
    var mark = List[Int](length=r if r > 0 else 0, fill=0)
    for i in range(len(axes)):  # cpu-route: model file parsing (one per axis)
        mark[_norm_axis(axes[i], r)] += 1
    for i in range(r):  # cpu-route: model file parsing (one per axis)
        if mark[i] > 1:
            raise Error("repeated axes " + fmt_tuple(axes))
    var out = List[Int]()
    var j = 0
    for i in range(r):  # cpu-route: model file parsing (one per axis)
        if mark[i] > 0:
            out.append(1)
        else:
            out.append(s[j])
            j += 1
    var res = List[ROut]()
    res.append(_outf(out, c.dtype(_in(n, 0)), c.maybe_ints(g, _in(n, 0))))
    return res^


def _r_expand(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    var x = _in(n, 0)
    var target = c.ints(g, _in(n, 1), "the target shape")
    var sx = c.shape(x)
    var out = _bcast2(sx, target)
    var v = c.maybe_ints(g, x)
    var folded = MaybeInts(False, List[Int]())
    if v.ok and c.can_fold(_numel(out)):
        folded = MaybeInts(True, _bcast_values(v.v, sx, out))
    var res = List[ROut]()
    res.append(_outf(out, c.dtype(x), folded))
    return res^


def _r_concat(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    var ins = List[Int]()
    for i in range(len(n.inputs)):  # cpu-route: model file parsing (the operands)
        if n.inputs[i] != S_EMPTY:
            ins.append(n.inputs[i])
    if len(ins) == 0:
        raise _fatal("Concat without inputs")
    var shapes = List[List[Int]]()
    for i in range(len(ins)):  # cpu-route: model file parsing (the operands)
        shapes.append(c.shape(ins[i]))
    var r = len(shapes[0])
    var ax = _norm_axis(_ai(g, n, "axis", 0), r)
    if ax >= r:
        raise _fatal("Concat of scalars")
    for j in range(1, len(shapes)):  # cpu-route: model file parsing (the operands)
        var bad = len(shapes[j]) != r
        if not bad:
            for i in range(r):  # cpu-route: model file parsing (one per axis)
                if i != ax and shapes[j][i] != shapes[0][i]:
                    bad = True
        if bad:
            var msg = String("inputs of shapes ")
            for q in range(len(shapes)):  # cpu-route: model file parsing (the operands)
                if q > 0:
                    msg += ", "
                msg += fmt_tuple(shapes[q])
            raise Error(msg + " do not concatenate on axis " + String(ax))
    var out = shapes[0].copy()
    var tot = 0
    for j in range(len(shapes)):  # cpu-route: model file parsing (the operands)
        tot = checked_add(tot, shapes[j][ax], "an ONNX Concat's axis")  # lane w464a: the sum cannot wrap
    out[ax] = tot
    var all_ok = True
    var vals = List[MaybeInts]()
    for i in range(len(ins)):  # cpu-route: model file parsing (the operands)
        var v = c.maybe_ints(g, ins[i])
        all_ok = all_ok and v.ok
        vals.append(v^)
    var folded = MaybeInts(False, List[Int]())
    if r == 1 and all_ok:
        folded.ok = True
        for j in range(len(vals)):  # cpu-route: model file parsing (the operands)
            for k in range(len(vals[j].v)):  # cpu-route: model file parsing (folded shape integers)
                folded.v.append(vals[j].v[k])
    var res = List[ROut]()
    res.append(_outf(out, c.dtype(ins[0]), folded))
    return res^


def _r_split(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    var s = c.shape(_in(n, 0))
    var ax = _norm_axis(_ai(g, n, "axis", 0), len(s))
    if ax >= len(s):
        raise _fatal("Split of a scalar")
    var k = len(n.outputs)
    var sizes = List[Int]()
    if _has_in(n, 1):
        sizes = c.ints(g, n.inputs[1], "the split sizes")
    elif _ail(g, n, "split", sizes):
        pass
    else:
        var d = s[ax]
        if k == 0:
            raise _fatal("Split without outputs")
        if _has(g, n, "num_outputs"):
            var each = _ceil_div(d, k)
            for _ in range(k - 1):  # cpu-route: model file parsing (one per piece)
                sizes.append(each)
            sizes.append(d - each * (k - 1))
        elif d % k == 0:
            for _ in range(k):  # cpu-route: model file parsing (one per piece)
                sizes.append(d // k)
        else:
            raise Error("axis " + String(ax) + " of size " + String(d) + " does not split into " + String(k)
                        + " equal pieces")
    var tot = 0
    var mn = 0
    for i in range(len(sizes)):  # cpu-route: model file parsing (one per piece)
        tot += sizes[i]
        if i == 0 or sizes[i] < mn:
            mn = sizes[i]
    if len(sizes) != k or tot != s[ax] or mn < 0:
        raise Error("split sizes " + fmt_tuple(sizes) + " do not cover axis " + String(ax) + " of " + fmt_tuple(s)
                    + " in " + String(k) + " outputs")
    var res = List[ROut]()
    for i in range(len(sizes)):  # cpu-route: model file parsing (one per piece)
        var o = s.copy()
        o[ax] = sizes[i]
        res.append(_out(o, c.dtype(_in(n, 0))))
    return res^


def _slice_range(start0: Int, end0: Int, step: Int, dim: Int, mut length: Int) raises -> Int:
    """ONNX Slice clamping of one axis: returns start, sets length."""
    if step == 0:
        raise Error("Slice step 0")
    var start = start0
    var end = end0
    if start < 0:
        start += dim
    if end < 0:
        end += dim
    if step > 0:
        start = min(max(start, 0), dim)
        end = min(max(end, 0), dim)
        length = max(0, _ceil_div(end - start, step))
    else:
        start = min(max(start, 0), dim - 1)
        end = min(max(end, -1), dim - 1)
        length = max(0, _ceil_div(start - end, -step))
    return start


def _r_slice(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    var x = _in(n, 0)
    var s = c.shape(x)
    var starts = c.ints(g, _in(n, 1), "the slice starts")
    var ends = c.ints(g, _in(n, 2), "the slice ends")
    var axes = List[Int]()
    if _has_in(n, 3):
        axes = c.ints(g, n.inputs[3], "the slice axes")
    else:
        for i in range(len(starts)):  # cpu-route: model file parsing (one per sliced axis)
            axes.append(i)
    var steps = List[Int]()
    if _has_in(n, 4):
        steps = c.ints(g, n.inputs[4], "the slice steps")
    else:
        for _ in range(len(starts)):  # cpu-route: model file parsing (one per sliced axis)
            steps.append(1)
    if not (len(starts) == len(ends) and len(ends) == len(axes) and len(axes) == len(steps)):
        raise Error("starts, ends, axes and steps differ in length")
    var out = s.copy()
    var pick_b = 0
    var pick_sp = 1
    var pick_ln = s[0] if len(s) > 0 else 0
    for i in range(len(starts)):  # cpu-route: model file parsing (one per sliced axis)
        var a = _norm_axis(axes[i], len(s))
        if a >= len(s):
            raise _fatal("Slice of a scalar")
        var ln = 0
        var b = _slice_range(starts[i], ends[i], steps[i], s[a], ln)
        out[a] = ln
        if a == 0:
            pick_b = b
            pick_sp = steps[i]
            pick_ln = ln
    var v = c.maybe_ints(g, x)
    var folded = MaybeInts(False, List[Int]())
    if v.ok and len(s) == 1:
        folded.ok = True
        for i in range(pick_ln):  # cpu-route: model file parsing (folded shape integers)
            var at = pick_b + i * pick_sp
            if at < 0 or at >= len(v.v):
                raise _fatal("folded values do not cover their shape")
            folded.v.append(v.v[at])
    var res = List[ROut]()
    res.append(_outf(out, c.dtype(x), folded))
    return res^


def _r_gather(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    var data = _in(n, 0)
    var idx = _in(n, 1)
    var s = c.shape(data)
    var si = c.shape(idx)
    var ax = _norm_axis(_ai(g, n, "axis", 0), len(s))
    var out = _cat(_cat(_slice(s, 0, ax), si), _slice(s, ax + 1, len(s)))
    var iv = c.maybe_ints(g, idx)
    if iv.ok:
        if ax >= len(s):
            raise _fatal("Gather of a scalar")
        var bad = List[Int]()
        for i in range(len(iv.v)):  # cpu-route: model file parsing (folded shape integers)
            if not (-s[ax] <= iv.v[i] and iv.v[i] < s[ax]):
                bad.append(iv.v[i])
        if len(bad) > 0:
            raise Error("constant indices " + fmt_list(_slice(bad, 0, 4)) + " out of range for axis " + String(ax)
                        + " of size " + String(s[ax]))
    var dv = c.maybe_ints(g, data)
    var folded = MaybeInts(False, List[Int]())
    if dv.ok and iv.ok and len(s) == 1:
        folded.ok = True
        for k in range(len(iv.v)):  # cpu-route: model file parsing (folded shape integers)
            var i = iv.v[k]
            var at = i + s[0] if i < 0 else i
            if at < 0 or at >= len(dv.v):
                raise _fatal("folded values do not cover their shape")
            folded.v.append(dv.v[at])
    var res = List[ROut]()
    res.append(_outf(out, c.dtype(data), folded))
    return res^


def _r_gather_nd(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    var s = c.shape(_in(n, 0))
    var si = c.shape(_in(n, 1))
    if _ai(g, n, "batch_dims", 0) != 0:
        raise Error("GatherND with batch_dims (only 0 is supported)")
    if len(si) == 0:
        raise Error("GatherND indices of rank 0")
    var k = si[len(si) - 1]
    if k < 1 or k > len(s):
        raise Error("GatherND index depth " + String(k) + " for a tensor of rank " + String(len(s)))
    # audit w527a (2026-12-20): constant indices are checked here and refused in words, as Gather and GatherElements
    # refuse theirs (computed ones are refused by the gather when the program runs); component j of each index
    # tuple names a position on axis j, a negative one counting from the end. One pass at import.
    var iv = c.maybe_ints(g, _in(n, 1))
    if iv.ok:
        for i in range(len(iv.v)):  # cpu-route: model file parsing (folded shape integers)
            var j = i % k
            if not (-s[j] <= iv.v[i] and iv.v[i] < s[j]):
                raise Error("constant indices [" + String(iv.v[i]) + "] out of range for axis " + String(j)
                            + " of size " + String(s[j]))
    var res = List[ROut]()
    res.append(_out(_cat(_slice(si, 0, len(si) - 1), _slice(s, k, len(s))), c.dtype(_in(n, 0))))
    return res^


def _r_gather_elements(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    """GatherElements (opset 11 and 13; lane w527, 2026-12-20: the token-type lookup Hugging Face's BERT exports,
    `torch.gather` of a buffer by the position ids): the output has the indices' shape, and output position p reads
    the data at p with its `axis` coordinate replaced by indices[p] (any rank, any axis, a negative axis or index
    counting from the end). The ranks are equal, every other axis of the indices is at most the data's, and the
    indices are int32 or int64. Constant indices are checked here and refused in words when one is out of range, as
    `_r_gather` refuses (computed ones are refused by the gather when the program runs). Integer data and indices
    that are both known are folded, at any rank, so a later Gather reads constant positions (BERT's token-type ids:
    a buffer and the position ids, both initializers). One pass over the folded integers, at import."""
    var data = _in(n, 0)
    var idx = _in(n, 1)
    var s = c.shape(data)
    var si = c.shape(idx)
    var r = len(s)
    if r == 0:
        raise Error("GatherElements of a scalar")
    if len(si) != r:
        raise Error("GatherElements indices of rank " + String(len(si)) + " for data of rank " + String(r)
                    + " (the ranks must be equal)")
    var it = c.dtype(idx)
    if it != DT_I64 and it != DT_I32:
        raise Error("GatherElements indices of type " + dtype_name(it) + " (int32 or int64 indices are supported)")
    var ax = _norm_axis(_ai(g, n, "axis", 0), r)
    for j in range(r):  # cpu-route: model file parsing (one per axis)
        if j != ax and si[j] > s[j]:
            raise Error("GatherElements indices " + fmt_tuple(si) + " are longer than the data " + fmt_tuple(s)
                        + " on axis " + String(j) + " (only the gathered axis may differ freely)")
    var iv = c.maybe_ints(g, idx)
    if iv.ok:
        var bad = List[Int]()
        for i in range(len(iv.v)):  # cpu-route: model file parsing (folded shape integers)
            if not (-s[ax] <= iv.v[i] and iv.v[i] < s[ax]):
                bad.append(iv.v[i])
        if len(bad) > 0:
            raise Error("constant indices " + fmt_list(_slice(bad, 0, 4)) + " out of range for axis " + String(ax)
                        + " of size " + String(s[ax]))
    var dv = c.maybe_ints(g, data)
    var folded = MaybeInts(False, List[Int]())
    var cnt = _numel(si)
    if dv.ok and iv.ok and c.can_fold(cnt):
        if len(dv.v) != _numel(s) or len(iv.v) != cnt:
            raise _fatal("folded values do not cover their shape")
        var ds = List[Int](length=r, fill=1)  # the data's row-major strides
        var t = r - 2
        while t >= 0:  # cpu-route: model file parsing (one per axis)
            ds[t] = ds[t + 1] * s[t + 1]
            t -= 1
        folded.ok = True
        var pos = List[Int](length=r, fill=0)  # the output position, row-major
        for p in range(cnt):  # cpu-route: model file parsing (folded shape integers)
            var at = 0
            for j in range(r):  # cpu-route: model file parsing (one per axis)
                var q = pos[j]
                if j == ax:
                    q = iv.v[p] + s[ax] if iv.v[p] < 0 else iv.v[p]
                at += q * ds[j]
            folded.v.append(dv.v[at])
            var u = r - 1
            while u >= 0:  # cpu-route: model file parsing (one per axis: the next output position)
                pos[u] += 1
                if pos[u] < si[u]:
                    break
                pos[u] = 0
                u -= 1
    var res = List[ROut]()
    res.append(_outf(si, c.dtype(data), folded))
    return res^


def _r_reduce(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    var s = c.shape(_in(n, 0))
    var axes = List[Int]()
    var have = _axes_of(c, g, n, axes)
    var keep = _ai(g, n, "keepdims", 1)
    var res = List[ROut]()
    if not have or len(axes) == 0:
        if _ai(g, n, "noop_with_empty_axes", 0) != 0:
            res.append(_out(s, c.dtype(_in(n, 0))))
            return res^
        axes = List[Int]()
        for i in range(len(s)):  # cpu-route: model file parsing (one per axis)
            axes.append(i)
    var mark = List[Bool](length=len(s), fill=False)
    for i in range(len(axes)):  # cpu-route: model file parsing (one per axis)
        mark[_norm_axis(axes[i], len(s))] = True
    var out = List[Int]()
    for i in range(len(s)):  # cpu-route: model file parsing (one per axis)
        if keep != 0:
            out.append(1 if mark[i] else s[i])
        elif not mark[i]:
            out.append(s[i])
    res.append(_out(out, c.dtype(_in(n, 0))))
    return res^


def _r_argmax(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    var s = c.shape(_in(n, 0))
    var ax = _norm_axis(_ai(g, n, "axis", 0), len(s))
    var keep = _ai(g, n, "keepdims", 1)
    var out = List[Int]()
    for i in range(len(s)):  # cpu-route: model file parsing (one per axis)
        if keep != 0:
            out.append(1 if i == ax else s[i])
        elif i != ax:
            out.append(s[i])
    var res = List[ROut]()
    res.append(_out(out, DT_I64))
    return res^


def _r_global_pool(mut c: RCtx, n: GNode, op: String) raises -> List[ROut]:
    var s = c.shape(_in(n, 0))
    if len(s) < 3:
        raise Error(op + " needs a rank 3 or more input, got " + fmt_tuple(s))
    var out = _slice(s, 0, 2)
    for _ in range(len(s) - 2):  # cpu-route: model file parsing (one per spatial axis)
        out.append(1)
    var res = List[ROut]()
    res.append(_out(out, c.dtype(_in(n, 0))))
    return res^


def _window_out(g: OnnxGraph, n: GNode, s: List[Int], kernel: List[Int]) raises -> List[Int]:
    """Output spatial sizes of a Conv or pool window over s (N, C, spatial...)."""
    var sp = len(s) - 2
    var strides = List[Int]()
    if not _ail(g, n, "strides", strides):
        for _ in range(sp):  # cpu-route: model file parsing (one per spatial axis)
            strides.append(1)
    var dil = List[Int]()
    if not _ail(g, n, "dilations", dil):
        for _ in range(sp):  # cpu-route: model file parsing (one per spatial axis)
            dil.append(1)
    var pads = List[Int]()
    if not _ail(g, n, "pads", pads):
        for _ in range(2 * sp):  # cpu-route: model file parsing (one per spatial axis)
            pads.append(0)
    var auto = _as(g, n, "auto_pad", "NOTSET")
    var ceil = _ai(g, n, "ceil_mode", 0)
    if len(kernel) != sp or len(strides) != sp or len(dil) != sp or len(pads) != 2 * sp:
        raise Error("kernel " + fmt_tuple(kernel) + ", strides " + fmt_tuple(strides) + ", dilations "
                    + fmt_tuple(dil) + " or pads " + fmt_tuple(pads) + " do not match " + String(sp)
                    + " spatial axes")
    var out = List[Int]()
    for i in range(sp):  # cpu-route: model file parsing (one per spatial axis)
        if strides[i] == 0:
            raise _fatal("stride 0")
        var d = s[2 + i]
        var k = (kernel[i] - 1) * dil[i] + 1
        var o: Int
        if auto == "SAME_UPPER" or auto == "SAME_LOWER":
            o = _ceil_div(d, strides[i])
        elif auto == "VALID":
            o = (d - k) // strides[i] + 1
        else:
            var span = d + pads[i] + pads[sp + i] - k
            o = (_ceil_div(span, strides[i]) if ceil != 0 else span // strides[i]) + 1
            if ceil != 0 and (o - 1) * strides[i] >= d + pads[i]:
                o -= 1
        if o <= 0:
            raise Error("the window leaves no output along spatial axis " + String(i) + " of " + fmt_tuple(s))
        out.append(o)
    return out^


def _r_conv(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    var s = c.shape(_in(n, 0))
    var w = c.shape(_in(n, 1))
    if len(s) < 3 or len(w) != len(s):
        raise Error("input " + fmt_tuple(s) + " and weight " + fmt_tuple(w) + " ranks do not match")
    var group = _ai(g, n, "group", 1)
    if s[1] != w[1] * group:
        raise Error("input channels " + String(s[1]) + " do not match weight " + fmt_tuple(w) + " with group="
                    + String(group))
    var wk = _slice(w, 2, len(w))
    var kernel = List[Int]()
    if not _ail(g, n, "kernel_shape", kernel):
        kernel = wk.copy()
    if kernel != wk:
        raise Error("kernel_shape " + fmt_tuple(kernel) + " does not match the weight " + fmt_tuple(w))
    if _has_in(n, 2):
        var bs = c.shape(n.inputs[2])
        if len(bs) != 1 or bs[0] != w[0]:
            raise Error("bias " + fmt_tuple(bs) + " does not match " + String(w[0]) + " output channels")
    var out = List[Int]()
    out.append(s[0])
    out.append(w[0])
    var res = List[ROut]()
    res.append(_out(_cat(out, _window_out(g, n, s, kernel)), c.dtype(_in(n, 0))))
    return res^


def _r_pool(mut c: RCtx, g: OnnxGraph, n: GNode, op: String) raises -> List[ROut]:
    var s = c.shape(_in(n, 0))
    if len(s) < 3:
        raise Error(op + " needs a rank 3 or more input, got " + fmt_tuple(s))
    var kernel = List[Int]()
    if not _ail(g, n, "kernel_shape", kernel):
        raise Error("no kernel_shape")
    var out = _cat(_slice(s, 0, 2), _window_out(g, n, s, kernel))
    var res = List[ROut]()
    res.append(_out(out, c.dtype(_in(n, 0))))
    if len(n.outputs) > 1:
        res.append(_out(out, DT_I64))
    return res^


def _r_shape(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    var s = c.shape(_in(n, 0))
    var r = len(s)
    var a = _ai(g, n, "start", 0)
    var b = _ai(g, n, "end", r)
    a = min(max(a + r if a < 0 else a, 0), r)
    b = min(max(b + r if b < 0 else b, 0), r)
    var v = _slice(s, a, b) if a < b else List[Int]()
    var dims = List[Int]()
    dims.append(len(v))
    var res = List[ROut]()
    res.append(_outf(dims, DT_I64, MaybeInts(True, v^)))
    return res^


def _r_size(mut c: RCtx, n: GNode) raises -> List[ROut]:
    var v = List[Int]()
    v.append(_numel(c.shape(_in(n, 0))))
    var res = List[ROut]()
    res.append(_outf(List[Int](), DT_I64, MaybeInts(True, v^)))
    return res^


def _r_constant_of_shape(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    var shape = c.ints(g, _in(n, 0), "the shape")
    for i in range(len(shape)):  # cpu-route: model file parsing (one per axis)
        if shape[i] < 0:
            raise Error("negative size in " + fmt_tuple(shape))
    var k = _attr_ix(g, n, "value")
    var is_t = k >= 0 and n.attrs[k].kind == AK_TENSOR
    var dt = n.attrs[k].tensors[0].dtype if is_t else DT_F32
    var folded = MaybeInts(False, List[Int]())
    if is_t and is_int_dtype(dt) and c.can_fold(_numel(shape)):
        folded.ok = True
        if len(n.attrs[k].tensors[0].ints) > 0:
            var first = n.attrs[k].tensors[0].ints[0]
            for _ in range(_numel(shape)):  # cpu-route: model file parsing (folded shape integers)
                folded.v.append(first)
    var res = List[ROut]()
    res.append(_outf(shape, dt, folded))
    return res^


def _r_range(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    var a = c.maybe_ints(g, _in(n, 0))
    var b = c.maybe_ints(g, _in(n, 1))
    var d = c.maybe_ints(g, _in(n, 2))
    if not a.ok or not b.ok or not d.ok:
        # lane onnx-ops-3: float bounds (reached only when a bound is not a folded integer, so an integer Range
        # pays nothing): the count is description, the values are computed by the lowering on the executor
        var fb = range_float_bounds(c, g, n)
        if not fb.ok:
            raise Error("Range bounds are not integer constants or folded shape values (float bounds are "
                        + "supported as constants: initializers, Constant nodes or casts of folded integers)")
        var fdims = List[Int]()
        fdims.append(fb.count)
        var fres = List[ROut]()
        fres.append(_out(fdims, c.dtype(_in(n, 0))))
        return fres^
    if len(a.v) == 0 or len(b.v) == 0 or len(d.v) == 0:
        raise _fatal("Range bound without a value")
    var a0 = a.v[0]
    var b0 = b.v[0]
    var d0 = d.v[0]
    if d0 == 0:
        raise Error("Range delta 0")
    # lane w464a (2026-12-17): the count max(ceil((b0 - a0) / d0), 0) in unsigned words, so `b0 - a0` cannot wrap (the
    # same count as before whenever it did not). An integer Range is ALWAYS folded, whatever its length (the executor
    # computes in float32, which does not hold its integers past 2^24): not held to fold_room, refused only when this
    # machine cannot hold its values
    var span = UInt64(0)
    var step = UInt64(0)
    if d0 > 0 and b0 > a0:
        span = UInt64(b0) - UInt64(a0)
        step = UInt64(d0)
    elif d0 < 0 and b0 < a0:
        span = UInt64(a0) - UInt64(b0)
        step = UInt64(0) - UInt64(d0)
    var whole = span // step if step != 0 else UInt64(0)
    if step != 0 and span % step != 0:
        whole += 1
    if whole > UInt64(FOLD_FLOOR_WORDS) and (whole > UInt64(Int.MAX // 8) or not memory_room(8 * Int(whole))):
        raise Error("Range of " + String(whole) + " integer values does not fit this machine's memory")
    var count = Int(whole)
    var vals = List[Int](capacity=count)
    for i in range(count):  # cpu-route: model file parsing (folded shape integers)
        vals.append(a0 + i * d0)
    var dims = List[Int]()
    dims.append(count)
    var res = List[ROut]()
    res.append(_outf(dims, c.dtype(_in(n, 0)), MaybeInts(True, vals^)))
    return res^


@fieldwise_init
struct RangeBounds(Copyable, Movable):
    """lane onnx-ops-3: the static bounds of a float Range (each the stored value, widened to Float64) and its
    count max(ceil((limit - start) / delta), 0); ok False when a bound is not a readable constant scalar."""
    var ok: Bool
    var start: Float64
    var limit: Float64
    var delta: Float64
    var count: Int


def _graph_addr(g: OnnxGraph, buf: Int) -> Int:
    """The address of buffer `buf`'s bytes held by graph g (autograd/import_reader.mojo onnx_buffers' rule), 0 when
    the graph holds none."""
    if buf < 0 or buf >= len(g.buf_kind) or buf >= len(g.buf_size) or g.buf_size[buf] == 0:
        return 0
    if g.buf_kind[buf] == BUF_BLOB:
        return Int(g.blob.unsafe_ptr())
    if g.buf_kind[buf] == BUF_MODEL:
        return g.model_at
    if buf < len(g.data) and len(g.data[buf]) == g.buf_size[buf]:
        return Int(g.data[buf].unsafe_ptr())
    return 0


def _trec_scalar(g: OnnxGraph, t: TRec, mut v: Float64) -> Bool:
    """The one value of a one-element tensor t (float32, float64, float16 or an integer type) as a Float64."""
    if t.numel() != 1:
        return False
    if is_int_dtype(t.dtype):
        if len(t.ints) != 1:
            return False
        v = Float64(t.ints[0])
        return True
    var w = 4 if t.dtype == DT_F32 else (8 if t.dtype == DT_F64 else (2 if t.dtype == DT_F16 else 0))
    if w == 0 or t.nbytes < w:
        return False
    var base = _graph_addr(g, t.buf)
    if base == 0:
        return False
    var p = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=base + t.off)
    var u = UInt64(0)
    for k in range(w):  # cpu-route: model file parsing (bytes of one scalar bound)
        u |= UInt64(p[unsafe_offset=k]) << UInt64(8 * k)
    if w == 4:
        v = Float64(bitcast[DType.float32](u.cast[DType.uint32]()))
    elif w == 8:
        v = bitcast[DType.float64](u)
    else:
        v = Float64(bitcast[DType.float16](u.cast[DType.uint16]()))
    return True


def _static_scalar(mut c: RCtx, g: OnnxGraph, name: Int, mut v: Float64) -> Bool:
    """The value of a static one-element value: a folded integer, an initializer, a Constant node's tensor, or a
    Cast / Identity of one (followed up to four producers back; a loop, no recursion)."""
    var cur = name
    for _ in range(5):  # cpu-route: model file parsing (a short producer chain of one bound)
        var mi = c.maybe_ints(g, cur)
        if mi.ok:
            if len(mi.v) != 1:
                return False
            v = Float64(mi.v[0])
            return True
        var k = g.init_of(cur)
        if k >= 0:
            return _trec_scalar(g, g.inits[k], v)
        var nxt = S_EMPTY
        var hit = False
        for i in range(len(g.nodes)):  # cpu-route: model file parsing (the producer of one bound)
            if len(g.nodes[i].outputs) > 0 and g.nodes[i].outputs[0] == cur:
                hit = True
                var op = g.st.text(g.nodes[i].op)
                if op == "Constant":
                    var kv = _last_attr(g.st, g.nodes[i].attrs, "value")
                    if kv < 0 or g.nodes[i].attrs[kv].kind != AK_TENSOR or len(g.nodes[i].attrs[kv].tensors) == 0:
                        return False
                    return _trec_scalar(g, g.nodes[i].attrs[kv].tensors[0], v)
                if (op == "Cast" or op == "CastLike" or op == "Identity") and len(g.nodes[i].inputs) > 0:
                    nxt = g.nodes[i].inputs[0]
                break
        if not hit or nxt == S_EMPTY:
            return False
        cur = nxt
    return False


def range_float_bounds(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> RangeBounds:
    """lane onnx-ops-3: the bounds and count of a Range whose bounds are static scalars, at least one of them not a
    folded integer (ONNX: count = max(ceil((limit - start) / delta), 0), output[i] = start + i * delta). A float32
    Range rounds each bound to float32 first (a Cast from float64 or an integer). Read by the resolve rule and by
    the lowering (autograd/import_lower.mojo), which computes the values on the executor."""
    var out = RangeBounds(False, 0.0, 0.0, 0.0, 0)
    var s: Float64 = 0.0
    var l: Float64 = 0.0
    var d: Float64 = 0.0
    if not (_static_scalar(c, g, _in(n, 0), s) and _static_scalar(c, g, _in(n, 1), l)
            and _static_scalar(c, g, _in(n, 2), d)):
        return out^
    if c.has(_in(n, 0)) and c.dtype(_in(n, 0)) == DT_F32:
        s = Float64(Float32(s))
        l = Float64(Float32(l))
        d = Float64(Float32(d))
    if d == 0.0 or d != d or s != s or l != l:
        raise Error("Range delta 0 or a NaN bound")
    var q = (l - s) / d
    if q > 1.0e9:
        raise Error("Range of " + String(q) + " values is too long")
    var cnt = Int(q)
    if Float64(cnt) < q:
        cnt += 1  # ceil
    if cnt < 0:
        cnt = 0
    out.ok = True
    out.start = s
    out.limit = l
    out.delta = d
    out.count = cnt
    return out^


def _prob_chain(mut c: RCtx, g: OnnxGraph, name: Int) -> Int:
    """0 when value `name` is all zeros, 1 when all ones, -1 when not known statically: a one-element constant
    (folded integer, initializer, Constant node), a ConstantOfShape's value, or one of those through ops that keep
    the values (Expand, Reshape, Unsqueeze, Squeeze, Flatten, Tile, Identity, Cast); followed up to eight producers
    back, a loop. A Mul is not followed here (bernoulli_constant reads it)."""
    var cur = name
    for _ in range(8):  # cpu-route: model file parsing (a short producer chain of one value)
        var v: Float64 = 0.0
        var k = g.init_of(cur)
        var mi = c.maybe_ints(g, cur)
        if mi.ok or k >= 0:
            if not _static_scalar(c, g, cur, v):
                return -1
            return 0 if v == 0.0 else (1 if v == 1.0 else -1)
        var p = -1
        for i in range(len(g.nodes)):  # cpu-route: model file parsing (the producer of one value)
            if len(g.nodes[i].outputs) > 0 and g.nodes[i].outputs[0] == cur:
                p = i
                break
        if p < 0:
            return -1
        var op = g.st.text(g.nodes[p].op)
        if op == "Constant":
            if not _static_scalar(c, g, cur, v):
                return -1
            return 0 if v == 0.0 else (1 if v == 1.0 else -1)
        if op == "ConstantOfShape":
            var kv = _last_attr(g.st, g.nodes[p].attrs, "value")
            if kv < 0:
                return 0  # ONNX's default value is a float32 zero
            if g.nodes[p].attrs[kv].kind != AK_TENSOR or len(g.nodes[p].attrs[kv].tensors) == 0:
                return -1
            if not _trec_scalar(g, g.nodes[p].attrs[kv].tensors[0], v):
                return -1
            return 0 if v == 0.0 else (1 if v == 1.0 else -1)
        if ((op == "Expand" or op == "Reshape" or op == "Unsqueeze" or op == "Squeeze" or op == "Flatten"
                or op == "Tile" or op == "Identity" or op == "Cast" or op == "CastLike")
                and len(g.nodes[p].inputs) > 0):
            cur = g.nodes[p].inputs[0]
            continue
        return -1
    return -1


def bernoulli_constant(mut c: RCtx, g: OnnxGraph, n: GNode) -> Int:
    """lane onnx-ops-3: 0 when Bernoulli node n's probabilities are statically all zeros, 1 when all ones, else -1.
    Besides _prob_chain's forms, a Mul with a factor of all zeros is all zeros (a non-finite other factor gives a
    NaN probability, outside ONNX's [0, 1], whose sample ONNX leaves undefined) and a Mul of two all-ones factors
    is all ones."""
    var x = n.inputs[0] if len(n.inputs) > 0 else S_EMPTY
    if x == S_EMPTY:
        return -1
    var direct = _prob_chain(c, g, x)
    if direct >= 0:
        return direct
    for i in range(len(g.nodes)):  # cpu-route: model file parsing (the producer of the probabilities)
        if len(g.nodes[i].outputs) > 0 and g.nodes[i].outputs[0] == x:
            if g.st.text(g.nodes[i].op) != "Mul" or len(g.nodes[i].inputs) != 2:
                return -1
            var a = _prob_chain(c, g, g.nodes[i].inputs[0])
            var b = _prob_chain(c, g, g.nodes[i].inputs[1])
            if a == 0 or b == 0:
                return 0
            if a == 1 and b == 1:
                return 1
            return -1
    return -1


def _r_bernoulli(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    """lane onnx-ops-3: ONNX Bernoulli whose probabilities are statically all zeros or all ones (an inference graph's
    disabled sampling): a constant of the input's shape and the `dtype` attribute's type (the input's when absent),
    integers folded. Any other Bernoulli samples at random and is refused."""
    var s = c.shape(_in(n, 0))
    var dt = c.dtype(_in(n, 0))
    var k = _attr_ix(g, n, "dtype")
    if k >= 0:
        if n.attrs[k].kind != AK_INT:
            raise _fatal("attribute 'dtype' of " + g.st.text(n.name) + " is not an int")
        dt = ir_dtype(n.attrs[k].i)
        if dt < 0:
            raise Error("dtype " + onnx_dtype_name(n.attrs[k].i) + " is not supported")
    var v = bernoulli_constant(c, g, n)
    if v < 0:
        if _has(g, n, "seed") and len(n.outputs) > 0:
            # lane onnx-ops-5: a seeded Bernoulli samples from the counter-based stream (autograd/special_api.mojo
            # spf_bernoulli); its probabilities are data and its values are not folded
            c.bern_sampled[n.outputs[0]] = True
            var sres = List[ROut]()
            sres.append(_out(s, dt))
            return sres^
        raise Error("random sampling nodes are not imported (Bernoulli is imported when its probabilities are "
                    + "constants of all zeros or all ones, or when it has a seed attribute: a draw from "
                    + "Mojolearn's counter-based stream)")
    var folded = MaybeInts(False, List[Int]())
    if is_int_dtype(dt) and c.can_fold(_numel(s)):
        folded.ok = True
        folded.v = List[Int](length=_numel(s), fill=v)
    var res = List[ROut]()
    res.append(_outf(s, dt, folded))
    return res^


def _static_floats(g: OnnxGraph, name: Int, mut out: List[Float64]) -> Bool:
    """The values of a static float tensor (an initializer or a Constant node's, float32 / float64 / float16), at
    most 8 of them (a Resize's scales: one per axis)."""
    var t = g.init_of(name)
    var rec: TRec
    if t >= 0:
        rec = g.inits[t].copy()
    else:
        var found = False
        rec = TRec(S_EMPTY, DT_F32, List[Int](), -1, 0, 0, List[Int]())
        for i in range(len(g.nodes)):  # cpu-route: model file parsing (the producer of one constant)
            if len(g.nodes[i].outputs) > 0 and g.nodes[i].outputs[0] == name:
                if g.st.text(g.nodes[i].op) != "Constant":
                    return False
                var kv = _last_attr(g.st, g.nodes[i].attrs, "value")
                if kv < 0 or g.nodes[i].attrs[kv].kind != AK_TENSOR or len(g.nodes[i].attrs[kv].tensors) == 0:
                    return False
                rec = g.nodes[i].attrs[kv].tensors[0].copy()
                found = True
                break
        if not found:
            return False
    var cnt = rec.numel()
    var w = 4 if rec.dtype == DT_F32 else (8 if rec.dtype == DT_F64 else (2 if rec.dtype == DT_F16 else 0))
    if w == 0 or cnt > 8 or rec.nbytes < w * cnt:
        return False
    var base = _graph_addr(g, rec.buf)
    if base == 0 and cnt > 0:
        return False
    out = List[Float64]()
    for e in range(cnt):  # cpu-route: model file parsing (one scale per axis)
        var p = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=base + rec.off + e * w)
        var u = UInt64(0)
        for k in range(w):  # cpu-route: model file parsing (bytes of one scale)
            u |= UInt64(p[unsafe_offset=k]) << UInt64(8 * k)
        if w == 4:
            out.append(Float64(bitcast[DType.float32](u.cast[DType.uint32]())))
        elif w == 8:
            out.append(bitcast[DType.float64](u))
        else:
            out.append(Float64(bitcast[DType.float16](u.cast[DType.uint16]())))
    return True


struct ResizePlan(Movable):
    """lane onnx-ops-3: an ONNX Resize (opset 11+) or Upsample (opset 7-9) as the native upsampling: the output
    shape, linear (else nearest), align_corners, and the spatial sizes or scales the node gives."""
    var out: List[Int]
    var linear: Bool
    var align: Bool
    var by_sizes: Bool
    var scales: List[Float64]  # spatial axes (by_sizes False)

    def __init__(out self):
        self.out = List[Int]()
        self.linear = False
        self.align = False
        self.by_sizes = False
        self.scales = List[Float64]()


def resize_plan(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> ResizePlan:
    """The supported subset of Resize / Upsample, everything else refused by name. The native upsampling is
    PyTorch's interpolate: 'nearest' is ONNX mode nearest with coordinate_transformation_mode asymmetric and
    nearest_mode floor; 'linear' / 'bilinear' / 'trilinear' are mode linear with half_pixel (pytorch_half_pixel
    when every output axis is longer than 1) or align_corners. Spatial axes 1 to 3 (rank 3 to 5); the batch and
    channel axes keep their size; scales or sizes static."""
    var p = ResizePlan()
    var op = g.st.text(n.op)
    var s = c.shape(_in(n, 0))
    var r = len(s)
    if r < 3 or r > 5:
        raise Error("input " + fmt_tuple(s) + ": 1-D, 2-D and 3-D resizing of (N, C, ...) is supported")
    var mode = _as(g, n, "mode", "nearest")
    var ctm = String("asymmetric")
    var nmode = String("floor")
    var scales_in = 1
    var sizes_in = -1
    if op == "Resize":
        ctm = _as(g, n, "coordinate_transformation_mode", "half_pixel")
        nmode = _as(g, n, "nearest_mode", "round_prefer_floor")
        if _ai(g, n, "antialias", 0) != 0:
            raise Error("antialias=1 is not supported")
        if _ai(g, n, "exclude_outside", 0) != 0:
            raise Error("exclude_outside=1 is not supported")
        if _has(g, n, "axes"):
            var ax = List[Int]()
            _ = _ail(g, n, "axes", ax)
            var full = len(ax) == r
            for i in range(len(ax)):  # cpu-route: model file parsing (one per axis)
                if full and _norm_axis(ax[i], r) != i:
                    full = False
            if not full:
                raise Error("axes " + fmt_tuple(ax) + " (only every axis in order is supported)")
        var kar = _as(g, n, "keep_aspect_ratio_policy", "stretch")
        if kar != "stretch":
            raise Error("keep_aspect_ratio_policy=" + py_repr(kar) + " (only 'stretch' is supported)")
        scales_in = 2
        sizes_in = 3
        if g.opset > 0 and g.opset < 11:
            # opset 10: Resize(X, scales), asymmetric coordinates
            scales_in = 1
            sizes_in = -1
            ctm = String("asymmetric")
    if mode == "cubic":
        raise Error("mode='cubic' has no kernel (modes 'nearest' and 'linear' are supported)")
    if mode != "nearest" and mode != "linear" and mode != "bilinear":
        raise Error("mode=" + py_repr(mode) + " (modes 'nearest' and 'linear' are supported)")
    p.linear = mode != "nearest"
    if op == "Upsample" and p.linear:
        raise Error("Upsample mode 'linear' uses asymmetric coordinates, which the native linear upsampling does "
                    + "not (mode 'nearest' is supported; Resize covers half_pixel and align_corners)")
    if not p.linear:
        if ctm != "asymmetric" or nmode != "floor":
            raise Error("mode 'nearest' with coordinate_transformation_mode " + py_repr(ctm) + " and nearest_mode "
                        + py_repr(nmode) + " (only 'asymmetric' with 'floor', PyTorch's nearest, is supported)")
    elif ctm == "align_corners":
        p.align = True
    elif ctm != "half_pixel" and ctm != "pytorch_half_pixel":
        raise Error("mode 'linear' with coordinate_transformation_mode " + py_repr(ctm)
                    + " (half_pixel, pytorch_half_pixel and align_corners are supported)")
    p.out = s.copy()
    if sizes_in >= 0 and _has_in(n, sizes_in):
        var sz = c.maybe_ints(g, n.inputs[sizes_in])
        if not sz.ok:
            raise Error("the sizes are computed from the model's inputs (static sizes are supported)")
        if len(sz.v) != r or sz.v[0] != s[0] or sz.v[1] != s[1]:
            raise Error("sizes " + fmt_tuple(sz.v) + " must keep the batch and channel axes of " + fmt_tuple(s))
        for i in range(2, r):  # cpu-route: model file parsing (one per spatial axis)
            if sz.v[i] < 1:
                raise Error("sizes " + fmt_tuple(sz.v) + " hold an empty axis")
            p.out[i] = sz.v[i]
        p.by_sizes = True
    else:
        var sc = List[Float64]()
        var got = _has_in(n, scales_in) and _static_floats(g, n.inputs[scales_in], sc)
        if op == "Upsample" and not got and _has(g, n, "scales"):
            var k = _attr_ix(g, n, "scales")
            if n.attrs[k].kind == AK_FLOATS:
                sc = n.attrs[k].floats.copy()
                got = True
        if not got:
            raise Error("the scales are not a static float tensor (static scales or sizes are supported)")
        if len(sc) != r or sc[0] != 1.0 or sc[1] != 1.0:
            raise Error("the scales must hold one value per axis with 1 on the batch and channel axes")
        for i in range(2, r):  # cpu-route: model file parsing (one per spatial axis)
            var f = Float64(Float32(sc[i]))
            if not (f > 0.0):
                raise Error("the scales must be positive")
            var o = Int(Float64(s[i]) * f)  # floor of a positive value
            if o < 1:
                raise Error("the scales give an empty output for " + fmt_tuple(s))
            p.out[i] = o
            p.scales.append(f)
    if p.linear and ctm == "pytorch_half_pixel":
        for i in range(2, r):  # cpu-route: model file parsing (one per spatial axis)
            if p.out[i] == 1:
                raise Error("coordinate_transformation_mode 'pytorch_half_pixel' with an output axis of length 1 "
                            + "(not supported)")
    return p^


def _r_resize(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    """lane onnx-ops-3: ONNX Resize / Upsample (resize_plan's subset)."""
    var p = resize_plan(c, g, n)
    var res = List[ROut]()
    res.append(_out(p.out, c.dtype(_in(n, 0))))
    return res^


def _r_einsum(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    """lane onnx-ops-3: ONNX Einsum, its output shape from the equation (autograd/import_einsum.mojo)."""
    var shapes = List[List[Int]]()
    for i in range(len(n.inputs)):  # cpu-route: model file parsing (the operands)
        shapes.append(c.shape(n.inputs[i]))
    var spec = einsum_spec(_as(g, n, "equation", ""), shapes)
    var res = List[ROut]()
    res.append(_out(einsum_out_shape(spec), c.dtype(_in(n, 0))))
    return res^


def _r_isnan(mut c: RCtx, n: GNode) raises -> List[ROut]:
    """lane onnx-ops-3: ONNX IsNaN, a bool of the input's shape."""
    var res = List[ROut]()
    res.append(_out(c.shape(_in(n, 0)), DT_BOOL))
    return res^


def _r_cast(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    var k = _attr_ix(g, n, "to")
    if k < 0:
        raise Error("cast to data type None")
    if n.attrs[k].kind != AK_INT:
        raise _fatal("attribute 'to' is not an int")
    var to = n.attrs[k].i
    var dt = ir_dtype(to)
    if dt < 0:
        raise Error("cast to " + onnx_dtype_name(to))
    return _r_cast_to(c, g, n, dt)


def _r_cast_to(mut c: RCtx, g: OnnxGraph, n: GNode, dt: Int) raises -> List[ROut]:
    """Cast's and CastLike's one rule (lane w526): input 0's shape in type `dt`, its integer values folded when they
    are known and `dt` is an integer type (bool: nonzero is 1)."""
    var v = c.maybe_ints(g, _in(n, 0))
    var folded = MaybeInts(False, List[Int]())
    if v.ok and is_int_dtype(dt):
        folded.ok = True
        for i in range(len(v.v)):  # cpu-route: model file parsing (folded shape integers)
            if dt == DT_BOOL:
                folded.v.append(1 if v.v[i] != 0 else 0)
            else:
                folded.v.append(v.v[i])
    var res = List[ROut]()
    res.append(_outf(c.shape(_in(n, 0)), dt, folded))
    return res^


def _r_cast_like(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    """CastLike (opset 15; lane w526, 2026-12-21: torch.onnx.export's dynamo exporter writes it to cast a value to its
    partner's type): Cast to the element type of input 1, resolved here from that input's type, so every later rule
    (the lowering, the padded and masked rewrites) reads it as the Cast it is (`_r_cast`'s folding of integers
    included); input 1's values are never read. One resolve per node, at import."""
    if len(n.inputs) < 2 or n.inputs[1] == S_EMPTY:
        raise _fatal("CastLike needs two inputs (the value and the tensor whose type it takes)")
    return _r_cast_to(c, g, n, c.dtype(n.inputs[1]))


def _r_pad(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    var s = c.shape(_in(n, 0))
    var pads = List[Int]()
    if _has_in(n, 1):
        pads = c.ints(g, n.inputs[1], "the pads")
    else:
        _ = _ail(g, n, "pads", pads)
    var axes = List[Int]()
    if _has_in(n, 3):
        axes = c.ints(g, n.inputs[3], "the pad axes")
    else:
        for i in range(len(s)):  # cpu-route: model file parsing (one per axis)
            axes.append(i)
    if len(pads) != 2 * len(axes):
        raise Error("pads " + fmt_tuple(pads) + " do not match " + String(len(axes)) + " axes")
    var out = s.copy()
    for j in range(len(axes)):  # cpu-route: model file parsing (one per axis)
        var a = _norm_axis(axes[j], len(s))
        out[a] = s[a] + pads[j] + pads[len(axes) + j]
        if out[a] < 0:
            raise Error("pads " + fmt_tuple(pads) + " leave a negative size on axis " + String(a))
    var res = List[ROut]()
    res.append(_out(out, c.dtype(_in(n, 0))))
    return res^


def _r_constant(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    var k = _attr_ix(g, n, "value")
    if k < 0 or n.attrs[k].kind != AK_TENSOR:
        raise Error("a Constant without a tensor value")
    var t = n.attrs[k].tensors[0].copy()
    var res = List[ROut]()
    res.append(_outf(t.dims, t.dtype, MaybeInts(is_int_dtype(t.dtype), t.ints.copy())))
    return res^


# ------------------------------------------------- lane onnx-ops-2 rules --

def _r_conv_transpose(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    """ONNX ConvTranspose: output_shape when given, else stride * (in - 1) + output_padding + (k - 1) * dilation
    + 1 - pads (auto_pad SAME_*: in * stride; VALID: no pads)."""
    var s = c.shape(_in(n, 0))
    var w = c.shape(_in(n, 1))
    if len(s) < 3 or len(w) != len(s):
        raise Error("input " + fmt_tuple(s) + " and weight " + fmt_tuple(w) + " ranks do not match")
    var sp = len(s) - 2
    var group = _ai(g, n, "group", 1)
    if group < 1 or s[1] != w[0]:
        raise Error("input channels " + String(s[1]) + " do not match weight " + fmt_tuple(w))
    var kernel = List[Int]()
    if not _ail(g, n, "kernel_shape", kernel):
        kernel = _slice(w, 2, len(w))
    var strides = List[Int]()
    if not _ail(g, n, "strides", strides):
        strides = List[Int](length=sp, fill=1)
    var dil = List[Int]()
    if not _ail(g, n, "dilations", dil):
        dil = List[Int](length=sp, fill=1)
    var pads = List[Int]()
    if not _ail(g, n, "pads", pads):
        pads = List[Int](length=2 * sp, fill=0)
    var opad = List[Int]()
    if not _ail(g, n, "output_padding", opad):
        opad = List[Int](length=sp, fill=0)
    if len(kernel) != sp or len(strides) != sp or len(dil) != sp or len(pads) != 2 * sp or len(opad) != sp:
        raise Error("kernel " + fmt_tuple(kernel) + ", strides, dilations, pads or output_padding do not match "
                    + String(sp) + " spatial axes")
    if _has_in(n, 2):
        var bs = c.shape(n.inputs[2])
        if len(bs) != 1 or bs[0] != w[1] * group:
            raise Error("bias " + fmt_tuple(bs) + " does not match " + String(w[1] * group) + " output channels")
    var auto = _as(g, n, "auto_pad", "NOTSET")
    var osh = List[Int]()
    var has_os = _ail(g, n, "output_shape", osh)
    if has_os and len(osh) == sp + 2:
        osh = _slice(osh, 2, len(osh))
    if has_os and len(osh) != sp:
        raise Error("output_shape " + fmt_tuple(osh) + " does not match " + String(sp) + " spatial axes")
    var out = List[Int]()
    out.append(s[0])
    out.append(w[1] * group)
    for i in range(sp):  # cpu-route: model file parsing (one per spatial axis)
        var o: Int
        if has_os:
            o = osh[i]
        elif auto == "SAME_UPPER" or auto == "SAME_LOWER":
            o = s[2 + i] * strides[i]
        else:
            var p = 0 if auto == "VALID" else pads[i] + pads[sp + i]
            o = strides[i] * (s[2 + i] - 1) + opad[i] + (kernel[i] - 1) * dil[i] + 1 - p
        if o <= 0:
            raise Error("the transposed window leaves no output along spatial axis " + String(i) + " of "
                        + fmt_tuple(s))
        out.append(o)
    var res = List[ROut]()
    res.append(_out(out, c.dtype(_in(n, 0))))
    return res^


def _r_topk(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    """ONNX TopK: Values and Indices of x's shape with the axis K long (Indices int64)."""
    var s = c.shape(_in(n, 0))
    var kv = c.ints(g, _in(n, 1), "K")
    if len(kv) != 1:
        raise Error("K holds " + String(len(kv)) + " values")
    var ax = _norm_axis(_ai(g, n, "axis", -1), len(s))
    if ax >= len(s):
        raise _fatal("TopK of a scalar")
    var out = s.copy()
    out[ax] = kv[0]
    var res = List[ROut]()
    res.append(_out(out, c.dtype(_in(n, 0))))
    res.append(_out(out, DT_I64))
    return res^


def _r_tile(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    """ONNX Tile: each axis times its repeat."""
    var s = c.shape(_in(n, 0))
    var reps = c.ints(g, _in(n, 1), "the repeats")
    if len(reps) != len(s):
        raise Error("repeats " + fmt_tuple(reps) + " do not match the rank of " + fmt_tuple(s))
    var out = List[Int]()
    for i in range(len(s)):  # cpu-route: model file parsing (one per axis)
        if reps[i] < 0:
            raise Error("negative repeat in " + fmt_tuple(reps))
        out.append(checked_mul(s[i], reps[i], "an ONNX Tile's output shape"))  # lane w464a: cannot wrap
    var res = List[ROut]()
    res.append(_out(out, c.dtype(_in(n, 0))))
    return res^


# ------------------------------------------------- lane onnx-ops-4: ScatterND and NonMaxSuppression --

def _r_scatter_nd(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    """ONNX ScatterND: data's shape and dtype. indices (..., k) with 1 <= k <= rank(data); updates of shape
    indices.shape[:-1] + data.shape[k:]."""
    var ds = c.shape(_in(n, 0))
    var qs = c.shape(_in(n, 1))
    var us = c.shape(_in(n, 2))
    if len(qs) < 1:
        raise Error("indices of rank 0 (ScatterND's indices hold the positions on their last axis)")
    var k = qs[len(qs) - 1]
    if k < 1 or k > len(ds):
        raise Error("the last axis of indices " + fmt_tuple(qs) + " must be between 1 and the rank of data "
                    + fmt_tuple(ds))
    var want = _cat(_slice(qs, 0, len(qs) - 1), _slice(ds, k, len(ds)))
    var same = len(want) == len(us)
    if same:
        for i in range(len(us)):  # cpu-route: model file parsing (one per axis)
            if us[i] != want[i]:
                same = False
    if not same:
        raise Error("updates " + fmt_tuple(us) + " do not have the shape indices.shape[:-1] + data.shape[k:] = "
                    + fmt_tuple(want))
    var res = List[ROut]()
    res.append(_out(ds, c.dtype(_in(n, 0))))
    return res^


struct NmsPlan(Copyable, Movable):
    """NonMaxSuppression's static description (lane onnx-ops-4): max_output_boxes_per_class (0 when absent),
    iou_threshold (0 when absent), score_threshold (when given), center_point_box, and the rows of our fixed-shape
    result. `why` is empty when the node can be imported, else the reason."""
    var why: String
    var max_output: Int
    var iou: Float64
    var score: Float64
    var has_score: Bool
    var center: Int
    var rows: Int

    def __init__(out self):
        self.why = String("")
        self.max_output = 0
        self.iou = 0.0
        self.score = 0.0
        self.has_score = False
        self.center = 0
        self.rows = 1


def nms_plan(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> NmsPlan:
    """The plan of NonMaxSuppression node n from the static scalars of its inputs 2..4 and its attribute; boxes
    (B, N, 4) and scores (B, C, N). rows = B C min(max_output, N), or 1 when that is 0 (one padding row: ONNX
    selects nothing)."""
    var p = NmsPlan()
    var bs = c.shape(_in(n, 0))
    var ss = c.shape(_in(n, 1))
    if len(bs) != 3 or bs[2] != 4:
        p.why = "boxes " + fmt_tuple(bs) + " (num_batches, num_boxes, 4) is supported"
        return p^
    if len(ss) != 3 or ss[0] != bs[0] or ss[2] != bs[1]:
        p.why = ("scores " + fmt_tuple(ss) + " must be (num_batches, num_classes, num_boxes) with the boxes' "
                 + fmt_tuple(bs) + " num_batches and num_boxes")
        return p^
    p.center = _ai(g, n, "center_point_box", 0)
    if p.center != 0 and p.center != 1:
        p.why = "center_point_box=" + String(p.center) + " (0 or 1 is supported)"
        return p^
    var v = Float64(0)
    if _has_in(n, 2):
        if not _static_scalar(c, g, n.inputs[2], v):
            p.why = "max_output_boxes_per_class is computed from the model's inputs (a static value is supported)"
            return p^
        # a very large bound (exports often write INT64_MAX) only means "every box": clamp before the Int
        p.max_output = 0 if v <= 0 else (Int(v) if v < 1.0e15 else 1000000000000000)
    if _has_in(n, 3):
        if not _static_scalar(c, g, n.inputs[3], v):
            p.why = "iou_threshold is computed from the model's inputs (a static value is supported)"
            return p^
        p.iou = v
    if _has_in(n, 4):
        if not _static_scalar(c, g, n.inputs[4], v):
            p.why = "score_threshold is computed from the model's inputs (a static value is supported)"
            return p^
        p.score = v
        p.has_score = True
    var per = p.max_output if p.max_output < bs[1] else bs[1]
    var lines = bs[0] * ss[1]
    if lines >= (1 << 24) or lines * per >= (1 << 24):
        p.why = "num_batches * num_classes * min(max_output_boxes_per_class, num_boxes) must be below 2^24"
        return p^
    p.rows = lines * per if per > 0 else 1
    return p^


def _r_nms(mut c: RCtx, g: OnnxGraph, n: GNode) raises -> List[ROut]:
    """ONNX NonMaxSuppression in our fixed-shape form: selected_indices (rows, 3) int64 (autograd/nms.mojo)."""
    # lane onnx-ops-5: the lowering analyses this node's readers (autograd/import_padded.mojo) only when it is set
    c.has_nms = True
    var p = nms_plan(c, g, n)
    if p.why.byte_length() > 0:
        raise Error(p.why)
    var dims: List[Int] = [p.rows, 3]
    var res = List[ROut]()
    res.append(_out(dims, DT_I64))
    return res^


def _is_unary(op: String) -> Bool:
    return (op == "Relu" or op == "Sigmoid" or op == "Tanh" or op == "Exp" or op == "Log" or op == "Sqrt"
            or op == "Neg" or op == "Reciprocal" or op == "Erf" or op == "Gelu" or op == "Softplus"
            or op == "LeakyRelu" or op == "Elu" or op == "HardSigmoid" or op == "HardSwish" or op == "Abs"
            or op == "Floor" or op == "Ceil" or op == "Round" or op == "Sin" or op == "Cos" or op == "Sign"
            or op == "Not" or op == "Identity" or op == "Softmax" or op == "LogSoftmax" or op == "Trilu")


def _is_binary(op: String) -> Bool:
    return (op == "Add" or op == "Sub" or op == "Mul" or op == "Div" or op == "Pow" or op == "Equal"
            or op == "Greater" or op == "Less" or op == "GreaterOrEqual" or op == "LessOrEqual" or op == "And"
            or op == "Or" or op == "Max" or op == "Min")


def _is_reduce(op: String) -> Bool:
    return (op == "ReduceSum" or op == "ReduceMean" or op == "ReduceMax" or op == "ReduceMin" or op == "ReduceL2"
            or op == "ReduceProd")


def _rule(mut c: RCtx, g: OnnxGraph, n: GNode, op: String, mut found: Bool) raises -> List[ROut]:
    """The shape rule of op (importers/_graph.py SHAPE_RULES); found False when it has none."""
    found = True
    if _is_unary(op):
        return _r_unary(c, g, n, op)
    if _is_binary(op):
        return _r_binary(c, g, n, op)
    if _is_reduce(op):
        return _r_reduce(c, g, n)
    if op == "Dropout":
        return _r_dropout(c, g, n)
    if op == "Where":
        return _r_where(c, g, n)
    if op == "Clip" or op == "InstanceNormalization" or op == "GroupNormalization" or op == "CumSum":
        return _r_same(c, n)
    if op == "GatherND":
        return _r_gather_nd(c, g, n)
    if op == "MatMul":
        return _r_matmul(c, n)
    if op == "Gemm":
        return _r_gemm(c, g, n)
    if op == "LayerNormalization" or op == "RMSNormalization":
        return _r_norm_last(c, g, n)
    if op == "BatchNormalization":
        return _r_batchnorm(c, n)
    if op == "Transpose":
        return _r_transpose(c, g, n)
    if op == "Reshape":
        return _r_reshape(c, g, n)
    if op == "Flatten":
        return _r_flatten(c, g, n)
    if op == "Squeeze":
        return _r_squeeze(c, g, n)
    if op == "Unsqueeze":
        return _r_unsqueeze(c, g, n)
    if op == "Expand":
        return _r_expand(c, g, n)
    if op == "Concat":
        return _r_concat(c, g, n)
    if op == "Split":
        return _r_split(c, g, n)
    if op == "Slice":
        return _r_slice(c, g, n)
    if op == "Gather":
        return _r_gather(c, g, n)
    if op == "ArgMax":
        return _r_argmax(c, g, n)
    if op == "GlobalAveragePool" or op == "GlobalMaxPool":
        return _r_global_pool(c, n, op)
    if op == "Conv":
        return _r_conv(c, g, n)
    if op == "MaxPool" or op == "AveragePool":
        return _r_pool(c, g, n, op)
    if op == "Shape":
        return _r_shape(c, g, n)
    if op == "Size":
        return _r_size(c, n)
    if op == "ConstantOfShape":
        return _r_constant_of_shape(c, g, n)
    if op == "Range":
        return _r_range(c, g, n)
    if op == "Cast":
        return _r_cast(c, g, n)
    if op == "CastLike":
        return _r_cast_like(c, g, n)  # lane w526
    if op == "Pad":
        return _r_pad(c, g, n)
    if op == "Constant":
        return _r_constant(c, g, n)
    # lane onnx-ops-2 (after every older rule)
    if op == "ConvTranspose":
        return _r_conv_transpose(c, g, n)
    if op == "TopK":
        return _r_topk(c, g, n)
    if op == "Tile":
        return _r_tile(c, g, n)
    # lane onnx-ops-3 (after every older rule)
    if op == "IsNaN":
        return _r_isnan(c, n)
    if op == "Bernoulli":
        return _r_bernoulli(c, g, n)
    if op == "Resize" or op == "Upsample":
        return _r_resize(c, g, n)
    if op == "Einsum":
        return _r_einsum(c, g, n)
    # lane onnx-ops-4 (after every older rule)
    if op == "ScatterND":
        return _r_scatter_nd(c, g, n)
    if op == "NonMaxSuppression":
        return _r_nms(c, g, n)
    # lane w527 (audit w527a: after every older rule, so no other op pays its test)
    if op == "GatherElements":
        return _r_gather_elements(c, g, n)
    found = False
    return List[ROut]()


# ---------------------------------------------------------------- resolve --

def _fmt_gdims(g: OnnxGraph, v: GValue) -> String:
    """str(tuple(dims)) of a graph value, its symbolic axes quoted."""
    if len(v.dims) == 0:
        return "()"
    var s = String("(")
    for i in range(len(v.dims)):  # cpu-route: model file parsing (one per axis)
        if i > 0:
            s += ", "
        if v.dim_str[i] >= 0:
            s += py_repr(g.st.text(v.dim_str[i]))
        else:
            s += String(v.dims[i])
    if len(v.dims) == 1:
        s += ","
    return s + ")"


@fieldwise_init
struct _RProblem(Copyable, Movable):
    var name: Int
    var op: Int
    var reason: String


def _resolve(g: OnnxGraph, gnames: List[Int], gdims: List[List[Int]], mut c: RCtx,
             mut no_rule: List[Int], mut problems: List[_RProblem]) raises:
    """importers/_graph.py resolve over the handle's graph."""
    # lane w464a: the room for folded integers follows the model's bytes (see FOLD_FLOOR_WORDS)
    c.fold_room = FOLD_FLOOR_WORDS
    for b in range(len(g.buf_size)):  # driver-loop: over the model's buffers (the file and its external data)
        c.fold_room += max(g.buf_size[b], 0)
    var given = Dict[Int, Int]()
    for i in range(len(gnames)):  # cpu-route: model file parsing (the shapes argument)
        given[gnames[i]] = i
    for i in range(len(g.inits)):  # cpu-route: model file parsing (initializer names)
        c.set(g.inits[i].name, g.inits[i].dims, g.inits[i].dtype)
    var known = Dict[Int, Bool]()
    for i in range(len(g.inputs)):  # cpu-route: model file parsing (graph inputs)
        var name = g.inputs[i].name
        known[name] = True
        var gi = given.get(name)
        if gi:
            var want = gdims[gi.value()].copy()
            var bad = len(want) != len(g.inputs[i].dims)
            if not bad:
                for k in range(len(want)):  # cpu-route: model file parsing (one per axis)
                    if g.inputs[i].dim_str[k] < 0 and want[k] != g.inputs[i].dims[k]:
                        bad = True
            if bad:
                problems.append(_RProblem(name, -1, "shape " + fmt_tuple(want) + " does not match the model's "
                                          + _fmt_gdims(g, g.inputs[i])))
                continue
            var empty = False
            for k in range(len(want)):  # cpu-route: model file parsing (one per axis)
                if want[k] <= 0:
                    empty = True
            if empty:
                problems.append(_RProblem(name, -1, "shape " + fmt_tuple(want) + " has an empty or negative axis"))
                continue
            c.set(name, want, g.inputs[i].dtype)
        else:
            var open_axes = List[Int]()
            for k in range(len(g.inputs[i].dims)):  # cpu-route: model file parsing (one per axis)
                if g.inputs[i].dim_str[k] >= 0 or g.inputs[i].dims[k] <= 0:
                    open_axes.append(k)
            if len(open_axes) > 0:
                problems.append(_RProblem(name, -1, "axes " + fmt_list(open_axes) + " of " + _fmt_gdims(g, g.inputs[i])
                                          + " are open; pass shapes={" + py_repr(g.st.text(name)) + ": (...)}"))
                continue
            c.set(name, g.inputs[i].dims, g.inputs[i].dtype)
    for i in range(len(gnames)):  # cpu-route: model file parsing (the shapes argument)
        if gnames[i] not in known:
            var names = String("")
            for k in range(len(g.inputs)):  # cpu-route: model file parsing (graph inputs)
                if k > 0:
                    names += ", "
                names += g.st.text(g.inputs[k].name)
            problems.append(_RProblem(gnames[i], -1, "is not an input of the model (inputs: " + names + ")"))
    for i in range(len(g.nodes)):  # cpu-route: model file parsing (graph nodes)
        var skip = False
        for k in range(len(g.nodes[i].inputs)):  # cpu-route: model file parsing (node inputs)
            var x = g.nodes[i].inputs[k]
            if x != S_EMPTY and not c.has(x):
                skip = True
        if skip:
            continue  # an upstream node is already reported
        var dom = g.st.text(g.nodes[i].domain)
        var found = False
        var outs = List[ROut]()
        if dom.byte_length() == 0 or dom == "ai.onnx":
            try:
                outs = _rule(c, g, g.nodes[i], g.st.text(g.nodes[i].op), found)
            except e:
                var msg = String(e)
                if is_fatal(msg):
                    raise Error(msg)
                problems.append(_RProblem(g.nodes[i].name, g.nodes[i].op, msg))
                continue
        if not found:
            no_rule.append(g.nodes[i].name)
            continue
        var m = len(outs) if len(outs) < len(g.nodes[i].outputs) else len(g.nodes[i].outputs)
        for k in range(m):  # cpu-route: model file parsing (node outputs)
            var name = g.nodes[i].outputs[k]
            if name == S_EMPTY:
                continue
            c.set(name, outs[k].shape, outs[k].dtype)
            if outs[k].has_f:
                # lane w464a: kept while the room lasts (shape vectors always); else left for the executor
                var cnt = len(outs[k].f)
                if cnt <= c.fold_room or cnt <= FOLD_SHAPE_WORDS or g.st.text(g.nodes[i].op) == "Range":
                    c.fold_room = max(c.fold_room - cnt, 0)
                    c.set_f(name, outs[k].f)
    for i in range(len(g.outputs)):  # cpu-route: model file parsing (graph outputs)
        var name = g.outputs[i].name
        if not c.has(name):
            continue
        var got = c.shape(name)
        if len(got) == len(g.outputs[i].dims):
            var differs = False
            for k in range(len(got)):  # cpu-route: model file parsing (one per axis)
                var d = g.outputs[i].dims[k]
                if g.outputs[i].dim_str[k] < 0 and d > 0 and d != got[k]:
                    differs = True
            if differs:
                problems.append(_RProblem(name, -1, "the model declares shape " + _fmt_gdims(g, g.outputs[i])
                                          + ", the graph computes " + fmt_tuple(got)))


struct OnnxResolved(Movable):
    """The words and strings of a resolution (layout in this module's
    docstring); onnx_resolve_py hands them to Python as two lists."""
    var words: List[Int]
    var strs: List[String]

    def __init__(out self, var words: List[Int], var strs: List[String]):
        self.words = words^
        self.strs = strs^


def onnx_resolve(h: Int, names: List[String], flat: List[Int]) raises -> OnnxResolved:
    """The resolved shapes of handle h. `flat` holds, per name, its rank then its dims."""
    var gp = onnx_graph(h)
    var gnames = List[Int]()
    var gdims = List[List[Int]]()
    var pos = 0
    for i in range(len(names)):  # cpu-route: model file parsing (the shapes argument)
        gnames.append(gp[].st.intern(names[i]))
        if pos >= len(flat):
            raise Error("onnx_resolve: the shapes argument is shorter than its ranks")
        var rank = flat[pos]
        pos += 1
        if rank < 0 or rank > len(flat) - pos:  # lane w464a: pos + rank could wrap
            raise Error("onnx_resolve: the shapes argument is shorter than its ranks")
        var dims = List[Int]()
        for _ in range(rank):  # cpu-route: model file parsing (one per axis)
            dims.append(flat[pos])
            pos += 1
        gdims.append(dims^)
    var c = RCtx()
    var no_rule = List[Int]()
    var problems = List[_RProblem]()
    var w = List[Int]()
    w.append(ONNX_READ_MAGIC)
    w.append(ONNX_READ_VERSION)
    try:
        _resolve(gp[], gnames, gdims, c, no_rule, problems)
        w.append(0)
        w.append(len(c.s_name))
        for i in range(len(c.s_name)):  # cpu-route: model file parsing (resolved values)
            w.append(c.s_name[i])
            w.append(c.s_dtype[i])
            w.append(len(c.s_shape[i]))
            for k in range(len(c.s_shape[i])):  # cpu-route: model file parsing (one per axis)
                w.append(c.s_shape[i][k])
        w.append(len(c.f_name))
        for i in range(len(c.f_name)):  # cpu-route: model file parsing (folded values)
            w.append(c.f_name[i])
            w.append(len(c.f_vals[i]))
            for k in range(len(c.f_vals[i])):  # cpu-route: model file parsing (folded shape integers)
                w.append(c.f_vals[i][k])
        w.append(len(no_rule))
        for i in range(len(no_rule)):  # cpu-route: model file parsing (nodes without a rule)
            w.append(no_rule[i])
        w.append(len(problems))
        for i in range(len(problems)):  # cpu-route: model file parsing (the problems found)
            w.append(problems[i].name)
            w.append(problems[i].op)
            w.append(gp[].st.intern(problems[i].reason))
    except e:
        var msg = String(e)
        w = List[Int]()
        w.append(ONNX_READ_MAGIC)
        w.append(ONNX_READ_VERSION)
        w.append(ONNX_BAD_VALUE)
        w.append(gp[].st.intern(fatal_text(msg) if is_fatal(msg) else msg))
    var strs = List[String]()
    for i in range(len(gp[].st.items)):  # cpu-route: model file parsing (the graph's strings)
        strs.append(gp[].st.items[i].copy())
    return OnnxResolved(w^, strs^)
