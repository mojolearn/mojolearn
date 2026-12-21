# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The readers of a NonMaxSuppression output in an imported graph (lane onnx-ops-5, 2026-11-29).

ONNX's NonMaxSuppression returns a (num_selected, 3) tensor whose length depends on the data. The importer holds it
in a fixed shape (autograd/nms.mojo): R rows, the selected rows first in ONNX's order, then [-1, -1, -1]. This
module decides, at import and on the host (description only: names, axes and shapes), which later nodes can read
that block and keep ONNX's result exact on the leading rows, and refuses the others by name.

THE RULE. A value whose axis `axis` follows the selection ("padded") has, on that axis, rows that are ONNX's rows
first and rows past the selected count after them. Its valid rows are exactly the leading ones: row i of the value
is valid when row off + i of the NonMaxSuppression block it follows is a selected row (`src`, `off` below). A
node keeps that property when each output row reads only the same row of its inputs: elementwise ops and Where
(the other operands broadcast along the axis), Cast, column picks (Gather or Slice on another axis, Squeeze,
Unsqueeze, Reshape and Transpose that keep the axis whole), Concat on another axis of values that follow the same
rows, reductions over other axes, MatMul and Gemm with the rows on the left, and the gathers BY the selected
indices (Gather, GatherND and GatherElements of any tensor, whose index rows past the count are replaced by 0 before
the gather, so they always name a valid position; a GatherElements of selected rows on another axis than its own
keeps them too). A Slice of the rows themselves (start >= 0, step 1, a non-negative end or
ONNX's count) moves `off`. The count itself (Shape of a padded value, a "dyn" folded integer) is exact as data
(the sum of the valid rows, computed on the executor) and, used to size a later op (ConstantOfShape, Expand,
Reshape, Range(start, count, 1), a Slice end), gives a value of the fixed length whose rows past the count are
padding. Every graph output that follows the selection has its rows past the count replaced: -1 for an integer
output, 0 otherwise (the NonMaxSuppression block keeps its [-1, -1, -1] rows).

Anything else that reads such a value (arithmetic on the count, a reduction over the rows, a Gather of rows by fixed
positions, a negative Slice start, TopK, a second NonMaxSuppression, ...) is refused, by node, with the reason.

`pad_analyse` runs only for a graph that has a NonMaxSuppression node (RCtx.has_nms, set by its resolve rule), so
every other import pays nothing. All work is per node and per axis at import."""
# cpu-route: model graph lowered on the host (import-time description: node names, axes and shape integers)
from autograd.import_reader import GNode, OnnxGraph, S_EMPTY, is_fatal, is_int_dtype
from autograd.import_resolve import MaybeInts, RCtx, _ai, _ail, _numel, _norm_axis, _slice_range


struct PadInfo(Movable):
    """The values that follow a NonMaxSuppression selection (this module's docstring) and the refusals found."""
    var axis: Dict[Int, Int]       # value -> its padded axis (a model axis)
    var src: Dict[Int, Int]        # value -> the NonMaxSuppression output whose rows it follows
    var off: Dict[Int, Int]        # value -> the block row its padded axis starts at
    var dyn: Dict[Int, Int]        # folded value holding a selected count -> its slot in dyn_pos / dyn_of
    var dyn_pos: List[List[Int]]   # the positions of the folded value that hold the count
    var dyn_of: List[Int]          # the padded value whose count they hold
    var float_nms: Dict[Int, Bool] # NonMaxSuppression outputs another node reads (lowered as float values)
    var p_node: List[Int]          # refused node slots
    var p_why: List[String]        # their reasons

    def __init__(out self):
        self.axis = Dict[Int, Int]()
        self.src = Dict[Int, Int]()
        self.off = Dict[Int, Int]()
        self.dyn = Dict[Int, Int]()
        self.dyn_pos = List[List[Int]]()
        self.dyn_of = List[Int]()
        self.float_nms = Dict[Int, Bool]()
        self.p_node = List[Int]()
        self.p_why = List[String]()

    def padded(self, name: Int) -> Bool:
        return name != S_EMPTY and name in self.axis

    def is_dyn(self, name: Int) -> Bool:
        return name != S_EMPTY and name in self.dyn

    def ax(self, name: Int) raises -> Int:
        return self.axis[name]

    def mark(mut self, name: Int, axis: Int, src: Int, off: Int):
        if name == S_EMPTY:
            return
        self.axis[name] = axis
        self.src[name] = src
        self.off[name] = off

    def mark_dyn(mut self, name: Int, var pos: List[Int], of: Int):
        if name == S_EMPTY or len(pos) == 0:
            return
        self.dyn[name] = len(self.dyn_of)
        self.dyn_pos.append(pos^)
        self.dyn_of.append(of)

    def positions(self, name: Int) raises -> List[Int]:
        return self.dyn_pos[self.dyn[name]].copy()

    def count_of(self, name: Int) raises -> Int:
        """The padded value whose selected count dyn value `name` holds."""
        return self.dyn_of[self.dyn[name]]

    def same_rows(self, a: Int, b: Int) raises -> Bool:
        """Padded values a and b follow the same rows of the same selection."""
        return self.src[a] == self.src[b] and self.off[a] == self.off[b]


def _pints(c: RCtx, g: OnnxGraph, name: Int) -> MaybeInts:
    """The folded integers of `name` (or an integer initializer's), without recording anything."""
    if name == S_EMPTY:
        return MaybeInts(False, List[Int]())
    var got = c.f_slot.get(name)
    if got:
        return MaybeInts(True, c.f_vals[got.value()].copy())
    var k = g.init_of(name)
    if k >= 0 and is_int_dtype(g.inits[k].dtype):
        return MaybeInts(True, g.inits[k].ints.copy())
    return MaybeInts(False, List[Int]())


def _is_desc(op: String, j: Int) -> Bool:
    """Input j of op is description read at import (autograd/import_lower.mojo _desc_inputs, the same table)."""
    if (op == "Reshape" or op == "Expand" or op == "Squeeze" or op == "Unsqueeze" or op == "Split"
            or op == "ReduceSum" or op == "ReduceMean" or op == "ReduceMax" or op == "ReduceMin"
            or op == "ReduceL2" or op == "Trilu" or op == "CumSum" or op == "Tile" or op == "TopK"):
        return j == 1
    if op == "Slice":
        return j >= 1 and j <= 4
    if op == "Pad":
        return j == 1 or j == 3
    if op == "ConstantOfShape" or op == "Shape" or op == "Size":
        return j == 0
    if op == "Dropout":
        return j == 1 or j == 2
    if op == "Range":
        return j <= 2
    if op == "Resize":
        return j >= 1 and j <= 3
    if op == "Upsample":
        return j == 1
    if op == "NonMaxSuppression":
        return j >= 2
    return False


def _is_rowwise(op: String) -> Bool:
    """One input, the same shape out, each element from the same element."""
    return (op == "Relu" or op == "Sigmoid" or op == "Tanh" or op == "Exp" or op == "Log" or op == "Sqrt"
            or op == "Reciprocal" or op == "Erf" or op == "Softplus" or op == "Abs" or op == "Floor"
            or op == "Ceil" or op == "Round" or op == "Sin" or op == "Cos" or op == "Sign" or op == "HardSwish"
            or op == "Not" or op == "Neg" or op == "Cast" or op == "Identity" or op == "Dropout" or op == "IsNaN"
            or op == "LeakyRelu" or op == "Elu" or op == "HardSigmoid" or op == "Gelu"
            # lane w526: CastLike's input 1 gives only the type (autograd/import_resolve.mojo `_r_cast_like`)
            or op == "CastLike")


def _is_broadcast(op: String) -> Bool:
    return (op == "Add" or op == "Sub" or op == "Mul" or op == "Div" or op == "Pow" or op == "Equal"
            or op == "Greater" or op == "Less" or op == "GreaterOrEqual" or op == "LessOrEqual" or op == "And"
            or op == "Or" or op == "Max" or op == "Min" or op == "Where" or op == "Clip")


def _is_reduce(op: String) -> Bool:
    return (op == "ReduceSum" or op == "ReduceMean" or op == "ReduceMax" or op == "ReduceMin"
            or op == "ReduceL2" or op == "ArgMax")


comptime _WHAT = " values whose rows follow NonMaxSuppression's selection"


def _refuse(op: String, why: String) -> Error:
    return Error(op + " of" + _WHAT + ": " + why)


def _rank(c: RCtx, name: Int) raises -> Int:
    return len(c.shape(name))


def _reshape_axis(s: List[Int], t: List[Int], ax: Int) -> Int:
    """The axis of shape t that holds axis ax of shape s whole after a row-major reshape (the same elements before
    it and the same length), or -1."""
    var pre = 1
    for i in range(ax):  # cpu-route: model graph lowered on the host (one per axis)
        pre *= s[i]
    var acc = 1
    for j in range(len(t)):  # cpu-route: model graph lowered on the host (one per axis)
        if acc == pre and t[j] == s[ax]:
            return j
        acc *= t[j]
    return -1


def _rule(mut p: PadInfo, g: OnnxGraph, c: RCtx, n: GNode, op: String) raises:
    """The padded and dyn outputs of node n, whose inputs include a padded or dyn value; raises the refusal."""
    var o = n.outputs[0] if len(n.outputs) > 0 else S_EMPTY
    if o == S_EMPTY or not c.has(o):
        return
    var folded_out = o in c.f_slot
    if op == "NonMaxSuppression":
        raise _refuse(op, "a second selection over them is not supported")
    if op == "Size":
        raise _refuse(op, "their element count depends on the selected count (not supported)")
    if op == "Shape":
        var x = n.inputs[0]
        if not p.padded(x):
            return  # the shape of a folded value that holds a count: static
        var r = _rank(c, x)
        var a = _ai(g, n, "start", 0)
        var b = _ai(g, n, "end", r)
        a = min(max(a + r if a < 0 else a, 0), r)
        b = min(max(b + r if b < 0 else b, 0), r)
        var ax = p.ax(x)
        if a <= ax and ax < b:
            p.mark_dyn(o, [ax - a], x)
        return
    # ---- a folded value holding the selected count
    for j in range(len(n.inputs)):  # cpu-route: model graph lowered on the host (node inputs)
        var v = n.inputs[j]
        if not p.is_dyn(v):
            continue
        var q = p.positions(v)
        var of = p.count_of(v)
        if op == "ConstantOfShape" and j == 0:
            if len(q) != 1:
                raise _refuse(op, "a shape holding the selected count twice is not supported")
            p.mark(o, q[0], p.src[of], p.off[of])
            return
        if op == "Expand" and j == 1:
            if len(q) != 1:
                raise _refuse(op, "a shape holding the selected count twice is not supported")
            var ro = _rank(c, o)
            var axis = q[0] + ro - _numel(c.shape(v))  # the shape vector right-aligned with the output
            var x = n.inputs[0]
            if p.padded(x):
                if not p.same_rows(x, of) or p.ax(x) + ro - _rank(c, x) != axis:
                    raise _refuse(op, "the expanded value follows other rows than the count")
            else:
                var sx = c.shape(x)
                var at = axis - (ro - len(sx))
                if at >= 0 and sx[at] != 1:
                    raise _refuse(op, "a value of " + String(sx[at]) + " rows expanded to the selected count")
            p.mark(o, axis, p.src[of], p.off[of])
            return
        if op == "Reshape" and j == 1:
            var x = n.inputs[0]
            if not p.padded(x) or not p.same_rows(x, of):
                raise _refuse(op, "a reshape to the selected count of a value that does not follow those rows")
            var at = _reshape_axis(c.shape(x), c.shape(o), p.ax(x))
            if len(q) != 1 or at != q[0]:
                raise _refuse(op, "the reshape does not keep the selected rows as one axis")
            p.mark(o, at, p.src[x], p.off[x])
            return
        if op == "Range" and j == 1:
            var st = _pints(c, g, n.inputs[0])
            var de = _pints(c, g, n.inputs[2])
            if p.is_dyn(n.inputs[0]) or p.is_dyn(n.inputs[2]) or not st.ok or not de.ok:
                raise _refuse(op, "only the limit may be the selected count")
            if len(st.v) != 1 or len(de.v) != 1 or de.v[0] != 1 or st.v[0] < 0:
                raise _refuse(op, "Range(start, count, 1) with a static start >= 0 is supported")
            p.mark(o, 0, p.src[of], p.off[of] + st.v[0])
            return
        if op == "Slice" and j == 0 and folded_out:
            # a slice of a shape vector that holds the count: the count's positions in the result
            var sv = _pints(c, g, n.inputs[1])
            var ev = _pints(c, g, n.inputs[2])
            var stp = 1
            if len(n.inputs) > 4 and n.inputs[4] != S_EMPTY:
                var tv = _pints(c, g, n.inputs[4])
                if not tv.ok or len(tv.v) != 1:
                    raise _refuse(op, "only a slice of a shape vector by static words is supported")
                stp = tv.v[0]
            if (not sv.ok or not ev.ok or len(sv.v) != 1 or len(ev.v) != 1 or p.is_dyn(n.inputs[1])
                    or p.is_dyn(n.inputs[2])):
                raise _refuse(op, "only a slice of a shape vector by static words is supported")
            var ln = 0
            var b = _slice_range(sv.v[0], ev.v[0], stp, _numel(c.shape(v)), ln)
            var out = List[Int]()
            for i in range(ln):  # cpu-route: model graph lowered on the host (folded shape integers)
                for t in range(len(q)):  # cpu-route: model graph lowered on the host (count positions)
                    if q[t] == b + i * stp:
                        out.append(i)
            p.mark_dyn(o, out^, of)
            return
        if op == "Slice":
            if not p.padded(n.inputs[0]) or j != 2:
                raise _refuse(op, "the selected count as a slice word of a value that does not follow those rows "
                              + "(or as its start, axes or steps) is not supported")
            break  # the Slice rule below reads the end
        if _is_desc(op, j):
            raise _refuse(op, "the selected count used as input " + String(j) + " is not supported")
        if not folded_out:
            continue  # the count read as data: computed on the executor (autograd/import_lower.mojo)
        if op == "Gather" and j == 0:
            var iv = _pints(c, g, n.inputs[1])
            var dl = _numel(c.shape(v))
            if not iv.ok or _rank(c, v) != 1 or _ai(g, n, "axis", 0) != 0:
                raise _refuse(op, "only a pick of static positions of a shape vector is supported")
            var out = List[Int]()
            for k in range(len(iv.v)):  # cpu-route: model graph lowered on the host (folded shape integers)
                var at = iv.v[k] + dl if iv.v[k] < 0 else iv.v[k]
                for t in range(len(q)):  # cpu-route: model graph lowered on the host (count positions)
                    if q[t] == at:
                        out.append(k)
            p.mark_dyn(o, out^, of)
            return
        if (op == "Unsqueeze" or op == "Squeeze" or op == "Reshape" or op == "Flatten" or op == "Identity"
                or op == "Cast" or op == "CastLike") and j == 0:
            p.mark_dyn(o, q^, of)
            return
        if op == "Concat":
            var pos = List[Int]()
            var base = 0
            for k in range(len(n.inputs)):  # cpu-route: model graph lowered on the host (the operands)
                var u = n.inputs[k]
                if u == S_EMPTY:
                    continue
                if p.is_dyn(u):
                    if p.count_of(u) != of:
                        raise _refuse(op, "counts of two selections in one shape are not supported")
                    var qu = p.positions(u)
                    for t in range(len(qu)):  # cpu-route: model graph lowered on the host (count positions)
                        pos.append(base + qu[t])
                base += _numel(c.shape(u))
            p.mark_dyn(o, pos^, of)
            return
        raise _refuse(op, "arithmetic on the selected count is not supported (it sizes a value or is read as "
                      + "data)")
    # ---- padded inputs
    var any_padded = False
    for j in range(len(n.inputs)):  # cpu-route: model graph lowered on the host (node inputs)
        var v = n.inputs[j]
        if not p.padded(v):
            continue
        any_padded = True
        if _is_desc(op, j):
            raise _refuse(op, "they are used as input " + String(j) + " (a static description)")
    if not any_padded:
        return
    var x = n.inputs[0] if len(n.inputs) > 0 else S_EMPTY
    if _is_rowwise(op):
        p.mark(o, p.ax(x), p.src[x], p.off[x])
        return
    if op == "Softmax" or op == "LogSoftmax":
        var r = _rank(c, x)
        if _norm_axis(_ai(g, n, "axis", -1), r) == p.ax(x):
            raise _refuse(op, "a softmax over the selected rows is not supported")
        p.mark(o, p.ax(x), p.src[x], p.off[x])
        return
    if _is_broadcast(op):
        var ro = _rank(c, o)
        var first = S_EMPTY
        var axis = -1
        for j in range(len(n.inputs)):  # cpu-route: model graph lowered on the host (the operands)
            var v = n.inputs[j]
            if not p.padded(v):
                continue
            var a = p.ax(v) + ro - _rank(c, v)
            if first == S_EMPTY:
                first = v
                axis = a
            elif not p.same_rows(first, v) or a != axis:
                raise _refuse(op, "operands that follow different rows are not supported")
        for j in range(len(n.inputs)):  # cpu-route: model graph lowered on the host (the operands)
            var v = n.inputs[j]
            if v == S_EMPTY or p.padded(v):
                continue
            var sv = c.shape(v)
            var at = axis - (ro - len(sv))
            if at >= 0 and sv[at] != 1:
                raise _refuse(op, "an operand of " + String(sv[at]) + " rows that do not follow the selection")
        p.mark(o, axis, p.src[first], p.off[first])
        return
    if op == "Gather":
        var idx = n.inputs[1]
        var r = _rank(c, x)
        var axn = _norm_axis(_ai(g, n, "axis", 0), r)
        if p.padded(idx):
            if p.padded(x):
                raise _refuse(op, "a gather of selected rows by selected indices is not supported")
            p.mark(o, axn + p.ax(idx), p.src[idx], p.off[idx])
            return
        var ax = p.ax(x)
        if axn == ax:
            raise _refuse(op, "a pick of the selected rows by fixed positions (a position may be past the count)")
        var out_ax = ax if axn > ax else ax - 1 + _rank(c, idx)
        p.mark(o, out_ax, p.src[x], p.off[x])
        return
    if op == "GatherND":
        var idx = n.inputs[1]
        if p.padded(x) or not p.padded(idx):
            raise _refuse(op, "only the data gathered BY selected indices is supported")
        if _ai(g, n, "batch_dims", 0) != 0 or p.ax(idx) >= _rank(c, idx) - 1:
            raise _refuse(op, "the selected rows must be an index axis other than the last (batch_dims 0)")
        p.mark(o, p.ax(idx), p.src[idx], p.off[idx])
        return
    if op == "Slice":
        var r = _rank(c, x)
        var ax = p.ax(x)
        for j in range(1, len(n.inputs)):  # cpu-route: model graph lowered on the host (the slice words)
            if j != 2 and p.is_dyn(n.inputs[j]):
                raise _refuse(op, "the selected count used as input " + String(j) + " is not supported")
        var starts = _pints(c, g, n.inputs[1])
        var ends = _pints(c, g, n.inputs[2])
        if not starts.ok or not ends.ok:
            return  # the subset check refuses computed starts and ends
        var axes = List[Int]()
        if len(n.inputs) > 3 and n.inputs[3] != S_EMPTY:
            var av = _pints(c, g, n.inputs[3])
            if not av.ok:
                return
            axes = av.v.copy()
        else:
            for k in range(len(starts.v)):  # cpu-route: model graph lowered on the host (one per sliced axis)
                axes.append(k)
        var steps = MaybeInts(False, List[Int]())
        if len(n.inputs) > 4 and n.inputs[4] != S_EMPTY:
            steps = _pints(c, g, n.inputs[4])
        var dyn_end = List[Int]()
        if p.is_dyn(n.inputs[2]):
            var of = p.count_of(n.inputs[2])
            if not p.same_rows(of, x):
                raise _refuse(op, "an end that is the count of other rows is not supported")
            dyn_end = p.positions(n.inputs[2])
        var off = p.off[x]
        var m = min(len(starts.v), min(len(ends.v), len(axes)))
        var L = c.shape(x)[ax]
        for k in range(m):  # cpu-route: model graph lowered on the host (one per sliced axis)
            if _norm_axis(axes[k], r) != ax:
                continue
            if steps.ok and k < len(steps.v) and steps.v[k] != 1:
                raise _refuse(op, "a step other than 1 on the selected rows is not supported")
            var is_count = False
            for t in range(len(dyn_end)):  # cpu-route: model graph lowered on the host (count positions)
                if dyn_end[t] == k:
                    is_count = True
            if starts.v[k] < 0 or (ends.v[k] < 0 and not is_count):
                raise _refuse(op, "a negative start or end counts from ONNX's selected count, not from the fixed "
                              + "rows (not supported)")
            off += min(starts.v[k], L)
        p.mark(o, ax, p.src[x], off)
        return
    if op == "Squeeze" or op == "Unsqueeze":
        var s = c.shape(x)
        var ax = p.ax(x)
        var axes = List[Int]()
        var have = False
        if len(n.inputs) > 1 and n.inputs[1] != S_EMPTY:
            var av = _pints(c, g, n.inputs[1])
            have = av.ok
            axes = av.v.copy()
        else:
            have = _ail(g, n, "axes", axes)
        if op == "Squeeze":
            var before = 0
            for i in range(len(s)):  # cpu-route: model graph lowered on the host (one per axis)
                var hit = False
                if have:
                    for k in range(len(axes)):  # cpu-route: model graph lowered on the host (one per axis)
                        if _norm_axis(axes[k], len(s)) == i:
                            hit = True
                else:
                    hit = s[i] == 1
                if hit and i == ax:
                    raise _refuse(op, "the selected rows' axis is squeezed")
                if hit and i < ax:
                    before += 1
            p.mark(o, ax - before, p.src[x], p.off[x])
            return
        var ro = _rank(c, o)
        var seen = 0
        for i in range(ro):  # cpu-route: model graph lowered on the host (one per axis)
            var ins = False
            for k in range(len(axes)):  # cpu-route: model graph lowered on the host (one per axis)
                if _norm_axis(axes[k], ro) == i:
                    ins = True
            if ins:
                continue
            if seen == ax:
                p.mark(o, i, p.src[x], p.off[x])
                return
            seen += 1
        raise _refuse(op, "the unsqueezed axes do not keep the selected rows")
    if op == "Reshape" or op == "Flatten":
        var at = _reshape_axis(c.shape(x), c.shape(o), p.ax(x))
        if at < 0:
            raise _refuse(op, "a reshape that merges or splits the selected rows is not supported")
        p.mark(o, at, p.src[x], p.off[x])
        return
    if op == "Transpose":
        var r = _rank(c, x)
        var perm = List[Int]()
        if not _ail(g, n, "perm", perm):
            for i in range(r):  # cpu-route: model graph lowered on the host (one per axis)
                perm.append(r - 1 - i)
        for i in range(len(perm)):  # cpu-route: model graph lowered on the host (one per axis)
            if _norm_axis(perm[i], r) == p.ax(x):
                p.mark(o, i, p.src[x], p.off[x])
                return
        raise _refuse(op, "the permutation does not name the selected rows' axis")
    if op == "Concat":
        var r = _rank(c, x)
        var axn = _norm_axis(_ai(g, n, "axis", 0), r)
        var first = S_EMPTY
        for j in range(len(n.inputs)):  # cpu-route: model graph lowered on the host (the operands)
            var v = n.inputs[j]
            if v == S_EMPTY:
                continue
            if not p.padded(v):
                raise _refuse(op, "a value that does not follow the selection joined with selected rows")
            if p.ax(v) == axn:
                raise _refuse(op, "a concatenation along the selected rows is not supported")
            if first == S_EMPTY:
                first = v
            elif not p.same_rows(first, v) or p.ax(first) != p.ax(v):
                raise _refuse(op, "values that follow different rows are not supported")
        p.mark(o, p.ax(first), p.src[first], p.off[first])
        return
    if _is_reduce(op):
        var r = _rank(c, x)
        var ax = p.ax(x)
        var keep = _ai(g, n, "keepdims", 1) != 0
        var axes = List[Int]()
        var have = False
        if op == "ArgMax":
            axes.append(_ai(g, n, "axis", 0))
            have = True
        elif len(n.inputs) > 1 and n.inputs[1] != S_EMPTY:
            var av = _pints(c, g, n.inputs[1])
            have = av.ok
            axes = av.v.copy()
        else:
            have = _ail(g, n, "axes", axes)
        if not have or len(axes) == 0:
            if _ai(g, n, "noop_with_empty_axes", 0) != 0:
                p.mark(o, ax, p.src[x], p.off[x])
                return
            raise _refuse(op, "a reduction over the selected rows is not supported")
        var before = 0
        for k in range(len(axes)):  # cpu-route: model graph lowered on the host (one per axis)
            var a = _norm_axis(axes[k], r)
            if a == ax:
                raise _refuse(op, "a reduction over the selected rows is not supported")
            if a < ax:
                before += 1
        p.mark(o, ax if keep else ax - before, p.src[x], p.off[x])
        return
    if op == "MatMul":
        var r0 = _rank(c, x)
        if p.padded(n.inputs[1]) or not p.padded(x) or r0 < 2 or p.ax(x) == r0 - 1:
            raise _refuse(op, "only the selected rows as rows of the left operand are supported")
        p.mark(o, p.ax(x) + _rank(c, o) - r0, p.src[x], p.off[x])
        return
    if op == "Gemm":
        var bad = not p.padded(x) or p.ax(x) != 0 or _ai(g, n, "transA", 0) != 0
        for j in range(1, len(n.inputs)):  # cpu-route: model graph lowered on the host (the operands)
            if p.padded(n.inputs[j]):
                bad = True
        if bad:
            raise _refuse(op, "only the selected rows as rows of A (transA 0) are supported")
        p.mark(o, 0, p.src[x], p.off[x])
        return
    if op == "GatherElements":
        # lane w527 (audit w527a: after every older rule, so no other op pays its test): output position p has the
        # indices' coordinates, and the data's on every axis but `axis`
        var idx = n.inputs[1]
        var axn = _norm_axis(_ai(g, n, "axis", 0), _rank(c, x))
        if p.padded(idx):
            if p.padded(x):
                raise _refuse(op, "a gather of selected rows by selected indices is not supported")
            # the index rows past the count are replaced by 0 before the gather (autograd/import_lower.mojo
            # `_gather_elements`), so they name a valid position
            p.mark(o, p.ax(idx), p.src[idx], p.off[idx])
            return
        if p.ax(x) == axn:
            raise _refuse(op, "a pick of the selected rows by fixed positions (a position may be past the count)")
        p.mark(o, p.ax(x), p.src[x], p.off[x])
        return
    raise _refuse(op, "not supported")


def pad_analyse(g: OnnxGraph, c: RCtx) raises -> PadInfo:
    """The values that follow a NonMaxSuppression selection, and the refusals, over the nodes that reach a graph
    output (with their description inputs), in graph order."""
    var p = PadInfo()
    var live = Dict[Int, Bool]()
    for i in range(len(g.outputs)):  # cpu-route: model graph lowered on the host (graph outputs)
        live[g.outputs[i].name] = True
    var k = len(g.nodes) - 1
    while k >= 0:  # cpu-route: model graph lowered on the host (graph nodes, last to first)
        var hit = False
        for j in range(len(g.nodes[k].outputs)):  # cpu-route: model graph lowered on the host (node outputs)
            var o = g.nodes[k].outputs[j]
            if o != S_EMPTY and o in live:
                hit = True
        if hit:
            for j in range(len(g.nodes[k].inputs)):  # cpu-route: model graph lowered on the host (node inputs)
                if g.nodes[k].inputs[j] != S_EMPTY:
                    live[g.nodes[k].inputs[j]] = True
        k -= 1
    for q in range(len(g.nodes)):  # cpu-route: model graph lowered on the host (graph nodes)
        ref n = g.nodes[q]
        var hit = False
        for j in range(len(n.outputs)):  # cpu-route: model graph lowered on the host (node outputs)
            if n.outputs[j] != S_EMPTY and n.outputs[j] in live:
                hit = True
        if not hit:
            continue
        var op = g.st.text(n.op)
        var reads = False
        for j in range(len(n.inputs)):  # cpu-route: model graph lowered on the host (node inputs)
            var v = n.inputs[j]
            if p.padded(v):
                reads = True
                p.float_nms[p.src[v]] = True
            elif p.is_dyn(v):
                reads = True
                p.float_nms[p.src[p.count_of(v)]] = True
        if op == "NonMaxSuppression" and not reads:
            if len(n.outputs) > 0 and n.outputs[0] != S_EMPTY and c.has(n.outputs[0]):
                p.mark(n.outputs[0], 0, n.outputs[0], 0)
            continue
        if not reads:
            continue
        try:
            _rule(p, g, c, n, op)
        except e:
            var msg = String(e)
            if is_fatal(msg):
                raise Error(msg)
            p.p_node.append(q)
            p.p_why.append(msg)
    return p^
