# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The boolean-mask assignment idiom of an ONNX import graph (lane onnx-ops-3, 2026-11-29).

PyTorch exports `out[mask] = f(x[mask])` as NonZero(mask) -> Transpose(perm [1, 0]) -> GatherND reads ->
elementwise arithmetic -> ScatterND(out, indices, values) (opset 11+ `masked_scatter`), and the masked fill of
a fresh tensor as Where(Cast(mask), Reshape(values, []), base). NonZero's output length depends on the data,
which a captured session program cannot hold. For elementwise f the group equals a select over the full tensor:
f computed at every position, then Where(mask, f(x), base). `masked_rewrite` recognises the group on the graph's
names and ops and rewrites its nodes in place, for the import only (`masked_restore` puts the reader's nodes
back before onnx_import returns):

* an index I: Transpose(NonZero(m), perm [1, 0]), the NonZero read only by that Transpose; m may be
  Expand(m0, shape) of a mask m0 (the same mask when the shapes agree: checked after the shapes resolve);
* GatherND(X, I) (batch_dims 0) -> Identity(X), X of m's shape (checked): a masked value of mask m;
* an elementwise node (the unary and binary ops of the import table, Neg, Clip, Cast, IsNaN) whose masked inputs
  share one mask and whose other inputs hold one element at rank 0 or 1 (checked): a masked value;
* Reshape(v, [-1]) of a masked value -> Identity: a masked value; Reshape(v, []) or Reshape(v, [1]) -> Identity:
  a masked scalar, read only as Where's value under the same mask (Where(m or Cast(m, bool), s, base));
* Slice(v, [0], Gather(Shape(I'), 0) or Unsqueeze of it, [0]) of a masked value, I' an index of the same mask
  (masked_scatter's slice of the values to the index count) -> Identity: a masked value;
* ScatterND(B, I, v) (reduction none), v masked with I's mask -> Where(m, v, B), m of B's shape (checked);
* Shape(I) and the Gather / Unsqueeze / Squeeze / Cast nodes reading only it, NonZero and its Transpose: left
  unread (they drop out of the needed nodes).

Anything else that reads an index, a masked value or a masked scalar (a reduction, a graph output, a Where under
another mask, a non-elementwise op) leaves the graph unrewritten, and the import refuses NonZero with the
reason. The rewrite is all or nothing for a graph.

Exactness: a masked value at its k-th position is f(x) at the k-th true position of the mask, which is what the
select reads at that position, so the result is ONNX's bit for bit wherever ONNX defines one. The masked fill
form (Reshape to a scalar) is defined by ONNX only when the mask holds exactly one true position; there the
select is ONNX's result too, and for any other mask it is the PyTorch module's (each true position gets its own
f(x)), where an ONNX runtime fails on the reshape.

Description only: names, ops and the static integers of the first shape resolution; no element is read."""
# cpu-route: model graph lowered on the host (the import step before the runtime: node names and ops).

from autograd.import_reader import AK_INT, AK_INTS, AK_STRING, GNode, OnnxGraph, S_EMPTY, _last_attr
from autograd.import_resolve import RCtx


@fieldwise_init
struct MaskedCheck(Copyable, Movable):
    """After the shapes resolve: values a and b of one shape (b == S_EMPTY: a holds one element at rank 0 or 1),
    reported on node `node` (its slot) with op `op` (the graph's own) when not."""
    var node: Int
    var op: Int
    var a: Int
    var b: Int


@fieldwise_init
struct MaskedProblem(Copyable, Movable):
    var node: Int
    var why: String


struct MaskedRewrite(Movable):
    """The state of one import's rewrite: found when the graph was rewritten (saved holds the reader's nodes)."""
    var found: Bool
    var nonzero: Int     # the first NonZero node's name, S_EMPTY when the graph has none
    var reason: String   # why the idiom was not recognised (NonZero present, found False)
    var saved: List[GNode]
    var checks: List[MaskedCheck]

    def __init__(out self):
        self.found = False
        self.nonzero = S_EMPTY
        self.reason = String("")
        self.saved = List[GNode]()
        self.checks = List[MaskedCheck]()


@fieldwise_init
struct _Rw(Copyable, Movable):
    var node: Int
    var op: String
    var inputs: List[Int]


def _elementwise(op: String) -> Bool:
    """The elementwise ops of the import table a masked value may pass through."""
    return (op == "Add" or op == "Sub" or op == "Mul" or op == "Div" or op == "Pow" or op == "Max" or op == "Min"
            or op == "Equal" or op == "Greater" or op == "Less" or op == "GreaterOrEqual" or op == "LessOrEqual"
            or op == "And" or op == "Or" or op == "Not" or op == "Neg" or op == "Relu" or op == "Sigmoid"
            or op == "Tanh" or op == "Exp" or op == "Log" or op == "Sqrt" or op == "Reciprocal" or op == "Erf"
            or op == "Softplus" or op == "Abs" or op == "Floor" or op == "Ceil" or op == "Round" or op == "Sin"
            or op == "Cos" or op == "Sign" or op == "HardSwish" or op == "LeakyRelu" or op == "Elu"
            or op == "HardSigmoid" or op == "Gelu" or op == "Clip" or op == "Cast" or op == "Identity"
            or op == "IsNaN" or op == "CastLike")  # lane w526: CastLike, the Cast to its input 1's type


def _ints_are(mut c: RCtx, g: OnnxGraph, name: Int, want: List[Int]) -> Bool:
    """Value `name` folds to exactly `want` (the first resolution's integers)."""
    var v = c.maybe_ints(g, name)
    if not v.ok or len(v.v) != len(want):
        return False
    for i in range(len(want)):  # cpu-route: model graph lowered on the host (a few integers)
        if v.v[i] != want[i]:
            return False
    return True


def _attr_ints_are(g: OnnxGraph, n: GNode, name: String, want: List[Int]) -> Bool:
    var k = _last_attr(g.st, n.attrs, name)
    if k < 0 or n.attrs[k].kind != AK_INTS or len(n.attrs[k].ints) != len(want):
        return False
    for i in range(len(want)):  # cpu-route: model graph lowered on the host (a few integers)
        if n.attrs[k].ints[i] != want[i]:
            return False
    return True


def _attr_int(g: OnnxGraph, n: GNode, name: String, default: Int) -> Int:
    var k = _last_attr(g.st, n.attrs, name)
    if k < 0 or n.attrs[k].kind != AK_INT:
        return default
    return n.attrs[k].i


def _q(g: OnnxGraph, name: Int) -> String:
    return "'" + g.st.text(name) + "'"


def _fail(g: OnnxGraph, n: GNode, what: String) -> String:
    return (_q(g, n.name) + " (" + g.st.text(n.op) + ") " + what + "; the boolean-mask idiom (NonZero -> "
            + "Transpose -> GatherND, elementwise ops, ScatterND) is imported as a select only when every reader of "
            + "its indices and masked values is part of it")


def masked_rewrite(mut g: OnnxGraph, mut c: RCtx) raises -> MaskedRewrite:
    """Recognise the idiom (this module's docstring) and rewrite g's nodes in place; `c` is the first shape
    resolution (its folded integers are read). Called by onnx_import only when that resolution left nodes without
    a rule; a graph without a NonZero returns at the first test."""
    var m = MaskedRewrite()
    var nz_op = g.st.find("NonZero")
    if nz_op < 0:
        return m^
    var prod = Dict[Int, Int]()
    for k in range(len(g.nodes)):  # cpu-route: model graph lowered on the host (graph nodes)
        for j in range(len(g.nodes[k].outputs)):  # cpu-route: model graph lowered on the host (node outputs)
            if g.nodes[k].outputs[j] != S_EMPTY:
                prod[g.nodes[k].outputs[j]] = k
    var idx_mask = Dict[Int, Int]()   # index I -> its mask (an Expand's source when the NonZero reads an Expand)
    var idx_src = Dict[Int, Int]()    # index I -> the value its NonZero reads
    var dead = Dict[Int, Bool]()      # values nothing may read after the rewrite
    var dead_node = Dict[Int, Bool]()
    var nnz_of = Dict[Int, Int]()     # Gather(Shape(I), 0) (or its Unsqueeze) -> I's mask: the true-count
    var mask_of = Dict[Int, Int]()    # masked value -> mask
    var scal_of = Dict[Int, Int]()    # masked scalar -> mask
    var rws = List[_Rw]()
    var checks = List[MaskedCheck]()
    var cast_op = g.st.find("Cast")
    var seen = False
    for k in range(len(g.nodes)):  # cpu-route: model graph lowered on the host (graph nodes)
        if g.nodes[k].op != nz_op:
            continue
        ref n = g.nodes[k]
        var dom = g.st.text(n.domain)
        if dom.byte_length() != 0 and dom != "ai.onnx":
            continue
        seen = True
        if m.nonzero == S_EMPTY:
            m.nonzero = n.name
        if len(n.inputs) < 1 or len(n.outputs) < 1 or n.inputs[0] == S_EMPTY:
            m.reason = _fail(g, n, "has no input")
            return m^
        var z = n.outputs[0]
        var reader = -1
        var readers = 0
        for q in range(len(g.nodes)):  # cpu-route: model graph lowered on the host (the readers of one value)
            for j in range(len(g.nodes[q].inputs)):  # cpu-route: model graph lowered on the host (node inputs)
                if g.nodes[q].inputs[j] == z:
                    readers += 1
                    reader = q
        var perm: List[Int] = [1, 0]
        if (readers != 1 or g.st.text(g.nodes[reader].op) != "Transpose"
                or not _attr_ints_are(g, g.nodes[reader], "perm", perm)):
            m.reason = _fail(g, n, "is not read by exactly one Transpose(perm [1, 0])")
            return m^
        var idx = g.nodes[reader].outputs[0]
        var src = n.inputs[0]
        var norm = src
        var p = prod.get(src)
        if p and g.st.text(g.nodes[p.value()].op) == "Expand" and len(g.nodes[p.value()].inputs) > 0:
            norm = g.nodes[p.value()].inputs[0]
            checks.append(MaskedCheck(k, n.op, src, norm))
        idx_mask[idx] = norm
        idx_src[idx] = src
        dead[z] = True
        dead[idx] = True
        dead_node[k] = True
        dead_node[reader] = True
    if not seen:
        return m^
    for k in range(len(g.nodes)):  # cpu-route: model graph lowered on the host (graph nodes, in order)
        if k in dead_node:
            continue
        ref n = g.nodes[k]
        var op = g.st.text(n.op)
        var has_idx = False
        var has_dead = False
        var has_m = False
        var has_s = False
        for j in range(len(n.inputs)):  # cpu-route: model graph lowered on the host (node inputs)
            var x = n.inputs[j]
            if x == S_EMPTY:
                continue
            if x in idx_mask:
                has_idx = True
            elif x in dead:
                has_dead = True
            if x in mask_of:
                has_m = True
            if x in scal_of:
                has_s = True
        if not (has_idx or has_dead or has_m or has_s):
            continue
        var out0 = n.outputs[0] if len(n.outputs) > 0 else S_EMPTY
        if op == "Shape" and len(n.inputs) == 1 and n.inputs[0] in idx_mask:
            dead_node[k] = True
            dead[out0] = True
            if _attr_int(g, n, "start", 0) == 0:
                nnz_of[out0] = -1 - idx_mask[n.inputs[0]]  # a shape of I (decoded below by Gather)
            continue
        if has_dead and not has_idx and not has_m and not has_s and (op == "Gather" or op == "Unsqueeze"
                                                                     or op == "Squeeze" or op == "Cast"
                                                                     or op == "CastLike"):
            dead_node[k] = True
            dead[out0] = True
            var src0 = n.inputs[0]
            if src0 in nnz_of:
                var code = nnz_of[src0]
                if op == "Gather" and code < 0 and _attr_int(g, n, "axis", 0) == 0 and len(n.inputs) > 1:
                    var zero: List[Int] = [0]
                    if _ints_are(c, g, n.inputs[1], zero):
                        nnz_of[out0] = -1 - code  # dim 0 of I: the true count of I's mask
                elif op == "Unsqueeze" and code >= 0:
                    var ax: List[Int] = [0]
                    if (len(n.inputs) > 1 and _ints_are(c, g, n.inputs[1], ax)) or _attr_ints_are(g, n, "axes", ax):
                        nnz_of[out0] = code
                elif (op == "Cast" or op == "CastLike") and code >= 0:  # audit w526a: CastLike too
                    nnz_of[out0] = code
            continue
        if (op == "GatherND" and len(n.inputs) == 2 and n.inputs[1] in idx_mask and not has_dead and not has_m
                and not has_s and n.inputs[0] not in idx_mask):
            if _attr_int(g, n, "batch_dims", 0) != 0:
                m.reason = _fail(g, n, "has batch_dims " + String(_attr_int(g, n, "batch_dims", 0)))
                return m^
            var ix = n.inputs[1]
            mask_of[out0] = idx_mask[ix]
            rws.append(_Rw(k, String("Identity"), [n.inputs[0]]))
            checks.append(MaskedCheck(k, n.op, n.inputs[0], idx_src[ix]))
            continue
        if op == "ScatterND" and len(n.inputs) == 3 and n.inputs[1] in idx_mask:
            var ix = n.inputs[1]
            var v = n.inputs[2]
            var red = String("none")
            var rk = _last_attr(g.st, n.attrs, "reduction")
            if rk >= 0 and n.attrs[rk].kind == AK_STRING:
                red = g.st.text(n.attrs[rk].s)
            if red != "none":
                m.reason = _fail(g, n, "has reduction '" + red + "'")
                return m^
            if v not in mask_of or mask_of[v] != idx_mask[ix]:
                m.reason = _fail(g, n, "writes values that are not gathered under its indices' mask")
                return m^
            var b = n.inputs[0]
            if b in idx_mask or b in dead or b in mask_of or b in scal_of:
                m.reason = _fail(g, n, "writes into a masked value")
                return m^
            rws.append(_Rw(k, String("Where"), [idx_src[ix], v, b]))
            checks.append(MaskedCheck(k, n.op, idx_src[ix], b))
            continue
        if has_idx:
            m.reason = _fail(g, n, "reads the indices of a NonZero")
            return m^
        if op == "Reshape" and len(n.inputs) == 2 and n.inputs[0] in mask_of and not has_dead and not has_s:
            var flat: List[Int] = [-1]
            var one: List[Int] = [1]
            var none = List[Int]()
            if _ints_are(c, g, n.inputs[1], flat):
                mask_of[out0] = mask_of[n.inputs[0]]
            elif _ints_are(c, g, n.inputs[1], none) or _ints_are(c, g, n.inputs[1], one):
                scal_of[out0] = mask_of[n.inputs[0]]
            else:
                m.reason = _fail(g, n, "reshapes masked values to a shape other than [-1], [] or [1]")
                return m^
            rws.append(_Rw(k, String("Identity"), [n.inputs[0]]))
            continue
        if op == "Slice" and len(n.inputs) >= 3 and n.inputs[0] in mask_of and not has_s:
            var mk = mask_of[n.inputs[0]]
            var zero: List[Int] = [0]
            var one: List[Int] = [1]
            var ok = _ints_are(c, g, n.inputs[1], zero) and n.inputs[2] in nnz_of and nnz_of[n.inputs[2]] == mk
            if len(n.inputs) > 3 and n.inputs[3] != S_EMPTY and not _ints_are(c, g, n.inputs[3], zero):
                ok = False
            if len(n.inputs) > 4 and n.inputs[4] != S_EMPTY and not _ints_are(c, g, n.inputs[4], one):
                ok = False
            if not ok:
                m.reason = _fail(g, n, "slices masked values other than to the true count of their mask")
                return m^
            mask_of[out0] = mk
            rws.append(_Rw(k, String("Identity"), [n.inputs[0]]))
            continue
        if op == "Where" and len(n.inputs) == 3 and n.inputs[1] in scal_of and not has_dead:
            var mk = scal_of[n.inputs[1]]
            var cond = n.inputs[0]
            var cp = prod.get(cond)
            if cp and g.nodes[cp.value()].op == cast_op and _attr_int(g, g.nodes[cp.value()], "to", -1) == 9:
                cond = g.nodes[cp.value()].inputs[0]
            var same = cond == mk
            if not same:
                for e in idx_src.items():  # cpu-route: model graph lowered on the host (the NonZero indices)
                    if e.value == cond and idx_mask[e.key] == mk:
                        same = True
            var b = n.inputs[2]
            if not same or n.inputs[0] in mask_of or n.inputs[0] in scal_of or b in mask_of or b in scal_of:
                m.reason = _fail(g, n, "selects a masked scalar under another condition")
                return m^
            continue
        if _elementwise(op) and has_m and not has_s and not has_dead:
            var mk = -2
            for j in range(len(n.inputs)):  # cpu-route: model graph lowered on the host (node inputs)
                var x = n.inputs[j]
                if x == S_EMPTY or (j > 0 and op == "CastLike"):
                    # audit w526a: CastLike's input 1 gives only the target type, never values: no mask, no check
                    continue
                if x in mask_of:
                    if mk == -2:
                        mk = mask_of[x]
                    elif mask_of[x] != mk:
                        m.reason = _fail(g, n, "combines values gathered under two masks")
                        return m^
                else:
                    checks.append(MaskedCheck(k, n.op, x, S_EMPTY))
            for j in range(len(n.outputs)):  # cpu-route: model graph lowered on the host (node outputs)
                if n.outputs[j] != S_EMPTY:
                    mask_of[n.outputs[j]] = mk
            continue
        m.reason = _fail(g, n, "reads masked values")
        return m^
    for i in range(len(g.outputs)):  # cpu-route: model graph lowered on the host (graph outputs)
        var o = g.outputs[i].name
        if o in mask_of or o in scal_of or o in dead:
            m.reason = "graph output " + _q(g, o) + " holds masked values (a data-dependent length)"
            return m^
    # every reader is part of the idiom: rewrite (the reader's nodes kept to put back)
    m.saved = g.nodes.copy()
    for r in range(len(rws)):  # cpu-route: model graph lowered on the host (the rewritten nodes)
        g.nodes[rws[r].node].op = g.st.intern(rws[r].op)
        g.nodes[rws[r].node].inputs = rws[r].inputs.copy()
    m.checks = checks^
    m.found = True
    return m^


def masked_problems(g: OnnxGraph, c: RCtx, m: MaskedRewrite) raises -> List[MaskedProblem]:
    """The checks of a rewrite on the second shape resolution (a value without a shape is an upstream problem,
    already listed)."""
    var out = List[MaskedProblem]()
    for i in range(len(m.checks)):  # cpu-route: model graph lowered on the host (one per check)
        ref k = m.checks[i]
        if not c.has(k.a) or (k.b != S_EMPTY and not c.has(k.b)):
            continue
        var sa = c.shape(k.a)
        if k.b == S_EMPTY:
            var n = 1
            for j in range(len(sa)):  # cpu-route: model graph lowered on the host (one per axis)
                n *= sa[j]
            if len(sa) > 1 or n != 1:
                out.append(MaskedProblem(k.node, "the boolean-mask idiom reads " + _q(g, k.a)
                                         + " beside its masked values (one element at rank 0 or 1 is supported)"))
            continue
        var sb = c.shape(k.b)
        var same = len(sa) == len(sb)
        if same:
            for j in range(len(sa)):  # cpu-route: model graph lowered on the host (one per axis)
                if sa[j] != sb[j]:
                    same = False
        if not same:
            out.append(MaskedProblem(k.node, "the boolean-mask idiom needs " + _q(g, k.a) + " and " + _q(g, k.b)
                                     + " of one shape"))
    return out^


def masked_restore(mut g: OnnxGraph, mut m: MaskedRewrite):
    """Put the reader's nodes back (a no-op when nothing was rewritten)."""
    if m.found:
        swap(g.nodes, m.saved)
        m.found = False
