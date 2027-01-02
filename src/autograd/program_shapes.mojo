# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SHAPE OF A NODE'S VALUE FROM ITS OPERANDS' SHAPES AND ITS RECORDED WORDS (lanes w1301, w1301c and w1341; one rule,
`shape_of_node`), for the operations vmap has a rule for.

A FILE OF ITS OWN (audit w1399). Who reads it: the vmap transform (autograd/program_vmap.mojo, whose file it was in),
Program.validate (autograd/program_validate.mojo) and the plans' maker (autograd/program_extent.mojo). The last is reached by
every unit that runs or fits a program, and none of those needs the transform: an edit of vmap rebuilds the units that map a
program and no other.

Host words over a program's description, once a transform, a report or a plan. A LEAF: it reads the operations' declarations,
the rank-N shape rules and the pools' size rule, and calls nothing of a kernel. State: none."""
from autograd.op_declared import (
    op_declares, op_is_elementary, OPD_WORD_MAP, OPD_CHAIN_PAIR, OPC_MATMUL, OPC_MATMUL_N, OPC_LINEAR, OPC_TRANSPOSE, OPC_RESHAPE, OPC_RESHAPE_N,
    OPC_PERMUTE, OPC_EXPAND, OPC_DETACH, OPC_COPY, OPC_CONCAT, OPC_NARROW, OPC_WHERE, OPC_ARGMAX, OPC_PAD, OPC_SUM,
    OPC_MEAN, OPC_SUM_N, OPC_MEAN_N, OPC_POW, OPC_MINIMUM, OPC_MAXIMUM, OPC_COMPARE, OPC_LOGICAL,
)
from autograd.program import OpsProgram
from autograd.program_pull import OPS_PROGRAM_PULL, pull_answer_dims  # lane w1418
from autograd.rankn import ShapeN, rn_broadcast, rn_normalize_axis, rn_shape
from x_cnn.shape_words import _pool_out  # lane w1341: a pooled axis's size, a function of six numbers

#: the operation codes whose words the rule reads and op_declared.mojo names no constant for (autograd/ops_api.mojo
#: OPS_SOFTMAX, OPS_LOG_SOFTMAX, OPS_LAYER_NORM, OPS_FULL, OPS_MAX, OPS_SOFTMAX_N, OPS_LOG_SOFTMAX_N, OPS_ANY_ALL,
#: OPS_CUMSUM, OPS_RMS_NORM: the same numbers)
comptime _MSE = 24  # (then the absolute, the Huber and the logistic loss: 25, 26, 27)
comptime _BCE_LOGITS = 27
comptime _SOFTMAX = 17
comptime _LOG_SOFTMAX = 18
comptime _LAYER_NORM = 20
comptime _FULL = 30
comptime _MAX = 37
comptime _SOFTMAX_N = 42
comptime _LOG_SOFTMAX_N = 43
comptime _ANY_ALL = 74
comptime _CUMSUM = 75
comptime _RMS_NORM = 77
# lane w1301c: the operations folded into their own batch axis (autograd/ops_api.mojo OPS_CROSS_ENTROPY, OPS_CONV2D,
# OPS_MAXPOOL2D, OPS_AVGPOOL2D; autograd/session_ops_conv.mojo OPS_CONV1D, OPS_CONV2D_ND: the same numbers)
comptime _CROSS_ENTROPY = 28
comptime _CONV2D = 44
comptime _MAXPOOL2D = 45
comptime _AVGPOOL2D = 46
comptime _CONV1D = 130
comptime _CONV2D_ND = 131
# lane w1341: the pools over one, two and three axes with their options, and the adaptive ones (autograd/
# session_ops_pool.mojo OPS_POOL_MAX1D .. OPS_POOL_ADAPTIVE_MAX: the same numbers)
comptime _POOL_FIRST = 140
comptime _POOL_ADAPTIVE_3D = 146
comptime _POOL_LAST = 148


def _is_layer_pool(code: Int) -> Bool:
    return code >= _POOL_FIRST and code <= _POOL_LAST


def _is_map(code: Int, operands: Int) -> Bool:
    """A map of one operand: the operation declares OPD_WORD_MAP, it is log1p, expm1, arctan, arcsin or tan, or it is a detach or a
    copy (the operand's words)."""
    if operands != 1:
        return False
    return (op_declares(code) & OPD_WORD_MAP) != 0 or op_is_elementary(code) or code == OPC_DETACH or code == OPC_COPY


def _is_pair(code: Int, operands: Int) -> Bool:
    """An elementwise operation of two operands that broadcast (autograd/op_declared.mojo OPD_CHAIN_PAIR and the import
    family's pairs, read there: output word t is a scalar function of the two operands' words at t's place)."""
    if operands != 2:
        return False
    return ((op_declares(code) & OPD_CHAIN_PAIR) != 0 or code == OPC_POW or code == OPC_MINIMUM or code == OPC_MAXIMUM
            or code == OPC_COMPARE or code == OPC_LOGICAL)


def _dims_without(s: ShapeN, mask: List[Bool], keep: Bool) -> List[Int]:
    """s's dims with each flagged axis 1 (keep) or left out (autograd/rankn_api.mojo `rn_reduced`'s rule)."""
    var dims = List[Int]()
    for a in range(s.ndim):  # small-loop(a shape's axes)
        if not mask[a]:
            dims.append(s.d[a])
        elif keep:
            dims.append(1)
    return dims^


def _reduce_mask(s: ShapeN, ints: List[Int], first: Int, stop: Int) raises -> List[Bool]:
    """The axes a reduction's words ints[first : stop] list, one flag an axis of s; none listed: every axis
    (autograd/ops_api.mojo `_reduce_n`)."""
    var mask = List[Bool](length=s.ndim, fill=False)
    if stop <= first:
        for a in range(s.ndim):  # small-loop(a shape's axes)
            mask[a] = True
        return mask^
    for i in range(first, stop):  # small-loop(the listed axes: at most 8)
        var a = rn_normalize_axis(ints[i], s.ndim)
        if mask[a]:
            raise Error("an axis is listed twice")
        mask[a] = True
    return mask^


def _matmul_shape(sa: ShapeN, sb: ShapeN) raises -> ShapeN:
    """torch.matmul's answer for operands of at least one dimension (autograd/ops_api.mojo, OPS_MATMUL): a
    one-dimensional first operand is a row, a one-dimensional second one a column, and the added axis is removed."""
    if sa.ndim < 1 or sb.ndim < 1:
        raise Error("matmul takes tensors of at least one dimension")
    var a_dims = List[Int]()
    var b_dims = List[Int]()
    if sa.ndim == 1:
        a_dims.append(1)
    for i in range(sa.ndim):  # small-loop(a shape's axes)
        a_dims.append(sa.d[i])
    for i in range(sb.ndim):  # small-loop(a shape's axes)
        b_dims.append(sb.d[i])
    if sb.ndim == 1:
        b_dims.append(1)
    var na = len(a_dims)
    var nb = len(b_dims)
    if a_dims[na - 1] != b_dims[nb - 2]:
        raise Error("matmul inner dimensions differ")
    var a_lead = List[Int]()
    for i in range(na - 2):  # small-loop(leading axes)
        a_lead.append(a_dims[i])
    var b_lead = List[Int]()
    for i in range(nb - 2):  # small-loop(leading axes)
        b_lead.append(b_dims[i])
    var lead = rn_broadcast(rn_shape(a_lead, "matmul"), rn_shape(b_lead, "matmul"))
    var dims = lead.dims()
    if sa.ndim != 1:
        dims.append(a_dims[na - 2])
    if sb.ndim != 1:
        dims.append(b_dims[nb - 1])
    return rn_shape(dims, "matmul")


def shape_of_node(p: OpsProgram, k: Int, shapes: List[ShapeN], known: List[Bool], values: Int, mut found: Bool) raises -> ShapeN:
    """The shape of node k's value from its operands' shapes (`shapes`, `known`: by place, the program's values then
    its parameters) and its recorded words, for the operations the transform has a rule for; `found` False where the
    words do not say it (an operation that is not read here, an operand of unknown shape). The layout of each
    operation's words is autograd/ops_api.mojo's, named beside each branch. Raises where the words are ones the
    session would refuse; the caller reads that as "not found"."""
    found = False
    var code = p.code[k]
    var first = p.a_at[k]
    var operands = p.a_at[k + 1] - first
    var ni = p.i_at[k + 1] - p.i_at[k]
    var ia = p.i_at[k]
    if code == OPS_PROGRAM_PULL:
        # lane w1418: the pull of a program (autograd/program_pull.mojo): its answer has the recorded shape of the held
        # program's input the gradient is taken in, which the head of its words says (read there: its words, a whole
        # program's, are not copied)
        var dims = pull_answer_dims(p.ints, ia, p.i_at[k + 1])
        if len(dims) == 1 and dims[0] < 0:
            return ShapeN.scalar()
        found = True
        return rn_shape(dims, "program_pull")
    var ints = List[Int]()
    for i in range(ia, p.i_at[k + 1]):  # small-loop(a node's integer words)
        ints.append(p.ints[i])
    if code == _FULL and operands == 0 and ni >= 1:
        # full: [dims...]; two words are (rows, cols)
        found = True
        return rn_shape(ints, "full")
    if operands < 1:
        return ShapeN.scalar()
    var places = List[Int]()
    for j in range(first, p.a_at[k + 1]):  # small-loop(a node's operands)
        var rf = p.args[j]
        var place = rf if rf >= 0 else values - rf - 1
        if not known[place]:
            return ShapeN.scalar()
        places.append(place)
    var s = shapes[places[0]]
    if _is_map(code, operands) or code == _SOFTMAX or code == _LOG_SOFTMAX or code == _LAYER_NORM or code == _RMS_NORM:
        found = True
        return s
    if code == _SOFTMAX_N or code == _LOG_SOFTMAX_N or code == _CUMSUM:
        found = True
        return s
    if _is_pair(code, operands):
        found = True
        return rn_broadcast(s, shapes[places[1]])
    if code == OPC_WHERE and operands == 3:
        found = True
        return rn_broadcast(rn_broadcast(s, shapes[places[1]]), shapes[places[2]])
    if (code == OPC_MATMUL or code == OPC_MATMUL_N) and operands == 2:
        var product = _matmul_shape(s, shapes[places[1]])
        found = True
        return product
    if code == OPC_TRANSPOSE and operands == 1:
        if s.ndim < 2:
            raise Error("transpose takes a tensor of at least 2 dimensions")
        var dims = s.dims()
        dims[s.ndim - 2] = s.d[s.ndim - 1]
        dims[s.ndim - 1] = s.d[s.ndim - 2]
        found = True
        return rn_shape(dims, "transpose")
    if code == OPC_RESHAPE and operands == 1 and ni == 2:
        found = True
        return ShapeN.matrix(ints[0], ints[1])
    if code == OPC_RESHAPE_N and operands == 1 and ni >= 1:
        # [mode, ...]: 0 dims (one may be -1), 1 flatten start end, 2 squeeze axes (none: every length-1 axis),
        # 3 unsqueeze axis
        var dims = List[Int]()
        if ints[0] == 0:
            var have = 1
            var infer = -1
            for i in range(1, ni):  # small-loop(the new dims: at most 8)
                if ints[i] == -1:
                    if infer >= 0:
                        raise Error("at most one dimension can be -1")
                    infer = i - 1
                    dims.append(1)
                else:
                    have *= ints[i]
                    dims.append(ints[i])
            if infer >= 0:
                if have < 1 or s.count() % have != 0:
                    raise Error("cannot infer the -1 dimension")
                dims[infer] = s.count() // have
        elif ints[0] == 1 and ni == 3:
            var nd = s.ndim if s.ndim > 0 else 1
            var start = rn_normalize_axis(ints[1], nd)
            var end = rn_normalize_axis(ints[2], nd)
            if end < start:
                raise Error("flatten: end must not come before start")
            # the axes before `start`, the product of start .. end as one axis, the axes behind `end` (a tensor without
            # an axis: one axis of length 1)
            var merged = 1
            for a in range(s.ndim):  # small-loop(a shape's axes)
                if a < start:
                    dims.append(s.d[a])
                elif a <= end:
                    merged *= s.d[a]
            dims.append(merged)
            for a in range(end + 1, s.ndim):  # small-loop(a shape's axes)
                dims.append(s.d[a])
        elif ints[0] == 2:
            var listed = List[Int]()
            for i in range(1, ni):  # small-loop(the listed axes)
                listed.append(ints[i])
            var mask = List[Bool](length=s.ndim, fill=False)
            for a in range(s.ndim):  # small-loop(a shape's axes)
                mask[a] = len(listed) == 0 and s.d[a] == 1
            for i in range(len(listed)):  # small-loop(the listed axes)
                var a = rn_normalize_axis(listed[i], s.ndim)
                if s.d[a] != 1:
                    raise Error("squeeze: an axis that is not of length 1")
                mask[a] = True
            dims = _dims_without(s, mask, False)
        elif ints[0] == 3 and ni == 2:
            var at = rn_normalize_axis(ints[1], s.ndim + 1)
            for a in range(s.ndim + 1):  # small-loop(a shape's axes)
                if a == at:
                    dims.append(1)
                if a < s.ndim:
                    dims.append(s.d[a])
        else:
            return ShapeN.scalar()
        found = True
        return rn_shape(dims, "reshape")
    if code == OPC_PERMUTE and operands == 1 and ni >= 1:
        # [mode, ...]: 0 the axes, 1 two axes swapped
        var order = _permutation_of(s.ndim, ints)
        var dims = List[Int]()
        for a in range(s.ndim):  # small-loop(a shape's axes)
            dims.append(s.d[order[a]])
        found = True
        return rn_shape(dims, "permute")
    if (code == OPC_SUM or code == OPC_MEAN) and operands == 1 and ni >= 1:
        # [axis] over the matrix view (rows = every dim but the last): -1 every element (1, 1), 0 the columns' sums
        # (1, cols), 1 the rows' sums (rows, 1); axis 0 of a tensor of one dimension is every element
        # (autograd/ops_api.mojo OPS_SUM)
        if ints[0] < -1 or ints[0] > 1:
            raise Error("a sum's axis word is -1, 0 or 1")
        found = True
        if ints[0] == -1 or (ints[0] == 0 and s.ndim == 1):
            return ShapeN.matrix(1, 1)
        if ints[0] == 0:
            return ShapeN.matrix(1, s.cols())
        if s.ndim >= 3:
            return s.with_last(1)  # (autograd/tape.mojo `_reduce`: the leading dims and (1,) for a tensor of rank 3 or more)
        return ShapeN.matrix(s.rows(), 1)
    if (code == OPC_SUM_N or code == OPC_MEAN_N or code == _MAX or code == _ANY_ALL) and operands == 1:
        # [keepdims (-1, 0, 1), axes...]; any / all: [kind, keepdims, axes...]. No axis: every element; then the
        # default keepdims answers (1, 1). The default keeps the axes of a tensor of at most 2 dimensions
        var at = 1 if code == _ANY_ALL else 0
        if ni <= at:
            raise Error("a reduction takes keepdims and its axes")
        var kd = ints[at]
        if kd < -1 or kd > 1:
            raise Error("keepdims must be -1, 0 or 1")
        var mask = _reduce_mask(s, ints, at + 1, ni)
        found = True
        if ni == at + 1 and kd == -1:
            return ShapeN.matrix(1, 1)
        return rn_shape(_dims_without(s, mask, kd == 1 or (kd == -1 and s.ndim <= 2)), "reduce")
    if code == OPC_ARGMAX and operands == 1 and ni >= 3:
        # [axis, keepdims (0, 1), form]
        if s.ndim < 1:
            raise Error("argmax takes a tensor of at least one dimension")
        var mask = List[Bool](length=s.ndim, fill=False)
        mask[rn_normalize_axis(ints[0], s.ndim)] = True
        found = True
        return rn_shape(_dims_without(s, mask, ints[1] == 1), "argmax")
    if code == OPC_CONCAT and ni >= 1:
        # [axis]; any number of tensors
        if operands == 1:
            found = True
            return s
        if s.ndim < 1:
            return ShapeN.scalar()
        var axis = rn_normalize_axis(ints[0], s.ndim)
        var dims = s.dims()
        for j in range(1, operands):  # small-loop(the joined tensors)
            var other = shapes[places[j]]
            if other.ndim != s.ndim:
                raise Error("concat: the tensors' ranks differ")
            dims[axis] += other.d[axis]
        found = True
        return rn_shape(dims, "concat")
    if code == OPC_NARROW and operands == 1 and ni >= 4:
        # [axis, piece, mode, ...]: mode 0 the sizes, mode 1 the count of equal sections, mode 2 start, length, step
        if s.ndim < 1:
            return ShapeN.scalar()
        var axis = rn_normalize_axis(ints[0], s.ndim)
        var dims = s.dims()
        if ints[2] == 0:
            if ints[1] < 0 or 3 + ints[1] >= ni:
                raise Error("split: piece out of range")
            dims[axis] = ints[3 + ints[1]]
        elif ints[2] == 1:
            if ints[3] < 1 or s.d[axis] % ints[3] != 0:
                raise Error("split: not divisible into equal sections")
            dims[axis] = s.d[axis] // ints[3]
        elif ints[2] == 2 and ni == 6:
            dims[axis] = ints[4]
        else:
            return ShapeN.scalar()
        found = True
        return rn_shape(dims, "split")
    if code == OPC_PAD and operands == 1:
        # [before 0 .. before n-1, after 0 .. after n-1]
        if s.ndim < 1 or ni != 2 * s.ndim:
            raise Error("pad takes two pads for each axis")
        var dims = List[Int]()
        for a in range(s.ndim):  # small-loop(a shape's axes)
            dims.append(s.d[a] + ints[a] + ints[s.ndim + a])
        found = True
        return rn_shape(dims, "pad")
    if code == OPC_EXPAND and operands == 1 and ni >= 1:
        # [dims...]: the NumPy broadcast of the operand's shape and the dims
        found = True
        return rn_broadcast(s, rn_shape(ints, "expand"))
    if code >= _MSE and code <= _BCE_LOGITS and operands == 2 and ni >= 1:
        # [reduction: 0 mean, 1 sum, 3 none]: the terms' shape, or one number as the matrix (1, 1)
        found = True
        if ints[0] == 3:
            return s
        return ShapeN.matrix(1, 1)
    if code == OPC_LINEAR and (operands == 2 or operands == 3) and ni >= 1:
        # [activation, layout (optional: 1 the weight is (outputs, inputs))]; x's last axis is the feature axis
        var weight = shapes[places[1]]
        if weight.ndim != 2 or s.ndim < 1:
            return ShapeN.scalar()
        var outputs = weight.d[0] if (ni > 1 and ints[1] == 1) else weight.d[1]
        found = True
        if s.ndim > 2:
            return s.with_last(outputs)
        return ShapeN.matrix(s.rows(), outputs)
    # lane w1301c: the convolutions, the two pools and the class loss (what their folded forms' reshapes need)
    if (code == _CONV2D or code == _CONV1D or code == _CONV2D_ND) and (operands == 2 or operands == 3):
        var answer = _conv_answer(code, s, shapes[places[1]], ints)
        found = True
        return answer
    if (code == _MAXPOOL2D or code == _AVGPOOL2D) and operands == 1 and ni >= 2:
        # [kernel, stride] over (N, C, H, W): no padding, the size rounded down (autograd/rankn_conv.mojo `_pool_block`)
        if s.ndim != 4 or ints[0] < 1 or ints[1] < 1 or s.d[2] < ints[0] or s.d[3] < ints[0]:
            raise Error("a pool takes x (N, C, H, W) and a window that fits it")
        var dims: List[Int] = [s.d[0], s.d[1], (s.d[2] - ints[0]) // ints[1] + 1, (s.d[3] - ints[0]) // ints[1] + 1]
        found = True
        return rn_shape(dims, "pool")
    if _is_layer_pool(code) and operands == 1:
        var answer = _pool_answer(code, s, ints)
        found = True
        return answer
    if code == _CROSS_ENTROPY and operands >= 2 and ni >= 1 and s.ndim >= 2:
        # [reduction: 0 mean, 1 sum, 3 none, ...]: one number as the matrix (1, 1), or the losses in the logits'
        # leading shape (autograd/ops_api.mojo OPS_CROSS_ENTROPY: `slo_leading_shape`)
        found = True
        if ints[0] != 3:
            return ShapeN.matrix(1, 1)
        var dims = List[Int]()
        for a in range(s.ndim - 1):  # small-loop(a shape's axes)
            dims.append(s.d[a])
        return rn_shape(dims, "cross_entropy")
    return ShapeN.scalar()


def _conv_answer(code: Int, sx: ShapeN, sw: ShapeN, ints: List[Int]) raises -> ShapeN:
    """The shape of a convolution's answer from its operands' shapes and its recorded words (lane w1301c). The words
    (autograd/ops_api.mojo OPS_CONV2D: [stride, padding, groups (optional)], both axes alike, taps one apart;
    autograd/session_ops_conv.mojo: conv1d [stride, padding, dilation, groups], conv2d with per-axis words [stride h,
    stride w, padding h, padding w, dilation h, dilation w, groups]); x (N, C, spatial...), the weight (out_channels,
    C / groups, kernel...): (N, out_channels, (size + 2 padding - dilation (kernel - 1) - 1) // stride + 1 an axis).
    Raises for words the session would refuse."""
    var spatial = 1 if code == _CONV1D else 2
    if sx.ndim != spatial + 2 or sw.ndim != spatial + 2:
        raise Error("a convolution takes x and a weight of the same rank")
    if (code == _CONV2D and len(ints) < 2) or (code == _CONV1D and len(ints) != 4) or (code == _CONV2D_ND and len(ints) != 7):
        raise Error("a convolution's words are its strides, pads, tap spacings and groups")
    var dims: List[Int] = [sx.d[0], sw.d[0]]
    for a in range(spatial):  # small-loop(the spatial axes: one or two)
        var step = ints[0]
        var pad = ints[1]
        var gap = 1
        if code == _CONV1D:
            gap = ints[2]
        elif code == _CONV2D_ND:
            step = ints[a]
            pad = ints[2 + a]
            gap = ints[4 + a]
        if step < 1 or pad < 0 or gap < 1:
            raise Error("a convolution needs stride >= 1, padding >= 0 and dilation >= 1")
        var span = gap * (sw.d[2 + a] - 1) + 1
        var size = sx.d[2 + a] + 2 * pad
        if size < span:
            raise Error("a convolution's kernel is larger than its padded input")
        dims.append((size - span) // step + 1)
    return rn_shape(dims, "conv")


def _pool_answer(code: Int, s: ShapeN, ints: List[Int]) raises -> ShapeN:
    """The shape of a pool's answer from its operand's shape (N, C, spatial...) and its recorded words (lane w1341;
    autograd/session_ops_pool.mojo `pool_int_count`): a maximum's [kernel, stride, padding, dilation (one an axis each),
    ceil_mode], an average's without the dilation and with two words behind; an adaptive pool's output sizes, 0 keeping
    the input's (over one or two axes behind a word that says how many). The size of an axis is the pool's own rule
    (x_cnn/shape_words.mojo `_pool_out`). Raises for words the session would refuse."""
    var sizes_at = -1
    var axes = 1 + (code - _POOL_FIRST) // 2
    if code == _POOL_ADAPTIVE_3D:
        axes = 3
        sizes_at = 0
    elif code > _POOL_ADAPTIVE_3D:
        axes = ints[0]
        sizes_at = 1
    if s.ndim != axes + 2 or axes < 1 or axes > 3:
        raise Error("a pool takes x (N, C, ...) with the axes its words say")
    var maximum = code % 2 == 0
    if len(ints) < (sizes_at + axes if sizes_at >= 0 else (4 if maximum else 3) * axes + 1):
        raise Error("a pool's words are its windows, steps, pads and options")
    var dims: List[Int] = [s.d[0], s.d[1]]
    for a in range(axes):  # small-loop(the pooled axes: at most three)
        var size = s.d[2 + a]
        if sizes_at >= 0:
            size = ints[sizes_at + a] if ints[sizes_at + a] != 0 else size
        else:
            var gap = ints[3 * axes + a] if maximum else 1
            if ints[a] < 1 or ints[axes + a] < 1 or gap < 1:
                raise Error("a pool needs a window, a step and a tap spacing of at least 1")
            size = _pool_out(size, ints[a], ints[2 * axes + a], ints[axes + a], gap, ints[(4 if maximum else 3) * axes] != 0)
        if size < 1:
            raise Error("a pool's window does not fit its input")
        dims.append(size)
    return rn_shape(dims, "pool")


def _shape_if_said(p: OpsProgram, k: Int, shapes: List[ShapeN], known: List[Bool], values: Int, mut found: Bool) -> ShapeN:
    """`shape_of_node`, with words the session would refuse read as "not said"."""
    try:
        return shape_of_node(p, k, shapes, known, values, found)
    except:
        found = False
        return ShapeN.scalar()


def _permutation_of(rank: Int, ints: List[Int]) raises -> List[Int]:
    """The order of the axes a permute's words [mode, ...] say for a tensor of `rank` axes (autograd/ops_api.mojo
    OPS_PERMUTE: mode 0 lists every axis once, mode 1 swaps two)."""
    var order = List[Int]()
    if ints[0] == 0:
        if len(ints) - 1 != rank:
            raise Error("permute: the axes must list each of the tensor's axes once")
        var seen = List[Bool](length=rank, fill=False)
        for i in range(1, len(ints)):  # small-loop(the axes: at most 8)
            var a = rn_normalize_axis(ints[i], rank)
            if seen[a]:
                raise Error("permute: an axis is listed twice")
            seen[a] = True
            order.append(a)
        return order^
    if len(ints) < 3 or rank < 2:
        raise Error("transpose takes two axes of a tensor of at least 2 dimensions")
    for a in range(rank):  # small-loop(a shape's axes)
        order.append(a)
    var one = rn_normalize_axis(ints[1], rank)
    var other = rn_normalize_axis(ints[2], rank)
    order[one] = other
    order[other] = one
    return order^
