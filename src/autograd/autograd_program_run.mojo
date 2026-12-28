# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN half of `providers/python/autograd_program_pyapi.mojo` (wave 8 run
split): the buffer format kind, the builtin class words a list input is read
against, the declared and the held shape of an imported value, the typed layout
check of a buffer-protocol input, the typed ProgramInput of a converted
sequence, and the fit's loss code. Typed Mojo only: no Python import."""
from core.cast_in import CastIn, CAST_KIND_FLOAT, CAST_KIND_SIGNED, CAST_KIND_UNSIGNED, CAST_KIND_BOOL
from autograd.program import shape_text
from autograd.rankn import ShapeN
from autograd.program_io import ProgramInput


def _buffer_kind(format: String, itemsize: Int) -> Int:
    """The CAST_KIND_* of a native-order buffer format of one of the
    supported element types, or -1 (the caller then takes the attribute
    path, which spells every refusal)."""
    var code = format
    if code.byte_length() == 2:
        var order = String(code[byte=0])
        # '@' and '=' are native order; '<' is native on every supported
        # (little-endian) host; '>' and '!' fall back (refused there).
        if order != "@" and order != "=" and order != "<":
            return -1
        var element = String(code[byte=1])
        code = element^
    elif code.byte_length() != 1:
        return -1
    if code == "?":
        return CAST_KIND_BOOL if itemsize == 1 else -1
    if code == "b" or code == "h" or code == "i" or code == "l" or code == "q":
        return CAST_KIND_SIGNED
    if code == "B" or code == "H" or code == "I" or code == "L" or code == "Q":
        return CAST_KIND_UNSIGNED
    if (code == "e" and itemsize == 2) or (code == "f" and itemsize == 4) or (code == "d" and itemsize == 8):
        return CAST_KIND_FLOAT
    return -1


@fieldwise_init
struct _SequenceWords(ImplicitlyCopyable, Movable):
    """The exact builtin class words a list input is read against."""
    var list_word: Int
    var tuple_word: Int
    var int_word: Int
    var float_word: Int
    var bool_word: Int


# THE DECLARED SHAPES OF AN IMPORTED MODEL (lane w979). The import holds a value the model file declares with no axis or
# one as a tensor of two (autograd/import_lower.mojo `_session_shape`: a scalar (1, 1), an [n] vector (1, n)), and the
# captured program's shapes are those. The caller's arrays are the model's: an [n] input is given with one axis and an [n]
# output answered with one. The three functions below are that rule, one body for ImportedProgram's calls
# (autograd/session_member.mojo) and the catalog's check (autograd/hf_catalog_verify.mojo).


def imported_ranks(in_dims: List[List[Int]], out_dims: List[List[Int]]) -> List[Int]:
    """The declared rank of each input, then of each output; empty when every one has two axes or more (the captured
    shapes are then the declared ones, and a run pays one length compare per tensor). Once per import."""
    var ranks = List[Int](capacity=len(in_dims) + len(out_dims))
    var low = False
    for k in range(len(in_dims)):  # small-loop(the model's declared inputs): shape metadata
        ranks.append(len(in_dims[k]))
        low = low or len(in_dims[k]) < 2
    for k in range(len(out_dims)):  # small-loop(the model's declared outputs): shape metadata
        ranks.append(len(out_dims[k]))
        low = low or len(out_dims[k]) < 2
    if not low:
        ranks.clear()
    return ranks^


def imported_declared_shape(held: ShapeN, ranks: List[Int], at: Int) raises -> ShapeN:
    """The declared shape of the value `at` of `ranks` (`imported_ranks`: input k, or the inputs' count plus output k)
    whose tensor has the shape `held`. Once per tensor described or answered."""
    if at >= len(ranks) or ranks[at] >= 2 or held.ndim != 2 or held.d[0] != 1:
        return held
    if ranks[at] == 1:
        var dims: List[Int] = [held.d[1]]
        return ShapeN.of(dims)
    if held.d[1] == 1:
        return ShapeN.scalar()
    return held


def imported_input_shape(k: Int, given: ShapeN, captured: ShapeN, ranks: List[Int], dynamic: Bool,
                         variable_rank: Bool) raises -> ShapeN:
    """The tensor shape of input `k`, given with the shape `given`: (1, n) for the [n] array of an input declared with
    one axis (its descriptor already reads one row of n), `given` for every other input. An input declared with one
    axis and given with another count of axes, or (not `dynamic`) of another length, is refused by its declared shape.
    Once per input of a call: one length compare when `ranks` is empty."""
    if k >= len(ranks) or ranks[k] != 1:
        return given
    if given.ndim == 1 and (dynamic or given.d[0] == captured.d[1]):
        return ShapeN.matrix(1, given.d[0])
    if given.ndim != 1 and variable_rank:
        return given
    raise Error("ValueError: input " + String(k) + " must keep its captured " + ("rank" if dynamic else "shape") + " "
                + shape_text(imported_declared_shape(captured, ranks, k)) + "; got " + shape_text(given))


def array_input_layout(kind: Int, address: Int, itemsize: Int, dims_in: List[Int], steps: List[Int], what: String,
                       mut out_src: CastIn, mut out_shape: ShapeN) raises -> Bool:
    """`_array_input_buffer`'s typed half: the session shape and byte strides
    of one buffer read. False leaves the outputs untouched: the caller takes
    the attribute path."""
    var nd = len(dims_in)
    if kind < 0 or nd > 8:
        return False
    var count = 1
    for k in range(nd):  # driver-loop: over rank metadata (at most eight axes); small-loop(nd: input tensor rank): shape metadata, not array elements
        count *= dims_in[k]
    if count == 0:
        return False
    var dims = List[Int]()
    if nd == 0:
        dims.append(1)
        dims.append(1)
    elif nd == 1:
        dims.append(dims_in[0])
        dims.append(1)
    else:
        for k in range(nd):  # driver-loop: over rank metadata (at most eight axes); small-loop(nd: input tensor rank): shape metadata, not array elements
            dims.append(dims_in[k])
    var sh = ShapeN.of(dims)
    var s0 = sh.cols() * itemsize
    var s1 = itemsize
    if nd == 1:
        s0 = steps[0]
    elif nd == 2:
        s0 = steps[0]
        s1 = steps[1]
    elif nd > 2:
        # C-contiguous (NumPy's flag rule: axes of length 1 are skipped)
        var want = itemsize
        for r in range(nd):  # driver-loop: over rank metadata (at most eight axes); small-loop(nd: input tensor rank): stride metadata, not array elements
            var k = nd - 1 - r
            if dims_in[k] != 1 and steps[k] != want:
                return False
            want *= dims_in[k]
    var src = CastIn(address, kind, itemsize, sh.rows(), sh.cols(), s0, s1)
    src.check(what)
    out_src = src
    out_shape = sh
    return True


def program_sequence_input(var dims: List[Int], var values: List[Float64], var ids: List[Int64],
                           integer: Bool) raises -> ProgramInput:
    """`program_input`'s converted sequence as its typed input (the values
    move in; the descriptor addresses them)."""
    if len(dims) == 0:
        dims.append(1)
    if len(dims) == 1:
        dims.append(1)
    var shape = ShapeN.of(dims)
    if integer:
        var id_src = CastIn(Int(ids.unsafe_ptr()), CAST_KIND_SIGNED, 8,
                            shape.rows(), shape.cols(), shape.cols() * 8, 8)
        return ProgramInput(id_src, shape, values^, ids^)
    var src = CastIn(Int(values.unsafe_ptr()), CAST_KIND_FLOAT, 8,
                     shape.rows(), shape.cols(), shape.cols() * 8, 8)
    return ProgramInput(src, shape, values^, ids^)


def program_fit_loss_kind(name: String) raises -> Int:
    """The fit's loss code for its public name."""
    var kind = -1
    if name == "output":
        kind = 0
    elif name == "mse":
        kind = 1
    elif name == "mae":
        kind = 2
    elif name == "huber":
        kind = 3
    elif name == "bce_with_logits":
        kind = 4
    elif name == "cross_entropy":
        kind = 5
    if kind < 0:
        raise Error("ValueError: unknown loss " + name)
    return kind
