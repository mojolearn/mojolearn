# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""EVERY ROW OF WHAT Program.validate STATES OF A SESSION'S OPERATIONS, HELD AGAINST THE OPERATION RUN (audit w1213a;
autograd/op_facts.mojo). A sample is one call of one operation on a handful of numbers, one line of `_rows`. For each, on
this column's own session:

  its name     the report's name of it is a name, not "op_<code>" (autograd/program_walk.mojo)
  its result   holds int32 words exactly where `op_answers_ids` says so
  read-backs   (a GPU) the executor counts a download during the call exactly where `op_reads_back` says so
  gradients    each floating-point operand in turn requires a gradient, and what happens is what `op_gradient` says:
                 GRAD_BARRED   the call raises
                 GRAD_STOPS    it runs, and its value requires no gradient
                 GRAD_REFUSED  it runs, and the backward raises
                 GRAD_ZERO     the backward leaves zeros
                 GRAD_FLOWS    the backward leaves a gradient that is not zeros. The loss is the sum of the value times fixed
                               unequal numbers, so that no symmetry of a softmax or a norm makes one vanish

test_every_row_has_a_sample goes through every code a program may hold: one that op_facts.mojo answers for and that has no
sample here FAILS, so a new row is held from the day it is written. The operations of an inference session alone have
their own test, and so has the refusal of the GPU's own operations on a CPU library, by the run and by validate.

Light: a few numbers an operand, one forward and one backward each; the samples run across the host's cores on the CPU
column, one after another on a GPU (the cases share the one device context)."""
from std.testing import TestSuite
from autograd.block_step_ops import (
    BLOCK_PART_STATE, BLOCK_PART_WEIGHTS, BLOCK_PART_WORDS, block_int_words, block_state_sizes, block_weight_sizes,
)
from autograd.nn_ckpt import ckpt_encode
from autograd.nn_scan import scan_encode
from autograd.op_facts import (
    GRAD_BARRED, GRAD_FLOWS, GRAD_REFUSED, GRAD_STOPS, GRAD_UNKNOWN, GRAD_ZERO, op_answers_ids, op_gradient, op_reads_back,
)
from autograd.op_refusals import op_gpu_only, op_inference_only
from autograd.ops_api import OpsSession
from autograd.ops_frontend_impl import clip_high_unbounded
from autograd.program import OpsProgram, PROGRAM_IN_FLOAT, PROGRAM_PARAM_STATE_WORDS, PROGRAM_PARAM_WEIGHT
from autograd.program_validate import program_validate_json
from autograd.program_walk import walk_op_name
from autograd.rankn import ShapeN
from autograd.rule_text import rule_cut
from core.cast_in import CastIn, CAST_KIND_SIGNED
from core.hostptr import f32_ptr
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_NONE
from sequence.exec import HostExec
from sequence.exec_device import DeviceExec
from sequence.exec_trait import Exec
from sequence.ops import CELL_LSTM, FP
from x_fft.fft_rule import fft_adjoint_pass
from checks.native_tests.ops_higher_common import op1, op2, tensor, total
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, check_cases, check_cases_serial, require


#: the codes a program may hold are below this (autograd/program.mojo PROGRAM_MAX_CODE, 314, and 320 to 324:
#: autograd/op_declared.mojo `op_is_elementary`); 310, 311: a public function
comptime _CODES = 325

comptime _MUL = 4
comptime _ADD = 2
comptime _TANH = 8
comptime _COPY = 31
comptime _MESH = 302

#: an operand's kind: numbers, of which a gradient is asked; int32 words; a state the session makes, which takes none
comptime _FLOATS = 0
comptime _IDS = 1
comptime _STATE = 2


def _rows() -> List[String]:
    """THE SAMPLES, "<operation>|<its integers>|<its floats>|<its operands>". An operand is its shape: "2x3" holds positive
    unequal numbers, "2x1=0,2" the numbers given, "2#2,0" the int32 words given, and "@" is a state the session makes."""
    var rows: List[String] = [
        # the session's own tensor operations
        "1|||2x3 3x2",
        "2|||2x3 2x3",
        "3|||2x3 2x3",
        "4|||2x3 2x3",
        "5|||2x3 2x3",
        "6|||2x3",
        "7|||2x3",
        "8|||2x3",
        "9|||2x3",
        "10|||2x3",
        "11|||2x3",
        "12||2|2x3",
        "13|||2x3",
        "14|3,2||2x3",
        "15|-1||2x3",
        "16|-1||2x3",
        "17|||2x3",
        "18|||2x3",
        "19|0||2x3 3x2 1x2",
        "20||0.00001|2x3 1x3 1x3",
        "21|7,0,0|0.25|4x4",
        "23|4,7,0,0||",
        "24|0||2x3 2x3",
        "25|0||2x3 2x3",
        "26|0|0.5|2x3 2x3",
        "27|0||2x3 2x3",
        # cross_entropy: the fused form with a weight a class; the general form, ignore_index being a class
        "28|0,0,0,1||2x3 2x1=0,2 1x3",
        "28|0,1,1,0||2x3 2x1=0,2",
        "29|||2x3",
        "30|2,3|1.5|",
        "30|2,3|3,0|",
        "31|||2x3",
        "32|-1||3x2 2#2,0",
        "33|0,3,2||2x3",
        "34|0,1,0||2x3",
        "35|-1||2x3",
        "36|-1||2x3",
        "37|-1||2x3",
        "38|||2x2x3 2x3x2",
        "39|0||2x3 2x3",
        "39|0||2#1,2 2#3,4",
        "40|0,0,0,1,1||2x3",
        "41|0||3x2 2#2,0",
        "42|1||2x3",
        "43|1||2x3",
        "44|1,0||1x1x3x3 1x1x2x2 1",
        "45|2,1||1x1x3x3",
        "46|2,1||1x1x3x3",
        "48|||2x3",
        "49|0||2x3",
        "49|1||2x3",
        "50|||2x3",
        "51|||2x3",
        "52||0.1|2x3",
        "53||1|2x3",
        "54||0.2,0.5|2x3",
        "55|||2x3",
        "56||0,10|2x3",
        "57|||2x3",
        "58|||2x3",
        "59|||2x3",
        "60|||2x3",
        "61|||2x3",
        "62|||2x3",
        "63|||2x3",
        "64|||2x3",
        "65||2|2x3",
        "65|||2x3 2x3",
        "66|||2x3 2x3",
        "67|||2x3 2x3",
        "68|||2x3=1,0,1,0,1,0 2x3 2x3",
        "69|1||2x3 2x3",
        "70|0||2x3",
        "70|1||2x3 2x3",
        "71|2,3||1x3",
        "72|1,0,0||2x3",
        "72|1,0,1||2x3",
        "73|0,1,0,1|0.5|2x3",
        "74|0,-1||2x3",
        "75|1,0,0||2x3",
        "76|0||3x2 2#2,0",
        # the transformer's pieces; the block steps (the second operand is the packed weights: `_block`; 82's floats and 94's
        # cell are written by `_named_words`)
        "77||0.00001|2x3 3",
        "78|4,1|10000|1x2x4",
        "79|||2x3 2x3",
        "80|||2x3",
        "81|1,8||1x2x8 1 @",
        "82|1,32||1x2x32 1 @ @",
        "83|1,32||1x2x32 1 @ @",
        "84|1,8,2,2,4,16,8,0||1x2x8 1 @ @",
        # the tuned blocks and the recurrent layer, plain and with every option
        "87|||2x3 4x3 2x1=1,3",
        "88|||2x3 4x3 1x4 2x4 1x2",
        "90|0,1,2||1x1x4x4 2x1x2x2 1x2",
        "91|||2x3 2x3 1x2",
        "93|-1||4x2 3#2,0,2",
        "94|0,2,1||2x3 8x3 8x2 1x8 1x8",
        "94|0,2,1,0,1,1,1,0||2x3 8x3 8x2 1x8 1x8 1x2 1x2 1=2",
        "95|24,0|1|2x3 2x3 2x3",
        "95|28,0|1|2x3 2x1=0,2 2x1",
        # scatter, segments, scatter_nd by each reduction
        "113|0||3x2 2x2#0,1,2,0 2x2",
        "114|2||3x2 3#0,1,0",
        "115|2||3x2 3#0,1,0",
        "116|2||3x2 3#0,1,0",
        "117|0||3x2 2x1=0,2 2x2",
        "117|1||3x2 2x1=0,2 2x2",
        "117|2||3x2 2x1=0,2 2x2",
        "117|3||3x2 2x1=0,2 2x2",
        "117|4||3x2 2x1=0,2 2x2",
        # the operations that hold a program: their words are `_nested_words`'
        "118|||3x2x1 2x1 2=3,2",
        "119|||2x3 2x3",
        "120|||3x2x1 2x1 2=3,2",
        "126|||2x1",
        # attention: no mask, a float one, a boolean one
        "122|0,0,0|1|1x2x2 1x2x2 1x2x2",
        "122|0,0,2|1|1x2x2 1x2x2 1x2x2 2x2",
        "122|0,0,1|1|1x2x2 1x2x2 1x2x2 2x2#1,1,0,1",
        # Sequential's layers
        "130|1,0,1,1||1x1x4 1x1x2 1",
        "131|1,1,0,0,1,1,1||1x1x4x4 1x1x2x2 1",
        "132|1,1,1,0,0,0,1,1,1,1||1x1x3x3x3 1x1x2x2x2 1",
        "133|1,0,0,1,1||1x1x3 1x1x2 1",
        "134|1,1,0,0,0,0,1,1,1||1x1x3x3 1x1x2x2 1",
        "135|1,1,1,0,0,0,0,0,0,1,1,1,1||1x1x2x2x2 1x1x2x2x2 1",
        "140|2,2,0,1,0||1x1x4",
        "141|2,2,0,0,1||1x1x4",
        "142|2,2,2,2,0,0,1,1,0||1x1x4x4",
        "143|2,2,2,2,0,0,0,1,0||1x1x4x4",
        "144|2,2,2,2,2,2,0,0,0,1,1,1,0||1x1x2x2x2",
        "145|2,2,2,2,2,2,0,0,0,0,1,0||1x1x2x2x2",
        "146|1,1,1||1x1x2x2x2",
        "147|1,2,0||1x1x4",
        "148|1,2,0||1x1x4",
        "149|140,2,2,0,1,0||1x1x4",
        "150|0,0,0,-1,4,0,0|0,0|1x1x2",
        "151|2||1x4x1x1",
        "152|2||1x1x2x2",
        "153|2,0,0,1,0,0,1||1x1x3",
        "154|0,0,4,4,4|0.5,0.5,0.5|1x1x2x2x2",
        "155|0,0,0,-1,4,0,0,0|0,0,0|1x1x2",
        "160|1,0,0|0.1,0.00001|3x2",
        "160|0,1,1|0.1,0.00001|3x2 2 2 2 2",
        "161|1,1|0.00001|1x2x3 2 2",
        "162|1,0,1|0.1,0.00001|1x2x3 2 2",
        "162|0,1,0|0.1,0.00001|1x2x3 2 2",
        "163|||2x3=-1.1,0.5,-0.3,0.7,-0.2,0.4 1",
        "164|||2x3",
        # multi-head attention: of itself, with biases, key_lengths, a float mask and a value of its own; of a memory
        "165|1,1,1,0,1,0,0,0,0,1,1|0|1x2x2 1x2x2 6x2 2x2 6 2 1=2 2x2 1x2x2",
        "165|1,0,0,0,0,0,0,0,0,0|0|1x2x2 1x3x3 2x2 4x3 2x2",
        "166|0,0,0,0|0|1x3x2",
        "167|0|1|2x3 2x3",
        "168|0,-100,1||2x3 2#0,2 3",
        "169|0,0||2x3 2x3",
        "170|0,1,1|1|2x3 2x3 2x3 3",
        "170|0,0,1|1|2x3 2x3 3",
        "171|0,0,0||3x1x3 1x1=1 1=3 1=1",
        "172|||1x2x1 1x2x1 1x4 1x2x4 1x2x4 1",
        "173|||1x2x320 1x2x1 1 1",
        "174|1||1x2x1 1x2x1 1x2x1 1x2x1 1x2x1 1x2x1 1",
        "175|0,0,0,1,1|0.1|2x3 2x1=0,2 3 2",
        "180|3||2=1,2",
        "181|2,1,1||2x3",
        "182|1||2x3 2x2#0,2,1,0",
        "183|1,0||2x3",
        "184|0||2x3 2x3",
        "185|0||2x3 2x3 2",
        "186|0,1,1|0.1|2x3 2x3 2 3",
        "187|-1,0||2x2#0,1,1,0",
        "187|-1,0||3#0,1,1 2#0,1",
        "189|0||2x3",
        "190|0,1,1,1,1||2x1x2 12x2 12x2 12 12 2x3 1x2 1x3 1=2",
        "191|0,0||7x1 2x1x2 2x3",
        # the special functions, the count likelihoods, the draws, suppression
        "240|||2x3",
        "241|||2x3",
        "242|7,0,0||2x3",
        "243||0.00000001|2x3 2x3 2x3",
        "244||0.00000001|2x3 2x3 2x3 2x3",
        "245|||2x3 2x3",
        "246|7,0,0||2x3 2x3",
        "247|7,0,0||2x3",
        "248|7,0,0||2x3=0.2,0.3,0.4,0.5,0.6,0.7",
        "250|1,0,0,0|0.5,0|1x2x4=0,0,1,1,2,2,3,3 1x1x2",
        "250|1,0,0,1|0.5,0|1x2x4=0,0,1,1,2,2,3,3 1x1x2",
        "251|||2x3#0,0,1,-1,-1,-1",
        # the Fourier operations; the adjoints of a pass of length 4 over axis 1 (their floats are `_named_words`')
        "260|0,1,1,0||1x4x2",
        "261|0,1,1,0||1x4x2",
        "262|0,1,1,0||1x4",
        "263|0,1,1,0||1x3x2",
        "264|1|0,1|1x2x2x2 2x1x2x2 2x1x2 2x1x2x2 2x1x2",
        "265|0,1,4,1,4||1x4x2",
        "266|0,1,4,1,4||1x4x2",
        "267|0,1,4,1,4||1x3x2",
        "268|0,1,4,1,3||1x4",
        # message passing; of the second, three atoms in a row, four directed bonds, two steps, a head of one layer and a
        # batch norm in evaluation (its last two operands the running statistics); the third's perceptrons are `_mesh`'s
        "300|0,1,1,0||3x2 2#0,1 2#1,2 2x2x1 2x1 1x1",
        "301|2,0,0,0,0,1,0,0,1,1,0,0,0,0,0,0,0,1|0,1,0,0.1,0.00001|3x2 4x1 4#0,1,1,2 4#1,0,2,1 4#1,0,3,2 3#0,0,0 3x2 2x2 4x2 1x2 2x1 1x1 2 2 2 2",
        "302|2,1|0.00001|2x1 2x1 2x1 2#0,1 2#1,0 2x1 2#0,1 2#1,0 2x1 2#0,1 2#1,0",
        # the five functions of a program the library wrote (audit w1474a): log1p, expm1, arctan, arcsin, tan
        "320|||2x3",
        "321|||2x3",
        "322|||2x3",
        "323|||2x3=-0.7,0.5,-0.3,0.6,0.2,0.4",
        "324|||2x3",
    ]
    return rows^


struct OpSample(Copyable, Movable):
    """One line of `_rows`, read: the operation's code and words, and by operand its shape, its kind and its values."""
    var code: Int
    var ints: List[Int]
    var fs: List[Float32]
    var dims: List[List[Int]]
    var kinds: List[Int]
    var floats: List[List[Float32]]
    var ids: List[List[Int]]

    def __init__(out self, row: String) raises:
        var parts = rule_cut(row, ord("|"))
        self.code = Int(parts[0])
        self.ints = _integers(parts[1], ord(","))
        self.fs = _numbers(parts[2])
        self.dims = List[List[Int]]()
        self.kinds = List[Int]()
        self.floats = List[List[Float32]]()
        self.ids = List[List[Int]]()
        if parts[3].byte_length() > 0:
            var operands = rule_cut(parts[3], ord(" "))
            for k in range(len(operands)):  # small-loop(a sample's operands)
                self._operand(operands[k])
        self._named_words()
        if self.code == _MESH:
            self._mesh()

    def _put(mut self, var dims: List[Int], kind: Int, var floats: List[Float32], var ids: List[Int]):
        self.dims.append(dims^)
        self.kinds.append(kind)
        self.floats.append(floats^)
        self.ids.append(ids^)

    def _operand(mut self, text: String) raises:
        if text == "@":
            self._put(List[Int](), _STATE, List[Float32](), List[Int]())
            return
        var given = rule_cut(text, ord("="))
        if len(given) == 2:
            self._put(_integers(given[0], ord("x")), _FLOATS, _numbers(given[1]), List[Int]())
            return
        var words = rule_cut(text, ord("#"))
        if len(words) == 2:
            self._put(_integers(words[0], ord("x")), _IDS, List[Float32](), _integers(words[1], ord(",")))
            return
        self._pattern(_integers(text, ord("x")))

    def _pattern(mut self, var dims: List[Int]):
        """An operand of positive numbers, no two neighbours equal and none whole."""
        var count = 1
        for d in dims:
            count *= d
        var at = len(self.dims)
        var v = List[Float32](length=count, fill=Float32(0))
        for i in range(count):  # small-loop(a sample's numbers)
            v[i] = Float32(0.35) + Float32(0.11) * Float32((i * 7 + at * 5) % 11)
        self._put(dims^, _FLOATS, v^, List[Int]())

    def _named_words(mut self):
        """The words a row cannot say as text: the recurrent layer's cell, Mamba-2's open clamp, a Fourier pass's rule."""
        if self.code == 94:
            self.ints[0] = CELL_LSTM
        elif self.code == 82:
            self.fs.append(Float32(0.0))
            self.fs.append(clip_high_unbounded())
        elif self.code >= 265 and self.code <= 268:
            self.fs = fft_adjoint_pass(self.code - 265)

    def _mesh(mut self):
        """The mesh block's weights, thirteen perceptrons of one processor step: (in, 2), (1, 2), (2, 3), (1, 3) and its norm's
        two rows each; the last ends in one number and has no norm."""
        var inputs: List[Int] = [1, 1, 1, 1, 1, 9, 6, 3, 9, 6, 9, 6, 3]
        for m in range(len(inputs)):  # small-loop(the block's perceptrons)
            var last = m == len(inputs) - 1
            var ends = 1 if last else 3
            self._pattern(_two(inputs[m], 2))
            self._pattern(_two(1, 2))
            self._pattern(_two(2, ends))
            self._pattern(_two(1, ends))
            if not last:
                self._pattern(_two(1, 3))
                self._pattern(_two(1, 3))


def _two(a: Int, b: Int) -> List[Int]:
    var dims: List[Int] = [a, b]
    return dims^


def _integers(text: String, separator: Int) raises -> List[Int]:
    var out = List[Int]()
    if text.byte_length() == 0:
        return out^
    var parts = rule_cut(text, separator)
    for k in range(len(parts)):  # small-loop(a sample's words)
        out.append(Int(parts[k]))
    return out^


def _numbers(text: String) raises -> List[Float32]:
    var out = List[Float32]()
    if text.byte_length() == 0:
        return out^
    var parts = rule_cut(text, ord(","))
    for k in range(len(parts)):  # small-loop(a sample's numbers)
        out.append(Float32(Float64(parts[k])))
    return out^


def described(one: OpSample) -> OpsProgram:
    """The sample's operation as a node of a program whose inputs are its operands."""
    var p = OpsProgram()
    p.n_in = len(one.dims)
    p.code.append(one.code)
    for k in range(len(one.dims)):  # small-loop(a sample's operands)
        p.args.append(k)
    p.ints = one.ints.copy()
    p.fs = one.fs.copy()
    p.end_node()
    return p^


def _nested_words[E: Exec & Movable & Deinitable](mut s: OpsSession[E], mut one: OpSample) raises:
    """The words of an operation that holds a program, captured in inference session `s`."""
    if one.code == 118 or one.code == 120:
        # the step (h, x) -> (tanh(h + x), the same), with lengths; every second step a checkpoint for 120
        var zeros = List[Float32](length=2, fill=Float32(0))
        var h = tensor(s, zeros, [2, 1])
        var x = tensor(s, zeros, [2, 1])
        var y = op1(s, _TANH, op2(s, _ADD, h, x))
        var pid = s.capture([h, x], [y, y])
        var cell = s.program(pid)
        var words = scan_encode(cell, False, True, 0, 2 if one.code == 120 else 0)
        one.ints = words[0].copy()
        one.fs = words[1].copy()
    elif one.code == 119:
        var zeros = List[Float32](length=6, fill=Float32(0))
        var a = tensor(s, zeros, [2, 3])
        var b = tensor(s, zeros, [2, 3])
        var y = op1(s, _TANH, op2(s, _MUL, a, b))
        var pid = s.capture([a, b], [y])
        var segment = s.program(pid)
        var words = ckpt_encode(segment, True, 0)
        one.ints = words[0].copy()
        one.fs = words[1].copy()
    elif one.code == 126:
        # the identity, with the backward g y
        var zeros = List[Float32](length=2, fill=Float32(0))
        var a = tensor(s, zeros, [2, 1])
        var same = op1(s, _COPY, a)
        var fid = s.capture([a], [same])
        var y = tensor(s, zeros, [2, 1])
        var g = tensor(s, zeros, [2, 1])
        var gy = op2(s, _MUL, g, y)
        var bid = s.capture([y, g], [gy])
        var rule = s.cbw_define(s.program(fid), s.program(bid), [0], 1)
        one.ints = s.cbw.ops[rule - 1].words.copy()
        one.fs = s.cbw.ops[rule - 1].floats.copy()


def _words[E: Exec & Movable & Deinitable](mut s: OpsSession[E], values: List[Int], dims: List[Int]) raises -> Int:
    """An ids tensor."""
    var words = List[Int32](length=len(values), fill=0)
    for i in range(len(values)):  # small-loop(a sample's words)
        words[i] = Int32(values[i])
    var cols = dims[len(dims) - 1]
    var src = CastIn(Int(words.unsafe_ptr()), CAST_KIND_SIGNED, 4, len(words) // cols, cols, cols * 4, 4)
    var h = s.upload_ids(src, ShapeN.of(dims))
    _ = len(words)  # read through its address during the upload
    return h


def _block[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], one: OpSample, wanted: Int, mut hs: List[Int],
) raises:
    """A block step's operands: x, the packed weights (its norms' 1, the others small and unequal), a fresh state."""
    hs.append(tensor(s, one.floats[0], one.dims[0], wanted == 0))
    var sizes = block_weight_sizes(one.code, one.ints)
    var count = 0
    for k in range(len(sizes)):  # small-loop(a block's pieces)
        count += sizes[k]
    var flat = List[Float32](length=count + 1, fill=Float32(0))
    var srcs = List[CastIn]()
    var at = 0
    for k in range(len(sizes)):  # small-loop(a block's pieces)
        var norm = k == 0 or (one.code == 84 and k == 1)
        for i in range(sizes[k]):  # small-loop(a piece's numbers)
            flat[at + i] = Float32(1) if norm else Float32((i * 7 + k * 5 + 3) % 11 - 5) * Float32(0.03)
        if sizes[k] > 0:
            srcs.append(CastIn.f32_c(Int(flat.unsafe_ptr()) + 4 * at, sizes[k], 1))
        else:
            srcs.append(CastIn.f32_c(0, 0, 1))
        at += sizes[k]
    hs.append(s.upload_block_grad(one.code, one.ints, BLOCK_PART_WEIGHTS, srcs, List[Int](), wanted == 1))
    _ = len(flat)  # read through its address during the upload
    var states = block_state_sizes(one.code, one.ints)
    var most = 1
    for k in range(len(states)):  # small-loop(a block's state pieces)
        most = max(most, states[k])
    var zero = List[Float32](length=most, fill=Float32(0))
    var from_zero = List[CastIn]()
    for k in range(len(states)):  # small-loop(a block's state pieces)
        from_zero.append(CastIn.f32_c(Int(zero.unsafe_ptr()), states[k], 1))
    hs.append(s.upload_block(one.code, one.ints, BLOCK_PART_STATE, from_zero, List[Int]()))
    _ = len(zero)  # read through its address during the upload
    var n = block_int_words(one.code)
    if n > 0:
        hs.append(s.upload_block(one.code, one.ints, BLOCK_PART_WORDS, List[CastIn](), List[Int](length=n, fill=0)))
    _ = len(flat)  # (named past every list that holds their addresses)
    _ = len(zero)


def _operands[E: Exec & Movable & Deinitable](mut s: OpsSession[E], one: OpSample, wanted: Int) raises -> List[Int]:
    """The sample's operands as tensors of `s`, operand `wanted` requiring a gradient (-1: none)."""
    var hs = List[Int]()
    if one.code >= 81 and one.code <= 84:
        _block(s, one, wanted, hs)
        return hs^
    for k in range(len(one.dims)):  # small-loop(a sample's operands)
        if one.kinds[k] == _IDS:
            hs.append(_words(s, one.ids[k], one.dims[k]))
        else:
            hs.append(tensor(s, one.floats[k], one.dims[k], k == wanted))
    return hs^


def _name_of(said: Int) -> String:
    if said == GRAD_FLOWS:
        return String("a gradient")
    if said == GRAD_STOPS:
        return String("a constant")
    if said == GRAD_ZERO:
        return String("zeros")
    if said == GRAD_REFUSED:
        return String("a refused backward")
    return String("a refused call") if said == GRAD_BARRED else String("unknown")


def _happens[E: Exec & Movable & Deinitable](mut s: OpsSession[E], one: OpSample, k: Int, mut text: String) raises -> Int:
    """What the operation and its backward do when operand `k` requires a gradient, in recording session `s` (GRAD_*);
    `text`: the refusal, where there is one."""
    s.reset()
    var hs = _operands(s, one, k)
    var h = 0
    try:
        h = s.op(one.code, hs, one.ints, one.fs)
    except error:
        text = String(error)
        return GRAD_BARRED
    if not s.tape.requires_grad(s.tensor(h)):
        return GRAD_STOPS
    if s.is_integer(h):
        return GRAD_ZERO  # (integers: nothing goes back through them)
    var dims = s.shape_nd(h).dims()
    var count = 1
    for d in dims:
        count *= d
    var weights = List[Float32](length=count, fill=Float32(0))
    for i in range(count):  # small-loop(the value's numbers)
        weights[i] = Float32(0.2) + Float32(0.17) * Float32((i * 5 + 3) % 13)
    var fixed = tensor(s, weights, dims)
    var loss = total(s, op2(s, _MUL, h, fixed))
    try:
        s.backward(loss, False)
    except error:
        text = String(error)
        return GRAD_REFUSED
    var size = s.shape_nd(hs[k]).count()
    var g = List[Float32](length=size, fill=Float32(0))
    s.gradient_into(hs[k], f32_ptr(Int(g.unsafe_ptr())))
    for i in range(size):  # small-loop(the operand's numbers)
        if g[i] != Float32(0):
            return GRAD_FLOWS
    return GRAD_ZERO


def run_sample[E: Exec & Movable & Deinitable](
    mut plain: OpsSession[E], mut recording: OpsSession[E], row: String,
) raises:
    """The sample of `row` on an inference session and a recording one."""
    var one = OpSample(row)
    _nested_words(plain, one)
    var p = described(one)
    var name = walk_op_name(one.code) + " (" + row + ")"
    require(not walk_op_name(one.code).startswith("op_"), name + ": a report has no name for it")
    var hs = _operands(plain, one, -1)
    var ids = List[Bool]()
    for k in range(len(one.kinds)):  # small-loop(a sample's operands)
        ids.append(one.kinds[k] == _IDS)
    plain.ex.execution_profile_begin()
    var h = plain.op(one.code, hs, one.ints, one.fs)
    var did = plain.ex.execution_profile_end()
    require(plain.is_integer(h) == op_answers_ids(p, 0, ids), name + ": the kind of its result is not what is stated")
    comptime if E.IS_DEVICE:
        require((did.download_calls > 0) == (op_reads_back(p, 0).byte_length() > 0),
                name + ": " + String(did.download_calls) + " downloads, stated: '" + op_reads_back(p, 0) + "'")
    for k in range(len(one.kinds)):  # small-loop(a sample's operands)
        if one.kinds[k] != _FLOATS:
            continue
        var said = op_gradient(p, 0, k)
        var text = String("")
        var happened = _happens(recording, one, k, text)
        require(said == happened, name + ", operand " + String(k) + ": stated " + _name_of(said) + ", it does "
                + _name_of(happened) + ". " + text)
        if happened == GRAD_BARRED or happened == GRAD_REFUSED:
            require("gradient" in text or "derivative" in text,
                    name + ", operand " + String(k) + ": it is refused for another reason: " + text)


def test_rows_hold() raises:
    var n = len(_rows())
    comptime if CPU_COLUMN_BUILD:
        def host_case(which: Int) raises:
            var rows = _rows()
            var plain = OpsSession[HostExec](HostExec(), False)
            var recording = OpsSession[HostExec](HostExec(), True)
            try:
                run_sample(plain, recording, rows[which])
            except error:
                recording.close()
                plain.close()
                raise error
            recording.close()
            plain.close()
        check_cases("op_facts", n, host_case)
    else:
        def device_case(which: Int) raises:
            var rows = _rows()
            var plain = OpsSession[DeviceExec](DeviceExec(), False)
            var recording = OpsSession[DeviceExec](DeviceExec(), True)
            try:
                run_sample(plain, recording, rows[which])
            except error:
                recording.close()
                plain.close()
                raise error
            recording.close()
            plain.close()
        check_cases_serial("op_facts", n, device_case)


def test_every_row_has_a_sample() raises:
    var held = List[Bool](length=_CODES, fill=False)
    var rows = _rows()
    for i in range(len(rows)):  # small-loop(the samples)
        held[OpSample(rows[i]).code] = True
    var missing = String("")
    for code in range(_CODES):  # small-loop(the codes a program may hold)
        var p = OpsProgram()
        p.n_in = 1
        p.code.append(code)
        p.args.append(0)
        p.end_node()
        if op_gradient(p, 0, 0) != GRAD_UNKNOWN and not op_inference_only(code) and not held[code]:
            missing += " " + String(code)
    require(missing.byte_length() == 0, "op_facts.mojo states a row of these operations and no sample here runs them:" + missing)


def _generation[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], code: Int, mut ints: List[Int], mut fs: List[Float32],
) raises -> List[Int]:
    """Operands and words the operations of a generation are admitted with, up to the test this check reads."""
    var scores: List[Float32] = [0.5, 1.5, 0.25]
    var hs = List[Int]()
    ints.append(1)
    if code == 86:
        hs.append(_words(s, [1], [1, 1]))
    else:
        hs.append(tensor(s, scores, [1, 3]))
        ints.append(3)
    if code == 89:
        hs.append(tensor(s, scores, [1, 3]))
        return hs^
    if code != 86:  # (the pick's five more words, all 0: the largest score)
        for _ in range(5):  # small-loop(five words)
            ints.append(0)
    if code == 85:
        fs.append(Float32(1))
        fs.append(Float32(1))
    # the rows of one sequence (autograd/ops_block_frontend.mojo `session_lm_rows`): active, alive, no end token
    var rows = _words(s, [0, 0, -1, 1, -1, 0, 0], [1, 7])
    s.declare_state(rows)
    hs.append(rows)
    if code == 281:
        var cache = tensor(s, scores, [1, 3])
        s.declare_state(cache)
        hs.append(cache)
    return hs^


def _generation_refusal[E: Exec & Movable & Deinitable](mut s: OpsSession[E], code: Int) raises -> String:
    """What session `s` refuses operation `code` of a generation with; "" where it runs."""
    var ints = List[Int]()
    var fs = List[Float32]()
    var hs = _generation(s, code, ints, fs)
    try:
        _ = s.op(code, hs, ints, fs)
    except error:
        return String(error)
    return String("")


def _session_refuses[E: Exec & Movable & Deinitable](mut s: OpsSession[E]) raises:
    """Recording session `s` refuses every operation the table says it does, in the table's words."""
    for code in range(_CODES):  # small-loop(the codes a program may hold)
        if not op_inference_only(code):
            continue
        var said = _generation_refusal(s, code)
        require("runs in an inference session" in said,
                walk_op_name(code) + ": a recording session does not refuse it: '" + said + "'")


def test_inference_operations_are_refused() raises:
    comptime if CPU_COLUMN_BUILD:
        var s = OpsSession[HostExec](HostExec(), True)
        try:
            _session_refuses(s)
        finally:
            s.close()
    else:
        var s = OpsSession[DeviceExec](DeviceExec(), True)
        try:
            _session_refuses(s)
        finally:
            s.close()


def _program_of[E: Exec & Movable & Deinitable](mut s: OpsSession[E], code: Int) raises -> Int:
    """A program of the one operation `code`, as a file made on a GPU holds it: its scores the input, its other operands
    parameters."""
    var ints = List[Int]()
    var fs = List[Float32]()
    var hs = _generation(s, code, ints, fs)
    var p = OpsProgram()
    p.n_in = 1
    p.in_shapes.append(ShapeN.matrix(1, 3))
    p.in_kinds.append(PROGRAM_IN_FLOAT)
    p.code.append(code)
    p.args.append(0)
    for k in range(1, len(hs)):  # small-loop(the other operands)
        p.params.append(hs[k])
        p.param_shapes.append(s.shape_nd(hs[k]))
        p.param_kinds.append(PROGRAM_PARAM_STATE_WORDS if s.is_state(hs[k]) else PROGRAM_PARAM_WEIGHT)
        p.args.append(-k)
    p.ints = ints.copy()
    p.fs = fs.copy()
    p.end_node()
    p.outs.append(1)
    p.out_shapes.append(ShapeN.matrix(1, 1))
    return s.add_program(p^)


def test_a_cpu_library_refuses_the_gpus_own() raises:
    """validate calls a program with such an operation not valid on the CPU, for the reason its run is refused with there."""
    comptime if CPU_COLUMN_BUILD:
        var s = OpsSession[HostExec](HostExec(), False)
        try:
            for code in range(_CODES):  # small-loop(the codes a program may hold)
                if not op_inference_only(code):
                    continue
                var name = walk_op_name(code)
                var eager = _generation_refusal(s, code)
                require(("GPU session" in eager) == op_gpu_only(code),
                        name + ": the CPU library and the table disagree on where it runs: '" + eager + "'")
                if not op_gpu_only(code):
                    continue
                var pid = _program_of(s, code)
                var report = program_validate_json(s, pid, List[String](), String("None"), String("None"), False,
                                                   SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))
                require("\"valid\": false" in report and "\"error\": \"NO_DEVICE_FORM\"" in report,
                        name + ": validate calls it valid on the CPU")
                require(name + " runs in a GPU session" in report, name + ": the report does not say that it runs in a GPU session")
                var x: List[Float32] = [0.5, 1.5, 0.25]
                var y = List[Float32](length=1, fill=Float32(0))
                var srcs: List[CastIn] = [CastIn.f32_c(Int(x.unsafe_ptr()), 1, 3)]
                var dsts: List[FP] = [f32_ptr(Int(y.unsafe_ptr()))]
                var said = String("")
                try:
                    s.run_program(pid, srcs, dsts)
                except error:
                    said = String(error)
                _ = len(x)  # read and written through their addresses during the run
                _ = len(y)
                require("GPU session" in said, name + ": the run is not refused for its device: '" + said + "'")
        finally:
            s.close()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
