# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""Mamba-1 / -2 / -3 blocks at the public boundary (lane checks-a run 4, 2026-12-09; suite module, no `main`:
checks/native_tests/parity_a_public_check.mojo ran it; a linked check of its own since lane parity-link). Old tests: python_capi/tests/test_parity_mamba.py on
origin/archive/python-tests-disaster-20261209 (from test_mamba_surface.py, test_mamba1_backward_surface.py,
test_mamba23_backward_surface.py). The fixtures are the old test's ramps (no generator): d_model 32, d_inner 64, one
Mamba-2/3 head; norms 1, every other weight ((k + 7 i + salt) % 11 - 5) / 32 with i the tensor's place in the sorted
names, Mamba-3's dt_bias -4; tokens ((k + salt) % 13 - 6) / 64; the cotangent ((k * 19 + 5) % 43 - 21) / 32.
A block is made by name and its weights delivered by the construction's block (mojo_api/member.mojo
`Member.with_block`: the schema's construct_with load_state_dict, core/schema/nn_blocks.json); forward / step / backward
are the block's TRANSFORM methods with a rank-3 x (MemberMatrix.steps); a state is the NEW state allocate_state makes
(`call_admit_state`), passed back as an ESTIMATOR value. No expected value is computed: shapes, bytes of two calls,
zeros and the refusals' words, as the old test held them.

    0  oR420 REFUSALS: Mamba1Block forward of width 33 ("x must be (B, L, d_model)"), step of two tokens ("exactly
       one token"), step without a state ("state is required"), a transposed in_proj ("in_proj.weight"), a missing D
       ("missing"), a state whose h is not this block's ("h has"); Mamba2Block / Mamba3Block of d_model 40 ("multiple
       of 32"); Mamba3Block step without a state, of two tokens, a transposed in_proj
    1  oR421 MAMBA-2 / MAMBA-3 forward bookkeeping: after an L = 4 prefill the state holds 4 buffered tokens and a zero
       boundary h (Mamba-3: not pending, theta advanced and in [0, 2 pi), the last-chunk attributes of their sizes); a
       prefill of 3 then a step holds 4; Mamba-3 across the Q = 64 seal: 70 tokens keep 6 and a nonzero h, 60 then ten
       steps keep the same count
    2  oR422 MAMBA-3 Input_States continuation: set_input_states marks the state pending, the next forward consumes it
       and answers other bytes than a fresh state; two equal continuations agree (identical mode); a state that already
       ran is refused naming "fresh"
    3  oR416 / oR423 backward: the gradients are x and every weight by name, in state_dict order, float32, each of its
       tensor's size; a second backward answers the same bytes (identical mode); the refusals (a short grad_output,
       a non-finite one, an empty L, an empty B)
    4  oR418 a zero cotangent gives zero gradients (Mamba-1/2/3). The strided half (a NumPy view read in place) is C.
    5  oR417 Mamba-1 backward follows new weights: after load_state_dict of out_proj * 0.75 the x gradient changes and
       equals a fresh block's of those weights
"""
from std.math import isfinite
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_base import check_cases_serial, require
from native.parity_a_public import (
    has, expect_words, one_key, one_value, made, same_f32, same_bytes, NdArg, admit_nd, fields_bytes, same_byte_lists,
    pseudo,
)
from mojo_api.member import Member, NamedOutputs, named_int, named_bool, named_none
from mojo_api.estimators_generated import Mamba1State, Mamba2State, Mamba3State
from mojo_api.values import MemberMatrix, SchemaValue, member_used_mode_name
from mojo_api.capi_extern import MEMBER_F32, MEMBER_OP_TRANSFORM

comptime PARITY_MAMBA_CASES = 6
comptime DM = 32
comptime DI = 64


struct Weights(Movable):
    """A block's weights: names in state_dict order, each shape (rank 1 or 2) and its float32 values."""

    var names: List[String]
    var shapes: List[List[Int]]
    var values: List[List[Float32]]

    def __init__(out self):
        self.names = List[String]()
        self.shapes = List[List[Int]]()
        self.values = List[List[Float32]]()

    def copy(self) -> Weights:
        var w = Weights()
        w.names = self.names.copy()
        w.shapes = self.shapes.copy()
        w.values = self.values.copy()
        return w^

    def index(self, name: String) -> Int:
        for i in range(len(self.names)):  # small-loop(a block's tensors)
            if self.names[i] == name:
                return i
        return -1

    def matrices(self) -> List[MemberMatrix]:
        """The views of the values (rank 1: cols 0, as mojo_api `_admit` lays out a vector)."""
        var out = List[MemberMatrix]()
        for i in range(len(self.names)):  # small-loop(a block's tensors)
            var rows = self.shapes[i][0]
            var cols = self.shapes[i][1] if len(self.shapes[i]) > 1 else 0
            out.append(MemberMatrix(Int(self.values[i].unsafe_ptr()), rows, cols, MEMBER_F32))
        return out^


def _class(kind: Int) -> String:
    return String("Mamba1Block") if kind == 1 else (String("Mamba2Block") if kind == 2 else String("Mamba3Block"))


def _state_class(kind: Int) -> String:
    return String("Mamba1State") if kind == 1 else (String("Mamba2State") if kind == 2 else String("Mamba3State"))


def _spec(kind: Int, mut names: List[String], mut shapes: List[List[Int]]):
    """The old SHAPES in state_dict order (core/schema/nn_blocks.json load_state_dict's arrays)."""
    if kind == 1:
        names = ["norm.weight", "in_proj.weight", "conv1d.weight", "conv1d.bias", "x_proj.weight", "dt_proj.weight",
                 "dt_proj.bias", "A_log", "D", "out_proj.weight"]
        shapes = [[DM], [2 * DI, DM], [DI, 4], [DI], [2 + 32, DI], [DI, 2], [DI], [DI, 16], [DI], [DM, DI]]
    elif kind == 2:
        names = ["block_norm.weight", "in_proj.weight", "conv1d.weight", "conv1d.bias", "dt_bias", "A_log", "D",
                 "norm.weight", "out_proj.weight"]
        shapes = [[DM], [2 * DI + 256 + 1, DM], [DI + 256, 4], [DI + 256], [1], [1], [1], [DI], [DM, DI]]
    else:
        names = ["block_norm.weight", "in_proj.weight", "dt_bias", "B_norm.weight", "C_norm.weight", "B_bias", "C_bias",
                 "D", "out_proj.weight"]
        shapes = [[DM], [2 * DI + 256 + 3 + 32, DM], [1], [128], [128], [1, 128], [1, 128], [1], [DM, DI]]


def _sorted_place(kind: Int, name: String) -> Int:
    """The tensor's place in Python's sorted() of the names (the old ramp's `7 * i`)."""
    var order: List[String]
    if kind == 1:
        order = ["A_log", "D", "conv1d.bias", "conv1d.weight", "dt_proj.bias", "dt_proj.weight", "in_proj.weight",
                 "norm.weight", "out_proj.weight", "x_proj.weight"]
    elif kind == 2:
        order = ["A_log", "D", "block_norm.weight", "conv1d.bias", "conv1d.weight", "dt_bias", "in_proj.weight",
                 "norm.weight", "out_proj.weight"]
    else:
        order = ["B_bias", "B_norm.weight", "C_bias", "C_norm.weight", "D", "block_norm.weight", "dt_bias",
                 "in_proj.weight", "out_proj.weight"]
    for i in range(len(order)):  # small-loop(a block's tensors)
        if order[i] == name:
            return i
    return 0


def _weights(kind: Int, salt: Int) -> Weights:
    var w = Weights()
    _spec(kind, w.names, w.shapes)
    for t in range(len(w.names)):  # small-loop(a block's tensors)
        var n = 1
        for a in range(len(w.shapes[t])):  # small-loop(a rank)
            n *= w.shapes[t][a]
        var name = w.names[t].copy()
        var v = List[Float32](length=n, fill=0.0)
        if name == "norm.weight" or name == "block_norm.weight" or name == "B_norm.weight" or name == "C_norm.weight":
            for k in range(n):  # small-loop(a tensor's values)
                v[k] = 1.0
        elif kind == 3 and name == "dt_bias":
            for k in range(n):  # small-loop(a tensor's values)
                v[k] = -4.0
        else:
            var i = _sorted_place(kind, name)
            for k in range(n):  # small-loop(a tensor's values)
                v[k] = Float32((k + 7 * i + salt) % 11 - 5) / Float32(32.0)
        w.values.append(v^)
    return w^


struct Block(Movable):
    """A block made by name and its weights (alive with it)."""

    var member: Member
    var weights: Weights

    def __init__(out self, var member: Member, var weights: Weights):
        self.member = member^
        self.weights = weights^


def _block_of(kind: Int, var w: Weights) raises -> Block:
    var m = Member.with_block(_class(kind), List[String](), List[SchemaValue](), w.matrices(), w.names, False,
                              MemberMatrix())
    return Block(m^, w^)


def _block(kind: Int, salt: Int) raises -> Block:
    return _block_of(kind, _weights(kind, salt))


def _make_refusal(kind: Int, var w: Weights) -> String:
    try:
        var b = _block_of(kind, w^)
        _ = b.member.family()
    except problem:
        return String(problem)
    return String("")


def _tokens(rows: Int, length: Int, salt: Int) -> List[Float32]:
    var n = rows * length * DM
    var x = List[Float32](length=n, fill=0.0)
    for k in range(n):  # small-loop(fixture values)
        x[k] = Float32((k + salt) % 13 - 6) / Float32(64.0)
    return x^


def _cotangent(n: Int) -> List[Float32]:
    var d = List[Float32](length=n, fill=0.0)
    for k in range(n):  # small-loop(fixture values)
        d[k] = Float32((k * 19 + 5) % 43 - 21) / Float32(32.0)
    return d^


def _seq(x: List[Float32], rows: Int, length: Int, width: Int) -> MemberMatrix:
    """A rank-3 (rows, length, width) view (MemberMatrix.steps)."""
    var m = MemberMatrix(Int(x.unsafe_ptr()), rows, length * width, MEMBER_F32)
    m.steps = length
    return m


def _state(mut b: Block, kind: Int, batch: Int) raises -> Member:
    return b.member.call_admit_state(MEMBER_OP_TRANSFORM, 5, one_key("batch_size"), one_value(named_int(batch)),
                                     List[MemberMatrix](), List[String](), _state_class(kind))


def _call(mut b: Block, query: Int, x: List[Float32], rows: Int, length: Int, width: Int,
          state: Optional[SchemaValue]) raises -> List[Float32]:
    """forward (query 0) or step (query 1) of x, with a state or none: the output (rows, length, d_model)."""
    var keys = List[String]()
    var values = List[SchemaValue]()
    if state:
        keys.append(String("state"))
        values.append(state.value().copy())
    var y = List[Float32](length=rows * length * DM, fill=0.0)
    _ = b.member.call_named(MEMBER_OP_TRANSFORM, query, _seq(x, rows, length, width), MemberMatrix(), MemberMatrix(),
                            keys, values, _seq(y, rows, length, DM), MemberMatrix())
    _ = len(x)
    return y^


def _call_refusal(mut b: Block, query: Int, x: List[Float32], rows: Int, length: Int, width: Int,
                  state: Optional[SchemaValue]) -> String:
    try:
        _ = _call(b, query, x, rows, length, width, state)
    except problem:
        return String(problem)
    return String("")


def _backward(mut b: Block, x: List[Float32], dy: List[Float32], rows: Int, length: Int) raises -> NamedOutputs:
    var r = b.member.call_named(MEMBER_OP_TRANSFORM, 2, _seq(x, rows, length, DM), _seq(dy, rows, length, DM),
                                MemberMatrix(), List[String](), List[SchemaValue](), MemberMatrix(), MemberMatrix())
    _ = len(x) + len(dy)
    return r^


def _backward_refusal(mut b: Block, x: List[Float32], dy: List[Float32], rows: Int, length: Int,
                      dy_length: Int) -> String:
    try:
        var r = b.member.call_named(MEMBER_OP_TRANSFORM, 2, _seq(x, rows, length, DM), _seq(dy, rows, dy_length, DM),
                                    MemberMatrix(), List[String](), List[SchemaValue](), MemberMatrix(), MemberMatrix())
        _ = r.result
    except problem:
        return String(problem)
    _ = len(x) + len(dy)
    return String("")


def _identical(b: Block) -> Bool:
    return member_used_mode_name(b.member.used()[2]) == "identical"


# ---- 0 refusals


def _transposed(kind: Int) -> Weights:
    var w = _weights(kind, 0)
    var at = w.index(String("in_proj.weight"))
    var rows = w.shapes[at][0]
    var cols = w.shapes[at][1]
    var t = List[Float32](length=rows * cols, fill=0.0)
    for i in range(rows):  # small-loop(matrix rows)
        for j in range(cols):  # small-loop(matrix columns)
            t[j * rows + i] = w.values[at][i * cols + j]
    w.values[at] = t^
    w.shapes[at] = [cols, rows]
    return w^


def _d40(kind: Int) -> Weights:
    """Every tensor one element (of its rank), block_norm.weight 40 (d_model 40)."""
    var w = Weights()
    _spec(kind, w.names, w.shapes)
    for t in range(len(w.names)):  # small-loop(a block's tensors)
        if w.names[t] == "block_norm.weight":
            w.shapes[t] = [40]
            w.values.append(List[Float32](length=40, fill=0.0))
        else:
            if len(w.shapes[t]) > 1:
                w.shapes[t] = [1, 1]
            else:
                w.shapes[t] = [1]
            w.values.append(List[Float32](length=1, fill=0.0))
    return w^


def _refusals() raises:
    var b1 = _block(1, 0)
    var wide = List[Float32](length=2 * (DM + 1), fill=0.0)
    expect_words(_call_refusal(b1, 0, wide, 1, 2, DM + 1, None), "x must be (B, L, d_model)", "a forward of width 33")
    var st = _state(b1, 1, 1)
    var two = List[Float32](length=2 * DM, fill=0.0)
    expect_words(_call_refusal(b1, 1, two, 1, 2, DM, Optional[SchemaValue](st.estimator_value())), "exactly one token",
                 "a step of two tokens")
    var one = List[Float32](length=DM, fill=0.0)
    # step(x, None): state given as None, whose refusal is the schema's NONE kind text "state is required" (step's state
    # is a required positional argument: leaving it out is Python's "missing 1 required positional argument", box run
    # 0098 row 0 sent no state at all)
    expect_words(_call_refusal(b1, 1, one, 1, 1, DM, Optional[SchemaValue](named_none())), "state is required",
                 "a step without a state")
    expect_words(_make_refusal(1, _transposed(1)), "in_proj.weight", "a transposed in_proj.weight")
    var missing = _weights(1, 0)
    var at = missing.index(String("D"))
    _ = missing.names.pop(at)
    _ = missing.shapes.pop(at)
    _ = missing.values.pop(at)
    expect_words(_make_refusal(1, missing^), "missing", "weights without D")
    var bad = Mamba1State(List[Float32](length=DI * 4, fill=0.0), 4, h=List[Float32](length=DI * 8, fill=0.0), h_cols=8)
    expect_words(_call_refusal(b1, 1, one, 1, 1, DM, Optional[SchemaValue](bad.member.estimator_value())), "h has",
                 "a state whose h is (1, 64, 8)")
    expect_words(_make_refusal(2, _d40(2)), "multiple of 32", "a Mamba2Block of d_model 40")
    expect_words(_make_refusal(3, _d40(3)), "multiple of 32", "a Mamba3Block of d_model 40")
    var b3 = _block(3, 0)
    expect_words(_call_refusal(b3, 1, one, 1, 1, DM, Optional[SchemaValue](named_none())), "state is required",
                 "a Mamba-3 step without a state")
    var st3 = _state(b3, 3, 1)
    expect_words(_call_refusal(b3, 1, two, 1, 2, DM, Optional[SchemaValue](st3.estimator_value())), "exactly one token",
                 "a Mamba-3 step of two tokens")
    expect_words(_make_refusal(3, _transposed(3)), "in_proj.weight", "a transposed Mamba-3 in_proj.weight")
    # the states live through the calls that name their handles: Mojo frees a local at its last named use (AGENTS.md
    # part 6), which was each estimator_value() (box run 0090, mamba blocks row 0: "state names state ..., which is
    # not a live estimator state")
    _ = st.handle
    _ = bad.member.handle
    _ = st3.handle


# ---- 1 state bookkeeping


def _any_nonzero(v: List[Float32]) -> Bool:
    for i in range(len(v)):  # small-loop(a state's values)
        if v[i] != 0.0:
            return True
    return False


def _rows_of(x: List[Float32], rows: Int, length: Int, first: Int, count: Int) -> List[Float32]:
    """Tokens first .. first+count-1 of every row of a (rows, length, DM) array."""
    var out = List[Float32](capacity=rows * count * DM)
    for r in range(rows):  # small-loop(fixture rows)
        for t in range(first, first + count):  # small-loop(tokens)
            for c in range(DM):  # small-loop(features)
                out.append(x[(r * length + t) * DM + c])
    return out^


def _bookkeeping() raises:
    var b2 = _block(2, 0)
    var x = _tokens(2, 4, 0)
    var st = Mamba2State(wrapped=_state(b2, 2, 2))
    var y = _call(b2, 0, x, 2, 4, DM, Optional[SchemaValue](st.member.estimator_value()))
    require(len(y) == 2 * 4 * DM, "Mamba-2 forward is not (2, 4, 32)")
    require(st.buffered_tokens() == 4, "Mamba-2: one open chunk after an L = 4 prefill does not hold 4 tokens")
    require(not _any_nonzero(st.h()), "Mamba-2: the boundary h is not zero with no completed chunk")
    var split = Mamba2State(wrapped=_state(b2, 2, 2))
    _ = _call(b2, 0, _rows_of(x, 2, 4, 0, 3), 2, 3, DM, Optional[SchemaValue](split.member.estimator_value()))
    require(split.buffered_tokens() == 3, "Mamba-2: a prefill of 3 does not hold 3 tokens")
    _ = _call(b2, 1, _rows_of(x, 2, 4, 3, 1), 2, 1, DM, Optional[SchemaValue](split.member.estimator_value()))
    require(split.buffered_tokens() == 4, "Mamba-2: a step after 3 does not hold 4 tokens")
    var b3 = _block(3, 0)
    var s3 = Mamba3State(wrapped=_state(b3, 3, 2))
    var y3 = _call(b3, 0, x, 2, 4, DM, Optional[SchemaValue](s3.member.estimator_value()))
    for i in range(len(y3)):  # small-loop(outputs)
        require(isfinite(y3[i]), "Mamba-3 forward is not finite")
    require(s3.buffered_tokens() == 4 and s3.pending() == 0.0, "Mamba-3: 4 buffered tokens, not pending")
    require(not _any_nonzero(s3.h()), "Mamba-3: the sealed boundary h is not zero inside one working chunk")
    var theta = s3.theta()
    require(_any_nonzero(theta), "Mamba-3: theta did not advance")
    var two_pi = bitcast[DType.float32](UInt32(0x40C90FDB))
    for i in range(len(theta)):  # small-loop(theta values)
        require(theta[i] >= 0.0 and theta[i] < two_pi, "Mamba-3: theta " + String(theta[i]) + " is outside [0, 2 pi)")
    var heads = (2 * DM) // 64
    require(len(b3.member.attribute_f32(String("h_last_"))) == 2 * heads * 64 * 128, "h_last_ size")
    require(len(b3.member.attribute_f32(String("k_last_"))) == 2 * heads * 128, "k_last_ size")
    require(len(b3.member.attribute_f32(String("v_last_"))) == 2 * heads * 64, "v_last_ size")
    require(len(b3.member.attribute_f32(String("theta_last_"))) == 2 * heads * 32, "theta_last_ size")
    var long = _tokens(1, 70, 3)
    var whole = Mamba3State(wrapped=_state(b3, 3, 1))
    _ = _call(b3, 0, long, 1, 70, DM, Optional[SchemaValue](whole.member.estimator_value()))
    require(whole.buffered_tokens() == 70 - 64, "Mamba-3: 70 tokens across the Q = 64 seal do not keep 6")
    require(_any_nonzero(whole.h()), "Mamba-3: the sealed h is zero after a full chunk")
    var part = Mamba3State(wrapped=_state(b3, 3, 1))
    _ = _call(b3, 0, _rows_of(long, 1, 70, 0, 60), 1, 60, DM, Optional[SchemaValue](part.member.estimator_value()))
    require(part.buffered_tokens() == 60, "Mamba-3: a prefill of 60 does not keep 60")
    for t in range(60, 70):  # small-loop(decode steps)
        _ = _call(b3, 1, _rows_of(long, 1, 70, t, 1), 1, 1, DM, Optional[SchemaValue](part.member.estimator_value()))
    require(part.buffered_tokens() == whole.buffered_tokens(), "Mamba-3: 60 + ten steps keep another count than 70")


# ---- 2 Input_States continuation


def _set_inputs(mut st: Mamba3State, theta: List[Float32], h: List[Float32], k: List[Float32],
                v: List[Float32]) raises:
    var args = List[NdArg]()
    args.append(NdArg(Int(theta.unsafe_ptr()), [len(theta)], MEMBER_F32))
    args.append(NdArg(Int(h.unsafe_ptr()), [len(h)], MEMBER_F32))
    args.append(NdArg(Int(k.unsafe_ptr()), [len(k)], MEMBER_F32))
    args.append(NdArg(Int(v.unsafe_ptr()), [len(v)], MEMBER_F32))
    var words = List[Int64]()
    _ = admit_nd(st.member, MEMBER_OP_TRANSFORM, 0, List[String](), List[SchemaValue](), args, 0, words)
    _ = len(theta) + len(h) + len(k) + len(v)


def _unit(n: Int, seed: Int, scale: Float32, shift: Float32) -> List[Float32]:
    """n fixed values: scale * u - shift with u in [0, 1) (the old `rng.random` inputs' ranges)."""
    var v = pseudo(n, seed)
    for i in range(n):  # small-loop(fixture values)
        v[i] = scale * (v[i] + Float32(1.0)) * Float32(0.5) - shift
    return v^


def _input_states() raises:
    var b = _block(3, 0)
    var x = _tokens(2, 4, 0)
    var fresh_state = Mamba3State(wrapped=_state(b, 3, 2))
    var fresh = _call(b, 0, x, 2, 4, DM, Optional[SchemaValue](fresh_state.member.estimator_value()))
    var heads = (2 * DM) // 64
    var theta0 = _unit(2 * heads * 32, 121, 6.25, 0.0)
    var h0 = _unit(2 * heads * 64 * 128, 122, 1.0, 0.5)
    var k0 = _unit(2 * heads * 128, 123, 1.0, 0.5)
    var v0 = _unit(2 * heads * 64, 124, 1.0, 0.5)
    var a = Mamba3State(wrapped=_state(b, 3, 2))
    _set_inputs(a, theta0, h0, k0, v0)
    require(a.pending() != 0.0, "set_input_states did not mark the state pending")
    var ya = _call(b, 0, x, 2, 4, DM, Optional[SchemaValue](a.member.estimator_value()))
    require(a.pending() == 0.0, "the forward did not consume the pending pieces")
    require(not same_f32(ya, fresh), "the continuation did not reach the core")
    var c = Mamba3State(wrapped=_state(b, 3, 2))
    _set_inputs(c, theta0, h0, k0, v0)
    var yc = _call(b, 0, x, 2, 4, DM, Optional[SchemaValue](c.member.estimator_value()))
    if _identical(b):
        require(same_f32(ya, yc) and same_f32(a.theta(), c.theta()) and same_f32(a.h(), c.h()),
                "two equal continuations differ")
    var mid = Mamba3State(wrapped=_state(b, 3, 2))
    _ = _call(b, 0, x, 2, 4, DM, Optional[SchemaValue](mid.member.estimator_value()))
    _set_inputs(mid, theta0, h0, k0, v0)
    expect_words(_call_refusal(b, 0, x, 2, 4, DM, Optional[SchemaValue](mid.member.estimator_value())), "fresh",
                 "input states set on a state that already ran")
    _ = fresh_state.member.handle  # the states live through the calls naming them (AGENTS.md part 6; row 2)
    _ = mid.member.handle
    _ = c.member.handle  # read again only on an identical column above


# ---- 3 / 4 / 5 backward


def _grad_names(kind: Int) -> List[String]:
    var w = Weights()
    _spec(kind, w.names, w.shapes)
    var out: List[String] = ["x"]
    for i in range(len(w.names)):  # small-loop(a block's tensors)
        out.append(w.names[i].copy())
    return out^


def _backward_case() raises:
    for kind in range(1, 4):  # small-loop(the three blocks)
        var b = _block(kind, 0)
        var w = _weights(kind, 0)
        var x = _tokens(2, 4, 0)
        var dy = _cotangent(len(x))
        var got = _backward(b, x, dy, 2, 4)
        var again = _backward(b, x, dy, 2, 4)
        var names = _grad_names(kind)
        var got_names = got.names()
        require(len(got_names) >= len(names), _class(kind) + ": backward answered " + String(len(got_names))
                + " gradients")
        for i in range(len(names)):  # small-loop(gradients)
            require(got_names[i] == names[i], _class(kind) + ": gradient " + String(i) + " is "
                    + got_names[i] + ", not " + names[i])
            require(got.dtype_of(names[i]) == MEMBER_F32, _class(kind) + ": " + names[i] + " is not float32")
            var size = len(x) if i == 0 else len(w.values[i - 1])
            var held = got.count_of(names[i])
            require(held == size, _class(kind) + ": " + names[i] + " holds " + String(held) + " values, its tensor "
                    + String(size))
        if _identical(b):
            require(same_byte_lists(fields_bytes(got), fields_bytes(again)), _class(kind) + ": a second backward differs")
        # refusals
        var short = List[Float32](length=2 * 1 * DM, fill=0.0)
        expect_words(_backward_refusal(b, x, short, 2, 4, 1), "grad_output", _class(kind) + ": a short grad_output")
        var bads: List[Float32] = [Float32(0.0) / Float32(0.0), Float32(1.0) / Float32(0.0), Float32(-1.0) / Float32(0.0)]
        for j in range(3):  # small-loop(NaN, inf, -inf)
            var invalid = dy.copy()
            invalid[3] = bads[j]
            expect_words(_backward_refusal(b, x, invalid, 2, 4, 4), "finite", _class(kind) + ": a non-finite grad_output")
        var empty = List[Float32]()
        require(_backward_refusal(b, empty, empty, 2, 0, 0).byte_length() > 0, _class(kind) + ": an empty L answered")
        require(_backward_refusal(b, empty, empty, 0, 4, 4).byte_length() > 0, _class(kind) + ": an empty B answered")


def _zero_cotangent() raises:
    for kind in range(1, 4):  # small-loop(the three blocks)
        var b = _block(kind, 0)
        var x = _tokens(2, 4, 0)
        var zero = List[Float32](length=len(x), fill=0.0)
        var r = _backward(b, x, zero, 2, 4)
        var grad_names = r.names()
        for i in range(len(grad_names)):  # small-loop(gradients)
            var bytes = r.bytes_of(grad_names[i])
            for k in range(len(bytes)):  # small-loop(a gradient's bytes; -0.0 is a zero too)
                require(bytes[k] == 0 or (k % 4 == 3 and bytes[k] == 0x80), _class(kind) + ": gradient "
                        + grad_names[i] + " of a zero cotangent is not zero")


def _follows_weights() raises:
    var b = _block(1, 0)
    var x = _tokens(2, 4, 0)
    var dy = _cotangent(len(x))
    var before = _first_bytes(_backward(b, x, dy, 2, 4))
    var changed = _weights(1, 0)
    var at = changed.index(String("out_proj.weight"))
    for k in range(len(changed.values[at])):  # small-loop(a tensor's values)
        changed.values[at][k] = changed.values[at][k] * Float32(0.75)
    var words = List[Int64]()
    var flags = List[Bool]()
    _ = b.member.call_admit_named(MEMBER_OP_TRANSFORM, 4, List[String](), List[SchemaValue](), changed.matrices(),
                                  changed.names, flags, words)
    var after = _first_bytes(_backward(b, x, dy, 2, 4))
    require(not same_bytes(after, before), "the x gradient did not change after load_state_dict")
    var fresh = _block_of(1, changed^)
    require(same_bytes(after, _first_bytes(_backward(fresh, x, dy, 2, 4))), "the reloaded block's x gradient is not a "
            + "fresh block's of those weights")


def _first_bytes(r: NamedOutputs) raises -> List[UInt8]:
    """The first public field's bytes as stored (a backward's x gradient)."""
    return r.bytes_of(r.name_at(0))


def mamba_case(index: Int) raises:
    if index == 0:
        _refusals()
    elif index == 1:
        _bookkeeping()
    elif index == 2:
        _input_states()
    elif index == 3:
        _backward_case()
    elif index == 4:
        _zero_cotangent()
    else:
        _follows_weights()


def run_checks() raises:
    check_cases_serial("parity_a mamba blocks", PARITY_MAMBA_CASES, mamba_case)


def test_mamba_blocks() raises:
    run_checks()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
