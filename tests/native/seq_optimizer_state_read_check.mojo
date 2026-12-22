# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""THE SEQUENCE OPTIMIZERS' STATE READS ON EVERY COLUMN, through the C functions (tests/native/parity_b_common.mojo,
parity_c_common*.mojo). On a GPU library a sequence optimizer keeps its state resident on the device; every read of
it (state_dict, the digest's step_state_, Adafactor's state_items) first moves the device slots into the host copies
(training/optim_member.mojo `_seq_sync`, the device entry sequence/opt_public_device.mojo
`seq_optimizer_state_device`, which takes three slot addresses per handle). Adafactor, one handle per parameter tensor
with a factored state of one or two buffers, gave two addresses per tensor and every read was refused on the AMD
column ("a state read requires three slot addresses per handle"); the other optimizers gave three.

For each optimizer and each option that changes which slots it keeps (RMSprop's momentum and centered, Adagrad's
initial_accumulator_value, Adafactor on a matrix and a vector, and maximize): bind a 2 x 3 matrix and a 4-vector,
take one step, read state_dict, step_state_ (and state_items), load that state_dict into a fresh optimizer over the
stepped parameters, take the same second step on both, and require the parameters and the state buffers bit for bit
equal. On the CPU column the same calls run the host route; the round trip holds there too. The values are dyadic
fractions (no case is about rounding). Light: six floats and four floats per optimizer; serial (one state is used
from one thread, each helper is one call).
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw, ResultArray, pb_new, pb_free, pb_attr, f64s
from native.parity_c_common import Block, pc_call, call0, field_at
from native.parity_c_common2 import OptArrays, opt_bind, opt_step, state_fields, dict_value, same_bytes, bytes_of_f32


def _matrix() -> List[Float32]:
    var v: List[Float32] = [0.5, -1.0, 0.25, 1.5, 0.0, -0.5]
    return v^


def _vector() -> List[Float32]:
    var v: List[Float32] = [0.75, -0.25, 1.0, -1.5]
    return v^


def _grads(second: Bool) -> List[List[Float32]]:
    """One gradient per parameter (the matrix's six, the vector's four); `second`: the second step's."""
    var g = List[List[Float32]]()
    if second:
        var a: List[Float32] = [0.5, 0.25, -0.125, -1.0, 0.375, 0.0625]
        var b: List[Float32] = [0.125, -0.375, 0.25, 0.5]
        g.append(a^)
        g.append(b^)
    else:
        var a: List[Float32] = [0.25, -0.5, 0.125, 1.0, -0.75, 0.5]
        var b: List[Float32] = [-0.25, 0.5, 0.75, -0.125]
        g.append(a^)
        g.append(b^)
    return g^


def _arrays(matrix: List[Float32], vector: List[Float32]) -> OptArrays:
    var arr = OptArrays()
    var m_shape: List[Int] = [2, 3]
    var v_shape: List[Int] = [4]
    arr.add(matrix, m_shape)
    arr.add(vector, v_shape)
    return arr^


def _load(h: Int, fields: List[ResultArray]) raises:
    """load_state_dict(state_dict) with `fields` as state_dict answered them (lane w655, task O: torch's layout): each
    parameter's buffers ("state.<i>.<buffer>", rank 1 or more) as named float32 arrays, every number (its
    "state.<i>.step", "param_groups.0.lr" and the group's options) as the dict's numbers; the group's "params" list is
    not read by a load."""
    var block = Block()
    var keys = List[String]()
    var numbers = List[Float64]()
    for i in range(len(fields)):  # small-loop(a state dict's fields: a few)
        ref f = fields[i]
        if f.name.startswith("@"):
            continue
        if f.name.startswith("state.") and f.rank >= 1:
            var shape = List[Int](length=1, fill=len(f.data) // 4)
            block.raw(f.data, f.dtype, shape)
            block.name_last(f.name)
        elif f.rank == 0:
            var v = f64s(f)
            keys.append(f.name.copy())
            numbers.append(v[0] if len(v) > 0 else 0.0)
    var kw = Kw()
    kw.keys.append("state_dict")
    kw.values.append(dict_value(keys, numbers, List[String]()))
    var none = List[Float32]()
    _ = pc_call(h, String("load_state_dict"), none, 0, 0, 0, kw, block)


def _state_bytes(fields: List[ResultArray]) -> List[UInt8]:
    """Every "state.*" buffer's bytes, in the order answered (the state the two optimizers must hold alike)."""
    var joined = List[UInt8]()
    for i in range(len(fields)):  # small-loop(a state dict's fields: a few)
        if fields[i].name.startswith("state."):
            for k in range(len(fields[i].data)):  # small-loop(one buffer's bytes: at most 24)
                joined.append(fields[i].data[k])
    return joined^


def _positive(fields: List[ResultArray], name: String, count: Int, what: String) raises:
    """Field `name` holds `count` values, each above zero (a second moment after a nonzero gradient: a read that
    moved nothing from the device leaves the host copy's zeros)."""
    var at = field_at(fields, name)
    require(at >= 0, what + ": state_items answers no " + name)
    var v = f64s(fields[at])
    require(len(v) == count, what + ": " + name + " holds " + String(len(v)) + " values, not " + String(count))
    for i in range(len(v)):  # small-loop(at most four values)
        require(v[i] > 0.0, what + ": " + name + "[" + String(i) + "] is " + String(v[i]) + ", not above zero")


def _read(h: Int, which: String, what: String) raises -> List[ResultArray]:
    """One state read after a step, its refusal raised with the case's name: state_dict or state_items (their
    fields), or the attribute step_state_ (the digest's state words; answered as no fields, required nonempty)."""
    try:
        if which == "step_state_":
            var walk = pb_attr(h, which)
            require(len(walk) > 0, "it is empty")
            return List[ResultArray]()
        if which == "state_dict":
            return state_fields(h)
        return call0(h, which, Kw())
    except error:
        raise Error(what + ": " + which + " after one step: " + String(error))


def _round_trip(name: String, kw: Kw, what: String) raises:
    var a = pb_new(name, kw)
    var b = 0
    try:
        var arr = _arrays(_matrix(), _vector())
        opt_bind(a, arr, List[Int]())
        var g1 = _grads(False)
        _ = opt_step(a, arr, g1, -1.0)
        var sd = _read(a, String("state_dict"), what)
        _ = _read(a, String("step_state_"), what)
        if name == "Adafactor":
            var items = _read(a, String("state_items"), what)
            _positive(items, String("0.row_var"), 2, what)
            _positive(items, String("0.col_var"), 3, what)
            _positive(items, String("1.variance"), 4, what)
        b = pb_new(name, kw)
        var brr = _arrays(arr.params[0], arr.params[1])
        opt_bind(b, brr, List[Int]())
        try:
            _load(b, sd)
        except error:
            raise Error(what + ": load_state_dict of state_dict refused: " + String(error))
        var ga = _grads(True)
        var gb = _grads(True)
        _ = opt_step(a, arr, ga, -1.0)
        _ = opt_step(b, brr, gb, -1.0)
        for j in range(2):  # small-loop(the two parameters)
            require(same_bytes(bytes_of_f32(arr.params[j]), bytes_of_f32(brr.params[j])),
                    what + ": parameter " + String(j) + " after the restored step differs from the straight one")
        require(same_bytes(_state_bytes(state_fields(a)), _state_bytes(state_fields(b))),
                what + ": the state after the restored step differs from the straight one")
    finally:
        if b != 0:
            pb_free(b)
        pb_free(a)


def _lr(v: Float64) -> Kw:
    var kw = Kw()
    kw.put_float(String("lr"), v)
    return kw^


def test_rmsprop_plain() raises:
    _round_trip(String("RMSprop"), _lr(0.125), String("RMSprop (momentum 0)"))


def test_rmsprop_momentum_centered() raises:
    var kw = _lr(0.125)
    kw.put_float(String("momentum"), 0.5)
    kw.put_bool(String("centered"), True)
    _round_trip(String("RMSprop"), kw, String("RMSprop (momentum 0.5, centered)"))


def test_adagrad_initial_accumulator() raises:
    var kw = _lr(0.125)
    kw.put_float(String("initial_accumulator_value"), 0.5)
    _round_trip(String("Adagrad"), kw, String("Adagrad (initial_accumulator_value 0.5)"))


def test_lion() raises:
    _round_trip(String("Lion"), _lr(0.0625), String("Lion"))


def test_adamax() raises:
    _round_trip(String("Adamax"), _lr(0.125), String("Adamax"))


def test_nadam() raises:
    _round_trip(String("NAdam"), _lr(0.125), String("NAdam"))


def test_lamb() raises:
    _round_trip(String("LAMB"), _lr(0.125), String("LAMB"))


def test_adafactor_matrix_and_vector() raises:
    _round_trip(String("Adafactor"), _lr(0.25), String("Adafactor (a matrix and a vector)"))


def test_adafactor_maximize() raises:
    var kw = _lr(0.25)
    kw.put_bool(String("maximize"), True)
    _round_trip(String("Adafactor"), kw, String("Adafactor (maximize)"))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
