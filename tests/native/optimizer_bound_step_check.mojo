# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""AN OPTIMIZER OVER A MODEL STEPS AS THE SAME OPTIMIZER OVER ARRAYS, BIT FOR BIT (lane w703, 2026-12-22), through the C
functions (tests/native/parity_b_common.mojo, parity_c_common*.mojo).

A bound optimizer (construction `module=`, Python's `Adam(model.parameters())`) runs its update in the model's library,
on the model's own storage (sequence/model_live_step.mojo), its state in a block there; the same optimizer over arrays
runs the optimizer tables (training/optim_member.mojo `_step_torch`, `_seq_step`). The two routes share the element
bodies and the step scalars, so three steps from the same weights with the same gradients must leave the same
parameters and the same state on every column. No verify test can say that (a verify call's arrays are the lane's own
literals, so an array optimizer's second step cannot start from its first one's answer), and no other check constructs
an optimizer over a model.

For each optimizer, without and with two parameter groups of different options: a linear layer of 3 inputs and 2 outputs
with its bias (two tensors: the matrix as the model stores it, (in, out), and the vector), a bound optimizer and one
over copies of those two arrays, three steps (gradients that are no dyadic fractions, so every rounding is exercised),
then the model's state_dict against the arrays and the two optimizers' state_dicts against each other, buffer by buffer.
One gradient vector a model is what the bound form takes: the matrix's gradient then the vector's. The bound optimizer's
state is in PyTorch's layout, the matrix's buffers (out, in), the arrays' in their own (in, out): lane w703a compares
them through that transpose (Adafactor's row and column factors exchanged). `max_norm` clips both by one body
(autograd/optim.mojo clip_tensors_norm in the bound step's library, the optimizer contract's clip over arrays), over
every group, and past one 128-value leaf of its norm.

Also here, over a model only: the kept gradient stepped twice under maximize=True (grads_to_device once, step_device
twice) equals two steps given that gradient; and step_device over parameter groups equals step.
Light: eight floats, three steps a case (168 floats in one); serial (one state is used from one thread).
"""
from std.testing import TestSuite
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw, ResultArray, pb_new, pb_free
from native.parity_c_common import (
    Block, pc_call, pc_call_result, call0, field_at, seq_new, add_ok, kw_int, put_handles, ints1,
)
from native.parity_c_common2 import (
    OptArrays, opt_bind, opt_step, group_new, group_params, state_fields, f32_words, same_bytes, bytes_of_f32,
)


def _weight() -> List[Float32]:
    """The layer's matrix as PyTorch lays it out, (out 2, in 3)."""
    var v: List[Float32] = [0.5, -1.1, 0.25, 1.5, 0.3, -0.5]
    return v^


def _bias() -> List[Float32]:
    var v: List[Float32] = [0.7, -0.2]
    return v^


def _stored(m: List[Float32]) -> List[Float32]:
    """A (2, 3) matrix as the model stores it, (in 3, out 2)."""
    var out = List[Float32](capacity=6)
    for i in range(3):  # small-loop(three inputs)
        for o in range(2):  # small-loop(two outputs)
            out.append(m[o * 3 + i])
    return out^


def _grad(step: Int) -> List[Float32]:
    """Step `step`'s gradient in the model's parameter order: the stored matrix's six values, then the bias's two."""
    var a: List[Float32] = [0.3, -0.7, 0.11, 1.3, -0.45, 0.6, -0.9, 0.21]
    var b: List[Float32] = [-0.13, 0.4, 0.77, -0.05, 0.9, 0.33, 0.62, -1.7]
    var c: List[Float32] = [0.51, 0.08, -0.6, 0.72, 0.19, -0.28, 0.07, 0.44]
    if step == 0:
        return a^
    return b^ if step == 1 else c^


def _model() raises -> Int:
    var m = seq_new(List[Int]())
    add_ok(m, "linear", kw_int("out_features", 2))
    var block = Block()
    var w_shape: List[Int] = [2, 3]
    block.f32(_weight(), w_shape)
    block.name_last("0.weight")
    block.f32(_bias(), ints1(2))
    block.name_last("0.bias")
    _ = pc_call(m, String("load_state_dict"), List[Float32](), 0, 0, 0, Kw(), block)
    return m


def _model_words(m: Int) raises -> List[Float32]:
    """The model's parameters in its own order: the stored matrix, then the bias."""
    var fields = call0(m, String("state_dict"), Kw())
    var w = field_at(fields, String("0.weight"))
    var b = field_at(fields, String("0.bias"))
    require(w >= 0 and b >= 0, "the model's state_dict answers 0.weight and 0.bias")
    var out = _stored(f32_words(fields[w].data))
    var bias = f32_words(fields[b].data)
    for k in range(len(bias)):  # small-loop(two values)
        out.append(bias[k])
    return out^


def _bound_call(h: Int, method: String, grad: List[Float32], max_norm: Float64 = -1.0) raises:
    """A method of a bound optimizer with one flat gradient vector (an empty `grad`: none given; max_norm < 0: None)."""
    var block = Block()
    if len(grad) > 0:
        block.f32(grad, ints1(len(grad)))
    var kw = Kw()
    if max_norm >= 0.0:
        kw.put_float("max_norm", max_norm)
    _ = pc_call_result(h, method, kw, block)


def _bound(name: String, kw: Kw, m: Int, groups: List[Int]) raises -> Int:
    var made = kw.copy()
    put_handles(made, "module", ints1(m))
    if len(groups) > 0:
        put_handles(made, "groups", groups)
    return pb_new(name, made)


def _same_state(a: List[ResultArray], b: List[ResultArray], what: String) raises:
    """Every "state.*" field of `a` (over the model) in `b` (over the arrays) with the same bytes, and as many of them.
    The matrix is tensor 0: the model's optimizer answers its buffers in PyTorch's (2, 3), the arrays' in the array's own
    (3, 2), so the first is transposed here; its row factor is the arrays' column factor and the reverse."""
    var na = 0
    var nb = 0
    for i in range(len(a)):  # small-loop(a state dict's fields: a few)
        if not a[i].name.startswith("state."):
            continue
        na += 1
        var twin = a[i].name.copy()
        if twin == "state.0.row_var":
            twin = String("state.0.col_var")
        elif twin == "state.0.col_var":
            twin = String("state.0.row_var")
        var words = a[i].data.copy()
        if twin.startswith("state.0.") and len(words) == 24:
            words = bytes_of_f32(_stored(f32_words(a[i].data)))
        var at = field_at(b, twin)
        require(at >= 0, what + ": the array optimizer's state has no " + twin)
        require(same_bytes(words, b[at].data), what + ": " + a[i].name + " differs from the array optimizer's " + twin)
    for i in range(len(b)):  # small-loop(a state dict's fields: a few)
        if b[i].name.startswith("state."):
            nb += 1
    require(na == nb and na > 0, what + ": " + String(na) + " state fields over the model, " + String(nb)
            + " over the arrays")


def _compare(name: String, kw: Kw, group_kws: List[Kw], what: String, max_norm: Float64 = -1.0) raises:
    """Three steps of `name` over the model and over arrays (two groups, one a tensor, when `group_kws` holds two; each
    step clipped to `max_norm` when it is given): the same parameters and state."""
    var held = List[Int]()  # freed last to first: the optimizers before the model and the groups they hold
    try:
        var groups = List[Int]()
        for g in range(len(group_kws)):  # small-loop(two groups or none)
            groups.append(group_new(group_kws[g]))
            held.append(groups[g])
        var m = _model()
        held.append(m)
        var over_model = _bound(name, kw, m, groups)
        held.append(over_model)
        var over_arrays = pb_new(name, kw)
        held.append(over_arrays)
        var arr = OptArrays()
        var w_shape: List[Int] = [3, 2]
        arr.add(_stored(_weight()), w_shape)
        arr.add(_bias(), ints1(2))
        opt_bind(over_arrays, arr, groups)
        for s in range(3):  # small-loop(three steps)
            var g = _grad(s)
            _bound_call(over_model, String("step"), g, max_norm)
            var gw = List[Float32](capacity=6)
            var gb = List[Float32](capacity=2)
            for k in range(6):  # small-loop(the matrix's gradient)
                gw.append(g[k])
            for k in range(6, 8):  # small-loop(the bias's)
                gb.append(g[k])
            var grads = List[List[Float32]]()
            grads.append(gw^)
            grads.append(gb^)
            _ = opt_step(over_arrays, arr, grads, max_norm)
            var stepped = arr.params[0].copy()
            for k in range(2):  # small-loop(the bias)
                stepped.append(arr.params[1][k])
            require(same_bytes(bytes_of_f32(_model_words(m)), bytes_of_f32(stepped)),
                    what + ": the model's parameters after step " + String(s + 1) + " differ from the arrays'")
        _same_state(state_fields(over_model), state_fields(over_arrays), what)
    finally:
        while len(held) > 0:  # small-loop(at most five states)
            pb_free(held.pop())


def _lr(v: Float64) -> Kw:
    var kw = Kw()
    kw.put_float(String("lr"), v)
    return kw^


def _groups(option: String, value: Float64) -> List[Kw]:
    """Two groups, one a tensor: the matrix at the optimizer's options, the bias at another lr and one other option."""
    var second = group_params(1)
    second.put_float("lr", 0.03)
    second.put_float(option, value)
    var out = List[Kw]()
    out.append(group_params(1))
    out.append(second^)
    return out^


def _both(name: String, kw: Kw, option: String, value: Float64) raises:
    _compare(name, kw, List[Kw](), name)
    _compare(name, kw, _groups(option, value), name + " with parameter groups")


def test_sgd_momentum() raises:
    var kw = _lr(0.1)
    kw.put_float("momentum", 0.9)
    kw.put_float("dampening", 0.2)
    kw.put_float("weight_decay", 0.01)
    _both(String("SGD"), kw, String("momentum"), 0.6)
    var nesterov = _lr(0.1)
    nesterov.put_float("momentum", 0.9)
    nesterov.put_bool("nesterov", True)
    _compare(String("SGD"), nesterov, List[Kw](), String("SGD (nesterov)"))


def test_sgd_group_maximize() raises:
    # torch's maximize is a group's option: the bias ascends, the matrix descends
    var kw = _lr(0.1)
    kw.put_float("momentum", 0.9)
    var groups = _groups(String("momentum"), 0.6)
    groups[1].put_bool("maximize", True)
    _compare(String("SGD"), kw, groups, String("SGD with one group maximized"))


def test_adam() raises:
    var kw = _lr(0.1)
    kw.put_float("weight_decay", 0.01)
    _both(String("Adam"), kw, String("eps"), 1e-3)


def test_adamw() raises:
    _both(String("AdamW"), _lr(0.1), String("weight_decay"), 0.2)


def test_rmsprop() raises:
    var kw = _lr(0.1)
    kw.put_float("momentum", 0.5)
    kw.put_bool("centered", True)
    kw.put_bool("maximize", True)
    _both(String("RMSprop"), kw, String("alpha"), 0.7)


def test_adagrad() raises:
    var kw = _lr(0.1)
    kw.put_float("lr_decay", 0.1)
    kw.put_float("initial_accumulator_value", 0.3)
    _both(String("Adagrad"), kw, String("lr_decay"), 0.5)


def test_lion() raises:
    var kw = _lr(0.1)
    kw.put_float("weight_decay", 0.01)
    _both(String("Lion"), kw, String("weight_decay"), 0.2)


def test_adamax() raises:
    _both(String("Adamax"), _lr(0.1), String("weight_decay"), 0.2)


def test_nadam() raises:
    _both(String("NAdam"), _lr(0.1), String("momentum_decay"), 0.02)


def test_lamb() raises:
    _both(String("LAMB"), _lr(0.1), String("weight_decay"), 0.2)


def test_adafactor() raises:
    _both(String("Adafactor"), _lr(0.1), String("weight_decay"), 0.2)


def test_radam() raises:
    # (no step of three passes RAdam's rho_t > 5: the rectified arm is judged by the verify tests, radam-rectified)
    var kw = _lr(0.1)
    kw.put_float("weight_decay", 0.01)
    _both(String("RAdam"), kw, String("eps"), 1e-3)
    var up = _lr(0.1)
    up.put_bool("maximize", True)
    _compare(String("RAdam"), up, List[Kw](), String("RAdam (maximize)"))


def test_adadelta() raises:
    var kw = _lr(0.5)
    kw.put_float("weight_decay", 0.01)
    _both(String("Adadelta"), kw, String("rho"), 0.7)
    var up = _lr(0.5)
    up.put_bool("maximize", True)
    _compare(String("Adadelta"), up, List[Kw](), String("Adadelta (maximize)"))


def test_lamb_one_clip_over_groups() raises:
    # every step's gradient norm is over 0.5: one coefficient over both groups, in both forms
    var kw = _lr(0.1)
    kw.put_float("max_grad_norm", 0.5)
    kw.put_float("eps", 0.1)
    _both(String("LAMB"), kw, String("weight_decay"), 0.2)


def test_max_norm() raises:
    # every step's gradient norm is over 0.5
    var sgd = _lr(0.1)
    sgd.put_float("momentum", 0.9)
    _compare(String("SGD"), sgd, List[Kw](), String("SGD (max_norm)"), 0.5)
    _compare(String("SGD"), sgd, _groups(String("momentum"), 0.6), String("SGD with parameter groups (max_norm)"), 0.5)
    _compare(String("Adam"), _lr(0.1), _groups(String("eps"), 1e-3), String("Adam with parameter groups (max_norm)"),
             0.5)
    _compare(String("AdamW"), _lr(0.1), List[Kw](), String("AdamW (max_norm)"), 0.5)


def test_max_norm_past_one_leaf() raises:
    """A layer of 20 inputs and 8 outputs: its matrix's 160 squares are two leaves of the clip's norm, so the order of
    the sum is judged too (one step of SGD: the clipped gradient, bit for bit)."""
    var n = 160
    var weight = List[Float32](capacity=n)
    var grad = List[Float32](capacity=n + 8)
    for k in range(n):  # small-loop(160 light values)
        weight.append(Float32((k * 37) % 101 - 50) * Float32(0.013))
        grad.append(Float32((k * 53) % 97 - 48) * Float32(0.071))
    var bias = List[Float32](capacity=8)
    for k in range(8):  # small-loop(eight values)
        bias.append(Float32(k - 3) * Float32(0.17))
        grad.append(Float32(3 - k) * Float32(0.29))
    var held = List[Int]()
    try:
        var m = seq_new(List[Int]())
        held.append(m)
        add_ok(m, "linear", kw_int("out_features", 8))
        var block = Block()
        var w_shape: List[Int] = [8, 20]
        block.f32(weight, w_shape)
        block.name_last("0.weight")
        block.f32(bias, ints1(8))
        block.name_last("0.bias")
        _ = pc_call(m, String("load_state_dict"), List[Float32](), 0, 0, 0, Kw(), block)
        var over_model = _bound(String("SGD"), _lr(0.1), m, List[Int]())
        held.append(over_model)
        var over_arrays = pb_new(String("SGD"), _lr(0.1))
        held.append(over_arrays)
        var stored = List[Float32](capacity=n)
        for i in range(20):  # small-loop(the inputs)
            for o in range(8):  # small-loop(the outputs)
                stored.append(weight[o * 20 + i])
        var arr = OptArrays()
        var s_shape: List[Int] = [20, 8]
        arr.add(stored, s_shape)
        arr.add(bias, ints1(8))
        opt_bind(over_arrays, arr, List[Int]())
        _bound_call(over_model, String("step"), grad, 1.0)
        var grads = List[List[Float32]]()
        var gw = List[Float32](capacity=n)
        var gb = List[Float32](capacity=8)
        for k in range(n):  # small-loop(the matrix's gradient)
            gw.append(grad[k])
        for k in range(n, n + 8):  # small-loop(the bias's)
            gb.append(grad[k])
        grads.append(gw^)
        grads.append(gb^)
        _ = opt_step(over_arrays, arr, grads, 1.0)
        var fields = call0(m, String("state_dict"), Kw())
        var w = f32_words(fields[field_at(fields, String("0.weight"))].data)
        var b = f32_words(fields[field_at(fields, String("0.bias"))].data)
        var native = List[Float32](capacity=n)
        for i in range(20):  # small-loop(the inputs)
            for o in range(8):  # small-loop(the outputs)
                native.append(w[o * 20 + i])
        require(same_bytes(bytes_of_f32(native), bytes_of_f32(arr.params[0]))
                and same_bytes(bytes_of_f32(b), bytes_of_f32(arr.params[1])),
                "a clipped step over a layer of 168 values differs from the arrays'")
    finally:
        while len(held) > 0:  # small-loop(three states)
            pb_free(held.pop())


def test_kept_gradient_maximized_twice() raises:
    """grads_to_device(g) then step_device() twice under maximize=True: two ascents along g, as step(g) twice (the kept
    gradient is read, never negated in place)."""
    var kw = _lr(0.1)
    kw.put_bool("maximize", True)
    var kept_model = _model()
    var given_model = _model()
    var kept = 0
    var given = 0
    try:
        kept = _bound(String("SGD"), kw, kept_model, List[Int]())
        given = _bound(String("SGD"), kw, given_model, List[Int]())
        _bound_call(kept, String("grads_to_device"), _grad(0))
        for _ in range(2):  # small-loop(two steps)
            _bound_call(kept, String("step_device"), List[Float32]())
            _bound_call(given, String("step"), _grad(0))
        require(same_bytes(bytes_of_f32(_model_words(kept_model)), bytes_of_f32(_model_words(given_model))),
                "two step_device() from one kept gradient under maximize=True differ from two steps given it")
    finally:
        if kept != 0:
            pb_free(kept)
        if given != 0:
            pb_free(given)
        pb_free(kept_model)
        pb_free(given_model)


def test_step_device_with_groups() raises:
    """step_device(grads) over two parameter groups of a model is step(grads)."""
    var kw = _lr(0.1)
    kw.put_float("momentum", 0.9)
    var group_kws = _groups(String("momentum"), 0.6)
    var held = List[Int]()
    try:
        var groups = List[Int]()
        for g in range(2):  # small-loop(two groups)
            groups.append(group_new(group_kws[g]))
            held.append(groups[g])
        var a = _model()
        held.append(a)
        var b = _model()
        held.append(b)
        var on_device = _bound(String("SGD"), kw, a, groups)
        held.append(on_device)
        var plain = _bound(String("SGD"), kw, b, groups)
        held.append(plain)
        _bound_call(on_device, String("params_to_device"), List[Float32]())
        for s in range(2):  # small-loop(two steps)
            _bound_call(on_device, String("step_device"), _grad(s))
            _bound_call(plain, String("step"), _grad(s))
        require(same_bytes(bytes_of_f32(_model_words(a)), bytes_of_f32(_model_words(b))),
                "step_device over parameter groups differs from step")
    finally:
        while len(held) > 0:  # small-loop(at most six states)
            pb_free(held.pop())


def test_amsgrad() raises:
    # lane w703c: a `fast` GPU library's amsgrad steps in the model's library (sequence/model_live_amsgrad_fast.mojo), as
    # over arrays (training/amsgrad_step_fast.mojo), max_exp_avg_sq included; an identical library and the CPU's refuse
    # amsgrad=True at the construction
    comptime if GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL and not MEMBER_ROUTE_COLUMN_HOST:
        var kw = _lr(0.1)
        kw.put_bool("amsgrad", True)
        kw.put_float("weight_decay", 0.01)
        _both(String("Adam"), kw, String("eps"), 1e-3)
        var decoupled = _lr(0.1)
        decoupled.put_bool("amsgrad", True)
        _both(String("AdamW"), decoupled, String("weight_decay"), 0.2)


def test_all_reduce_over_a_model() raises:
    """step_all_reduce of two replicas that hold one gradient g is step(g): their mean g / 2 + g / 2 is g exactly. Three
    steps over a model (lane w703c: the models' parameters are neither viewed nor settled around such a step), the words
    read back after each."""
    var kw = _lr(0.1)
    kw.put_float("momentum", 0.9)
    var held = List[Int]()
    try:
        var a = _model()
        held.append(a)
        var b = _model()
        held.append(b)
        var replicas = _bound(String("SGD"), kw, a, List[Int]())
        held.append(replicas)
        var plain = _bound(String("SGD"), kw, b, List[Int]())
        held.append(plain)
        for s in range(3):  # small-loop(three steps)
            var g = _grad(s)
            var block = Block()
            block.f32(g, ints1(len(g)))
            block.f32(g, ints1(len(g)))
            _ = pc_call_result(replicas, String("step_all_reduce"), Kw(), block)
            _bound_call(plain, String("step"), g)
            require(same_bytes(bytes_of_f32(_model_words(a)), bytes_of_f32(_model_words(b))),
                    "step_all_reduce over a model differs from step at step " + String(s + 1))
    finally:
        while len(held) > 0:  # small-loop(at most four states)
            pb_free(held.pop())


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
