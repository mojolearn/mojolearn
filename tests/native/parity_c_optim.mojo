# SPDX-License-Identifier: Apache-2.0
# LINKED (lane w41-audit, 2026-12-12): was checks/native_tests/parity_c_optim_suite.mojo over the in-place
# checks/native_tests/parity_b_common.mojo / parity_c_common*.mojo, which compiled the whole member route in (job 0101:
# parity_c_optim_check 1,790 s alone); every step is now native.parity_b_common's / native.parity_c_common*'s over the
# built C library (the same helpers by name and signature), the column and numeric mode read once from
# mojolearn_core_column (were MEMBER_ROUTE_COLUMN_HOST and GLOBAL_NUMERIC_MODE at compile time), the None NaN the
# header's MOJOLEARN_NONE_NAN_BITS. Same cases, assertions and words; row 189 (the signature, read from the schema
# tables: no C entry lists a method's parameters) is checks/native_tests/parity_c_optim_signature_check.mojo.
"""OPTIMIZERS BOUND TO PARAMETER ARRAYS, PARAMETER GROUPS AND SCHEDULES AT THE CORE'S BOUNDARY (lane checks-c,
2026-12-09, second run), from old tests with no successor check (parity-audit-E, verdict MISSING; the old tests are
at 216b2387dc: bindings/mojolearn/tests/<file>.py, copies in ~/mojolearn-evidence/briefs-20261209/checks-c-work/old).
Driven by name through tests/native/parity_c_common2.mojo (module note 4: a training optimizer holds the
caller's float32 arrays, `step` writes them in place; a ParamGroup is the lifted param_groups dict; a state dict is
handed back as Python's flattened dict). Each reference is beside its check: a hand-computed dyadic step (the old
test's written-out answer), a closed form, a refusal's `match=` words.

  check_session_groups     test_nn_pg_boundary (189, the parameter names: parity_c_optim_signature_check); the group refusals
                           (188); optimizer_state_dict's form (190); a state of other groups refused (186); Program.fit
                           with a parameter outside every group refused (187)
  check_session_optimizer  test_ops_optimizer: step refusals and the optimizer kinds (232); optimizer_state's buffers
                           exported, restored into another session, and stepping on from step 1 to 2 (230)
  check_training_groups    test_nn_pg_boundary: SGD / Adam / AdamW group refusals (193), param_groups= as a keyword
                           (192), AdamW groups' state_dict form, resume to the same bits, a short gradient list (191)
  check_sequential_groups  test_nn_pgseq_boundary: compile(param_groups=) refusals (195), sgd group momentum (196),
                           a grouped checkpoint resumed to the straight fit's params_ and optimizer_m_ for lamb and
                           momentum (194)
  check_adam_sgd           test_training_surface arm_adam (794), arm_adamw (795), arm_sgd (799), arm_split (800),
                           arm_state (801): the hand-computed dyadic steps word for word
  check_clip_loss          test_training_surface arm_clip (796) and arm_lossgrad (797): the two-level norm 85.0, the
                           in-place scale, the closed-form cross-entropy gradient
  check_refusals           test_training_surface arm_refusals (798)
  check_schedules          test_x_sequence_sched (1000, 999), each schedule made over its optimizer (lane w662; 988 /
                           989, config() / from_config and a schedule's device, left with them: lane w690)
  check_schedule_devices   test_vdf_sched_device (977 978 980) and test_vdf_tail_d_device (991 992): an optimizer's
                           device='gpu' on the CPU library; a schedule over a sided and an unnamed optimizer steps it

PRODUCT GAPS (listed in checks-c-RESULT.md, never pinned): the per-group keys ParamGroup has no parameter for ('lrr',
'colour', 'clip_grad_norm', 'schedule', 'max_grad_norm') are refused by the schema reader as an unexpected keyword
(core/schema/nn_optim.json:593 ParamGroup), not in autograd/nn_pg.mojo:147-158's words (cross_entropy(size_average=),
Adam(dropout=, distributed=) now answer the old door's words, checked as such); a short
gradient list says "parameter tensors", not "parameters across the groups" (training/optim_member.mojo:1361). The checks below take the part the
core shares (the refusal naming the key) and leave the words to the list.
Python-only halves left out: signatures through inspect, `type(x) is int / float / dict`, array('f').
Light: arrays of at most 32 x 5; serial.
"""
from std.math import inf, nan, isnan
from checks.libm_ref import log
from std.memory import bitcast
from checks.native_tests.testsuite_base import require
from native.parity_b_common import (
    Kw, Failures, pb_new, pb_free, pb_new_refusal, pb_attr, pb_set_params_refusal, f64s, has_words, fl,
)
from mojo_api.capi_extern import MEMBER_F64, CAPI_NONE_NAN_BITS, VENDOR_CPU
from mojo_api.capi_pack import core_column
from native.parity_c_common import (
    Block, pc_call, pc_fit, call0, call0_refusal, field_at, field_values, field_text, data_names, put_ints,
    put_floats, put_handle, put_handles, kw_int, kw_float, kw_text, kw_bool, ints1, ints2, int_tuple, refused_with,
    accepted, attr_or_empty, seq_new, add_ok, add0, configure_refusal, save_model, load_model, scratch_path,
    drop_file, grid, same64,
)
from native.parity_c_common2 import (
    same_bytes, f32_words, bytes_of_f32, ses_new, first_int, ids_named, t32, t32g, t_fill, op, op_fields, op_refusal,
    kx, kab, numpy_bytes, grad_bytes, backward, t_sum, prog_capture, free_all, OptArrays, opt_new, opt_bind,
    opt_bind_refusal, opt_step, opt_step_refusal, group_new, group_params, state_fields, dict_value, flat_dict,
    opt_load_state_refusal, JsonText, fn_call, fn_call_refusal,
)
from native.parity_b_common import ResultArray

comptime _GPU_ABSENT = "needs a GPU build of mojolearn"
comptime _MISMATCH = "was constructed with device='cpu'; give both the same device, or leave one of them None"


def _column_host() raises -> Bool:
    """The LINKED library is the CPU column (mojolearn_core_column's vendor): was the compile-time
    MEMBER_ROUTE_COLUMN_HOST of the in-place suite (tests/native/parity_c_lm.mojo's form)."""
    return core_column()[1] == VENDOR_CPU


def _side() raises -> String:
    return String("cpu") if _column_host() else String("gpu")


def _f2(a: Float32, b: Float32) -> List[Float32]:
    var out: List[Float32] = [a, b]
    return out^


# ---------------------------------------------------------------------------------------------------------- Session


def _pg(params: List[Int]) raises -> Int:
    """A group dict {'params': [ids]}."""
    var kw = Kw()
    put_ints(kw, "params", params)
    return group_new(kw)


def _pg_kw(kw: Kw) raises -> Int:
    return group_new(kw)


def _pg_refusal(s: Int, group_kws: List[Kw], kind: String) raises -> String:
    """param_group_optimizer(groups, kind): the words of the first refusal, from a group's construction (the lift of
    its dict) or the optimizer's admission; "" when it was made."""
    var groups = List[Int]()
    var said = String("")
    try:
        for i in range(len(group_kws)):  # small-loop(a few groups)
            try:
                groups.append(group_new(group_kws[i]))
            except error:
                said = String(error)
                break
        if said.byte_length() == 0:
            var kw = Kw()
            put_handles(kw, "param_groups", groups)
            kw.put_text("kind", kind)
            said = op_refusal(s, "param_group_optimizer", kw)
    finally:
        free_all(groups)
    return said^


def _gk(params: List[Int]) -> Kw:
    var kw = Kw()
    put_ints(kw, "params", params)
    return kw^


def _two(a: Kw, b: Kw) -> List[Kw]:
    var out = List[Kw]()
    out.append(a.copy())
    out.append(b.copy())
    return out^


def _one(a: Kw) -> List[Kw]:
    var out = List[Kw]()
    out.append(a.copy())
    return out^


# (189, Session.param_group_optimizer's signature: checks/native_tests/parity_c_optim_signature_check.mojo, which reads
# the schema tables in place; no C entry lists a method's parameters. Lane w41-audit, 2026-12-12)


def _p_values() -> List[Float32]:
    """test_nn_pg_boundary _P [[1, -2], [0.5, -0.25]]."""
    var v: List[Float32] = [1.0, -2.0, 0.5, -0.25]
    return v^


def _q_values() -> List[Float32]:
    """_Q [[0.75, 0.125], [-1.5, 2]]."""
    var v: List[Float32] = [0.75, 0.125, -1.5, 2.0]
    return v^


def check_session_groups() raises:
    """test_nn_pg_boundary (rows 188 190 186 187; 189 is parity_c_optim_signature_check.mojo)."""
    var s = ses_new(True)
    try:
        var p = t32g(s, _p_values(), ints2(2, 2))
        var q = t32g(s, _q_values(), ints2(2, 2))
        # 188: the group refusals (the old test's words; the keys ParamGroup has no parameter for: module note)
        refused_with(_pg_refusal(s, _two(_gk(ints1(p)), _gk(ints2(p, q))), "adam"), "is also in param_groups[0]",
                     "a parameter in two groups")
        refused_with(_pg_refusal(s, _two(_gk(ints1(p)), _gk(List[Int]())), "adam"), "param_groups[1] has no parameters",
                     "an empty group")
        refused_with(_pg_refusal(s, _two(_gk(ints1(p)), kw_float("lr", 0.1)), "adam"),
                     "param_groups[1] has no 'params'", "a group without params")
        var mo = _gk(ints1(p))
        mo.put_float("momentum", 0.9)
        refused_with(_pg_refusal(s, _one(mo), "adam"), "the adam optimizer does not take 'momentum'",
                     "adam group momentum")
        var be = _gk(ints1(p))
        put_floats(be, "betas", List[Float64](length=1, fill=0.9))
        refused_with(_pg_refusal(s, _one(be), "adam"), "must be a pair (beta1, beta2)", "betas of one")
        var keys: List[String] = ["lrr", "clip_grad_norm", "schedule"]
        for k in range(3):  # small-loop(3 keys ParamGroup has no parameter for: PRODUCT GAP words)
            var bad = _gk(ints1(p))
            if k == 2:
                bad.put_text(keys[k], "step")
            else:
                bad.put_float(keys[k], 1.0)
            var said = _pg_refusal(s, _one(bad), "adam")
            refused_with(said, "'" + keys[k] + "'", "group key " + keys[k])
        var not_group = Kw()
        put_handles(not_group, "param_groups", ints1(s))
        not_group.put_text("kind", "adam")
        refused_with(op_refusal(s, "param_group_optimizer", not_group), "param_groups",
                     "a param_groups item that is not a group")
        # 190: optimizer_state_dict's form after two clipped adamw steps
        var a = t32(s, grid(4, 3, 7, 4), ints2(2, 2))
        var b = t32(s, grid(4, 5, 9, 4), ints2(2, 2))
        var g0 = _gk(ints1(p))
        g0.put_float("lr", 0.01)
        g0.put_float("weight_decay", 0.1)
        var g1 = _gk(ints1(q))
        g1.put_float("lr", 0.05)
        g1.put_float("weight_decay", 0.0)
        put_floats(g1, "betas", fl(0.8, 0.999))
        var groups: List[Int] = [_pg_kw(g0), _pg_kw(g1)]
        var ok = Kw()
        put_handles(ok, "param_groups", groups)
        ok.put_text("kind", "adamw")
        ok.put_float("clip_grad_norm", 1.0)
        var opt = first_int(op_fields(s, "param_group_optimizer", ok))
        free_all(groups)
        for _ in range(2):  # small-loop(2 steps)
            backward(s, t_sum(s, op(s, "add", kab(op(s, "matmul", kab(a, p)), op(s, "matmul", kab(b, q))))), False)
            var sk = kw_int("optimizer", opt)
            put_ints(sk, "params", ints2(p, q))
            _ = call0(s, String("step"), sk)
            _ = call0(s, String("reset"), Kw())
        var sd = call0(s, String("optimizer_state_dict"), kw_int("optimizer", opt))
        var names = data_names(sd)
        var saw_epoch = False
        for i in range(len(names)):  # small-loop(a state dict's keys)
            if names[i] == "epoch":
                saw_epoch = True
            require(names[i] == "epoch" or names[i].startswith("param_groups.") or names[i].startswith("state."),
                    "optimizer_state_dict has key " + names[i] + " outside epoch / param_groups / state")
        require(saw_epoch, "optimizer_state_dict has no epoch")
        require(same64(field_values(sd, String("param_groups.0.params")), List[Float64](length=1, fill=0.0))
                and same64(field_values(sd, String("param_groups.1.params")), List[Float64](length=1, fill=1.0)),
                "optimizer_state_dict's params are not [[0], [1]]")
        var betas = field_values(sd, String("param_groups.1.betas"))
        require(len(betas) == 2 and betas[0] == Float64(Float32(0.8)) and betas[1] == Float64(Float32(0.999)),
                "group 1's betas are not (float32 0.8, float32 0.999)")
        # 186: a state with one group, loaded into an optimizer of two
        var one_group = List[ResultArray]()
        for i in range(len(sd)):  # small-loop(a state dict's fields)
            if not sd[i].name.startswith("param_groups.1."):
                one_group.append(sd[i].copy())
        var block = Block()
        var lk = kw_int("optimizer", opt)
        lk.keys.append("state_dict")
        lk.values.append(flat_dict(one_group, False, block))
        refused_with(op_refusal(s, "load_optimizer_state_dict", lk),
                     "the state has 1 parameter groups and this optimizer has 2", "a state of one group")
    finally:
        pb_free(s)
    # 187: Program.fit with a parameter outside every group
    var c = ses_new(False)
    var prog = 0
    try:
        var w = t32(c, _p_values(), ints2(2, 2))
        var v = t32(c, _q_values(), ints2(2, 2))
        var xin = t_fill(c, ints2(4, 2), Float32(0.0))
        prog = prog_capture(c, ints1(xin), ints1(op(c, "matmul", kab(op(c, "matmul", kab(xin, w)), v))))
        var gw = _pg(ints1(w))
        var ok = Kw()
        put_handles(ok, "param_groups", ints1(gw))
        ok.put_text("kind", "sgd")
        ok.put_float("lr", 0.1)
        var opt = first_int(op_fields(c, "param_group_optimizer", ok))
        pb_free(gw)
        var fk = kw_int("optimizer", opt)
        fk.put_int("epochs", 1)
        # lane w60-optim (box job cpc1-0003: refused "targets is derived from the call's array block; do not give
        # it"): Program.fit's targets is an ARRAY (schema nn_session.json Program.fit python_block_keywords, flag
        # "targets"); the C form names the block entries "arrays" and "targets" and the core derives the "targets
        # given" word from them (core/member_call_forms.mojo `member_call_block_keywords`, lane wiring-core row 27),
        # as src/capi/tests/smoke_dist_train.h `dtrain_program_fit` does since lane rt3. The bool keyword goes.
        var fb = Block()
        fb.f32(List[Float32](length=8, fill=Float32(1.0)), ints2(4, 2))
        fb.name_last("arrays")
        fb.f32(List[Float32](length=8, fill=Float32(1.0)), ints2(4, 2))
        fb.name_last("targets")
        var none = List[Float32]()
        var said = String("")
        try:
            _ = pc_call(prog, String("fit"), none, 0, 0, 0, fk, fb)
        except error:
            said = String(error)
        refused_with(said, "Program.fit: the parameter is in no parameter group", "Program.fit outside the groups")
    finally:
        var held: List[Int] = [prog, c]
        free_all(held)


def _opt_kw(kind: String) -> Kw:
    return kw_text("kind", kind)


def _optimizer(s: Int, kw: Kw) raises -> Int:
    return first_int(op_fields(s, "optimizer", kw))


def _step_kw(opt: Int, params: List[Int]) -> Kw:
    var k = kw_int("optimizer", opt)
    put_ints(k, "params", params)
    return k^


def _mse_backward(s: Int, w: Int, x: Int, y: Int) raises:
    # (lane w690: Session.mse_loss(input, target), torch's name; Session.mse(prediction, target) was removed)
    var k = kw_int("input", op(s, "matmul", kab(x, w)))
    k.put_int("target", y)
    backward(s, op(s, "mse_loss", k), False)


def _opt_state(s: Int, opt: Int, w: Int) raises -> JsonText:
    var k = kw_int("optimizer", opt)
    k.put_int("param", w)
    return JsonText(field_text(call0(s, String("optimizer_state"), k), String("state")))


def check_session_optimizer() raises:
    """test_ops_optimizer test_step_refusals (232) and the restore half of
    test_optimizer_checkpoint_dict_and_owner_boundary (230)."""
    var s = ses_new(True)
    try:
        var w = t32g(s, List[Float32](length=4, fill=Float32(1.0)), ints2(2, 2))
        var c = t32(s, List[Float32](length=4, fill=Float32(1.0)), ints2(2, 2))
        var opt = _optimizer(s, _opt_kw("adam"))
        refused_with(op_refusal(s, "step", _step_kw(opt, ints1(w))), "", "step before a backward")
        backward(s, t_sum(s, op(s, "matmul", kab(c, w))), False)
        refused_with(op_refusal(s, "step", _step_kw(opt, ints1(c))), "", "step of a tensor that is not trainable")
        refused_with(op_refusal(s, "step", _step_kw(opt, ints2(w, w))), "", "step of a tensor listed twice")
        var other = op_refusal(s, "step", _step_kw(opt + 1, ints1(w)))
        refused_with(other, "ValueError", "step of another optimizer id")
        var nk = _opt_kw("sgd")
        nk.put_bool("nesterov", True)
        refused_with(op_refusal(s, "optimizer", nk), "", "sgd nesterov without momentum")
        var lk = _opt_kw("adam")
        # torch refuses a negative rate only ("Invalid learning rate" unless 0.0 <= lr); 0 is served (c171ee3a84)
        lk.put_float("lr", -1.0)
        refused_with(op_refusal(s, "optimizer", lk), "", "adam lr -1")
        var zk = _opt_kw("adam")
        zk.put_float("lr", 0.0)
        accepted(op_refusal(s, "optimizer", zk), "adam lr 0")
        var kinds: List[String] = ["lion", "adamax", "nadam"]
        for i in range(3):  # small-loop(3 kinds)
            accepted(op_refusal(s, "optimizer", _opt_kw(kinds[i])), "Session.optimizer('" + kinds[i] + "')")
        refused_with(op_refusal(s, "optimizer", _opt_kw("not_an_optimizer")), "ValueError", "an unknown kind")
        var one = kw_int("optimizer", opt)
        one.put_int("params", w)
        _ = call0(s, String("step"), one)
        require(_opt_state(s, opt, w).int_of(String("step")) == 1, "optimizer_state's step is not 1")
    finally:
        pb_free(s)
    var r = ses_new(False)
    try:
        refused_with(op_refusal(r, "zero_grad", Kw()), "", "zero_grad in an inference session")
    finally:
        pb_free(r)
    # 230: the exported buffers restore into another session (adam, and sgd with momentum)
    var x_v: List[Float32] = [1.0, 0.5, -0.5, 1.0]
    var w0: List[Float32] = [0.25, -0.125, 0.5, 0.25]
    for which in range(2):  # small-loop(adam, sgd momentum)
        var kind = String("adam") if which == 0 else String("sgd")
        var buffers = List[String]()
        var scalars = List[String]()
        if which == 0:
            buffers.append("exp_avg")
            buffers.append("exp_avg_sq")
            scalars.append("step")
            scalars.append("beta1_power")
            scalars.append("beta2_power")
        else:
            buffers.append("momentum_buffer")
            scalars.append("step")
        var saved = List[List[UInt8]]()
        var saved_scalars = List[Float64]()
        var weights = List[Float32]()
        var a = ses_new(True)
        try:
            var w = t32g(a, w0, ints2(2, 2))
            var x = t32(a, x_v, ints2(2, 2))
            var y = t_fill(a, ints2(2, 2), Float32(0.0))
            var ok = _opt_kw(kind)
            ok.put_float("lr", 0.01 if which == 0 else 0.05)
            if which == 1:
                ok.put_float("momentum", 0.9)
            var opt = _optimizer(a, ok)
            _mse_backward(a, w, x, y)
            _ = call0(a, String("step"), _step_kw(opt, ints1(w)))
            var st = _opt_state(a, opt, w)
            var names = st.names()
            require(len(names) == len(buffers) + len(scalars), kind + ": optimizer_state has " + String(len(names))
                    + " keys")
            require(st.int_of(String("step")) == 1, kind + ": optimizer_state's step is not 1")
            for k in range(len(buffers)):  # small-loop(the buffers)
                var b = numpy_bytes(a, st.int_of(buffers[k]))
                require(len(b) == 16, kind + ": " + buffers[k] + " is not (2, 2) float32")
                saved.append(b^)
            for k in range(len(scalars)):  # small-loop(the scalars)
                saved_scalars.append(st.float_of(scalars[k]))
            weights = f32_words(numpy_bytes(a, w))
        finally:
            pb_free(a)  # the exported arrays outlive their session
        var b2 = ses_new(True)
        try:
            var w = t32g(b2, weights, ints2(2, 2))
            var x = t32(b2, x_v, ints2(2, 2))
            var y = t_fill(b2, ints2(2, 2), Float32(0.0))
            var ok = _opt_kw(kind)
            ok.put_float("lr", 0.01 if which == 0 else 0.05)
            if which == 1:
                ok.put_float("momentum", 0.9)
            var opt = _optimizer(b2, ok)
            var keys = List[String]()
            var numbers = List[Float64]()
            for k in range(len(buffers)):  # small-loop(the buffers): each a tensor of the new session
                keys.append(buffers[k])
                numbers.append(Float64(t32(b2, f32_words(saved[k]), ints2(2, 2))))
            for k in range(len(scalars)):  # small-loop(the scalars)
                keys.append(scalars[k])
                numbers.append(saved_scalars[k])
            var lk = kw_int("optimizer", opt)
            lk.put_int("param", w)
            lk.keys.append("state")
            lk.values.append(dict_value(keys, numbers, List[String]()))
            _ = call0(b2, String("load_optimizer_state"), lk)
            require(_opt_state(b2, opt, w).int_of(String("step")) == 1, kind + ": the restored step is not 1")
            _mse_backward(b2, w, x, y)
            _ = call0(b2, String("step"), _step_kw(opt, ints1(w)))
            require(_opt_state(b2, opt, w).int_of(String("step")) == 2, kind + ": the next step is not 2")
        finally:
            pb_free(b2)


# ---------------------------------------------------------------------------------------------------------- training


def _zeros(n: Int) -> List[Float32]:
    return List[Float32](length=n, fill=Float32(0.0))


def _train_group_refusal(name: String, group_kws: List[Kw], arrays: OptArrays, repeat_first: Bool) raises -> String:
    """`<name>(groups)`: the refusal words of the groups' lift or bind_params (the arrays in group order; with
    `repeat_first` the first array given again, at its own address, as the next group's first)."""
    var h = opt_new(name, Kw())
    var groups = List[Int]()
    var said = String("")
    try:
        for i in range(len(group_kws)):  # small-loop(a few groups)
            try:
                groups.append(group_new(group_kws[i]))
            except error:
                said = String(error)
                break
        if said.byte_length() == 0:
            var block = Block()
            block.f32(arrays.params[0], arrays.shapes[0])
            if repeat_first:
                block.repeat(0)
            for j in range(1, arrays.count()):  # small-loop(the remaining arrays)
                block.f32(arrays.params[j], arrays.shapes[j])
            var kw = Kw()
            put_handles(kw, "groups", groups)
            var none = List[Float32]()
            try:
                _ = pc_call(h, String("bind_params"), none, 0, 0, 0, kw, block)
            except error:
                said = String(error)
    finally:
        free_all(groups)
        pb_free(h)
    return said^


def check_training_groups() raises:
    """test_nn_pg_boundary test_training_refusals (193), test_training_param_groups_keyword_names_the_form (192),
    test_training_groups_round_trip_same_bits (191)."""
    var ab = OptArrays()
    ab.add(_zeros(4), ints1(4))
    ab.add(_zeros(3), ints1(3))
    var a_only = OptArrays()
    a_only.add(_zeros(4), ints1(4))
    # 193: [{params: [a]}, {params: [a, b]}]: a in two groups (the same array: one address)
    refused_with(_train_group_refusal(String("SGD"), _two(group_params(1), group_params(2)), ab, True),
                 "some parameters appear in more than one parameter group", "SGD a parameter in two groups")  # torch's
    refused_with(_train_group_refusal(String("SGD"), _two(group_params(1), group_params(0)), a_only, False),
                 "param_groups[1] has no parameters", "SGD an empty group")
    refused_with(_train_group_refusal(String("SGD"), _two(group_params(1), kw_float("lr", 0.1)), a_only, False),
                 "param_groups[1] has no 'params'", "SGD a group without params")
    var mo = group_params(1)
    mo.put_float("momentum", 0.9)
    refused_with(_train_group_refusal(String("Adam"), _one(mo), a_only, False),
                 "the adam optimizer does not take 'momentum'", "Adam group momentum")
    var lrr = group_params(1)
    lrr.put_float("lrr", 0.1)
    refused_with(_train_group_refusal(String("AdamW"), _one(lrr), a_only, False), "'lrr'", "AdamW group key lrr")
    var b1 = group_params(1)
    b1.put_float("beta1", 0.8)
    refused_with(_train_group_refusal(String("AdamW"), _one(b1), a_only, False), "give 'betas' as a pair",
                 "AdamW group beta1")
    # 192: param_groups= is not a keyword
    var pk = Kw()
    put_handles(pk, "param_groups", List[Int]())
    refused_with(pb_new_refusal(String("SGD"), pk), "pass the parameter groups as `params`", "SGD(param_groups=[])")
    # 191: AdamW groups: state_dict's form, a load into fresh groups steps to the same bits, a short gradient list
    var w = OptArrays()
    w.add(List[Float32](length=4, fill=Float32(0.5)), ints1(4))
    w.add(List[Float32](length=3, fill=Float32(-0.25)), ints1(3))
    var g: List[List[Float32]] = [[-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0], [2.0, 2.5, 3.0]]
    var opt = opt_new(String("AdamW"), kw_float("weight_decay", 0.01))
    var loaded = 0
    var groups = List[Int]()
    try:
        var gk0 = group_params(1)
        gk0.put_float("lr", 1e-3)
        var gk1 = group_params(1)
        gk1.put_float("lr", 1e-2)
        gk1.put_float("weight_decay", 0.0)
        groups.append(group_new(gk0))
        groups.append(group_new(gk1))
        opt_bind(opt, w, groups)
        for _ in range(2):  # small-loop(2 steps)
            var gs = g.copy()
            _ = opt_step(opt, w, gs, 0.5)
        var sd = state_fields(opt)
        var names = data_names(sd)
        for i in range(len(names)):  # small-loop(a state dict's keys)
            require(names[i].startswith("param_groups.") or names[i].startswith("state."),
                    "AdamW groups' state_dict has key " + names[i])
        require(same64(field_values(sd, String("param_groups.0.params")), List[Float64](length=1, fill=0.0))
                and same64(field_values(sd, String("param_groups.1.params")), List[Float64](length=1, fill=1.0)),
                "AdamW groups' state_dict params are not [[0], [1]]")
        var again = OptArrays()
        again.add(w.params[0], ints1(4))
        again.add(w.params[1], ints1(3))
        loaded = opt_new(String("AdamW"), Kw())
        free_all(groups)
        groups = List[Int]()
        groups.append(group_new(group_params(1)))
        groups.append(group_new(group_params(1)))
        opt_bind(loaded, again, groups)
        accepted(opt_load_state_refusal(loaded, sd), "AdamW groups load_state_dict")
        var g1 = g.copy()
        _ = opt_step(opt, w, g1, 0.5)
        var g2 = g.copy()
        _ = opt_step(loaded, again, g2, 0.5)
        for j in range(2):  # small-loop(2 tensors)
            require(same_bytes(bytes_of_f32(w.params[j]), bytes_of_f32(again.params[j])),
                    "a loaded AdamW's step differs from the straight one at tensor " + String(j))
        var short: List[List[Float32]] = [g[0].copy()]
        refused_with(opt_step_refusal(opt, w, short, -1.0), "1 gradients for 2 parameter",
                     "a short gradient list")
    finally:
        free_all(groups)
        var held: List[Int] = [loaded, opt]
        free_all(held)


# ---------------------------------------------------------------------------------------------------------- Sequential


def _seq_model() raises -> Int:
    """Sequential().linear(8).tanh().linear(1) (test_nn_pgseq_boundary `_model`)."""
    var m = seq_new(List[Int]())
    add_ok(m, "linear", kw_int("out_features",8))
    add0(m, "tanh")
    add_ok(m, "linear", kw_int("out_features",1))
    return m


def _layers_group(layers: List[Int]) -> Kw:
    var kw = Kw()
    kw.keys.append("layers")
    kw.values.append(int_tuple(layers))
    return kw^


def _compile_groups_refusal(optimizer: String, group_kws: List[Kw]) raises -> String:
    """_model().compile(optimizer=, param_groups=): the group lift's or compile's refusal words."""
    var m = _seq_model()
    var groups = List[Int]()
    var said = String("")
    try:
        for i in range(len(group_kws)):  # small-loop(a few groups)
            try:
                groups.append(group_new(group_kws[i]))
            except error:
                said = String(error)
                break
        if said.byte_length() == 0:
            # lane w655 (task O): configure(nn.MSELoss(), <optimizer object>, param_groups=...)
            var extra = Kw()
            put_handles(extra, "param_groups", groups)
            said = configure_refusal(m, String("mse"), Kw(), optimizer, Kw(), extra)
    finally:
        free_all(groups)
        pb_free(m)
    return said^


def _pgseq_data() -> List[List[Float32]]:
    """X (32, 5) and y = (X @ [1 .. 5]) * 0.1 in float32."""
    var x = grid(160, 7, 23, 8)
    var y = List[Float32](capacity=32)
    for i in range(32):  # small-loop(32 rows)
        var acc = Float32(0.0)
        for j in range(5):  # small-loop(5 columns)
            acc += x[i * 5 + j] * Float32(j + 1)
        y.append(acc * Float32(0.1))
    var out: List[List[Float32]] = [x^, y^]
    return out^


def _grouped_model(optimizer: String) raises -> Int:
    var m = _seq_model()
    var g = _layers_group(ints1(2))
    g.put_float("lr", 0.05)
    var gh = group_new(g)
    try:
        # lane w655 (task O): configure(nn.MSELoss(), <optimizer object>(lr=0.005), no_decay='bias', param_groups=...)
        var extra = kw_text("no_decay", "bias")
        put_handles(extra, "param_groups", ints1(gh))
        var said = configure_refusal(m, String("mse"), Kw(), optimizer, kw_float("lr", 0.005), extra)
        require(said.byte_length() == 0, "configure(" + optimizer + ", param_groups) refused: " + said)
    finally:
        pb_free(gh)
    return m


def _fit_kw(m: Int, x: List[Float32], y: List[Float32], kw: Kw) raises:
    var block = Block()
    pc_fit(m, x, 32, 5, 1, y, 1, List[Int32](), kw, block)


def check_sequential_groups() raises:
    """test_nn_pgseq_boundary test_compile_refusals (195), test_sgd_group_momentum_refused (196),
    test_checkpoint_round_trip lamb and momentum (194; adamw is COVERED by nn_pgseq.mojo:237-296)."""
    refused_with(_compile_groups_refusal(String("adamw"), _one(kw_float("lr", 0.1))), "takes 'layers'",
                 "a group with no layers")
    var both = _layers_group(ints1(0))
    var names: List[String] = ["0.weight"]
    both.put_texts("params", names)
    refused_with(_compile_groups_refusal(String("adamw"), _one(both)), "takes 'layers'", "layers and params")
    refused_with(_compile_groups_refusal(String("adamw"), _one(_layers_group(List[Int]()))), "has no parameters",
                 "layers []")
    var mo = _layers_group(ints1(0))
    mo.put_float("momentum", 0.5)
    refused_with(_compile_groups_refusal(String("adamw"), _one(mo)), "the adamw optimizer does not take 'momentum'",
                 "adamw group momentum")
    var keys: List[String] = ["schedule", "max_grad_norm", "colour"]
    for k in range(3):  # small-loop(3 keys ParamGroup has no parameter for: PRODUCT GAP words)
        var bad = _layers_group(ints1(0))
        if k == 0:
            bad.put_text(keys[k], "step")
        else:
            bad.put_float(keys[k], 1.0)
        refused_with(_compile_groups_refusal(String("adamw"), _one(bad)), "'" + keys[k] + "'", "group key " + keys[k])
    # torch refuses a negative rate only; 0 (and 1e-100, 0 in float32) trains (c171ee3a84), 1e100 is no float32 rate
    var rates: List[Float64] = [-1.0, 1e100]
    for k in range(2):  # small-loop(2 rates)
        var lr = _layers_group(ints1(0))
        lr.put_float("lr", rates[k])
        refused_with(_compile_groups_refusal(String("adamw"), _one(lr)), "lr must be 0 or more and finite in float32",
                     "group lr " + String(rates[k]))
    var served: List[Float64] = [0.0, 1e-100]
    for k in range(2):  # small-loop(2 rates)
        var lr = _layers_group(ints1(0))
        lr.put_float("lr", served[k])
        accepted(_compile_groups_refusal(String("adamw"), _one(lr)), "group lr " + String(served[k]))
    var sg = _layers_group(ints1(0))
    sg.put_float("momentum", 0.9)
    refused_with(_compile_groups_refusal(String("sgd"), _one(sg)), "configure with optim.SGD(momentum=...)",
                 "sgd group momentum")
    # 194: straight 4 epochs == 2 epochs, save, Sequential.load, 2 more with resume
    var data = _pgseq_data()
    var optimizers: List[String] = ["lamb", "momentum"]
    for o in range(2):  # small-loop(2 optimizers)
        var straight = _grouped_model(optimizers[o])
        var first = _grouped_model(optimizers[o])
        var path = scratch_path("grouped-" + optimizers[o] + ".ckpt")
        var loaded = 0
        try:
            var k4 = kw_int("epochs", 4)
            k4.put_int("batch_size", 8)
            k4.put_int("seed", 1)
            _fit_kw(straight, data[0], data[1], k4)
            var k2 = kw_int("epochs", 2)
            k2.put_int("batch_size", 8)
            k2.put_int("seed", 1)
            _fit_kw(first, data[0], data[1], k2)
            save_model(first, path)
            loaded = load_model(path)
            var kr = kw_int("epochs", 2)
            kr.put_bool("resume", True)
            _fit_kw(loaded, data[0], data[1], kr)
            require(same64(pb_attr(loaded, String("params_")), pb_attr(straight, String("params_"))),
                    optimizers[o] + ": the resumed params_ differ from the straight fit's")
            require(same64(pb_attr(loaded, String("optimizer_m_")), pb_attr(straight, String("optimizer_m_"))),
                    optimizers[o] + ": the resumed optimizer_m_ differs from the straight fit's")
        finally:
            var held: List[Int] = [loaded, first, straight]
            free_all(held)
            drop_file(path)


# ---------------------------------------------------------------------------------------------------------- arms


def _adam_kw(name: String, weight_decay: Float64) -> Kw:
    """lr 0.5, betas (0.5, 0.75), eps 2.0 (the dyadic fixture: every value exact)."""
    var kw = kw_float("lr", 0.5)
    put_floats(kw, "betas", fl(0.5, 0.75))
    kw.put_float("eps", 2.0)
    kw.put_float("weight_decay", weight_decay)
    return kw^


def _adam_arrays(groups: List[Int]) -> OptArrays:
    """The flat fixture p = [1, -2, 0.5, -0.75] cut into tensors of the given sizes."""
    var flat: List[Float32] = [1.0, -2.0, 0.5, -0.75]
    var out = OptArrays()
    var at = 0
    for i in range(len(groups)):  # small-loop(a few tensors)
        var part = List[Float32]()
        for k in range(groups[i]):  # small-loop(a tensor's values)
            part.append(flat[at + k])
        out.add(part, ints1(groups[i]))
        at += groups[i]
    return out^


def _adam_grads(groups: List[Int]) -> List[List[Float32]]:
    var flat: List[Float32] = [2.0, -6.0, 14.0, 2.0]
    var out = List[List[Float32]]()
    var at = 0
    for i in range(len(groups)):  # small-loop(a few tensors)
        var part = List[Float32]()
        for k in range(groups[i]):  # small-loop(a tensor's values)
            part.append(flat[at + k])
        out.append(part^)
        at += groups[i]
    return out^


def _flat(a: OptArrays) -> List[Float32]:
    var out = List[Float32]()
    for j in range(a.count()):  # small-loop(a few tensors)
        for k in range(len(a.params[j])):  # small-loop(a tensor's values)
            out.append(a.params[j][k])
    return out^


def _adam_run(name: String, weight_decay: Float64, groups: List[Int]) raises -> List[Float32]:
    var h = opt_new(name, _adam_kw(name, weight_decay))
    var arrays = _adam_arrays(groups)
    try:
        opt_bind(h, arrays, List[Int]())
        var gs = _adam_grads(groups)
        _ = opt_step(h, arrays, gs, -1.0)
    finally:
        pb_free(h)
    return _flat(arrays)


def _sgd(momentum: Float64, p: List[Float32]) raises -> Int:
    """An SGD with lr 0.5 and `momentum`, bound to one tensor p (freed on a refused bind)."""
    var kw = kw_float("lr", 0.5)
    kw.put_float("momentum", momentum)
    var h = opt_new(String("SGD"), kw)
    var arrays = OptArrays()
    arrays.add(p, ints1(len(p)))
    try:
        opt_bind(h, arrays, List[Int]())
    except error:
        pb_free(h)
        raise error^
    return h


def _sgd_step(h: Int, p: List[Float32]) raises -> List[Float32]:
    """One step of g = [0.5, 0.25] from params p: the new params."""
    var arrays = OptArrays()
    arrays.add(p, ints1(len(p)))
    var g: List[List[Float32]] = [[0.5, 0.25]]
    _ = opt_step(h, arrays, g, -1.0)
    return arrays.params[0].copy()


def check_adam_sgd() raises:
    """test_training_surface arm_adam (794), arm_adamw (795), arm_sgd (799), arm_split (800), arm_state (801)."""
    # 794: one Adam step against the hand-computed answer (adam_reference: p, m, v written out), t one-based, no
    # clip reported, the gradient untouched without a clip
    var h = opt_new(String("Adam"), _adam_kw(String("Adam"), 0.0))
    try:
        var sizes: List[Int] = [3, 1]
        var arrays = _adam_arrays(sizes)
        opt_bind(h, arrays, List[Int]())
        var gs = _adam_grads(sizes)
        var norm = opt_step(h, arrays, gs, -1.0)
        require(len(norm) == 0 or (len(norm) == 1 and not (norm[0] == norm[0] and norm[0] >= 0.0)),
                "step() with no max_norm reported a norm")
        require(Int(pb_attr(h, String("t"))[0]) == 1, "Adam's t is not 1 after the first step")
        var want_p: List[Float32] = [0.75, -1.625, 0.0625, -1.0]
        require(same_bytes(bytes_of_f32(_flat(arrays)), bytes_of_f32(want_p)), "Adam's step differs from p")
        require(same64(pb_attr(h, String("exp_avg")), fl(1.0, -3.0, 7.0, 1.0)), "exp_avg is not m")
        require(same64(pb_attr(h, String("exp_avg_sq")), fl(1.0, 9.0, 49.0, 1.0)), "exp_avg_sq is not v")
        var want_g = _adam_grads(sizes)
        require(same_bytes(bytes_of_f32(gs[0]), bytes_of_f32(want_g[0])) and
                same_bytes(bytes_of_f32(gs[1]), bytes_of_f32(want_g[1])), "the gradient moved with the clip off")
    finally:
        pb_free(h)
    # 795: AdamW == Adam at weight_decay 0, != at 0.25
    var g31: List[Int] = [3, 1]
    require(same_bytes(bytes_of_f32(_adam_run(String("AdamW"), 0.0, g31)), bytes_of_f32(_adam_run(String("Adam"), 0.0, g31))),
            "AdamW differs from Adam at weight_decay 0")
    require(not same_bytes(bytes_of_f32(_adam_run(String("AdamW"), 0.25, g31)),
                           bytes_of_f32(_adam_run(String("Adam"), 0.25, g31))),
            "AdamW equals Adam at weight_decay 0.25 (the kind never reached the kernel)")
    # 800: the same flat model regrouped gives the same Adam step
    var base = bytes_of_f32(_adam_run(String("Adam"), 0.0, g31))
    var splits: List[List[Int]] = [[4], [1, 1, 1, 1], [2, 2], [1, 3]]
    for i in range(len(splits)):  # small-loop(4 groupings)
        require(same_bytes(bytes_of_f32(_adam_run(String("Adam"), 0.0, splits[i])), base),
                "grouping " + String(i) + " gives another Adam step")
    # 799: SGD p - lr g; momentum: buf_initialized 0 then 1, step 1 copies g, step 2 the recurrence
    var p0: List[Float32] = [1.0, -2.0]
    var plain = _sgd(0.0, p0)
    var mom = _sgd(0.5, p0)
    try:
        require(same_bytes(bytes_of_f32(_sgd_step(plain, p0)), bytes_of_f32(_f2(Float32(0.75), Float32(-2.125)))),
                "SGD momentum 0 is not p - lr g")
        var before = attr_or_empty(mom, String("buf_initialized"))
        require(len(before) == 0 or Int(before[0]) == 0, "buf_initialized does not start at 0")
        var p1 = _sgd_step(mom, p0)
        require(Int(pb_attr(mom, String("buf_initialized"))[0]) == 1, "buf_initialized did not come back as 1")
        require(same64(pb_attr(mom, String("exp_avg")), fl(0.5, 0.25)), "step 1 did not copy g")
        _ = _sgd_step(mom, p1)
        require(same64(pb_attr(mom, String("exp_avg")), fl(0.75, 0.375)), "step 2 is not the recurrence")
    finally:
        pb_free(plain)
        pb_free(mom)
    # 801: a state_dict round trip takes the same second step; the started momentum buffer is in it (lane w655, task
    # O: torch's layout, state[0]['momentum_buffer'], was the flat buf_initialized word); without it, elsewhere
    var a = _sgd(0.5, p0)
    var b = 0
    var c = 0
    try:
        var after1 = _sgd_step(a, p0)
        var saved = state_fields(a)
        var straight = _sgd_step(a, after1)
        require(field_at(saved, String("state.0.momentum_buffer")) >= 0,
                "state_dict does not carry state[0]['momentum_buffer'] after a step with momentum")
        b = _sgd(0.5, after1)
        accepted(opt_load_state_refusal(b, saved), "SGD load_state_dict")
        require(same_bytes(bytes_of_f32(_sgd_step(b, after1)), bytes_of_f32(straight)),
                "a resumed SGD takes another second step")
        c = _sgd(0.5, after1)
        require(not same_bytes(bytes_of_f32(_sgd_step(c, after1)), bytes_of_f32(straight)),
                "an SGD that did not load the state lands on the same step")
    finally:
        var held: List[Int] = [a, b, c]
        free_all(held)


# ---------------------------------------------------------------------------------------------------------- clip, loss


def _clip_block() -> Block:
    """The three tensors [3, 4], [12, 0, 0], [84]: the two-level norm sqrt(5^2 + 12^2 + 84^2) = 85 exactly."""
    var block = Block()
    block.f32(_f2(Float32(3.0), Float32(4.0)), ints1(2))
    var t1: List[Float32] = [12.0, 0.0, 0.0]
    block.f32(t1, ints1(3))
    block.f32(List[Float32](length=1, fill=Float32(84.0)), ints1(1))
    return block^


def _clip_values() -> List[Float32]:
    var v: List[Float32] = [3.0, 4.0, 12.0, 0.0, 0.0, 84.0]
    return v^


def _block_values(block: Block) -> List[Float32]:
    var out = List[Float32]()
    for j in range(block.count()):  # small-loop(3 tensors)
        var v = f32_words(block.bytes[j])
        for k in range(len(v)):  # small-loop(a tensor's values)
            out.append(v[k])
    return out^


def _grads_keys(n: Int) -> List[String]:
    return List[String](length=n, fill=String("grads"))


def check_clip_loss() raises:
    """test_training_surface arm_clip (796) and arm_lossgrad (797)."""
    var coef = Float32(8.5) / Float32(85.0)
    var scaled = List[Float32]()
    var raw = _clip_values()
    for i in range(6):  # small-loop(6 values)
        scaled.append(coef * raw[i])
    # clip_grad_norm_(grads, 8.5): 85.0, scaled in place; 170: 85.0 and untouched
    var b1 = _clip_block()
    var r1 = fn_call(String("clip_grad_norm_"), kw_float("max_norm", 8.5), _grads_keys(3), b1)
    require(Float32(field_values(r1, String("total_norm"))[0]) == Float32(85.0), "the two-level norm is not 85.0")
    require(same_bytes(bytes_of_f32(_block_values(b1)), bytes_of_f32(scaled)),
            "clip_grad_norm_ did not scale the gradients in place by 8.5 / 85")
    # lane w642 (PyTorch alignment N4): torch's default error_if_nonfinite=False over an infinite gradient: the total
    # norm inf is returned and the gradients scaled by clamp(1 / (inf + 1e-6), max=1) = 0, worked by hand from torch
    # 2.14.1 nn/utils/clip_grad.py:164-168: inf * 0 = NaN, 1 * 0 = 0 (no error)
    var bn = Block()
    var nonfinite: List[Float32] = [inf[DType.float32](), 1.0]
    bn.f32(nonfinite, ints1(2))
    var rn = fn_call(String("clip_grad_norm_"), kw_float("max_norm", 1.0), _grads_keys(1), bn)
    var norm_n = field_values(rn, String("total_norm"))[0]
    require(norm_n > 1e308, "error_if_nonfinite=False did not return the infinite total norm")
    var scaled_n = _block_values(bn)
    require(scaled_n[0] != scaled_n[0] and scaled_n[1] == Float32(0.0),
            "error_if_nonfinite=False did not scale [inf, 1] by 0 to [nan, 0], as torch")
    var b2 = _clip_block()
    var r2 = fn_call(String("clip_grad_norm_"), kw_float("max_norm", 170.0), _grads_keys(3), b2)
    require(Float32(field_values(r2, String("total_norm"))[0]) == Float32(85.0), "the reported norm is not pre-clip")
    require(same_bytes(bytes_of_f32(_block_values(b2)), bytes_of_f32(raw)), "a clamped coefficient moved a gradient")
    # lane w3-audit: float64 grads (cast once to float32 at admission) under max_norm are left bit-for-bit as given,
    # as torch leaves them (0.1 and 0.2 are not float32 values: a write-back of the float32 copy would round them);
    # over max_norm they are written back scaled (each value below its float64 original)
    var given: List[Float64] = [0.1, 0.2, 0.3]
    var given_bytes = List[UInt8](length=8 * len(given), fill=UInt8(0))
    var gp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(given_bytes.unsafe_ptr()))
    for i in range(len(given)):  # small-loop(3 fixture values)
        gp[i] = given[i]
    var b3 = Block()
    b3.raw(given_bytes, MEMBER_F64, ints1(3))
    _ = fn_call(String("clip_grad_norm_"), kw_float("max_norm", 1.0), _grads_keys(1), b3)
    require(same_bytes(b3.bytes[0], given_bytes), "clip_grad_norm_ under max_norm changed float64 gradients' bits")
    var b4 = Block()
    b4.raw(given_bytes, MEMBER_F64, ints1(3))
    _ = fn_call(String("clip_grad_norm_"), kw_float("max_norm", 0.1), _grads_keys(1), b4)
    var sp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(b4.bytes[0].unsafe_ptr()))
    for i in range(len(given)):  # small-loop(3 fixture values)
        require(sp[i] < given[i] and sp[i] > 0.0, "clip_grad_norm_ over max_norm did not scale float64 gradients back")
    _ = len(b4.bytes)
    # SGD(zeros, lr 0).step(gs, max_norm=8.5): the same norm, clip_coef_ < 1, the caller's gradients scaled
    var h = opt_new(String("SGD"), kw_float("lr", 0.0))
    try:
        var arrays = OptArrays()
        arrays.add(_zeros(2), ints1(2))
        arrays.add(_zeros(3), ints1(3))
        arrays.add(_zeros(1), ints1(1))
        opt_bind(h, arrays, List[Int]())
        var gs: List[List[Float32]] = [[3.0, 4.0], [12.0, 0.0, 0.0], [84.0]]
        var norm = opt_step(h, arrays, gs, 8.5)
        require(len(norm) == 1 and Float32(norm[0]) == Float32(85.0), "step(max_norm=8.5) did not report 85.0")
        var coef_seen = pb_attr(h, String("clip_coef_"))
        require(len(coef_seen) == 1 and coef_seen[0] >= 0.0 and coef_seen[0] < 1.0, "clip_coef_ is not below 1")
        var flat = List[Float32]()
        for j in range(3):  # small-loop(3 tensors)
            for k in range(len(gs[j])):  # small-loop(a tensor's values)
                flat.append(gs[j][k])
        require(same_bytes(bytes_of_f32(flat), bytes_of_f32(scaled)), "step did not scale the caller's gradients")
    finally:
        pb_free(h)
    # 797: cross_entropy over uniform logits (3, 4) 0.5 and targets [1, -100, 3]: dl = 0.125, -0.375 at the target,
    # the ignored row +0.0 stored (loss_grad_reference)
    var logits = List[Float32](length=12, fill=Float32(0.5))
    var targets: List[Int] = [1, -100, 3]
    var lk: List[String] = ["input", "target"]  # torch's names since lane w601
    var cb = Block()
    cb.f32(logits, ints2(3, 4))
    cb.i64(targets, ints1(3))
    var r = fn_call(String("cross_entropy"), kw_bool("return_grad", True), lk, cb)
    var at = field_at(r, String("dlogits"))
    require(at >= 0 and r[at].rows == 3 and r[at].cols == 4, "dlogits is not (3, 4)")
    var want = List[Float32](length=12, fill=Float32(0.125))
    want[1] = Float32(-0.375)
    want[11] = Float32(-0.375)
    for k in range(4, 8):  # small-loop(the ignored row)
        want[k] = Float32(0.0)
    require(same_bytes(r[at].data, bytes_of_f32(want)), "dlogits differs from the closed form")
    var mean = field_values(r, String("loss"))[0]
    var nb = Block()
    nb.f32(logits, ints2(3, 4))
    nb.i64(targets, ints1(3))
    var per_row = field_values(fn_call(String("cross_entropy"), kw_text("reduction", "none"), lk, nb), String("loss"))
    require(len(per_row) == 3, "reduction='none' is not (3,)")
    require(same_bytes(bytes_of_f32(List[Float32](length=1, fill=Float32(per_row[1]))),
                       bytes_of_f32(List[Float32](length=1, fill=Float32(0.0)))), "the ignored row is not +0.0")
    var sb = Block()
    sb.f32(logits, ints2(3, 4))
    sb.i64(targets, ints1(3))
    var total = field_values(fn_call(String("cross_entropy"), kw_text("reduction", "sum"), lk, sb), String("loss"))[0]
    require(Float32(total * 0.5) == Float32(mean), "mean is not sum / 2")
    var log4 = log(Float64(4.0))  # reference: log(V) of a uniform row (arm_lossvalue, a tolerance, not bits)
    require(mean - log4 < 1e-5 and log4 - mean < 1e-5, "a uniform row's mean loss is not log(4)")
    var tilted = List[Float32](capacity=12)
    var rows: List[Float32] = [1.0, 2.0, -1.0]
    for i in range(3):  # small-loop(3 rows)
        for v in range(4):  # small-loop(4 classes)
            tilted.append(Float32(v) * rows[i])
    var pb = Block()
    pb.f32(tilted, ints2(3, 4))
    pb.i64(targets, ints1(3))
    var plain = field_values(fn_call(String("cross_entropy"), Kw(), lk, pb), String("loss"))[0]
    var qb = Block()
    qb.f32(tilted, ints2(3, 4))
    qb.i64(targets, ints1(3))
    var smoothed = field_values(fn_call(String("cross_entropy"), kw_float("label_smoothing", 0.25), lk, qb),
                                String("loss"))[0]
    var gap = smoothed - plain
    require(gap > 1e-3 or gap < -1e-3, "label_smoothing did not reach the kernel")


# ---------------------------------------------------------------------------------------------------------- refusals


def _made_refusal(name: String, kw: Kw, arrays: OptArrays) raises -> String:
    """`<name>(params, **kw)`: the construction's or bind's refusal words."""
    var h = 0
    try:
        h = pb_new(name, kw)
    except error:
        return String(error)
    var said = String("")
    try:
        said = opt_bind_refusal(h, arrays, List[Int]())
    finally:
        pb_free(h)
    return said^


def _arr(values: List[Float32]) -> OptArrays:
    var a = OptArrays()
    a.add(values, ints1(len(values)))
    return a^


def _amsgrad_two_steps() raises:
    """Adam(amsgrad=True), refused in `identical` before lane w1047 and served in both modes since: lr 0.5, betas
    (0, 0.5), eps 0, p = 1, the gradients 4 and 1 (torch/optim/adam.py by hand). Step 1: v = 8, the denominator
    sqrt(8 / 0.5) = 4, p = 1 - 0.5 * 4 / 4 = 0.5. Step 2: v = 4.5 under the kept maximum 8, the denominator
    sqrt(8 / 0.75) = 3.2659863, p = 0.5 - 0.5 / 3.2659863 = 0.3469069 (without the maximum 0.2958759)."""
    var kw = kw_float("lr", 0.5)
    put_floats(kw, "betas", fl(0.0, 0.5))
    kw.put_float("eps", 0.0)
    kw.put_bool("amsgrad", True)
    var h = opt_new(String("Adam"), kw)
    try:
        var arrays = _arr(List[Float32](length=1, fill=Float32(1.0)))
        opt_bind(h, arrays, List[Int]())
        var first: List[List[Float32]] = [[4.0]]
        _ = opt_step(h, arrays, first, -1.0)
        require(abs(arrays.params[0][0] - Float32(0.5)) < Float32(1e-6), "amsgrad's first step is not to 0.5")
        var second: List[List[Float32]] = [[1.0]]
        _ = opt_step(h, arrays, second, -1.0)
        require(abs(arrays.params[0][0] - Float32(0.3469069)) < Float32(1e-6),
                "amsgrad's second step is to " + String(arrays.params[0][0]) + ", not 0.3469069")
    finally:
        pb_free(h)


def _norm_types() raises:
    """clip_grad_norm_'s norm_type, any number since lane w1047 (was 2 alone): infinity is the largest |g|, 4 of
    [1, -4, 2, 0], so max_norm 1 scales by 1 / (4 + 1e-6): [0.25, -1, 0.5, 0] within 1e-6. NaN is refused."""
    var kw = kw_float("max_norm", 1.0)
    kw.put_float("norm_type", inf[DType.float64]())
    var given: List[Float32] = [1.0, -4.0, 2.0, 0.0]
    var block = Block()
    block.f32(given, ints1(4))
    var r = fn_call(String("clip_grad_norm_"), kw, _grads_keys(1), block)
    require(field_values(r, String("total_norm"))[0] == 4.0, "the infinity norm of [1, -4, 2, 0] is not 4")
    var want: List[Float32] = [0.25, -1.0, 0.5, 0.0]
    var scaled = _block_values(block)
    for k in range(4):  # small-loop(4 values)
        require(abs(scaled[k] - want[k]) < Float32(1e-6), "norm_type=inf scaled value " + String(k) + " to "
                + String(scaled[k]) + ", not " + String(want[k]))
    var bad = kw_float("max_norm", 1.0)
    bad.put_float("norm_type", nan[DType.float64]())
    var untouched = Block()
    untouched.f32(given, ints1(4))
    refused_with(fn_call_refusal(String("clip_grad_norm_"), bad, _grads_keys(1), untouched), "norm_type",
                 "norm_type=nan")


def _rows_own_gradient(logits: List[Float32], targets: List[Int]) raises:
    """cross_entropy(reduction='none', return_grad=True), refused before lane w1047: each row's gradient of its own loss,
    softmax - onehot. Uniform logits over 4 classes: 0.25, and -0.75 at the target; the ignored row 0."""
    var kw = kw_text("reduction", "none")
    kw.put_bool("return_grad", True)
    var keys: List[String] = ["input", "target"]
    var block = Block()
    block.f32(logits, ints2(3, 4))
    block.i64(targets, ints1(3))
    var r = fn_call(String("cross_entropy"), kw, keys, block)
    require(len(field_values(r, String("loss"))) == 3, "reduction='none' with return_grad has not one loss a row")
    var got = field_values(r, String("dlogits"))
    require(len(got) == 12, "reduction='none' dlogits is not (3, 4)")
    for i in range(3):  # small-loop(3 rows)
        for v in range(4):  # small-loop(4 classes)
            var want = 0.0 if targets[i] < 0 else (-0.75 if targets[i] == v else 0.25)
            require(got[4 * i + v] == want, "dlogits of row " + String(i) + " class " + String(v) + " is "
                    + String(got[4 * i + v]) + ", not " + String(want))


def check_refusals() raises:
    """test_training_surface arm_refusals (798), and by value the three it refused that are served since: amsgrad=True,
    norm_type=inf, reduction='none' with return_grad."""
    var p = _arr(_zeros(4))
    refused_with(_made_refusal(String("SGD"), kw_bool("nesterov", True), p), "nesterov=True needs momentum",
                 "SGD nesterov without momentum")
    var nd = kw_float("momentum", 0.9)
    nd.put_float("dampening", 0.1)
    nd.put_bool("nesterov", True)
    refused_with(_made_refusal(String("SGD"), nd, p), "nesterov=True needs momentum", "SGD nesterov with dampening")
    _amsgrad_two_steps()
    # audit lane w676 (task O): foreach=True is refused in words (lane w655 accepted and ignored it: a parameter is
    # honoured or refused, AGENTS.md "Parameters are what people expect"); differentiable=True is refused in the
    # corrected words
    refused_with(_made_refusal(String("Adam"), kw_bool("foreach", True), p), "foreach= is refused", "Adam(foreach=True)")
    refused_with(_made_refusal(String("Adam"), kw_bool("differentiable", True), p), "not recorded on an autograd tape",
                 "Adam(differentiable=True)")
    refused_with(_made_refusal(String("Adam"), kw_float("learning_rate", 1.0), p), "unexpected keyword",
                 "Adam(learning_rate=)")
    # dropout= / distributed= are refused by name in the old door's words (core/schema/nn_optim.json Adam, the old
    # test_training_surface.py:450-457 NotImplementedError texts), no longer an unexpected keyword
    refused_with(_made_refusal(String("Adam"), kw_float("dropout", 0.1), p), "dropout is not an optimizer option",
                 "Adam(dropout=)")
    refused_with(_made_refusal(String("Adam"), kw_bool("distributed", True), p), "average the replicas' gradients with step_all_reduce",
                 "Adam(distributed=)")
    # a float64 parameter is refused, not cast, by both registries (float16 and bfloat16 ones are stepped:
    # checks/native_tests/half_optim_check.mojo)
    var dtypes: List[Int] = [MEMBER_F64, MEMBER_F64]
    var kinds: List[String] = ["Adafactor", "Adam"]
    var words: List[String] = ["float32", "pass float32 arrays"]
    for d in range(2):  # small-loop(2 optimizers)
        var hd = opt_new(kinds[d], Kw())
        try:
            var bd = Block()
            bd.raw(List[UInt8](length=8 * 4, fill=UInt8(0)), dtypes[d], ints1(4))
            var none = List[Float32]()
            var said = String("")
            try:
                _ = pc_call(hd, String("bind_params"), none, 0, 0, 0, Kw(), bd)
            except error:
                said = String(error)
            refused_with(said, words[d], "a parameter of dtype word " + String(dtypes[d]))
        finally:
            pb_free(hd)
    # an empty tensor is refused, never skipped: the words name the tensor and its shape and say what to do (they said
    # "REFUSED and not skipped -- the clip would fold a zero-length GEMM" until 5a4353da5a)
    refused_with(_made_refusal(String("Adam"), Kw(), _arr(List[Float32]())),
                 "params[0] is empty, shape (0,); leave empty tensors out of the list", "an empty tensor")
    # an optimizer made without parameters is the form Sequential.configure takes (lane w650); its first step refuses
    var none = OptArrays()
    var bare = opt_new(String("Adam"), Kw())
    try:
        accepted(opt_bind_refusal(bare, none, List[Int]()), "Adam() without parameters")
        var gb: List[List[Float32]] = [_zeros(4)]
        refused_with(opt_step_refusal(bare, none, gb, -1.0), "is empty", "a step over an empty registry")
    finally:
        pb_free(bare)
    var h = opt_new(String("Adam"), Kw())
    try:
        var arrays = _arr(_zeros(4))
        opt_bind(h, arrays, List[Int]())
        var g0: List[List[Float32]] = [_zeros(4)]
        refused_with(opt_step_refusal(h, arrays, g0, 0.0), "max_norm must be > 0 or None", "step(max_norm=0)")
        var two: List[List[Float32]] = [_zeros(2), _zeros(2)]
        refused_with(opt_step_refusal(h, arrays, two, -1.0), "gradients for", "two gradients for one tensor")
        var inf_g = _zeros(4)
        inf_g[2] = inf[DType.float32]()
        var gi: List[List[Float32]] = [inf_g^]
        refused_with(opt_step_refusal(h, arrays, gi, -1.0), "REFUSED", "a non-finite gradient")
    finally:
        pb_free(h)
    _norm_types()
    # lane w642 (N4): error_if_nonfinite=False is served (torch's default); True refuses a non-finite total norm
    var ek = kw_float("max_norm", 1.0)
    ek.put_bool("error_if_nonfinite", True)
    var eb = Block()
    var inf_clip = _zeros(4)
    inf_clip[1] = inf[DType.float32]()
    eb.f32(inf_clip, ints1(4))
    refused_with(fn_call_refusal(String("clip_grad_norm_"), ek, _grads_keys(1), eb), "total_norm",
                 "error_if_nonfinite=True on an infinite gradient")
    var zb = Block()
    zb.f32(_zeros(4), ints1(4))
    refused_with(fn_call_refusal(String("clip_grad_norm_"), kw_float("max_norm", 0.0), _grads_keys(1), zb),
                 "max_norm must be > 0", "clip max_norm 0")
    var lk: List[String] = ["input", "target"]  # torch's names since lane w601
    var logits = List[Float32](length=12, fill=Float32(0.5))
    var targets: List[Int] = [1, -100, 3]
    _rows_own_gradient(logits, targets)
    var b2 = Block()
    b2.f32(logits, ints2(3, 4))
    b2.i64(targets, ints1(3))
    # lane nn-gaps2 made the gap a refusal by name in the old door's words (core/schema/functions/nn_training_top.json
    # size_average refuse_text), not the schema reader's unexpected-keyword text this row was written for
    refused_with(fn_call_refusal(String("cross_entropy"), kw_bool("size_average", True), lk, b2),
                 "size_average= is not supported", "cross_entropy(size_average=)")
    var b3 = Block()
    b3.f32(logits, ints2(3, 4))
    b3.i64(targets, ints1(3))
    refused_with(fn_call_refusal(String("cross_entropy"), kw_text("reduction", "avg"), lk, b3), "reduction",
                 "reduction='avg'")
    var b4 = Block()
    b4.f32(logits, ints2(3, 4))
    b4.i64(List[Int](length=12, fill=0), ints2(3, 4))
    refused_with(fn_call_refusal(String("cross_entropy"), Kw(), lk, b4), "", "2-D targets")
    var b5 = Block()
    b5.f32(logits, ints2(3, 4))
    var bad: List[Int] = [0, 9, 1]
    b5.i64(bad, ints1(3))
    refused_with(fn_call_refusal(String("cross_entropy"), Kw(), lk, b5), "neither a class index in [0, 4)",
                 "a target outside [0, 4)")  # (c0f90bfaa9: the Session's body and words)
    var nan_logits = logits.copy()
    # lane w690: lane w601a passes a non-finite logit through, as torch's F.cross_entropy (docs/MIGRATION_0.9.2.md
    # "NaN or infinite logits refused" -> "a NaN logit gives a NaN loss"): the mean over the kept rows is NaN. The NaN
    # is in row 0, a KEPT row (target 1; was flat index 6, row 1, whose target -100 torch skips: a finite mean)
    nan_logits[2] = nan[DType.float32]()
    var b6 = Block()
    b6.f32(nan_logits, ints2(3, 4))
    b6.i64(targets, ints1(3))
    var nan_loss = field_values(fn_call(String("cross_entropy"), Kw(), lk, b6), String("loss"))
    require(len(nan_loss) == 1 and isnan(nan_loss[0]), "a NaN logit's mean cross-entropy is not NaN")


# ---------------------------------------------------------------------------------------------------------- schedules


def _sgd_bound(lr: Float64, arrays: OptArrays) raises -> Int:
    """SGD(params, lr=lr) bound to `arrays` (the optimizer a schedule below is made over: one parameter group)."""
    var h = opt_new(String("SGD"), kw_float("lr", lr))
    opt_bind(h, arrays, List[Int]())
    return h


def _sched_over(name: String, opt: Int, sk: Kw) raises -> Int:
    """`<name>(opt, **sk)` (lane w690: lane w662's schedules take their optimizer first, as torch's
    `StepLR(optimizer, step_size, gamma)`, and read the base rate from its groups' lr: no base_lr / peak_lr, no
    device). The schedule holds `opt` while it lives (core/schema/nn_schedule.json "fitted": "keep")."""
    var kw = Kw()
    put_handle(kw, "optimizer", opt)
    for i in range(len(sk.keys)):  # small-loop(a few keywords)
        kw.keys.append(sk.keys[i])
        kw.values.append(sk.values[i].copy())
    return pb_new(name, kw)


def _lr_at(h: Int, t: Int) raises -> Float64:
    return field_values(call0(h, String("lr_at"), kw_int("t", t)), String("lr"))[0]


def check_schedules() raises:
    """test_x_sequence_sched (1000, 999). (lane w690: test_vdf_tail_d_device 988 / 989, a schedule's config()
    carrying device and from_config without one, left with lane w662's schedules, which have no device, config() or
    from_config (docs/MIGRATION_0.9.2.md "a schedule named its own rate"); their state_dict / load_state_dict round
    trip is src/capi/tests/member_cases_w662.json's.)"""
    # 1000: lr_at(t) is a float32 value; lr_values(4) == lr_at(1 .. 4) (lane w690: each schedule over an SGD whose lr
    # is the old base rate)
    var one = _arr(List[Float32](length=4, fill=Float32(1.0)))
    var opts = List[Int]()
    var made = List[Int]()
    try:
        opts.append(_sgd_bound(0.1, one))
        opts.append(_sgd_bound(0.05, one))
        opts.append(_sgd_bound(0.2, one))
        var sk = kw_int("step_size", 7)
        sk.put_float("gamma", 0.5)
        made.append(_sched_over(String("StepLR"), opts[0], sk))
        made.append(_sched_over(String("ExponentialLR"), opts[1], kw_float("gamma", 0.9)))
        var ok = kw_float("max_lr", 0.2)
        ok.put_int("total_steps", 40)
        # explicit: the default changed in 0.9.2 (was no momentum cycling; cycle_momentum=True cycles SGD's momentum)
        ok.put_bool("cycle_momentum", False)
        made.append(_sched_over(String("OneCycleLR"), opts[2], ok))
        for i in range(3):  # small-loop(3 schedules)
            var v = _lr_at(made[i], 3)
            require(Float64(Float32(v)) == v, "lr_at(3) is not a float32 value")
            var values = field_values(call0(made[i], String("lr_values"), kw_int("n", 4)), String("values"))
            require(len(values) == 4, "lr_values(4) is not four values")
            for t in range(4):  # small-loop(4 steps)
                require(values[t] == _lr_at(made[i], t + 1), "lr_values differs from lr_at at " + String(t + 1))
    finally:
        free_all(made)
        free_all(opts)
    # 999: a schedule drives Adamax's learning rate (lane w690: lane w662's form, ExponentialLR(opt, gamma=0.5) stepped
    # after each optimizer step, for the removed `opt.lr_schedule = schedule`): after 3 steps the rate Adamax steps
    # with is lr_at(4) of the same schedule over another optimizer of lr 1e-2 (lr_at(t): the rate after t - 1 calls
    # of step()), compared as float32 (lr_at is computed in float32; step() is torch's recursive form on the group's
    # lr); the schedule's get_last_lr is the rate it wrote
    var opt = 0
    var ref_opt = 0
    var sched = 0
    var ref_s = 0
    var arrays = _arr(List[Float32](length=4, fill=Float32(1.0)))
    try:
        opt = opt_new(String("Adamax"), kw_float("lr", 1e-2))
        opt_bind(opt, arrays, List[Int]())
        ref_opt = _sgd_bound(1e-2, one)
        sched = _sched_over(String("ExponentialLR"), opt, kw_float("gamma", 0.5))
        ref_s = _sched_over(String("ExponentialLR"), ref_opt, kw_float("gamma", 0.5))
        for _ in range(3):  # small-loop(3 steps)
            var g: List[List[Float32]] = [List[Float32](length=4, fill=Float32(1.0))]
            _ = opt_step(opt, arrays, g, -1.0)
            _ = call0(sched, String("step"), Kw())
        var lr = pb_attr(opt, String("lr"))[0]
        require(Float32(lr) == Float32(_lr_at(ref_s, 4)), "Adamax's lr is not the schedule's lr_at(4)")
        require(field_values(call0(sched, String("get_last_lr"), Kw()), String("lrs"))[0] == lr,
                "the schedule's get_last_lr is not Adamax's lr")
    finally:
        var held: List[Int] = [sched, ref_s, opt, ref_opt]
        free_all(held)
    _ = one.count()  # (bound above; AGENTS.md part 6)
    _ = arrays.count()


def check_schedule_devices() raises:
    """test_vdf_sched_device (977 978 980) and test_vdf_tail_d_device (991 992), in lane w662's form (lane w690): a
    schedule has no device and is made over its optimizer (the removed `lr_schedule` keyword and `set_lr_schedule`
    carried the schedule-side / optimizer-side pairing these tests judged; docs/MIGRATION_0.9.2.md "a schedule named
    its own rate"), so what is left of them is judged: an optimizer's device='gpu' refused by the CPU library (977,
    980, 991), and a schedule made over a sided and over an unnamed optimizer of every class, stepping its rate into
    it (978, 992)."""
    var host = _column_host()  # (one question: was the compile-time MEMBER_ROUTE_COLUMN_HOST)
    var side = String("cpu") if host else String("gpu")
    var classes: List[String] = ["SGD", "Adam", "AdamW", "RMSprop", "Adagrad", "Lion", "Adamax", "NAdam", "LAMB",
                                 "Adafactor"]
    var w8 = _arr(_zeros(8))
    for i in range(len(classes)):  # small-loop(10 optimizers)
        if host:
            refused_with(pb_new_refusal(classes[i], kw_text("device", "gpu")), _GPU_ABSENT,
                         classes[i] + "(device='gpu') on the CPU library")
        var o = 0
        var u = 0
        var e1 = 0
        var e2 = 0
        try:
            o = pb_new(classes[i], kw_text("device", side))
            u = pb_new(classes[i], Kw())
            opt_bind(o, w8, List[Int]())
            opt_bind(u, w8, List[Int]())
            e1 = _sched_over(String("ExponentialLR"), o, kw_float("gamma", 0.5))
            var sk = kw_int("step_size", 1)
            sk.put_float("gamma", 0.5)
            e2 = _sched_over(String("StepLR"), u, sk)
            var before_o = pb_attr(o, String("lr"))[0]
            var before_u = pb_attr(u, String("lr"))[0]
            _ = call0(e1, String("step"), Kw())
            _ = call0(e2, String("step"), Kw())
            require(pb_attr(o, String("lr"))[0] == before_o * 0.5, "ExponentialLR over a '" + side + "' "
                    + classes[i] + " did not halve its lr")
            require(pb_attr(u, String("lr"))[0] == before_u * 0.5, "StepLR over an unnamed " + classes[i]
                    + " did not halve its lr")
        finally:
            var held: List[Int] = [e1, e2, o, u]
            free_all(held)
    _ = w8.count()  # (bound above; AGENTS.md part 6)


def _run(mut failures: Failures, name: String, which: Int):
    failures.ran += 1
    try:
        if which == 0:
            check_session_groups()
        elif which == 1:
            check_session_optimizer()
        elif which == 2:
            check_training_groups()
        elif which == 3:
            check_sequential_groups()
        elif which == 4:
            check_adam_sgd()
        elif which == 5:
            check_clip_loss()
        elif which == 6:
            check_refusals()
        elif which == 7:
            check_schedules()
        else:
            check_schedule_devices()
    except error:
        failures.note(name, error)


def run_checks() raises:
    var failures = Failures()
    var names: List[String] = ["session_groups", "session_optimizer", "training_groups", "sequential_groups",
                               "adam_sgd", "clip_loss", "refusals", "schedules", "schedule_devices"]
    for k in range(len(names)):  # small-loop(9 checks)
        _run(failures, names[k], k)
    failures.raise_if_any(String("parity_c optim"))
