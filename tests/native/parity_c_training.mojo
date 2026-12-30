# SPDX-License-Identifier: Apache-2.0
"""SEQUENTIAL'S COMPILE, LOSSES, OPTIMIZERS, SCHEDULES AND TRAINING STEPS AT THE CORE'S BOUNDARY (lane checks-c,
2026-12-09), from old tests with no successor check (parity-audit-E, verdict MISSING): test_sequential_losses,
test_sequential_loss2_boundary, test_sequential_optim_boundary, test_sequential_optim2_boundary,
test_sequential_train_step_boundary, test_sequential_train_steps_boundary and test_sequential_ctc (the checkpoint row).
The old tests are at 216b2387dc (bindings/mojolearn/tests/<file>.py); each check names its old test and takes its
expected values and `match=` words. A default the old test read from the private `_options` is checked here by its
behaviour: the default compile and the compile with PyTorch's value written out train the same bits. Driven by name
through checks/native_tests/parity_c_common.mojo.

  check_loss_fits_and_refusals    l1 / smooth_l1 / mse sum / huber fit finite; nll needs log-probabilities (a final
                                  softmax refused); the loss and reduction refusals; a checkpoint keeps the loss (a
                                  resumed fit of the loaded model trains the same bits)
  check_loss2                     ignore_index / multi_margin refusals; an ignore_index naming no present label trains
                                  the bits of none; multi_margin fits, predicts labels, and its two refusals; the loss
                                  words (ignore_index) survive a checkpoint
  check_optim_defaults            adagrad / lamb / rmsprop / momentum / nadam / adadelta and the schedules: the default
                                  compile trains the bits of PyTorch's values written out
  check_optim_refusals            the optimizer and schedule refusals in the old words (scale_fn as a Python callable
                                  and param_groups are not written: Python callable / list-of-dict forms)
  check_optim_fits                each optimizer / schedule / training word fits finite with optimizer_m_ / v_ of
                                  params_'s size; max_grad_norm None / 0 / a value; adafactor's step of a 4-D parameter;
                                  one_cycle past total_steps refused at fit; the training words survive a checkpoint
  check_train_step                train_step is fit's batch; loss_and_grads then apply_gradients is train_step;
                                  class indices; refusals; steps continue into fit; state_dict / checkpoint after
                                  steps; a recompiled optimizer starts afresh
  check_train_steps               train_steps is the train_step loop; reads after steps; evaluate changes nothing; fit
                                  resumes after steps; the digest; fields before training; refusals; class indices
  check_ctc_round_trip            a ctc model's checkpoint and export predict the same bits and resume the same words

Light: fixtures of at most 96 rows and a few epochs; serial.
"""
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw, Failures, pb_free, pb_attr, pb_attr_refusal, has_words, shown
from native.parity_c_common import (
    Block, seq_new, add_ok, add0, add_refusal, compile_ok, configure_sched_refusal, layers_of, names_are, state_dict,
    state_names, params_of, predict, predict_lengths, fit_y, fit_codes, fit_y_refusal, pc_fit, pc_fit_refusal,
    pc_call, kw_int, kw_float, kw_text, kw_bool, put_ints, put_floats, ints1, ints2, ints3, refused_with, accepted,
    all_finite, same64, same_ints, scratch_path, drop_file, save_model,
    load_model, grid, field_values, field_at, data_names, step_call, step_refusal, digest_of, attr_or_empty,
)
from native.parity_b_common import ResultArray
from checks.libm_ref import sqrt  # the reference math: libm (tools/identity_math_lint.py)


def _x(n: Int, d: Int) -> List[Float32]:
    return grid(n * d, 7, 13, 8)


def _y(n: Int) -> List[Float32]:
    var x = _x(n, 4)
    var y = List[Float32](length=n, fill=Float32(0))
    for i in range(n):  # small-loop(fixture)
        y[i] = Float32(0.6) * x[i * 4] - Float32(0.4) * x[i * 4 + 1] * x[i * 4 + 2]
    return y^


def _labels3(n: Int) -> List[Int32]:
    """argmax of the first three features (the old `_data` labels)."""
    var x = _x(n, 4)
    var out = List[Int32](length=n, fill=Int32(0))
    for i in range(n):  # small-loop(fixture)
        var best = 0
        for j in range(1, 3):  # small-loop(3 features)
            if x[i * 4 + j] > x[i * 4 + best]:
                best = j
        out[i] = Int32(best)
    return out^


def _mlp(hidden: Int, output_width: Int) raises -> Int:
    """Sequential().linear(hidden).tanh().linear(output_width)."""
    var m = seq_new(List[Int]())
    add_ok(m, "linear", kw_int("out_features",hidden))
    add0(m, "tanh")
    add_ok(m, "linear", kw_int("out_features",output_width))
    return m


struct Cfg(Copyable, Movable):
    """configure's objects by name (lane w655, task O: the object form of the old compile(loss=..., optimizer=...,
    lr=..., schedule=..., <options>)): each option is given to the object it belongs to, as PyTorch's: the loss's
    (reduction, beta, delta, ignore_index, ...) in `loss_kw`, the optimizer's (lr, momentum, betas, eps, ...) in
    `opt_kw`, the schedule's in `sched_kw` without its optimizer (`configure_sched_refusal` makes the schedule over
    the optimizer object, lane w662; the base rate is the optimizer's lr, OneCycleLR's max_lr and CyclicLR's
    base_lr / max_lr stay the schedule's), configure's own keywords (max_grad_norm, clip_grad_value, accumulation_steps,
    no_decay, ...) in `extra`. `loss`, `optimizer` and `schedule` are the old names or class names
    (tests/native/parity_c_common.mojo `configure_sched_refusal`); schedule "" is none."""
    var loss: String
    var loss_kw: Kw
    var optimizer: String
    var opt_kw: Kw
    var schedule: String
    var sched_kw: Kw
    var extra: Kw

    def __init__(out self, loss: String, optimizer: String, lr: Float64):
        self.loss = loss.copy()
        self.loss_kw = Kw()
        self.optimizer = optimizer.copy()
        self.opt_kw = kw_float("lr", lr)
        self.schedule = String("")
        self.sched_kw = Kw()
        self.extra = Kw()


def _configure_said(m: Int, cfg: Cfg) raises -> String:
    return configure_sched_refusal(m, cfg.loss, cfg.loss_kw, cfg.optimizer, cfg.opt_kw, cfg.schedule, cfg.sched_kw,
                                   cfg.extra)


def _compiled(cfg: Cfg, hidden: Int, output_width: Int) raises -> Int:
    var m = _mlp(hidden, output_width)
    var said = _configure_said(m, cfg)
    if said.byte_length() > 0:
        pb_free(m)
        raise Error("configure refused: " + said)
    return m


def _compile_said(cfg: Cfg) raises -> String:
    var m = _mlp(8, 1)
    try:
        return _configure_said(m, cfg)
    finally:
        pb_free(m)


def _fit_kw(epochs: Int, batch: Int, seed: Int, shuffle: Bool) -> Kw:
    var kw = kw_int("epochs", epochs)
    kw.put_int("batch_size", batch)
    kw.put_int("seed", seed)
    kw.put_bool("shuffle", shuffle)
    return kw^


def _fit_reg(m: Int, n: Int, epochs: Int, batch: Int, seed: Int) raises:
    var block = Block()
    pc_fit(m, _x(n, 4), n, 4, 1, _y(n), 1, List[Int32](), _fit_kw(epochs, batch, seed, True), block)


def _fit_cls(m: Int, n: Int, labels: List[Int32], epochs: Int, batch: Int, seed: Int) raises:
    var block = Block()
    pc_fit(m, _x(n, 4), n, 4, 1, List[Float32](), 0, labels, _fit_kw(epochs, batch, seed, True), block)


def _resume(m: Int, n: Int, epochs: Int) raises:
    var kw = kw_int("epochs", epochs)
    kw.put_bool("resume", True)
    var block = Block()
    pc_fit(m, _x(n, 4), n, 4, 1, _y(n), 1, List[Int32](), kw, block)


def _loss_kw(loss: String, optimizer: String, lr: Float64) -> Cfg:
    """configure(<loss `loss`>(), <optimizer `optimizer`>(lr=lr)); the caller adds the objects' own options."""
    return Cfg(loss, optimizer, lr)


def check_loss_fits_and_refusals() raises:
    """test_sequential_losses test_regression_losses_fit_finite (the shapes the old test parametrized),
    test_refusals_in_words, test_log_probability_losses_refuse_a_final_softmax and
    test_checkpoint_round_trip_keeps_the_loss."""
    var losses: List[String] = ["l1", "smooth_l1", "smooth_l1", "mse", "huber"]
    for c in range(len(losses)):  # small-loop(5 cases)
        var kw = _loss_kw(losses[c], "adam", 0.01)
        if c == 1:
            kw.loss_kw.put_float("beta", 0.5)
        elif c == 2:
            kw.loss_kw.put_float("beta", 0.0)
            kw.loss_kw.put_text("reduction", "sum")
        elif c == 3:
            kw.loss_kw.put_text("reduction", "sum")
        elif c == 4:
            kw.loss_kw.put_text("reduction", "sum")
            kw.loss_kw.put_float("delta", 0.5)  # HuberLoss(delta=), was compile's huber_delta
        var m = _compiled(kw, 6, 1)
        try:
            _fit_reg(m, 64, 5, 32, 1)
            var curve = pb_attr(m, String("loss_curve_"))
            require(len(curve) == 5 and all_finite(curve), losses[c] + ": loss_curve_ not 5 finite values")
            require(all_finite(params_of(m)) and all_finite(predict(m, _x(64, 4), 64, 4, 1)), losses[c] + " finite")
        finally:
            pb_free(m)
    var bad_red = _loss_kw("l1", "adam", 0.001)
    bad_red.loss_kw.put_text("reduction", "average")
    var bm = _loss_kw("l1", "adam", 0.001)
    bm.loss_kw.put_text("reduction", "batchmean")
    var beta = _loss_kw("smooth_l1", "adam", 0.001)
    beta.loss_kw.put_float("beta", -1.0)
    var pw = _loss_kw("bce_with_logits", "adam", 0.001)
    pw.loss_kw.put_float("pos_weight", 0.0)
    var cases: List[Cfg] = [bad_red^, bm^, beta^, pw^]
    var words: List[String] = ["reduction", "batchmean", "beta", "pos_weight"]
    for c in range(4):  # small-loop(4 cases)
        var said = String("")
        var m = _mlp(6, 1)
        try:
            said = _configure_said(m, cases[c])
            if said.byte_length() == 0:
                if c == 3:
                    var labels = List[Int32](length=64, fill=Int32(0))
                    var y = _y(64)
                    for i in range(64):  # small-loop(fixture)
                        labels[i] = Int32(1) if y[i] > Float32(0) else Int32(0)
                    var block = Block()
                    said = pc_fit_refusal(m, _x(64, 4), 64, 4, 1, List[Float32](), 0, labels, kw_int("epochs", 1), block)
                else:
                    said = fit_y_refusal(m, _x(64, 4), 64, 4, 1, _y(64), 1)
        finally:
            pb_free(m)
        refused_with(said, words[c], "loss refusal " + String(c))
    var sm = seq_new(List[Int]())
    try:
        add_ok(sm, "linear", kw_int("out_features",3))
        add0(sm, "softmax")
        compile_ok(sm, "nll", "adam", 0.001)
        var block = Block()
        refused_with(pc_fit_refusal(sm, _x(64, 4), 64, 4, 1, List[Float32](), 0, _labels3(64), kw_int("epochs", 1),
                                    block), "log-probabilities", "nll after a softmax")
    finally:
        pb_free(sm)
    for c in range(2):  # small-loop(2 losses)
        var kw = _loss_kw(String("smooth_l1") if c == 0 else String("l1"), "adam", 0.01)
        if c == 0:
            kw.loss_kw.put_float("beta", 0.25)
            kw.loss_kw.put_text("reduction", "sum")
        var m = _compiled(kw, 6, 1)
        var path = scratch_path("loss" + String(c) + ".ckpt")
        try:
            _fit_reg(m, 64, 2, 32, 6)
            save_model(m, path)
            var back = load_model(path)
            try:
                require(same64(predict(back, _x(64, 4), 64, 4, 1), predict(m, _x(64, 4), 64, 4, 1)),
                        "the loss checkpoint predicts other bits")
                _resume(m, 64, 1)
                _resume(back, 64, 1)
                require(same64(params_of(back), params_of(m)), "a resumed loaded model trains other bits")
                require(same64(pb_attr(back, String("loss_curve_")), pb_attr(m, String("loss_curve_"))),
                        "a resumed loaded model's loss curve differs")
            finally:
                pb_free(back)
        finally:
            pb_free(m)
            drop_file(path)


def check_loss2() raises:
    """test_sequential_loss2_boundary test_refusals_in_words, test_no_ignored_label_trains_the_words_of_before,
    test_multi_margin_fits_and_predicts_labels, test_multi_margin_refusals and test_loss_words_survive_a_checkpoint
    (the `_options` read of test_loss_words_stored_only_off_their_defaults is the Python private)."""
    var a = _loss_kw("cross_entropy", "adam", 0.001)
    a.loss_kw.put_float("ignore_index", 1.5)
    var b = _loss_kw("cross_entropy", "adam", 0.001)
    b.loss_kw.put_bool("ignore_index", True)
    var c3 = _loss_kw("multi_margin", "adam", 0.001)
    c3.loss_kw.put_int("p", 3)
    var c4 = _loss_kw("multi_margin", "adam", 0.001)
    c4.loss_kw.put_float("p", 1.5)
    var c6 = _loss_kw("multi_margin", "adam", 0.001)
    c6.loss_kw.put_float("p", 2.0)
    var c5 = _loss_kw("multi_margin", "adam", 0.001)
    c5.loss_kw.put_text("margin", "1")
    refused_with(_compile_said(a), "ignore_index must be an integer", "ignore_index=1.5")
    refused_with(_compile_said(b), "ignore_index must be an integer", "ignore_index=True")
    # the loss object's own refusals (83f3387c8a: nn.MultiMarginLoss is made before configure reads it;
    # autograd/sequential_loss_spec.mojo). p=3 is torch's text (torch/nn/modules/loss.py MultiMarginLoss.__init__)
    refused_with(_compile_said(c3), "MultiMarginLoss: only p == 1 and p == 2 supported", "multi_margin p=3")
    refused_with(_compile_said(c4), "MultiMarginLoss: only p == 1 and p == 2 supported", "multi_margin p=1.5")
    accepted(_compile_said(c6), "multi_margin p=2.0")  # torch compares the value: 2.0 is 2
    refused_with(_compile_said(c5), "TypeError: MultiMarginLoss: margin must be a real number",
                 "multi_margin margin='1'")
    var labels = _labels3(96)
    var plain = _compiled(_loss_kw("cross_entropy", "adam", 0.001), 8, 3)
    var eleven = _loss_kw("cross_entropy", "adam", 0.001)
    eleven.loss_kw.put_int("ignore_index", 11)
    var ignored = _compiled(eleven, 8, 3)
    try:
        _fit_cls(plain, 96, labels, 2, 32, 0)
        _fit_cls(ignored, 96, labels, 2, 32, 0)
        require(same64(params_of(plain), params_of(ignored)), "ignore_index=11 (no such label) trains other bits")
    finally:
        pb_free(plain)
        pb_free(ignored)
    for c in range(3):  # small-loop(3 cases)
        var kw = _loss_kw("multi_margin", "sgd", 0.05)
        if c == 1:
            kw.loss_kw.put_int("p", 2)
            kw.loss_kw.put_float("margin", 0.5)
        elif c == 2:
            kw.loss_kw.put_text("reduction", "sum")
        var m = _compiled(kw, 8, 3)
        try:
            _fit_cls(m, 96, labels, 2, 32, 0)
            require(all_finite(params_of(m)) and all_finite(pb_attr(m, String("loss_curve_"))), "multi_margin finite")
            var p = predict(m, _x(96, 4), 96, 4, 1)
            for i in range(len(p)):  # small-loop(96 rows)
                require(p[i] == 0.0 or p[i] == 1.0 or p[i] == 2.0, "multi_margin predicts a label outside {0, 1, 2}")
        finally:
            pb_free(m)
    var one = _compiled(_loss_kw("multi_margin", "adam", 0.001), 8, 1)
    try:
        var two = List[Int32](length=96, fill=Int32(0))
        for i in range(96):  # small-loop(fixture)
            two[i] = labels[i] % 2
        var block = Block()
        var said = pc_fit_refusal(one, _x(96, 4), 96, 4, 1, List[Float32](), 0, two, kw_int("epochs", 1), block)
        require(has_words(said, "outputs") or has_words(said, "classes"), "multi_margin on one output: " + said)
    finally:
        pb_free(one)
    var bmk = _loss_kw("multi_margin", "adam", 0.001)
    bmk.loss_kw.put_text("reduction", "batchmean")
    var bmm = _mlp(8, 3)
    try:
        var said = _configure_said(bmm, bmk)
        if said.byte_length() == 0:
            var block = Block()
            said = pc_fit_refusal(bmm, _x(96, 4), 96, 4, 1, List[Float32](), 0, labels, kw_int("epochs", 1), block)
        refused_with(said, "batchmean", "multi_margin batchmean")
    finally:
        pb_free(bmm)
    var y9 = labels.copy()
    for i in range(0, 96, 4):  # small-loop(fixture)
        y9[i] = Int32(9)
    var nk = _loss_kw("nll", "adam", 0.001)
    nk.loss_kw.put_int("ignore_index", 9)
    var nm = seq_new(List[Int]())
    var path = scratch_path("loss2.ckpt")
    try:
        add_ok(nm, "linear", kw_int("out_features",8))
        add0(nm, "tanh")
        add_ok(nm, "linear", kw_int("out_features",3))
        add_ok(nm, "log_softmax", Kw())
        accepted(_configure_said(nm, nk), "nll with ignore_index=9")
        _fit_cls(nm, 96, y9, 1, 32, 0)
        save_model(nm, path)
        var back = load_model(path)
        try:
            var kw = kw_int("epochs", 1)
            kw.put_bool("resume", True)
            var b1 = Block()
            pc_fit(nm, _x(96, 4), 96, 4, 1, List[Float32](), 0, y9, kw, b1)
            var b2 = Block()
            pc_fit(back, _x(96, 4), 96, 4, 1, List[Float32](), 0, y9, kw, b2)
            require(same64(params_of(back), params_of(nm)), "ignore_index did not survive the checkpoint")
        finally:
            pb_free(back)
    finally:
        pb_free(nm)
        drop_file(path)


def _same_training(a: Cfg, b: Cfg) raises -> Bool:
    """The two compiles train linear(8).tanh().linear(1) to the same bits (4 epochs, batch 32, seed 0)."""
    var ma = _compiled(a, 8, 1)
    var mb = _compiled(b, 8, 1)
    try:
        _fit_reg(ma, 64, 4, 32, 0)
        _fit_reg(mb, 64, 4, 32, 0)
        return same64(params_of(ma), params_of(mb))
    finally:
        pb_free(ma)
        pb_free(mb)


def check_optim_defaults() raises:
    """test_sequential_optim_boundary test_defaults_follow_pytorch and test_sequential_optim2_boundary
    test_defaults_follow_pytorch: each default trains the bits of PyTorch's value written out."""
    # lane w655 (task O): the object form; each default is the class's own, PyTorch's, written out on the twin
    var a = _opt("adagrad")
    var a2 = _opt("adagrad")
    a2.opt_kw.put_float("eps", 1e-10)
    a2.opt_kw.put_float("weight_decay", 0.0)
    require(_same_training(a, a2), "Adagrad's defaults are not eps 1e-10, weight_decay 0")
    var l = _opt("lamb")
    var l2 = _opt("lamb")
    l2.opt_kw.put_float("eps", 1e-6)
    l2.opt_kw.put_float("weight_decay", 0.01)
    l2.opt_kw.put_float("max_grad_norm", 1.0)
    require(_same_training(l, l2), "LAMB's defaults are not eps 1e-6, weight_decay 0.01, max_grad_norm 1")
    var r = _opt("rmsprop")
    var r2 = _opt("rmsprop")
    r2.opt_kw.put_float("alpha", 0.99)
    r2.opt_kw.put_float("momentum", 0.0)
    r2.opt_kw.put_float("eps", 1e-8)
    require(_same_training(r, r2), "RMSprop's defaults are not alpha 0.99, momentum 0, eps 1e-8")
    # (the old compile(optimizer='momentum') default 0.9 has no object form: optim.SGD's momentum is PyTorch's 0)
    var mo = _opt("sgd")
    var mo2 = _opt("sgd")
    mo2.opt_kw.put_float("momentum", 0.0)
    mo2.opt_kw.put_float("dampening", 0.0)
    require(_same_training(mo, mo2), "SGD's defaults are not momentum 0, dampening 0")
    var na = _opt("nadam")
    var na2 = _opt("nadam")
    na2.opt_kw.put_float("eps", 1e-8)
    na2.opt_kw.put_float("momentum_decay", 4e-3)
    na2.opt_kw.put_bool("decoupled_weight_decay", False)
    require(_same_training(na, na2), "NAdam's defaults are not eps 1e-8, momentum_decay 4e-3")
    var ad = _opt("adadelta")
    var ad2 = _opt("adadelta")
    ad2.opt_kw.put_float("eps", 1e-6)
    ad2.opt_kw.put_float("rho", 0.9)
    require(_same_training(ad, ad2), "Adadelta's defaults are not eps 1e-6, rho 0.9")
    var oc = _sched("OneCycleLR")
    oc.sched_kw.put_float("max_lr", 0.001)
    oc.sched_kw.put_int("total_steps", 10)
    oc.sched_kw.put_bool("cycle_momentum", False)
    var oc2 = _sched("OneCycleLR")
    oc2.sched_kw.put_float("max_lr", 0.001)
    oc2.sched_kw.put_int("total_steps", 10)
    oc2.sched_kw.put_bool("cycle_momentum", False)
    oc2.sched_kw.put_float("pct_start", 0.3)
    oc2.sched_kw.put_float("div_factor", 25.0)
    oc2.sched_kw.put_float("final_div_factor", 1e4)
    require(_same_training(oc, oc2), "OneCycleLR's defaults are not pct_start 0.3, div 25, final_div 1e4")
    var li = _sched("LinearLR")
    var li2 = _sched("LinearLR")
    li2.sched_kw.put_float("start_factor", 1.0 / 3.0)
    li2.sched_kw.put_float("end_factor", 1.0)
    li2.sched_kw.put_int("total_iters", 5)
    require(_same_training(li, li2), "LinearLR's defaults are not 1/3, 1, 5")
    var cf = _sched("ConstantLR")
    var cf2 = _sched("ConstantLR")
    cf2.sched_kw.put_float("factor", 1.0 / 3.0)
    cf2.sched_kw.put_int("total_iters", 5)
    require(_same_training(cf, cf2), "ConstantLR's defaults are not 1/3, 5")
    var rp = _sched("ReduceLROnPlateau")
    var rp2 = _sched("ReduceLROnPlateau")
    rp2.sched_kw.put_float("factor", 0.1)
    require(_same_training(rp, rp2), "ReduceLROnPlateau's factor is not 0.1")
    # lane w690: StepLR(optimizer, step_size, gamma) (lane w662): the base rate 0.001 is the optimizer's lr (`_sched`)
    var st = _sched("StepLR")
    st.sched_kw.put_int("step_size", 1)
    var st2 = _sched("StepLR")
    st2.sched_kw.put_int("step_size", 1)
    st2.sched_kw.put_float("gamma", 0.1)
    require(_same_training(st, st2), "StepLR's gamma is not 0.1")


def _opt(optimizer: String) -> Cfg:
    """configure(nn.MSELoss(), <optimizer `optimizer`>(lr=0.001)): the old compile's loss and rate defaults."""
    return Cfg(String("mse"), optimizer, 0.001)


def _sched(schedule: String) -> Cfg:
    """configure(nn.MSELoss(), optim.Adam(lr=0.001), <schedule class `schedule`>(...)); the caller gives its words."""
    var cfg = Cfg(String("mse"), String("adam"), 0.001)
    cfg.schedule = schedule.copy()
    return cfg^


def check_optim_refusals() raises:
    """test_sequential_optim_boundary test_refusals_in_words and test_sequential_optim2_boundary test_refusals_in_words
    (scale_fn as a Python callable and the param_groups rows are the Python callable / list-of-dict forms)."""
    # lane w655 (task O): the object form. A setting of the optimizer or the schedule is the object's own; a refusal
    # is the object's construction's (its own words) or configure's / the fit's admission's (the words of before).
    # The old 'optimizer must name a supported Sequential optimizer' and 'schedule must name ...' cases (names are
    # gone) are configure given another object: a loss as its optimizer, an optimizer as its scheduler.
    var kws = List[Cfg]()
    var words = List[String]()
    var k = _opt("rmsprop")
    k.opt_kw.put_float("alpha", 1.0)
    kws.append(k^)
    words.append("alpha must be in [0, 1)")
    k = _opt("adagrad")
    k.opt_kw.put_float("lr_decay", -1.0)
    kws.append(k^)
    words.append("lr_decay must be >= 0")
    k = _opt("lamb")
    put_floats(k.opt_kw, "betas", _pair(1.0, 0.999))
    kws.append(k^)
    words.append("betas must lie in [0, 1)")  # LAMB's construction (training/optim_member.mojo `_new`)
    k = _opt("MSELoss")
    k.opt_kw = Kw()  # (a loss made as configure's optimizer: no lr)
    kws.append(k^)
    words.append("optimizer takes an optimizer of mojolearn.optim")
    # lane w661: each refusal quoted as the product words it (core/member_schema.mojo `_missing_refuse`: "<Class>()
    # missing 1 required <kind> argument: '<name>'"; autograd/nn_optim.mojo the cosine spec's T_max;
    # training/schedule_spec_words.mojo schedule_milestones_words)
    kws.append(_sched("CosineAnnealingLR"))
    words.append("missing 1 required")  # CosineAnnealingLR's required T_max (its construction)
    kws.append(_sched("CosineAnnealingLR"))
    words.append("argument: 'T_max'")
    k = _sched("CosineAnnealingLR")
    k.sched_kw.put_float("T_max", 0.0)  # (2.5 is served: check_optim_fits)
    kws.append(k^)
    # (56336c0e7d: a schedule checks its own settings when it is made, before configure reads it; the texts below that
    # name a class, and torch's own, are training/schedule_member.mojo `_settings`')
    words.append("ValueError: CosineAnnealingLR: T_max must be a finite number other than 0")
    kws.append(_sched("CosineAnnealingWarmRestarts"))
    words.append("argument: 'T_0'")
    kws.append(_sched("MultiStepLR"))
    words.append("argument: 'milestones'")
    k = _sched("MultiStepLR")
    k.sched_kw.put_text("milestones", "2")  # (any list of numbers is served: check_optim_fits)
    kws.append(k^)
    words.append("TypeError: MultiStepLR: milestones must be a list of epochs")
    # lane w690: no peak_lr (lane w662): the warmup's peak is the optimizer's lr, 0.001 (`_sched`)
    kws.append(_sched("WarmupLinearLR"))
    words.append("needs total_steps")
    k = _sched("WarmupLinearLR")
    k.sched_kw.put_int("warmup_steps", 5)
    k.sched_kw.put_int("total_steps", 5)
    kws.append(k^)
    words.append("warmup_steps must be")
    k = _sched("OneCycleLR")
    k.sched_kw.put_float("max_lr", 0.001)
    k.sched_kw.put_bool("cycle_momentum", False)
    kws.append(k^)
    words.append("total_steps OR (epochs AND steps_per_epoch)")  # torch's words (training/schedule_member.mojo)
    k = _sched("OneCycleLR")
    k.sched_kw.put_float("max_lr", 0.001)
    k.sched_kw.put_int("total_steps", 4)
    kws.append(k^)
    words.append("cycle_momentum=True")
    k = _sched("OneCycleLR")
    k.sched_kw.put_float("max_lr", 0.001)
    k.sched_kw.put_int("total_steps", 4)
    k.sched_kw.put_text("anneal_strategy", "exp")
    k.sched_kw.put_bool("cycle_momentum", False)
    kws.append(k^)
    words.append("anneal_strategy must be")
    k = _sched("ReduceLROnPlateau")
    k.sched_kw.put_float("factor", 1.5)
    kws.append(k^)
    words.append("ValueError: Factor should be < 1.0.")  # torch's words
    kws.append(_sched("SGD"))
    words.append("scheduler takes a learning-rate schedule of mojolearn.optim")
    k = _opt("nadam")
    put_floats(k.opt_kw, "betas", _pair(1.0, 0.999))
    kws.append(k^)
    words.append("NAdam betas must lie in [0, 1)")  # NAdam's construction
    k = _opt("nadam")
    k.opt_kw.put_float("momentum_decay", -1.0)
    kws.append(k^)
    words.append("momentum_decay must be >= 0")
    k = _opt("adadelta")
    k.opt_kw.put_float("rho", 1.5)
    kws.append(k^)
    words.append("Adadelta rho must lie in [0, 1]")  # Adadelta's construction
    k = _sched("LinearLR")
    k.sched_kw.put_float("start_factor", 0.0)
    kws.append(k^)
    words.append("Starting multiplicative factor expected to be greater than 0")  # torch's words
    k = _sched("ConstantLR")
    k.sched_kw.put_float("factor", 2.0)
    kws.append(k^)
    words.append("between 0 and 1")  # torch's ConstantLR words (its construction)
    k = _sched("PolynomialLR")
    k.sched_kw.put_int("total_iters", 0)
    kws.append(k^)
    words.append("PolynomialLR: total_iters must be >= 1")
    k = _sched("CyclicLR")
    k.sched_kw.put_bool("cycle_momentum", False)
    kws.append(k^)
    words.append("argument: 'max_lr'")
    k = _sched("CyclicLR")
    k.sched_kw.put_float("max_lr", 0.1)
    kws.append(k^)
    words.append("cycle_momentum=True")
    k = _sched("CyclicLR")
    k.sched_kw.put_float("max_lr", 0.1)
    k.sched_kw.put_bool("cycle_momentum", False)
    k.sched_kw.put_text("mode", "sine")
    kws.append(k^)
    words.append("mode must be")
    kws.append(_sched("WarmupCosineLR"))  # (lane w690: no peak_lr, as WarmupLinearLR above)
    words.append("needs total_steps")
    k = _sched("WarmupCosineLR")
    k.sched_kw.put_int("total_steps", 4)
    k.sched_kw.put_int("warmup_steps", 4)
    kws.append(k^)
    words.append("warmup_steps must be")
    k = _opt("adam")
    k.extra.put_float("max_grad_norm", -1.0)
    kws.append(k^)
    words.append("max_grad_norm must be")
    k = _opt("adam")
    k.extra.put_float("clip_grad_value", -1.0)
    kws.append(k^)
    words.append("clip_grad_value must be")
    k = _opt("adam")
    k.extra.put_int("accumulation_steps", 0)
    kws.append(k^)
    words.append("accumulation_steps must be")
    k = _opt("adam")
    k.extra.put_float("accumulation_steps", 1.5)
    kws.append(k^)
    words.append("accumulation_steps must be an integer")
    k = _sched("LinearLR")
    k.extra.put_text("no_decay", "bias")
    kws.append(k^)
    words.append("not available with")
    k = _opt("lamb")
    k.opt_kw.put_text("max_grad_norm", "none")
    kws.append(k^)
    words.append("max_grad_norm must be")
    k = _opt("adam")
    k.loss = String("hinge_embedding")
    k.loss_kw.put_text("margin", "1")
    kws.append(k^)
    words.append("margin")
    for c in range(len(kws)):  # small-loop(34 cases)
        refused_with(_compile_said(kws[c]), words[c], "configure refusal " + String(c))


def _pair(a: Float64, b: Float64) -> List[Float64]:
    """A betas pair."""
    var out: List[Float64] = [a, b]
    return out^


def _opt_lr(optimizer: String, lr: Float64) -> Cfg:
    """configure(nn.MSELoss(), <optimizer `optimizer`>(lr=lr))."""
    return Cfg(String("mse"), optimizer, lr)


def _fits_finite(kw: Cfg, what: String) raises:
    var m = _compiled(kw, 8, 1)
    try:
        _fit_reg(m, 96, 4, 32, 0)
        var p = params_of(m)
        require(all_finite(p) and all_finite(pb_attr(m, String("loss_curve_")))
                and all_finite(predict(m, _x(96, 4), 96, 4, 1)), what + ": not finite")
        require(len(pb_attr(m, String("optimizer_m_"))) == len(p) and len(pb_attr(m, String("optimizer_v_")))
                == len(p), what + ": optimizer_m_ / v_ are not params_'s size")
    finally:
        pb_free(m)


def _adafactor_kernel(lr: Float64) raises -> List[Float64]:
    """The conv2d weight (2, 1, 1, 1) of conv2d -> flatten -> linear(1) after one step of Adafactor(lr=lr) on two rows of
    ones with target 0; lr 0 leaves it as it was made."""
    var m = seq_new(ints3(1, 3, 3))
    try:
        var c = kw_int("out_channels", 2)
        c.put_int("kernel_size", 1)
        add_ok(m, "conv2d", c)
        add0(m, "flatten")
        add_ok(m, "linear", kw_int("out_features",1))
        accepted(_configure_said(m, _opt_lr("adafactor", lr)), "configure(Adafactor)")
        fit_y(m, List[Float32](length=18, fill=Float32(1)), 2, 9, 1, List[Float32](length=2, fill=Float32(0)), 1, 1, 2, 0)
        return field_values(state_dict(m), String("0.weight"))
    finally:
        pb_free(m)


def check_optim_fits() raises:
    """test_sequential_optim2_boundary test_each_optimizer_schedule_and_training_word_fits,
    test_max_grad_norm_none_default_value_and_zero (by behaviour) and test_training_words_survive_a_checkpoint;
    Adafactor on a 4-D parameter by hand, and test_sequential_optim_boundary
    test_one_cycle_past_total_steps_is_refused_at_fit."""
    # lane w655 (task O): the object form (each option on its object; configure's own keywords in `extra`)
    var k = _opt_lr("nadam", 0.01)
    k.schedule = String("LinearLR")
    k.sched_kw.put_float("start_factor", 0.5)
    k.sched_kw.put_int("total_iters", 2)
    _fits_finite(k, "NAdam LinearLR")
    k = _opt_lr("nadam", 0.01)
    k.opt_kw.put_float("weight_decay", 0.01)
    k.opt_kw.put_bool("decoupled_weight_decay", True)
    k.opt_kw.put_float("momentum_decay", 0.01)
    _fits_finite(k, "NAdam decoupled")
    k = _opt_lr("radam", 0.01)
    k.schedule = String("WarmupCosineLR")  # (lane w690: the peak is RAdam's lr 0.01; no peak_lr, lane w662)
    k.sched_kw.put_int("warmup_steps", 2)
    k.sched_kw.put_int("total_steps", 12)
    _fits_finite(k, "RAdam WarmupCosineLR")
    k = _opt_lr("adamax", 0.02)
    k.schedule = String("PolynomialLR")
    k.sched_kw.put_int("total_iters", 3)
    k.sched_kw.put_float("power", 2.0)
    k.extra.put_float("clip_grad_value", 0.1)
    _fits_finite(k, "Adamax PolynomialLR")
    k = _opt_lr("adadelta", 1.0)
    k.schedule = String("ConstantLR")
    k.sched_kw.put_float("factor", 0.5)
    k.sched_kw.put_int("total_iters", 2)
    _fits_finite(k, "Adadelta ConstantLR")
    k = _opt_lr("adam", 0.01)
    k.schedule = String("CyclicLR")
    k.sched_kw.put_float("base_lr", 0.001)
    k.sched_kw.put_float("max_lr", 0.01)
    k.sched_kw.put_int("step_size_up", 2)
    k.sched_kw.put_bool("cycle_momentum", False)
    k.extra.put_int("accumulation_steps", 2)
    k.extra.put_float("max_grad_norm", 1.0)
    _fits_finite(k, "Adam CyclicLR")
    k = _opt_lr("adam", 0.01)
    k.schedule = String("CosineAnnealingLR")
    k.sched_kw.put_float("T_max", 2.5)
    _fits_finite(k, "Adam CosineAnnealingLR(T_max=2.5)")
    # torch's milestones are a Counter: [2, 1, 2] trains the bits of [1, 2, 2], and not those of [1, 2]
    var orders: List[List[Int]] = [[2, 1, 2], [1, 2, 2], [1, 2]]
    var steps = List[Cfg]()
    for j in range(3):  # small-loop(3 lists)
        var c = _sched("MultiStepLR")
        put_ints(c.sched_kw, "milestones", orders[j])
        c.sched_kw.put_float("gamma", 0.5)
        steps.append(c^)
    require(_same_training(steps[0], steps[1]), "MultiStepLR reads its milestones' order")
    require(not _same_training(steps[0], steps[2]), "MultiStepLR drops a repeated milestone")
    # any number of milestones: ten multiply the rate by gamma nine times at epoch 1 and once at epoch 2, the first
    # eight of them alone eight times. One that no epoch equals (a fractional or negative number) never fires
    var many: List[List[Float64]] = [
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0], [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        [1.5, -1.0, 2.0], [2.0],
    ]
    var fits = List[Cfg]()
    for j in range(4):  # small-loop(4 lists)
        var c = _sched("MultiStepLR")
        put_floats(c.sched_kw, "milestones", many[j])
        c.sched_kw.put_float("gamma", 0.5)
        fits.append(c^)
    require(not _same_training(fits[0], fits[1]), "MultiStepLR drops the milestones past the eighth")
    require(_same_training(fits[2], fits[3]), "MultiStepLR fires at a fractional or negative milestone")
    k = _opt_lr("adafactor", 0.03125)
    k.extra.put_int("accumulation_steps", 3)
    _fits_finite(k, "Adafactor accumulation")
    k = _opt_lr("lamb", 0.02)
    k.extra.put_float("clip_grad_value", 0.5)
    _fits_finite(k, "LAMB clip_grad_value")
    # max_grad_norm: None and 0 never clip (Adam trains the bits of no clip); LAMB's own max_grad_norm None and 0
    var none = _opt("adam")
    none.extra.put_none("max_grad_norm")
    require(_same_training(_opt("adam"), none), "adam max_grad_norm=None clips")
    var zero = _opt("adam")
    zero.extra.put_int("max_grad_norm", 0)
    require(_same_training(_opt("adam"), zero), "adam max_grad_norm=0 clips")
    var lzero = _opt("lamb")
    lzero.opt_kw.put_int("max_grad_norm", 0)
    var lnone = _opt("lamb")
    lnone.opt_kw.put_none("max_grad_norm")
    require(_same_training(lzero, lnone), "LAMB max_grad_norm 0 and None differ")
    # adafactor steps a 4-D parameter, its last two dimensions factored (lane w1047; refused before). A 1 x 1 kernel's
    # factors are g^2 alone, so the first update is g / |g| = +-1 (its root mean square 1, under d) and each weight moves
    # by exactly max(eps[1], RMS(w)) lr, RMS(w) over the whole tensor before the step (torch/optim/_adafactor.py by hand)
    var start = _adafactor_kernel(0.0)
    var moved = _adafactor_kernel(0.03125)
    require(len(start) == 2 and len(moved) == 2, "the 1 x 1 kernels of two channels are not two weights")
    var far = max(sqrt((start[0] * start[0] + start[1] * start[1]) / 2.0), 0.001) * 0.03125
    for i in range(2):  # small-loop(2 weights)
        require(abs(abs(moved[i] - start[i]) - far) < 1e-6, "adafactor moved conv2d weight " + String(i) + " by "
                + String(moved[i] - start[i]) + ", not by " + String(far) + " either way")
    var oc = _opt("lamb")
    oc.schedule = String("OneCycleLR")
    oc.sched_kw.put_float("max_lr", 0.001)
    oc.sched_kw.put_int("total_steps", 3)
    oc.sched_kw.put_bool("cycle_momentum", False)
    var m = _compiled(oc, 8, 1)
    try:
        var block = Block()
        var said = pc_fit_refusal(m, _x(64, 4), 64, 4, 1, _y(64), 1, List[Int32](), _fit_kw(4, 32, 0, True), block)
        refused_with(said, "total_steps is 3", "one_cycle past total_steps")
    finally:
        pb_free(m)
    # the training words survive a checkpoint: a resumed loaded half equals the whole fit
    var tw = _opt_lr("radam", 0.01)
    tw.schedule = String("WarmupCosineLR")  # (lane w690: the peak is RAdam's lr 0.01; no peak_lr, lane w662)
    tw.sched_kw.put_int("warmup_steps", 2)
    tw.sched_kw.put_int("total_steps", 12)
    tw.extra.put_float("max_grad_norm", 0.5)
    tw.extra.put_float("clip_grad_value", 0.2)
    tw.extra.put_int("accumulation_steps", 2)
    var whole = _compiled(tw, 8, 1)
    var half = _compiled(tw, 8, 1)
    var path = scratch_path("train_words.ckpt")
    try:
        _fit_reg(whole, 96, 4, 32, 0)
        _fit_reg(half, 96, 2, 32, 0)
        save_model(half, path)
        var loaded = load_model(path)
        try:
            var kw = _fit_kw(2, 32, 0, True)
            kw.put_bool("resume", True)
            var block = Block()
            pc_fit(loaded, _x(96, 4), 96, 4, 1, _y(96), 1, List[Int32](), kw, block)
            require(same64(params_of(loaded), params_of(whole)), "the resumed checkpoint trains other bits")
            require(same64(pb_attr(loaded, String("loss_curve_")), pb_attr(whole, String("loss_curve_"))),
                    "the resumed checkpoint's loss curve differs")
        finally:
            pb_free(loaded)
    finally:
        pb_free(whole)
        pb_free(half)
        drop_file(path)


def _step_model(loss: String, output_width: Int, optimizer: String) raises -> Int:
    """test_sequential_train_step_boundary `_model`: linear(8).relu().linear(output_width), lr 0.01."""
    var m = seq_new(List[Int]())
    add_ok(m, "linear", kw_int("out_features",8))
    add0(m, "relu")
    add_ok(m, "linear", kw_int("out_features",output_width))
    compile_ok(m, loss, optimizer, 0.01)
    return m


def _loss_of(fields: List[ResultArray]) raises -> Float64:
    return field_values(fields, String("loss"))[0]


def check_train_step() raises:
    """test_sequential_train_step_boundary: every test but the forward one (its dropout-on comparison is a
    neighbouring native check's) - train_step == fit's batch; loss_and_grads + apply_gradients == train_step; class
    indices; refusals; steps continue into fit; state_dict / checkpoint after steps; a recompiled optimizer."""
    var x = grid(16 * 6, 7, 13, 8)
    var y = grid(16, 5, 11, 16)
    var xs = ints2(16, 6)
    var ys = ints2(16, 1)
    var fitted = _step_model("mse", 1, "adam")
    var stepped = _step_model("mse", 1, "adam")
    try:
        var block = Block()
        pc_fit(fitted, x, 16, 6, 1, y, 1, List[Int32](), _fit_kw(1, 16, 3, False), block)
        _ = step_call(stepped, "train_step", x, xs, y, List[Int](), ys, 3)
        require(same64(params_of(stepped), params_of(fitted)), "train_step is not fit's one batch")
        require(same64(pb_attr(stepped, String("optimizer_m_")), pb_attr(fitted, String("optimizer_m_"))),
                "train_step's optimizer_m_ is not fit's")
    finally:
        pb_free(fitted)
        pb_free(stepped)
    var whole = _step_model("mse", 1, "adam")
    var split = _step_model("mse", 1, "adam")
    try:
        var loss = _loss_of(step_call(whole, "train_step", x, xs, y, List[Int](), ys, 0))
        var got = step_call(split, "loss_and_grads", x, xs, y, List[Int](), ys, 0)
        require(_loss_of(got) == loss, "loss_and_grads' loss is not train_step's")
        var grads = field_values(got, String("grads"))
        var p = params_of(split)
        require(len(grads) == len(p), "grads are not params_'s size")
        var gf = List[Float32](length=len(grads), fill=Float32(0))
        for i in range(len(grads)):  # small-loop(the parameters)
            gf[i] = Float32(grads[i])
        var block = Block()
        block.f32(gf, ints1(len(gf)))
        var none = List[Float32]()
        _ = pc_call(split, String("apply_gradients"), none, 0, 0, 0, Kw(), block)
        require(same64(params_of(split), params_of(whole)), "loss_and_grads + apply_gradients is not train_step")
        var before = params_of(whole)
        var moment = pb_attr(whole, String("optimizer_m_"))
        _ = step_call(whole, "loss_and_grads", x, xs, y, List[Int](), ys, 0)
        require(same64(params_of(whole), before) and same64(pb_attr(whole, String("optimizer_m_")), moment),
                "loss_and_grads changed the parameters or the optimizer")
    finally:
        pb_free(whole)
        pb_free(split)
    var c = _step_model("cross_entropy", 3, "adam")
    try:
        var labels = List[Int](length=16, fill=0)
        for i in range(16):  # small-loop(fixture)
            labels[i] = i % 3
        _ = step_call(c, "train_step", x, xs, List[Float32](), labels, ints1(16), 0)
        var classes = pb_attr(c, String("classes_"))
        require(len(classes) == 3 and classes[0] == 0.0 and classes[2] == 2.0, "classes_ " + shown(classes))
        var up = List[Int](length=16, fill=0)
        for i in range(16):  # small-loop(fixture)
            up[i] = labels[i] + 1
        refused_with(step_refusal(c, "train_step", x, xs, List[Float32](), up, ints1(16), 0), "class indices",
                     "labels + 1")
        var half = List[Float32](length=16, fill=Float32(0))
        for i in range(16):  # small-loop(fixture)
            half[i] = Float32(labels[i]) + Float32(0.5)
        refused_with(step_refusal(c, "train_step", x, xs, half, List[Int](), ints1(16), 0), "class indices",
                     "labels + 0.5")
    finally:
        pb_free(c)
    var nc = seq_new(List[Int]())
    try:
        add_ok(nc, "linear", kw_int("out_features",1))
        refused_with(step_refusal(nc, "train_step", x, xs, y, List[Int](), ys, 0), "configure",
                     "train_step before configure")
    finally:
        pb_free(nc)
    var r = _step_model("mse", 1, "adam")
    try:
        var three = List[Float32](length=3, fill=Float32(0))
        var block = Block()
        block.f32(three, ints1(3))
        var none = List[Float32]()
        var said = String("")
        try:
            _ = pc_call(r, String("apply_gradients"), none, 0, 0, 0, Kw(), block)
        except error:
            said = String(error)
        refused_with(said, "apply_gradients", "apply_gradients before any step")
        var fwd = Block()
        fwd.f32(x, xs)
        fwd.absent()
        said = String("")
        try:
            _ = pc_call(r, String("forward"), none, 0, 0, 0, Kw(), fwd)
        except error:
            said = String(error)
        refused_with(said, "before forward", "forward before any step")
        refused_with(step_refusal(r, "train_step", x, xs, y, List[Int](), ys, -1), "seed", "seed=-1")
        _ = step_call(r, "train_step", x, xs, y, List[Int](), ys, 0)
        var b2 = Block()
        b2.f32(three, ints1(3))
        said = String("")
        try:
            _ = pc_call(r, String("apply_gradients"), none, 0, 0, 0, Kw(), b2)
        except error:
            said = String(error)
        refused_with(said, "one a parameter", "apply_gradients of 3 values")
        var x5 = grid(16 * 5, 7, 13, 8)
        require(step_refusal(r, "train_step", x5, ints2(16, 5), y, List[Int](), ys, 0).byte_length() > 0,
                "train_step on 5 features was not refused")
    finally:
        pb_free(r)
    # steps continue into fit and back
    var a = _step_model("mse", 1, "adam")
    var b = _step_model("mse", 1, "adam")
    try:
        var x8 = List[Float32](capacity=48)
        var x8b = List[Float32](capacity=48)
        for i in range(48):  # small-loop(fixture)
            x8.append(x[i])
            x8b.append(x[48 + i])
        var y8 = List[Float32](capacity=8)
        var y8b = List[Float32](capacity=8)
        for i in range(8):  # small-loop(fixture)
            y8.append(y[i])
            y8b.append(y[8 + i])
        var b1 = Block()
        pc_fit(a, x8, 8, 6, 1, y8, 1, List[Int32](), _fit_kw(1, 8, 1, False), b1)
        _ = step_call(a, "train_step", x8b, ints2(8, 6), y8b, List[Int](), ints2(8, 1), 0)
        var b2 = Block()
        pc_fit(b, x, 16, 6, 1, y, 1, List[Int32](), _fit_kw(1, 8, 1, False), b2)
        require(same64(params_of(a), params_of(b)), "fit then train_step is not one fit of both batches")
        var kw = kw_int("epochs", 1)
        kw.put_bool("resume", True)
        var b3 = Block()
        pc_fit(a, x, 16, 6, 1, y, 1, List[Int32](), kw, b3)
        require(pb_attr(a, String("n_iter_"))[0] == 2.0, "n_iter_ after steps and a resumed fit is not 2")
    finally:
        pb_free(a)
        pb_free(b)
    # state_dict and checkpoint after steps
    var s = _step_model("mse", 1, "adam")
    var path = scratch_path("step.ckpt")
    try:
        _ = step_call(s, "train_step", x, xs, y, List[Int](), ys, 0)
        var fields = state_dict(s)
        var at = field_at(fields, "0.weight")
        require(at >= 0, "state_dict after a step has no 0.weight")
        save_model(s, path)
        var again = load_model(path)
        try:
            require(same64(params_of(again), params_of(s)), "the checkpoint after a step differs")
            _ = step_call(s, "train_step", x, xs, y, List[Int](), ys, 0)
            _ = step_call(again, "train_step", x, xs, y, List[Int](), ys, 0)
            require(same64(params_of(again), params_of(s)), "a step after the checkpoint differs")
        finally:
            pb_free(again)
    finally:
        pb_free(s)
        drop_file(path)
    # a recompiled optimizer starts from the parameters
    var rc = _step_model("mse", 1, "adam")
    try:
        _ = step_call(rc, "train_step", x, xs, y, List[Int](), ys, 0)
        compile_ok(rc, "mse", "sgd", 0.01)
        _ = step_call(rc, "train_step", x, xs, y, List[Int](), ys, 0)
        require(pb_attr(rc, String("n_iter_"))[0] == 0.0, "n_iter_ after a recompile and a step is not 0")
    finally:
        pb_free(rc)


def check_train_steps() raises:
    """test_sequential_train_steps_boundary: train_steps is the train_step loop and fit's batches; reads after steps
    (the pickle / deepcopy rows are the Python form); evaluate changes nothing; fit resumes after steps; the digest;
    fields before training; refusals; class indices (assigning params_ is the Python attribute form)."""
    var x = grid(3 * 8 * 6, 7, 13, 8)
    var y = grid(3 * 8, 5, 11, 16)
    var xs = ints3(3, 8, 6)
    var ys = ints3(3, 8, 1)
    var stacked = _step_model("mse", 1, "adam")
    var looped = _step_model("mse", 1, "adam")
    try:
        var losses = field_values(step_call(stacked, "train_steps", x, xs, y, List[Int](), ys, 2), String("losses"))
        require(len(losses) == 3, "train_steps answered " + String(len(losses)) + " losses")
        for k in range(3):  # small-loop(3 batches)
            var xb = List[Float32](capacity=48)
            for i in range(48):  # small-loop(a batch)
                xb.append(x[k * 48 + i])
            var yb = List[Float32](capacity=8)
            for i in range(8):  # small-loop(a batch)
                yb.append(y[k * 8 + i])
            var l = _loss_of(step_call(looped, "train_step", xb, ints2(8, 6), yb, List[Int](), ints2(8, 1), 2))
            require(Float64(Float32(l)) == Float64(Float32(losses[k])), "train_steps' loss " + String(k) + " differs")
        require(same64(params_of(stacked), params_of(looped)), "train_steps is not the train_step loop")
        require(same64(pb_attr(stacked, String("optimizer_v_")), pb_attr(looped, String("optimizer_v_"))),
                "train_steps' optimizer_v_ differs")
    finally:
        pb_free(stacked)
        pb_free(looped)
    var st = _step_model("mse", 1, "adam")
    var fit = _step_model("mse", 1, "adam")
    try:
        _ = step_call(st, "train_steps", x, xs, y, List[Int](), ys, 4)
        var block = Block()
        pc_fit(fit, x, 24, 6, 1, y, 1, List[Int32](), _fit_kw(1, 8, 4, False), block)
        require(same64(params_of(st), params_of(fit)), "train_steps is not fit's batches")
        var n = attr_or_empty(st, String("n_iter_"))
        require(len(n) == 0 or n[0] == 0.0, "a step ended an epoch")
    finally:
        pb_free(st)
        pb_free(fit)
    var x2 = List[Float32](capacity=96)
    var y2 = List[Float32](capacity=16)
    for i in range(96):  # small-loop(fixture)
        x2.append(x[i])
    for i in range(16):  # small-loop(fixture)
        y2.append(y[i])
    var x3 = List[Float32](capacity=48)
    var y3 = List[Float32](capacity=8)
    for i in range(48):  # small-loop(fixture)
        x3.append(x[96 + i])
    for i in range(8):  # small-loop(fixture)
        y3.append(y[16 + i])
    var m = _step_model("mse", 1, "adam")
    var reference = _step_model("mse", 1, "adam")
    try:
        _ = step_call(m, "train_steps", x2, ints3(2, 8, 6), y2, List[Int](), ints3(2, 8, 1), 0)
        var loss = field_values(step_call(m, "evaluate", x3, ints2(8, 6), y3, List[Int](), ints2(8, 1), 0),
                                String("loss"))
        require(len(loss) == 1, "evaluate answered no loss")
        _ = step_call(m, "train_step", x3, ints2(8, 6), y3, List[Int](), ints2(8, 1), 0)
        _ = step_call(reference, "train_steps", x, xs, y, List[Int](), ys, 0)
        require(same64(params_of(m), params_of(reference)), "evaluate between steps changed the training")
        var mine = state_dict(m)
        var theirs = state_dict(reference)
        var names = data_names(mine)
        require(len(names) == len(data_names(theirs)), "the state_dicts' keys differ")
        for i in range(len(names)):  # small-loop(a model's tensors)
            require(same64(field_values(mine, names[i]), field_values(theirs, names[i])), names[i] + " differs")
        require(digest_of(m) == digest_of(reference), "the digests after the same steps differ")
    finally:
        pb_free(m)
        pb_free(reference)
    var f1 = _step_model("mse", 1, "adam")
    var f2 = _step_model("mse", 1, "adam")
    try:
        _ = step_call(f1, "train_steps", x, xs, y, List[Int](), ys, 0)
        _ = step_call(f2, "train_steps", x, xs, y, List[Int](), ys, 0)
        _ = params_of(f2)
        var kw = _fit_kw(1, 8, 0, False)
        kw.put_bool("resume", True)
        var b1 = Block()
        pc_fit(f1, x, 24, 6, 1, y, 1, List[Int32](), kw, b1)
        var b2 = Block()
        pc_fit(f2, x, 24, 6, 1, y, 1, List[Int32](), kw, b2)
        require(same64(params_of(f1), params_of(f2)), "fit after steps depends on a read in between")
        require(pb_attr(f1, String("n_iter_"))[0] == 1.0, "n_iter_ after steps and a resumed fit is not 1")
    finally:
        pb_free(f1)
        pb_free(f2)
    var fresh = _step_model("mse", 1, "adam")
    try:
        require(pb_attr_refusal(fresh, String("optimizer_m_")).byte_length() > 0
                or len(attr_or_empty(fresh, String("optimizer_m_"))) == 0, "optimizer_m_ before any training")
        require(len(attr_or_empty(fresh, String("params_"))) == 0, "params_ before any training")
    finally:
        pb_free(fresh)
    var nc = seq_new(List[Int]())
    try:
        add_ok(nc, "linear", kw_int("out_features",1))
        refused_with(step_refusal(nc, "train_steps", x, xs, y, List[Int](), ys, 0), "configure", "before configure")
    finally:
        pb_free(nc)
    var r = _step_model("mse", 1, "adam")
    try:
        refused_with(step_refusal(r, "train_steps", x3, ints2(8, 6), y3, List[Int](), ints2(8, 1), 0), "steps",
                     "one batch not stacked")
        refused_with(step_refusal(r, "train_steps", x, xs, y2, List[Int](), ints3(2, 8, 1), 0), "steps",
                     "another number of batches")
        refused_with(step_refusal(r, "train_steps", x, xs, y, List[Int](), ys, -1), "seed", "seed=-1")
    finally:
        pb_free(r)
    var cl = _step_model("cross_entropy", 3, "adam")
    try:
        var labels = List[Int](length=24, fill=0)
        for i in range(24):  # small-loop(fixture)
            labels[i] = i % 3
        var losses = field_values(step_call(cl, "train_steps", x, xs, List[Float32](), labels, ints2(3, 8), 0),
                                  String("losses"))
        require(len(losses) == 3, "classification train_steps answered " + String(len(losses)) + " losses")
        var classes = pb_attr(cl, String("classes_"))
        require(len(classes) == 3 and classes[0] == 0.0 and classes[2] == 2.0, "classes_ " + shown(classes))
    finally:
        pb_free(cl)


def check_ctc_round_trip() raises:
    """test_sequential_ctc test_ctc_checkpoint_and_export_round_trip: gru(8).linear(4).log_softmax() under
    ctc(blank=0, zero_infinity=True) on frame sequences of one or two labels."""
    var n = 24
    var x = List[Float32](length=n * 32, fill=Float32(0))
    var y = List[Int32](length=n * 2, fill=Int32(1))
    var tl = List[Int](length=n, fill=1)
    var il = List[Int](length=n, fill=1)
    for i in range(n):  # small-loop(fixture)
        tl[i] = 1 + i % 2
        var steps = List[Int]()
        steps.append(0)
        for k in range(tl[i]):  # small-loop(1 or 2 labels)
            var label = 1 + (i + 2 * k) % 3
            y[i * 2 + k] = Int32(label)
            steps.append(label)
            steps.append(label)
            steps.append(0)
        for t in range(len(steps)):  # small-loop(the frames)
            x[i * 32 + t * 4 + steps[t]] += Float32(1.0)
        il[i] = len(steps)
    var m = seq_new(ints2(8, 4))
    var ckpt = scratch_path("ctc.ckpt")
    var mlx = scratch_path("ctc.mlx")
    try:
        add_ok(m, "gru", kw_int("hidden_size", 8))
        add_ok(m, "linear", kw_int("out_features",4))
        add_ok(m, "log_softmax", Kw())
        var ck = _loss_kw("ctc", "adam", 0.01)
        ck.loss_kw.put_int("blank", 0)
        ck.loss_kw.put_bool("zero_infinity", True)
        accepted(_configure_said(m, ck), "configure(CTCLoss)")
        var kw = kw_int("epochs", 2)
        kw.put_int("seed", 6)
        var block = Block()
        block.i64(il, ints1(n))
        block.i64(tl, ints1(n))
        pc_fit(m, x, n, 32, 1, List[Float32](), 2, y, kw, block)
        var want = predict_lengths(m, String("predict"), x, n, 32, 1, il)
        save_model(m, ckpt)
        var back = load_model(ckpt)
        try:
            names_are(layers_of(back), layers_of(m).names, "the ctc checkpoint's layers")
            require(same64(predict_lengths(back, String("predict"), x, n, 32, 1, il), want),
                    "the ctc checkpoint predicts other bits")
            var rk = kw_int("epochs", 1)
            rk.put_bool("resume", True)
            var b1 = Block()
            b1.i64(il, ints1(n))
            b1.i64(tl, ints1(n))
            pc_fit(m, x, n, 32, 1, List[Float32](), 2, y, rk, b1)
            var b2 = Block()
            b2.i64(il, ints1(n))
            b2.i64(tl, ints1(n))
            pc_fit(back, x, n, 32, 1, List[Float32](), 2, y, rk, b2)
            require(same64(params_of(back), params_of(m)), "the resumed ctc checkpoint trains other bits")
            require(same64(pb_attr(back, String("loss_curve_")), pb_attr(m, String("loss_curve_"))),
                    "the resumed ctc loss curve differs")
        finally:
            pb_free(back)
        save_model(m, mlx, False)
        var loaded = load_model(mlx)
        try:
            require(same64(predict_lengths(loaded, String("predict"), x, n, 32, 1, il),
                           predict_lengths(m, String("predict"), x, n, 32, 1, il)), "the ctc export predicts others")
        finally:
            pb_free(loaded)
    finally:
        pb_free(m)
        drop_file(ckpt)
        drop_file(mlx)


def _run(mut failures: Failures, name: String, which: Int):
    failures.ran += 1
    try:
        if which == 0:
            check_loss_fits_and_refusals()
        elif which == 1:
            check_loss2()
        elif which == 2:
            check_optim_defaults()
        elif which == 3:
            check_optim_refusals()
        elif which == 4:
            check_optim_fits()
        elif which == 5:
            check_train_step()
        elif which == 6:
            check_train_steps()
        else:
            check_ctc_round_trip()
    except error:
        failures.note(name, error)


def run_checks() raises:
    var failures = Failures()
    var names: List[String] = [
        "loss_fits_and_refusals", "loss2", "optim_defaults", "optim_refusals", "optim_fits", "train_step",
        "train_steps", "ctc_round_trip",
    ]
    for k in range(len(names)):  # small-loop(8 checks)
        _run(failures, names[k], k)
    failures.raise_if_any(String("parity_c training"))
