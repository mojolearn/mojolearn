# SPDX-License-Identifier: Apache-2.0
"""STREAMED FITS FROM A BatchSource AT THE CORE'S BOUNDARY (lane checks-c, 2026-12-09, second run), from
test_stream_fits_boundary (216b2387dc: bindings/mojolearn/tests/test_stream_fits_boundary.py; parity-audit-E verdict
MISSING): Sequential.fit(source=, steps=) and the recurrent estimators' fit / partial_fit(source=). The shard
directories are written by the check itself (parity_c_common2.mojo `shards_write`: the old `_shards`, two shards of 7
records of 1 to 4 steps, F = 2, sealed) into its scratch directory and removed. The source is the BatchSource of
core/schema/nn_session.json made by name (`source_kw`: the old `_source`, batch 2, inputs ('steps',), target
'targets', shuffle, seed 5, bucket_batches 2) and given to a fit as an ESTIMATOR keyword. References: equalities
between two fits word for word (the old `np.array_equal`), counts written out, refusal words.

  check_sequential_fields      fitted fields, the source's position, predict's shape (722); class indices (721);
                               nll on class indices (724)
  check_sequential_refusals    X / y beside source=, the source's inputs and the output width (720); four streamed
                               refusals (725); monitors need validation_data (723)
  check_sequential_resume      checkpoint resume equals the uninterrupted fit (726); resume on other data or unsealed
                               shards refused (719); steps=1 loops equal one call (728)
  check_sequential_validation  validation leaves training unchanged; restore_best_weights is the best epoch's fit (727)
  check_recurrent_fit          loss_curve_ / n_timesteps_ and five refusals (716); classes_ / n_outputs_ (713)
  check_recurrent_weights      class_weight per step and the regressor refusal (712); 'balanced' == the counted dict
                               (711); sample_weight per record / per step and h_0 (717)
  check_recurrent_validation   validation per epoch, best_epoch_, two refusals (718); early stopping and restore_best
                               (714)
  check_recurrent_source_equals_arrays
                               LSTMRegressor, RNNRegressor, LSTMClassifier, RNNClassifier: fit(source=) equals
                               fit(X, y, lengths=) on the same records (parameters and step losses, word for word);
                               partial_fit(source=, steps=2) twice equals one partial_fit(X, y, lengths=)

The `BatchSource._owner` cache asserts of 728 are GONE (the old Python source's opened-handle cache); the steps=1 loop
equality is kept. Light: 14 records, hidden sizes 3 / 4, at most 3 epochs; serial.
"""
from checks.native_tests.testsuite_base import require
from native.parity_b_common import Kw, Failures, pb_new, pb_free, pb_attr, f64s, _adopt, _give_back
from native.parity_c_common import (
    Block, pc_call, field_at, put_handle, kw_int, kw_float, kw_text, kw_bool, ints1, ints2, ints3, refused_with,
    accepted, attr_or_empty, all_finite, same64, seq_new, add_ok, add0, compile_refusal, save_checkpoint,
    from_checkpoint, scratch_path, drop_file, predict_lengths, pc_fit_refusal,
)
from native.parity_c_common2 import (
    scratch_dir, drop_dir, shards_write, source_kw, source_new, source_state, shard_lengths, SHARD_F, SHARD_LONGEST,
    write_bytes, write_text, npy_f32, npy_i64, dict_value, JsonText, free_all, batch_source_seal,
)
from mojo_api.values import MemberMatrix
from mojo_api.capi_extern import MEMBER_F32, MEMBER_I32, MEMBER_OP_FIT, MEMBER_OP_PARTIAL_FIT


# ---------------------------------------------------------------------------------------------------------- fits


def _src_fit_op(handle: Int, operation: Int, kw: Kw, mut block: Block, w: List[Float32], w_rows: Int,
                w_cols: Int) raises:
    """A fit / partial_fit with no X and no y (the source gives them), the method's keywords (source= among them),
    its array block (empty: none) and a sample_weight view (w_rows 0: none)."""
    var weights = MemberMatrix(Int(w.unsafe_ptr()), w_rows, w_cols, MEMBER_F32) if w_rows > 0 else MemberMatrix()
    var m = _adopt(handle)
    try:
        var numbers = List[Int64]()
        var made = List[Int]()
        # one mojolearn_member_call_named of the fit op (the adapter's whole admit call: weights and the block)
        var answer = m._admit(operation, -1, MemberMatrix(), MemberMatrix(), weights, kw.keys, kw.values,
                              block.carrays(), List[Bool](), List[String](), False, numbers, made)
        _ = answer.value
    finally:
        _give_back(m)
    _ = len(w)
    block.keep()


def _with_source(kw: Kw, src: Int) -> Kw:
    var k = kw.copy()
    put_handle(k, "source", src)
    return k^


def _fit(handle: Int, src: Int, kw: Kw) raises:
    var block = Block()
    _src_fit_op(handle, MEMBER_OP_FIT, _with_source(kw, src), block, List[Float32](), 0, 0)


def _fit_block(handle: Int, src: Int, kw: Kw, mut block: Block) raises:
    _src_fit_op(handle, MEMBER_OP_FIT, _with_source(kw, src), block, List[Float32](), 0, 0)


def _fit_refusal(handle: Int, src: Int, kw: Kw, mut block: Block) raises -> String:
    try:
        _fit_block(handle, src, kw, block)
    except error:
        return String(error)
    return String("")


def _partial(handle: Int, src: Int, steps: Int) raises:
    var block = Block()
    _src_fit_op(handle, MEMBER_OP_PARTIAL_FIT, _with_source(kw_int("steps", steps), src), block, List[Float32](), 0, 0)


def _fresh_op(handle: Int, root: String, kw: Kw, mut block: Block, w: List[Float32], w_rows: Int,
              w_cols: Int) raises:
    """A fit on a NEW source over `root` (the old tests' `_source(root)` inline), the source freed after it."""
    var src = source_new(root)
    try:
        _src_fit_op(handle, MEMBER_OP_FIT, _with_source(kw, src), block, w, w_rows, w_cols)
    finally:
        pb_free(src)


def _fit_fresh(handle: Int, root: String, kw: Kw) raises:
    var block = Block()
    _fresh_op(handle, root, kw, block, List[Float32](), 0, 0)


def _fit_fresh_block(handle: Int, root: String, kw: Kw, mut block: Block) raises:
    _fresh_op(handle, root, kw, block, List[Float32](), 0, 0)


def _fit_fresh_refusal(handle: Int, root: String, kw: Kw, mut block: Block) raises -> String:
    try:
        _fresh_op(handle, root, kw, block, List[Float32](), 0, 0)
    except error:
        return String(error)
    return String("")


def _fit_fresh_weights(handle: Int, root: String, w: List[Float32], w_rows: Int, w_cols: Int) raises:
    var block = Block()
    _fresh_op(handle, root, Kw(), block, w, w_rows, w_cols)


def _source_int(root: String, name: String) raises -> Int:
    """A fresh source's integer attribute (n_records, n_batches), the source freed."""
    var src = source_new(root)
    var v = 0
    try:
        v = Int(pb_attr(src, name)[0])
    finally:
        pb_free(src)
    return v


# ---------------------------------------------------------------------------------------------------------- models


def _regressor(width: Int) raises -> Int:
    """Sequential().gru(3, output='final').flatten().linear(width).compile(loss='mse', optimizer='adam', lr=0.05)."""
    var m = seq_new(List[Int]())
    var g = kw_int("hidden_size", 3)
    g.put_text("output", "final")
    add_ok(m, "gru", g)
    add0(m, "flatten")
    add_ok(m, "linear", kw_int("units", width))
    var c = kw_text("loss", "mse")
    c.put_text("optimizer", "adam")
    c.put_float("lr", 0.05)
    var said = compile_refusal(m, c)
    require(said.byte_length() == 0, "compile refused: " + said)
    return m


def _classifier(loss: String, log_softmax: Bool) raises -> Int:
    var m = seq_new(List[Int]())
    var g = kw_int("hidden_size", 3)
    g.put_text("output", "final")
    add_ok(m, "gru", g)
    add0(m, "flatten")
    add_ok(m, "linear", kw_int("units", 3))
    if log_softmax:
        add0(m, "log_softmax")
    var c = kw_text("loss", loss)
    c.put_text("optimizer", "adam")
    c.put_float("lr", 0.05)
    var said = compile_refusal(m, c)
    require(said.byte_length() == 0, "compile refused: " + said)
    return m


def _gru(name: String, kw: Kw) raises -> Int:
    """A recurrent estimator by name with hidden_size 4 and `kw` (the old `_gru` / `_tagger` settings in `kw`)."""
    var k = kw_int("hidden_size", 4)
    for i in range(len(kw.keys)):  # small-loop(a few keywords)
        k.keys.append(kw.keys[i])
        k.values.append(kw.values[i].copy())
    return pb_new(name, k)


def _gru_kw() -> Kw:
    """`_gru`: GRURegressor(hidden_size=4, output='sequence', learning_rate=0.05, random_state=0)."""
    var k = kw_text("output", "sequence")
    k.put_float("learning_rate", 0.05)
    k.put_int("random_state", 0)
    return k^


def _tagger_kw() -> Kw:
    """`_tagger`: GRUClassifier(hidden_size=4, output='sequence', learning_rate=0.05, random_state=0, max_epochs=2)."""
    var k = _gru_kw()
    k.put_int("max_epochs", 2)
    return k^


def _epochs(n: Int) -> Kw:
    return kw_int("epochs", n)


def _attr(h: Int, name: String) raises -> List[Float64]:
    return pb_attr(h, name)


def _same_attr(a: Int, b: Int, name: String) raises -> Bool:
    return same64(_attr(a, name), _attr(b, name))


def _classes_by_step(root: String) raises -> String:
    """`_classes_by_step`: the classes fixture with one class index a step, padded to the longest record:
    t[r, s] = ((r * 4 + s) * 5 + k) % 3; steps as `_shards` with scale 1."""
    var index = String("mojolearn-batch-shards v1\n")
    for k in range(2):  # small-loop(two shards)
        var lengths = shard_lengths(k)
        var n = len(lengths)
        var total = 0
        var offsets = List[Int64]()
        offsets.append(0)
        for r in range(n):  # small-loop(a shard's records)
            total += lengths[r]
            offsets.append(Int64(total))
        var steps = List[Float32](capacity=total * SHARD_F)
        for i in range(total * SHARD_F):  # small-loop(a shard's step values)
            steps.append(Float32(i % 7 - 3) / Float32(4.0) + Float32(k))
        var t = List[Float32](capacity=n * SHARD_LONGEST)
        for i in range(n * SHARD_LONGEST):  # small-loop(the targets)
            t.append(Float32((i * 5 + k) % 3))
        var p = root + "/p" + String(k)
        var steps_shape: List[Int] = [total, SHARD_F]
        var off_shape: List[Int] = [n + 1]
        var t_shape: List[Int] = [n, SHARD_LONGEST]
        write_bytes(p + ".steps.npy", npy_f32(steps_shape, steps))
        write_bytes(p + ".offsets.npy", npy_i64(off_shape, offsets))
        write_bytes(p + ".targets.npy", npy_f32(t_shape, t))
        index += "shard p" + String(k) + "\n"
    write_text(root + "/index.txt", index)
    require(batch_source_seal(root) == 2, "BatchSource.seal of the classes-by-step fixture is not 2")
    return root


def _valid_step_counts() -> List[Int]:
    """The classes-by-step labels at VALID steps, counted per class (the old `_valid_steps_counts`, written out from
    the fixture's own rule rather than read back)."""
    var counts = List[Int](length=3, fill=0)
    for k in range(2):  # small-loop(two shards)
        var lengths = shard_lengths(k)
        for r in range(len(lengths)):  # small-loop(a shard's records)
            for s in range(lengths[r]):  # small-loop(a record's valid steps)
                counts[((r * SHARD_LONGEST + s) * 5 + k) % 3] += 1
    return counts^


def _validation_block(lead_absent: Int, steps: Int, with_lengths: Bool, y_ints: Bool) -> Block:
    """`_validation` / `_sequential_validation`: xv (3, 4, 2) ((i % 5) - 2) / 3 (cut to `steps` steps), yv the
    classes (i * 7) % 3 a step (y_ints) or [0.2, -0.1, 0.4], lengths [4, 2, 3] (or [3, 2, 3] when cut); after
    `lead_absent` absent optional arrays (the fit's arrays declared before validation_data)."""
    var block = Block()
    for _ in range(lead_absent):  # small-loop(the absent arrays before validation_data)
        block.absent()
    var xv = List[Float32]()
    for r in range(3):  # small-loop(3 records)
        for s in range(steps):  # small-loop(their steps)
            for f in range(SHARD_F):  # small-loop(2 features)
                var i = (r * SHARD_LONGEST + s) * SHARD_F + f
                xv.append(Float32(i % 5 - 2) / Float32(3.0))
    block.f32(xv, ints3(3, steps, SHARD_F))
    if y_ints:
        var yv = List[Int]()
        for r in range(3):  # small-loop(3 records)
            for s in range(steps):  # small-loop(their steps)
                yv.append(((r * SHARD_LONGEST + s) * 7) % 3)
        block.i64(yv, ints2(3, steps))
    else:
        var yf: List[Float32] = [0.2, -0.1, 0.4]
        block.f32(yf, ints1(3))
    if with_lengths:
        var lv: List[Int] = [4, 2, 3]
        if steps < SHARD_LONGEST:
            lv[0] = 3
        block.i64(lv, ints1(3))
    return block^


# ---------------------------------------------------------------------------------------------------------- Sequential


def check_sequential_fields() raises:
    """722, 721, 724."""
    var directory = scratch_dir(String("stream-fields"))
    var held = List[Int]()
    try:
        var root = shards_write(directory, String("dense"), 1, True, Float32(1.0))
        var src = source_new(root)
        held.append(src)
        var m = _regressor(1)
        held.append(m)
        _fit(m, src, _epochs(2))
        require(Int(_attr(m, String("n_iter_"))[0]) == 2, "n_iter_ is not 2")
        var curve = _attr(m, String("loss_curve_"))
        require(len(curve) == 2 and all_finite(curve), "loss_curve_ is not two finite values")
        require(Int(_attr(m, String("n_features_in_"))[0]) == SHARD_LONGEST * SHARD_F, "n_features_in_ is not 8")
        require(len(attr_or_empty(m, String("optimizer_w_"))) == 0, "optimizer_w_ is not None after an adam fit")
        var st = JsonText(source_state(src))
        var n_batches = Int(_attr(src, String("n_batches"))[0])
        require(st.int_of(String("epoch")) == 1 and st.int_of(String("consumed")) == n_batches,
                "the source's state after the fit is not epoch 1, consumed n_batches")
        var lengths: List[Int] = [1, 2, 4]
        var pred = predict_lengths(m, String("predict"), List[Float32](length=24, fill=Float32(0.0)), 3,
                                   SHARD_LONGEST * SHARD_F, SHARD_LONGEST, lengths)
        require(len(pred) == 3, "predict of (3, 4, 2) with lengths is not (3,)")
        # 721 / 724: class indices from the source
        var croot = shards_write(scratch_dir(String("stream-fields-c")), String("classes"), 1, True, Float32(1.0))
        var want: List[Float64] = [0.0, 1.0, 2.0]
        var cm = _classifier(String("cross_entropy"), False)
        held.append(cm)
        _fit_fresh(cm, croot, _epochs(1))
        require(same64(_attr(cm, String("classes_")), want), "a streamed classifier's classes_ are not [0, 1, 2]")
        var nm = _classifier(String("nll"), True)
        held.append(nm)
        _fit_fresh(nm, croot, _epochs(2))
        require(same64(_attr(nm, String("classes_")), want), "an nll classifier's classes_ are not [0, 1, 2]")
        require(all_finite(_attr(nm, String("loss_curve_"))), "the nll loss curve is not finite")
    finally:
        free_all(held)
        drop_dir(directory)
        drop_dir(scratch_dir(String("stream-fields-c")))


def check_sequential_refusals() raises:
    """720, 725, 723."""
    var directory = scratch_dir(String("stream-refusals"))
    var held = List[Int]()
    try:
        var root = shards_write(directory, String("dense"), 1, True, Float32(1.0))
        # 720: X and y beside source=
        var m = _regressor(1)
        held.append(m)
        var src = source_new(root)
        held.append(src)
        var x = List[Float32](length=7 * 8, fill=Float32(0.0))
        var y = List[Float32](length=7, fill=Float32(0.0))
        var kx = _with_source(Kw(), src)
        var no_block = Block()
        # X (7, 4, 2) and y (7,) beside source=: one fit call (native.parity_c_common `pc_fit`)
        var said = pc_fit_refusal(m, x, 7, 8, 4, y, 1, List[Int32](), kx, no_block)
        refused_with(said, "no X or y", "fit(X, y, source=)")
        var two_kw = source_kw(root)
        var two: List[String] = ["steps", "lengths"]
        var at = -1
        for i in range(len(two_kw.keys)):  # small-loop(the source's keywords)
            if two_kw.keys[i] == "inputs":
                at = i
        var replaced = Kw()
        for i in range(len(two_kw.keys)):  # small-loop(the source's keywords)
            if i != at:
                replaced.keys.append(two_kw.keys[i])
                replaced.values.append(two_kw.values[i].copy())
        replaced.put_texts("inputs", two)
        var src2 = pb_new(String("BatchSource"), replaced)
        held.append(src2)
        var m2 = _regressor(1)
        held.append(m2)
        var b0 = Block()
        refused_with(_fit_refusal(m2, src2, Kw(), b0), "inputs=('steps',)", "a source of inputs (steps, lengths)")
        var m3 = _regressor(2)
        held.append(m3)
        var b1 = Block()
        refused_with(_fit_fresh_refusal(m3, root, Kw(), b1), "outputs", "a width-2 model on width-1 targets")
        # 725: the four streamed refusals
        var m4 = _regressor(1)
        held.append(m4)
        var b2 = Block()
        refused_with(_fit_refusal(m4, src, kw_int("batch_size", 4), b2), "no batch_size or shuffle", "batch_size=")
        var b3 = Block()
        b3.f32(List[Float32](length=7, fill=Float32(1.0)), ints1(7))
        refused_with(_fit_refusal(m4, src, Kw(), b3), "no lengths or target_lengths", "lengths=")
        var b4 = Block()
        refused_with(_fit_refusal(m4, src, kw_bool("restore_best_weights", True), b4),
                     "restore_best_weights requires validation_data", "restore_best_weights without validation")
        var b5 = Block()
        for _ in range(4):  # small-loop(lengths, target_lengths, graph, graph_weight absent)
            b5.absent()
        b5.f32(List[Float32](length=16, fill=Float32(0.0)), ints3(2, 4, 2))
        b5.f32(List[Float32](length=2, fill=Float32(0.0)), ints1(2))
        refused_with(_fit_refusal(m4, src, Kw(), b5), "takes (X, y, lengths)", "validation_data (X, y)")
        # 723: a monitor without validation_data
        var e = seq_new(List[Int]())
        held.append(e)
        var g = kw_int("hidden_size", 3)
        g.put_text("output", "final")
        add_ok(e, "gru", g)
        add0(e, "flatten")
        add_ok(e, "linear", kw_int("units", 1))
        var c = kw_text("loss", "mse")
        c.put_text("optimizer", "adam")
        c.put_float("lr", 0.05)
        c.put_int("n_iter_no_change", 2)
        accepted(compile_refusal(e, c), "compile(n_iter_no_change=2)")
        var b6 = Block()
        refused_with(_fit_refusal(e, src, _epochs(2), b6), "monitors validation_data", "n_iter_no_change, no validation")
    finally:
        free_all(held)
        drop_dir(directory)


def check_sequential_resume() raises:
    """726, 719, 728."""
    var directory = scratch_dir(String("stream-resume"))
    var dir_b = scratch_dir(String("stream-resume-b"))
    var dir_c = scratch_dir(String("stream-resume-c"))
    var dir_r = scratch_dir(String("stream-resume-r"))
    var path = scratch_path("stream-m.ckpt")
    var held = List[Int]()
    try:
        var root = shards_write(directory, String("dense"), 1, True, Float32(1.0))
        var whole = _regressor(1)
        held.append(whole)
        var s1 = source_new(root)
        held.append(s1)
        _fit(whole, s1, _epochs(2))
        # 726: 3 steps, checkpoint, from_checkpoint, 5 more with resume
        var part = _regressor(1)
        held.append(part)
        var s2 = source_new(root)
        held.append(s2)
        var k3 = _epochs(2)
        k3.put_int("steps", 3)
        _fit(part, s2, k3)
        save_checkpoint(part, path)
        var back = from_checkpoint(path)
        held.append(back)
        var s3 = source_new(root)
        held.append(s3)
        var k5 = _epochs(2)
        k5.put_int("steps", 5)
        k5.put_bool("resume", True)
        _fit(back, s3, k5)
        var names: List[String] = ["params_", "optimizer_m_", "optimizer_v_"]
        for i in range(3):  # small-loop(3 fields)
            require(_same_attr(back, whole, names[i]), "the resumed " + names[i] + " differs from the uninterrupted fit")
        # 719: resume on other data, or on unsealed shards
        var m = _regressor(1)
        held.append(m)
        var sa = source_new(root)
        held.append(sa)
        var k2 = _epochs(1)
        k2.put_int("steps", 2)
        _fit(m, sa, k2)
        var twin = shards_write(dir_b, String("dense"), 1, True, Float32(2.0))
        var st = source_new(twin)
        held.append(st)
        var kr = _epochs(1)
        kr.put_bool("resume", True)
        var b1 = Block()
        refused_with(_fit_refusal(m, st, kr, b1), "not the data the checkpoint was saved with", "resume on other data")
        var loose = shards_write(dir_c, String("dense"), 1, False, Float32(1.0))
        var sl = source_new(loose)
        held.append(sl)
        var b2 = Block()
        refused_with(_fit_refusal(m, sl, kr, b2), "records no content digest", "resume on unsealed shards")
        # 728: steps=1 loops over one source equal one call
        var src = source_new(root)
        held.append(src)
        var loop_m = _regressor(1)
        held.append(loop_m)
        var k1 = _epochs(2)
        k1.put_int("steps", 1)
        _fit(loop_m, src, k1)
        var n_batches = Int(_attr(src, String("n_batches"))[0])
        var k1r = _epochs(2)
        k1r.put_int("steps", 1)
        k1r.put_bool("resume", True)
        for _ in range(2 * n_batches - 1):  # driver-loop: over one-step fits of the old test
            _fit(loop_m, src, k1r)
        for i in range(3):  # small-loop(3 fields)
            require(_same_attr(loop_m, whole, names[i]), "steps=1 loop " + names[i] + " differs from one call")
        var rroot = shards_write(dir_r, String("steps"), 1, True, Float32(1.0))
        var once = _gru(String("GRURegressor"), _gru_kw())
        held.append(once)
        var ro = source_new(rroot)
        held.append(ro)
        _partial(once, ro, 4)
        var est = _gru(String("GRURegressor"), _gru_kw())
        held.append(est)
        var rs = source_new(rroot)
        held.append(rs)
        for _ in range(4):  # small-loop(4 one-step partial fits)
            _partial(est, rs, 1)
        require(_same_attr(est, once, String("params_")), "partial_fit steps=1 loop differs from one call of 4 steps")
    finally:
        free_all(held)
        drop_file(path)
        drop_dir(dir_b)
        drop_dir(dir_c)
        drop_dir(dir_r)
        drop_dir(directory)


def check_sequential_validation() raises:
    """727: validation_data leaves training as it is; restore_best_weights keeps the best epoch's parameters."""
    var directory = scratch_dir(String("stream-validation"))
    var held = List[Int]()
    try:
        var root = shards_write(directory, String("dense"), 1, True, Float32(1.0))
        var plain = _regressor(1)
        held.append(plain)
        var s1 = source_new(root)
        held.append(s1)
        _fit(plain, s1, _epochs(3))
        var seen = _regressor(1)
        held.append(seen)
        var s2 = source_new(root)
        held.append(s2)
        var v1 = _validation_block(4, SHARD_LONGEST, True, False)
        _fit_block(seen, s2, _epochs(3), v1)
        require(_same_attr(seen, plain, String("params_")), "validation_data changed the training")
        require(Int(_attr(seen, String("epochs_run_"))[0]) == 3, "epochs_run_ is not 3")
        require(all_finite(_attr(seen, String("validation_loss_curve_"))), "validation_loss_curve_ is not finite")
        var kept = _regressor(1)
        held.append(kept)
        var s3 = source_new(root)
        held.append(s3)
        var v2 = _validation_block(4, SHARD_LONGEST, True, False)
        var kk = _epochs(3)
        kk.put_bool("restore_best_weights", True)
        _fit_block(kept, s3, kk, v2)
        var best = Int(_attr(kept, String("best_epoch_"))[0])
        var reference = _regressor(1)
        held.append(reference)
        var s4 = source_new(root)
        held.append(s4)
        _fit(reference, s4, _epochs(best))
        require(_same_attr(kept, reference, String("params_")), "restore_best_weights is not the best epoch's fit")
    finally:
        free_all(held)
        drop_dir(directory)


# ---------------------------------------------------------------------------------------------------------- recurrent


def check_recurrent_fit() raises:
    """716, 713."""
    var directory = scratch_dir(String("stream-gru"))
    var cdir = scratch_dir(String("stream-gru-c"))
    var held = List[Int]()
    try:
        var root = shards_write(directory, String("steps"), 1, True, Float32(1.0))
        var k = kw_text("output", "sequence")
        k.put_int("max_epochs", 2)
        var est = _gru(String("GRURegressor"), k)
        held.append(est)
        var src = source_new(root)
        held.append(src)
        _fit(est, src, Kw())
        var nb = Int(_attr(src, String("n_batches"))[0])
        require(len(_attr(est, String("loss_curve_"))) == 2 * nb, "loss_curve_ is not two passes of batches")
        require(Int(_attr(est, String("n_timesteps_"))[0]) == SHARD_LONGEST, "n_timesteps_ is not 4")
        var g = _gru(String("GRURegressor"), _gru_kw())
        held.append(g)
        var b1 = Block()
        b1.f32(List[Float32](length=7, fill=Float32(1.0)), ints1(7))
        refused_with(_fit_fresh_refusal(g, root, Kw(), b1), "no lengths", "fit(source=, lengths=)")
        var said = String("")
        var w6 = List[Float32](length=6, fill=Float32(1.0))
        try:
            _fit_fresh_weights(g, root, w6, 6, 1)
        except error:
            said = String(error)
        refused_with(said, "one weight a record of the source", "sample_weight of 6 for 7 records")
        var b3 = Block()
        b3.absent()
        b3.f32(List[Float32](length=24, fill=Float32(0.0)), ints3(1, 6, 4))
        refused_with(_fit_fresh_refusal(g, root, Kw(), b3), "h_0 must have shape", "h_0 of 6 records")
        var ek = kw_text("output", "sequence")
        ek.put_bool("early_stopping", True)
        var es = _gru(String("GRURegressor"), ek)
        held.append(es)
        var b4 = Block()
        refused_with(_fit_fresh_refusal(es, root, Kw(), b4), "early_stopping needs validation_data",
                     "early_stopping without validation")
        var cl = _gru(String("GRUClassifier"), Kw())
        held.append(cl)
        var b5 = Block()
        refused_with(_fit_fresh_refusal(cl, root, Kw(), b5), "one class index a record",
                     "a classifier on step targets")
        # 713: classes_ are the indices
        var croot = shards_write(cdir, String("classes"), 1, True, Float32(1.0))
        var c1 = _gru(String("GRUClassifier"), kw_int("max_epochs", 1))
        held.append(c1)
        _fit_fresh(c1, croot, Kw())
        var want: List[Float64] = [0.0, 1.0, 2.0]
        require(same64(_attr(c1, String("classes_")), want), "a streamed GRUClassifier's classes_ are not [0, 1, 2]")
        require(Int(_attr(c1, String("n_outputs_"))[0]) == 3, "n_outputs_ is not 3")
    finally:
        free_all(held)
        drop_dir(directory)
        drop_dir(cdir)


def _tagger_with(extra: Kw) raises -> Int:
    var k = _tagger_kw()
    for i in range(len(extra.keys)):  # small-loop(a few keywords)
        k.keys.append(extra.keys[i])
        k.values.append(extra.values[i].copy())
    return _gru(String("GRUClassifier"), k)


def _class_weight(w0: Float64, w1: Float64, w2: Float64) -> Kw:
    """class_weight={0: w0, 1: w1, 2: w2}: a DICT with numeric keys (keys empty, numbers n keys then n values)."""
    var numbers: List[Float64] = [0.0, 1.0, 2.0, w0, w1, w2]
    var kw = Kw()
    kw.keys.append("class_weight")
    kw.values.append(dict_value(List[String](), numbers, List[String]()))
    return kw^


def check_recurrent_weights() raises:
    """712, 711, 717."""
    var directory = scratch_dir(String("stream-weights"))
    var rdir = scratch_dir(String("stream-weights-r"))
    var held = List[Int]()
    try:
        var root = _classes_by_step(directory)
        var plain = _tagger_with(Kw())
        held.append(plain)
        _fit_fresh(plain, root, Kw())
        # 712: weights of 1 are the unweighted fit; other weights move it; a regressor refuses class_weight
        var ones = _tagger_with(_class_weight(1.0, 1.0, 1.0))
        held.append(ones)
        _fit_fresh(ones, root, Kw())
        require(_same_attr(ones, plain, String("params_")), "class_weight of ones differs from the unweighted fit")
        var weighted = _tagger_with(_class_weight(1.0, 3.0, 0.5))
        held.append(weighted)
        _fit_fresh(weighted, root, Kw())
        require(not _same_attr(weighted, plain, String("params_")), "class_weight did not move the fit")
        require(all_finite(_attr(weighted, String("loss_curve_"))), "the weighted loss curve is not finite")
        var rk = _class_weight(2.0, 1.0, 1.0)
        var reg = String("")
        try:
            var r = _gru(String("GRURegressor"), rk)
            held.append(r)
            var droot = shards_write(rdir, String("dense"), 1, True, Float32(1.0))
            var b = Block()
            reg = _fit_fresh_refusal(r, droot, Kw(), b)
        except error:
            reg = String(error)
        refused_with(reg, "class_weight is for classifiers", "GRURegressor(class_weight=)")
        # 711: 'balanced' == the counted dict: weight_c = float32(total / (3 * count_c)) over the valid steps
        var counts = _valid_step_counts()
        var total = counts[0] + counts[1] + counts[2]
        var wts = List[Float64]()
        for c in range(3):  # small-loop(3 classes)
            wts.append(Float64(Float32(Float64(total) / (3.0 * Float64(counts[c])))))
        var balanced = _tagger_with(kw_text("class_weight", "balanced"))
        held.append(balanced)
        _fit_fresh(balanced, root, Kw())
        var given = _tagger_with(_class_weight(wts[0], wts[1], wts[2]))
        held.append(given)
        _fit_fresh(given, root, Kw())
        require(_same_attr(balanced, given, String("params_")), "'balanced' differs from the counted dict")
        # 717: sample_weight a record / a step, and h_0 a record
        var n = _source_int(root, String("n_records"))
        var w1 = List[Float32](length=n, fill=Float32(1.0))
        var e1 = _tagger_with(Kw())
        held.append(e1)
        _fit_fresh_weights(e1, root, w1, n, 1)
        require(_same_attr(e1, plain, String("params_")), "sample_weight of ones differs from the unweighted fit")
        var w = List[Float32](capacity=n)
        var ws = List[Float32](capacity=n * SHARD_LONGEST)
        for i in range(n):  # small-loop(7 records)
            w.append(Float32(i + 1) / Float32(4.0))
            for _ in range(SHARD_LONGEST):  # small-loop(4 steps)
                ws.append(Float32(i + 1) / Float32(4.0))
        var by_record = _tagger_with(Kw())
        held.append(by_record)
        _fit_fresh_weights(by_record, root, w, n, 1)
        var by_step = _tagger_with(Kw())
        held.append(by_step)
        # one weight a step as the (n_records, max_length) matrix (lane w35-core: the Mojo adapter describes a matrix
        # sample_weight with its shape and the core takes it whole for a sequence estimator; the flat-vector
        # workaround of fae6460ca9 is gone)
        _fit_fresh_weights(by_step, root, ws, n, SHARD_LONGEST)
        require(_same_attr(by_record, by_step, String("params_")), "a weight a record differs from it at every step")
        require(not _same_attr(by_record, plain, String("params_")), "sample_weight did not move the fit")
        # lane w35-core: an estimator that takes one weight a ROW refuses a matrix sample_weight in words naming its
        # shape (was read as its first rows' values): LinearRegression on 6 rows given a 6 x 2 weight
        var lr = pb_new(String("LinearRegression"), Kw())
        held.append(lr)
        var lx: List[Float32] = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        var ly: List[Float32] = [1.0, 3.0, 5.0, 7.0, 9.0, 11.0]
        var lw = List[Float32](length=12, fill=Float32(1.0))
        var matrix_words = String("")
        var lm = _adopt(lr)
        try:
            var lb = Block()
            var numbers = List[Int64]()
            var made = List[Int]()
            var kw = Kw()
            _ = lm._admit(MEMBER_OP_FIT, -1, MemberMatrix(Int(lx.unsafe_ptr()), 6, 1, MEMBER_F32),
                          MemberMatrix(Int(ly.unsafe_ptr()), 6, 1, MEMBER_F32),
                          MemberMatrix(Int(lw.unsafe_ptr()), 6, 2, MEMBER_F32), kw.keys, kw.values, lb.carrays(),
                          List[Bool](), List[String](), False, numbers, made)
        except error:
            matrix_words = String(error)
        finally:
            _give_back(lm)
        _ = len(lx) + len(ly) + len(lw)  # read through their views by the refused call
        refused_with(matrix_words, "Sample weights must be 1D array or scalar: sample_weight has shape (6, 2)",
                     "LinearRegression.fit(sample_weight=<6 x 2>)")
        var h0 = List[Float32](capacity=n * 4)
        for i in range(n * 4):  # small-loop(28 values)
            h0.append(Float32(i % 5 - 2) / Float32(4.0))
        var started = _tagger_with(Kw())
        held.append(started)
        var hb = Block()
        hb.absent()
        hb.f32(h0, ints3(1, n, 4))
        _fit_fresh_block(started, root, Kw(), hb)
        require(all_finite(_attr(started, String("loss_curve_"))), "the h_0 fit's loss curve is not finite")
        require(not _same_attr(started, plain, String("params_")), "h_0 did not move the fit")
    finally:
        free_all(held)
        drop_dir(directory)
        drop_dir(rdir)


def check_recurrent_validation() raises:
    """718, 714."""
    var directory = scratch_dir(String("stream-gru-validation"))
    var held = List[Int]()
    try:
        var root = _classes_by_step(directory)
        var plain = _tagger_with(Kw())
        held.append(plain)
        _fit_fresh(plain, root, Kw())
        # 718: the GRU fit's arrays are [lengths, h_0, c_0, validation_data ...]
        var seen = _tagger_with(Kw())
        held.append(seen)
        var vb = _validation_block(3, SHARD_LONGEST, True, True)
        _fit_fresh_block(seen, root, kw_bool("restore_best", False), vb)
        require(_same_attr(seen, plain, String("params_")), "validation_data changed the training")
        var vl = _attr(seen, String("validation_loss_"))
        require(len(vl) == 2 and all_finite(vl), "validation_loss_ is not two finite values")
        var arg = 0
        for i in range(1, len(vl)):  # small-loop(2 values)
            if vl[i] < vl[arg]:
                arg = i
        require(Int(_attr(seen, String("best_epoch_"))[0]) == 1 + arg, "best_epoch_ is not 1 + argmin")
        var t1 = _tagger_with(Kw())
        held.append(t1)
        var nb1 = _validation_block(3, SHARD_LONGEST, False, True)
        refused_with(_fit_fresh_refusal(t1, root, Kw(), nb1), "needs the validation sequences' lengths",
                     "validation without lengths")
        var nb2 = _validation_block(3, 3, True, True)
        refused_with(_fit_fresh_refusal(t1, root, Kw(), nb2), "padded to the source's max_length",
                     "validation of 3 steps")
        # 714: early stopping after one pass without an improvement of 1e9; restore_best is the best pass's fit
        var nb = _source_int(root, String("n_batches"))
        var ek = kw_bool("early_stopping", True)
        ek.put_int("n_iter_no_change", 1)
        ek.put_float("tol", 1e9)
        var stopped = _tagger_with(ek)
        held.append(stopped)
        var sb = _validation_block(3, SHARD_LONGEST, True, True)
        _fit_fresh_block(stopped, root, kw_bool("restore_best", False), sb)
        require(len(_attr(stopped, String("validation_loss_"))) == 2, "early stopping did not stop after 2 passes")
        require(len(_attr(stopped, String("loss_curve_"))) == 2 * nb, "the stopped loss curve is not 2 passes")
        var kept = _tagger_with(Kw())
        held.append(kept)
        var kb = _validation_block(3, SHARD_LONGEST, True, True)
        _fit_fresh_block(kept, root, kw_bool("restore_best", True), kb)
        var best = Int(_attr(kept, String("best_epoch_"))[0])
        var rk = _gru_kw()
        rk.put_int("max_epochs", best)
        var reference = _gru(String("GRUClassifier"), rk)
        held.append(reference)
        _fit_fresh(reference, root, Kw())
        require(_same_attr(kept, reference, String("params_")), "restore_best is not the best pass's fit")
    finally:
        free_all(held)
        drop_dir(directory)


# ---------------------------------------------------------------------------------------------------------- source = arrays


def _array_steps() -> List[Float32]:
    """The fixture's 7 records as one X of shape (7, SHARD_LONGEST, SHARD_F), in the source's record order (shard 0's
    records, then shard 1's), zeros past each record's length: element (o + s) F + f of shard k (o the record's first
    step in its shard) is (i % 7 - 3) / 4 + k, the words `shards_write` (scale 1) and `_classes_by_step` write."""
    var x = List[Float32](capacity=7 * SHARD_LONGEST * SHARD_F)
    for k in range(2):  # small-loop(two shards)
        var lengths = shard_lengths(k)
        var o = 0
        for r in range(len(lengths)):  # small-loop(a shard's records)
            for s in range(SHARD_LONGEST):  # small-loop(a record's padded steps)
                for f in range(SHARD_F):  # small-loop(the features)
                    if s < lengths[r]:
                        var i = (o + s) * SHARD_F + f
                        x.append(Float32(1.0) * Float32(i % 7 - 3) / Float32(4.0) + Float32(k))
                    else:
                        x.append(Float32(0.0))
            o += lengths[r]
    return x^


def _array_step_targets() -> List[Float32]:
    """`shards_write(..., "steps", 1, ...)`'s targets as one (7, SHARD_LONGEST) y: word i of shard k's target rows
    is (i % 5) / 5."""
    var y = List[Float32](capacity=7 * SHARD_LONGEST)
    for k in range(2):  # small-loop(two shards)
        for i in range(len(shard_lengths(k)) * SHARD_LONGEST):  # small-loop(a shard's target words)
            y.append(Float32(i % 5) / Float32(5.0))
    return y^


def _array_step_labels() -> List[Int32]:
    """`_classes_by_step`'s targets as one (7, SHARD_LONGEST) int32 y: word i of shard k is (i * 5 + k) % 3."""
    var y = List[Int32](capacity=7 * SHARD_LONGEST)
    for k in range(2):  # small-loop(two shards)
        for i in range(len(shard_lengths(k)) * SHARD_LONGEST):  # small-loop(a shard's target words)
            y.append(Int32((i * 5 + k) % 3))
    return y^


def _array_lengths() -> List[Int]:
    var lengths = List[Int]()
    for k in range(2):  # small-loop(two shards)
        var shard = shard_lengths(k)
        for r in range(len(shard)):  # small-loop(a shard's records)
            lengths.append(shard[r])
    return lengths^


def _array_fit_op(handle: Int, operation: Int, y: List[Float32], labels: List[Int32]) raises:
    """fit / partial_fit(X, y, lengths=) of the fixture's records given as arrays: X (7, 4, 2) as `_array_steps`, y a
    target a step (float32 (7, 4), or int32 class labels (7, 4) when `labels` is given), lengths the records'
    lengths in the fit's array block ([0] lengths). One mojolearn_member_call_named of the op."""
    var x = _array_steps()
    var n = len(_array_lengths())
    var xm = MemberMatrix(Int(x.unsafe_ptr()), n, SHARD_LONGEST * SHARD_F, MEMBER_F32)
    xm.steps = SHARD_LONGEST
    var ym = MemberMatrix(Int(y.unsafe_ptr()), n, SHARD_LONGEST, MEMBER_F32)
    if len(labels) > 0:
        ym = MemberMatrix(Int(labels.unsafe_ptr()), n, SHARD_LONGEST, MEMBER_I32)
    var block = Block()
    block.i64(_array_lengths(), ints1(n))
    var kw = Kw()
    var m = _adopt(handle)
    try:
        var numbers = List[Int64]()
        var made = List[Int]()
        var answer = m._admit(operation, -1, xm, ym, MemberMatrix(), kw.keys, kw.values, block.carrays(),
                              List[Bool](), List[String](), False, numbers, made)
        _ = answer.value
    finally:
        _give_back(m)
    _ = len(x)
    _ = len(y)
    _ = len(labels)
    block.keep()


def _ordered_source(root: String) raises -> Int:
    """BatchSource(root, 2, inputs=('steps',), target='targets', shuffle=False): records in order, consecutive pairs
    across the two shards (bucket_batches 1), the order the array fit takes with shuffle=False and batch_size=2."""
    var kw = kw_text("path", root)
    kw.put_int("batch_size", 2)
    var inputs: List[String] = ["steps"]
    kw.put_texts("inputs", inputs)
    kw.put_text("target", "targets")
    kw.put_bool("shuffle", False)
    return pb_new(String("BatchSource"), kw)


def _ordered_estimator(name: String) raises -> Int:
    """`name`(hidden_size=3, output='sequence', learning_rate=0.05, random_state=0, batch_size=2, shuffle=False,
    max_epochs=2): the batches of the array fit are the ordered source's, two passes of four batches."""
    var k = kw_int("hidden_size", 3)
    k.put_text("output", "sequence")
    k.put_float("learning_rate", 0.05)
    k.put_int("random_state", 0)
    k.put_int("batch_size", 2)
    k.put_bool("shuffle", False)
    k.put_int("max_epochs", 2)
    return pb_new(name, k)


def _source_equals_arrays(name: String, root: String, y: List[Float32], labels: List[Int32],
                          mut held: List[Int]) raises:
    """`name`.fit(source=) equals `name`.fit(X, y, lengths=) on the same records (parameters and every step's loss,
    word for word), and partial_fit(source=, steps=2) twice (the second resuming at the position the first saved)
    equals one partial_fit(X, y, lengths=) (one pass of four batches): the same steps on the same batches."""
    var streamed = _ordered_estimator(name)
    held.append(streamed)
    var src = _ordered_source(root)
    held.append(src)
    _fit(streamed, src, Kw())
    var arrays = _ordered_estimator(name)
    held.append(arrays)
    _array_fit_op(arrays, MEMBER_OP_FIT, y, labels)
    require(_same_attr(streamed, arrays, String("params_")), name + ".fit(source=) differs from fit(X, y, lengths=)")
    var curve = _attr(streamed, String("loss_curve_"))
    require(len(curve) == 8 and all_finite(curve), name + ".fit(source=)'s loss_curve_ is not 8 finite steps")
    require(_same_attr(streamed, arrays, String("loss_curve_")),
            name + ".fit(source=)'s step losses differ from fit(X, y, lengths=)'s")
    var parted = _ordered_estimator(name)
    held.append(parted)
    var ps = _ordered_source(root)
    held.append(ps)
    _partial(parted, ps, 2)
    _partial(parted, ps, 2)
    var once = _ordered_estimator(name)
    held.append(once)
    _array_fit_op(once, MEMBER_OP_PARTIAL_FIT, y, labels)
    require(_same_attr(parted, once, String("params_")),
            name + ".partial_fit(source=, steps=2) twice differs from one partial_fit(X, y, lengths=)")


def check_recurrent_source_equals_arrays() raises:
    """LSTMRegressor, RNNRegressor, LSTMClassifier and RNNClassifier: fit(source=) and partial_fit(source=, steps=)
    against the same fit given arrays (the GRU estimators' streamed fits are checked above and by their verify
    tests)."""
    var directory = scratch_dir(String("stream-arrays"))
    var cdir = scratch_dir(String("stream-arrays-c"))
    var held = List[Int]()
    try:
        var root = shards_write(directory, String("steps"), 1, True, Float32(1.0))
        var croot = _classes_by_step(cdir)
        var y = _array_step_targets()
        var labels = _array_step_labels()
        var none_y = List[Float32]()
        var none_labels = List[Int32]()
        _source_equals_arrays(String("LSTMRegressor"), root, y, none_labels, held)
        _source_equals_arrays(String("RNNRegressor"), root, y, none_labels, held)
        _source_equals_arrays(String("LSTMClassifier"), croot, none_y, labels, held)
        _source_equals_arrays(String("RNNClassifier"), croot, none_y, labels, held)
    finally:
        free_all(held)
        drop_dir(directory)
        drop_dir(cdir)


def _run(mut failures: Failures, name: String, which: Int):
    failures.ran += 1
    try:
        if which == 0:
            check_sequential_fields()
        elif which == 1:
            check_sequential_refusals()
        elif which == 2:
            check_sequential_resume()
        elif which == 3:
            check_sequential_validation()
        elif which == 4:
            check_recurrent_fit()
        elif which == 5:
            check_recurrent_weights()
        elif which == 6:
            check_recurrent_validation()
        else:
            check_recurrent_source_equals_arrays()
    except error:
        failures.note(name, error)


def run_checks() raises:
    var failures = Failures()
    var names: List[String] = ["sequential_fields", "sequential_refusals", "sequential_resume",
                               "sequential_validation", "recurrent_fit", "recurrent_weights", "recurrent_validation",
                               "recurrent_source_equals_arrays"]
    for k in range(len(names)):  # small-loop(8 checks)
        _run(failures, names[k], k)
    failures.raise_if_any(String("parity_c stream"))
