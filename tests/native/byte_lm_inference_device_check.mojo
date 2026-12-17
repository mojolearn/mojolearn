# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A byte language model's logits, next bytes and loss where they are computed, through the C functions (2026-12-17):
SmallByteLanguageModelTrainer.for_inference keeps its parameters on a GPU, uploaded once per model, and every route
(the for_inference model, a trainer's resident session, a trainer's stateless route) picks the next byte and masks a
ragged batch's logits on the device, downloading only the answer (training/byte_lm_inference.mojo,
training/byte_lm_logits.mojo `_logits_answer`). On the CPU column the same calls run the host dispatch: the same
answers, which this check writes down.

THE MODEL, worked out by hand. Shape: batch 2, length 4, d_model 4, two heads of 2, one kv head, intermediate 4, one
layer, vocabulary 8 (168 parameters: embed 32, the block 104, lm_head 32). Every block tensor is zero, so each
norm's output is zero, the attention and the MLP add exact zeros, and the block's output is its input: the embedding
row (no final norm in this model). Embedding row i is (1 + i // 4) at column i % 4 and zero elsewhere; lm_head row v
is H[v][k] = ((v + 2k) mod 5) - 2. So the logit of byte v after id i is (1 + i // 4) * H[v][i % 4], a small integer,
exact in float32 on every column; the next byte after id i is, by i % 4: 0 -> 4, 1 -> 2 (a tie with 7: the lowest
wins), 2 -> 0 (a tie with 5), 3 -> 3. The loss is the mean over the [2, 4] rows of logsumexp(logits) - logit[target],
worked out here in float64 and held to 1e-5 (the cross-entropy's own float32 sums round it).

THE CALLS, several in a row on one model, so a kept session and a kept scratch are read again: logits of batches
(1, 4), (2, 4), (3, 2) and (1, 4) again (the scratch rebuilt for each new shape, then for the first again), next
bytes whole and ragged (lengths [2, 4]: row 0 picked at position 1), ragged logits (row 0's positions 2 and 3 are
+0.0, the rest the whole batch's), the loss twice (the same bits) and loss_bits (the loss's bits).

THE UPLOADS (training/byte_lm_inference_count.mojo): on a GPU column a model's parameters go up once, at its first
call, and stay: every later call of it uploads nothing, a second model uploads once more. The CPU column uploads none.

Planted faults this catches (tools/identity_lanes/native_faults.checks): the ragged mask zeroing from the position
after the length (training/sabotage/byte_ragged_mask_off_by_one.patch: row 0's position 2 keeps its logits, GPU
column), and a model that uploads its parameters on every call (training/sabotage/byte_inference_upload_per_call.patch:
the upload count grows with the calls, GPU column), and a GPU loss divided by the rows with an ignored target counted
(training/sabotage/byte_inference_loss_rows_divisor.patch, audit w452a). Also caught, by the values: a pick at the
last padded position instead of the last real one, a pick that breaks ties to the highest byte, a loss that reads
the moments or another model's parameters, a scratch kept across a shape change.

Light fixture: 168 parameters, at most 3 x 4 ids; nothing to split across cores.
"""
from std.math import exp, log
from std.memory import bitcast
from std.testing import TestSuite
from checks.native_tests.testsuite_base import require
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from mojo_api.member import Member, NamedOutputs, named_int, named_bool, named_text, named_array, named_integers
from mojo_api.estimators_generated import ByteLanguageModelConfig
from mojo_api.values import MemberMatrix, SchemaValue
from mojo_api.capi_extern import MEMBER_I32, MEMBER_OP_TRANSFORM, MEMBER_OP_SCORE
from training.byte_lm_inference_count import byte_inference_uploads

comptime _BATCH = 2
comptime _LENGTH = 4
comptime _D = 4
comptime _VOCAB = 8
comptime _N = 168
comptime _HEAD = 136  # lm_head's offset: embed 32 + the block's 104
# the trainer's queries (training/byte_lm_member.mojo LM_Q_*)
comptime _Q_EVALUATE = 3
comptime _Q_LOGITS = 4
comptime _Q_NEXT = 5
comptime _Q_LOSS_BITS = 21
comptime _Q_CLOSE = 8


def _config(length: Int = _LENGTH) raises -> ByteLanguageModelConfig:
    return ByteLanguageModelConfig(batch=_BATCH, length=length, d_model=_D, n_heads=2, n_kv=1, head_dim=2,
                                   intermediate=4, n_layers=1, vocab_size=_VOCAB)


def _head(v: Int, k: Int) -> Int:
    return (v + 2 * k) % 5 - 2


def _parameters() -> List[Float64]:
    """The model of the module note, in registry order (embed, the block's nine tensors, lm_head)."""
    var p = List[Float64](length=_N, fill=0.0)
    for i in range(_VOCAB):  # small-loop(embedding rows)
        p[i * _D + i % _D] = Float64(1 + i // 4)
    for v in range(_VOCAB):  # small-loop(head rows)
        for k in range(_D):  # small-loop(head columns)
            p[_HEAD + v * _D + k] = Float64(_head(v, k))
    return p^


def _logit(token: Int, v: Int) -> Float64:
    """The hand logit of byte v after id `token` (module note)."""
    return Float64((1 + token // 4) * _head(v, token % 4))


def _next_after(token: Int) -> Int:
    """The hand next byte after id `token`: the first maximum of its logits (ties to the lowest byte)."""
    var best = 0
    for v in range(1, _VOCAB):  # small-loop(vocabulary)
        if _logit(token, v) > _logit(token, best):
            best = v
    return best


def _model(length: Int = _LENGTH) raises -> Member:
    """SmallByteLanguageModelTrainer.for_inference of the hand model (its shape's `length`), on this library's
    column."""
    var cfg = _config(length)
    var keys: List[String] = ["parameters", "shape"]
    var values = List[SchemaValue]()
    values.append(named_array(_parameters(), 0))
    values.append(cfg.member.estimator_value())
    var m = Member(String("SmallByteLanguageModelTrainer.for_inference"), keys^, values^)
    _ = cfg.member.handle  # the config's state lives through the construction that reads it (AGENTS.md part 6)
    return m^


def _trainer(resident: Bool) raises -> Member:
    """A SmallByteLanguageModelTrainer of the hand model with `resident` (False: the stateless route, operation 7)."""
    var cfg = _config()
    var keys: List[String] = ["parameters", "data_schedule", "shape", "resident"]
    var values = List[SchemaValue]()
    values.append(named_array(_parameters(), 0))
    values.append(named_text("{\"test\": \"device-answer\"}"))
    values.append(cfg.member.estimator_value())
    values.append(named_bool(resident))
    var m = Member(String("SmallByteLanguageModelTrainer"), keys^, values^)
    _ = cfg.member.handle
    return m^


def _call(mut m: Member, op: Int, query: Int, ids: List[Int32], rows: Int, cols: Int, lengths: List[Int64]) raises \
        -> NamedOutputs:
    var keys = List[String]()
    var values = List[SchemaValue]()
    if len(lengths) > 0:
        keys.append(String("lengths"))
        values.append(named_integers(lengths, 0))
    var r = m.call_named(op, query, MemberMatrix(Int(ids.unsafe_ptr()), rows, cols, MEMBER_I32), MemberMatrix(),
                         MemberMatrix(), keys, values, MemberMatrix(), MemberMatrix())
    _ = len(ids)
    return r^


def _ids(rows: Int, cols: Int, seed: Int) -> List[Int32]:
    var x = List[Int32](length=rows * cols, fill=0)
    for i in range(rows * cols):  # small-loop(ids)
        x[i] = Int32((i * 3 + seed) % _VOCAB)
    return x^


def _check_logits(got: List[Float64], ids: List[Int32], rows: Int, cols: Int, lengths: List[Int64],
                  label: String) raises:
    """`got` [rows, cols, vocab] against the hand logits; with `lengths`, +0.0 at and after each row's length."""
    require(len(got) == rows * cols * _VOCAB, label + ": " + String(len(got)) + " logits, want "
            + String(rows * cols * _VOCAB))
    for r in range(rows):  # small-loop(rows)
        var real = Int(lengths[r]) if len(lengths) > 0 else cols
        for t in range(cols):  # small-loop(positions)
            for v in range(_VOCAB):  # small-loop(vocabulary)
                var at = (r * cols + t) * _VOCAB + v
                var want = _logit(Int(ids[r * cols + t]), v) if t < real else 0.0
                require(got[at] == want, label + ": row " + String(r) + " position " + String(t) + " byte "
                        + String(v) + " is " + String(got[at]) + ", the hand model gives " + String(want))


def _check_next(got: List[Int], ids: List[Int32], rows: Int, cols: Int, lengths: List[Int64], label: String) raises:
    require(len(got) == rows, label + ": " + String(len(got)) + " next bytes, want " + String(rows))
    for r in range(rows):  # small-loop(rows)
        var last = (Int(lengths[r]) if len(lengths) > 0 else cols) - 1
        var want = _next_after(Int(ids[r * cols + last]))
        require(got[r] == want, label + ": row " + String(r) + " next byte " + String(got[r]) + ", the hand model "
                + "gives " + String(want))


def _hand_loss(ids: List[Int32]) -> Float64:
    """The mean of logsumexp(logits) - logit[target] over the [batch, length] rows of ids [batch, length + 1] whose
    target is not -100 (ignored: neither summed nor counted, the causal LM loss's MEAN)."""
    var total = 0.0
    var count = 0
    for b in range(_BATCH):  # small-loop(rows)
        for t in range(_LENGTH):  # small-loop(positions)
            var token = Int(ids[b * (_LENGTH + 1) + t])
            var target = Int(ids[b * (_LENGTH + 1) + t + 1])
            if target == -100:
                continue
            count += 1
            var top = _logit(token, 0)
            for v in range(1, _VOCAB):  # small-loop(vocabulary)
                top = max(top, _logit(token, v))
            var sum = 0.0
            for v in range(_VOCAB):  # small-loop(vocabulary)
                sum += exp(_logit(token, v) - top)
            total += top + log(sum) - _logit(token, target)
    return total / Float64(count)


def _logits_route(mut m: Member, label: String) raises:
    """The logits and next-byte calls of one route, several in a row, shapes changing and coming back."""
    var none = List[Int64]()
    var shapes: List[Int] = [1, 4, 2, 4, 3, 2, 1, 4]
    for s in range(4):  # small-loop(four call shapes, the first one again last)
        var rows = shapes[2 * s]
        var cols = shapes[2 * s + 1]
        var ids = _ids(rows, cols, s)
        _check_logits(_call(m, MEMBER_OP_TRANSFORM, _Q_LOGITS, ids, rows, cols, none).f64(String("logits")), ids,
                      rows, cols, none, label + " logits (" + String(rows) + ", " + String(cols) + ")")
        _check_next(_call(m, MEMBER_OP_TRANSFORM, _Q_NEXT, ids, rows, cols, none).ints(String("next")), ids, rows,
                    cols, none, label + " next_bytes (" + String(rows) + ", " + String(cols) + ")")
    var ids = _ids(2, 4, 5)
    var lengths: List[Int64] = [2, 4]
    _check_logits(_call(m, MEMBER_OP_TRANSFORM, _Q_LOGITS, ids, 2, 4, lengths).f64(String("logits")), ids, 2, 4,
                  lengths, label + " ragged logits")
    _check_next(_call(m, MEMBER_OP_TRANSFORM, _Q_NEXT, ids, 2, 4, lengths).ints(String("next")), ids, 2, 4, lengths,
                label + " ragged next_bytes")
    # audit w452a: a row of length 1 (its next byte picked at position 0, every later logit +0.0) beside a row that is
    # whole, at a call length shorter than the shape's; one row alone, ragged at its full length
    var short_ids = _ids(2, 3, 6)
    var short_lengths: List[Int64] = [1, 3]
    _check_logits(_call(m, MEMBER_OP_TRANSFORM, _Q_LOGITS, short_ids, 2, 3, short_lengths).f64(String("logits")),
                  short_ids, 2, 3, short_lengths, label + " ragged logits, a row of length 1")
    _check_next(_call(m, MEMBER_OP_TRANSFORM, _Q_NEXT, short_ids, 2, 3, short_lengths).ints(String("next")),
                short_ids, 2, 3, short_lengths, label + " ragged next_bytes, a row of length 1")
    var one_ids = _ids(1, 4, 7)
    var one_length: List[Int64] = [4]
    _check_next(_call(m, MEMBER_OP_TRANSFORM, _Q_NEXT, one_ids, 1, 4, one_length).ints(String("next")), one_ids, 1, 4,
                one_length, label + " ragged next_bytes, one row")
    # and the whole batch again after the ragged calls (a mask left in a kept scratch would show here)
    _check_logits(_call(m, MEMBER_OP_TRANSFORM, _Q_LOGITS, ids, 2, 4, none).f64(String("logits")), ids, 2, 4, none,
                  label + " logits after the ragged calls")


def test_inference_logits_and_next_bytes() raises:
    var m = _model()
    _logits_route(m, String("for_inference"))


def test_trainer_routes_answer_on_the_device() raises:
    """A trainer's resident session (operations 2 and 6) and its stateless route (operation 7's answer form) give the
    hand model's answers too: the same pick and mask as the for_inference model."""
    var resident = _trainer(True)
    _logits_route(resident, String("resident trainer"))
    var stateless = _trainer(False)
    _logits_route(stateless, String("stateless trainer"))


def test_inference_loss() raises:
    var m = _model()
    var ids = _ids(_BATCH, _LENGTH + 1, 2)
    var none = List[Int64]()
    var first = Float32(_call(m, MEMBER_OP_SCORE, _Q_EVALUATE, ids, _BATCH, _LENGTH + 1, none).value)
    var want = _hand_loss(ids)
    require(abs(Float64(first) - want) <= 1e-5 * max(1.0, abs(want)), "the loss is " + String(first)
            + ", the hand model gives " + String(want))
    # a logits call between the two losses: the loss scratch and the logits scratch are both kept
    _ = _call(m, MEMBER_OP_TRANSFORM, _Q_LOGITS, _ids(1, 3, 1), 1, 3, none)
    var second = Float32(_call(m, MEMBER_OP_SCORE, _Q_EVALUATE, ids, _BATCH, _LENGTH + 1, none).value)
    require(bitcast[DType.uint32](first) == bitcast[DType.uint32](second), "two losses of the same ids differ: "
            + String(first) + " then " + String(second))
    var bits = _call(m, MEMBER_OP_TRANSFORM, _Q_LOSS_BITS, ids, _BATCH, _LENGTH + 1, none).ints(String("bits"))[0]
    require(Int(bitcast[DType.uint32](first)) == bits, "loss_bits is not the loss's bits")


def test_parameters_uploaded_once_per_model() raises:
    """On a GPU column a model's parameters go up at its first call and stay (one upload for every call that follows);
    a second model uploads once. The CPU column uploads none."""
    var per_model = 0 if MEMBER_ROUTE_COLUMN_HOST else 1
    var before = byte_inference_uploads()
    var m = _model()
    require(byte_inference_uploads() == before, "the construction uploaded the parameters (the first call does)")
    _logits_route(m, String("counted model"))
    var ids = _ids(_BATCH, _LENGTH + 1, 3)
    var none = List[Int64]()
    for _ in range(3):  # small-loop(three losses)
        _ = _call(m, MEMBER_OP_SCORE, _Q_EVALUATE, ids, _BATCH, _LENGTH + 1, none)
    var after_one = byte_inference_uploads() - before
    require(after_one == per_model, String(after_one) + " uploads for one model's calls; want "
            + String(per_model) + " (once per model)")
    var other = _model()
    _ = _call(other, MEMBER_OP_TRANSFORM, _Q_LOGITS, _ids(1, 4, 0), 1, 4, none)
    _ = _call(other, MEMBER_OP_SCORE, _Q_EVALUATE, ids, _BATCH, _LENGTH + 1, none)
    var after_two = byte_inference_uploads() - before
    require(after_two == 2 * per_model, String(after_two) + " uploads for two models; want " + String(2 * per_model))
    _ = m^
    _ = other^


def test_inference_loss_ignored_target() raises:
    """audit w452a: an ignored target (-100, admitted where an id is a target alone: the last column) is neither summed
    nor counted, on every column: the mean over row 0's three and row 1's four targets, 7 (a GPU loss divided by the 8
    rows, as before this audit, is 7/8 of it: caught; planted fault training/sabotage/byte_inference_loss_rows_divisor
    .patch)."""
    var m = _model()
    var ids = _ids(_BATCH, _LENGTH + 1, 2)
    ids[_LENGTH] = Int32(-100)  # row 0's last target
    var none = List[Int64]()
    var got = Float32(_call(m, MEMBER_OP_SCORE, _Q_EVALUATE, ids, _BATCH, _LENGTH + 1, none).value)
    var want = _hand_loss(ids)
    require(abs(Float64(got) - want) <= 1e-5 * max(1.0, abs(want)), "the loss with an ignored target is "
            + String(got) + ", the hand model gives " + String(want) + " (the mean over the 7 targets not ignored)")


def test_inference_loss_all_ignored_is_nan() raises:
    """audit w452a (Andrew, 2026-12-17): a batch whose every target is ignored has the loss NaN on every column, as
    PyTorch answers, as the one NaN word 0x7FC00000 (core/nan_canon.mojo NAN_CANON_BITS), in the value and in
    loss_bits; never refused. Shape length 1, so each row's one target is its last column; a second call answers the
    same word, and a loss of the same model on real targets still answers a number after it."""
    var m = _model(1)
    var ids: List[Int32] = [3, -100, 6, -100]
    var none = List[Int64]()
    for k in range(2):  # small-loop(two calls in a row)
        var value = Float32(_call(m, MEMBER_OP_SCORE, _Q_EVALUATE, ids, _BATCH, 2, none).value)
        require(value != value, "call " + String(k) + ": the loss of an all-ignored batch is " + String(value)
                + ", want NaN")
        var bits = _call(m, MEMBER_OP_TRANSFORM, _Q_LOSS_BITS, ids, _BATCH, 2, none).ints(String("bits"))[0]
        require(bits == 0x7FC00000, "call " + String(k) + ": loss_bits of an all-ignored batch is " + hex(bits)
                + ", want the one NaN word 0x7fc00000")
    var real: List[Int32] = [3, 5, 6, 1]
    var after = Float32(_call(m, MEMBER_OP_SCORE, _Q_EVALUATE, real, _BATCH, 2, none).value)
    require(after == after, "a loss on real targets after the all-ignored ones is NaN")


def _refused_with(mut m: Member, query: Int, ids: List[Int32], words: String, label: String) raises:
    var none = List[Int64]()
    var refused = String("")
    try:
        _ = _call(m, MEMBER_OP_TRANSFORM, query, ids, 1, len(ids), none)
    except error:
        refused = String(error)
    require(refused.find(words) >= 0, label + ": want a refusal naming '" + words + "', got '" + refused + "'")


def test_non_finite_logit_refused_on_every_column() raises:
    """audit w452a: a non-finite logit is refused by logits and next_bytes on every column, in one text with its flat
    index (the GPU's device scan; the CPU column's for_inference logits and next bytes answered it before). The hand
    model with lm_head row 0 = 3e38 in every column (finite, admitted): byte 0's logit after id i is
    (1 + i // 4) * 3e38, finite after ids 0..3 and +inf after ids 4..7 (6e38 overflows float32)."""
    var p = _parameters()
    for k in range(_D):  # small-loop(head row 0)
        p[_HEAD + k] = 3.0e38
    var cfg = _config()
    var keys: List[String] = ["parameters", "shape"]
    var values = List[SchemaValue]()
    values.append(named_array(p, 0))
    values.append(cfg.member.estimator_value())
    var m = Member(String("SmallByteLanguageModelTrainer.for_inference"), keys^, values^)
    _ = cfg.member.handle
    var finite: List[Int32] = [1, 2]
    var none = List[Int64]()
    var got = _call(m, MEMBER_OP_TRANSFORM, _Q_NEXT, finite, 1, 2, none).ints(String("next"))
    require(got[0] == 0, "next byte after id 2 is " + String(got[0]) + ", the hand model gives 0 (3e38)")
    var overflow: List[Int32] = [1, 5]  # position 1's byte 0: flat index (0 * 2 + 1) * 8 + 0 = 8
    _refused_with(m, _Q_LOGITS, overflow, String("non-finite logit at flat index 8"), String("logits"))
    _refused_with(m, _Q_NEXT, overflow, String("non-finite logit at flat index 8"), String("next_bytes"))


def test_close_releases_and_the_next_call_uploads_again() raises:
    """audit w452a: close() releases the parameters kept on the device (a trainer's close releases its session); the
    model still answers, its next call uploading them once more on a GPU column, and the same answers. The CPU column
    keeps nothing and uploads nothing."""
    var per_model = 0 if MEMBER_ROUTE_COLUMN_HOST else 1
    var m = _model()
    var ids = _ids(2, 4, 1)
    var none = List[Int64]()
    _check_logits(_call(m, MEMBER_OP_TRANSFORM, _Q_LOGITS, ids, 2, 4, none).f64(String("logits")), ids, 2, 4, none,
                  String("before close"))
    var before = byte_inference_uploads()
    _ = m.call(MEMBER_OP_TRANSFORM, MemberMatrix(), MemberMatrix(), _Q_CLOSE)
    _ = m.call(MEMBER_OP_TRANSFORM, MemberMatrix(), MemberMatrix(), _Q_CLOSE)  # (a second close: nothing open)
    require(byte_inference_uploads() == before, "close uploaded the parameters")
    _check_logits(_call(m, MEMBER_OP_TRANSFORM, _Q_LOGITS, ids, 2, 4, none).f64(String("logits")), ids, 2, 4, none,
                  String("after close"))
    _check_next(_call(m, MEMBER_OP_TRANSFORM, _Q_NEXT, ids, 2, 4, none).ints(String("next")), ids, 2, 4, none,
                String("next_bytes after close"))
    var uploads = byte_inference_uploads() - before
    require(uploads == per_model, String(uploads) + " uploads after close and two calls; want " + String(per_model))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
