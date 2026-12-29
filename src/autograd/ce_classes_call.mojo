# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TOP-LEVEL `mojolearn.cross_entropy` ON THE ONE CROSS-ENTROPY BODY (lane w601a, 2026-12-22).

torch.nn.functional.cross_entropy over class indices with torch's weight= (one per class), ignore_index (-100 by
default), reduction and label_smoothing, and Mojolearn's num_items (Hugging Face's num_items_in_batch: the sum
divided by it, for 'mean' and 'sum') and return_grad (the logits' gradient of the scalar loss). It runs the SAME
body as Session.cross_entropy, on this library's executor: Tape.cross_entropy_classes (the fused class-code loss:
one row launch, the fold, one one-word step forward; one row launch backward), or, for label smoothing or an
ignore_index that is itself a class, the general class loss (autograd/session_loss_options.mojo
slo_cross_entropy_classes), exactly as the Session chooses. Was the training primitive table's
host oracle (training/mojolearn_training_host_impl.mojo ce_loss_host_into), a second body with its own fold order;
bits change for the top-level function, on every column together.

Work: the logits and the targets cross to the executor once, the int32 targets become float codes in one launch
(OP_ONE_HOT's value form), the loss and the gradient cross back once with one wait. A target that is neither a class
nor ignore_index sets the code flag word in the forward's row launch and is refused after that wait (no launch of
its own). Every row ignored: 'mean' is NaN, as torch. Serial by nature: the call's own admission.
"""
from sequence.exec_trait import Exec
from sequence.exec_device import exec_lent, exec_in, exec_out, exec_land, exec_put, exec_free  # lane w923
from sequence.ops import FP, Args, OP_ONE_HOT, dummy_ptr
from autograd.tape import Tape, Tensor
from autograd.ce_classes_body import slo_cross_entropy_classes, slo_soft_cross_entropy
from checks.numerics import identical_div

#: autograd/losses.mojo REDUCTION_MEAN / _SUM / _NONE
comptime _MEAN = 0
comptime _SUM = 1
comptime _NONE = 3


def ce_classes_descriptor[E: Exec](mut ex: E, addrs: List[Int], ip: List[Int], fp: List[Float64]) raises -> Int:
    """The sequence table's SEQ_CROSS_ENTROPY (sequence/sequence_ops_dispatch.mojo): the training functions' entry
    (another library unit) hands its call across by address, nothing copied. addrs = [logits (rows, classes) f32,
    targets (rows) i32, weight (classes) f32 or 0, the loss word (f32) out, the rows losses out or 0, the gradient
    out or 0]; ip = [rows, classes, ignore_index, reduction (0 mean, 1 sum, 3 none), num_items (0: none), want_grad,
    probabilities (1: the targets are (rows, classes) f32)]; fp = [label_smoothing]. Returns rows."""
    if len(addrs) != 6 or len(ip) != 7 or len(fp) != 1:
        raise Error("cross_entropy: requires 6 addresses, 7 integer and 1 float parameters")
    if ip[6] != 0:
        ce_probabilities_call(ex, addrs[0], addrs[1], addrs[2], ip[0], ip[1], ip[3], ip[4], Float32(fp[0]), ip[5] != 0,
                              addrs[3], addrs[4], addrs[5])
        return ip[0]
    ce_classes_call(ex, addrs[0], addrs[1], addrs[2], ip[0], ip[1], ip[2], ip[3], ip[4], Float32(fp[0]), ip[5] != 0,
                    addrs[3], addrs[4], addrs[5])
    return ip[0]


def ce_probabilities_call[E: Exec](
    mut ex: E, logits_at: Int, targets_at: Int, weight_at: Int, rows: Int, classes: Int, reduction: Int, num_items: Int,
    smoothing: Float32, want_grad: Bool, loss_at: Int, rows_at: Int, grad_at: Int,
) raises:
    """The loss of (rows, classes) float32 logits against (rows, classes) float32 class probabilities at `targets_at`:
    Session.cross_entropy(probabilities=True)'s body, slo_soft_cross_entropy (torch's cross_entropy with a floating
    target: the smoothing applied to the given probabilities, the class weights to each term, 'mean' over the rows).
    The other arguments and what is written are `ce_classes_call`'s. The words cross once each way, with one wait."""
    if rows < 1 or classes < 1:
        raise Error("ValueError: cross_entropy logits must be nonempty")
    if reduction != _MEAN and reduction != _SUM and reduction != _NONE:
        raise Error("ValueError: cross_entropy reduction must be 'mean', 'sum' or 'none'")
    var n = rows * classes
    var X = exec_in(ex, logits_at, n)
    var P = exec_in(ex, targets_at, n)
    var tape = Tape()
    var cw: Optional[Tensor] = None
    var W = dummy_ptr()
    if weight_at != 0:
        W = exec_in(ex, weight_at, classes)
        cw = Optional[Tensor](tape.variable(ex, W, 1, classes, False))
    var G = dummy_ptr()
    var z: Tensor
    if want_grad:
        G = exec_out(ex, grad_at, n)
        z = tape.variable_into(ex, X, G, rows, classes)
    else:
        z = tape.variable(ex, X, rows, classes, False)
    var t = tape.variable(ex, P, rows, classes, False)
    var divided = num_items > 0 and reduction != _NONE
    var loss = slo_soft_cross_entropy(tape, ex, z, t, _SUM if divided else reduction, None, cw, smoothing)
    if divided:
        loss = tape.scale(ex, loss, identical_div(Float32(1), Float32(num_items)))
    if want_grad:
        # 'none': each row's gradient of its own loss, the gradient of the rows' sum
        tape.backward(ex, tape.sum(ex, loss) if reduction == _NONE else loss)
    var R = dummy_ptr()
    if reduction == _NONE:
        if exec_lent[E](rows_at):
            R = exec_out(ex, rows_at, rows)
            exec_put(ex, R, tape.value_of(ex, loss), rows)
        else:
            ex.download_async(FP(unsafe_from_address=rows_at), tape.value_of(ex, loss), rows)
    else:
        ex.download_async(FP(unsafe_from_address=loss_at), tape.value_of(ex, loss), 1)
    if want_grad:
        exec_land(ex, grad_at, G, n)
    ex.sync()
    tape.release(ex)
    exec_free(ex, logits_at, X)
    exec_free(ex, targets_at, P)
    if weight_at != 0:
        exec_free(ex, weight_at, W)
    if exec_lent[E](rows_at):
        exec_free(ex, rows_at, R)
    if want_grad:
        exec_free(ex, grad_at, G)


def ce_classes_call[E: Exec](
    mut ex: E, logits_at: Int, targets_at: Int, weight_at: Int, rows: Int, classes: Int, ignore_index: Int,
    reduction: Int, num_items: Int, smoothing: Float32, want_grad: Bool, loss_at: Int, rows_at: Int, grad_at: Int,
) raises:
    """The loss of (rows, classes) float32 logits at `logits_at` against `rows` int32 targets at `targets_at` (host
    memory), with `classes` float32 class weights at `weight_at` (0: none). reduction 0 mean, 1 sum, 3 none.
    num_items > 0 divides the sum ('mean' and 'sum'). Writes the float32 loss word to `loss_at` ('mean' / 'sum') or
    the rows losses to `rows_at` ('none'), and with `want_grad` the (rows, classes) gradient to `grad_at`."""
    if rows < 1 or classes < 1:
        raise Error("ValueError: cross_entropy logits must be nonempty")
    if reduction != _MEAN and reduction != _SUM and reduction != _NONE:
        raise Error("ValueError: cross_entropy reduction must be 'mean', 'sum' or 'none'")
    var n = rows * classes
    # (lane w923) logits, targets, weights, the rows losses and the gradient are host addresses or hand-off words, read
    # and written where they lie (sequence/exec_device.mojo `exec_in`)
    var X = exec_in(ex, logits_at, n)
    # the int32 targets cross as their words, then become float class values in one launch (exact below 2^24)
    var words = exec_in(ex, targets_at, rows)
    var codes = ex.alloc(rows)
    var oh = Args()
    oh.p0 = words
    oh.p1 = codes
    oh.i0 = 1
    oh.i1 = 1
    ex.launch[OP_ONE_HOT](oh, rows)
    var W = dummy_ptr()
    if weight_at != 0:
        W = exec_in(ex, weight_at, classes)
    var G = dummy_ptr()
    if want_grad:
        G = exec_out(ex, grad_at, n)
    var flag = ex.alloc(1)  # zero-filled (Exec.alloc): the code flag word
    var tape = Tape()
    var z: Tensor
    if want_grad:
        z = tape.variable_into(ex, X, G, rows, classes)
    else:
        z = tape.variable(ex, X, rows, classes, False)
    var c = tape.variable(ex, codes, rows, 1, False)
    var divided = num_items > 0 and reduction != _NONE
    var red = _SUM if divided else reduction
    var loss: Tensor
    if smoothing > Float32(0) or (ignore_index >= 0 and ignore_index < classes):
        var cw: Optional[Tensor] = None
        if weight_at != 0:
            cw = Optional[Tensor](tape.variable(ex, W, 1, classes, False))
        loss = slo_cross_entropy_classes(tape, ex, z, c, False, red, True, ignore_index, cw, None, smoothing, Int(flag))
    else:
        loss = tape.cross_entropy_classes(ex, z, c, red, True, ignore_index, weight_at != 0, W, Int(flag))
    if divided:
        loss = tape.scale(ex, loss, identical_div(Float32(1), Float32(num_items)))
    if want_grad:
        # 'none' (lane w1047): each row's gradient of its own loss, as torch's backward with a one for every row: the
        # gradient of the rows' sum, whose fold only that call makes
        tape.backward(ex, tape.sum(ex, loss) if reduction == _NONE else loss)
    var R = dummy_ptr()
    if reduction == _NONE:
        if exec_lent[E](rows_at):
            R = exec_out(ex, rows_at, rows)
            exec_put(ex, R, tape.value_of(ex, loss), rows)
        else:
            ex.download_async(FP(unsafe_from_address=rows_at), tape.value_of(ex, loss), rows)
    else:
        ex.download_async(FP(unsafe_from_address=loss_at), tape.value_of(ex, loss), 1)
    if want_grad:
        exec_land(ex, grad_at, G, n)
    var flag_host = List[Float32](length=1, fill=Float32(0))
    ex.download_async(FP(unsafe_from_address=Int(flag_host.unsafe_ptr())), flag, 1)
    ex.sync()
    var bad = flag_host[0] != Float32(0)
    tape.release(ex)
    exec_free(ex, logits_at, X)
    exec_free(ex, targets_at, words)
    ex.free(codes)
    if weight_at != 0:
        exec_free(ex, weight_at, W)
    if exec_lent[E](rows_at):
        exec_free(ex, rows_at, R)
    if want_grad:
        exec_free(ex, grad_at, G)
    ex.free(flag)
    if bad:
        raise Error("ValueError: cross_entropy: target holds a value that is neither a class index in [0, "
                    + String(classes) + ") nor ignore_index (" + String(ignore_index) + ")")
