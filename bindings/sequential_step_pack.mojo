# SPDX-License-Identifier: Apache-2.0
"""Sequential's public training step (lane p090n-step, 2026-12-01).

`train_step`, `loss_and_grads`, `apply_gradients` and the training-mode `forward`, each ONE native call. UNPACK reads
the batch, the compiled options and the model's held training state (`params_`, `optimizer_m_`, `optimizer_v_`,
`optimizer_w_`, `_fit_state`: the arrays `fit` keeps and `save_checkpoint` writes); RUN is one whole-model request
(autograd/model_descriptor.mojo FIT_STEP_MARK, autograd/model.mojo model_step_state: the fit loop's own batch body on
the caller's rows, read in place); PACK writes the same fields `fit` writes. So `fit(resume=True)` after steps
continues from them, steps after a fit continue its state, and `state_dict` and `save_checkpoint` see every step.

The held state continues while it is this model's and this optimizer's (FS_VALID, FS_OPT, FS_NPARAMS); a compile
that changed the optimizer starts a new optimizer state from the current parameters, as a new torch optimizer does;
a model with no parameters yet starts from the seeded initialization a fit with the same seed draws."""
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import native_loaded_module, NativeModules
from bindings.py_balanced import py_call, py_contains, py_get, py_setitem, py_item
from core.cast_in import CastIn
from autograd.model import (
    FIT_STATE_WORDS, FS_VALID, FS_STEP, FS_OPT, FS_NPARAMS, FS_SEED_LO, FS_SEED_HI,
    STEP_PART_STEP, STEP_PART_GRADS, STEP_PART_APPLY, STEP_PART_EVAL,
)
from autograd.model_descriptor import MODEL_FIT, MODEL_PREDICT, FIT_STATE3_MARK, FIT_STEP_MARK, model_descriptor_words
from autograd.model_execution import model_counts_native, MODEL_TRAIN_FORWARD_MARK
from autograd.nn_optim import nn_opt_keeps_third
from providers.python.autograd_pyapi_door import cast_in_of
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_execute
from bindings.sequential_description_unpack import sequential_fields, SequentialDescription, _integer
from bindings.sequential_description_pack import sequential_sample_shape, sequential_native_description
from bindings.sequential_arrays_door import (
    sequential_array, sequential_address, sequential_input, sequential_x_snapshot, sequential_snapshot,
)
from bindings.sequential_keys_unpack import sequential_keys
from bindings.sequential_execution_pack import (
    sequential_entries, sequential_targets, sequential_resident_drop, _sequential_fit_scalars, _sequential_lengths,
)
from bindings.admitted_sequence_door import admit_nd_f32

comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]


def sequential_step_part(name: String) -> Int:
    """The step part of a no-match operation name of the Sequential door (bindings/sequential_native_pack.mojo), or
    -1 for any other name."""
    if name == "train_step":
        return STEP_PART_STEP
    if name == "loss_and_grads":
        return STEP_PART_GRADS
    if name == "apply_gradients":
        return STEP_PART_APPLY
    if name == "evaluate":
        return STEP_PART_EVAL  # lane p090n-bytelm
    return -1


def _step_name(part: Int) -> String:
    if part == STEP_PART_GRADS:
        return "loss_and_grads"
    if part == STEP_PART_APPLY:
        return "apply_gradients"
    if part == STEP_PART_EVAL:
        return "evaluate"
    return "train_step"


def sequential_step(mut mods: NativeModules, model: PythonObject, args: PythonObject, part: Int,
                    context: PythonObject) raises -> PythonObject:
    """`train_step(X, y, seed, lengths, target_lengths)` -> the batch loss; `loss_and_grads(X, y, seed, lengths,
    target_lengths)` -> (loss, gradient); `apply_gradients(grads)` -> the model. One native call each (module
    docstring). The batch is X's rows, all of them, in their order: the batch of `fit(X, y, epochs=1,
    batch_size=len(X), shuffle=False)`. Classification losses (cross_entropy, nll, bce_with_logits) take y as
    class indices, 0 to classes - 1 (indices into classes_), never re-sorted per batch."""
    var nk = sequential_keys()
    var b = native_loaded_module("builtins")
    var who = _step_name(part)
    var fields = sequential_fields(model)
    if len(py_item(fields, nk[].k__layers)) == 0:
        raise Error("add at least one layer before " + who)
    var options = py_item(fields, nk[].k__options)
    if options is None:
        raise Error("call compile before " + who)
    var apply = part == STEP_PART_APPLY
    if len(args) != (1 if apply else 5):
        raise Error("TypeError: Sequential." + who + " received the wrong number of arguments")
    var has_params = py_contains(fields, nk[].k_params_)
    if apply and not has_params:
        raise Error("call fit, train_step or load_state_dict before apply_gradients")
    # lane p090n-bytelm: evaluate reads the parameters and changes nothing: it runs as a warm call (the held
    # parameters, a scratch optimizer state and training state that are never stored), so no held field is written
    var evaluate = part == STEP_PART_EVAL
    if evaluate and not has_params:
        raise Error("call fit, train_step or load_state_dict before evaluate")
    var opt = Int(py=py_item(options, nk[].k_opt))
    var flags = Int(py=py_item(options, nk[].k_flags))
    var f32 = py_item(context, nk[].k_float32)
    # UNPACK: the batch (none for apply_gradients) and the description for its sample shape
    var x_keep = PythonObject(None)
    var sources: List[CastIn] = [CastIn.f32_c(0, 1, 1), CastIn.f32_c(0, 1, 1)]
    var n = 1
    var d: Int
    var sample: PythonObject
    if apply:
        d = Int(py=py_item(fields, nk[].k_n_features_in_))
        sample = py_get(fields, nk[].k__sample_shape)
    else:
        var x_snapshot = sequential_x_snapshot(mods, args[0], "X", context)
        x_keep = x_snapshot.keep
        sources[0] = x_snapshot.source
        n = x_snapshot.source.rows
        d = x_snapshot.source.cols
        sample = sequential_sample_shape(mods, model, x_snapshot.shape)
        if has_params and py_contains(fields, nk[].k_n_features_in_):
            if d != Int(py=py_item(fields, nk[].k_n_features_in_)) or not Bool(
                py=sample == py_get(fields, nk[].k__sample_shape)
            ):
                raise Error("X has a different feature count or sample shape from the model's parameters")
    var description_owner = sequential_native_description(mods, model, PythonObject(d), sample)
    var description = description_owner.downcast_value_ptr[SequentialDescription]()
    var entries = sequential_entries(model, context)
    mods.released()
    ref native_program = description[].program
    ref native_table = description[].scalars
    if not description[].counts_ready:
        var counts = model_counts_native(native_program, native_table)
        description[].parameter_count = counts[0]
        description[].output_count = counts[1]
        description[].counts_ready = True
    var n_params = description[].parameter_count
    var n_out = description[].output_count
    # the held training state: continued when it is this model's and this optimizer's
    var state = py_get(fields, nk[].k__fit_state)
    var resume = False
    if state is not None and has_params:
        var held = _I64P(unsafe_from_address=Int(py=sequential_address(state)))
        resume = held[FS_VALID] == 1 and Int(held[FS_OPT]) == opt and Int(held[FS_NPARAMS]) == n_params
        _ = state  # held reads its storage
    if evaluate:
        resume = False  # lane p090n-bytelm: the scratch state below; the held one is not passed
    var warm = has_params and not resume
    var params: PythonObject
    if has_params:
        params = py_item(fields, nk[].k_params_)
        if Int(py=params.size) != n_params:
            raise Error("params_ does not hold this model's " + String(n_params) + " parameters")
    else:
        params = sequential_array(mods, Python.tuple(n_params), f32, context)
    var keeps = nn_opt_keeps_third(opt, flags)
    var moment: PythonObject
    var variance: PythonObject
    var third = PythonObject(None)
    if resume:
        moment = py_item(fields, nk[].k_optimizer_m_)
        variance = py_item(fields, nk[].k_optimizer_v_)
        if keeps:
            third = py_get(fields, PythonObject("optimizer_w_"))
            if third is None:
                third = sequential_array(mods, Python.tuple(n_params), f32, context)
    else:
        moment = sequential_array(mods, Python.tuple(n_params), f32, context)
        variance = sequential_array(mods, Python.tuple(n_params), f32, context)
        state = sequential_array(mods, Python.tuple(FIT_STATE_WORDS), py_item(context, nk[].k_int64), context)
        if keeps:
            third = sequential_array(mods, Python.tuple(n_params), f32, context)
    var seed = PythonObject(0)
    if not apply:
        seed = args[2]
        if not _integer(seed, context) or Bool(py=seed < PythonObject(0)) or Bool(
            py=seed > py_item(context, nk[].k_uint64_max)
        ):
            raise Error("seed must be an integer in [0, 2**64)")
        seed = py_call(b.int, seed)
    # the targets: a classification loss's class indices as one float32 copy (checked natively,
    # autograd/model.mojo model_step_class_targets), every other loss's as fit admits them
    var loss_name = String(py=py_item(options, nk[].k_loss))
    var target = 0
    if loss_name == "cross_entropy" or loss_name == "nll" or loss_name == "multi_margin":  # p090n-loss2: multi_margin
        target = 1
    elif loss_name == "bce_with_logits":
        target = 2
    var y_keep = PythonObject(None)
    var lengths = PythonObject(None)
    var target_lengths = PythonObject(None)
    if not apply:
        if target != 0:
            var labels = sequential_input(args[1], context)
            if Int(py=labels.ndim) != 1 or Int(py=labels.shape[0]) != n:
                raise Error("y must hold one class index per input sample")
            y_keep = admit_nd_f32(labels, "y", True, context)
            sources[1] = sequential_snapshot(y_keep, "y").source
            py_setitem(fields, nk[].k__y_1d, False)
        else:
            var target_data = sequential_targets(mods, model, args[1], n, n_out, loss_name, entries, context)
            y_keep = target_data[0]
            sources[1] = cast_in_of(target_data[1], "y")
        lengths = _sequential_lengths(args[3], n, context)
        target_lengths = _sequential_lengths(args[4], n, context, "target_lengths")
    # the gradient: loss_and_grads' output, or apply_gradients' input (one value a parameter, params_ order)
    var grads = PythonObject(None)
    if part == STEP_PART_GRADS:
        grads = sequential_array(mods, Python.tuple(n_params), f32, context)
    elif apply:
        var given = sequential_input(args[0], context)
        if Int(py=given.ndim) != 1 or Int(py=given.shape[0]) != n_params:
            raise Error("ValueError: apply_gradients takes a vector of " + String(n_params)
                        + " gradient values, one a parameter in params_ order")
        grads = admit_nd_f32(given, "grads", False, context)
    var loss_out = sequential_array(mods, Python.tuple(1), f32, context)
    var loss_address = Int(py=sequential_address(loss_out))
    var loss_word = Int(py=py_item(context, nk[].k_loss_codes)[py_item(options, nk[].k_loss)]) + 256 * Int(
        py=py_get(options, nk[].k_reduction, 0)
    )
    # the fit's 15 integer words with batch n, one epoch, no shuffle (autograd/model_execution.mojo model_fit_setup)
    var native_options: List[Int] = [n, loss_word, target, opt, flags, Int(py=py_item(options, nk[].k_sched)),
        Int(py=py_item(options, nk[].k_step_size)), n, 1, 0, Int(py=seed.__and__(4294967295)),
        Int(py=seed.__rshift__(32)), Int(py=py_item(options, nk[].k_n_iter_no_change)), 0 if resume or warm else 1,
        1 if resume else 0]
    var fp = Python.list(py_item(options, nk[].k_lr), py_item(options, nk[].k_f1), py_item(options, nk[].k_f2),
        py_item(options, nk[].k_eps), py_item(options, nk[].k_weight_decay), py_get(options, nk[].k_f7,
        PythonObject(0.0)), py_item(options, nk[].k_tol), py_item(options, nk[].k_gamma),
        py_item(options, nk[].k_huber_delta))
    var native_scalars = _sequential_fit_scalars(fields, options, fp, native_program, native_table)
    # the stateful fit's eight addresses (the curves, 3 and 7, are not read by a step: the loss word stands there)
    var native_addresses: List[Int] = [0, 0, Int(py=sequential_address(params)), loss_address,
        Int(py=sequential_address(moment)), Int(py=sequential_address(variance)), Int(py=sequential_address(state)),
        loss_address]
    if lengths is not None or target_lengths is not None:
        native_addresses.append(0 if lengths is None else Int(py=sequential_address(lengths)))
    if target_lengths is not None:
        native_addresses.append(Int(py=sequential_address(target_lengths)))
    native_addresses.append(0 if apply else loss_address)
    native_addresses.append(0 if part == STEP_PART_STEP or evaluate else Int(py=sequential_address(grads)))
    native_options.append(part)
    native_options.append(FIT_STEP_MARK)
    if third is not None:
        native_addresses.append(Int(py=sequential_address(third)))
        native_options.append(FIT_STATE3_MARK)
    # RUN: one whole-model request
    var provider = py_item(entries, nk[].k_native_model_provider)
    var words = model_descriptor_words(native_program, native_options, sources)
    _ = neural_descriptor_execute(provider, MODEL_FIT, native_addresses, words, native_scalars)
    mods.released()
    # Raw addresses never own data: every buffer the native call read or wrote stays alive through it.
    _ = description_owner^
    _ = x_keep^
    _ = y_keep^
    _ = lengths^
    _ = target_lengths^
    _ = params
    _ = moment
    _ = variance
    _ = state
    _ = third
    _ = grads
    _ = loss_out
    if evaluate:
        # lane p090n-bytelm: the loss alone; params_ was read (its words are written back unchanged) and nothing
        # else is stored
        var eval_loss = PythonObject(Float64(_F32P(unsafe_from_address=loss_address)[0]))
        _ = loss_out  # the loss word is read above
        return eval_loss
    # PACK: the fields fit writes
    py_setitem(fields, nk[].k_params_, params)
    py_setitem(fields, nk[].k_optimizer_m_, moment)
    py_setitem(fields, nk[].k_optimizer_v_, variance)
    py_setitem(fields, PythonObject("optimizer_w_"), third)
    py_setitem(fields, nk[].k__fit_state, state)
    sequential_resident_drop(mods, model)  # params_ was written: the predict's resident blocks are never read again
    if not resume:
        # a new training state: its curve and epoch count start empty (a step ends no epoch)
        py_setitem(fields, nk[].k_n_iter_, 0)
        py_setitem(fields, nk[].k_loss_curve_, Python.list())
        py_setitem(fields, nk[].k__curve, sequential_array(mods, Python.tuple(1), f32, context))
    if py_get(fields, nk[].k__fit_batch) is None:
        py_setitem(fields, nk[].k__fit_batch, n)
    if py_get(fields, nk[].k__fit_shuffle) is None:
        py_setitem(fields, nk[].k__fit_shuffle, False)
    if py_get(fields, nk[].k__y_1d) is None:
        py_setitem(fields, nk[].k__y_1d, False)
    py_setitem(fields, nk[].k_n_features_in_, d)
    py_setitem(fields, nk[].k__sample_shape, sample)
    py_setitem(fields, nk[].k_n_outputs_, n_out)
    py_setitem(fields, nk[].k__fit_loss, py_item(options, nk[].k_loss))
    py_setitem(fields, nk[].k__target, target)
    py_setitem(fields, nk[].k__imported, False)
    if target != 0:
        # the class indices are positions in classes_: kept when it has the model's class count, else 0 .. C - 1
        var count = n_out if target == 1 else 2
        var held_classes = py_get(fields, nk[].k_classes_)
        if held_classes is None or Int(py=held_classes.shape[0]) != count:
            var classes = sequential_array(mods, Python.tuple(count), py_item(context, nk[].k_int64), context)
            var cp = _I64P(unsafe_from_address=Int(py=sequential_address(classes)))
            for k in range(count):  # small-loop(classes: the class labels, PACK)
                cp[k] = Int64(k)
            _ = classes  # cp writes its storage
            py_setitem(fields, nk[].k_classes_, classes)
    if apply:
        return model
    var loss_value = PythonObject(Float64(_F32P(unsafe_from_address=loss_address)[0]))
    _ = loss_out  # the loss word is read above
    if part == STEP_PART_GRADS:
        return Python.tuple(loss_value, grads)
    return loss_value


def sequential_forward_train(mut mods: NativeModules, model: PythonObject, args: PythonObject,
                             context: PythonObject) raises -> PythonObject:
    """`Sequential.forward(X, lengths)`: the model's training-mode output on X's rows as one batch (dropout on,
    with the masks the next train_step on these rows draws; a batch norm normalizing by the batch's statistics), one
    native call (autograd/model.mojo model_forward_train). The parameters are not changed: a batch norm's running
    statistics are not updated. Dropout's key is the held training state's seed and step (seed 0, step 0 before
    any training)."""
    var nk = sequential_keys()
    var fields = sequential_fields(model)
    if len(args) != 2:
        raise Error("TypeError: Sequential.forward received the wrong number of arguments")
    if not py_contains(fields, nk[].k_params_):
        raise Error("call fit, train_step or load_state_dict before forward")
    var sample = py_get(fields, nk[].k__sample_shape)
    var x_snapshot = sequential_x_snapshot(mods, args[0], "X", context)
    var x = x_snapshot.keep
    var rank = len(x_snapshot.shape)
    if sample is None and rank != 2:
        raise Error("X must be a 2-D array of shape (n_samples, n_features)")
    if sample is not None and rank > 2:
        var actual = Python.list()
        for k in range(1, rank):  # driver-loop: over the input sample rank
            _ = py_call(actual.append, PythonObject(x_snapshot.shape[k]))
        if not Bool(py=py_call(native_loaded_module("builtins").tuple, actual) == sample):
            mods.released()
            raise Error("X samples have a different shape from the model")
        mods.released()
    if not Bool(py=PythonObject(x_snapshot.source.cols) == py_item(fields, nk[].k_n_features_in_)):
        raise Error("X has a different feature count from the model")
    var rows = x_snapshot.source.rows
    var params = py_item(fields, nk[].k_params_)
    var description_owner = sequential_native_description(mods, model, py_item(fields, nk[].k_n_features_in_), sample)
    var description = description_owner.downcast_value_ptr[SequentialDescription]()
    var entries = sequential_entries(model, context)
    mods.released()
    ref native_program = description[].program
    ref native_table = description[].scalars
    if not description[].counts_ready:
        var counts = model_counts_native(native_program, native_table)
        description[].parameter_count = counts[0]
        description[].output_count = counts[1]
        description[].counts_ready = True
    var n_out = description[].output_count
    # dropout's key: the held training state's seed and step counter
    var seed_lo = 0
    var seed_hi = 0
    var step = 0
    var state = py_get(fields, nk[].k__fit_state)
    if state is not None:
        var held = _I64P(unsafe_from_address=Int(py=sequential_address(state)))
        if held[FS_VALID] == 1:
            seed_lo = Int(held[FS_SEED_LO])
            seed_hi = Int(held[FS_SEED_HI])
            step = Int(held[FS_STEP])
        _ = state  # held reads its storage
    var lengths = _sequential_lengths(args[1], rows, context)
    var out = sequential_array(mods, Python.tuple(rows, n_out), py_item(context, nk[].k_float32), context)
    var addresses: List[Int] = [0, Int(py=sequential_address(params)), Int(py=sequential_address(out))]
    if lengths is not None:
        addresses.append(Int(py=sequential_address(lengths)))
    var options: List[Int] = [rows, seed_lo, seed_hi, step, MODEL_TRAIN_FORWARD_MARK]
    var sources: List[CastIn] = [x_snapshot.source]
    var provider = py_item(entries, nk[].k_native_model_provider)
    var words = model_descriptor_words(native_program, options, sources)
    _ = neural_descriptor_execute(provider, MODEL_PREDICT, addresses, words, native_table)
    mods.released()
    _ = description_owner^
    _ = x^
    _ = params^
    _ = lengths^
    return out
