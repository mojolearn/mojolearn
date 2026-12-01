# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""GPU binding of the sequence expansion lane (algorithm
expansion lane 6). Every entry is `providers/python/sequence_pyapi.mojo`'s, run on a `DeviceExec`; the
CPU host binding `bindings/_mojolearn_x_sequence_host.mojo` exports the same
names over a `HostExec`, the same element bodies (`sequence/ops.mojo`)."""
from core.experiment_guards_neural import NEURAL_GUARDS_OK
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder
from std.python._cpython import PyObjectPtr
from sequence.model_device_dispatch import NATIVE_MODEL_API
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_capsule
from providers.python.autograd_python_errors_pyapi_unpack import graph_python_error
from providers.python.autograd_session_public_request_pyapi_unpack import ops_session_public_connect_py
from providers.python.autograd_session_public_request_pyapi_pack import ops_session_public_call_py
from providers.python.autograd_program_public_request_pyapi_pack import ops_program_public_call_py
from providers.python.batch_source_pyapi_door import batch_source_call_py, BatchSourceOwner
from providers.python.autograd_session_public_dispatch_pyapi_unpack import NativeSessionPublicAPI
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from providers.python.autograd_owned_program_public_pyapi_door import ops_owned_program_connect_py, ops_owned_program_call_py
from providers.python.autograd_owned_program_dispatch_pyapi_unpack import NativeOwnedProgramPublicAPI, owned_program_public_native_v1
from providers.python.autograd_owned_program_factory_pyapi_unpack import owned_program_create_envelope, owned_program_create_devices, owned_program_create_execute
from providers.python.autograd_session_frontend_pyapi_door import ops_session_initialize_py
from autograd.session_lifetime import SessionLifetime
from providers.python.autograd_session_lifetime_pyapi_pack import ops_session_create_py
from providers.python.small_mlp_program_pyapi_pack import small_mlp_program_open_py, small_mlp_program_run_py, small_mlp_sessions_py
from autograd.small_mlp_program import SMALL_MLP_PROGRAM_OPEN, SMALL_MLP_PROGRAM_SESSIONS
from providers.python.scvi_pyapi_door import scvi_call_py, scvi_latent_args, scvi_runs_on_host, SCVI_FIT_TRANSFORM  # scvi-2
from bindings.py_balanced import py_call  # audit-python: SCVI's device='cpu' hand-over to the host image

from checks.numerics import GLOBAL_NUMERIC_MODE
from sequence.opt_entry_device import publish_seq_opt_entries
from checks.vendor import COMPILED_VENDOR
from sequence.exec_device import DeviceExec
from sequence.perf3_seq_resident import seq_resident_release_owner, seq_resident_slots
from sequence.xseq_glue_device import publish_x_sequence_device, XSEQ_DEVICE_OWNER
from core.xseq_entry_table import xseq_vendor_word
from training.mlp_member import mlp_member_publish
from x_cnn.cnn_member import cnn_member_publish
from sequence.sequence_member import sequence_member_publish
from sequence.forecast_seq_member import forecast_seq_member_publish
from providers.python.sequence_pyapi_door import opt_step_py, rnn_fit_py, rnn_predict_py, mlp_fit_py, mlp_predict_py, layer_norm_py, moe_forward_py
from sequence.opt_resident import AF_RESIDENT
from providers.python.sequence_opt_resident_pyapi_unpack import adafactor_resident_open_py, lamb_resident_open_py, opt_resident_open_py
from providers.python.sequence_opt_resident_pyapi_pack import adafactor_resident_step_py, lamb_resident_step_py, opt_resident_close_py, opt_resident_move_py, opt_resident_step_py
from providers.python.autograd_program_pyapi_door import ops_program_execute_py, ops_program_inspect_py, ops_program_fit_native_py, ops_imported_run_py
from providers.python.autograd_program_device_pyapi_unpack import ops_imported_run_device_py
from providers.python.autograd_torch_program_pyapi_door import ops_torch_program_run_py
from providers.python.autograd_program_control_pyapi_pack import ops_program_control_py
from providers.python.autograd_distributed_pyapi_unpack import (
    distributed_object,
    distributed_devices,
    distributed_fit_py,
    distributed_enter_py,
)
from providers.python.autograd_distributed_pyapi_pack import (
    distributed_open,
    distributed_load,
    distributed_run_py,
    distributed_state_py,
    distributed_residency_py,
    distributed_save_py,
    distributed_close_py,
)
from providers.python.autograd_partition_pyapi_unpack import (
    partition_fit_py,
    partition_enter_py,
)
from providers.python.autograd_partition_pyapi_pack import (
    partition_open,
    partition_load,
    partition_run_py,
    partition_state_py,
    partition_residency_py,
    partition_save_py,
    partition_close_py,
    partition_profile_py,
)
from sequence.x_sequence_impl import device_executors
from providers.python.autograd_program_control_grad_pyapi_pack import ops_program_control_vjp_py
from providers.python.autograd_pyapi_door import model_fit_py, model_labels_check, model_labels_result, model_n_params_py, model_predict_py
from providers.python.autograd_pyapi_door import model_gather_labels_py
from providers.python.autograd_pyapi_door import model_fit_labels_check, model_fit_labels_py, model_predict_labels_py
from providers.python.autograd_pyapi_door import model_import_params_py
from sequence.label_cast_device import device_unique_inverse_cast
from sequence.exec_device import sequence_ctx
from providers.python.autograd_pyapi_door import ops_shape_py
from autograd.ops_api import OPS_DEVICE
# the ONNX model reader and shape resolution (autograd/import_reader.mojo,
# import_resolve.mojo): host only, the same entries in both bindings
from providers.python.autograd_import_reader_pyapi_unpack import onnx_native_api_py
from providers.python.autograd_import_reader_pyapi_pack import onnx_read_py, onnx_info_py, onnx_buffers_py
from providers.python.autograd_import_resolve_pyapi_pack import onnx_resolve_py
# the lowering onto session operations (autograd/import_lower.mojo)
from providers.python.autograd_import_frontend_pyapi_door import ops_import_model_c
from providers.python.autograd_graph_metadata_pyapi_door import graph_record_c
from providers.python.autograd_import_lower_pyapi_unpack import onnx_import_py, onnx_import_file_py
from providers.python.autograd_model_verify_pyapi_pack import verify_digest_py, verify_file_sha256_py, verify_fill_py, verify_model_info_py
from providers.python.autograd_model_checkpoint_pyapi_pack import model_checkpoint_info_py, model_load_checkpoint_py, model_save_checkpoint_py
from providers.python.sequence_pyapi_door import ival, _getenv_seq, moe_forward_check, moe_forward_run, fptr
from providers.python.sequence_pyapi_door import moe_backward_py, moe_backward_resident
from providers.python.sequence_opt_resident_pyapi_pack import adafactor_resident_step_dev_py, lamb_resident_step_dev_py, opt_resident_step_dev_py
from providers.python.sequence_seq_tensor_pyapi_pack import (
    seq_tensor_alloc_py, seq_tensor_copy_py, seq_tensor_download_py, seq_tensor_free_py, seq_tensor_upload_py,
)
from providers.python.sequence_layernorm_dev_pyapi_unpack import layer_norm_dev_alloc_py
from providers.python.sequence_layernorm_dev_pyapi_pack import layer_norm_dev_py
from checks.numerics import NUMERIC_FAST
from core.accelerator_target import TARGET_HAS_APPLE_GPU

# TOMBSTONE: sched_exp_block (MOJOLEARN_SCHED_FAST_TABLE) (dead native entry: no Python reader since the schedules went native; MOJOLEARN_SCHED_FAST_TABLE went with it) deleted 2026-10-26 by 9552c0ecb; code recoverable at 485ba9cc1.
# Restore: git apply experiments/removed/sched_exp_block.patch
from sequence.moe_weights import moe_weights_put, moe_weights_ptrs, moe_weights_free
from providers.python.sequence_moe_dev_pyapi_unpack import moe_forward_dev_alloc_py
from providers.python.sequence_moe_dev_pyapi_pack import moe_forward_dev_py
from core.shared_slot import SharedSlot
# TOMBSTONE: SMALL_MLP_TRAINER (removed by Andrew's direction, 2026-12-01: bespoke fixture net) deleted 2026-12-01 by e8d019abd5; code recoverable at e8d019abd5^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SMALL_MLP_TRAINER.patch
# (`sequence/small_mlp_entry_device.mojo`, the SmallMLPTrainer program's publication in the neural entry table).

#: lane neural-io-2: MoEBlock's forward on resident tensors (sequence/moe_dev.mojo):
#: x, y and the routing outputs stay on the device (2 x 4 T D bytes over PCIe and four
#: host zero-filled outputs per call removed; same launches, no bit moves).
# TOMBSTONE: MOJOLEARN_SEQ_MOE_DEVICE_IO_OFF (old path, A/B owed and never run) deleted 2026-11-15 by lane/expdel2-02-base; code recoverable at 193542c352.
# Restore: git apply experiments/removed/MOJOLEARN_SEQ_MOE_DEVICE_IO_OFF.patch; record in docs/TOMBSTONES.md.


def numeric_mode_binding() raises -> PythonObject:
    return PythonObject(Int(GLOBAL_NUMERIC_MODE))


def vendor_binding() raises -> PythonObject:
    return PythonObject(String(COMPILED_VENDOR))


def resident_release_binding(owner: PythonObject) raises -> PythonObject:
    """`x_sequence_resident_release(owner)`: free model `owner`'s resident
    fitted block and every posted death (sequence/perf3_seq_resident.mojo, N172)."""
    seq_resident_release_owner(Int(py=owner))
    return PythonObject(None)


def resident_slots_binding() raises -> PythonObject:
    """The number of resident fitted blocks (tests only)."""
    return PythonObject(seq_resident_slots())


def rnn_fit_binding(addrs: PythonObject, ip: PythonObject, fp: PythonObject) raises -> PythonObject:
    var ex = DeviceExec()
    return rnn_fit_py(ex, addrs, ip, fp)


def rnn_predict_binding(addrs: PythonObject, ip: PythonObject) raises -> PythonObject:
    var ex = DeviceExec()
    return rnn_predict_py(ex, addrs, ip)


def optimizer_step_binding(addrs: PythonObject, ip: PythonObject, fp: PythonObject) raises -> PythonObject:
    var ex = DeviceExec()
    return opt_step_py(ex, addrs, ip, fp)


def optimizer_resident_open_binding(ip: PythonObject, fp: PythonObject) raises -> PythonObject:
    return opt_resident_open_py(ip, fp)


def lamb_resident_open_binding(ip: PythonObject) raises -> PythonObject:
    return lamb_resident_open_py(ip)


def optimizer_resident_close_binding(handle: PythonObject) raises -> PythonObject:
    return opt_resident_close_py(handle)


def optimizer_resident_move_binding(handle: PythonObject, slot: PythonObject, addr: PythonObject,
                                    up: PythonObject) raises -> PythonObject:
    return opt_resident_move_py(handle, slot, addr, up)


def optimizer_resident_step_binding(handle: PythonObject, addrs: PythonObject, ip: PythonObject,
                                    fp: PythonObject) raises -> PythonObject:
    return opt_resident_step_py(handle, addrs, ip, fp)


def lamb_resident_step_binding(handle: PythonObject, addrs: PythonObject, ip: PythonObject,
                               fp: PythonObject) raises -> PythonObject:
    return lamb_resident_step_py(handle, addrs, ip, fp)


def adafactor_resident_open_binding(ip: PythonObject) raises -> PythonObject:
    return adafactor_resident_open_py(ip)


def adafactor_resident_step_binding(handle: PythonObject, addrs: PythonObject, ip: PythonObject,
                                    fp: PythonObject) raises -> PythonObject:
    return adafactor_resident_step_py(handle, addrs, ip, fp)


# lane gap-neural-io (2026-10-08): resident sequence tensors and the device
# forms of the optimizer steps and LayerNorm (sequence/seq_tensor.mojo)
def seq_tensor_alloc_binding(n: PythonObject, zero: PythonObject) raises -> PythonObject:
    return seq_tensor_alloc_py(n, zero)
def seq_tensor_free_binding(h: PythonObject) raises -> PythonObject:
    return seq_tensor_free_py(h)
def seq_tensor_upload_binding(h: PythonObject, addr: PythonObject, n: PythonObject) raises -> PythonObject:
    return seq_tensor_upload_py(h, addr, n)
def seq_tensor_download_binding(h: PythonObject, addr: PythonObject, n: PythonObject) raises -> PythonObject:
    return seq_tensor_download_py(h, addr, n)
def seq_tensor_copy_binding(dst: PythonObject, src: PythonObject, n: PythonObject) raises -> PythonObject:
    return seq_tensor_copy_py(dst, src, n)
def optimizer_resident_step_dev_binding(handle: PythonObject, handles: PythonObject, ip: PythonObject,
                                        fp: PythonObject) raises -> PythonObject:
    return opt_resident_step_dev_py(handle, handles, ip, fp)
def lamb_resident_step_dev_binding(handle: PythonObject, handles: PythonObject, ip: PythonObject,
                                   fp: PythonObject) raises -> PythonObject:
    return lamb_resident_step_dev_py(handle, handles, ip, fp)
def adafactor_resident_step_dev_binding(handle: PythonObject, handles: PythonObject, ip: PythonObject,
                                        fp: PythonObject) raises -> PythonObject:
    return adafactor_resident_step_dev_py(handle, handles, ip, fp)
def layer_norm_dev_binding(handles: PythonObject, addrs: PythonObject, ip: PythonObject,
                           fp: PythonObject) raises -> PythonObject:
    return layer_norm_dev_py(handles, addrs, ip, fp)
def layer_norm_dev_alloc_binding(handles: PythonObject, addrs: PythonObject, ip: PythonObject,
                                 fp: PythonObject, sizes: PythonObject) raises -> PythonObject:
    return layer_norm_dev_alloc_py(handles, addrs, ip, fp, sizes)


def mlp_fit_binding(addrs: PythonObject, ip: PythonObject, fp: PythonObject) raises -> PythonObject:
    var ex = DeviceExec()
    return mlp_fit_py(ex, addrs, ip, fp)


def mlp_predict_binding(addrs: PythonObject, ip: PythonObject) raises -> PythonObject:
    var ex = DeviceExec()
    return mlp_predict_py(ex, addrs, ip)


comptime SESSION_PUBLIC_API = SharedSlot[NativeSessionPublicAPI[DeviceExec, OPS_DEVICE], ("MojolearnSessionPublicOPS_DEVICEAPIIdenticalV3" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnSessionPublicOPS_DEVICEAPIFastV3")]


def session_public_api_binding() raises -> PythonObject:
    var api = SESSION_PUBLIC_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def model_native_api_binding() raises -> PythonObject:
    var api = NATIVE_MODEL_API.get_or_create_ptr()
    return neural_descriptor_capsule(api[].name, api[].entries)


def model_fit_binding(addrs: PythonObject, prog: PythonObject, ip: PythonObject, fp: PythonObject) raises -> PythonObject:
    var ex = DeviceExec()
    return model_fit_py(ex, addrs, prog, ip, fp)


def model_predict_binding(addrs: PythonObject, prog: PythonObject, ptab: PythonObject, ip: PythonObject) raises -> PythonObject:
    var ex = DeviceExec()
    return model_predict_py(ex, addrs, prog, ptab, ip)


def model_labels_binding(src: PythonObject, classes_addr: PythonObject, codes_addr: PythonObject) raises -> PythonObject:
    """Sorted distinct labels and one int32 code per row for Sequential's
    classification losses, on the device (`core/label_cast_device.mojo`
    around the base binding's `unique_inverse` sort): `src` the user's
    labels as they are (providers/python/autograd_pyapi.mojo cast_in_of descriptor, one per
    row), the classes in the labels' own dtype into classes_addr (n slots),
    codes into codes_addr. Returns the class count."""
    var ck = model_labels_check(src, classes_addr, codes_addr)
    var ctx = sequence_ctx()
    var k = device_unique_inverse_cast(ctx, ck[0], ck[1], Int(py=classes_addr), Int(py=codes_addr))
    return model_labels_result(k)


def model_predict_labels_binding(addrs: PythonObject, prog: PythonObject, ptab: PythonObject, ip: PythonObject) raises -> PythonObject:
    """Sequential.predict of a classifier: the codes and the label gather
    stay on the executor (providers/python/autograd_pyapi.mojo model_predict_labels_py)."""
    var ex = DeviceExec()
    return model_predict_labels_py(ex, addrs, prog, ptab, ip)


def model_fit_labels_binding(
    addrs: PythonObject, prog: PythonObject, ip: PythonObject, fp: PythonObject, lab: PythonObject,
) raises -> PythonObject:
    """Sequential.fit of a classifier in one call: the label sort writes the
    classes to the caller's buffer and the codes into an executor buffer,
    and the fit reads them there (providers/python/autograd_pyapi.mojo model_fit_labels_py).
    Returns [class count, epochs run]."""
    var la = model_fit_labels_check(lab)
    var ex = DeviceExec()
    var codes = ex.alloc(la[0].rows)
    var k = device_unique_inverse_cast(ex.ctx, la[0], la[1], la[2], Int(codes), True)
    return model_fit_labels_py(ex, k, codes, la[3], la[4], addrs, prog, ip, fp)


def model_gather_labels_binding(addrs: PythonObject, ip: PythonObject) raises -> PythonObject:
    var ex = DeviceExec()
    return model_gather_labels_py(ex, addrs, ip)


def model_n_params_binding(prog: PythonObject, ptab: PythonObject) raises -> PythonObject:
    return model_n_params_py(prog, ptab)


def model_import_params_binding(
    prog: PythonObject, ptab: PythonObject, recs: PythonObject, names: PythonObject, params_addr: PythonObject,
) raises -> PythonObject:
    """Sequential.load_state_dict (autograd/weight_import.mojo)."""
    var ex = DeviceExec()
    return model_import_params_py(ex, prog, ptab, recs, names, params_addr)


# TOMBSTONE: ops_* per-op session entries + lamb_step (dead native entries: no live caller; ops.Session runs ops_session_call) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
# Restore: git apply experiments/removed/dead_entries_x_sequence.patch


# The operation session (autograd/ops_api.mojo): one DeviceExec and one tape kept
# between calls, tensors by handle.
def small_mlp_program_binding(op: PythonObject, addresses: PythonObject, ints: PythonObject,
    floats: PythonObject) raises -> PythonObject:
    """The small-MLP captured program (autograd/small_mlp_program.mojo): `training.mlp_inference_sessions`."""
    var code = Int(py=op)
    if code == SMALL_MLP_PROGRAM_OPEN:
        return small_mlp_program_open_py[DeviceExec, OPS_DEVICE](DeviceExec(), addresses, ints, floats)
    if code == SMALL_MLP_PROGRAM_SESSIONS:
        return small_mlp_sessions_py[DeviceExec, OPS_DEVICE](DeviceExec(), addresses, ints)
    return small_mlp_program_run_py[DeviceExec, OPS_DEVICE](code, addresses, ints)


# scvi-2 begin: SCVI's one binding call (providers/python/scvi_pyapi_door.mojo, autograd/scvi_model.mojo)
def scvi_binding(op: PythonObject, model: PythonObject, args: PythonObject, host: PythonObject) raises -> PythonObject:
    """SCVI fit and inference on the device executor (op 6: fit then the mean latent representation). A model with
    device='cpu' runs on `host`, the host image's entry connected at import (lane audit-python: the route is read
    here, once per call, not chosen in Python)."""
    if scvi_runs_on_host(op, model, host):
        return py_call(host, op, model, args, PythonObject(None))
    if Int(py=op) == SCVI_FIT_TRANSFORM:
        var fitted = scvi_call_py[DeviceExec](DeviceExec(), PythonObject(0), model, args)
        return scvi_call_py[DeviceExec](DeviceExec(), PythonObject(1), fitted, scvi_latent_args(args))
    return scvi_call_py[DeviceExec](DeviceExec(), op, model, args)
# scvi-2 end


def ops_session_create_binding(record: PythonObject) raises -> PythonObject:
    return ops_session_create_py[DeviceExec, OPS_DEVICE](DeviceExec(), record)


def ops_partitioned_open_binding(sid: PythonObject, pid: PythonObject, devices: PythonObject,
    options: PythonObject, cls: PythonObject, binding: PythonObject,
) raises -> PythonObject:
    var ids = distributed_devices(devices)
    var executors = device_executors(ids)
    var handle = partition_open[DeviceExec, OPS_DEVICE](sid, pid, ids, options[0], options[1], options[2], options[3], options[4], options[5], executors^)
    return distributed_object(cls, binding, handle)


def ops_partitioned_load_binding(path: PythonObject, devices: PythonObject, cls: PythonObject, binding: PythonObject) raises -> PythonObject:
    var ids = distributed_devices(devices)
    var executors = device_executors(ids)
    var handle = partition_load[DeviceExec, OPS_DEVICE](path, ids, executors^)
    return distributed_object(cls, binding, handle)


def ops_partitioned_fit_binding(id: PythonObject, arrays: PythonObject, targets: PythonObject,
    loss: PythonObject, epochs: PythonObject, batch: PythonObject, shuffle: PythonObject, delta: PythonObject,
) raises -> PythonObject:
    return partition_fit_py[DeviceExec, OPS_DEVICE](id, arrays, targets, loss, epochs, batch, shuffle, delta)


def ops_partitioned_run_binding(id: PythonObject, arrays: PythonObject) raises -> PythonObject:
    return partition_run_py[DeviceExec, OPS_DEVICE](id, arrays)


def ops_partitioned_state_binding(id: PythonObject) raises -> PythonObject:
    return partition_state_py[DeviceExec, OPS_DEVICE](id)


def ops_partitioned_residency_binding(id: PythonObject) raises -> PythonObject:
    return partition_residency_py[DeviceExec, OPS_DEVICE](id)


def ops_partitioned_save_binding(id: PythonObject, path: PythonObject) raises -> PythonObject:
    return partition_save_py[DeviceExec, OPS_DEVICE](id, path)


def ops_partitioned_enter_binding(id: PythonObject, owner: PythonObject) raises -> PythonObject:
    return partition_enter_py[DeviceExec, OPS_DEVICE](id, owner)


def ops_partitioned_exit_binding(id: PythonObject) raises -> PythonObject:
    # __exit__ historically discards close's integer sentinel and returns None.
    _ = partition_close_py[DeviceExec, OPS_DEVICE](id)
    return PythonObject(None)


def ops_partitioned_close_binding(id: PythonObject) raises -> PythonObject:
    return partition_close_py[DeviceExec, OPS_DEVICE](id)


def ops_partitioned_profile_binding(id: PythonObject) raises -> PythonObject:
    return partition_profile_py[DeviceExec, OPS_DEVICE](id)


def ops_distributed_open_binding(sid: PythonObject, pid: PythonObject, devices: PythonObject,
    options: PythonObject, cls: PythonObject, binding: PythonObject,
) raises -> PythonObject:
    var ids = distributed_devices(devices)
    var executors = device_executors(ids)
    var handle = distributed_open[DeviceExec, OPS_DEVICE](sid, pid, ids, options[0], options[1], options[2], options[3], executors^)
    return distributed_object(cls, binding, handle)


def ops_distributed_load_binding(path: PythonObject, devices: PythonObject, cls: PythonObject, binding: PythonObject) raises -> PythonObject:
    var ids = distributed_devices(devices)
    var executors = device_executors(ids)
    var handle = distributed_load[DeviceExec, OPS_DEVICE](path, ids, executors^)
    return distributed_object(cls, binding, handle)


def ops_distributed_fit_binding(id: PythonObject, arrays: PythonObject, targets: PythonObject,
    loss: PythonObject, epochs: PythonObject, batch: PythonObject, shuffle: PythonObject, delta: PythonObject,
) raises -> PythonObject:
    return distributed_fit_py[DeviceExec, OPS_DEVICE](id, arrays, targets, loss, epochs, batch, shuffle, delta)


def ops_distributed_run_binding(id: PythonObject, arrays: PythonObject) raises -> PythonObject:
    return distributed_run_py[DeviceExec, OPS_DEVICE](id, arrays)


def ops_distributed_state_binding(id: PythonObject) raises -> PythonObject:
    return distributed_state_py[DeviceExec, OPS_DEVICE](id)


def ops_distributed_residency_binding(id: PythonObject) raises -> PythonObject:
    return distributed_residency_py[DeviceExec, OPS_DEVICE](id)


def ops_distributed_save_binding(id: PythonObject, path: PythonObject) raises -> PythonObject:
    return distributed_save_py[DeviceExec, OPS_DEVICE](id, path)


def ops_distributed_enter_binding(id: PythonObject, owner: PythonObject) raises -> PythonObject:
    return distributed_enter_py[DeviceExec, OPS_DEVICE](id, owner)


def ops_distributed_exit_binding(id: PythonObject) raises -> PythonObject:
    # __exit__ historically discards close's integer sentinel and returns None.
    _ = distributed_close_py[DeviceExec, OPS_DEVICE](id)
    return PythonObject(None)


def ops_distributed_close_binding(id: PythonObject) raises -> PythonObject:
    return distributed_close_py[DeviceExec, OPS_DEVICE](id)


comptime OWNED_PROGRAM_PUBLIC_API = SharedSlot[NativeOwnedProgramPublicAPI, ("MojolearnOwnedProgramPublicOPS_DEVICEAPIIdenticalV3" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnOwnedProgramPublicOPS_DEVICEAPIFastV3")]


def owned_program_public_native_binding(
    op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
    result: Int, context: Int, sink: NativeDescriptorError,
) abi("C") -> Int:
    if op != 3:
        return owned_program_public_native_v1[DeviceExec, OPS_DEVICE](op, aa, na, pp, np, ff, nf, result, context, sink)
    try:
        var request = owned_program_create_envelope[OPS_DEVICE](aa, na, pp, np, nf, result)
        var ids = owned_program_create_devices(request[])
        var executors = device_executors(ids)
        owned_program_create_execute[DeviceExec, OPS_DEVICE](request[], ids, executors^)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[0] = 0
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def owned_program_public_api_binding() raises -> PythonObject:
    var api = OWNED_PROGRAM_PUBLIC_API.get_or_create_ptr()
    if len(api[].entries) == 0:
        api[].entries.append(owned_program_public_native_binding)
    return neural_descriptor_capsule(api[].name, api[].entries)


def ops_owned_program_call_c_binding(py_self: PyObjectPtr, packed: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var args = PythonObject(from_borrowed=packed)
        if len(args) != 3:
            raise Error("TypeError: ops_owned_program_call expects three arguments")
        var answer = ops_owned_program_call_py(args[0], args[1], args[2])
        return answer.steal_data()
    except error:
        return graph_python_error(error)


def batch_source_call_c_binding(py_self: PyObjectPtr, packed: PyObjectPtr) abi("C") -> PyObjectPtr:
    # lane batch-source: mojolearn.ops.BatchSource's one entry (providers/python/batch_source_pyapi_door.mojo);
    # the handle holds no executor state, so both executors' bindings run the same door
    try:
        var args = PythonObject(from_borrowed=packed)
        if len(args) != 3:
            raise Error("TypeError: batch_source_call expects three arguments")
        var result = batch_source_call_py(args[0], args[1], args[2])
        return result.steal_data()
    except error:
        return graph_python_error(error)


def ops_program_public_call_c_binding(py_self: PyObjectPtr, packed: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var args = PythonObject(from_borrowed=packed)
        if len(args) != 3:
            raise Error("TypeError: ops_program_public_call expects three arguments")
        var result = ops_program_public_call_py[DeviceExec, OPS_DEVICE](args[0], args[1], args[2])
        return result.steal_data()
    except error:
        return graph_python_error(error)


def ops_session_call_c_binding(py_self: PyObjectPtr, packed: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var args = PythonObject(from_borrowed=packed)
        if len(args) != 3:
            raise Error("TypeError: ops_session_call expects three arguments")
        var result = ops_session_public_call_py[DeviceExec, OPS_DEVICE](args[0], args[1], args[2])
        return result.steal_data()
    except error:
        return graph_python_error(error)


def ops_program_execute_c_binding(py_self: PyObjectPtr, packed: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var args = PythonObject(from_borrowed=packed)
        if len(args) != 7:
            raise Error("TypeError: ops_program_execute expects 7 arguments")
        var result = ops_program_execute_binding(args[0], args[1], args[2], args[3], args[4], args[5], args[6])
        return result.steal_data()
    except error:
        return graph_python_error(error)


def ops_torch_program_run_c_binding(py_self: PyObjectPtr, packed: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var args = PythonObject(from_borrowed=packed)
        if len(args) != 4:
            raise Error("TypeError: ops_torch_program_run expects 4 arguments")
        var result = ops_torch_program_run_py(args[0], args[1], args[2], Bool(py=args[3]))
        return result.steal_data()
    except error:
        return graph_python_error(error)


def ops_imported_run_c_binding(py_self: PyObjectPtr, packed: PyObjectPtr) abi("C") -> PyObjectPtr:
    # mojolearn.importers.ImportedProgram.run: (program, arrays, named).
    try:
        var args = PythonObject(from_borrowed=packed)
        if len(args) != 3:
            raise Error("TypeError: ops_imported_run expects 3 arguments")
        var result = ops_imported_run_py(args[0], args[1], args[2])
        return result.steal_data()
    except error:
        return graph_python_error(error)


def ops_imported_run_device_c_binding(py_self: PyObjectPtr, packed: PyObjectPtr) abi("C") -> PyObjectPtr:
    # the torch.compile backend's device route: (program, inputs, outputs), CUDA and ROCm device buffers
    try:
        var args = PythonObject(from_borrowed=packed)
        if len(args) != 3:
            raise Error("TypeError: ops_imported_run_device expects 3 arguments")
        var result = ops_imported_run_device_py[OPS_DEVICE](args[0], args[1], args[2])
        return result.steal_data()
    except error:
        return graph_python_error(error)


def ops_program_inspect_c_binding(py_self: PyObjectPtr, packed: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var args = PythonObject(from_borrowed=packed)
        if len(args) != 3:
            raise Error("TypeError: ops_program_inspect expects 3 arguments")
        var result = ops_program_inspect_binding(args[0], args[1], args[2])
        return result.steal_data()
    except error:
        return graph_python_error(error)


def ops_session_initialize_c_binding(py_self: PyObjectPtr, packed: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var args = PythonObject(from_borrowed=packed)
        if len(args) != 6:
            raise Error("TypeError: ops_session_initialize expects 6 arguments")
        return ops_session_initialize_py(args[0], args[1], args[2], args[3], args[4], args[5]).steal_data()
    except error:
        return graph_python_error(error)


def ops_program_control_c_binding(py_self: PyObjectPtr, packed: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var args = PythonObject(from_borrowed=packed)
        if len(args) != 6:
            raise Error("TypeError: ops_program_control expects 6 arguments")
        var result = ops_program_control_binding(args[0], args[1], args[2], args[3], args[4], args[5])
        return result.steal_data()
    except error:
        return graph_python_error(error)


def ops_program_fit_native_c_binding(py_self: PyObjectPtr, packed: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var args = PythonObject(from_borrowed=packed)
        if len(args) != 5:
            raise Error("TypeError: ops_program_fit_native expects 5 arguments")
        var result = ops_program_fit_native_binding(args[0], args[1], args[2], args[3], args[4])
        return result.steal_data()
    except error:
        return graph_python_error(error)


def ops_program_execute_binding(sid: PythonObject, pid: PythonObject, owner_sid: PythonObject, arrays: PythonObject,
                                dynamic_shapes: PythonObject, optimize: PythonObject, profile: PythonObject) raises -> PythonObject:
    return ops_program_execute_py[DeviceExec, OPS_DEVICE](sid, pid, owner_sid, arrays, dynamic_shapes, optimize, profile)


def ops_program_inspect_binding(sid: PythonObject, pid: PythonObject, optimize: PythonObject) raises -> PythonObject:
    return ops_program_inspect_py[DeviceExec, OPS_DEVICE](sid, pid, optimize)


def ops_program_control_binding(sid: PythonObject, pid: PythonObject, programs: PythonObject,
                                arrays: PythonObject, limit: PythonObject, optimize: PythonObject) raises -> PythonObject:
    if len(programs) == 6:
        return ops_program_control_vjp_py[DeviceExec, OPS_DEVICE](sid, pid, programs, arrays, limit)
    return ops_program_control_py[DeviceExec, OPS_DEVICE](sid, pid, programs[1], programs[3],
                                               programs[0], programs[2], arrays, limit, optimize)


def ops_program_fit_native_binding(sid: PythonObject, pid: PythonObject, arrays: PythonObject,
                                   targets: PythonObject, options: PythonObject) raises -> PythonObject:
    return ops_program_fit_native_py[DeviceExec, OPS_DEVICE](sid, pid, arrays, targets, options[0],
                                                  options[1], options[2], options[3], options[4],
                                                  options[5], options[6], options[7])


def ops_shape_binding(sid: PythonObject, h: PythonObject) raises -> PythonObject:
    return ops_shape_py[DeviceExec, OPS_DEVICE](sid, h)


# Checkpoints (autograd/model_checkpoint.mojo, training/checkpoint.mojo's
# container): host files, the same bytes from every binding.
def model_save_checkpoint_binding(
    path: PythonObject, addrs: PythonObject, prog: PythonObject, ip: PythonObject, fp: PythonObject,
    classes: PythonObject,
) raises -> PythonObject:
    return model_save_checkpoint_py(path, addrs, prog, ip, fp, classes)


def model_checkpoint_info_binding(path: PythonObject) raises -> PythonObject:
    return model_checkpoint_info_py(path)


# Model verification reports (autograd/model_verify.mojo): host digests over
# files and returned arrays, the same numbers from every binding.
def verify_digest_binding(addr: PythonObject, nbytes: PythonObject) raises -> PythonObject:
    return verify_digest_py(addr, nbytes)


def verify_file_sha256_binding(path: PythonObject) raises -> PythonObject:
    return verify_file_sha256_py(path)


def verify_model_info_binding(path: PythonObject) raises -> PythonObject:
    return verify_model_info_py(path)


def verify_fill_binding(addr: PythonObject, n: PythonObject, seed: PythonObject, stream: PythonObject,
                        id_range: PythonObject) raises -> PythonObject:
    return verify_fill_py(addr, n, seed, stream, id_range)


def model_load_checkpoint_binding(path: PythonObject, addrs: PythonObject) raises -> PythonObject:
    return model_load_checkpoint_py(path, addrs)


def layer_norm_binding(addrs: PythonObject, ip: PythonObject, fp: PythonObject) raises -> PythonObject:
    var ex = DeviceExec()
    return layer_norm_py(ex, addrs, ip, fp)


def moe_forward_binding(addrs: PythonObject, ip: PythonObject) raises -> PythonObject:
    """ip = [T, D, F, E, k, renormalise] uploads the weights at addrs[1..3];
    a seventh entry > 0 is a `moe_weights_put` handle whose device copies
    are read instead (addrs[1..3] are then unread). Lane
    gap-neural-overhead2: the same launches on the same words."""
    if len(ip) == 7 and ival(ip, 6) > 0:
        var t = moe_forward_check(addrs, ip, 7)
        var w = moe_weights_ptrs(ival(ip, 6))
        var ex = DeviceExec()
        return moe_forward_run(ex, addrs, t[0], t[1], t[2], t[3], t[4], ival(ip, 5), w[0], w[1], w[2])
    var ex = DeviceExec()
    return moe_forward_py(ex, addrs, ip)


def moe_backward_binding(addrs: PythonObject, ip: PythonObject) raises -> PythonObject:
    """`moe_backward` (autograd/route_ops.mojo moe_backward_addrs, the tape step): ip = [T, D, F,
    E, k, renormalise]; a seventh entry > 0 is a `moe_weights_put` handle
    whose device copies are read instead of addrs[1..3]. The argument
    checks are the entry's."""
    var ex = DeviceExec()
    if len(ip) == 7 and ival(ip, 6) > 0:
        var w = moe_weights_ptrs(ival(ip, 6))
        return moe_backward_resident(ex, addrs, ip, [Int(w[0]), Int(w[1]), Int(w[2])])
    return moe_backward_py(ex, addrs, ip)


def moe_weights_put_binding(addrs: PythonObject, ip: PythonObject) raises -> PythonObject:
    """addrs = [router (E, D), gate_up (E, 2F, D), down (E, D, F)]; ip = [E, D, F]."""
    if len(addrs) != 3 or len(ip) != 3:
        raise Error("moe_weights_put: requires 3 addresses and [E, D, F]")
    return PythonObject(moe_weights_put(
        fptr(addrs[0], "router"), fptr(addrs[1], "gate_up_proj"), fptr(addrs[2], "down_proj"),
        ival(ip, 0), ival(ip, 1), ival(ip, 2),
    ))


def moe_forward_dev_binding(handles: PythonObject, ip: PythonObject) raises -> PythonObject:
    return moe_forward_dev_py(handles, ip)


def moe_forward_dev_alloc_binding(handles: PythonObject, ip: PythonObject, sizes: PythonObject) raises -> PythonObject:
    return moe_forward_dev_alloc_py(handles, ip, sizes)


def moe_weights_free_binding(h: PythonObject) raises -> PythonObject:
    moe_weights_free(Int(py=h))
    return PythonObject(0)


def onnx_read_binding(path: PythonObject) raises -> PythonObject:
    """importers.onnx.read: read and check the model file; returns its handle."""
    return onnx_read_py(path)


def onnx_buffers_binding(h: PythonObject) raises -> PythonObject:
    """The address of each buffer graph h holds (the model file, its own bytes, each external data file)."""
    return onnx_buffers_py(h)


def onnx_import_binding(
    h: PythonObject, sid: PythonObject, names: PythonObject, flat: PythonObject, addrs: PythonObject,
    source: PythonObject,
) raises -> PythonObject:
    """importers.import_model: resolve, refuse, lower and capture graph h in session sid."""
    return onnx_import_py[DeviceExec, OPS_DEVICE](h, sid, names, flat, addrs, source)


def onnx_import_file_binding(
    path: PythonObject, sid: PythonObject, names: PythonObject, flat: PythonObject, source: PythonObject,
) raises -> PythonObject:
    """importers.import_model of an ONNX file: read, resolve, refuse, lower and capture in session sid."""
    return onnx_import_file_py[DeviceExec, OPS_DEVICE](path, sid, names, flat, source)


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_x_sequence.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_x_sequence() -> PythonObject:
    comptime assert NEURAL_GUARDS_OK, "invalid integrated experiment configuration (neural guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_x_sequence")
        # The forecaster operations, published in the
        # sequence table (core/xseq_entry_table.mojo) for the sequence owner
        # (bindings/xseq_*_native.mojo); their former Python entries are gone.
        publish_x_sequence_device()
        # The member entries (core/member_abi.mojo): these estimators run as members of a meta-estimator.
        mlp_member_publish(Int(GLOBAL_NUMERIC_MODE), xseq_vendor_word(COMPILED_VENDOR), Int(XSEQ_DEVICE_OWNER.get_or_create_ptr()))
        cnn_member_publish(Int(GLOBAL_NUMERIC_MODE), xseq_vendor_word(COMPILED_VENDOR), Int(XSEQ_DEVICE_OWNER.get_or_create_ptr()))
        sequence_member_publish(Int(GLOBAL_NUMERIC_MODE), xseq_vendor_word(COMPILED_VENDOR), Int(XSEQ_DEVICE_OWNER.get_or_create_ptr()))
        forecast_seq_member_publish(Int(GLOBAL_NUMERIC_MODE), xseq_vendor_word(COMPILED_VENDOR), Int(XSEQ_DEVICE_OWNER.get_or_create_ptr()))
        m.def_function[numeric_mode_binding]("x_sequence_numeric_mode")
        m.def_function[vendor_binding]("x_sequence_vendor")
        m.def_function[resident_release_binding]("x_sequence_resident_release")
        m.def_function[resident_slots_binding]("x_sequence_resident_slots")
        m.def_function[rnn_fit_binding]("rnn_fit")
        m.def_function[rnn_predict_binding]("rnn_predict")
        m.def_function[optimizer_step_binding]("optimizer_step")
        # TOMBSTONE: sched_exp_block (dead native entry: no Python reader since the schedules went native; MOJOLEARN_SCHED_FAST_TABLE went with it) deleted 2026-10-26 by 9552c0ecb; code recoverable at 485ba9cc1.
        # Restore: git apply experiments/removed/sched_exp_block.patch
        m.def_function[mlp_fit_binding]("mlp_fit")
        m.def_function[mlp_predict_binding]("mlp_predict")
        # the model-description trainer (autograd/model.mojo)
        m.def_function[model_native_api_binding]("model_native_api_v1")
        m.def_function[session_public_api_binding]("session_public_api_v1")
        m.def_function[ops_session_public_connect_py]("ops_session_public_connect")
        m.def_py_c_function(ops_program_public_call_c_binding, "ops_program_public_call")
        m.def_py_c_function(batch_source_call_c_binding, "batch_source_call")
        m.def_function[owned_program_public_api_binding]("owned_program_public_api_v1")
        m.def_function[ops_owned_program_connect_py]("ops_owned_program_connect")
        m.def_py_c_function(ops_owned_program_call_c_binding, "ops_owned_program_call")
        m.def_function[model_fit_binding]("model_fit")
        m.def_function[model_predict_binding]("model_predict")
        m.def_function[model_n_params_binding]("model_n_params")
        m.def_function[model_labels_binding]("model_labels")
        m.def_function[model_gather_labels_binding]("model_gather_labels")
        m.def_function[model_predict_labels_binding]("model_predict_labels")
        m.def_function[model_fit_labels_binding]("model_fit_labels")
        m.def_function[model_import_params_binding]("model_import_params")
        # TOMBSTONE: ops_* per-op session entries + lamb_step (dead native entries: no live caller; ops.Session runs ops_session_call) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_sequence.patch
        # the operation session (autograd/ops_api.mojo)
        _ = m.add_type[SessionLifetime[DeviceExec, OPS_DEVICE]]("_OpsSessionLifetime")
        # a BatchSource handle's opened source, kept across fit calls (providers/python/batch_source_pyapi_door.mojo)
        _ = m.add_type[BatchSourceOwner[True]]("_BatchSourceOwner")
        m.def_function[ops_session_create_binding]("ops_session_create")
        m.def_function[small_mlp_program_binding]("small_mlp_program")
        m.def_function[scvi_binding]("scvi_call")  # scvi-2
        # TOMBSTONE: ops_* per-op session entries + lamb_step (dead native entries: no live caller; ops.Session runs ops_session_call) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_sequence.patch
        m.def_function[ops_shape_binding]("ops_shape")
        # TOMBSTONE: ops_* per-op session entries + lamb_step (dead native entries: no live caller; ops.Session runs ops_session_call) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_sequence.patch
        m.def_py_c_function(ops_session_call_c_binding, "ops_session_call")
        m.def_py_c_function(ops_session_initialize_c_binding, "ops_session_initialize")
        m.def_py_c_function(ops_program_execute_c_binding, "ops_program_execute")
        m.def_py_c_function(ops_program_inspect_c_binding, "ops_program_inspect")
        m.def_py_c_function(ops_imported_run_c_binding, "ops_imported_run")
        m.def_py_c_function(ops_torch_program_run_c_binding, "ops_torch_program_run")
        m.def_py_c_function(ops_imported_run_device_c_binding, "ops_imported_run_device")
        m.def_py_c_function(ops_program_control_c_binding, "ops_program_control")
        # TOMBSTONE: ops_* per-op session entries + lamb_step (dead native entries: no live caller; ops.Session runs ops_session_call) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_sequence.patch
        m.def_function[ops_partitioned_open_binding]("ops_partitioned_open")
        m.def_function[ops_partitioned_load_binding]("ops_partitioned_load")
        m.def_function[ops_partitioned_fit_binding]("ops_partitioned_fit")
        m.def_function[ops_partitioned_run_binding]("ops_partitioned_run")
        m.def_function[ops_partitioned_state_binding]("ops_partitioned_state")
        m.def_function[ops_partitioned_residency_binding]("ops_partitioned_residency")
        m.def_function[ops_partitioned_save_binding]("ops_partitioned_save")
        m.def_function[ops_partitioned_close_binding]("ops_partitioned_close")
        m.def_function[ops_partitioned_enter_binding]("ops_partitioned_enter")
        m.def_function[ops_partitioned_exit_binding]("ops_partitioned_exit")
        m.def_function[ops_partitioned_profile_binding]("ops_partitioned_profile")
        m.def_function[ops_distributed_open_binding]("ops_distributed_open")
        m.def_function[ops_distributed_load_binding]("ops_distributed_load")
        m.def_function[ops_distributed_fit_binding]("ops_distributed_fit")
        m.def_function[ops_distributed_run_binding]("ops_distributed_run")
        m.def_function[ops_distributed_state_binding]("ops_distributed_state")
        m.def_function[ops_distributed_residency_binding]("ops_distributed_residency")
        m.def_function[ops_distributed_save_binding]("ops_distributed_save")
        m.def_function[ops_distributed_close_binding]("ops_distributed_close")
        m.def_function[ops_distributed_enter_binding]("ops_distributed_enter")
        m.def_function[ops_distributed_exit_binding]("ops_distributed_exit")
        m.def_py_c_function(ops_program_fit_native_c_binding, "ops_program_fit_native")
        # TOMBSTONE: ops_* per-op session entries + lamb_step (dead native entries: no live caller; ops.Session runs ops_session_call) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_sequence.patch
        m.def_function[model_save_checkpoint_binding]("model_save_checkpoint")
        m.def_function[model_checkpoint_info_binding]("model_checkpoint_info")
        m.def_function[model_load_checkpoint_binding]("model_load_checkpoint")
        m.def_function[verify_digest_binding]("verify_digest")
        m.def_function[verify_file_sha256_binding]("verify_file_sha256")
        m.def_function[verify_model_info_binding]("verify_model_info")
        m.def_function[verify_fill_binding]("verify_fill")
        # TOMBSTONE: ops_* per-op session entries + lamb_step (dead native entries: no live caller; ops.Session runs ops_session_call) deleted 2026-10-26 by e4236afa3; code recoverable at a88745022.
        # Restore: git apply experiments/removed/dead_entries_x_sequence.patch
        # the resident optimizer state (sequence/opt_resident.mojo)
        m.def_function[optimizer_resident_open_binding]("optimizer_resident_open")
        m.def_function[lamb_resident_open_binding]("lamb_resident_open")
        m.def_function[optimizer_resident_close_binding]("optimizer_resident_close")
        m.def_function[optimizer_resident_move_binding]("optimizer_resident_move")
        m.def_function[optimizer_resident_step_binding]("optimizer_resident_step")
        m.def_function[lamb_resident_step_binding]("lamb_resident_step")
        # Adafactor's second moment on the device (FAST + Apple default; the
        # Python side uses it only when these exist)
        comptime if AF_RESIDENT:
            m.def_function[adafactor_resident_open_binding]("adafactor_resident_open")
            m.def_function[adafactor_resident_step_binding]("adafactor_resident_step")
        # the public optimizers' one native call per method (sequence/opt_public*.mojo)
        m.def_function[layer_norm_binding]("layer_norm")
        # lane gap-neural-io: resident tensors and the device-I/O entries
        # (the Python side uses them only when they exist; the host binding
        # has none)
        m.def_function[seq_tensor_alloc_binding]("seq_tensor_alloc")
        m.def_function[seq_tensor_free_binding]("seq_tensor_free")
        m.def_function[seq_tensor_upload_binding]("seq_tensor_upload")
        m.def_function[seq_tensor_download_binding]("seq_tensor_download")
        m.def_function[seq_tensor_copy_binding]("seq_tensor_copy")
        m.def_function[optimizer_resident_step_dev_binding]("optimizer_resident_step_dev")
        m.def_function[lamb_resident_step_dev_binding]("lamb_resident_step_dev")
        comptime if AF_RESIDENT:
            m.def_function[adafactor_resident_step_dev_binding]("adafactor_resident_step_dev")
        m.def_function[layer_norm_dev_binding]("layer_norm_dev")
        m.def_function[layer_norm_dev_alloc_binding]("layer_norm_dev_alloc")
        m.def_function[moe_forward_binding]("moe_forward")
        m.def_function[moe_backward_binding]("moe_backward")
        m.def_function[moe_weights_put_binding]("moe_weights_put")
        m.def_function[moe_weights_free_binding]("moe_weights_free")
        # the ONNX model reader (autograd/import_reader.mojo, import_resolve.mojo)
        m.def_function[onnx_native_api_py]("onnx_native_api_v1")
        m.def_function[onnx_read_binding]("onnx_read")
        m.def_function[onnx_buffers_binding]("onnx_buffers")
        m.def_function[onnx_import_binding]("onnx_import")
        m.def_function[onnx_import_file_binding]("onnx_import_file")
        m.def_py_c_function(ops_import_model_c, "ops_import_model")
        m.def_py_c_function(graph_record_c, "ops_graph_record")
        m.def_function[moe_forward_dev_binding]("moe_forward_dev")
        m.def_function[moe_forward_dev_alloc_binding]("moe_forward_dev_alloc")
        # The native sequence optimizer door's table (core/byte_lm_entry_table.mojo).
        publish_seq_opt_entries()
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_x_sequence: ", e))
