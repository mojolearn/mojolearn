# SPDX-License-Identifier: Apache-2.0
# Native normalization for the existing Session API. Public wrappers hand
# over objects unchanged; this boundary owns descriptors, options and outputs.
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_item, py_setattr, py_setitem, py_type, py_contains
from sequence.exec_trait import Exec
from bindings.autograd_keys_unpack import autograd_keys, AutogradKeys
from bindings.py_keys import py_op_add, py_op_code
from core.shared_slot import SharedSlot
from sequence.ops import FP
from autograd.ops_api import ops_session, ops_session_registry_token
from providers.python.autograd_program_pyapi_door import program_input, _integer, ops_program_fit_native_py, ops_program_execute_py, fit_stop_options
from autograd.ops_frontend_impl import session_split, clip_low_unbounded, clip_high_unbounded
from autograd.ops_block_frontend import (
    SESSION_ATTENTION_MIN_PIECES, SESSION_ATTENTION_GATE, session_mamba_code, session_attention_ints,
    session_attention_option_words, session_block_create, session_block_step, session_lm_rows, session_lm_pick,
    session_lm_alive, session_rnn, session_rnn_state, session_projected_lstm,
)
from sequence.ops import CELL_LSTM, CELL_GRU, CELL_RNN_TANH
from autograd.block_step_ops import OPS_ATTN_STEP
from autograd.per_step_ops import OPS_WEIGHTED_LOSS
from autograd.program_io import ProgramInput
from core.cast_in import CastIn
from providers.python.autograd_program_arrays_pyapi_door import output_array_unfilled, is_integer_input, uint64_input, program_admit_value, program_numeric_scalar, program_builtin_types
from providers.python.autograd_pyapi_door import program_info, ops_profile_reset_py, ops_profile_report_py
from providers.python.autograd_model_checkpoint_pyapi_unpack import ops_load_program_py
from providers.python.autograd_model_checkpoint_pyapi_pack import ops_save_state_py, ops_load_state_py
from providers.python.autograd_program_save_pyapi_door import ops_program_save_native_py
from providers.python.autograd_program_owner_pyapi_door import program_initialize_owner, program_new_owner, program_owner_fields
from providers.python.autograd_owned_program_public_pyapi_door import ops_owned_program_create_request_py
from providers.python.autograd_program_public_dispatch_pyapi_pack import ops_program_public_execute_py
from bindings.native_json_door import native_path
from providers.python.autograd_weight_frontend_pyapi_pack import ops_weights_native_py
from providers.python.autograd_session_frontend_pyapi_door import ops_session_fields
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_resource_handle, neural_descriptor_resource_close
from providers.python.autograd_execution_profile_pyapi_pack import execution_profile_object
from providers.python.autograd_control_checkpoint_pyapi_pack import control_save_py, control_load_py
from providers.python.autograd_gradient_diagnostics_pyapi_pack import gradient_report_py
# nn-blocks-scan begin: Session.scan (autograd/nn_scan_frontend.mojo)
from autograd.nn_scan_frontend import session_scan
# activation-ckpt: Session.checkpoint (autograd/nn_ckpt_frontend.mojo)
from autograd.nn_ckpt_frontend import session_checkpoint
from autograd.autograd_ops_frontend_run import _SOP_CHECKPOINT
from autograd.autograd_ops_frontend_run import _SOP_SCAN, _SOP_LOAD_TRAINING
from autograd.program_training_checkpoint import program_training_load
from providers.python.batch_source_pyapi_door import batch_source_training_part, batch_source_reposition
# nn-blocks-scan end
# nn-blocks-cbw begin
from autograd.program import OpsProgram
# nn-blocks-cbw end
# p090n-gradcheck begin: mojolearn.ops.gradcheck (autograd/nn_gradcheck.mojo)
from autograd.program import PROGRAM_IN_IDS
from autograd.ops_api import OpsSession
from autograd.autograd_ops_frontend_run import _SOP_GRADCHECK
from autograd.nn_gradcheck import GradcheckResult, gradcheck_session
from providers.python.autograd_program_pyapi_door import program_inputs
# p090n-gradcheck end


# Session operation codes (row N089, lesson 12) and their one-per-process
# name table: the RUN half of this file, autograd/autograd_ops_frontend_run.mojo
# (wave 8 run split). The dispatch below compares the integer codes.
from autograd.autograd_ops_frontend_run import (
    _SESSION_OP_CODES, _append,
    _SOP_PROGRAM_PUBLIC, _SOP_PROGRAM_INIT, _SOP_ENTER, _SOP_FREE_PROGRAM, _SOP_CLOSE, _SOP_EXIT,
    _SOP_PROFILE_RESET, _SOP_PROFILE_REPORT, _SOP_LOAD_PARTITIONED, _SOP_LOAD_DISTRIBUTED,
    _SOP_PROGRAM_RUN, _SOP_FIT, _SOP_FIT_IF, _SOP_GRADIENT_REPORT, _SOP_EXECUTION_PROFILE_BEGIN,
    _SOP_EXECUTION_PROFILE_END, _SOP_SAVE_CONTROL, _SOP_LOAD_CONTROL, _SOP_SAVE_PROGRAM,
    _SOP_LOAD_WEIGHTS, _SOP_TENSOR, _SOP_IDS, _SOP_SHAPE, _SOP_NUMPY, _SOP_GRAD, _SOP_SCALAR,
    _SOP_CAPTURE, _SOP_LOAD_PROGRAM, _SOP_SAVE_STATE, _SOP_LOAD_STATE, _SOP_RESET, _SOP_FREE,
    _SOP_BACKWARD, _SOP_GRAD_TENSOR, _SOP_VJP, _SOP_HVP, _SOP_JVP, _SOP_ZERO_GRAD, _SOP_OPTIMIZER,
    _SOP_STEP, _SOP_SCHEDULER_STEP, _SOP_LEARNING_RATE, _SOP_OPTIMIZER_STATE,
    _SOP_LOAD_OPTIMIZER_STATE, _SOP_COPY, _SOP_DETACH, _SOP_MATMUL, _SOP_ADD, _SOP_SUB, _SOP_MUL,
    _SOP_DIV, _SOP_RELU, _SOP_SIGMOID, _SOP_TANH, _SOP_EXP, _SOP_LOG, _SOP_SQRT, _SOP_ERF,
    _SOP_SOFTPLUS, _SOP_SILU, _SOP_HARD_SWISH, _SOP_ABS, _SOP_FLOOR, _SOP_CEIL, _SOP_ROUND,
    _SOP_SIN, _SOP_COS, _SOP_SIGN, _SOP_RECIPROCAL, _SOP_POW, _SOP_MINIMUM, _SOP_MAXIMUM,
    _SOP_WHERE, _SOP_FULL, _SOP_EXPAND, _SOP_SCALE, _SOP_LEAKY_RELU, _SOP_ELU, _SOP_POW_SCALAR,
    _SOP_HARD_SIGMOID, _SOP_TRANSPOSE, _SOP_PERMUTE, _SOP_RESHAPE, _SOP_FLATTEN, _SOP_SQUEEZE,
    _SOP_UNSQUEEZE, _SOP_SUM, _SOP_MEAN, _SOP_MAX, _SOP_ANY, _SOP_ALL, _SOP_SOFTMAX,
    _SOP_LOG_SOFTMAX, _SOP_CONCAT, _SOP_SPLIT, _SOP_EMBEDDING, _SOP_TAKE, _SOP_CONV2D, _SOP_LINEAR,
    _SOP_MAX_POOL2D, _SOP_AVG_POOL2D, _SOP_GELU, _SOP_CLIP, _SOP_EQUAL, _SOP_NOT_EQUAL,
    _SOP_GREATER, _SOP_GREATER_EQUAL, _SOP_LESS, _SOP_LESS_EQUAL, _SOP_LOGICAL_NOT,
    _SOP_LOGICAL_AND, _SOP_LOGICAL_OR, _SOP_ARGMAX, _SOP_PAD, _SOP_CUMSUM, _SOP_INDEX,
    _SOP_LAYER_NORM, _SOP_TRANSFORMER_SOFTMAX, _SOP_TRANSFORMER_LINEAR, _SOP_RMS_NORM, _SOP_ROTARY,
    _SOP_DROPOUT, _SOP_PERMUTATION, _SOP_GATHER_ROWS, _SOP_MSE, _SOP_MAE, _SOP_HUBER,
    _SOP_BCE_WITH_LOGITS, _SOP_CROSS_ENTROPY, _SOP_ACCURACY, _SOP_LOG_LOSS, _SOP_ROC_AUC,
    _SOP_STATE, _SOP_MAMBA_BLOCK, _SOP_ATTENTION_BLOCK, _SOP_MAMBA_STEP, _SOP_ATTENTION_STEP, _SOP_SMALL_MLP,
    _SOP_LM_HEAD_LOSS, _SOP_LM_ROWS, _SOP_LM_PICK, _SOP_LM_ALIVE, _SOP_LM_EMBEDDING, _SOP_CONV_BLOCK,
    _SOP_CONV_LINEAR, _SOP_LSTM, _SOP_GRU, _SOP_RNN,
    _SOP_CUSTOM_OP, _SOP_CUSTOM,  # nn-blocks-cbw
)
# nn-blocks-qkv begin
from autograd.autograd_ops_frontend_run import _SOP_ATTENTION_QKV
# nn-blocks-qkv end
# nn-blocks-pg begin: optimizer parameter groups and the shared optimizer UNPACK / PACK
from autograd.autograd_ops_frontend_run import _SOP_PG_FIRST, _SOP_PG_LAST
from providers.python.nn_pg_pyapi_door import (
    pg_session_call_py, ops_optimizer_unpack, ops_optimizer_state_pack, ops_optimizer_state_unpack,
)
# nn-blocks-pg end
# nn-blocks-scatter begin
from autograd.autograd_ops_frontend_run import _SOP_SCATTER_ADD, _SOP_SEGMENT_SUM, _SOP_SEGMENT_MEAN, _SOP_SEGMENT_MAX
from autograd.nn_scatter import OPS_SCATTER_ADD, OPS_SEGMENT_SUM
# nn-blocks-scatter end
# onnx-ops-4 begin: ScatterND and NonMaxSuppression (session codes 117, 250, 251)
from autograd.autograd_ops_frontend_run import _SOP_SCATTER_ND, _SOP_NMS
from autograd.nn_scatter import OPS_SCATTER_ND, scatter_nd_kind
from autograd.nms import OPS_NMS, OPS_NMS_COUNT
# onnx-ops-4 end
# session-ops-resize begin
from autograd.autograd_ops_frontend_run import _SOP_INTERPOLATE, _SOP_PIXEL_SHUFFLE, _SOP_PIXEL_UNSHUFFLE
from autograd.session_ops_resize import (
    OPS_INTERPOLATE, OPS_PIXEL_SHUFFLE, OPS_PIXEL_UNSHUFFLE, OPS_PAD_MODE, RSZ_NEAREST, RSZ_LINEAR, RSZ_BILINEAR,
    RSZ_PAD_REFLECT, RSZ_PAD_REPLICATE,
)
# session-ops-resize end
# session-ops-conv begin: Sequential's convolutions as Session ops (autograd/session_ops_conv.mojo)
from autograd.autograd_ops_frontend_run import (
    _SOP_CONV1D, _SOP_CONV3D, _SOP_CONV_TRANSPOSE1D, _SOP_CONV_TRANSPOSE2D,
)
from autograd.session_ops_conv import (
    OPS_CONV1D, OPS_CONV2D_ND, OPS_CONV3D, OPS_CONV_TRANSPOSE1D, OPS_CONV_TRANSPOSE2D,
)
from autograd.rankn import ShapeN
from bindings.native_class_admission_door import static_builtin_type
# session-ops-conv end
# session-ops-pool begin: Sequential's pools as Session ops (autograd/session_ops_pool.mojo, codes 140..148)
from autograd.autograd_ops_frontend_run import (
    _SOP_MAX_POOL1D, _SOP_AVG_POOL1D, _SOP_MAX_POOL3D, _SOP_AVG_POOL3D, _SOP_ADAPTIVE_AVG_POOL3D,
    _SOP_ADAPTIVE_AVG_POOL1D, _SOP_ADAPTIVE_MAX_POOL1D, _SOP_ADAPTIVE_AVG_POOL2D, _SOP_ADAPTIVE_MAX_POOL2D,
)
from autograd.session_ops_pool import (
    OPS_POOL_MAX1D, OPS_POOL_AVG1D, OPS_POOL_MAX2D, OPS_POOL_AVG2D, OPS_POOL_MAX3D, OPS_POOL_AVG3D,
    OPS_POOL_ADAPTIVE_AVG3D, OPS_POOL_ADAPTIVE_AVG, OPS_POOL_ADAPTIVE_MAX,
)


def _pool_axes(x: PythonObject, n: Int, name: String, low: Int) raises -> List[Int]:
    """A pool argument as n per-axis values: one integer for every axis, or a tuple / list of n integers
    (PyTorch's int-or-tuple arguments). Read once per call (UNPACK)."""
    if _is_int(x):
        return List[Int](length=n, fill=_int(x, name, low))
    var count = 0
    try:
        count = len(x)
    except problem:
        raise Error("TypeError: " + name + " must be an integer or a tuple of " + String(n) + " integers")
    if count != n:
        raise Error("ValueError: " + name + " must be an integer or a tuple of " + String(n) + " integers, got "
                    + String(count) + " values")
    var out = List[Int](capacity=n)
    for k in range(n):  # small-loop(at most three pooled axes): public metadata
        out.append(_int(x[k], name, low))
    return out^


def _pool_words(n: Int, is_max: Bool, args: PythonObject) raises -> List[Int]:
    """The integer words of an n-axis pool (autograd/session_ops_pool.mojo pool_int_count): kernel, stride and
    padding per axis, then dilation per axis and ceil_mode (max), or ceil_mode, count_include_pad and, for 2-D and
    3-D, divisor_override (avg). args are PyTorch's: max (x, kernel_size, stride, padding, dilation, ceil_mode,
    return_indices); avg (x, kernel_size, stride, padding, ceil_mode, count_include_pad[, divisor_override])."""
    var words = _pool_axes(args[1], n, "kernel_size", 1)
    if _nil(args[2]):
        _append(words, words.copy())  # stride None: PyTorch's default, the window
    else:
        _append(words, _pool_axes(args[2], n, "stride", 1))
    _append(words, _pool_axes(args[3], n, "padding", 0))
    if is_max:
        if Bool(py=args[6]):
            raise Error("ValueError: return_indices=True is not supported: a Session operation returns one tensor")
        _append(words, _pool_axes(args[4], n, "dilation", 1))
        words.append(Int(Bool(py=args[5])))
    else:
        words.append(Int(Bool(py=args[4])))
        words.append(Int(Bool(py=args[5])))
        if n > 1:
            words.append(0 if _nil(args[6]) else _int(args[6], "divisor_override", 1))
    return words^


def _pool2d_plain(w: List[Int], is_max: Bool) -> Bool:
    """True when a max_pool2d / avg_pool2d call uses no option the old codes 45 / 46 lack (square window and step,
    no padding, floor mode; max: no dilation; avg: no divisor_override): it keeps its old code and words."""
    if w[0] != w[1] or w[2] != w[3] or w[4] != 0 or w[5] != 0:
        return False
    if is_max:
        return w[6] == 1 and w[7] == 1 and w[8] == 0
    return w[6] == 0 and w[8] == 0  # no padding and floor mode: count_include_pad changes no window


def _pool2d_plain_args(is_max: Bool, args: PythonObject) raises -> Bool:
    """True when a max_pool2d / avg_pool2d call is the plain one, decided from the arguments alone (type tests
    and scalar reads, no list): an integer kernel_size, stride None or an integer, padding the integer 0, floor
    mode, and for max dilation the integer 1 and no return_indices, for avg no divisor_override
    (count_include_pad changes no window without padding in floor mode). Any other call, a refused one included,
    goes through _pool_words, which reads and refuses each argument by name."""
    if not _is_int(args[1]) or not (_nil(args[2]) or _is_int(args[2])) or not _is_int(args[3]):
        return False
    if _int(args[3], "padding", 0) != 0:
        return False
    if is_max:
        if not _is_int(args[4]):
            return False
        return _int(args[4], "dilation", 1) == 1 and not Bool(py=args[5]) and not Bool(py=args[6])
    return not Bool(py=args[4]) and _nil(args[6])


def _adaptive_sizes(x: PythonObject, n: Int) raises -> List[Int]:
    """An adaptive pool's output_size as n values: an integer, or a tuple of n entries each an integer or None
    (None keeps the input's size: word 0)."""
    if _is_int(x):
        return List[Int](length=n, fill=_int(x, "output_size", 1))
    var count = 0
    try:
        count = len(x)
    except problem:
        raise Error("TypeError: output_size must be an integer or a tuple of " + String(n) + " integers or None")
    if count != n:
        raise Error("ValueError: output_size must be an integer or a tuple of " + String(n)
                    + " integers or None, got " + String(count) + " values")
    var out = List[Int](capacity=n)
    for k in range(n):  # small-loop(at most three output sizes): public metadata
        out.append(0 if _nil(x[k]) else _int(x[k], "output_size", 1))
    return out^
# session-ops-pool end
# session-ops-extra begin
from autograd.autograd_ops_frontend_run import _SOP_SEQUENCE_MASK, _SOP_TOPK, _SOP_GATHER, _SOP_LOGSUMEXP
from autograd.autograd_ops_frontend_run import _SOP_FLIP  # nn-3d-infer
from autograd.autograd_ops_frontend_run import _SOP_CONV_TRANSPOSE3D  # lane conv3d-direct-1
from autograd.session_ops_conv import OPS_CONV_TRANSPOSE3D  # lane conv3d-direct-1
from autograd.session_ops_extra import OPS_FLIP  # nn-3d-infer
from autograd.session_ops_extra import (
    OPS_SEQUENCE_MASK, OPS_TOPK_INDICES, OPS_GATHER_AXIS, OPS_LOGSUMEXP, OPS_SOFT_CROSS_ENTROPY,
    OPS_SOFT_CROSS_ENTROPY_WEIGHTED,
)
# session-ops-extra end
# session-ops-rest begin: norms, prelu, mish, multi-head attention, positional encoding, losses, raw SSM scans
from autograd.autograd_ops_frontend_run import _SOP_SOR_FIRST, _SOP_SOR_LAST
from providers.python.session_ops_rest_pyapi_door import sor_unpack
# tensor-ops: the tensor-op library (providers/python/tensor_ops_pyapi_door.mojo), the chain's last names
from autograd.autograd_ops_frontend_run import _SOP_TNS_FIRST, _SOP_TNS_LAST
from providers.python.tensor_ops_pyapi_door import tns_session_call_py
# session-ops-rest end
# scvi-1 begin: lgamma, digamma, randn_like and the count log-likelihoods (frontend codes 1240..1245)
from autograd.autograd_ops_frontend_run import _SOP_SPF_FIRST, _SOP_SPF_LAST, _SOP_SPF_RANDN_LIKE, _SOP_SPF_POISSON
from autograd.special_session import OPS_SPF_FIRST
# fft-2: the spectral family's frontend codes (autograd/autograd_ops_frontend_run.mojo) and session codes
from autograd.autograd_ops_frontend_run import _SOP_SPX_FIRST, _SOP_SPX_LAST, _SOP_SPX_IRFFT, _SOP_SPX_AFNO2D
from autograd.autograd_ops_frontend_run import _SOP_SPX_FFTN  # merge-wave-7: the n-axis offset
from autograd.spectral_session import OPS_SPX_FIRST
# scvi-1 end
# gnn-edge-1 begin: nn_conv, dmpnn, mesh_block (frontend codes 1300..1302, providers/python/gnn_edge_pyapi_door.mojo)
from autograd.autograd_ops_frontend_run import _SOP_GNN_FIRST, _SOP_GNN_LAST
from providers.python.gnn_edge_pyapi_door import gnn_unpack
# gnn-edge-1 end


struct _SessionOpNames(Defaultable, Movable):
    # The Session operation names as one Python dictionary (interned name ->
    # code), built once per process from the native table of the RUN half.
    var ready: Bool
    var ops: PythonObject

    def __init__(out self):
        self.ready = False
        self.ops = PythonObject(None)


comptime _SESSION_OP_NAMES = SharedSlot[_SessionOpNames, "MojolearnSessionOpNamesV1"]


def _session_op_names() raises -> PythonObject:
    var held = _SESSION_OP_NAMES.get_or_create_ptr()
    if not held[].ready:
        var ops = Python.dict()
        var native = _SESSION_OP_CODES.get_or_create_ptr()
        for item in native[].codes.items():  # driver-loop: over the fixed Session operation names, once per process
            py_op_add(ops, item.key, item.value)
        held[].ops = ops
        held[].ready = True
    return held[].ops


def _nil(x: PythonObject) -> Bool:
    return x is PythonObject(None)


def _int(x: PythonObject, name: String = "integer", low: Int = -9223372036854775807) raises -> Int:
    return _integer(x, name, low)


def _float(x: PythonObject, name: String) raises -> Float32:
    # A real number for the scalar argument `name`; anything else (a str,
    # None, an object without __float__) is refused naming the argument.
    if not program_numeric_scalar(x):
        raise Error("TypeError: " + name + " must be a native real scalar without conversion hooks")
    try:
        return Float32(py=x)
    except error:
        raise Error("TypeError: " + name + " must be a real number")


def _is_int(x: PythonObject) raises -> Bool:
    return is_integer_input(x)


def _ints(x: PythonObject, name: String = "integer", low: Int = -9223372036854775807) raises -> List[Int]:
    var out = List[Int]()
    if _is_int(x):
        out.append(_int(x, name, low))
    else:
        for k in range(len(x)):  # driver-loop: over public handle/shape metadata
            out.append(_int(x[k], name, low))
    return out^


def _axes(x: PythonObject) raises -> List[Int]:
    if _nil(x):
        return List[Int]()
    var axes = _ints(x, "axis")
    if len(axes) > 8:
        raise Error("ValueError: axis lists more than eight axes")
    return axes^


def _keep(x: PythonObject) raises -> Int:
    return -1 if _nil(x) else Int(Bool(py=x))


def _seed_words(x: PythonObject) raises -> List[Int]:
    if not _is_int(x):
        raise Error("TypeError: seed must be an integer")
    var seed = uint64_input(x, "seed")
    var out = List[Int]()
    out.append(Int(seed & 0xffffffff))
    out.append(Int(seed >> 32))
    return out^




# fft-2 begin: UNPACK of the spectral family (session codes 260..264, autograd/spectral_session.mojo), in the Python
# methods' argument order (python/mojolearn/ops.py, the fft-2 group): torch.fft's names
def _spx_norm(x: PythonObject) raises -> Int:
    """None or "backward" / "ortho" / "forward" (torch.fft's words)."""
    if _nil(x):
        return 0
    var b = native_loaded_module("builtins")
    if py_type(x) is b.str:
        var s = String(py=x)
        if s == "backward":
            return 0
        if s == "ortho":
            return 1
        if s == "forward":
            return 2
    raise Error('ValueError: Invalid normalization mode: norm must be "backward", "ortho" or "forward"')


def _spx_unpack(op: Int, args: PythonObject, mut hs: List[Int], mut ints: List[Int], mut fs: List[Float32]) raises -> Int:
    """The session code of frontend code `op` (1280..1288) and its words: one-axis forms (x, n, dim, norm),
    n-axis forms (x, s, dim, norm), afno2d (x, w1, b1, w2, b2, num_blocks, sparsity_threshold,
    hard_thresholding_fraction)."""
    if op == _SOP_SPX_AFNO2D:
        for k in range(5):  # small-loop(five operand handles): public metadata
            hs.append(_int(args[k], "tensor", 1))
        ints.append(_int(args[5], "num_blocks", 1))
        fs.append(_float(args[6], "sparsity_threshold"))
        fs.append(_float(args[7], "hard_thresholding_fraction"))
        return OPS_SPX_FIRST + 4
    hs.append(_int(args[0], "tensor", 1))
    ints.append(_spx_norm(args[3]))
    if op <= _SOP_SPX_IRFFT:
        # one axis: dim (an integer), n (None: the input's length)
        ints.append(1)
        ints.append(_int(args[2], "dim"))
        if _nil(args[1]):
            ints.append(0)
        else:
            ints.append(1)
            ints.append(_int(args[1], "n", 1))
        # merge-wave-7: by the offset in the frontend range (1280..1283 -> 260..263), a compile-time constant
        return OPS_SPX_FIRST + (op - _SOP_SPX_FIRST)
    # several axes: dim (None, or a sequence), s (None, or a sequence; -1 keeps a length)
    if _nil(args[2]):
        ints.append(-1 if _nil(args[1]) else 0)
    else:
        var dims = _ints(args[2], "dim")
        ints.append(len(dims))
        for k in range(len(dims)):  # small-loop(at most three axes): public metadata
            ints.append(dims[k])
    if _nil(args[1]):
        ints.append(0)
    else:
        var s = _ints(args[1], "s", -1)
        ints.append(len(s))
        for k in range(len(s)):  # small-loop(at most three lengths): public metadata
            ints.append(s[k])
    # merge-wave-7: 1285..1288 -> 260..263, by the offset from the first n-axis code
    return OPS_SPX_FIRST + (op - _SOP_SPX_FFTN)
# fft-2 end


# scvi-1 begin: UNPACK of the special-function family (session codes 240..245, autograd/special_session.mojo), in
# the Python methods' argument order (python/mojolearn/ops.py, the scvi-1 group)
def _spf_unpack(op: Int, args: PythonObject, mut hs: List[Int], mut ints: List[Int], mut fs: List[Float32]) raises -> Int:
    """The session code of frontend code `op` (1240..1245) and its operands, integers and floats."""
    var code = op - 1000
    var n = 1
    if op == _SOP_SPF_POISSON or code == OPS_SPF_FIRST + 6:
        n = 2  # poisson_log_prob (x, rate); scvi-2: gamma_sample (concentration, rate, seed, counter)
    elif code == OPS_SPF_FIRST + 3:
        n = 3  # nb_log_prob (x, mu, theta, eps)
    elif code == OPS_SPF_FIRST + 4:
        n = 4  # zinb_log_prob (x, mu, theta, pi_logits, eps)
    for k in range(n):  # small-loop(one to four operand handles): public metadata
        hs.append(_int(args[k], "tensor", 1))
    if op == _SOP_SPF_RANDN_LIKE or code >= OPS_SPF_FIRST + 6:
        # (x, seed, counter): the seed's two 32-bit words, then the counter (a training replay advances it);
        # scvi-2: gamma_sample (concentration, rate, seed, counter) and poisson_sample (rate, seed, counter)
        ints = _seed_words(args[n])
        ints.append(_int(args[n + 1], "counter", 0))
    elif n >= 3:
        fs.append(_float(args[n], "eps"))
    return code
# scvi-1 end


# session-ops-conv begin: UNPACK of the convolutions' PyTorch arguments (an int or one int per spatial axis;
# padding also 'valid' or 'same'), read once per call into the integer words of autograd/session_ops_conv.mojo
def _conv_axes(x: PythonObject, n: Int, name: String, what: String, low: Int) raises -> List[Int]:
    """`x` as n words: an int repeated, or a tuple / list of n ints (PyTorch's `_single` / `_pair` /
    `_triple`)."""
    if _is_int(x):
        return List[Int](length=n, fill=_int(x, name, low))
    var cls = py_type(x)
    if cls is static_builtin_type("builtins", "str"):
        raise Error("ValueError: " + what + ": " + name + " must be an integer or a tuple of " + String(n)
                    + " integers")
    if not (cls is static_builtin_type("builtins", "tuple") or cls is static_builtin_type("builtins", "list")):
        raise Error("TypeError: " + name + " must be an integer or a tuple of integers")
    var words = _ints(x, name, low)
    if len(words) != n:
        raise Error("ValueError: " + what + ": " + name + " must be an integer or a tuple of " + String(n)
                    + " integers, got " + String(len(words)) + " values")
    return words^


def _conv_padding(x: PythonObject, n: Int, what: String, weight: ShapeN, stride: List[Int],
                  dilation: List[Int]) raises -> List[Int]:
    """padding as n words; the words 'valid' (no padding) and 'same' (output the input's size: stride 1, and
    dilation (kernel_size - 1) even on every axis, since the convolution pads both ends alike) as PyTorch."""
    if py_type(x) is static_builtin_type("builtins", "str"):
        var word = String(py=x)
        if word == "valid":
            return List[Int](length=n, fill=0)
        if word != "same":
            raise Error("ValueError: " + what + ": padding must be an integer, a tuple of integers, 'valid' or 'same'")
        if weight.ndim != n + 2:
            raise Error("ValueError: " + what + ": the weight must be a rank-" + String(n + 2) + " tensor")
        var pads = List[Int](capacity=n)
        for k in range(n):  # small-loop(n: at most three spatial axes)
            if stride[k] != 1:
                raise Error("ValueError: " + what + ": padding='same' needs stride 1 on every axis")
            var total = dilation[k] * (weight.d[weight.ndim - n + k] - 1)
            if total % 2 != 0:
                raise Error("ValueError: " + what + ": padding='same' needs dilation * (kernel_size - 1) even on"
                            + " every axis (it pads both ends alike); pad the input with Session.pad first")
            pads.append(total // 2)
        return pads^
    return _conv_axes(x, n, "padding", what, 0)


def _conv_words(args: PythonObject, n: Int, what: String, weight: ShapeN) raises -> List[Int]:
    """args (x, weight, bias, stride, padding, dilation, groups) -> [stride * n, padding * n, dilation * n,
    groups]."""
    var stride = _conv_axes(args[3], n, "stride", what, 1)
    var dilation = _conv_axes(args[5], n, "dilation", what, 1)
    var padding = _conv_padding(args[4], n, what, weight, stride, dilation)
    var words = List[Int](capacity=3 * n + 1)
    words.extend(stride^)
    words.extend(padding^)
    words.extend(dilation^)
    words.append(_int(args[6], "groups", 1))
    return words^


def _conv_transpose_words(args: PythonObject, n: Int, what: String) raises -> List[Int]:
    """args (x, weight, bias, stride, padding, output_padding, groups, dilation) -> [stride * n, padding * n,
    output_padding * n, dilation * n, groups]."""
    var words = List[Int](capacity=4 * n + 1)
    words.extend(_conv_axes(args[3], n, "stride", what, 1))
    words.extend(_conv_axes(args[4], n, "padding", what, 0))
    words.extend(_conv_axes(args[5], n, "output_padding", what, 0))
    words.extend(_conv_axes(args[7], n, "dilation", what, 1))
    words.append(_int(args[6], "groups", 1))
    return words^
# session-ops-conv end


def _tuple_ints(xs: List[Int]) raises -> PythonObject:
    var out = Python.list()
    for k in range(len(xs)):  # driver-loop: over returned metadata
        _ = py_call(out.append, xs[k])
    return py_call(native_loaded_module("builtins").tuple, out)



# TOMBSTONE: MOJOLEARN_SESSION_CALL_DESCRIPTOR (unmeasured B arm: every Session call through the descriptor; EXP:2395 RESTORED the direct typed call as default) deleted 2026-11-15 by lane/expdel2-08-base; code recoverable at 8fe6eaaa01.
# Restore: git apply experiments/removed/MOJOLEARN_SESSION_CALL_DESCRIPTOR.patch; record in docs/TOMBSTONES.md.
# RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature.
# TOMBSTONE: MOJOLEARN_SESSION_CALL_DESCRIPTOR (B arm loses: every same-image Session call through the descriptor, zero-filled read-back arrays; A/B abn9 NVIDIA L40S, ops-session-step 2.63 -> 2.93 ms 1.11, program-run 1.00 arm/base) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
# Restore: git apply experiments/removed/MOJOLEARN_SESSION_CALL_DESCRIPTOR.fx-verdicts7.patch; record in docs/TOMBSTONES.md.


# session-ops-resize begin: UNPACK of interpolate's options and pad's mode (autograd/session_ops_resize.mojo)
def _rsz_is_str(x: PythonObject) raises -> Bool:
    return py_type(x) is py_type(PythonObject(""))


def _pad_mode(mode: PythonObject, value: PythonObject) raises -> Int:
    """0 for 'constant' (Session.pad's code 73), else the mode word of OPS_PAD_MODE."""
    if not _rsz_is_str(mode):
        raise Error("TypeError: pad: mode must be a string")
    var name = String(py=mode)
    if name == "constant":
        return 0
    var word = 0
    if name == "reflect":
        word = RSZ_PAD_REFLECT
    elif name == "replicate":
        word = RSZ_PAD_REPLICATE
    elif name == "circular":
        raise Error("ValueError: pad: mode 'circular' is not available; use 'constant', 'reflect' or 'replicate'")
    else:
        raise Error("ValueError: pad: unknown mode '" + name + "'; use 'constant', 'reflect' or 'replicate'")
    if not program_numeric_scalar(value) or Float64(py=value) != 0:
        raise Error("ValueError: pad: mode '" + name + "' takes no value")
    return word


def _interpolate_kind(x: PythonObject) raises -> Int:
    """-1 for one number (every spatial axis), else the sequence's length (one or two)."""
    if _is_int(x) or program_numeric_scalar(x):
        return -1
    var n = len(x)
    if n < 1 or n > 2:
        raise Error("ValueError: interpolate: size and scale_factor take one or two values (inputs (N, C, L) or "
                    + "(N, C, H, W); 5-D inputs have no kernel)")
    return n


def _interpolate_words(args: PythonObject) raises -> List[Int]:
    var size = args[1]
    var scale = args[2]
    if _nil(size) == _nil(scale):
        raise Error("ValueError: interpolate: give exactly one of size or scale_factor")
    if not _rsz_is_str(args[3]):
        raise Error("TypeError: interpolate: mode must be a string")
    var name = String(py=args[3])
    var mode = -1
    if name == "nearest":
        mode = RSZ_NEAREST
    elif name == "linear":
        mode = RSZ_LINEAR
    elif name == "bilinear":
        mode = RSZ_BILINEAR
    elif name == "trilinear" or name == "bicubic" or name == "area" or name == "nearest-exact":
        raise Error("ValueError: interpolate: mode '" + name + "' is not available; use 'nearest', 'linear' "
                    + "(N, C, L) or 'bilinear' (N, C, H, W)")
    else:
        raise Error("ValueError: interpolate: unknown mode '" + name + "'")
    var align = 0
    if not _nil(args[4]):
        if mode == RSZ_NEAREST:
            raise Error("ValueError: interpolate: align_corners can only be set with mode 'linear' or 'bilinear'")
        align = Int(Bool(py=args[4]))
    var recompute = 0 if _nil(args[5]) else Int(Bool(py=args[5]))
    if Bool(py=args[6]):
        raise Error("ValueError: interpolate: antialias=True is not available")
    var size_kind = 0
    var s0 = 0
    var s1 = 0
    if not _nil(size):
        if recompute == 1:
            raise Error("ValueError: interpolate: recompute_scale_factor needs scale_factor, not size")
        size_kind = -1 if _is_int(size) else _interpolate_kind(size)
        if size_kind == -1:
            s0 = _int(size, "size", 1)
            s1 = s0
        else:
            s0 = _int(size[0], "size", 1)
            s1 = _int(size[1], "size", 1) if size_kind == 2 else s0
    var scale_kind = 0 if _nil(scale) else _interpolate_kind(scale)
    var words: List[Int] = [mode, align, recompute, size_kind, s0, s1, scale_kind]
    return words^


def _interpolate_scales(scale: PythonObject) raises -> List[Float32]:
    var fs: List[Float32] = [Float32(0), Float32(0)]
    if _nil(scale):
        return fs^
    if program_numeric_scalar(scale):
        fs[0] = _float(scale, "scale_factor")
        fs[1] = fs[0]
    else:
        fs[0] = _float(scale[0], "scale_factor")
        fs[1] = _float(scale[1], "scale_factor") if len(scale) == 2 else fs[0]
    if not (fs[0] > Float32(0)) or not (fs[1] > Float32(0)):
        raise Error("ValueError: interpolate: scale_factor must be positive")
    return fs^
# session-ops-resize end


# nn-blocks-cbw begin: UNPACK of Session.custom_op: a Program's description,
# read once from the inference session that captured it (this connection).
def _cbw_program[E: Exec & Movable & Deinitable, KIND: Int](program: PythonObject, which: String) raises -> OpsProgram:
    var nk = autograd_keys()
    var fields = program_owner_fields(program)
    var pid = py_item(fields, nk[].k__id)
    if _nil(pid):
        raise Error("ValueError: custom_op: the " + which + " program was freed")
    var owner = ops_session_fields(py_item(fields, nk[].k__s))
    var owner_id = py_item(owner, nk[].k__id)
    if _nil(owner_id):
        raise Error("ValueError: custom_op: the session that captured the " + which + " program is closed")
    var o = ops_session[E, KIND](_integer(owner_id, "session", 1))
    return o[].program(_integer(pid, which + " program", 1))
# nn-blocks-cbw end


# p090n-gradcheck begin: UNPACK and PACK of mojolearn.ops.gradcheck. The check itself (the custom operation's
# recorded backward, the seeded upstream gradient and directions, the forward replays, the comparisons and the
# message) is autograd/nn_gradcheck.mojo gradcheck_session; nothing here computes on tensor data.
def _gradcheck_float(x: PythonObject, name: String) raises -> Float64:
    # A real number for `name`, read once (UNPACK); refused by name otherwise.
    if not program_numeric_scalar(x):
        raise Error("TypeError: gradcheck: " + name + " must be a native real scalar without conversion hooks")
    try:
        return Float64(py=x)
    except error:
        raise Error("TypeError: gradcheck: " + name + " must be a real number")


def _gradcheck_py[E: Exec & Movable & Deinitable, KIND: Int](
    mut s: OpsSession[E], args: PythonObject,
) raises -> PythonObject:
    # args (forward, backward, inputs, saved, outputs, expected, eps, atol, rtol, seed): the session `s` is the
    # recording one the wrapper opened (its numeric mode and device); the inputs are uploaded into it here, the float
    # ones with requires_grad (one upload per input, as Session.tensor / Session.ids)
    if len(args) != 10:
        raise Error("TypeError: gradcheck takes (forward, backward, inputs, saved, outputs, expected, eps, atol, rtol,"
                    + " seed)")
    var forward = _cbw_program[E, KIND](args[0], "forward")
    var backward = _cbw_program[E, KIND](args[1], "backward")
    var saved = List[Int]()
    if not _nil(args[3]):
        saved = _ints(args[3], "saved", 0)
    var n_out = len(forward.outs) if _nil(args[4]) else _int(args[4], "outputs", 1)
    var has_expected = not _nil(args[5])
    var expected = OpsProgram()
    if has_expected:
        expected = _cbw_program[E, KIND](args[5], "expected")
    var eps = _gradcheck_float(args[6], "eps")
    var atol = _gradcheck_float(args[7], "atol")
    var rtol = _gradcheck_float(args[8], "rtol")
    var seed = uint64_input(args[9], "seed")
    var arrays = args[2]
    var count = len(arrays)
    if count != forward.n_in:
        raise Error("ValueError: gradcheck: the forward program takes " + String(forward.n_in) + " inputs, got "
                    + String(count))
    # each array of its input's kind and captured rank (Program.run's dynamic admission)
    var items = program_inputs(forward, arrays, True)
    var handles = List[Int](capacity=count)
    for k in range(count):  # driver-loop: over the forward program's inputs (one upload each)
        if forward.in_kinds[k] == PROGRAM_IN_IDS:
            handles.append(s.upload_ids(items[k].src, items[k].shape))
        else:
            handles.append(s.upload_nd(items[k].src, items[k].shape, True))
    _ = items^  # keep a sequence input's converted values alive across the uploads
    _ = arrays  # retain the caller's array exporters through the uploads
    var result = gradcheck_session(s, forward^, backward^, saved, n_out, expected^, has_expected, handles, eps,
                                   atol, rtol, seed)
    return _gradcheck_pack(result)


def _gradcheck_pack(result: GradcheckResult) raises -> PythonObject:
    # PACK: (passed, message, mismatches, entries). One dict per float input, in input order: input, shape and, for
    # the finite difference, analytical, numerical, difference, tolerance; for an expected rule, difference (the
    # largest |rule - expected|), tolerance (atol), expected_max and worst (the flat position of the largest
    # excess); `mismatches` holds the same dicts of the inputs that disagree.
    var b = native_loaded_module("builtins")
    var entries = Python.list()
    var mismatches = Python.list()
    for k in range(len(result.entries)):  # driver-loop: over the checked inputs (PACK)
        var d = b.dict()
        py_setitem(d, PythonObject("input"), PythonObject(result.entries[k].input_index))
        var dims = List[Int]()
        for j in range(result.entries[k].shape.ndim):  # small-loop(ndim: tensor rank, at most 8): shape metadata
            dims.append(result.entries[k].shape.d[j])
        py_setitem(d, PythonObject("shape"), _tuple_ints(dims))
        if result.against_expected:
            py_setitem(d, PythonObject("expected_max"), PythonObject(Float64(result.entries[k].expected_max)))
            py_setitem(d, PythonObject("worst"), PythonObject(result.entries[k].worst))
        else:
            py_setitem(d, PythonObject("analytical"), PythonObject(Float64(result.entries[k].analytical)))
            py_setitem(d, PythonObject("numerical"), PythonObject(Float64(result.entries[k].numerical)))
        py_setitem(d, PythonObject("difference"), PythonObject(result.entries[k].difference))
        py_setitem(d, PythonObject("tolerance"), PythonObject(result.entries[k].tolerance))
        py_setitem(d, PythonObject("agrees"), PythonObject(result.entries[k].agrees))
        _ = py_call(entries.append, d)
        if not result.entries[k].agrees:
            _ = py_call(mismatches.append, d)
    return Python.tuple(PythonObject(result.passed), PythonObject(result.message), mismatches, entries)
# p090n-gradcheck end


# activation-ckpt begin: UNPACK of a Program argument (Session.scan's cell, Session.checkpoint's segment): the
# session that owns it (this one, or another of this image admitted against the registry) and its program id.
def _program_owner[KIND: Int](
    nk: UnsafePointer[AutogradKeys, MutUntrackedOrigin], session: PythonObject, program: PythonObject, sid: Int,
    what: String, which: String,
) raises -> Tuple[Int, Int]:
    # `nk`: the caller's held keys (fetched once per operation)
    var fields = program_owner_fields(program)
    var owner = py_item(fields, nk[].k__s)
    var owner_sid = sid
    if owner is not session:
        var owner_fields = ops_session_fields(owner)
        var owner_handle = py_item(owner_fields, nk[].k__id)
        if _nil(owner_handle):
            raise Error("ValueError: " + what + ": the " + which + "'s Session is closed")
        var scope: List[Int] = [ops_session_registry_token(), KIND]
        var admitted = neural_descriptor_resource_handle(py_item(owner_fields, nk[].k__lifetime), scope)
        if admitted == 0 or admitted != _int(owner_handle, which + " session", 1):
            raise Error("ValueError: " + what + ": the " + which + " was captured in a Session on another device;"
                        + " capture it on this Session's device")
        owner_sid = admitted
    if _nil(py_item(fields, nk[].k__id)):
        raise Error("ValueError: " + what + ": the " + which + " Program was freed")
    return (owner_sid, _int(py_item(fields, nk[].k__id), which, 1))
# activation-ckpt end


def _program_initialize(mut out: PythonObject, session: PythonObject, info: PythonObject) raises:
    # Retained native initializer entry shared by ImportedProgram construction.
    program_initialize_owner(out, session, info)


def ops_session_call_py[E: Exec & Movable & Deinitable, KIND: Int](
    session: PythonObject, operation: PythonObject, args: PythonObject,
) raises -> PythonObject:
    return ops_session_call_fields_py[E, KIND](session, operation, args, ops_session_fields(session))


def ops_session_call_fields_py[E: Exec & Movable & Deinitable, KIND: Int](
    session: PythonObject, operation: PythonObject, args: PythonObject, fields: PythonObject,
) raises -> PythonObject:
    # The descriptor route's entry (`session_public_native_v1`) and the
    # retained `ops_session_call_py`: admit the public handle against the
    # native registry owner, then run the operation.
    var resource_scope: List[Int] = [ops_session_registry_token(), KIND]
    # Held keys: `_id` was read by name four times here (a Python str built,
    # hashed and freed each time) on every operation of a session owned by
    # another image (the CPU image of `device="cpu"` on a GPU installation).
    var nk = autograd_keys()
    var handle = py_item(fields, nk[].k__id)
    if not _nil(handle):
        var types = program_builtin_types()
        if py_type(handle) is not types[].int_type:
            raise Error("TypeError: Session handle must be a native integer")
        var admitted_id = neural_descriptor_resource_handle(py_item(fields, nk[].k__lifetime), resource_scope)
        if admitted_id == 0 or admitted_id != Int(py=handle):
            raise Error("TypeError: Session handle differs from its native registry owner")
    return ops_session_call_admitted_py[E, KIND](session, operation, args, fields)


# Lane fix-executor-session-rows (2026-11-13): the operation body, for a
# caller that has already admitted `fields["_id"]` against this image's
# registry owner. The same-image public door
# (`autograd_session_public_request_pyapi_pack.mojo`) admits it from the
# resource it already holds, so a Session call no longer reads `_lifetime`,
# builds the scope list and walks the resource words a second time per op
# (about 30 calls per ops-session-step round). A call from another image
# enters through `ops_session_call_fields_py` above, as before.
def ops_session_call_admitted_py[E: Exec & Movable & Deinitable, KIND: Int](
    session: PythonObject, operation: PythonObject, args: PythonObject, fields: PythonObject,
) raises -> PythonObject:
    # The code of the caller's own operation str (bindings/py_keys.mojo): one
    # dictionary read. The former door copied the name into a String and
    # hashed the copy on every Session operation. An unknown name is 0, as
    # before, and is refused at the end of the chain in the same words.
    var op = py_op_code(_session_op_names(), operation)
    if op < 0:
        op = 0
    # Held keys: every operation read `_id` by name twice (two Python strs
    # built, hashed and freed); it is read once, with the held key.
    var nk = autograd_keys()
    if op == _SOP_PROGRAM_PUBLIC:
        return ops_program_public_execute_py[E, KIND](session, fields, args)
    if op == _SOP_PROGRAM_INIT:
        var out = args[0]
        program_initialize_owner(out, session, args[1])
        return PythonObject(None)
    if op == _SOP_ENTER:
        return session
    if op == _SOP_FREE_PROGRAM:
        var open_id = py_item(fields, nk[].k__id)
        if not _nil(open_id) and not _nil(args[0]._id):
            var owner = ops_session[E, KIND](Int(py=open_id))
            owner[].program_free(Int(py=args[0]._id))
        var program = args[0]
        py_setattr(program, "_id", PythonObject(None))
        return PythonObject(None)
    if op == _SOP_CLOSE or op == _SOP_EXIT:
        if not _nil(py_item(fields, nk[].k__id)):
            var resource_scope: List[Int] = [ops_session_registry_token(), KIND]
            neural_descriptor_resource_close(py_item(fields, nk[].k__lifetime), resource_scope)
            py_setitem(fields, nk[].k__id, PythonObject(None))
        return PythonObject(False) if op == _SOP_EXIT else PythonObject(None)
    if op == _SOP_PROFILE_RESET:
        _ = ops_profile_reset_py()
        return PythonObject(None)
    if op == _SOP_PROFILE_REPORT:
        return ops_profile_report_py()
    var sid = py_item(fields, nk[].k__id)
    if _nil(sid):
        raise Error("ValueError: this session is closed")
    if op == _SOP_LOAD_PARTITIONED or op == _SOP_LOAD_DISTRIBUTED:
        return ops_owned_program_create_request_py(fields, 0, String(operation), args)
    if op == _SOP_PROGRAM_RUN:
        if len(args) != 4:
            raise Error("TypeError: Session.run requires a Program, arrays and two flags")
        var program = program_owner_fields(args[0])
        if py_item(program, nk[].k__s) is not session:
            raise Error("ValueError: Program belongs to another Session")
        if not program_numeric_scalar(args[2]) or not program_numeric_scalar(args[3]):
            raise Error("TypeError: Program flags require native boolean or numeric scalars")
        var pid = _integer(py_item(program, nk[].k__id), "program", 1)
        return ops_program_execute_py[E, KIND](sid, PythonObject(pid), sid, args[1], args[2], args[3], PythonObject(False))
    var s = ops_session[E, KIND](Int(py=sid))
    if op == _SOP_FIT or op == _SOP_FIT_IF:
        var program = args[0]
        if program._s is not session:
            raise Error("ValueError: training components must belong to the same session")
        var condition = 0
        var otherwise = 0
        if op == _SOP_FIT_IF:
            if args[1]._s is not session or args[2]._s is not session:
                raise Error("ValueError: training components must belong to the same session")
            condition = _int(args[1]._id, "condition", 1)
            otherwise = _int(args[2]._id, "otherwise", 1)
        var options = args[5]
        var stop = fit_stop_options(options)
        var result = ops_program_fit_native_py[E, KIND](
            sid, program._id, args[3], args[4], options[0], options[1], options[2], options[3],
            options[4], options[5], options[6], options[7], condition, otherwise, stop[0], stop[1])
        py_setattr(program, "loss_curve_", result[0])
        py_setattr(program, "n_iter_", result[1])
        if op == _SOP_FIT_IF:
            py_setattr(program, "branch_counts_", result[2])
        return program
    if op == _SOP_GRADIENT_REPORT:
        return gradient_report_py[E, KIND](Int(py=sid), _ints(args[0], "handle", 1), Bool(py=args[1]))
    if op == _SOP_EXECUTION_PROFILE_BEGIN:
        s[].ex.execution_profile_begin()
        return PythonObject(None)
    if op == _SOP_EXECUTION_PROFILE_END:
        return execution_profile_object(s[].ex.execution_profile_end())
    if op == _SOP_SAVE_CONTROL:
        var opt = 0 if _nil(args[5]) else _int(args[5], "optimizer", 1)
        return control_save_py[E, KIND](sid, args[0], args[2], args[3], args[4], args[1], opt, uint64_input(args[6], "seed"))
    if op == _SOP_LOAD_CONTROL:
        var bundle = control_load_py[E, KIND](sid, args[0])
        py_setitem(bundle, nk[].k_body, program_new_owner(session, py_item(bundle, nk[].k_body)))
        py_setitem(bundle, nk[].k_condition, program_new_owner(session, py_item(bundle, nk[].k_condition)))
        var else_program = py_item(bundle, nk[].k_otherwise)
        if else_program is not PythonObject(None):
            py_setitem(bundle, nk[].k_otherwise, program_new_owner(session, else_program))
        return bundle
    if op == _SOP_LOAD_TRAINING:
        # lane batch-source: args (path, source or None) -> {"program", "optimizer", "parameters"}; with a source,
        # its position becomes the checkpoint's consumed one (same data and plan settings checked)
        # fable-review-2: the source handle is admitted and its words are read BEFORE the load, and the load
        # compares them with the saved ones before it changes the session; nothing is left to undo here
        var expect = batch_source_training_part(args[1])
        var loaded = program_training_load[E, KIND](Int(py=sid), String(py=native_path(args[0])), expect)
        if expect.present:
            # the handle's opened source is dropped: the next fit rebuilds it once at the loaded position
            batch_source_reposition(args[1], loaded.source.epoch, loaded.source.consumed)
        var bundle = native_loaded_module("builtins").dict()
        py_setitem(bundle, PythonObject("program"),
                   program_new_owner(session, program_info(loaded.program, s[].program(loaded.program))))
        py_setitem(bundle, PythonObject("optimizer"), PythonObject(loaded.optimizer))
        var handles = Python.list()
        for k in range(len(loaded.params)):  # small-loop(params: the program's parameter handles)
            _ = py_call(handles.append, PythonObject(loaded.params[k]))
        py_setitem(bundle, PythonObject("parameters"), handles)
        return bundle
    if op == _SOP_SAVE_PROGRAM:
        return ops_program_save_native_py[E, KIND](args[0], args[1])
    if op == _SOP_LOAD_WEIGHTS:
        return ops_weights_native_py[E, KIND](sid, args[0], args[1], args[2])
    if op == _SOP_TENSOR or op == _SOP_IDS or op == _SOP_STATE:
        # _SOP_STATE: args (x, ids); the upload, then declared state
        var as_ids = op == _SOP_IDS or (op == _SOP_STATE and Bool(py=args[1]))
        var input = program_input(args[0], as_ids)
        var handle: Int
        if as_ids:
            handle = s[].upload_ids(input.src, input.shape)
        elif op == _SOP_STATE:
            handle = s[].upload_nd(input.src, input.shape, False)
        else:
            handle = s[].upload_nd(input.src, input.shape, Bool(py=args[1]))
        if op == _SOP_STATE:
            s[].declare_state(handle)
        _ = input^  # keep all scalar-list storage alive across the upload
        _ = args  # retain original external array exporters through upload
        return PythonObject(handle)
    if op == _SOP_SHAPE:
        var sh = s[].shape_nd(_int(args[0], "handle", 1))
        var dims = List[Int]()
        for k in range(sh.ndim):  # small-loop(sh.ndim: tensor rank): shape metadata
            dims.append(sh.d[k])
        return _tuple_ints(dims)
    if op == _SOP_NUMPY or op == _SOP_GRAD:
        var handle = _int(args[0], "handle", 1)
        # TOMBSTONE: MOJOLEARN_SESSION_CALL_DESCRIPTOR (unmeasured B arm: every Session call through the descriptor; EXP:2395 RESTORED the direct typed call as default) deleted 2026-11-15 by lane/expdel2-08-base; code recoverable at 8fe6eaaa01.
        # Restore: git apply experiments/removed/MOJOLEARN_SESSION_CALL_DESCRIPTOR.patch; record in docs/TOMBSTONES.md.
        # RESTORED 2026-11-15 by lane/expdel2-restore-owed: owed B arm (owed-pre0867.json), under four weeks old; the deletion was premature.
        # TOMBSTONE: MOJOLEARN_SESSION_CALL_DESCRIPTOR (B arm loses: every same-image Session call through the descriptor, zero-filled read-back arrays; A/B abn9 NVIDIA L40S, ops-session-step 2.63 -> 2.93 ms 1.11, program-run 1.00 arm/base) deleted 2026-11-21 by lane/fx-verdicts7; code recoverable at 519388d23a.
        # Restore: git apply experiments/removed/MOJOLEARN_SESSION_CALL_DESCRIPTOR.fx-verdicts7.patch; record in docs/TOMBSTONES.md.
        # Lane fix-executor-session-rows (2026-11-13): the download writes
        # every element (rows x cols floats of this tensor), so the result
        # is made over UNINITIALIZED storage with its address in hand, as
        # 0.8.55's `np.empty` + `ops_download` and as Program.run's fixed
        # route (no zero fill of a bytearray, no `__array_interface__` dict
        # per read-back; ops-session-step reads eight arrays per round).
        var made = output_array_unfilled(s[].shape_nd(handle))
        var array = made[0]
        var dst = FP(unsafe_from_address=made[1])
        if op == _SOP_NUMPY:
            s[].download(handle, dst)
        else:
            s[].gradient_into(handle, dst)
        return array
    if op == _SOP_SCALAR:
        return PythonObject(Float64(s[].scalar(_int(args[0], "handle", 1))))
    if op == _SOP_CAPTURE:
        var pid = s[].capture(_ints(args[0], "input", 1), _ints(args[1], "output", 1))
        return program_new_owner(session, program_info(pid, s[].program(pid)))
    if op == _SOP_LOAD_PROGRAM:
        if s[].tape.is_recording():
            raise Error("ValueError: programs run in an inference session (Session(record=False))")
        return program_new_owner(session, ops_load_program_py[E, KIND](sid, native_path(args[0])))
    if op == _SOP_SAVE_STATE:
        var params = _ints(args[1], "handle", 1)
        if len(params) == 0:
            raise Error("ValueError: params must hold at least one tensor handle")
        var opt = 0 if _nil(args[2]) else _int(args[2], "optimizer", 1)
        if opt != 0:
            _ = s[]._opt_index(opt)
        var seed = _seed_words(args[3])
        var counters = Python.list()
        _ = py_call(counters.append, seed[0])
        _ = py_call(counters.append, seed[1])
        _ = py_call(counters.append, _int(args[4], "epoch", 0))
        _ = py_call(counters.append, _int(args[5], "step", 0))
        _ = ops_save_state_py[E, KIND](sid, native_path(args[0]), _tuple_ints(params), PythonObject(opt), counters)
        return PythonObject(None)
    if op == _SOP_LOAD_STATE:
        var opt = 0 if _nil(args[1]) else _int(args[1], "optimizer", 1)
        if opt != 0:
            _ = s[]._opt_index(opt)
        var grad = Bool(py=args[2]) and s[].recording()
        var res = ops_load_state_py[E, KIND](sid, native_path(args[0]), PythonObject(Int(grad)), PythonObject(opt))
        var result = native_loaded_module("builtins").dict()
        py_setitem(result, "params", res[0])
        py_setitem(result, "seed", res[3].__lshift__(32).__or__(res[2]))
        py_setitem(result, "epoch", res[4])
        py_setitem(result, "step", res[5])
        return result
    if op == _SOP_RESET:
        s[].reset()
        return PythonObject(None)
    if op == _SOP_FREE:
        s[].free(_int(args[0], "handle", 1))
        return PythonObject(None)
    if op == _SOP_BACKWARD:
        if Bool(py=args[2]):
            if Bool(py=args[1]):
                raise Error("ValueError: accumulate=True cannot be combined with create_graph=True")
            s[].backward_graph(_int(args[0], "loss", 1))
        else:
            s[].backward(_int(args[0], "loss", 1), Bool(py=args[1]))
        return PythonObject(None)
    if op == _SOP_GRAD_TENSOR:
        return PythonObject(s[].grad_handle(_int(args[0], "handle", 1)))
    if op == _SOP_VJP or op == _SOP_HVP or op == _SOP_JVP:
        var inputs = _ints(args[1], "input", 1)
        var out = List[Int]()
        if op == _SOP_VJP:
            out = s[].vjp(_int(args[0], "output", 1), inputs, _int(args[2], "v", 1), Bool(py=args[3]))
        else:
            var directions = _ints(args[2], "direction", 1)
            if len(directions) != len(inputs):
                raise Error("ValueError: one direction is required per input")
            if op == _SOP_JVP:
                return PythonObject(s[].jvp(_int(args[0], "output", 1), inputs, directions))
            out = s[].hvp(_int(args[0], "loss", 1), inputs, directions)
        var result = Python.list()
        for k in range(len(out)):  # driver-loop: over derivative result handles
            _ = py_call(result.append, out[k])
        return result
    if op == _SOP_ZERO_GRAD:
        s[].zero_grad()
        return PythonObject(None)
    if op == _SOP_OPTIMIZER:
        # UNPACK in providers/python/nn_pg_pyapi_door.mojo (nn-blocks-pg: shared with
        # param_group_optimizer; the same words)
        var unpacked = ops_optimizer_unpack(args)
        return PythonObject(s[].optimizer_with(unpacked[0], unpacked[1]))
    if op == _SOP_STEP or op == _SOP_SCHEDULER_STEP or op == _SOP_LEARNING_RATE or op == _SOP_OPTIMIZER_STATE or op == _SOP_LOAD_OPTIMIZER_STATE:
        var opt = _int(args[0], "optimizer", 1)
        var oi = s[]._opt_index(opt)
        if op == _SOP_STEP:
            s[].step(opt, _ints(args[1], "parameter", 1))
            return PythonObject(None)
        if op == _SOP_SCHEDULER_STEP:
            s[].scheduler_step(opt)
            return PythonObject(None)
        if op == _SOP_LEARNING_RATE:
            return PythonObject(Float64(s[].learning_rate(opt)))
        if op == _SOP_OPTIMIZER_STATE:
            var snapshot = s[].optimizer_state_value(opt, _int(args[1], "param", 1))
            # PACK the native snapshot directly into the documented mapping
            # (providers/python/nn_pg_pyapi_door.mojo, shared with optimizer_state_dict).
            return ops_optimizer_state_pack(snapshot)
        # UNPACK in providers/python/nn_pg_pyapi_door.mojo (shared with load_optimizer_state_dict)
        var request = ops_optimizer_state_unpack(args[2], s[].opts[oi].cfg.kind)
        s[].load_optimizer_state(opt, _int(args[1], "param", 1), request)
        return PythonObject(None)
    if op == _SOP_MAMBA_BLOCK or op == _SOP_ATTENTION_BLOCK:
        # Lane fx-ops-session-blocks (2026-11-18). UNPACK: mamba_block args
        # (weights, version, batch_size, dt_limit, requires_grad);
        # attention_block args (weights, batch_size, n_heads, n_kv_heads,
        # max_positions, window, requires_grad). `weights` is an exact tuple
        # or list of arrays, one per weight piece in the block's order; each
        # array is admitted and described as `tensor()` admits its input.
        var types = program_builtin_types()
        var weights_kind = py_type(args[0])
        if weights_kind is not types[].tuple_type and weights_kind is not types[].list_type:
            raise Error("TypeError: block weights require a native tuple or list of arrays")
        var pieces = len(args[0])
        var inputs = List[ProgramInput]()
        var srcs = List[CastIn]()
        for k in range(pieces):  # driver-loop: over the block's weight arrays (model structure), owners retained through the upload
            var item = program_input(args[0][k], False)
            srcs.append(item.src)
            inputs.append(item^)
        if pieces < 1:
            raise Error("ValueError: block weights must hold the block's weight arrays")
        var block_code = OPS_ATTN_STEP
        var block_ints = List[Int]()
        var dt_lo = Float32(0)
        var dt_hi = Float32(0)
        var trainable = False
        if op == _SOP_MAMBA_BLOCK:
            block_code = session_mamba_code(_int(args[1], "version", 1))
            block_ints = [_int(args[2], "batch_size", 1), srcs[0].count()]
            dt_lo = _float(args[3][0], "dt_limit")
            dt_hi = _float(args[3][1], "dt_limit")
            trainable = Bool(py=args[4])
        else:
            if pieces < SESSION_ATTENTION_MIN_PIECES:
                raise Error("ValueError: attention_block takes at least " + String(SESSION_ATTENTION_MIN_PIECES)
                            + " weight arrays, got " + String(pieces))
            var heads = _int(args[2], "n_heads", 1)
            block_ints = session_attention_ints(
                _int(args[1], "batch_size", 1), srcs[0].count(), heads,
                heads if _nil(args[3]) else _int(args[3], "n_kv_heads", 1),
                srcs[SESSION_ATTENTION_GATE].count(), _int(args[4], "max_positions", 1), _int(args[5], "window", 0))
            trainable = Bool(py=args[6])
            # The transformer estimator's options, args[7..18]: rope_theta,
            # rope_scaling (None or a dict with 'type' or 'rope_type',
            # 'factor' and, for llama3, 'low_freq_factor', 'high_freq_factor',
            # 'original_max_position_embeddings'), rope_dim, qkv_bias, o_bias,
            # norm, norm_eps, norm_bias, mlp, mlp_bias, qk_norm, attn_softcap.
            var scaling_kind = String("")
            var scaling_factor = Float32(1)
            var scaling_low = Float32(1)
            var scaling_high = Float32(4)
            var scaling_original = 8192
            if not _nil(args[8]):
                var scaling = args[8]
                if py_type(scaling) is not types[].dict_type:
                    raise Error("TypeError: rope_scaling must be None or a dict")
                scaling_kind = String(py_item(scaling, nk[].k_type)) if py_contains(scaling, nk[].k_type) else String(py_item(scaling, nk[].k_rope_type))
                scaling_factor = _float(py_item(scaling, nk[].k_factor), "rope_scaling factor")
                if scaling_kind == "llama3":
                    scaling_low = _float(py_item(scaling, nk[].k_low_freq_factor), "low_freq_factor")
                    scaling_high = _float(py_item(scaling, nk[].k_high_freq_factor), "high_freq_factor")
                    scaling_original = _int(py_item(scaling, nk[].k_original_max_position_embeddings),
                                            "original_max_position_embeddings", 1)
            var option_words = session_attention_option_words(
                block_ints[4], block_ints[6], String(args[12]), String(args[15]), _float(args[7], "rope_theta"),
                scaling_kind, scaling_factor, scaling_low, scaling_high, scaling_original,
                0 if _nil(args[9]) else _int(args[9], "rope_dim", 1), Bool(py=args[10]), Bool(py=args[11]),
                _float(args[13], "norm_eps"), Bool(py=args[14]), Bool(py=args[16]), Bool(py=args[17]),
                Float32(0) if _nil(args[18]) else _float(args[18], "attn_softcap"))
            _append(block_ints, option_words)
        var made = session_block_create[E, KIND](Int(py=sid), block_code, block_ints, srcs, trainable)
        _ = len(inputs)  # keep every scalar-list owner alive across the uploads
        _ = args  # retain the original array exporters through the uploads
        # PACK: the block as a plain dict of handles and its step arguments.
        var config = List[Int](capacity=len(block_ints) + 1)
        config.append(block_code)
        _append(config, block_ints)
        var block = Python.dict()
        py_setitem(block, "weights", made[0])
        py_setitem(block, "state", made[1])
        if made[2] != 0:
            py_setitem(block, "words", made[2])
        else:
            py_setitem(block, "words", PythonObject(None))
        py_setitem(block, "config", _tuple_ints(config))
        py_setitem(block, "dt_lo", Float64(dt_lo))
        py_setitem(block, "dt_hi", Float64(dt_hi))
        return block
    # nn-blocks-scan begin
    if op == _SOP_SCAN:
        # UNPACK: args (cell, xs, init_state, params, reverse, lengths, counter, checkpoint_every). The cell is a
        # Program (or a loaded
        # one) of this session or of another session of this image; its description is read natively
        # (autograd/nn_scan_frontend.mojo). init_state is one handle or a sequence of handles; params None or a
        # sequence of handles; lengths None or a handle.
        var owner = _program_owner[KIND](nk, session, args[0], Int(py=sid), "scan", "cell")
        var cell_sid = owner[0]
        var pid = owner[1]
        var one_state = _is_int(args[2])
        var states = _ints(args[2], "init_state", 1)
        var given = not _nil(args[3])
        var params = List[Int]()
        if given:
            params = _ints(args[3], "params", 1)
        var lengths = 0 if _nil(args[5]) else _int(args[5], "lengths", 1)
        if not program_numeric_scalar(args[4]):
            raise Error("TypeError: reverse must be a bool")
        # activation-ckpt: checkpoint_every None (every step kept) or k >= 1
        var every = 0 if _nil(args[7]) else _int(args[7], "checkpoint_every")
        if not _nil(args[7]) and every < 1:  # 0 is RUN's "every step kept" word: a caller's 0 is refused here
            raise Error("ValueError: scan: checkpoint_every must be a positive number of steps, or None")
        var got = session_scan[E, KIND](Int(py=sid), cell_sid, pid, _int(args[1], "xs", 1), states, lengths,
                                        params, given, Bool(py=args[4]), _int(args[6], "counter", 0), every)
        # PACK: (ys, final_state); final_state one handle when init_state was one handle, else a tuple
        var finals = List[Int](capacity=len(got) - 1)
        for k in range(1, len(got)):  # driver-loop: over the final state handles
            finals.append(got[k])
        var pair = Python.list()
        _ = py_call(pair.append, PythonObject(got[0]))
        if one_state:
            _ = py_call(pair.append, PythonObject(got[1]))
        else:
            _ = py_call(pair.append, _tuple_ints(finals))
        return py_call(native_loaded_module("builtins").tuple, pair)
    # nn-blocks-scan end
    # activation-ckpt begin
    if op == _SOP_CHECKPOINT:
        # UNPACK: args (segment, inputs, params, counter, recompute); the segment is a Program of this session or
        # of another session of this image, read natively (autograd/nn_ckpt_frontend.mojo). PACK: one handle for
        # a segment with one output, else a tuple of handles.
        var owner = _program_owner[KIND](nk, session, args[0], Int(py=sid), "checkpoint", "segment")
        var given = not _nil(args[2])
        var params = List[Int]()
        if given:
            params = _ints(args[2], "params", 1)
        if not program_numeric_scalar(args[4]):
            raise Error("TypeError: recompute must be a bool")
        var outs = session_checkpoint[E, KIND](Int(py=sid), owner[0], owner[1], _ints(args[1], "input", 1), params,
                                               given, _int(args[3], "counter", 0), Bool(py=args[4]))
        if len(outs) == 1:
            return PythonObject(outs[0])
        return _tuple_ints(outs)
    # activation-ckpt end
    if op == _SOP_MAMBA_STEP or op == _SOP_ATTENTION_STEP:
        # UNPACK: args (x, block); the block is the exact dict a block maker
        # returned. One native step op (autograd/ops_block_frontend.mojo).
        var block = args[1]
        var builtin_types = program_builtin_types()
        if py_type(block) is not builtin_types[].dict_type:
            raise Error("TypeError: the block must be the dict mamba_block or attention_block returned")
        var config = _ints(py_item(block, nk[].k_config), "block", 0)
        var words = 0
        if not _nil(py_item(block, nk[].k_words)):
            words = _int(py_item(block, nk[].k_words), "words", 1)
        return PythonObject(session_block_step[E, KIND](
            Int(py=sid), _int(args[0], "handle", 1), _int(py_item(block, nk[].k_weights), "weights", 1),
            _int(py_item(block, nk[].k_state), "state", 1), words, config, _float(py_item(block, nk[].k_dt_lo), "dt_limit"),
            _float(py_item(block, nk[].k_dt_hi), "dt_limit"), op == _SOP_ATTENTION_STEP))
    if op == _SOP_LSTM or op == _SOP_GRU or op == _SOP_RNN:
        # args (x, weight_ih, weight_hh, bias_ih, bias_hh, h_0, c_0, lengths,
        # reverse, return_state): tensor handles, None for an absent option
        # (c_0 is None for gru and rnn), then two flags (lane rnn-parity-B).
        var cell = CELL_LSTM if op == _SOP_LSTM else (CELL_GRU if op == _SOP_GRU else CELL_RNN_TANH)
        var h0 = 0 if _nil(args[5]) else _int(args[5], "h_0", 1)
        var c0 = 0 if _nil(args[6]) else _int(args[6], "c_0", 1)
        var lengths = 0 if _nil(args[7]) else _int(args[7], "lengths", 1)
        var reverse = Bool(py=args[8])
        var return_state = Bool(py=args[9])
        if cell == CELL_LSTM and len(args) > 10 and not _nil(args[10]):
            var result = session_projected_lstm[E, KIND](Int(py=sid), _int(args[0], "input", 1),
                _int(args[1], "weight_ih", 1), _int(args[2], "weight_hh", 1), _int(args[3], "bias_ih", 1),
                _int(args[4], "bias_hh", 1), _int(args[10], "weight_hr", 1), h0, c0, lengths, reverse, return_state)
            if return_state:
                return _tuple_ints(result)
            return PythonObject(result[0])
        if not return_state:
            return PythonObject(session_rnn[E, KIND](
                Int(py=sid), cell, _int(args[0], "input", 1), _int(args[1], "weight_ih", 1),
                _int(args[2], "weight_hh", 1), _int(args[3], "bias_ih", 1), _int(args[4], "bias_hh", 1),
                h0, c0, lengths, reverse))
        var got = session_rnn_state[E, KIND](
            Int(py=sid), cell, _int(args[0], "input", 1), _int(args[1], "weight_ih", 1),
            _int(args[2], "weight_hh", 1), _int(args[3], "bias_ih", 1), _int(args[4], "bias_hh", 1),
            h0, c0, lengths, reverse, True)
        # PACK: (outputs, h_T) for gru and rnn, (outputs, h_T, c_T) for lstm
        if cell == CELL_LSTM:
            return _tuple_ints(got)
        var two: List[Int] = [got[0], got[1]]
        return _tuple_ints(two)
    if op == _SOP_LM_ROWS:
        # args (batch_size, eos_token_ids): an int, or a sequence of ints
        var eos = List[Int]()
        if not _nil(args[1]):
            eos = _ints(args[1], "eos_token_id", 0)
        return PythonObject(session_lm_rows[E, KIND](Int(py=sid), _int(args[0], "batch_size", 1), eos))
    if op == _SOP_LM_PICK:
        # args (logits, rows, pad_token_id, do_sample, temperature, top_k, top_p, seed)
        var seed = _seed_words(args[7])
        return PythonObject(session_lm_pick[E, KIND](
            Int(py=sid), _int(args[0], "logits", 1), _int(args[1], "rows", 1), _int(args[2], "pad_token_id", 0),
            Bool(py=args[3]), _int(args[5], "top_k", 0), seed[0], seed[1], _float(args[4], "temperature"),
            _float(args[6], "top_p")))
    if op == _SOP_LM_ALIVE:
        return PythonObject(session_lm_alive[E, KIND](
            Int(py=sid), _int(args[0], "ids", 1), _int(args[1], "rows", 1)))
    # nn-blocks-cbw begin: Session.custom_op / Session.custom (autograd/nn_cbw.mojo)
    if op == _SOP_CUSTOM_OP:
        # UNPACK: args (forward, backward, saved, outputs); the binding checks
        # run natively once here (OpsSession.cbw_define).
        var forward = _cbw_program[E, KIND](args[0], "forward")
        var backward = _cbw_program[E, KIND](args[1], "backward")
        var saved = List[Int]()
        if not _nil(args[2]):
            saved = _ints(args[2], "saved", 0)
        var n_out = len(forward.outs) if _nil(args[3]) else _int(args[3], "outputs", 1)
        return PythonObject(s[].cbw_define(forward^, backward^, saved, n_out))
    if op == _SOP_CUSTOM:
        # args (op, inputs): one handle per returned output (PACK: an int, or
        # a tuple for several)
        var outs = s[].cbw_call(_int(args[0], "op", 1), _ints(args[1], "input", 1))
        if len(outs) == 1:
            return PythonObject(outs[0])
        return _tuple_ints(outs)
    # nn-blocks-cbw end
    # p090n-gradcheck begin: mojolearn.ops.gradcheck, the one call of python/mojolearn/_gradcheck.py
    if op == _SOP_GRADCHECK:
        return _gradcheck_py[E, KIND](s[], args)
    # p090n-gradcheck end
    var code = 0
    var hs = List[Int]()
    var ints = List[Int]()
    var fs = List[Float32]()
    # One exclusive chain: each operation name matches at most one branch, so
    # after a match no later name is compared (was ~90 independent `if`s).
    if op == _SOP_COPY:
        code = 31
        hs.append(_int(args[0], "handle", 1))
    elif op == _SOP_DETACH:
        code = 29
        hs.append(_int(args[0], "handle", 1))
    elif op == _SOP_MATMUL:
        code = 1
        hs.append(_int(args[0], "handle", 1))
        hs.append(_int(args[1], "handle", 1))
    elif op == _SOP_ADD:
        code = 2
        hs.append(_int(args[0], "handle", 1))
        hs.append(_int(args[1], "handle", 1))
    elif op == _SOP_SUB:
        code = 3
        hs.append(_int(args[0], "handle", 1))
        hs.append(_int(args[1], "handle", 1))
    elif op == _SOP_MUL:
        code = 4
        hs.append(_int(args[0], "handle", 1))
        hs.append(_int(args[1], "handle", 1))
    elif op == _SOP_DIV:
        code = 5
        hs.append(_int(args[0], "handle", 1))
        hs.append(_int(args[1], "handle", 1))
    elif op == _SOP_RELU:
        code = 6
        hs.append(_int(args[0], "handle", 1))
    elif op == _SOP_SIGMOID:
        code = 7
        hs.append(_int(args[0], "handle", 1))
    elif op == _SOP_TANH:
        code = 8
        hs.append(_int(args[0], "handle", 1))
    elif op == _SOP_EXP:
        code = 9
        hs.append(_int(args[0], "handle", 1))
    elif op == _SOP_LOG:
        code = 10
        hs.append(_int(args[0], "handle", 1))
    elif op == _SOP_SQRT:
        code = 11
        hs.append(_int(args[0], "handle", 1))
    elif op == _SOP_ERF:
        code = 48
        hs.append(_int(args[0], "handle", 1))
    elif op == _SOP_SOFTPLUS:
        code = 50
        hs.append(_int(args[0], "handle", 1))
    elif op == _SOP_SILU:
        code = 51
        hs.append(_int(args[0], "handle", 1))
    elif op == _SOP_HARD_SWISH:
        code = 55
        hs.append(_int(args[0], "handle", 1))
    elif op == _SOP_ABS:
        code = 57
        hs.append(_int(args[0], "handle", 1))
    elif op == _SOP_FLOOR:
        code = 58
        hs.append(_int(args[0], "handle", 1))
    elif op == _SOP_CEIL:
        code = 59
        hs.append(_int(args[0], "handle", 1))
    elif op == _SOP_ROUND:
        code = 60
        hs.append(_int(args[0], "handle", 1))
    elif op == _SOP_SIN:
        code = 61
        hs.append(_int(args[0], "handle", 1))
    elif op == _SOP_COS:
        code = 62
        hs.append(_int(args[0], "handle", 1))
    elif op == _SOP_SIGN:
        code = 63
        hs.append(_int(args[0], "handle", 1))
    elif op == _SOP_RECIPROCAL:
        code = 64
        hs.append(_int(args[0], "handle", 1))
    elif op == _SOP_POW:
        code = 65
        hs.append(_int(args[0], "handle", 1))
        hs.append(_int(args[1], "handle", 1))
    elif op == _SOP_MINIMUM:
        code = 66
        hs.append(_int(args[0], "handle", 1))
        hs.append(_int(args[1], "handle", 1))
    elif op == _SOP_MAXIMUM:
        code = 67
        hs.append(_int(args[0], "handle", 1))
        hs.append(_int(args[1], "handle", 1))
    elif op == _SOP_WHERE:
        code = 68
        hs.append(_int(args[0], "handle", 1))
        hs.append(_int(args[1], "handle", 1))
        hs.append(_int(args[2], "handle", 1))
    elif op == _SOP_FULL or op == _SOP_EXPAND:
        code = 30 if op == _SOP_FULL else 71
        ints = _ints(args[0 if op == _SOP_FULL else 1], "shape", 1)
        if len(ints) < 1 or len(ints) > 8:
            raise Error("ValueError: shape must have one to eight dimensions")
        if op == _SOP_FULL:
            fs.append(_float(args[1], "value"))
        else:
            hs.append(_int(args[0], "handle", 1))
    elif op == _SOP_SCALE or op == _SOP_LEAKY_RELU or op == _SOP_ELU or op == _SOP_POW_SCALAR:
        code = 12 if op == _SOP_SCALE else (52 if op == _SOP_LEAKY_RELU else (53 if op == _SOP_ELU else 65))
        hs.append(_int(args[0], "handle", 1))
        fs.append(_float(args[1], "factor" if op == _SOP_SCALE else ("exponent" if op == _SOP_POW_SCALAR else "alpha")))
    elif op == _SOP_HARD_SIGMOID:
        code = 54
        hs.append(_int(args[0], "handle", 1))
        fs = [_float(args[1], "alpha"), _float(args[2], "beta")]
    elif op == _SOP_TRANSPOSE:
        hs.append(_int(args[0], "handle", 1))
        var a = _int(args[1], "a")
        var b = _int(args[2], "b")
        code = 13 if a == -2 and b == -1 else 34
        if code == 34:
            ints = [1, a, b]
    elif op == _SOP_PERMUTE:
        code = 34
        hs.append(_int(args[0], "handle", 1))
        ints.append(0)
        _append(ints, _axes(args[1]))
    elif op == _SOP_RESHAPE:
        hs.append(_int(args[0], "handle", 1))
        var dims = _ints(args[1], "shape")
        if len(dims) < 1 or len(dims) > 8:
            raise Error("ValueError: shape must have one to eight dimensions")
        code = 33
        if len(dims) == 2 and dims[0] != -1 and dims[1] != -1:
            code = 14
            if dims[0] < 1 or dims[1] < 1:
                raise Error("ValueError: rows and cols must be positive")
        else:
            ints.append(0)
        _append(ints, dims)
    elif op == _SOP_FLATTEN or op == _SOP_SQUEEZE or op == _SOP_UNSQUEEZE:
        code = 33
        hs.append(_int(args[0], "handle", 1))
        if op == _SOP_FLATTEN:
            ints = [1, _int(args[1], "start"), _int(args[2], "end")]
        elif op == _SOP_SQUEEZE:
            ints.append(2)
            _append(ints, _axes(args[1]))
        else:
            ints = [3, _int(args[1], "axis")]
    elif op == _SOP_SUM or op == _SOP_MEAN or op == _SOP_MAX or op == _SOP_ANY or op == _SOP_ALL:
        code = 35 if op == _SOP_SUM else (36 if op == _SOP_MEAN else (37 if op == _SOP_MAX else 74))
        hs.append(_int(args[0], "handle", 1))
        if code == 74:
            ints.append(1 if op == _SOP_ALL else 0)
        ints.append(_keep(args[2]))
        _append(ints, _axes(args[1]))
    elif op == _SOP_SOFTMAX or op == _SOP_LOG_SOFTMAX:
        hs.append(_int(args[0], "handle", 1))
        var axis = _int(args[1], "axis")
        code = 17 if op == _SOP_SOFTMAX else 18
        if axis != -1:
            code = 42 if op == _SOP_SOFTMAX else 43
            ints.append(axis)
    elif op == _SOP_CONCAT:
        code = 39
        hs = _ints(args[0], "handle", 1)
        if len(hs) == 0:
            raise Error("ValueError: concat needs at least one tensor")
        ints.append(_int(args[1], "axis"))
    elif op == _SOP_SPLIT:
        hs.append(_int(args[0], "handle", 1))
        var axis = _int(args[2], "axis")
        var count: Int
        var tail = List[Int]()
        if _is_int(args[1]):
            count = _int(args[1], "sections", 1)
            tail = [1, count]
        else:
            var sizes = _ints(args[1], "sizes", 1)
            count = len(sizes)
            if count == 0:
                raise Error("ValueError: sizes must list at least one length")
            tail.append(0)
            _append(tail, sizes)
        var views = session_split[E, KIND](Int(py=sid), hs, axis, tail, count, fs)
        var out = Python.list()
        for k in range(len(views)):  # small-loop(views: one handle per requested section): result packing, no data
            _ = py_call(out.append, views[k])
        return out
    elif op == _SOP_EMBEDDING or op == _SOP_TAKE:
        code = 32 if op == _SOP_EMBEDDING else 41
        hs.append(_int(args[0], "handle", 1))
        var option = -1 if op == _SOP_EMBEDDING and _nil(args[2]) else _int(args[2], "padding_idx" if op == _SOP_EMBEDDING else "axis")
        if op == _SOP_EMBEDDING and not _nil(args[2]) and option < 0:
            raise Error("ValueError: padding_idx must be >= 0")
        if _is_int(args[1]):
            hs.append(_int(args[1], "handle", 1))
            ints.append(option)
        else:
            var input = program_input(args[1], True)
            # Native CastIn stores signedness/width, so reuse it rather than
            # asking the external object for dtype metadata a second time.
            var dtype_num = 9
            if input.src.kind == 0:  # CAST_KIND_UNSIGNED
                dtype_num = 2 if input.src.itemsize == 1 else (4 if input.src.itemsize == 2 else (6 if input.src.itemsize == 4 else 10))
            else:
                dtype_num = 1 if input.src.itemsize == 1 else (3 if input.src.itemsize == 2 else (5 if input.src.itemsize == 4 else 9))
            ints = [input.src.addr, dtype_num, input.src.itemsize, input.src.rows,
                    input.src.cols, input.src.s0, input.src.s1, option]
            var out = s[].op(code, hs, ints, fs)
            _ = input^  # scalar sequence owner remains alive through upload
            return PythonObject(out)
    elif op == _SOP_CONV2D or op == _SOP_LINEAR:
        code = 44 if op == _SOP_CONV2D else 19
        hs = [_int(args[0], "input", 1), _int(args[1], "weight", 1)]
        if not _nil(args[2]):
            hs.append(_int(args[2], "bias", 1))
        if op == _SOP_CONV2D:
            # args (x, weight, bias, stride, padding, dilation, groups): PyTorch's order. session-ops-conv: a call
            # with int stride and padding and dilation 1 records OPS_CONV2D with its old words; a dilation, a
            # per-axis stride or padding, or a padding word records OPS_CONV2D_ND (autograd/session_ops_conv.mojo)
            if _is_int(args[3]) and _is_int(args[4]) and _is_int(args[5]) and _int(args[5], "dilation", 1) == 1:
                ints = [_int(args[3], "stride", 1), _int(args[4], "padding", 0), _int(args[6], "groups", 1)]
            else:
                code = OPS_CONV2D_ND
                ints = _conv_words(args, 2, "conv2d", s[].shape_nd(hs[1]))
        else:
            var act = "none" if _nil(args[3]) else String(args[3])
            var activation = 0
            if act == "relu":
                activation = 1
            elif act == "sigmoid":
                activation = 2
            elif act == "tanh":
                activation = 3
            elif act == "softmax":
                activation = 4
            elif act != "none":
                raise Error("ValueError: activation must be None, 'relu', 'sigmoid', 'tanh' or 'softmax'")
            ints.append(activation)
    elif op == _SOP_MAX_POOL2D or op == _SOP_AVG_POOL2D:
        hs.append(_int(args[0], "handle", 1))
        # session-ops-pool: PyTorch's options (per-axis tuples, padding, dilation, ceil_mode, count_include_pad,
        # divisor_override). A call that uses none keeps code 45 / 46 and its two words [kernel, stride], the
        # branch it ran before; one that does records 142 / 143 (autograd/session_ops_pool.mojo).
        # fable-review-2: the call every existing program makes (an integer window, an integer or default
        # stride, none of PyTorch's options) is recognised from its arguments and keeps its one two-word list,
        # as before the options existed; only a call that uses a tuple or an option builds the per-axis words
        # (_pool_words: five small lists). The extra argument reads are UNPACK; a per-call allocation is not.
        if _pool2d_plain_args(op == _SOP_MAX_POOL2D, args):
            code = 45 if op == _SOP_MAX_POOL2D else 46
            var kernel = _int(args[1], "kernel_size", 1)
            ints = [kernel, kernel if _nil(args[2]) else _int(args[2], "stride", 1)]
        else:
            var pool2d = _pool_words(2, op == _SOP_MAX_POOL2D, args)
            if _pool2d_plain(pool2d, op == _SOP_MAX_POOL2D):
                code = 45 if op == _SOP_MAX_POOL2D else 46
                ints = [pool2d[0], pool2d[2]]
            else:
                code = OPS_POOL_MAX2D if op == _SOP_MAX_POOL2D else OPS_POOL_AVG2D
                ints = pool2d^
    elif op == _SOP_GELU:
        code = 49
        hs.append(_int(args[0], "handle", 1))
        var approx = String(args[1])
        if approx != "none" and approx != "tanh":
            raise Error("ValueError: approximate must be 'none' or 'tanh'")
        ints.append(1 if approx == "tanh" else 0)
    elif op == _SOP_CLIP:
        code = 56
        hs.append(_int(args[0], "handle", 1))
        fs.append(clip_low_unbounded() if _nil(args[1]) else _float(args[1], "min"))
        fs.append(clip_high_unbounded() if _nil(args[2]) else _float(args[2], "max"))
    elif op == _SOP_EQUAL or op == _SOP_NOT_EQUAL or op == _SOP_GREATER or op == _SOP_GREATER_EQUAL or op == _SOP_LESS or op == _SOP_LESS_EQUAL:
        code = 69
        hs = [_int(args[0], "handle", 1), _int(args[1], "handle", 1)]
        var comparison = 0
        if op == _SOP_NOT_EQUAL:
            comparison = 5
        elif op == _SOP_GREATER:
            comparison = 1
        elif op == _SOP_LESS:
            comparison = 2
        elif op == _SOP_GREATER_EQUAL:
            comparison = 3
        elif op == _SOP_LESS_EQUAL:
            comparison = 4
        ints.append(comparison)
    elif op == _SOP_LOGICAL_NOT or op == _SOP_LOGICAL_AND or op == _SOP_LOGICAL_OR:
        code = 70
        hs.append(_int(args[0], "handle", 1))
        if op != _SOP_LOGICAL_NOT:
            hs.append(_int(args[1], "handle", 1))
        ints.append(0 if op == _SOP_LOGICAL_NOT else (1 if op == _SOP_LOGICAL_AND else 2))
    elif op == _SOP_ARGMAX:
        code = 72
        hs.append(_int(args[0], "handle", 1))
        ints = [_int(args[1], "axis"), Int(Bool(py=args[2])), Int(not Bool(py=args[3]))]
    elif op == _SOP_PAD:
        code = 73
        hs.append(_int(args[0], "handle", 1))
        ints = _ints(args[1], "pads")
        if len(ints) < 1 or len(ints) > 16:
            raise Error("ValueError: pads must list two counts for each of one to eight axes")
        # session-ops-resize: `mode` (args[3]) None or 'constant' keeps code 73 and its words exactly; one
        # identity test against None per call, the mode's name read only when the caller named one
        if not _nil(args[3]):
            var pad_mode = _pad_mode(args[3], args[2])
            if pad_mode != 0:
                code = OPS_PAD_MODE
                ints.insert(0, pad_mode)
        if code == 73:
            fs.append(_float(args[2], "value"))
    elif op == _SOP_CUMSUM:
        code = 75
        hs.append(_int(args[0], "handle", 1))
        ints = [_int(args[1], "axis"), Int(Bool(py=args[2])), Int(Bool(py=args[3]))]
    elif op == _SOP_INDEX:
        code = 76
        hs.append(_int(args[0], "handle", 1))
        var indices = _ints(args[1], "indices", 1)
        if len(indices) < 1 or len(indices) > 8:
            raise Error("ValueError: index takes one to eight index tensors")
        _append(hs, indices)
        if _nil(args[2]):
            for k in range(len(indices)):  # small-loop(indices: at most eight index axes): metadata only
                ints.append(k)
        else:
            ints = _ints(args[2], "axes")
        if len(ints) != len(indices):
            raise Error("ValueError: index takes one axis for each index tensor")
    elif op == _SOP_LAYER_NORM:
        code = 20
        hs = [_int(args[0], "input", 1), _int(args[1], "weight", 1), _int(args[2], "bias", 1)]
        var eps = _float(args[3], "eps")
        if not eps > 0:
            raise Error("ValueError: eps must be positive")
        fs.append(eps)
    elif op == _SOP_TRANSFORMER_SOFTMAX:
        var b = native_loaded_module("builtins")
        if not (py_type(args[0]) is b.int):
            raise Error("TypeError: transformer handles must be exact native integers")
        code = 80
        hs = [_int(args[0], "input", 1)]
    elif op == _SOP_TRANSFORMER_LINEAR:
        var b = native_loaded_module("builtins")
        for j in range(2):  # small-loop(2: projection handles): exact native scalar admission
            if not (py_type(args[j]) is b.int):
                raise Error("TypeError: transformer handles must be exact native integers")
        code = 79
        hs = [_int(args[0], "input", 1), _int(args[1], "weight", 1)]
    elif op == _SOP_RMS_NORM:
        var b = native_loaded_module("builtins")
        for j in range(2):  # small-loop(2: RMSNorm handles): exact native scalar admission
            if not (py_type(args[j]) is b.int):
                raise Error("TypeError: transformer handles must be exact native integers")
        var kind = py_type(args[2])
        if not (kind is b.float or kind is b.int):
            raise Error("TypeError: RMSNorm epsilon must be an exact native scalar")
        code = 77
        hs = [_int(args[0], "input", 1), _int(args[1], "weight", 1)]
        fs.append(Float32(py=args[2]))
    elif op == _SOP_ROTARY:
        var b = native_loaded_module("builtins")
        for j in range(3):  # small-loop(3: rotary handle/position metadata): exact native scalar admission
            if not (py_type(args[j]) is b.int):
                raise Error("TypeError: rotary handles and positions must be exact native integers")
        var kind = py_type(args[3])
        if not (kind is b.float or kind is b.int):
            raise Error("TypeError: rotary theta must be an exact native scalar")
        code = 78
        hs = [_int(args[0], "input", 1)]
        ints = [_int(args[1], "head_dim", 1), _int(args[2], "offset", 0)]
        fs.append(_float(args[3], "theta"))
    elif op == _SOP_DROPOUT:
        code = 21
        hs.append(_int(args[0], "handle", 1))
        var prob = _float(args[1], "p")
        if not (prob >= 0 and prob < 1):
            raise Error("ValueError: p must be in [0, 1)")
        fs.append(prob)
        ints = _seed_words(args[2])
        ints.append(_int(args[3], "counter", 0))
    elif op == _SOP_PERMUTATION:
        code = 23
        ints.append(_int(args[0], "n", 1))
        _append(ints, _seed_words(args[1]))
        ints.append(_int(args[2], "epoch", 0))
    elif op == _SOP_GATHER_ROWS:
        code = 22
        hs = [_int(args[0], "handle", 1), _int(args[1], "handle", 1)]
        ints = [_int(args[2], "start", 0), 0 if _nil(args[3]) else _int(args[3], "count", 1)]
    elif op == _SOP_MSE or op == _SOP_MAE or op == _SOP_HUBER or op == _SOP_BCE_WITH_LOGITS or op == _SOP_CROSS_ENTROPY:
        code = 24 if op == _SOP_MSE else (25 if op == _SOP_MAE else (26 if op == _SOP_HUBER else (27 if op == _SOP_BCE_WITH_LOGITS else 28)))
        hs = [_int(args[0], "handle", 1), _int(args[1], "handle", 1)]
        var reduction = String(args[3 if op == _SOP_HUBER else 2])
        if reduction != "mean" and reduction != "sum":
            raise Error("ValueError: reduction must be 'mean' or 'sum'")
        ints.append(0 if reduction == "mean" else 1)
        var delta = Float32(1)
        if op == _SOP_HUBER:
            delta = _float(args[2], "delta")
            if not delta > 0:
                raise Error("ValueError: delta must be positive")
            fs.append(delta)
        # Lane rnn-parity-B: weight= (args[4] for huber, else args[3]); None keeps
        # the unweighted code above, its words unchanged. A weight selects
        # OPS_WEIGHTED_LOSS (autograd/per_step_ops.mojo): hs [p, y, weight],
        # ints [the unweighted code, reduction], floats [delta].
        var weight = args[4 if op == _SOP_HUBER else 3]
        # session-ops-extra begin: a target DISTRIBUTION picks the soft-target codes 184 / 185; class codes keep
        # code 28 / OPS_WEIGHTED_LOSS unchanged. fable-review-2: the caller says so (cross_entropy's
        # `probabilities` argument, args[4], read once here); the door no longer looks up the two operands'
        # shapes on every cross_entropy call to guess it (codes are float tensors too, so the dtype cannot tell
        # them apart as PyTorch's does). The soft op refuses a target that has not the logits' shape.
        var soft = False
        if op == _SOP_CROSS_ENTROPY:
            soft = Bool(py=args[4])
        if soft:
            code = OPS_SOFT_CROSS_ENTROPY
            if not _nil(weight):
                hs.append(_int(weight, "weight", 1))
                code = OPS_SOFT_CROSS_ENTROPY_WEIGHTED
        # session-ops-extra end
        elif not _nil(weight):
            hs.append(_int(weight, "weight", 1))
            var red = ints[0]
            ints = [code, red]
            fs = [delta]
            code = OPS_WEIGHTED_LOSS
    elif op == _SOP_SMALL_MLP:
        # lane fx-ops-session-blocks: OPS_SMALL_MLP (autograd/small_mlp_op.mojo)
        code = 88
        hs = [_int(args[0], "input", 1), _int(args[1], "weight1", 1), _int(args[2], "bias1", 1),
              _int(args[3], "weight2", 1), _int(args[4], "bias2", 1)]
    elif op == _SOP_CONV_BLOCK:
        # OPS_CNN_CONV_BLOCK (autograd/cnn_block_op.mojo): args (x, weight,
        # bias, padding, pool_size or None); ints [pad, pool 0 / 1, pool size]
        code = 90
        hs = [_int(args[0], "input", 1), _int(args[1], "weight", 1), _int(args[2], "bias", 1)]
        ints = [_int(args[3], "padding", 0), 0 if _nil(args[4]) else 1,
                1 if _nil(args[4]) else _int(args[4], "pool_size", 1)]
    elif op == _SOP_CONV_LINEAR:
        # OPS_CNN_LINEAR: args (x, weight (outputs, inputs), bias)
        code = 91
        hs = [_int(args[0], "input", 1), _int(args[1], "weight", 1), _int(args[2], "bias", 1)]
    elif op == _SOP_LM_EMBEDDING:
        # OPS_LM_EMBEDDING (autograd/lm_embedding_op.mojo): a table and an
        # ids() tensor; ints [padding_idx, -1 for none] as `embedding`
        code = 93
        hs = [_int(args[0], "table", 1), _int(args[1], "ids", 1)]
        if not _nil(args[2]) and _int(args[2], "padding_idx") < 0:
            raise Error("ValueError: padding_idx must be >= 0")
        ints.append(-1 if _nil(args[2]) else _int(args[2], "padding_idx", 0))
    elif op == _SOP_LM_HEAD_LOSS:
        # lane fx-ops-session-blocks: OPS_LM_HEAD_V2 (autograd/lm_head_v2_op.mojo)
        code = 87
        hs = [_int(args[0], "hidden", 1), _int(args[1], "weight", 1), _int(args[2], "codes", 1)]
    elif op == _SOP_ACCURACY or op == _SOP_LOG_LOSS or op == _SOP_ROC_AUC:
        var metric = 1 if op == _SOP_ACCURACY else (2 if op == _SOP_LOG_LOSS else 3)
        hs = [_int(args[0], "handle", 1), _int(args[1], "handle", 1)]
        return PythonObject(Float64(s[].metric(metric, hs)))
    # nn-blocks-qkv begin
    elif op == _SOP_ATTENTION_QKV:
        # OPS_ATTENTION_QKV (autograd/nn_qkv.mojo): args (q, k, v, mask or None, causal, scale or None);
        # ints [causal, scale given, mask kind (0 none, 1 ids words: boolean, 2 float values: additive)],
        # floats [scale]. The kind is read once here from the mask tensor and recorded with the call, so a
        # captured program replays the same reading.
        code = 122
        hs = [_int(args[0], "q", 1), _int(args[1], "k", 1), _int(args[2], "v", 1)]
        var mask_kind = 0
        if not _nil(args[3]):
            var mask_handle = _int(args[3], "mask", 1)
            hs.append(mask_handle)
            mask_kind = 1 if s[].int_words[s[]._slot(mask_handle)] else 2
        ints = [Int(Bool(py=args[4])), 0 if _nil(args[5]) else 1, mask_kind]
        fs.append(Float32(0) if _nil(args[5]) else _float(args[5], "scale"))
    # nn-blocks-qkv end
    # nn-blocks-scatter begin
    elif op == _SOP_SCATTER_ADD:
        # args (x, dim, index, src): torch.Tensor.scatter_add's order; index an ids() tensor
        code = OPS_SCATTER_ADD
        if not _is_int(args[2]):
            raise Error("TypeError: scatter_add: index must be an integer tensor made with Session.ids")
        hs = [_int(args[0], "x", 1), _int(args[2], "index", 1), _int(args[3], "src", 1)]
        ints.append(_int(args[1], "dim"))
    elif op == _SOP_SEGMENT_SUM or op == _SOP_SEGMENT_MEAN or op == _SOP_SEGMENT_MAX:
        # args (data, segment_ids, num_segments); segment_ids an ids() tensor
        code = OPS_SEGMENT_SUM + (0 if op == _SOP_SEGMENT_SUM else (1 if op == _SOP_SEGMENT_MEAN else 2))
        if not _is_int(args[1]):
            raise Error("TypeError: segment_ids must be an integer tensor made with Session.ids")
        hs = [_int(args[0], "data", 1), _int(args[1], "segment_ids", 1)]
        ints.append(_int(args[2], "num_segments"))
    # nn-blocks-scatter end
    # session-ops-resize begin
    elif op == _SOP_INTERPOLATE:
        # args (x, size, scale_factor, mode, align_corners, recompute_scale_factor, antialias): torch's
        # interpolate; words as autograd/session_ops_resize.mojo states, read once here
        code = OPS_INTERPOLATE
        hs.append(_int(args[0], "input", 1))
        ints = _interpolate_words(args)
        fs = _interpolate_scales(args[2])
    elif op == _SOP_PIXEL_SHUFFLE:
        code = OPS_PIXEL_SHUFFLE
        hs.append(_int(args[0], "input", 1))
        ints.append(_int(args[1], "upscale_factor", 1))
    elif op == _SOP_PIXEL_UNSHUFFLE:
        code = OPS_PIXEL_UNSHUFFLE
        hs.append(_int(args[0], "input", 1))
        ints.append(_int(args[1], "downscale_factor", 1))
    # session-ops-resize end
    # session-ops-conv begin
    elif op == _SOP_CONV1D or op == _SOP_CONV3D:
        # args (x, weight, bias, stride, padding, dilation, groups): torch.nn.functional's order
        code = OPS_CONV1D if op == _SOP_CONV1D else OPS_CONV3D
        hs = [_int(args[0], "input", 1), _int(args[1], "weight", 1)]
        if not _nil(args[2]):
            hs.append(_int(args[2], "bias", 1))
        ints = _conv_words(args, 1 if op == _SOP_CONV1D else 3, "conv1d" if op == _SOP_CONV1D else "conv3d",
                           s[].shape_nd(hs[1]))
    elif op == _SOP_CONV_TRANSPOSE1D or op == _SOP_CONV_TRANSPOSE2D:
        # args (x, weight, bias, stride, padding, output_padding, groups, dilation): torch.nn.functional's order
        code = OPS_CONV_TRANSPOSE1D if op == _SOP_CONV_TRANSPOSE1D else OPS_CONV_TRANSPOSE2D
        hs = [_int(args[0], "input", 1), _int(args[1], "weight", 1)]
        if not _nil(args[2]):
            hs.append(_int(args[2], "bias", 1))
        if op == _SOP_CONV_TRANSPOSE1D:
            ints = _conv_transpose_words(args, 1, "conv_transpose1d")
        else:
            ints = _conv_transpose_words(args, 2, "conv_transpose2d")
    # session-ops-conv end
    # session-ops-pool begin: Sequential's pools (autograd/session_ops_pool.mojo); words pool_int_count(code)
    elif op == _SOP_MAX_POOL1D or op == _SOP_AVG_POOL1D or op == _SOP_MAX_POOL3D or op == _SOP_AVG_POOL3D:
        var pool_max = op == _SOP_MAX_POOL1D or op == _SOP_MAX_POOL3D
        var pool_n = 1 if (op == _SOP_MAX_POOL1D or op == _SOP_AVG_POOL1D) else 3
        hs.append(_int(args[0], "input", 1))
        ints = _pool_words(pool_n, pool_max, args)
        if pool_n == 1:
            code = OPS_POOL_MAX1D if pool_max else OPS_POOL_AVG1D
        else:
            code = OPS_POOL_MAX3D if pool_max else OPS_POOL_AVG3D
    elif (op == _SOP_ADAPTIVE_AVG_POOL1D or op == _SOP_ADAPTIVE_AVG_POOL2D or op == _SOP_ADAPTIVE_MAX_POOL1D
          or op == _SOP_ADAPTIVE_MAX_POOL2D):
        # args (x, output_size) or (x, output_size, return_indices); ints [rank 1 or 2, o0, o1]
        var adapt_max = op == _SOP_ADAPTIVE_MAX_POOL1D or op == _SOP_ADAPTIVE_MAX_POOL2D
        var adapt_n = 2 if (op == _SOP_ADAPTIVE_AVG_POOL2D or op == _SOP_ADAPTIVE_MAX_POOL2D) else 1
        hs.append(_int(args[0], "input", 1))
        if adapt_max and Bool(py=args[2]):
            raise Error("ValueError: return_indices=True is not supported: a Session operation returns one tensor")
        var sizes = _adaptive_sizes(args[1], adapt_n)
        ints = [adapt_n, sizes[0], sizes[1] if adapt_n == 2 else 0]
        code = OPS_POOL_ADAPTIVE_MAX if adapt_max else OPS_POOL_ADAPTIVE_AVG
    elif op == _SOP_ADAPTIVE_AVG_POOL3D:
        # args (x, output_size); ints [od, oh, ow], 0 keeps the input's size
        code = OPS_POOL_ADAPTIVE_AVG3D
        hs.append(_int(args[0], "input", 1))
        ints = _adaptive_sizes(args[1], 3)
    # session-ops-pool end
    # session-ops-extra begin
    elif op == _SOP_SEQUENCE_MASK:
        # args (lengths, max_length)
        code = OPS_SEQUENCE_MASK
        hs.append(_int(args[0], "lengths", 1))
        # the range [1, 2^24) and its words are RUN's (autograd/session_ops_extra.mojo sox_sequence_mask)
        ints.append(_int(args[1], "max_length"))
    elif op == _SOP_TOPK:
        # args (x, k, axis, largest, sorted): two operations, recorded (and captured) one after the other: the
        # indices (181), then the values as gather(x, axis, indices) (182), so the gradient reaches x through the
        # gather. The result is always sorted, which `sorted=False` (any order) also allows.
        var tx = _int(args[0], "x", 1)
        var tk = _int(args[1], "k", 1)
        var taxis = _int(args[2], "axis")
        var thx: List[Int] = [tx]
        var tki: List[Int] = [tk, taxis, Int(Bool(py=args[3]))]
        var tidx = s[].op(OPS_TOPK_INDICES, thx, tki, fs)
        var tgh: List[Int] = [tx, tidx]
        var tgi: List[Int] = [taxis]
        var tval = s[].op(OPS_GATHER_AXIS, tgh, tgi, fs)
        var tpair: List[Int] = [tval, tidx]
        return _tuple_ints(tpair)
    elif op == _SOP_GATHER:
        # args (x, axis, index): torch.gather's order; index an ids() tensor (or topk's indices)
        code = OPS_GATHER_AXIS
        if not _is_int(args[2]):
            raise Error("TypeError: gather: index must be an integer tensor made with Session.ids")
        hs = [_int(args[0], "x", 1), _int(args[2], "index", 1)]
        ints.append(_int(args[1], "axis"))
    elif op == _SOP_LOGSUMEXP:
        # args (x, axis, keepdims): one axis
        code = OPS_LOGSUMEXP
        if not _is_int(args[1]):
            raise Error("TypeError: logsumexp: axis must be one integer")
        hs.append(_int(args[0], "x", 1))
        ints = [_int(args[1], "axis"), Int(Bool(py=args[2]))]
    # session-ops-extra end
    # session-ops-rest begin: frontend codes 1160..1174 (providers/python/session_ops_rest_pyapi_door.mojo)
    elif op >= _SOP_SOR_FIRST and op <= _SOP_SOR_LAST:
        code = sor_unpack(op, args, hs, ints, fs)
    # session-ops-rest end
    # nn-blocks-pg begin
    if op >= _SOP_PG_FIRST and op <= _SOP_PG_LAST:
        return pg_session_call_py[E](s, op, args)
    # nn-blocks-pg end
    if code == 0:
        # scvi-1 begin: the special-function family, reached only where every older name has failed
        if op >= _SOP_SPF_FIRST and op <= _SOP_SPF_LAST:
            code = _spf_unpack(op, args, hs, ints, fs)
            return PythonObject(s[].op(code, hs, ints, fs))
        # scvi-1 end
        # nn-3d-infer: flip after every name of before (the special functions' included); args (x, dims)
        if op == _SOP_FLIP:
            code = OPS_FLIP
            hs.append(_int(args[0], "x", 1))
            ints = _ints(args[1], "dims")
        elif op == _SOP_CONV_TRANSPOSE3D:
            # lane conv3d-direct-1: conv_transpose3d after every name of before; args (x, weight, bias, stride,
            # padding, output_padding, groups, dilation): torch.nn.functional's order
            code = OPS_CONV_TRANSPOSE3D
            hs = [_int(args[0], "input", 1), _int(args[1], "weight", 1)]
            if not _nil(args[2]):
                hs.append(_int(args[2], "bias", 1))
            ints = _conv_transpose_words(args, 3, "conv_transpose3d")
        elif op >= _SOP_GNN_FIRST and op <= _SOP_GNN_LAST:
            # gnn-edge-1: message passing with edge features, reached only where every older name has failed
            # (after flip and conv_transpose3d)
            code = gnn_unpack(op, args, hs, ints, fs)
        # onnx-ops-4 begin: scatter_nd and non_max_suppression after every name of before (flip's included)
        elif op == _SOP_SCATTER_ND:
            # args (data, indices, updates, reduction): ONNX ScatterND's inputs and attribute
            if not _rsz_is_str(args[3]):
                raise Error("TypeError: scatter_nd: reduction must be a string")
            code = OPS_SCATTER_ND
            hs = [_int(args[0], "data", 1), _int(args[1], "indices", 1), _int(args[2], "updates", 1)]
            ints.append(scatter_nd_kind(String(py=args[3])))
        elif op == _SOP_NMS:
            # args (boxes, scores, max_output_boxes_per_class, iou_threshold, score_threshold, center_point_box):
            # two operations recorded (and captured) one after the other, the selected indices (250) and their
            # count (251)
            var nb = _int(args[0], "boxes", 1)
            var ns = _int(args[1], "scores", 1)
            var nhs: List[Int] = [nb, ns]
            var nis: List[Int] = [_int(args[2], "max_output_boxes_per_class"), _int(args[5], "center_point_box"),
                                  0 if _nil(args[4]) else 1]
            var nfs: List[Float32] = [_float(args[3], "iou_threshold"),
                                      Float32(0) if _nil(args[4]) else _float(args[4], "score_threshold")]
            var nsel = s[].op(OPS_NMS, nhs, nis, nfs)
            var nch: List[Int] = [nsel]
            var ncnt = s[].op(OPS_NMS_COUNT, nch, List[Int](), List[Float32]())
            var npair: List[Int] = [nsel, ncnt]
            return _tuple_ints(npair)
        # onnx-ops-4 end
        # fft-2: the spectral family, after every name of before (flip, conv_transpose3d, gnn, scatter_nd and NMS
        # included)
        elif op >= _SOP_SPX_FIRST and op <= _SOP_SPX_LAST:
            code = _spx_unpack(op, args, hs, ints, fs)
        # tensor-ops: after every name of before (fft-2's included): UNPACK -> one typed entry -> PACK
        elif op >= _SOP_TNS_FIRST and op <= _SOP_TNS_LAST:
            return tns_session_call_py[E](s, op, args)
        else:
            raise Error("unknown native session operation: " + String(operation))
    return PythonObject(s[].op(code, hs, ints, fs))
