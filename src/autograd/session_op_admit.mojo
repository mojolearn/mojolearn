# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SESSION'S PER-OPERATION ADMISSION IN CORE (lane NN1, 2026-12-07; docs/plans/C_LIBRARY_NN_SURFACE.md 4.1, the
grammar C52-C59 of docs/plans/SCHEMA_READER_SPEC.md). The door's per-op logic of today (bindings/
autograd_ops_frontend_pyapi_door.mojo `ops_session_call_admitted_py`, the chain from `_SOP_COPY` to the tensor-op
library, and its sub-doors bindings/session_ops_rest_pyapi_door.mojo `sor_unpack`, bindings/tensor_ops_pyapi_door.mojo
`tns_session_call_py`, bindings/gnn_edge_pyapi_door.mojo `gnn_unpack`, the `_spf_unpack` / `_spx_unpack` /
`_conv_*` / `_pool_*` / `_interpolate_*` helpers of the ops door) moved into core over TYPED values: the method's
FINALS (`List[SchemaValue]`, every param given or defaulted, in the Python signature's order, checked by the schema
reader first: core/schema/nn_session.json) in place of the Python argument tuple. The choice of operation code by
argument form (conv2d's 44 vs 131, the pools' 45 / 46 vs 142 / 143, the losses' weighted 95 and soft-target 184 /
185 forms, pad's mode 153), the enum words and every refusal text are the door's, word for word (the door's file:line
beside each branch is its source). The door's copy is deleted in the Python pass (AGENTS.md "The core is Mojo only":
"When something moves into core, the adapter's copy is deleted in the same change"), never before.

ONE BODY. Each branch calls the same session operation the door calls (`OpsSession.op`, the `tns_*` entries, the
`session_*` frontends); nothing here computes on tensor data, so a C call and a Python call of the same operation on
the same column give the same bits. Bits unchanged: nothing of a kernel or an order moved.

THE QUERY of a method is the door's own frontend code (autograd/autograd_ops_frontend_run.mojo `_SOP_*`): the schema
gives each Session method that number as its `query`, so the dispatch below compares integer codes as the door does
after its name lookup; the C path makes no name lookup at all (D1 positional values).

COST (Care; NN_SURFACE 12 row C1): per eager op the C path reads its finals in place (no copy), clears the member's
three SCRATCH lists (capacity kept: no allocation after the session's first call; autograd/session_member.mojo
`SessionSlot.hs / ints / fs`) and calls `OpsSession.op`, which borrows them (autograd/ops_api.mojo:1757). The door
per op: a dictionary lookup of the name, three new Lists, argument conversion from Python objects, and
`ops_session`'s locked scan of the open sessions; the C path takes no lock (the session pointer is resolved once at
construction). The operations that build words of their own (the convolutions' per-axis words, the pools' option
words, interpolate) allocate their small word lists exactly as the door does, once per call.

SERIAL BY NATURE: argument admission of one call; the operations themselves are the session's (parallel inside).
"""
from core.member_schema_types import (
    SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_BOOL, SCHEMA_VALUE_TEXT, SCHEMA_VALUE_NONE,
    SCHEMA_VALUE_NUMBERS, SCHEMA_VALUE_ARRAY, SCHEMA_VALUE_DICT, SCHEMA_VALUE_ESTIMATOR,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_BF16, MEMBER_DTYPE_MASK
from core.seed_u64 import seed_u64_parse, SEED_TEXT_OK
from core.seed_none import SESSION_DRAW_SEED_HIGH, SESSION_DRAW_KEY_SHIFT  # w714a: a draw with no seed and no counter
from core.device_array_rule import device_array_check  # lane forms-c: device arrays
from core.device_array_rule import DEVICE_ARRAY_OWN  # lane w1252: the library's own lend (`SessionArrays.own_slot`)
from core.result_store import ResultArray
from core.cast_in import CastIn, CAST_KIND_FLOAT, CAST_KIND_SIGNED, CAST_KIND_UNSIGNED, CAST_KIND_BFLOAT
from sequence.exec_trait import Exec
from sequence.ops import FP
from autograd.rankn import ShapeN
from autograd.rankn_api import rn_dims  # lane w642 (N5): torch.take's result shape
from autograd.ops_api import OpsSession
from autograd.ops_api import OPS_RESHAPE_N, OPS_TAKE  # lane w642 (N5): Session.take's flat form
from autograd.ops_api import OPS_EMBEDDING, OPS_MUL, OPS_NARROW  # Session.embedding_bag's
from autograd.ops_api import OPS_DROPOUT, OPS_EXPAND, OPS_MATMUL  # Session.attention's with dropout_p
from autograd.program import same_shape, shape_text
from autograd.autograd_ops_frontend_run import (
    _append,
    _SOP_COPY, _SOP_DETACH, _SOP_MATMUL, _SOP_ADD, _SOP_SUB, _SOP_MUL,
    _SOP_DIV, _SOP_RELU, _SOP_SIGMOID, _SOP_TANH, _SOP_EXP, _SOP_LOG, _SOP_SQRT, _SOP_ERF,
    _SOP_SOFTPLUS, _SOP_SILU, _SOP_HARD_SWISH, _SOP_ABS, _SOP_FLOOR, _SOP_CEIL, _SOP_ROUND,
    _SOP_SIN, _SOP_COS, _SOP_SIGN, _SOP_RECIPROCAL, _SOP_POW, _SOP_MINIMUM, _SOP_MAXIMUM,
    _SOP_WHERE, _SOP_FULL, _SOP_EXPAND, _SOP_SCALE, _SOP_LEAKY_RELU, _SOP_ELU,
    _SOP_HARD_SIGMOID, _SOP_TRANSPOSE, _SOP_PERMUTE, _SOP_RESHAPE, _SOP_FLATTEN, _SOP_SQUEEZE,
    _SOP_UNSQUEEZE, _SOP_SUM, _SOP_MEAN, _SOP_MAX, _SOP_ANY, _SOP_ALL, _SOP_SOFTMAX,
    _SOP_LOG_SOFTMAX, _SOP_CONCAT, _SOP_SPLIT, _SOP_EMBEDDING, _SOP_TAKE, _SOP_CONV2D, _SOP_LINEAR,
    _SOP_MAX_POOL2D, _SOP_AVG_POOL2D, _SOP_GELU, _SOP_EQUAL, _SOP_NOT_EQUAL,
    _SOP_GREATER, _SOP_GREATER_EQUAL, _SOP_LESS, _SOP_LESS_EQUAL, _SOP_LOGICAL_NOT,
    _SOP_LOGICAL_AND, _SOP_LOGICAL_OR, _SOP_ARGMAX, _SOP_PAD, _SOP_CUMSUM, _SOP_INDEX,
    _SOP_LAYER_NORM, _SOP_TRANSFORMER_SOFTMAX, _SOP_TRANSFORMER_LINEAR, _SOP_RMS_NORM, _SOP_ROTARY,
    _SOP_DROPOUT, _SOP_PERMUTATION, _SOP_MSE, _SOP_MAE, _SOP_HUBER,
    _SOP_CROSS_ENTROPY, _SOP_ACCURACY, _SOP_LOG_LOSS, _SOP_ROC_AUC,
    _SOP_SMALL_MLP, _SOP_LM_HEAD_LOSS, _SOP_LM_EMBEDDING, _SOP_CONV_BLOCK, _SOP_CONV_LINEAR,
    _SOP_ATTENTION_QKV, _SOP_SCATTER_ADD, _SOP_SEGMENT_SUM, _SOP_SEGMENT_MEAN, _SOP_SEGMENT_MAX,
    _SOP_INTERPOLATE, _SOP_PIXEL_SHUFFLE, _SOP_PIXEL_UNSHUFFLE,
    _SOP_CONV1D, _SOP_CONV3D, _SOP_CONV_TRANSPOSE1D, _SOP_CONV_TRANSPOSE2D, _SOP_CONV_TRANSPOSE3D,
    _SOP_MAX_POOL1D, _SOP_AVG_POOL1D, _SOP_MAX_POOL3D, _SOP_AVG_POOL3D, _SOP_ADAPTIVE_AVG_POOL3D,
    _SOP_ADAPTIVE_AVG_POOL1D, _SOP_ADAPTIVE_MAX_POOL1D, _SOP_ADAPTIVE_AVG_POOL2D, _SOP_ADAPTIVE_MAX_POOL2D,
    _SOP_SEQUENCE_MASK, _SOP_TOPK, _SOP_GATHER, _SOP_LOGSUMEXP, _SOP_FLIP, _SOP_EMBEDDING_BAG,
    _SOP_SOR_FIRST, _SOP_SOR_LAST, _SOP_TNS_FIRST, _SOP_TNS_LAST,
    _SOP_SPF_FIRST, _SOP_SPF_LAST, _SOP_SPF_RANDN_LIKE, _SOP_SPF_POISSON,
    _SOP_SPX_FIRST, _SOP_SPX_LAST, _SOP_SPX_IRFFT, _SOP_SPX_AFNO2D, _SOP_SPX_FFTN,
    _SOP_GNN_FIRST, _SOP_GNN_LAST, _SOP_GNN_NN_CONV, _SOP_GNN_DMPNN, _SOP_GNN_MESH_BLOCK,
    _SOP_SCATTER_ND, _SOP_NMS,
    _SOP_TNS_EINSUM, _SOP_TNS_STACK, _SOP_TNS_SLICE, _SOP_TNS_INDEX_SELECT, _SOP_TNS_ROLL, _SOP_TNS_TILE,
    _SOP_TNS_REPEAT_INTERLEAVE, _SOP_TNS_TRIL, _SOP_TNS_TRIU, _SOP_TNS_MASKED_FILL, _SOP_TNS_CLAMP,
    _SOP_TNS_LOGICAL_XOR, _SOP_TNS_ONE_HOT, _SOP_TNS_MIN, _SOP_TNS_ARGMIN, _SOP_TNS_VAR, _SOP_TNS_STD,
    _SOP_TNS_SORT, _SOP_TNS_ARGSORT, _SOP_TNS_CUMPROD, _SOP_TNS_CUMMAX, _SOP_TNS_CUMMIN, _SOP_TNS_SCATTER,
    _SOP_TNS_SCATTER_REDUCE, _SOP_TNS_NEG, _SOP_TNS_SQUARE, _SOP_TNS_RSQRT, _SOP_TNS_OUTER, _SOP_TNS_ARANGE,
    _SOP_TNS_EYE,
)
from autograd.ops_frontend_impl import session_split, clip_low_unbounded, clip_high_unbounded
from autograd.per_step_ops import OPS_WEIGHTED_LOSS
from autograd.nn_scatter import OPS_SCATTER_ADD, OPS_SEGMENT_SUM, OPS_SCATTER_ND, scatter_nd_kind
from autograd.nms import OPS_NMS, OPS_NMS_COUNT
from autograd.session_ops_resize import (
    OPS_INTERPOLATE, OPS_PIXEL_SHUFFLE, OPS_PIXEL_UNSHUFFLE, OPS_PAD_MODE, RSZ_NEAREST, RSZ_LINEAR, RSZ_BILINEAR,
    RSZ_PAD_REFLECT, RSZ_PAD_REPLICATE, RSZ_PAD_CIRCULAR,
)
from autograd.session_resample import (
    OPS_RESAMPLE, RS_LINEAR, RS_LINEAR_AA, RS_CUBIC, RS_CUBIC_AA, RS_NEAREST_EXACT, RS_AREA,
)
from autograd.session_ops_conv import (
    OPS_CONV1D, OPS_CONV2D_ND, OPS_CONV3D, OPS_CONV_TRANSPOSE1D, OPS_CONV_TRANSPOSE2D, OPS_CONV_TRANSPOSE3D,
    session_conv_same_padding,
)
from autograd.session_ops_pool import (
    OPS_POOL_MAX1D, OPS_POOL_AVG1D, OPS_POOL_MAX2D, OPS_POOL_AVG2D, OPS_POOL_MAX3D, OPS_POOL_AVG3D,
    OPS_POOL_ADAPTIVE_AVG3D, OPS_POOL_ADAPTIVE_AVG, OPS_POOL_ADAPTIVE_MAX, OPS_POOL_INDICES,
)
from autograd.session_ops_extra import (
    OPS_SEQUENCE_MASK, OPS_TOPK_INDICES, OPS_GATHER_AXIS, OPS_LOGSUMEXP, OPS_SOFT_CROSS_ENTROPY,
    OPS_SOFT_CROSS_ENTROPY_WEIGHTED, OPS_FLIP, OPS_SOFT_CROSS_ENTROPY_OPTIONS, OPS_BAG_IDS, sox_bag_count,
)
from autograd.session_ops_rest import (
    SOR_BATCH_NORM, SOR_GROUP_NORM, SOR_INSTANCE_NORM, SOR_PRELU, SOR_MISH, SOR_MHA, SOR_POS_ENC, SOR_SMOOTH_L1,
    SOR_NLL, SOR_KL_DIV, SOR_BCE_POS_WEIGHT, SOR_CTC, SOR_SELECTIVE_SCAN, SOR_SSD_SCAN, SOR_TRAPEZOID_SCAN,
    SOR_CE_CLASSES,
)
from autograd.special_session import OPS_SPF_FIRST
from autograd.spectral_session import OPS_SPX_FIRST
from autograd.gnn_edge import (
    OPS_GNN_NN_CONV, OPS_GNN_DMPNN, OPS_GNN_MESH_BLOCK, GNN_ACT_RELU, GNN_ACT_LEAKY_RELU, GNN_ACT_TANH,
    GNN_ACT_ELU, GNN_ACT_SELU, GNN_ACT_SILU, GNN_ACT_GELU, GNN_ACT_SIGMOID, GNN_READ_MEAN, GNN_READ_SUM,
    GNN_READ_NORM,
)
from autograd.gnn_rules import GNN_AGG_SUM, GNN_AGG_MEAN, GNN_AGG_MAX
from autograd.tensor_ops import (
    tns_einsum, tns_stack, tns_slice, tns_index_select, tns_roll, tns_tile, tns_repeat_interleave, tns_tri,
    tns_masked_fill, tns_clamp_numbers, tns_clamp_mixed, tns_logical_xor, tns_one_hot, tns_min, tns_arg_best, tns_equal_all, tns_var, tns_sort,
    tns_cumulative, tns_scatter, tns_neg, tns_square, tns_rsqrt, tns_outer, tns_arange, tns_eye,
    TNS_CUMPROD, TNS_CUMMAX, TNS_CUMMIN, TNS_SCATTER_NONE, TNS_SCATTER_ADD, TNS_SCATTER_MUL, TNS_SCATTER_MAX,
    TNS_SCATTER_MIN, TNS_SCATTER_MEAN, tns_integer_fill,
)
from autograd.tensor_ops import _reshape as _tns_reshape, _scale as _tns_scale

comptime _VP = Pointer[SchemaValue, MutUntrackedOrigin]
comptime _IP = Pointer[Int, MutUntrackedOrigin]
comptime _I64P = Pointer[Int64, MutUntrackedOrigin]
#: lane forms-c: core/member_host_door.mojo MEMBER_LAYOUT_DEVICE (capi MOJOLEARN_LAYOUT_DEVICE), restated here (that
#: module's closure is the members'; this file must not import it)
comptime _LAYOUT_DEVICE = 16384
#: audit w1252a: in word 5 of the library's own record (beside core/device_array_rule.mojo's 16 and 32), "this slot is
#: taken more than once in the call" (`SessionArrays.own_repeat`); usermodel/replay.mojo writes it, restated there
comptime OWN_REPEATS = 64
#: lane w1261: in the same word of a VJP's seed record, "this call asks products J v, not J^T u": the slot is then the first
#: DIRECTION in the variables, and the first asked gradient's destination the first answer (`SessionArrays.own_push`;
#: autograd/program_slots_push.mojo); usermodel/replay.mojo writes it, restated there
comptime OWN_PUSHES = 128
#: lane w1261, the same word (usermodel/replay.mojo THE DERIVED FORMS; autograd/program_slots.mojo `program_slots_vjp`):
#: "the program's one output is contracted with the seed: the value's destination takes ONE word, sum(seed * output), and
#: the gradients are that number's", and "the gradients are written negated"
comptime OWN_CONTRACT = 256
comptime OWN_NEGATED = 512
#: lane w1401, the same word of a VJP's seed record: "this call asks products with the SECOND derivative of the program's
#: one number": the slot is the first direction in the variables, as OWN_PUSHES', and each asked gradient's destination
#: takes H v in that input (autograd/program_slots_second.mojo); usermodel/replay.mojo writes it, restated there
comptime OWN_SECOND = 1024
#: lane w1418 (usermodel/replay.mojo THE DERIVED FORMS, what is served of 'dot'), the same word of a VJP's seed record: "the
#: program's one output is WEIGHED: the products asked are those of the one number sum(u * output)". The weights u are another
#: lent array, and the record says where: its words 11, 12 and 13, the extents of axes 5 to 7, which a record of rank 5 or
#: less does not use (as words 19 to 21, those axes' strides, which `own_repeat` reads): u's address, the 4-byte words of
#: its lender's buffer before it, and its count of words (`SessionArrays.own_weights`). With it the seed's slot is what the
#: product is taken with: a cotangent of the one number (one word a pull), or with OWN_PUSHES or OWN_SECOND a direction in the
#: variables. Read with OWN_PUSHES and OWN_SECOND in one masked test (`own_product`), so a plain VJP pays nothing for it
comptime OWN_WEIGHTS = 2048
#: where a weighed seed's record holds the weights (above)
comptime OWN_WEIGHTS_AT = 11


comptime _F64P = Pointer[Float64, MutUntrackedOrigin]
comptime _F32P = Pointer[Float32, MutUntrackedOrigin]
comptime _RESULTS = Pointer[List[ResultArray], MutUntrackedOrigin]
#: capi/mojolearn_core.h MOJOLEARN_LAYOUT_COLUMN_MAJOR (core/member_host_door.mojo MEMBER_LAYOUT_COLUMN_MAJOR; not
#: imported from there: that module is the C door's, far heavier than this word)
comptime MEMBER_LAYOUT_COLUMN_MAJOR = 256
comptime _LOWEST = -9223372036854775807
comptime _PAST_END = 9223372036854775807
# (Deleted, lane w712a: `_tree_tuple_texts` and `SessionArgs.texts`, a list of tuples joined at "\x1f" for its one
# reader to split: autograd/session_weights_load.mojo `weights_names_parse` reads the TREE's nodes.)


# ---------------------------------------------------------------- the method's values (C59 finals)


struct SessionArgs(ImplicitlyCopyable, Movable):
    """The FINALS of one method call, read in place (`at` the address of the reader's `List[SchemaValue]`'s
    elements, `n` their count): the Python argument tuple's place in the door. Every reading below refuses in the
    door's words (bindings/autograd_program_pyapi_door.mojo:479-485 `_integer`, the ops door's `_float`, `_ints`,
    `_axes`, `_keep`, `_seed_words`): the schema reader checked the kinds first, so these are the door's own
    second checks (ranges, combinations), one compare each."""
    var at: Int
    var n: Int

    def __init__(out self, at: Int, n: Int):
        self.at = at
        self.n = n

    @always_inline
    def kind(self, k: Int) -> Int:
        """The value kind of argument k (NONE past the given count: a param the schema defaults to None)."""
        if k >= self.n:
            return SCHEMA_VALUE_NONE
        return _VP(unsafe_from_address=self.at)[unsafe_offset=k].kind

    @always_inline
    def nil(self, k: Int) -> Bool:
        return self.kind(k) == SCHEMA_VALUE_NONE

    @always_inline
    def is_int(self, k: Int) -> Bool:
        """Python's `is_integer_input`: an exact int (a bool is not one)."""
        return self.kind(k) == SCHEMA_VALUE_INT

    @always_inline
    def is_text(self, k: Int) -> Bool:
        return self.kind(k) == SCHEMA_VALUE_TEXT

    @always_inline
    def is_float(self, k: Int) -> Bool:
        return self.kind(k) == SCHEMA_VALUE_FLOAT

    @always_inline
    def is_list(self, k: Int) -> Bool:
        var kind = self.kind(k)
        return kind == SCHEMA_VALUE_NUMBERS or kind == SCHEMA_VALUE_ARRAY

    def type_name(self, k: Int) -> String:
        """Python's type(v).__name__ of the value as Python would have held it."""
        var kind = self.kind(k)
        if kind == SCHEMA_VALUE_INT:
            return "int"
        if kind == SCHEMA_VALUE_FLOAT:
            return "float"
        if kind == SCHEMA_VALUE_BOOL:
            return "bool"
        if kind == SCHEMA_VALUE_TEXT:
            return "str"
        if kind == SCHEMA_VALUE_NONE:
            return "NoneType"
        if kind == SCHEMA_VALUE_DICT:
            return "dict"
        return "list"

    def integer(self, k: Int, what: String, low: Int = _LOWEST) raises -> Int:
        """`_integer(args[k], what, low)`: an exact int, at least `low`."""
        if not self.is_int(k):
            raise Error("TypeError: " + what + " must be an integer")
        var value = Int(_VP(unsafe_from_address=self.at)[unsafe_offset=k].integer)
        if value < low:
            raise Error("ValueError: " + what + " must be >= " + String(low))
        return value

    def real(self, k: Int, text: String) raises -> Float64:
        """`program_numeric_scalar` then float(): an int, float or bool; else `text` (the calling door's words)."""
        var kind = self.kind(k)
        if kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_BOOL:
            return Float64(Int(_VP(unsafe_from_address=self.at)[unsafe_offset=k].integer))
        if kind == SCHEMA_VALUE_FLOAT:
            return _VP(unsafe_from_address=self.at)[unsafe_offset=k].number
        raise Error(text)

    def f32(self, k: Int, name: String) raises -> Float32:
        """The ops door's `_float(args[k], name)`."""
        return Float32(self.real(k, "TypeError: " + name + " must be a native real scalar without conversion hooks"))

    def number(self, k: Int, name: String) raises -> Float32:
        """The rest / gnn doors' `_number(args[k], name)`."""
        return Float32(self.real(k, "TypeError: " + name + " must be a real number"))

    def truthy(self, k: Int) -> Bool:
        """Python's bool(args[k])."""
        var kind = self.kind(k)
        if kind == SCHEMA_VALUE_NONE:
            return False
        ref v = _VP(unsafe_from_address=self.at)[unsafe_offset=k]
        if kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_BOOL:
            return v.integer != 0
        if kind == SCHEMA_VALUE_FLOAT:
            return v.number != 0.0
        if kind == SCHEMA_VALUE_TEXT:
            return v.text.byte_length() > 0
        if kind == SCHEMA_VALUE_NUMBERS or kind == SCHEMA_VALUE_ARRAY:
            return len(v.numbers) > 0 or len(v.exact) > 0
        if kind == SCHEMA_VALUE_DICT:
            return len(v.keys) > 0 or len(v.numbers) > 0
        return True

    def flag(self, k: Int, name: String) raises -> Int:
        """The rest / gnn / tensor doors' `_flag`: True / False or the ints 0 and 1, as 0 / 1."""
        var kind = self.kind(k)
        if kind == SCHEMA_VALUE_BOOL:
            return 1 if _VP(unsafe_from_address=self.at)[unsafe_offset=k].integer != 0 else 0
        if kind == SCHEMA_VALUE_INT:
            var v = Int(_VP(unsafe_from_address=self.at)[unsafe_offset=k].integer)
            if v == 0 or v == 1:
                return v
        raise Error("TypeError: " + name + " must be True or False")

    def text(self, k: Int) -> String:
        """The value's text (a TEXT value; "" otherwise)."""
        if self.kind(k) != SCHEMA_VALUE_TEXT:
            return String("")
        return _VP(unsafe_from_address=self.at)[unsafe_offset=k].text.copy()

    def word(self, k: Int) -> String:
        """Python's str(args[k]) for the doors' word compares (`String(args[k])`): the text, "None", "True" /
        "False", an int's digits; a float or a list gives a form no word of the doors equals."""
        var kind = self.kind(k)
        if kind == SCHEMA_VALUE_TEXT:
            return _VP(unsafe_from_address=self.at)[unsafe_offset=k].text.copy()
        if kind == SCHEMA_VALUE_NONE:
            return String("None")
        if kind == SCHEMA_VALUE_BOOL:
            return String("True") if _VP(unsafe_from_address=self.at)[unsafe_offset=k].integer != 0 else String("False")
        if kind == SCHEMA_VALUE_INT:
            return String(Int(_VP(unsafe_from_address=self.at)[unsafe_offset=k].integer))
        return String("\x00")

    def count(self, k: Int) raises -> Int:
        """Python's len(args[k]) of a list value (an INTEGERS / TENSORS list, a NUMBERS tuple, an ARRAY's rows)."""
        var kind = self.kind(k)
        if kind != SCHEMA_VALUE_NUMBERS and kind != SCHEMA_VALUE_ARRAY and kind != SCHEMA_VALUE_TEXT:
            raise Error("TypeError: object of type '" + self.type_name(k) + "' has no len()")
        ref v = _VP(unsafe_from_address=self.at)[unsafe_offset=k]
        if kind == SCHEMA_VALUE_NUMBERS:
            return len(v.exact) if len(v.exact) > 0 else len(v.numbers)
        if kind == SCHEMA_VALUE_ARRAY:
            var total = len(v.exact) if len(v.exact) > 0 else len(v.numbers)
            return total // v.cols if v.cols > 0 else total
        if kind == SCHEMA_VALUE_TEXT:
            # Python's len(str): the code points (every UTF-8 byte that is not a continuation byte)
            var points = 0
            for b in v.text.as_bytes():  # small-loop(the bytes of one str value, once per len())
                if (Int(b) & 0xC0) != 0x80:
                    points += 1
            return points
        raise Error("TypeError: object of type '" + self.type_name(k) + "' has no len()")

    def width(self, k: Int) -> Int:
        """The element count of each item of a nested list (an ARRAY's columns; 0: a flat list)."""
        if self.kind(k) != SCHEMA_VALUE_ARRAY:
            return 0
        return _VP(unsafe_from_address=self.at)[unsafe_offset=k].cols

    def item(self, k: Int, j: Int, what: String, low: Int = _LOWEST) raises -> Int:
        """`_integer(args[k][j], what, low)`: element j of a list value (exact int64 words when the caller gave
        integers; a NUMBERS element must be integral: a C caller has no other way to say a Python int there)."""
        var kind = self.kind(k)
        if kind == SCHEMA_VALUE_TEXT:
            raise Error("TypeError: " + what + " must be an integer")
        if kind != SCHEMA_VALUE_NUMBERS and kind != SCHEMA_VALUE_ARRAY:
            raise Error("TypeError: object of type '" + self.type_name(k) + "' has no len()")
        ref v = _VP(unsafe_from_address=self.at)[unsafe_offset=k]
        var value: Int
        if len(v.exact) > 0:
            value = Int(v.exact[j])
        else:
            var x = v.numbers[j]
            # lane core-asks (AC-4): a NUMBERS element (Python / Go / R send a list of numbers; Julia's Vector{Int}
            # comes as INTEGERS, read exactly above) must be integral; an infinity or a value outside int64 is no
            # integer either (it was converted by Int() first, undefined there)
            if x != x or not (x > -9.2e18 and x < 9.2e18) or x != Float64(Int(x)):
                raise Error("TypeError: " + what + " must be an integer")
            value = Int(x)
        if value < low:
            raise Error("ValueError: " + what + " must be >= " + String(low))
        return value

    def real_item(self, k: Int, j: Int, text: String) raises -> Float64:
        """float(args[k][j]) of a NUMBERS value."""
        var kind = self.kind(k)
        if kind != SCHEMA_VALUE_NUMBERS and kind != SCHEMA_VALUE_ARRAY:
            raise Error(text)
        ref v = _VP(unsafe_from_address=self.at)[unsafe_offset=k]
        if len(v.exact) > 0:
            return Float64(v.exact[j])
        return v.numbers[j]

    def ints(self, k: Int, what: String, low: Int = _LOWEST) raises -> List[Int]:
        """The ops door's `_ints(args[k], what, low)`: one int, or a list of ints."""
        var out = List[Int]()
        if self.is_int(k):
            out.append(self.integer(k, what, low))
            return out^
        var n = self.count(k)
        out.reserve(n)
        for j in range(n):  # small-loop(a list argument's items: handles, axes or a shape; public metadata)
            out.append(self.item(k, j, what, low))
        return out^

    def axes(self, k: Int) raises -> List[Int]:
        """`_axes(args[k])`: None, one axis or a list of at most eight."""
        if self.nil(k):
            return List[Int]()
        var axes = self.ints(k, "axis")
        if len(axes) > 8:
            raise Error("ValueError: axis lists more than eight axes")
        return axes^

    def keep(self, k: Int) -> Int:
        """`keepdim` of a Session reduction: None (the default) and False 0, True 1, as torch's keepdim=False
        default: a reduction over a dim DROPS it and a reduction over every element is 0-dim (lane w647, PyTorch
        alignment N6 item d; it was None -1, the core's "keep for at most two axes" rule, which the core's own
        callers (the importer, gradcheck) still give by their op words). Shape words only: the reduced values and
        their launches are the same; the dropped axis is the free view `rn_as_shape` already took."""
        return 0 if self.nil(k) else Int(self.truthy(k))

    @always_inline
    def alias(self, k: Int, alias_k: Int, name: StaticString, alias_name: StaticString) raises -> Int:
        """lane w642 (PyTorch alignment N6): the slot to read of a param with a NumPy alias (torch's `dim`, NumPy's
        `axis`; `keepdim` / `keepdims`): ONE mechanism, the alias a keyword-only param of the same method whose value
        is read where the primary's would be. The primary's schema default is None so a given alias is told apart;
        giving both is refused. One kind read, at admission (two with the alias given); no lookup, copy or text."""
        if self.nil(alias_k):
            return k
        if not self.nil(k):
            raise Error(String("TypeError: give ") + name + " or its NumPy name " + alias_name + ", not both")
        return alias_k

    def seed_words(self, k: Int, mut words: List[Int]) raises:
        """`_seed_words(args[k])` appended: the seed's two 32-bit words (bindings/autograd_program_arrays_pyapi_door.mojo
        `uint64_input`: an int in [0, 2**64)). A C INT is int64: a seed of 2**63 or more comes as its decimal TEXT
        (core/seed_u64.mojo, the one form; leftovers 2026-12-07)."""
        var seed = self.seed64(k, String("seed"))
        words.append(Int(seed & UInt64(0xffffffff)))
        words.append(Int(seed >> UInt64(32)))

    def draw_words(self, k: Int, what: String, mut draws: Int, mut words: List[Int]) raises:
        """The three words of a random operation's draw appended: the seed's two halves (argument k) and its counter
        (argument k + 1, named `what`). With neither given the draw is the Session's next (`draws`,
        autograd/ops_api.mojo `OpsSession.draws`): the seed is 2**62 + `draws` (core/seed_none.mojo
        SESSION_DRAW_SEED_HIGH), the counter 0, and the Session moves on by one add, so successive calls draw afresh
        and every run draws the same. The two seed words are the kernel's Philox key: the kernel mixes the count, the
        host hashes nothing. The draw is in the SEED: a captured node's last integer stays 0, which a training replay
        advances (autograd/program_replay_metadata.mojo). One given alone takes 0 for the other. A call with both
        reads each argument's kind and value as often as before the unseeded form existed (three kind reads)."""
        var kind = self.kind(k)
        var counted = not self.nil(k + 1)
        if kind == SCHEMA_VALUE_NONE and not counted:
            words.append(draws & 0xffffffff)
            words.append(SESSION_DRAW_SEED_HIGH + (draws >> 32))
            words.append(0)
            draws += 1
            return
        var seed = UInt64(0)
        if kind != SCHEMA_VALUE_NONE:
            seed = self.seed64_of(kind, k, String("seed"))
        words.append(Int(seed & UInt64(0xffffffff)))
        words.append(Int(seed >> UInt64(32)))
        words.append(self.integer(k + 1, what, 0) if counted else 0)

    def draw_key(self, k: Int, mut draws: Int) raises -> Int:
        """The random key of a captured cell or segment's run (Session.scan, checkpoint): `counter` (argument k), or
        with None the Session's next draw (`draw_words`' count) in the high bits (core/seed_none.mojo
        SESSION_DRAW_KEY_SHIFT), so a training replay, which adds 16 times its draw's number to the captured key
        (autograd/program_replay_metadata.mojo), meets no other call's key. One compare, one add and one shift per call;
        the scan's own per-step mix takes the key as it is."""
        if not self.nil(k):
            return self.integer(k, "counter", 0)
        draws += 1
        return draws << SESSION_DRAW_KEY_SHIFT

    def seed64(self, k: Int, name: String) raises -> UInt64:
        """`uint64_input(args[k], name)`: an INT in [0, 2**63), or a seed of 2**63 or more as its decimal TEXT (the one
        C form of an unsigned 64-bit seed, core/seed_u64.mojo)."""
        return self.seed64_of(self.kind(k), k, name)

    def seed64_of(self, kind: Int, k: Int, name: String) raises -> UInt64:
        """`seed64` of argument k whose kind the caller has read (`kind`)."""
        if kind == SCHEMA_VALUE_TEXT:
            var code = SEED_TEXT_OK
            var value = seed_u64_parse(_VP(unsafe_from_address=self.at)[unsafe_offset=k].text, code)
            if code != SEED_TEXT_OK:
                raise Error("ValueError: " + name + " must be in [0, 2**64)")
            return value
        if kind != SCHEMA_VALUE_INT:
            raise Error("TypeError: " + name + " must be an integer")
        var seed = Int(_VP(unsafe_from_address=self.at)[unsafe_offset=k].integer)
        if seed < 0:
            raise Error("ValueError: " + name + " must be in [0, 2**64)")
        return UInt64(seed)

    def value(self, k: Int) -> SchemaValue:
        """A copy of argument k, for a method whose value has a reader of its own (load_weights' names); NONE past the
        given count."""
        if k >= self.n:
            return SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
        return _VP(unsafe_from_address=self.at)[unsafe_offset=k].copy()

    def handle_of(self, k: Int) -> Int:
        """The state handle of an ESTIMATOR value (a Program, a BatchSource), 0 when none."""
        if self.kind(k) != SCHEMA_VALUE_ESTIMATOR:
            return 0
        ref v = _VP(unsafe_from_address=self.at)[unsafe_offset=k]
        if len(v.handles) == 0:
            return 0
        return Int(v.handles[0])

    def dict_number(self, k: Int, key: String, mut found: Bool) -> Float64:
        """The number under text key `key` of a DICT value (`found` False when absent)."""
        found = False
        if self.kind(k) != SCHEMA_VALUE_DICT:
            return 0.0
        ref v = _VP(unsafe_from_address=self.at)[unsafe_offset=k]
        for j in range(len(v.keys)):  # small-loop(a state dict's keys: a handful)
            if v.keys[j] == key:
                found = True
                return v.numbers[j]
        return 0.0


# ---------------------------------------------------------------- the array block (C54)


struct SessionArrays(ImplicitlyCopyable, Movable):
    """The method's array block, read in place from the C caller's words (core/member_abi.mojo appended words
    `arrays`, `array_count`, `array_ranks`, `array_shapes`, `array_dtypes`: borrowed for the call, never copied)."""
    var arrays: Int
    var count: Int
    var ranks: Int
    var shapes: Int
    var dtypes: Int
    # lane nn1b: the caller's array names (`call.array_keys`, `const char *const *`) of a method whose block is named
    # by the caller (load_weights' source='torch' mapping); 0 otherwise
    var keys: Int

    def __init__(out self, arrays: Int, count: Int, ranks: Int, shapes: Int, dtypes: Int):
        self.arrays = arrays
        self.count = count
        self.ranks = ranks
        self.shapes = shapes
        self.dtypes = dtypes
        self.keys = 0

    def given(self, i: Int) -> Bool:
        return i < self.count and self.arrays != 0 and _IP(unsafe_from_address=self.arrays)[unsafe_offset=i] != 0

    def extents(self, i: Int, what: String) raises -> List[Int]:
        """Lane w1341: the extents of array i as the caller gave them (none for a number without an axis), a host array's or
        a device array's: what a program mapped without axis_size reads its count of units from. The array's own admission
        (`input`, `device_input`, `own_slot`) judges everything else. Once an input of such a run."""
        if not self.given(i):
            raise Error("TypeError: " + what + " is required")
        var dims = List[Int]()
        if self.device(i):
            var d = _I64P(unsafe_from_address=_IP(unsafe_from_address=self.arrays)[unsafe_offset=i])
            for axis in range(max(0, min(Int(d[unsafe_offset=2]), 8))):  # small-loop(rank: at most eight axes)
                dims.append(Int(d[unsafe_offset=6 + axis]))
            return dims^
        var rank = Int(_I64P(unsafe_from_address=self.ranks)[unsafe_offset=i]) if self.ranks != 0 else 0
        if rank > 0 and (self.shapes == 0 or _IP(unsafe_from_address=self.shapes)[unsafe_offset=i] == 0):
            raise Error("ValueError: " + what + ": an array of rank " + String(rank) + " needs its shape")
        if rank > 0 and rank <= 8:
            var given = _I64P(unsafe_from_address=_IP(unsafe_from_address=self.shapes)[unsafe_offset=i])
            for axis in range(rank):  # small-loop(rank: at most eight axes)
                dims.append(Int(given[unsafe_offset=axis]))
        return dims^

    def input(self, i: Int, what: String, integer: Bool, keep_rank1: Bool = False) raises -> Tuple[CastIn, ShapeN]:
        """Array i as the session's input descriptor (bindings/autograd_program_pyapi_door.mojo `array_input`, the
        same refusals): rank at most 8, not empty, a dtype the session casts (float16 / bfloat16 / float32 /
        float64, int8 .. int64, uint8 / uint32; `integer`: ids, an integer dtype only), a rank-0 array a (1, 1)
        tensor and a rank-1 array one column; a rank-2 column-major array read through its strides; a column-major
        array of rank 3 or more refused as Python refuses a non-C-contiguous one.

        `keep_rank1` (lane w642, PyTorch alignment N5, defect 10): a rank-1 array keeps its shape (n,), as
        torch.tensor does (its matrix view one row of n, so it broadcasts as a row): the host arrays that become session
        tensors (Session.tensor / ids / state / upload, a program's inputs, decode states, VJP seeds). The fits'
        targets keep the one-column reading (a target per row). One compare per array, at admission."""
        if not self.given(i):
            raise Error("TypeError: " + what + " is required")
        var rank = Int(_I64P(unsafe_from_address=self.ranks)[unsafe_offset=i]) if self.ranks != 0 else 0
        if rank > 8:
            raise Error("ValueError: tensor rank must be at most 8")
        if rank < 0:
            raise Error("ValueError: " + what + ": rank must be >= 0")
        var word = Int(_I64P(unsafe_from_address=self.dtypes)[unsafe_offset=i])
        if (word & _LAYOUT_DEVICE) != 0:
            # lane forms-c: a device array is read by `device_input` only (a Program's plain run); one bit test of
            # the word read here anyway
            raise Error("TypeError: " + what + ": a device array is taken by a Program's run alone (every array of "
                        + "the run on the device, without optimize, dynamic shapes or profile); copy it to the host first")
        var code = word & MEMBER_DTYPE_MASK
        var column_major = (word & MEMBER_LAYOUT_COLUMN_MAJOR) != 0
        var dims = List[Int]()
        if rank > 0 and (self.shapes == 0 or _IP(unsafe_from_address=self.shapes)[unsafe_offset=i] == 0):
            raise Error("ValueError: " + what + ": an array of rank " + String(rank) + " needs its shape")
        var extents = _I64P(unsafe_from_address=_IP(unsafe_from_address=self.shapes)[unsafe_offset=i] if rank > 0 else 0)
        var size = 1
        if rank == 0:
            dims = [1, 1]
        elif rank == 1:
            if keep_rank1:
                dims = [Int(extents[unsafe_offset=0])]
            else:
                dims = [Int(extents[unsafe_offset=0]), 1]
            size = dims[0]
        else:
            for a in range(rank):  # small-loop(rank: at most eight axes): shape metadata
                dims.append(Int(extents[unsafe_offset=a]))
                size *= dims[a]
        if size == 0:
            raise Error("ValueError: input must not be empty")
        var kind = CAST_KIND_FLOAT
        var itemsize = 4
        if code == MEMBER_F32:
            kind = CAST_KIND_FLOAT
            itemsize = 4
        elif code == MEMBER_F64:
            kind = CAST_KIND_FLOAT
            itemsize = 8
        elif code == 6:  # MOJOLEARN_DTYPE_F16
            kind = CAST_KIND_FLOAT
            itemsize = 2
        elif code == MEMBER_BF16:
            kind = CAST_KIND_BFLOAT
            itemsize = 2
        elif code == MEMBER_I32:
            kind = CAST_KIND_SIGNED
            itemsize = 4
        elif code == MEMBER_I64:
            kind = CAST_KIND_SIGNED
            itemsize = 8
        elif code == 10:  # MOJOLEARN_DTYPE_I8
            kind = CAST_KIND_SIGNED
            itemsize = 1
        elif code == MEMBER_U8:
            kind = CAST_KIND_UNSIGNED
            itemsize = 1
        elif code == 9:  # MOJOLEARN_DTYPE_U32
            kind = CAST_KIND_UNSIGNED
            itemsize = 4
        else:
            raise Error("TypeError: " + what + ": unsupported dtype code " + String(code))
        if integer and kind != CAST_KIND_SIGNED and kind != CAST_KIND_UNSIGNED:
            raise Error("TypeError: program input holds ids and must be integers (an integer array)")
        var sh = ShapeN.of(dims)
        var s0 = sh.cols() * itemsize
        var s1 = itemsize
        if column_major and rank == 2:
            s0 = itemsize
            s1 = dims[0] * itemsize
        elif column_major and rank > 2:
            raise Error("ValueError: " + what + ": tensors above rank two must be C-contiguous")
        var src = CastIn(_IP(unsafe_from_address=self.arrays)[unsafe_offset=i], kind, itemsize, sh.rows(), sh.cols(), s0, s1)
        src.check(what)
        return (src, sh)

    def device(self, i: Int) -> Bool:
        """lane forms-c: array i is a caller's device array (MOJOLEARN_LAYOUT_DEVICE: a `mojolearn_device_array`
        descriptor at its address; capi `_array_check` admits it for a Program's run only)."""
        return self.given(i) and self.dtypes != 0 and (Int(_I64P(unsafe_from_address=self.dtypes)[unsafe_offset=i])
                                                       & _LAYOUT_DEVICE) != 0

    def device_input(self, i: Int, what: String, integer: Bool, keep_rank1: Bool = False) raises -> Tuple[CastIn, ShapeN]:
        # lane w642 (N5): `keep_rank1` as `input`'s: a program's rank-1 device input keeps (n,), its element stride the
        # descriptor's word 14 (one row of n)
        """lane forms-c (ABI 15; capi/mojolearn_core.h MOJOLEARN_LAYOUT_DEVICE): array i, a device array the CALLER
        owns, as a session input descriptor whose address is on the device (autograd/program_device_execution.mojo
        reads it device to device, the old door's device route of ImportedProgram.run_torch: no host copy). Taken when
        it is on THIS library's device (its vendor, device 0: the library runs on its first visible device), else
        refused in words; its dtypes and shape as `input` takes them (the same session shape: a rank-0 array (1, 1), a
        rank-1 array one column); its strides any at rank 2 (the device cast reads them) and C order above."""
        var d = _I64P(unsafe_from_address=_IP(unsafe_from_address=self.arrays)[unsafe_offset=i])
        var address = Int(d[unsafe_offset=0])
        var code = Int(d[unsafe_offset=1])
        var rank = Int(d[unsafe_offset=2])
        var vendor = Int(d[unsafe_offset=3])
        var ordinal = Int(d[unsafe_offset=4])
        # (lane w701a: the test of word 5, ABI 15's stream word, deleted: the record is the core's own since lane w691
        # (core/dlpack_in.mojo `dlpack_describe`), and the word is its read-only mark, which a reader does not ask)
        var word = Int(_I64P(unsafe_from_address=self.dtypes)[unsafe_offset=i])
        if code != (word & MEMBER_DTYPE_MASK):
            raise Error("ValueError: " + what + ": the device array's dtype " + String(code)
                        + " differs from its dtype word " + String(word & MEMBER_DTYPE_MASK))
        device_array_check(what, vendor, ordinal)  # (lane w701a: the one rule, shared with the functions)
        if rank < 0 or rank > 8:
            raise Error("ValueError: tensor rank must be at most 8")
        if address == 0:
            raise Error("ValueError: " + what + ": a device array's address is NULL")
        var kind = CAST_KIND_FLOAT
        var itemsize = 4
        if code == MEMBER_F32:
            itemsize = 4
        elif code == MEMBER_F64:
            itemsize = 8
        elif code == 6:  # MOJOLEARN_DTYPE_F16
            itemsize = 2
        elif code == MEMBER_BF16:
            kind = CAST_KIND_BFLOAT
            itemsize = 2
        elif code == MEMBER_I32:
            kind = CAST_KIND_SIGNED
            itemsize = 4
        elif code == MEMBER_I64:
            kind = CAST_KIND_SIGNED
            itemsize = 8
        elif code == 10:  # MOJOLEARN_DTYPE_I8
            kind = CAST_KIND_SIGNED
            itemsize = 1
        elif code == MEMBER_U8:
            kind = CAST_KIND_UNSIGNED
            itemsize = 1
        elif code == 9:  # MOJOLEARN_DTYPE_U32
            kind = CAST_KIND_UNSIGNED
            itemsize = 4
        else:
            raise Error("TypeError: " + what + ": unsupported dtype code " + String(code))
        if integer and kind != CAST_KIND_SIGNED and kind != CAST_KIND_UNSIGNED:
            raise Error("TypeError: program input holds ids and must be integers (an integer array)")
        # the session shape (as `input`), and the byte strides the descriptor states (words 14 .. 21)
        var dims = List[Int]()
        var size = 1
        if rank == 0:
            dims = [1, 1]
        elif rank == 1:
            if keep_rank1:
                dims = [Int(d[unsafe_offset=6])]
            else:
                dims = [Int(d[unsafe_offset=6]), 1]
            size = dims[0]
        else:
            for a in range(rank):  # small-loop(rank: at most eight axes): shape metadata
                dims.append(Int(d[unsafe_offset=6 + a]))
                size *= dims[a]
        if size == 0:
            raise Error("ValueError: input must not be empty")
        var sh = ShapeN.of(dims)
        var s0 = sh.cols() * itemsize
        var s1 = itemsize
        if rank == 1 and keep_rank1:
            s1 = Int(d[unsafe_offset=14])
        elif rank == 1:
            s0 = Int(d[unsafe_offset=14])
        elif rank == 2:
            s0 = Int(d[unsafe_offset=14])
            s1 = Int(d[unsafe_offset=15])
        elif rank > 2:
            var step = itemsize
            for a in range(rank - 1, -1, -1):  # small-loop(rank: at most eight axes): C order check
                if Int(d[unsafe_offset=6 + a]) > 1 and Int(d[unsafe_offset=14 + a]) != step:
                    raise Error("ValueError: " + what + ": a device array above rank two must be C-contiguous "
                                + "(.contiguous())")
                step *= Int(d[unsafe_offset=6 + a])
        var src = CastIn(address, kind, itemsize, sh.rows(), sh.cols(), s0, s1)
        src.check(what)
        return (src, sh)

    # lane w1252 begin: THE LIBRARY'S OWN LEND (core/device_array_rule.mojo DEVICE_ARRAY_OWN beside the device bit): words
    # another part of the library keeps where this session runs, given to a Program's run or VJP as the record
    # `device_lend_record` makes (a solver's pending point, the row its answer belongs in: usermodel/replay.mojo). It
    # never comes from a caller (core/dlpack_in.mojo holds a caller's tensor to the DLPack word), so no vendor is
    # asked, on a GPU library or the CPU one, where the words are host words. `device_input` is a caller's tensor's.
    def own(self, i: Int) -> Bool:
        """Array i is one the library lends where it lies. One bit test of a call given a device array."""
        return self.given(i) and self.dtypes != 0 and (
            Int(_I64P(unsafe_from_address=self.dtypes)[unsafe_offset=i]) & (_LAYOUT_DEVICE | DEVICE_ARRAY_OWN)
        ) == (_LAYOUT_DEVICE | DEVICE_ARRAY_OWN)

    def own_slot(self, i: Int, what: String) raises -> Tuple[Int, Int, Int]:
        """Array i, the library's own lend, as (its address, the 4-byte words of its lender's buffer before it, its
        count): float32 words in C order. Word 4 of the record, the ordinal of a caller's tensor, holds the words before
        it (0 for an array that begins its buffer, as every lend before this one). Once an array of a call."""
        if not self.own(i):
            raise Error("TypeError: " + what + ": a call on the library's own slots is given every array as one (a "
                        + "host array or a caller's device tensor stands among them)")
        var d = _I64P(unsafe_from_address=_IP(unsafe_from_address=self.arrays)[unsafe_offset=i])
        var rank = Int(d[unsafe_offset=2])
        if Int(d[unsafe_offset=1]) != MEMBER_F32:
            raise Error("TypeError: " + what + ": a lent slot holds float32 values; its record says dtype code "
                        + String(Int(d[unsafe_offset=1])))
        if rank < 0 or rank > 8:
            raise Error("ValueError: tensor rank must be at most 8")
        if Int(d[unsafe_offset=0]) == 0 or Int(d[unsafe_offset=4]) < 0:
            raise Error("ValueError: " + what + ": a lent slot's address is NULL, or it begins before its buffer")
        var count = 1
        for axis in range(rank):  # small-loop(rank: at most eight axes): shape metadata
            if Int(d[unsafe_offset=6 + axis]) < 0:
                raise Error("ValueError: " + what + ": extent " + String(axis) + " of a lent slot is below 0")
            count *= Int(d[unsafe_offset=6 + axis])
        return (Int(d[unsafe_offset=0]), Int(d[unsafe_offset=4]), count)

    def own_repeat(self, i: Int, what: String) raises -> Tuple[Int, Int, Int]:
        """Audit w1252a: how often the lent slot i is taken in this call, as (the count, the 4-byte words from one
        taking to the next, the words from one answer to the next): a VJP's seed read `count` times for `count` products
        with J^T on one recorded replay (autograd/program_slots.mojo). Bit OWN_REPEATS of the record's word 5, then its
        words 20, 21 and 19, which a record of rank 5 or less does not use for its strides. (1, 0, 0) for every other
        record: one bit test a VJP on lent slots."""
        var d = _I64P(unsafe_from_address=_IP(unsafe_from_address=self.arrays)[unsafe_offset=i])
        if (Int(d[unsafe_offset=5]) & OWN_REPEATS) == 0:
            return (1, 0, 0)
        if Int(d[unsafe_offset=2]) > 5 or Int(d[unsafe_offset=20]) < 1:
            raise Error("ValueError: " + what + ": a lent slot taken more than once has rank 5 or less and a count of "
                        + "1 or more")
        return (Int(d[unsafe_offset=20]), Int(d[unsafe_offset=21]), Int(d[unsafe_offset=19]))

    def own_product(self, i: Int) -> Int:
        """Lane w1261: whether the lent slot i, a VJP's seed, says that the call asks products with J and not with J^T
        (bit OWN_PUSHES of its record's word 5), or (lane w1401) products with the second derivative (OWN_SECOND): the
        two bits, 0 for a VJP. One masked test a VJP on lent slots, as the one bit's was. Lane w1418: OWN_WEIGHTS in the
        same mask (a product of the weighed output, `own_weights`): the same one test, of three bits."""
        var d = _I64P(unsafe_from_address=_IP(unsafe_from_address=self.arrays)[unsafe_offset=i])
        return Int(d[unsafe_offset=5]) & (OWN_PUSHES | OWN_SECOND | OWN_WEIGHTS)

    def own_weights(self, i: Int, what: String) raises -> Tuple[Int, Int, Int]:
        """Lane w1418: the weights the record of the lent slot i, a VJP's seed that carries OWN_WEIGHTS, names, as (their
        address, the 4-byte words of their lender's buffer before them, their count): float32 words (OWN_WEIGHTS's note).
        Asked once a call that carries the bit; no other call reads these words."""
        var d = _I64P(unsafe_from_address=_IP(unsafe_from_address=self.arrays)[unsafe_offset=i])
        var address = Int(d[unsafe_offset=OWN_WEIGHTS_AT])
        var before = Int(d[unsafe_offset=OWN_WEIGHTS_AT + 1])
        var count = Int(d[unsafe_offset=OWN_WEIGHTS_AT + 2])
        if Int(d[unsafe_offset=2]) > 5 or address == 0 or before < 0 or count < 1:
            raise Error("ValueError: " + what + ": a lent slot that names the weights of a program's output has rank 5 or "
                        + "less, and the weights an address, a place in their buffer and a count of 1 or more")
        return (address, before, count)

    def own_form(self, i: Int) -> Int:
        """Lane w1261: the bits OWN_CONTRACT and OWN_NEGATED of the lent slot i, a VJP's seed (0 for a plain VJP). One
        word read a VJP on lent slots."""
        var d = _I64P(unsafe_from_address=_IP(unsafe_from_address=self.arrays)[unsafe_offset=i])
        return Int(d[unsafe_offset=5]) & (OWN_CONTRACT | OWN_NEGATED)
    # lane w1252 end


# ---------------------------------------------------------------- the outputs (C55)


struct SessionSink(Movable):
    """Where a method's outputs go: the caller's dst block (core/member_abi.mojo appended words `dsts`,
    `dst_count`, `dst_ranks`, `dst_shapes`, `dst_dtypes`) for tensor ids, ints and arrays the caller sized, the
    RESULT list (`result_sink`: the caller's `List[ResultArray]`) for data-sized outputs and outputs the caller gave
    no dst for, and `value` for a scalar."""
    var dsts: Int
    var dst_count: Int
    var dst_ranks: Int
    var dst_shapes: Int
    var dst_dtypes: Int
    var results: Int
    var value: Float64
    var out_state: Int
    var out_state_kind: Int
    # lane nn1b: the second and later NEW states of one call (load_control's condition and otherwise): the address of
    # `more_count` [kind, member handle] int64 pairs the member keeps alive past the call, 0 none (`call.out_states`,
    # WIRING W1)
    var more_states: Int
    var more_count: Int

    def __init__(out self, dsts: Int, dst_count: Int, dst_ranks: Int, dst_shapes: Int, dst_dtypes: Int,
                 results: Int):
        self.dsts = dsts
        self.dst_count = dst_count
        self.dst_ranks = dst_ranks
        self.dst_shapes = dst_shapes
        self.dst_dtypes = dst_dtypes
        self.results = results
        self.value = 0.0
        self.out_state = 0
        self.out_state_kind = -1
        self.more_states = 0
        self.more_count = 0

    def dst(self, k: Int) -> Int:
        """The caller's dst k (0: not given; k < 0 is "no dst, a RESULT field": owned_program_member's
        `put_int(-1, ...)`)."""
        # k < 0 is refused before the read: `put_int(-1, "bytes", ...)` (Program.save) with a caller's dst block read
        # the word BEFORE the block (`dsts[-1]`), heap bytes another allocation left, and wrote the int through them
        # (the segfault of parity_a_program_check_suite in CPU job cpc1-0008, only when that word happened to be
        # non-zero).
        if k < 0 or k >= self.dst_count or self.dsts == 0:
            return 0
        return _IP(unsafe_from_address=self.dsts)[unsafe_offset=k]

    def dst_dtype(self, k: Int) -> Int:
        return Int(_I64P(unsafe_from_address=self.dst_dtypes)[unsafe_offset=k]) if self.dst_dtypes != 0 else MEMBER_I64

    def put_int(self, k: Int, name: String, v: Int) raises:
        """An int64 output (a tensor id, an optimizer id, a count): into dst k (int64, or float64 as Python's int
        read as a double), else a rank-0 RESULT field `name`."""
        var at = self.dst(k)
        if at != 0:
            var dtype = self.dst_dtype(k) & MEMBER_DTYPE_MASK
            if dtype == MEMBER_I64:
                _I64P(unsafe_from_address=at)[unsafe_offset=0] = Int64(v)
                return
            if dtype == MEMBER_F64:
                _F64P(unsafe_from_address=at)[unsafe_offset=0] = Float64(v)
                return
            raise Error("TypeError: mojolearn core: the output " + name + " is an int64 (a tensor id); its dst dtype "
                + "is MOJOLEARN_DTYPE_I64 or _F64, got " + String(dtype))
        var words: List[Int64] = [Int64(v)]
        self.put_int64s(name, words, 0)

    def put_int64s(self, name: String, values: List[Int64], rank: Int) raises:
        """A RESULT field of int64 values: rank 0 (one value) or 1 (a vector)."""
        if self.results == 0:
            return
        var data = List[UInt8](length=8 * len(values), fill=0)
        var dst = _I64P(unsafe_from_address=Int(data.unsafe_ptr()))
        for j in range(len(values)):  # small-loop(the ids of one output: a handful)
            dst[unsafe_offset=j] = values[j]
        var field = ResultArray(name.copy(), MEMBER_I64, rank, 1 if rank == 0 else len(values), 0, data^)
        _RESULTS(unsafe_from_address=self.results)[].append(field^)

    def put_ids(self, name: String, ids: List[Int]) raises:
        """A "tensors" output (several ids, C55): a RESULT int64 vector `name`."""
        var words = List[Int64](capacity=len(ids))
        for j in range(len(ids)):  # small-loop(the ids of one output)
            words.append(Int64(ids[j]))
        self.put_int64s(name, words, 1)

    def put_f64(self, name: String, v: Float64) raises:
        """A float RESULT field (rank 0)."""
        if self.results == 0:
            return
        var data = List[UInt8](length=8, fill=0)
        _F64P(unsafe_from_address=Int(data.unsafe_ptr()))[unsafe_offset=0] = v
        var field = ResultArray(name.copy(), MEMBER_F64, 0, 1, 0, data^)
        _RESULTS(unsafe_from_address=self.results)[].append(field^)

    def put_text(self, name: String, text: String) raises:
        """A TEXT RESULT field (its bytes and one NUL)."""
        if self.results == 0:
            return
        var data = List[UInt8](capacity=text.byte_length() + 1)
        var bytes = text.as_bytes()
        for j in range(len(bytes)):  # small-loop(the bytes of one report text, once per call)
            data.append(bytes[j])
        data.append(0)
        var field = ResultArray(name.copy(), 5, 1, 1, 0, data^)  # MOJOLEARN_DTYPE_TEXT 5
        _RESULTS(unsafe_from_address=self.results)[].append(field^)

    def put_field(self, var field: ResultArray) raises:
        if self.results == 0:
            return
        _RESULTS(unsafe_from_address=self.results)[].append(field^)


@always_inline
def session_h(a: SessionArgs, k: Int, what: String = "handle") raises -> Int:
    """A tensor id (C52): `_int(args[k], what, 1)`."""
    return a.integer(k, what, 1)


def _like_rank_constant[E: Exec & Movable & Deinitable](mut s: OpsSession[E], x: Int, v: Float32) raises -> Int:
    """lane w647 (PyTorch alignment row 14): the constant v as a tensor of x's rank with every axis 1, so it broadcasts
    against x without raising x's rank (at least one axis). Once per call, for the torch keywords below."""
    var r = s.shape_nd(x).ndim
    var ones = List[Int](length=r if r > 0 else 1, fill=1)
    var no_h = List[Int]()
    var f: List[Float32] = [v]
    return s.op(30, no_h, ones, f)


def _number_operand[E: Exec & Movable & Deinitable](mut s: OpsSession[E], x: Int, value: Float64) raises -> Int:
    """lane w1453 (lane w1451's task 1): A NUMBER GIVEN AS THE `other` OF A BINARY OPERATION (torch.add(x, 2.0)): the
    constant `value` as a tensor of x's rank with every axis 1, so that it broadcasts against x and the answer has x's
    shape (one axis for a tensor without an axis: `full` makes no tensor without one; `_with_number` takes the axis off
    the answer). `full`'s own operation, its float64 number kept for a captured program where float32 does not hold
    it (`op_literal`), as Session.full keeps it. Once a call that gives a number; a call that gives a tensor pays the
    one kind read that tells the two apart."""
    var r = s.shape_nd(x).ndim
    var ones = List[Int](length=r if r > 0 else 1, fill=1)
    var no_h = List[Int]()
    var f: List[Float32] = [Float32(value)]
    return s.op_literal(30, no_h, ones, f, value)


def _with_number[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], code: Int, x: Int, y: Int, ints: List[Int],
) raises -> Int:
    """x `code` y for the constant y that `_number_operand` made beside x: the operation's own body (the words an
    adapter got by making the constant itself: `full`, then the operation), the answer IN x'S SHAPE FOR EVERY RANK (of
    a tensor without an axis: the one-axis answer viewed without it, a reshape, no launch), and the constant's handle
    given back, as the adapter's own temporary was when it went out of use. Once a call that gives a number."""
    var hs: List[Int] = [x, y]
    var made = s.op(code, hs, ints, List[Float32]())
    if s.shape_nd(x).ndim == 0:
        var whole: List[Int] = [made]
        var no_axis: List[Int] = [0]
        var viewed = s.op(33, whole, no_axis, List[Float32]())
        s.free(made)
        made = viewed
    s.free(y)
    return made


def _w647_op[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], code: Int, x: Int, y: Int, f: Float32, has_f: Bool,
) raises -> Int:
    """lane w647: one session operation on x (and y when it is not 0) with at most one float word, for the torch
    keywords' compositions below (once per call; each the operation's own body)."""
    var hs: List[Int] = [x]
    if y != 0:
        hs.append(y)
    var fs = List[Float32]()
    if has_f:
        fs.append(f)
    return s.op(code, hs, List[Int](), fs)


# lane w642 (N5, defect 15): Session.equal, torch.equal's one truth value, in the tensor-op library's query range
# (autograd_ops_frontend_run.mojo _SOP_TNS_FIRST 1400 .. _SOP_TNS_LAST 1439; 1430 the first free)
comptime _SOP_TNS_EQUAL_ALL = 1430

# lane w642 (N4): torch's default eps of F.rms_norm for float32 input, torch.finfo(torch.float32).eps = 2**-23
comptime _FLOAT32_EPS = Float32(1.1920928955078125e-07)


def _normalized_features(a: SessionArgs, k: Int, name: String) raises -> Int:
    """lane w642 (PyTorch alignment N4): torch's normalized_shape of layer_norm / rms_norm, an int or a list of one
    int (the last axis, the one axis the bodies normalize over); a longer list is refused in words. Once per call."""
    if a.is_int(k):
        return a.integer(k, "normalized_shape", 1)
    if not a.is_list(k):
        raise Error("TypeError: " + name + ": normalized_shape must be an int or a list of one int")
    if a.count(k) != 1:
        raise Error("ValueError: " + name + ": normalized_shape lists " + String(a.count(k)) + " axes; normalizing "
                    + "over more than the last axis is not supported (reshape so the normalized axes are one)")
    return a.item(k, 0, "normalized_shape", 1)


def _norm_affine[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], a: SessionArgs, k: Int, what: String, features: Int, fill: Float32,
) raises -> Int:
    """lane w642 (N4): the weight / bias tensor of slot k, or, when the caller gave None (torch's default), a new
    constant (1, features) tensor of `fill` (ones for a weight, zeros for a bias). The constant is made only for a
    caller who leaves the tensor out; one given tensor costs one kind read, as before."""
    if not a.nil(k):
        return a.integer(k, what, 1)
    var no_handles = List[Int]()
    var shape: List[Int] = [1, features]
    var value: List[Float32] = [fill]
    return s.op(30, no_handles, shape, value)


def session_take_flat[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], x: Int, index: Int, var index_words: List[Int], index_dims: List[Int],
) raises -> Int:
    """lane w642 (PyTorch alignment N5, defect 13): torch.take(input, index): input read FLAT, the result index's
    shape. One free flatten view of x, the take launch along its one axis (the ids an ids() tensor `index`, or with
    `index` 0 the caller's id array described by `index_words`, its option word set to axis 0 here), one free view
    to index's shape. The axis form is Session.index_select (tensor_ops.mojo tns_index_select, the same launch)."""
    var no_fs = List[Float32]()
    var xs: List[Int] = [x]
    var flat_words: List[Int] = [1, 0, -1]
    var flat = s.op(OPS_RESHAPE_N, xs, flat_words, no_fs)
    var y: Int
    if index > 0:
        var hs: List[Int] = [flat, index]
        var axis0: List[Int] = [0]
        y = s.op(OPS_TAKE, hs, axis0, no_fs)
    else:
        index_words[len(index_words) - 1] = 0
        var hs: List[Int] = [flat]
        y = s.op(OPS_TAKE, hs, index_words, no_fs)
    var shape: List[Int] = [0]
    for k in range(len(index_dims)):  # small-loop(index's rank: at most eight axes): shape metadata
        shape.append(index_dims[k])
    if len(index_dims) == 0:
        return y
    var ys: List[Int] = [y]
    return s.op(OPS_RESHAPE_N, ys, shape, no_fs)


def session_embedding_options(a: SessionArgs, mut ints: List[Int], mut fs: List[Float32], sparse_at: Int = 6) raises:
    """torch's options of Session.embedding (finals 3 max_norm, 4 norm_type, 5 scale_grad_by_freq, 6 sparse; sparse at
    `sparse_at` in Session.embedding_bag's) as the
    operation's further words: [scale_grad_by_freq, sparse] after `ints`, [max_norm, norm_type] into `fs`; a call with
    none of them adds nothing. norm_type is read only with max_norm, as torch reads it. Three kind reads, once per
    call, by both forms of the ids (the array form in autograd/session_member.mojo and the tensor form in
    `session_eager`)."""
    if not a.nil(3):
        var max_norm = a.f32(3, "max_norm")
        if not (max_norm > Float32(0.0)) or max_norm - max_norm != Float32(0.0):
            raise Error("ValueError: embedding: max_norm must be a positive finite number or None")
        var norm_type = Float32(2.0) if a.nil(4) else a.f32(4, "norm_type")
        if norm_type != norm_type:
            raise Error("ValueError: embedding: norm_type must be a number (the p of the p-norm), not NaN")
        fs.append(max_norm)
        fs.append(norm_type)
    if a.truthy(5) or a.truthy(sparse_at):
        ints.append(1 if a.truthy(5) else 0)
        ints.append(1 if a.truthy(sparse_at) else 0)


def session_embedding_bag[E: Exec & Movable & Deinitable](mut s: OpsSession[E], a: SessionArgs) raises -> Int:
    """Session.embedding_bag, torch.nn.functional.embedding_bag: finals 0 input, 1 weight, 2 offsets, 3 max_norm, 4
    norm_type, 5 scale_grad_by_freq, 6 mode, 7 sparse, 8 per_sample_weights, 9 include_last_offset, 10 padding_idx. The
    rows of the table picked by the ids (the embedding, code 32), each times its weight, reduced bag by bag (the segment
    reductions, over the bags code 187 gives): existing operations, so a recording session, a program and their backward
    hold what they hold of those. The positions in no bag (the padding row's, those past the last bag) are reduced into
    one more segment, which is cut off: they reach no result and take no gradient."""
    if not a.is_text(6):
        raise Error("ValueError: mode has to be one of sum, mean or max")
    var word = a.text(6)
    var mode = 0 if word == "sum" else (1 if word == "mean" else (2 if word == "max" else -1))
    if mode < 0:
        raise Error("ValueError: mode has to be one of sum, mean or max")
    if mode == 2 and a.truthy(5):
        raise Error("ValueError: max mode does not support scaling the gradient by the frequency")
    if mode == 2 and a.truthy(7):
        raise Error("ValueError: max mode does not support sparse weights")
    if mode != 0 and not a.nil(8):
        raise Error("NotImplementedError: embedding_bag: per_sample_weights was not None. per_sample_weights is only "
                    + "supported for mode='sum' (got mode='" + word + "')")
    var input = a.integer(0, "input", 1)
    var table = a.integer(1, "weight", 1)
    var shape = s.shape_nd(input)
    var table_shape = s.shape_nd(table)
    if table_shape.ndim != 2:
        raise Error("ValueError: weight has to be a 2D Tensor, but got Tensor of dimension " + String(table_shape.ndim))
    if shape.ndim != 1 and shape.ndim != 2:
        raise Error("ValueError: input has to be 1D or 2D Tensor, but got Tensor of dimension " + String(shape.ndim))
    var bag_hs: List[Int] = [input]
    var n_offsets = 0
    if shape.ndim == 2:
        if not a.nil(2):
            raise Error("ValueError: if input is 2D, then offsets has to be None, as input is treated is a mini-batch of "
                        + "fixed length sequences")
    else:
        if a.nil(2):
            raise Error("ValueError: offsets has to be a 1D Tensor but got None")
        var offsets = a.integer(2, "offsets", 1)
        if s.shape_nd(offsets).ndim != 1:
            raise Error("ValueError: offsets has to be a 1D Tensor")
        n_offsets = s.shape_nd(offsets).count()
        bag_hs.append(offsets)
    var padding = -1
    if not a.nil(10):
        padding = a.integer(10, "padding_idx")
        if padding < -table_shape.d[0] or padding >= table_shape.d[0]:
            raise Error("ValueError: padding_idx must be within the number of embeddings")
        if padding < 0:
            padding += table_shape.d[0]
    var last = a.truthy(9)
    var bags = sox_bag_count(shape, n_offsets, last)
    var positions = shape.count()
    var no_fs = List[Float32]()
    var weights = 0
    if not a.nil(8):
        weights = a.integer(8, "per_sample_weights", 1)
        if not same_shape(s.shape_nd(weights), shape):
            raise Error("ValueError: embedding_bag: If per_sample_weights (" + shape_text(s.shape_nd(weights))
                        + ") is not None, then it must have the same shape as the input (" + shape_text(shape) + ")")
    # the bags first: wrong offsets are refused before max_norm moves the table
    var bag_words: List[Int] = [padding, 1 if last else 0]
    var bag_of = s.op(OPS_BAG_IDS, bag_hs, bag_words, no_fs)
    var row_hs: List[Int] = [table, input]
    var row_words: List[Int] = [padding]
    var row_fs = List[Float32]()
    session_embedding_options(a, row_words, row_fs, 7)
    var rows = s.op(OPS_EMBEDDING, row_hs, row_words, row_fs)
    if weights != 0:
        var column_hs: List[Int] = [weights]
        var column_words: List[Int] = [0, positions, 1]
        var scaled_hs: List[Int] = [rows, s.op(OPS_RESHAPE_N, column_hs, column_words, no_fs)]
        rows = s.op(OPS_MUL, scaled_hs, List[Int](), no_fs)
    var reduce_hs: List[Int] = [rows, bag_of]
    var reduce_words: List[Int] = [bags + 1]
    var reduced = s.op(OPS_SEGMENT_SUM + mode, reduce_hs, reduce_words, no_fs)
    var cut_hs: List[Int] = [reduced]
    var cut_words: List[Int] = [0, 0, 0, bags, 1]  # the first piece of a split of the rows into (bags, 1)
    return s.op(OPS_NARROW, cut_hs, cut_words, no_fs)


def _attention_dropped[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], hs: List[Int], ints: List[Int], fs: List[Float32], p: Float32,
) raises -> Int:
    """Session.attention with dropout_p (lane w1415), torch's scaled_dot_product_attention: dropout(softmax(...)) @ value.
    `hs`, `ints` and `fs` are the words of the attention operation (122). Existing operations, so that a recording
    session, a program, its replays and their backward hold what they hold of those: the weights are the attention over
    the identity matrix, then the dropout of the Session's next draw (`SessionArgs.draw_words`' unseeded form; the torch
    function takes no seed), then the product with the value. Once per call, and only for a call that drops."""
    var ks = s.shape_nd(hs[1])
    var vs = s.shape_nd(hs[2])
    var qs = s.shape_nd(hs[0])
    var nd = ks.ndim
    var fits = (nd == 3 or nd == 4) and vs.ndim == nd and qs.ndim == nd
    if fits:
        for u in range(nd - 1):  # small-loop(two or three axes): shape metadata
            fits = fits and vs.d[u] == ks.d[u]
    if not fits:
        return s.op(122, hs, ints, fs)  # shapes that do not fit: the operation's own refusal
    var no_fs = List[Float32]()
    var length = ks.d[nd - 2]
    var square = List[Int](capacity=nd)
    for u in range(nd - 1):  # small-loop(two or three axes): shape metadata
        square.append(ks.d[u])
    square.append(length)
    var one: List[Int] = [tns_eye(s, length, length)]
    var weight_hs = hs.copy()
    weight_hs[2] = s.op(OPS_EXPAND, one, square, no_fs)
    var weights = s.op(122, weight_hs, ints, fs)
    var drop_hs: List[Int] = [weights]
    var drop_words: List[Int] = [s.draws & 0xffffffff, SESSION_DRAW_SEED_HIGH + (s.draws >> 32), 0]
    s.draws += 1
    var drop_fs: List[Float32] = [p]
    var kept = s.op(OPS_DROPOUT, drop_hs, drop_words, drop_fs)
    var grouped = nd == 4 and qs.d[1] != ks.d[1]
    if grouped:
        # each key/value head's query heads stand together (autograd/nn_qkv.mojo qkv_attention): one longer head
        var kept_hs: List[Int] = [kept]
        var longer: List[Int] = [0, ks.d[0], ks.d[1], qs.d[1] // ks.d[1] * qs.d[2], length]
        kept = s.op(OPS_RESHAPE_N, kept_hs, longer, no_fs)
    var product_hs: List[Int] = [kept, hs[2]]
    var result = s.op(OPS_MATMUL, product_hs, List[Int](), no_fs)
    if not grouped:
        return result
    var result_hs: List[Int] = [result]
    var heads: List[Int] = [0, qs.d[0], qs.d[1], qs.d[2], vs.d[3]]
    return s.op(OPS_RESHAPE_N, result_hs, heads, no_fs)


# ---------------------------------------------------------------- the door's word helpers, moved


def _pool_axes(a: SessionArgs, k: Int, n: Int, name: String, low: Int) raises -> List[Int]:
    """`_pool_axes` (ops door:140): one int for every axis, or n ints."""
    if a.is_int(k):
        return List[Int](length=n, fill=a.integer(k, name, low))
    var count = 0
    try:
        count = a.count(k)
    except problem:
        raise Error("TypeError: " + name + " must be an integer or a tuple of " + String(n) + " integers")
    if count != n:
        raise Error("ValueError: " + name + " must be an integer or a tuple of " + String(n) + " integers, got "
                    + String(count) + " values")
    var out = List[Int](capacity=n)
    for j in range(n):  # small-loop(at most three pooled axes): public metadata
        out.append(a.item(k, j, name, low))
    return out^


def _pool_words(a: SessionArgs, n: Int, is_max: Bool) raises -> List[Int]:
    """`_pool_words` (ops door:159): max (x, kernel_size, stride, padding, dilation, ceil_mode, return_indices);
    avg (x, kernel_size, stride, padding, ceil_mode, count_include_pad[, divisor_override])."""
    var words = _pool_axes(a, 1, n, "kernel_size", 1)
    if a.nil(2):
        _append(words, words.copy())  # stride None: PyTorch's default, the window
    else:
        _append(words, _pool_axes(a, 2, n, "stride", 1))
    _append(words, _pool_axes(a, 3, n, "padding", 0))
    if is_max:
        # return_indices (6) is read by the caller (_pool_with_indices); the words are the pool's either way
        _append(words, _pool_axes(a, 4, n, "dilation", 1))
        words.append(Int(a.truthy(5)))
    else:
        words.append(Int(a.truthy(4)))
        words.append(Int(a.truthy(5)))
        if n > 1:
            words.append(0 if a.nil(6) else a.integer(6, "divisor_override", 1))
    return words^


def _pool2d_plain(w: List[Int], is_max: Bool) -> Bool:
    """`_pool2d_plain` (ops door:183)."""
    if w[0] != w[1] or w[2] != w[3] or w[4] != 0 or w[5] != 0:
        return False
    if is_max:
        return w[6] == 1 and w[7] == 1 and w[8] == 0
    return w[6] == 0 and w[8] == 0


def _pool2d_plain_args(a: SessionArgs, is_max: Bool) raises -> Bool:
    """`_pool2d_plain_args` (ops door:193): the plain call decided from the arguments alone."""
    if not a.is_int(1) or not (a.nil(2) or a.is_int(2)) or not a.is_int(3):
        return False
    if a.integer(3, "padding", 0) != 0:
        return False
    if is_max:
        if not a.is_int(4):
            return False
        return a.integer(4, "dilation", 1) == 1 and not a.truthy(5) and not a.truthy(6)
    return not a.truthy(4) and a.nil(6)


def _adaptive_sizes(a: SessionArgs, k: Int, n: Int) raises -> List[Int]:
    """`_adaptive_sizes` (ops door:210): an int, or n entries each an int or None (0: keep the input's size). A C
    caller writes None inside the list as -1 (a NUMBERS value cannot hold None); -1 is no size Python takes."""
    if a.is_int(k):
        return List[Int](length=n, fill=a.integer(k, "output_size", 1))
    var count = 0
    try:
        count = a.count(k)
    except problem:
        raise Error("TypeError: output_size must be an integer or a tuple of " + String(n) + " integers or None")
    if count != n:
        raise Error("ValueError: output_size must be an integer or a tuple of " + String(n)
                    + " integers or None, got " + String(count) + " values")
    var out = List[Int](capacity=n)
    for j in range(n):  # small-loop(at most three output sizes): public metadata
        var v = a.item(k, j, "output_size")
        if v == -1:
            out.append(0)
        elif v < 1:
            raise Error("ValueError: output_size must be >= 1")
        else:
            out.append(v)
    return out^


def _conv_axes(a: SessionArgs, k: Int, n: Int, name: String, what: String, low: Int) raises -> List[Int]:
    """`_conv_axes` (ops door:433)."""
    if a.is_int(k):
        return List[Int](length=n, fill=a.integer(k, name, low))
    if a.is_text(k):
        raise Error("ValueError: " + what + ": " + name + " must be an integer or a tuple of " + String(n)
                    + " integers")
    if not a.is_list(k):
        raise Error("TypeError: " + name + " must be an integer or a tuple of integers")
    var words = a.ints(k, name, low)
    if len(words) != n:
        raise Error("ValueError: " + what + ": " + name + " must be an integer or a tuple of " + String(n)
                    + " integers, got " + String(len(words)) + " values")
    return words^


def _conv_padding(a: SessionArgs, k: Int, n: Int, what: String, weight: ShapeN, stride: List[Int],
                  dilation: List[Int]) raises -> List[Int]:
    """`_conv_padding` (ops door:451): an int, n ints, 'valid' or 'same'."""
    if a.is_text(k):
        var word = a.text(k)
        if word == "valid":
            return List[Int](length=n, fill=0)
        if word != "same":
            raise Error("ValueError: " + what + ": padding must be an integer, a tuple of integers, 'valid' or 'same'")
        return session_conv_same_padding(n, what, weight, stride, dilation)
    return _conv_axes(a, k, n, "padding", what, 0)


def _conv_words(a: SessionArgs, n: Int, what: String, weight: ShapeN) raises -> List[Int]:
    """`_conv_words` (ops door:467): (x, weight, bias, stride, padding, dilation, groups) -> [stride * n,
    padding * n, dilation * n, groups]."""
    var stride = _conv_axes(a, 3, n, "stride", what, 1)
    var dilation = _conv_axes(a, 5, n, "dilation", what, 1)
    var padding = _conv_padding(a, 4, n, what, weight, stride, dilation)
    var words = List[Int](capacity=3 * n + 1)
    words.extend(stride^)
    words.extend(padding^)
    words.extend(dilation^)
    words.append(a.integer(6, "groups", 1))
    return words^


def _conv_transpose_words(a: SessionArgs, n: Int, what: String) raises -> List[Int]:
    """`_conv_transpose_words` (ops door:481): (x, weight, bias, stride, padding, output_padding, groups, dilation)
    -> [stride * n, padding * n, output_padding * n, dilation * n, groups]."""
    var words = List[Int](capacity=4 * n + 1)
    words.extend(_conv_axes(a, 3, n, "stride", what, 1))
    words.extend(_conv_axes(a, 4, n, "padding", what, 0))
    words.extend(_conv_axes(a, 5, n, "output_padding", what, 0))
    words.extend(_conv_axes(a, 7, n, "dilation", what, 1))
    words.append(a.integer(6, "groups", 1))
    return words^


def _pad_mode(a: SessionArgs, mode: Int, value: Int) raises -> Int:
    """`_pad_mode` (ops door:514): 0 for 'constant', else OPS_PAD_MODE's mode word."""
    if not a.is_text(mode):
        raise Error("TypeError: pad: mode must be a string")
    var name = a.text(mode)
    if name == "constant":
        return 0
    var word = 0
    if name == "reflect":
        word = RSZ_PAD_REFLECT
    elif name == "replicate":
        word = RSZ_PAD_REPLICATE
    elif name == "circular":
        word = RSZ_PAD_CIRCULAR
    else:
        raise Error("ValueError: pad: unknown mode '" + name + "'; use 'constant', 'reflect', 'replicate' or "
                    + "'circular'")
    var kind = a.kind(value)
    # lane w642 (N5): torch's value=None (the default) is no value
    if kind != SCHEMA_VALUE_NONE and (not (kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_FLOAT
                                           or kind == SCHEMA_VALUE_BOOL) or a.real(value, "") != 0.0):
        raise Error("ValueError: pad: mode '" + name + "' takes no value")
    return word


def _interpolate_kind(a: SessionArgs, k: Int) raises -> Int:
    """`_interpolate_kind` (ops door:535): -1 one number, else the sequence's length (one or two)."""
    var kind = a.kind(k)
    if kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_FLOAT or kind == SCHEMA_VALUE_BOOL:
        return -1
    var n = a.count(k)
    if n < 1 or n > 3:
        raise Error("ValueError: interpolate: size and scale_factor take one value per spatial axis (one to three: "
                    + "inputs (N, C, L), (N, C, H, W) or (N, C, D, H, W))")
    return n


def _interpolate_words(a: SessionArgs) raises -> List[Int]:
    """`_interpolate_words` (ops door:546): (x, size, scale_factor, mode, align_corners, recompute_scale_factor,
    antialias)."""
    if a.nil(1) == a.nil(2):
        raise Error("ValueError: interpolate: give exactly one of size or scale_factor")
    if not a.is_text(3):
        raise Error("TypeError: interpolate: mode must be a string")
    var name = a.text(3)
    var mode = -1
    if name == "nearest":
        mode = RSZ_NEAREST
    elif name == "linear":
        mode = RSZ_LINEAR
    elif name == "bilinear":
        mode = RSZ_BILINEAR
    else:
        # 'trilinear', 'bicubic', 'area', 'nearest-exact' never come here (_resample_wanted takes them)
        raise Error("ValueError: interpolate: unknown mode '" + name + "'")
    var align = 0
    if not a.nil(4):
        if mode == RSZ_NEAREST:
            raise Error("ValueError: interpolate: align_corners can only be set with mode 'linear' or 'bilinear'")
        align = Int(a.truthy(4))
    var recompute = 0 if a.nil(5) else Int(a.truthy(5))
    # antialias=True never comes here (_resample_wanted takes it)
    var size_kind = 0
    var s0 = 0
    var s1 = 0
    var s2 = 0
    if not a.nil(1):
        if recompute == 1:
            raise Error("ValueError: interpolate: recompute_scale_factor needs scale_factor, not size")
        size_kind = -1 if a.is_int(1) else _interpolate_kind(a, 1)
        if size_kind == -1:
            s0 = a.integer(1, "size", 1)
            s1 = s0
            s2 = s0
        else:
            s0 = a.item(1, 0, "size", 1)
            s1 = a.item(1, 1, "size", 1) if size_kind >= 2 else s0
            s2 = a.item(1, 2, "size", 1) if size_kind == 3 else s1
    var scale_kind = 0 if a.nil(2) else _interpolate_kind(a, 2)
    # size2 last (a 5-D 'nearest''s third axis), after the seven words of before
    var words: List[Int] = [mode, align, recompute, size_kind, s0, s1, scale_kind, s2]
    return words^


def _interpolate_scales(a: SessionArgs) raises -> List[Float32]:
    """`_interpolate_scales` (ops door:592): [scale0, scale1, scale2] (scale2 a 5-D 'nearest''s third axis)."""
    var fs: List[Float32] = [Float32(0), Float32(0), Float32(0)]
    if a.nil(2):
        return fs^
    var kind = a.kind(2)
    var text = String("TypeError: scale_factor must be a native real scalar without conversion hooks")
    if kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_FLOAT or kind == SCHEMA_VALUE_BOOL:
        fs[0] = a.f32(2, "scale_factor")
        fs[1] = fs[0]
        fs[2] = fs[0]
    else:
        var n = a.count(2)
        fs[0] = Float32(a.real_item(2, 0, text))
        fs[1] = Float32(a.real_item(2, 1, text)) if n >= 2 else fs[0]
        fs[2] = Float32(a.real_item(2, 2, text)) if n == 3 else fs[1]
    if not (fs[0] > Float32(0)) or not (fs[1] > Float32(0)) or not (fs[2] > Float32(0)):
        raise Error("ValueError: interpolate: scale_factor must be positive")
    return fs^


def _resample_wanted(a: SessionArgs) raises -> Bool:
    """interpolate's call takes the separable resampling body (OPS_RESAMPLE): a mode without a kernel of its own
    ('bicubic', 'trilinear', 'area', 'nearest-exact') or antialias=True. Decided from the words, once a call."""
    if not a.is_text(3):
        return False
    var name = a.text(3)
    return (name == "trilinear" or name == "bicubic" or name == "area" or name == "nearest-exact"
            or a.truthy(6))


def _resample_words(a: SessionArgs) raises -> List[Int]:
    """OPS_RESAMPLE's words (autograd/session_resample.mojo session_resample): [filter, align_corners,
    recompute_scale_factor, sizes given (-1 one int for every axis, else the list's length), size 0..2, scales given
    (likewise)] from interpolate's (x, size, scale_factor, mode, align_corners, recompute_scale_factor, antialias)."""
    if a.nil(1) == a.nil(2):
        raise Error("ValueError: interpolate: give exactly one of size or scale_factor")
    var name = a.text(3)
    var aa = a.truthy(6)
    var kind = RS_LINEAR
    if name == "nearest-exact":
        kind = RS_NEAREST_EXACT
    elif name == "area":
        kind = RS_AREA
    elif name == "bicubic":
        kind = RS_CUBIC_AA if aa else RS_CUBIC
    elif name == "linear" or name == "bilinear" or name == "trilinear":
        kind = RS_LINEAR_AA if aa else RS_LINEAR
    else:
        raise Error("ValueError: interpolate: antialias=True takes mode 'bilinear' or 'bicubic' (torch's), not '"
                    + name + "'")
    if aa and name != "bilinear" and name != "bicubic":
        raise Error("ValueError: interpolate: antialias=True takes mode 'bilinear' or 'bicubic' (torch's), not '"
                    + name + "'")
    var align = 0
    if not a.nil(4):
        if kind == RS_NEAREST_EXACT or kind == RS_AREA:
            raise Error("ValueError: interpolate: align_corners can only be set with mode 'linear', 'bilinear', "
                        + "'bicubic' or 'trilinear'")
        align = Int(a.truthy(4))
    var recompute = 0 if a.nil(5) else Int(a.truthy(5))
    if recompute == 1 and not a.nil(1):
        raise Error("ValueError: interpolate: recompute_scale_factor needs scale_factor, not size")
    var words: List[Int] = [kind, align, recompute, 0, 0, 0, 0, 0]
    if not a.nil(1):
        if a.is_int(1):
            words[3] = -1
            words[4] = a.integer(1, "size", 1)
        else:
            var n = a.count(1)
            if n < 1 or n > 3:
                raise Error("ValueError: interpolate: size takes one to three values")
            words[3] = n
            for k in range(n):  # small-loop(at most three spatial axes): admission words
                words[4 + k] = a.item(1, k, "size", 1)
    else:
        var kind2 = a.kind(2)
        if kind2 == SCHEMA_VALUE_INT or kind2 == SCHEMA_VALUE_FLOAT or kind2 == SCHEMA_VALUE_BOOL:
            words[7] = -1
        else:
            var n = a.count(2)
            if n < 1 or n > 3:
                raise Error("ValueError: interpolate: scale_factor takes one to three values")
            words[7] = n
    return words^


def _resample_scales(a: SessionArgs) raises -> List[Float32]:
    """OPS_RESAMPLE's three scale_factor slots (0 where not given)."""
    var fs: List[Float32] = [Float32(0), Float32(0), Float32(0)]
    if a.nil(2):
        return fs^
    var kind = a.kind(2)
    if kind == SCHEMA_VALUE_INT or kind == SCHEMA_VALUE_FLOAT or kind == SCHEMA_VALUE_BOOL:
        fs[0] = a.f32(2, "scale_factor")
    else:
        var text = String("TypeError: scale_factor must be a native real scalar without conversion hooks")
        for k in range(min(a.count(2), 3)):  # small-loop(at most three spatial axes): admission words
            fs[k] = Float32(a.real_item(2, k, text))
    for k in range(3):  # small-loop(three slots)
        if fs[k] < Float32(0):
            raise Error("ValueError: interpolate: scale_factor must be positive")
    return fs^


def _spx_norm(a: SessionArgs, k: Int) raises -> Int:
    """`_spx_norm` (ops door:346): None or "backward" / "ortho" / "forward"."""
    if a.nil(k):
        return 0
    if a.is_text(k):
        var s = a.text(k)
        if s == "backward":
            return 0
        if s == "ortho":
            return 1
        if s == "forward":
            return 2
    raise Error('ValueError: Invalid normalization mode: norm must be "backward", "ortho" or "forward"')


def _spx_unpack(op: Int, a: SessionArgs, mut hs: List[Int], mut ints: List[Int], mut fs: List[Float32]) raises -> Int:
    """`_spx_unpack` (ops door:362): the spectral family's session code and words."""
    if op == _SOP_SPX_AFNO2D:
        for k in range(5):  # small-loop(five operand handles): public metadata
            hs.append(a.integer(k, "tensor", 1))
        ints.append(a.integer(5, "num_blocks", 1))
        fs.append(a.f32(6, "sparsity_threshold"))
        fs.append(a.f32(7, "hard_thresholding_fraction"))
        return OPS_SPX_FIRST + 4
    hs.append(a.integer(0, "tensor", 1))
    ints.append(_spx_norm(a, 3))
    if op <= _SOP_SPX_IRFFT:
        ints.append(1)
        ints.append(a.integer(2, "dim"))
        if a.nil(1):
            ints.append(0)
        else:
            ints.append(1)
            ints.append(a.integer(1, "n", 1))
        return OPS_SPX_FIRST + (op - _SOP_SPX_FIRST)
    if a.nil(2):
        ints.append(-1 if a.nil(1) else 0)
    else:
        var dims = a.ints(2, "dim")
        ints.append(len(dims))
        for k in range(len(dims)):  # small-loop(at most three axes): public metadata
            ints.append(dims[k])
    if a.nil(1):
        ints.append(0)
    else:
        var s = a.ints(1, "s", -1)
        ints.append(len(s))
        for k in range(len(s)):  # small-loop(at most three lengths): public metadata
            ints.append(s[k])
    return OPS_SPX_FIRST + (op - _SOP_SPX_FFTN)


def _spf_unpack(op: Int, a: SessionArgs, mut hs: List[Int], mut ints: List[Int], mut fs: List[Float32],
                mut draws: Int) raises -> Int:
    """`_spf_unpack` (ops door:408): the special-function family's session code and words. `draws`: the Session's
    count (`SessionArgs.draw_words`)."""
    var code = op - 1000
    var n = 1
    if op == _SOP_SPF_POISSON or code == OPS_SPF_FIRST + 6:
        n = 2
    elif code == OPS_SPF_FIRST + 3:
        n = 3
    elif code == OPS_SPF_FIRST + 4:
        n = 4
    for k in range(n):  # small-loop(one to four operand handles): public metadata
        hs.append(a.integer(k, "tensor", 1))
    if op == _SOP_SPF_RANDN_LIKE or code >= OPS_SPF_FIRST + 6:
        ints.clear()
        a.draw_words(n, "counter", draws, ints)
    elif n >= 3:
        fs.append(a.f32(n, "eps"))
    return code


# ---- session-ops-rest (bindings/session_ops_rest_pyapi_door.mojo), moved

def _sor_reduction(a: SessionArgs, k: Int, name: String, batchmean: Bool) raises -> Int:
    if not a.is_text(k):
        raise Error("TypeError: " + name + ": reduction must be a string")
    var r = a.text(k)
    if r == "mean":
        return 0
    if r == "sum":
        return 1
    if batchmean and r == "batchmean":
        return 2
    if r == "none":
        return 3  # losses.REDUCTION_NONE: the per-element (per-sample) losses
    var choices = String("'mean', 'sum' or 'none'")
    if batchmean:
        choices = String("'mean', 'sum', 'batchmean' or 'none'")
    raise Error("ValueError: " + name + ": reduction must be " + choices)


def _sor_dropout_p(a: SessionArgs, k: Int, name: String) raises -> Float32:
    var p = a.number(k, "dropout_p")
    if not (p >= 0 and p < 1):
        raise Error("ValueError: " + name + ": dropout_p must be in [0, 1)")
    return p


def _sor_eps(a: SessionArgs, k: Int, name: String) raises -> Float32:
    var e = a.number(k, "eps")
    if not e > 0:
        raise Error("ValueError: " + name + ": eps must be positive")
    return e


def _sor_affine(a: SessionArgs, w: Int, b: Int, name: String, mut hs: List[Int]) raises -> Int:
    if a.nil(w) and a.nil(b):
        return 0
    if a.nil(w) or a.nil(b):
        raise Error("ValueError: " + name + ": weight and bias must be given together (pass both or neither)")
    hs.append(a.integer(w, "weight", 1))
    hs.append(a.integer(b, "bias", 1))
    return 1


def _sor_running(a: SessionArgs, m: Int, v: Int, name: String, mut hs: List[Int]) raises -> Int:
    if a.nil(m) and a.nil(v):
        return 0
    if a.nil(m) or a.nil(v):
        raise Error("ValueError: " + name + ": running_mean and running_var must be given together")
    hs.append(a.integer(m, "running_mean", 1))
    hs.append(a.integer(v, "running_var", 1))
    return 1


def sor_admit(op: Int, a: SessionArgs, mut hs: List[Int], mut ints: List[Int], mut fs: List[Float32],
              mut draws: Int) raises -> Int:
    """`sor_unpack` (bindings/session_ops_rest_pyapi_door.mojo) over typed values: the session code of frontend code
    `op` and its operands, integers and floats, in the Python method's argument order. `draws`: the Session's count
    (`SessionArgs.draw_words`)."""
    var code = op - 1000
    if code == SOR_BATCH_NORM or code == SOR_INSTANCE_NORM:
        var name = String("batch_norm")
        var stats_word = String("training")
        if code == SOR_INSTANCE_NORM:
            name = String("instance_norm")
            stats_word = String("use_input_stats")
        hs.append(a.integer(0, "input", 1))
        var running = _sor_running(a, 1, 2, name, hs)
        var affine = _sor_affine(a, 3, 4, name, hs)
        var training = a.flag(5, stats_word)
        if a.nil(6):
            raise Error("ValueError: " + name + ": momentum=None (a cumulative average) is not supported; pass a number")
        var momentum = a.number(6, "momentum")
        if not (momentum >= 0 and momentum <= 1):
            raise Error("ValueError: " + name + ": momentum must be in [0, 1]")
        if code == SOR_BATCH_NORM and training == 0 and running == 0:
            raise Error("ValueError: batch_norm: training=False normalizes with running_mean and running_var; pass both")
        ints.clear()
        ints.append(training)
        ints.append(running)
        ints.append(affine)
        fs.clear()
        fs.append(momentum)
        fs.append(_sor_eps(a, 7, name))
        return code
    if code == SOR_GROUP_NORM:
        hs.append(a.integer(0, "input", 1))
        var groups = a.integer(1, "num_groups", 1)
        var affine = _sor_affine(a, 2, 3, "group_norm", hs)
        ints.append(groups)
        ints.append(affine)
        fs.append(_sor_eps(a, 4, "group_norm"))
        return code
    if code == SOR_PRELU:
        hs.append(a.integer(0, "input", 1))
        hs.append(a.integer(1, "weight", 1))
        return code
    if code == SOR_MISH:
        hs.append(a.integer(0, "input", 1))
        return code
    if code == SOR_MHA:
        var name = String("multihead_attention")
        var q = a.integer(0, "query", 1)
        var k = a.integer(1, "key", 1)
        var v = a.integer(2, "value", 1)
        # a value that is not the key (torch's MultiheadAttention(query, key, value)): its own operand, the last one,
        # projected by the value columns of the same weights (autograd/nn_attention.mojo nn_mha_core)
        var separate_value = k != v
        var self_attn = q == k
        var heads = a.integer(3, "num_heads", 1)
        hs.append(q)
        hs.append(k)
        if self_attn:
            if not a.is_int(4):
                raise Error("TypeError: multihead_attention: self-attention takes one in_proj_weight tensor "
                            + "(embed_dim, 3 * embed_dim)")
            hs.append(a.integer(4, "in_proj_weight", 1))
        else:
            if a.is_int(4) or a.count(4) != 2:
                raise Error("TypeError: multihead_attention: cross-attention (key is not query) takes in_proj_weight "
                            + "as a pair (query weight (embed_dim, embed_dim), key/value weight (kdim, 2 * embed_dim))")
            hs.append(a.item(4, 0, "in_proj_weight[0]", 1))
            hs.append(a.item(4, 1, "in_proj_weight[1]", 1))
        hs.append(a.integer(6, "out_proj_weight", 1))
        var bias = 0
        if a.nil(5) != a.nil(7):
            raise Error("ValueError: multihead_attention: in_proj_bias and out_proj_bias must be given together")
        if not a.nil(5):
            bias = 1
            if self_attn:
                hs.append(a.integer(5, "in_proj_bias", 1))
            else:
                if a.is_int(5) or a.count(5) != 2:
                    raise Error("TypeError: multihead_attention: cross-attention takes in_proj_bias as a pair "
                                + "(query bias (embed_dim), key/value bias (2 * embed_dim))")
                hs.append(a.item(5, 0, "in_proj_bias[0]", 1))
                hs.append(a.item(5, 1, "in_proj_bias[1]", 1))
            hs.append(a.integer(7, "out_proj_bias", 1))
        var lens = 0
        if not a.nil(8):
            lens = 1
            hs.append(a.integer(8, "key_lengths", 1))
        # attn_mask (torch's: a boolean mask made with Session.ids leaves out its True words, a float mask is added
        # to the scaled scores), alone or with is_causal and key_lengths; the last operand, its flag the last word
        var has_mask = 0
        if not a.nil(9):
            has_mask = 1
            hs.append(a.integer(9, "attn_mask", 1))
        ints.append(heads)
        ints.append(1 if self_attn else 0)
        ints.append(bias)
        ints.append(a.flag(10, "is_causal"))
        ints.append(lens)
        ints.append(a.flag(12, "training"))
        a.draw_words(13, "counter", draws, ints)
        ints.append(has_mask)
        ints.append(1 if separate_value else 0)
        if separate_value:
            hs.append(v)
        fs.append(_sor_dropout_p(a, 11, name))
        return code
    if code == SOR_POS_ENC:
        hs.append(a.integer(0, "input", 1))
        ints.append(a.flag(2, "training"))
        a.draw_words(3, "counter", draws, ints)
        fs.append(_sor_dropout_p(a, 1, "positional_encoding"))
        return code
    if code == SOR_SMOOTH_L1:
        hs.append(a.integer(0, "input", 1))
        hs.append(a.integer(1, "target", 1))
        ints.append(_sor_reduction(a, 2, "smooth_l1_loss", False))
        var beta = a.number(3, "beta")
        if not (beta >= 0):
            raise Error("ValueError: smooth_l1_loss: beta must be a non-negative number")
        fs.append(beta)
        return code
    if code == SOR_NLL:
        # torch's nll_loss: weight (C class weights, a tensor of this session), ignore_index (any int), reduction
        # ints [reduction, ignore_index, weight given]; hs [input, target, (weight)]
        hs.append(a.integer(0, "input", 1))
        hs.append(a.integer(1, "target", 1))
        if not a.nil(2):
            hs.append(a.integer(2, "weight", 1))
        if not a.is_int(3):
            raise Error("TypeError: nll_loss: ignore_index must be an integer")
        ints.append(_sor_reduction(a, 4, "nll_loss", False))
        ints.append(a.integer(3, "ignore_index"))
        ints.append(0 if a.nil(2) else 1)
        return code
    if code == SOR_KL_DIV:
        # ints [reduction (2 batchmean, 3 none), log_target]
        hs.append(a.integer(0, "input", 1))
        hs.append(a.integer(1, "target", 1))
        ints.append(_sor_reduction(a, 2, "kl_div", True))
        ints.append(a.flag(3, "log_target"))
        return code
    if code == SOR_BCE_POS_WEIGHT:
        # torch's binary_cross_entropy_with_logits: weight (a tensor broadcast to the input), pos_weight (one float
        # for every output, or a tensor of one weight per class of the last axis)
        # hs [input, target, (weight), (pos_weight tensor)], ints [reduction, weight given, pos_weight a tensor],
        # floats [pos_weight (1 with a tensor)]
        hs.append(a.integer(0, "input", 1))
        hs.append(a.integer(1, "target", 1))
        ints.append(_sor_reduction(a, 3, "binary_cross_entropy_with_logits", False))
        var has_weight = 0
        if not a.nil(2):
            has_weight = 1
            hs.append(a.integer(2, "weight", 1))
        var pw = Float32(1)
        var pw_tensor = 0
        if not a.nil(4):
            if a.is_float(4):
                pw = Float32(a.real(4, ""))
                if not (pw > 0):
                    raise Error("ValueError: binary_cross_entropy_with_logits: pos_weight must be positive")
            elif a.is_int(4):
                # an int is a tensor handle of this session (the schema's tensor form)
                pw_tensor = 1
                hs.append(a.integer(4, "pos_weight", 1))
            else:
                raise Error("TypeError: binary_cross_entropy_with_logits: pos_weight must be a float or a tensor of "
                            + "one weight per class")
        ints.append(has_weight)
        ints.append(pw_tensor)
        fs.append(pw)
        return code
    if code == SOR_CTC:
        hs.append(a.integer(0, "log_probs", 1))
        hs.append(a.integer(1, "targets", 1))
        hs.append(a.integer(2, "input_lengths", 1))
        hs.append(a.integer(3, "target_lengths", 1))
        ints.append(a.integer(4, "blank", 0))
        ints.append(_sor_reduction(a, 5, "ctc_loss", False))
        ints.append(a.flag(6, "zero_infinity"))
        return code
    if code == SOR_SELECTIVE_SCAN:
        hs.append(a.integer(0, "u", 1))
        hs.append(a.integer(1, "delta", 1))
        hs.append(a.integer(2, "A_log", 1))
        hs.append(a.integer(3, "B", 1))
        hs.append(a.integer(4, "C", 1))
        hs.append(a.integer(5, "D", 1))
        return code
    if code == SOR_SSD_SCAN:
        hs.append(a.integer(0, "input", 1))
        hs.append(a.integer(1, "dt", 1))
        hs.append(a.integer(2, "A_log", 1))
        hs.append(a.integer(3, "D", 1))
        return code
    if code == SOR_TRAPEZOID_SCAN:
        hs.append(a.integer(0, "v", 1))
        hs.append(a.integer(1, "k", 1))
        hs.append(a.integer(2, "q", 1))
        hs.append(a.integer(3, "dt", 1))
        hs.append(a.integer(4, "A", 1))
        hs.append(a.integer(5, "trap", 1))
        hs.append(a.integer(6, "D", 1))
        ints.append(a.integer(7, "heads", 1))
        return code
    raise Error("unknown native session operation code " + String(op))


# ---- message passing with edge features (bindings/gnn_edge_pyapi_door.mojo), moved

def _gnn_word(a: SessionArgs, k: Int, name: String) raises -> String:
    if not a.is_text(k):
        raise Error("TypeError: " + name + " must be a string")
    return a.text(k)


def _gnn_activation(a: SessionArgs, k: Int, name: String) raises -> Int:
    var w = _gnn_word(a, k, name).lower()
    if w == "relu":
        return GNN_ACT_RELU
    if w == "leakyrelu" or w == "leaky_relu":
        return GNN_ACT_LEAKY_RELU
    if w == "tanh":
        return GNN_ACT_TANH
    if w == "elu":
        return GNN_ACT_ELU
    if w == "selu":
        return GNN_ACT_SELU
    if w == "silu" or w == "swish":
        return GNN_ACT_SILU
    if w == "gelu":
        return GNN_ACT_GELU
    if w == "sigmoid":
        return GNN_ACT_SIGMOID
    if w == "prelu":
        raise Error("ValueError: " + name + ": 'prelu' has a learned slope this operation does not hold; use "
                    + "'leakyrelu', or compose Session.prelu yourself")
    raise Error("ValueError: " + name + " must be one of 'relu', 'leakyrelu', 'tanh', 'elu', 'selu', 'silu' "
                + "('swish'), 'gelu' or 'sigmoid'")


def _gnn_edge_set(a: SessionArgs, k: Int, name: String, mut hs: List[Int]) raises:
    """One edge set (features, src, dst): three ids."""
    if a.count(k) != 3:
        raise Error("ValueError: mesh_block: " + name + " must be a (features, src, dst) triple")
    hs.append(a.item(k, 0, name + " features", 1))
    hs.append(a.item(k, 1, name + " src", 1))
    hs.append(a.item(k, 2, name + " dst", 1))


def gnn_admit(op: Int, a: SessionArgs, mut hs: List[Int], mut ints: List[Int], mut fs: List[Float32],
              mut draws: Int) raises -> Int:
    """`gnn_unpack` (bindings/gnn_edge_pyapi_door.mojo) over typed values. A pair / triple / the dmpnn head's
    (weight, bias) pairs are INTEGERS lists (a nested list: an INTEGERS ARRAY of two columns). `draws`: the Session's
    count (`SessionArgs.draw_words`)."""
    if op == _SOP_GNN_NN_CONV:
        var pair = a.is_list(0)
        var x_dst = -1
        if pair:
            if a.count(0) != 2:
                raise Error("ValueError: nn_conv: x must be a tensor or an (x_src, x_dst) pair")
            hs.append(a.item(0, 0, "x_src", 1))
            x_dst = a.item(0, 1, "x_dst", 1)
        else:
            hs.append(a.integer(0, "x", 1))
        hs.append(a.integer(1, "src", 1))
        hs.append(a.integer(2, "dst", 1))
        hs.append(a.integer(3, "weight", 1))
        var aggr = _gnn_word(a, 4, "nn_conv: aggr")
        var kind = -1
        if aggr == "add" or aggr == "sum":
            kind = GNN_AGG_SUM
        elif aggr == "mean":
            kind = GNN_AGG_MEAN
        elif aggr == "max":
            kind = GNN_AGG_MAX
        else:
            raise Error("ValueError: nn_conv: aggr must be 'add', 'sum', 'mean' or 'max'")
        var has_root = 0 if a.nil(5) else 1
        var has_bias = 0 if a.nil(6) else 1
        if has_root == 1:
            hs.append(a.integer(5, "root_weight", 1))
        if has_bias == 1:
            hs.append(a.integer(6, "bias", 1))
        if pair:
            hs.append(x_dst)
        ints.append(kind)
        ints.append(has_root)
        ints.append(has_bias)
        ints.append(1 if pair else 0)
        return OPS_GNN_NN_CONV
    if op == _SOP_GNN_DMPNN:
        # batch_norm (29): chemprop's MPNN(batch_norm=True), the fingerprints batch-normalized before X_d is joined;
        # its four tensors (31..34) are the last operands, momentum and eps (35, 36) the last floats
        var has_bn = a.flag(29, "batch_norm")
        if has_bn == 1 and (a.nil(31) or a.nil(32) or a.nil(33) or a.nil(34)):
            raise Error("ValueError: dmpnn: batch_norm=True needs bn_weight, bn_bias, bn_running_mean and "
                        + "bn_running_var")
        if has_bn == 0 and not (a.nil(31) and a.nil(32) and a.nil(33) and a.nil(34)):
            raise Error("ValueError: dmpnn: bn_weight, bn_bias, bn_running_mean and bn_running_var are the "
                        + "batch normalization's; pass batch_norm=True")
        hs.append(a.integer(0, "atom_features", 1))
        hs.append(a.integer(1, "bond_features", 1))
        hs.append(a.integer(2, "src", 1))
        hs.append(a.integer(3, "dst", 1))
        var has_rev = 0 if a.nil(4) else 1
        if has_rev == 1:
            hs.append(a.integer(4, "rev", 1))
        hs.append(a.integer(5, "batch", 1))
        hs.append(a.integer(7, "W_i", 1))
        var has_b_i = 0 if a.nil(11) else 1
        if has_b_i == 1:
            hs.append(a.integer(11, "b_i", 1))
        hs.append(a.integer(8, "W_h", 1))
        var has_b_h = 0 if a.nil(12) else 1
        if has_b_h == 1:
            hs.append(a.integer(12, "b_h", 1))
        hs.append(a.integer(9, "W_o", 1))
        hs.append(a.integer(10, "b_o", 1))
        var has_vd = 0 if a.nil(25) else 1
        if has_vd == 1:
            if a.nil(26) or a.nil(27):
                raise Error("ValueError: dmpnn: V_d needs W_d and b_d")
            hs.append(a.integer(25, "V_d", 1))
            hs.append(a.integer(26, "W_d", 1))
            hs.append(a.integer(27, "b_d", 1))
        elif not a.nil(26) or not a.nil(27):
            raise Error("ValueError: dmpnn: W_d and b_d are the layer of the atom descriptors V_d; pass V_d too")
        var has_xd = 0 if a.nil(28) else 1
        if has_xd == 1:
            hs.append(a.integer(28, "X_d", 1))
        # ffn: () or a list of (weight, bias) pairs: an INTEGERS ARRAY of n rows and 2 columns, or an empty list
        var n_ffn = 0
        if not a.nil(23) and a.is_list(23):
            var total = a.count(23)
            if total > 0 and a.width(23) != 2:
                raise Error("ValueError: dmpnn: each ffn layer must be a (weight, bias) pair")
            n_ffn = total
            for j in range(n_ffn):  # driver-loop: over the head's (weight, bias) pairs (model structure), handle metadata
                hs.append(a.item(23, 2 * j, "ffn weight", 1))
                hs.append(a.item(23, 2 * j + 1, "ffn bias", 1))
        var act = _gnn_activation(a, 14, "dmpnn: activation")
        var ffn_act = act if a.nil(24) else _gnn_activation(a, 24, "dmpnn: ffn_activation")
        var agg = _gnn_word(a, 15, "dmpnn: aggregation")
        var readout = -1
        if agg == "mean":
            readout = GNN_READ_MEAN
        elif agg == "sum":
            readout = GNN_READ_SUM
        elif agg == "norm":
            readout = GNN_READ_NORM
        else:
            raise Error("ValueError: dmpnn: aggregation must be 'mean', 'sum' or 'norm'")
        ints.append(a.integer(13, "depth", 1))
        ints.append(act)
        ints.append(readout)
        ints.append(a.flag(17, "atom_messages"))
        ints.append(a.flag(18, "undirected"))
        ints.append(has_rev)
        ints.append(has_b_i)
        ints.append(has_b_h)
        ints.append(a.integer(6, "num_molecules", 1))
        ints.append(n_ffn)
        ints.append(ffn_act)
        ints.append(a.flag(20, "training"))
        ints.append(has_vd)
        ints.append(has_xd)
        a.draw_words(21, "counter", draws, ints)
        var p = a.number(19, "dropout")
        var p_ffn = p if a.nil(30) else a.number(30, "ffn_dropout")
        fs.append(p)
        fs.append(a.number(16, "aggregation_norm"))
        fs.append(p_ffn)
        # batch_norm: ints[17], hs [..., bn_weight, bn_bias, bn_running_mean, bn_running_var], fs [momentum, eps]
        ints.append(has_bn)
        if has_bn == 1:
            hs.append(a.integer(31, "bn_weight", 1))
            hs.append(a.integer(32, "bn_bias", 1))
            hs.append(a.integer(33, "bn_running_mean", 1))
            hs.append(a.integer(34, "bn_running_var", 1))
            var momentum = a.number(35, "bn_momentum")
            if not (momentum >= 0 and momentum <= 1):
                raise Error("ValueError: dmpnn: bn_momentum must be in [0, 1]")
            fs.append(Float32(momentum))
            fs.append(_sor_eps(a, 36, "dmpnn"))
        return OPS_GNN_DMPNN
    if op == _SOP_GNN_MESH_BLOCK:
        hs.append(a.integer(0, "grid_nodes", 1))
        hs.append(a.integer(1, "mesh_nodes", 1))
        _gnn_edge_set(a, 2, "grid2mesh", hs)
        _gnn_edge_set(a, 3, "mesh", hs)
        _gnn_edge_set(a, 4, "mesh2grid", hs)
        var n_weights = a.count(5)
        for j in range(n_weights):  # driver-loop: over the block's weight handles (model structure)
            hs.append(a.item(5, j, "weight", 1))
        ints.append(_gnn_activation(a, 6, "mesh_block: activation"))
        ints.append(-1 if a.nil(8) else a.integer(8, "gnn_msg_steps", 1))
        fs.append(a.number(7, "eps"))
        return OPS_GNN_MESH_BLOCK
    raise Error("unknown native session operation code " + String(op))


# ---- the tensor-op library (bindings/tensor_ops_pyapi_door.mojo), moved

def _tns_text(a: SessionArgs, k: Int, name: String) raises -> String:
    if not a.is_text(k):
        raise Error("TypeError: " + name + " must be a string")
    return a.text(k)


def _tns_real(a: SessionArgs, k: Int, name: String) raises -> Float64:
    return a.real(k, "TypeError: " + name + " must be a real number")


def _tns_scatter_reduce(a: SessionArgs, k: Int, plain: Bool) raises -> Int:
    if plain and a.nil(k):
        return TNS_SCATTER_NONE
    var r = _tns_text(a, k, "reduce")
    if plain:
        if r == "add":
            return TNS_SCATTER_ADD
        if r == "multiply":
            return TNS_SCATTER_MUL
        raise Error("ValueError: scatter: reduce must be None, 'add' or 'multiply', got '" + r + "'")
    if r == "sum":
        return TNS_SCATTER_ADD
    if r == "prod":
        return TNS_SCATTER_MUL
    if r == "mean":
        return TNS_SCATTER_MEAN
    if r == "amax":
        return TNS_SCATTER_MAX
    if r == "amin":
        return TNS_SCATTER_MIN
    raise Error("ValueError: scatter_reduce: reduce must be 'sum', 'prod', 'mean', 'amax' or 'amin', got '" + r + "'")


def _tns_handles(a: SessionArgs, k: Int, name: String) raises -> List[Int]:
    """`_handles(args[k], name)`: a list of ids (len() of the value: an int is refused as Python's len(int))."""
    var n = a.count(k)
    var out = List[Int](capacity=n)
    for j in range(n):  # driver-loop: over the operand handles of one call
        out.append(a.item(k, j, name, 1))
    return out^


def _tns_keep(a: SessionArgs, k: Int) raises -> Int:
    # lane w647 (N6 item d): None is torch's keepdim=False (0), as SessionArgs.keep
    return 0 if a.nil(k) else a.flag(k, "keepdim")


def _dim_required(a: SessionArgs, k: Int, alias_k: Int, what: StaticString) raises -> Int:
    """lane w642b (PyTorch alignment N6): a required `dim` with NumPy's `axis` as its alias (SessionArgs.alias): the
    one integer given, or the refusal naming both. Once per call, at admission."""
    var at = a.alias(k, alias_k, "dim", "axis")
    if a.nil(at):
        raise Error(String("TypeError: ") + what + "() missing the argument dim (or its NumPy name axis)")
    return a.integer(at, "dim")


def _dim_or(a: SessionArgs, k: Int, alias_k: Int, default: Int) raises -> Int:
    """lane w642b (N6): an optional `dim` with the alias `axis`; `default` (torch's default) when neither is given."""
    var at = a.alias(k, alias_k, "dim", "axis")
    return default if a.nil(at) else a.integer(at, "dim")


def _pool_with_indices[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], x: Int, pool_code: Int, words: List[Int], mut sink: SessionSink,
) raises:
    """A max pool with return_indices=True (torch): the winners (OPS_POOL_INDICES, the pool's own kernel) as the
    `indices` output, and the values gathered from x's (sample, channel) planes at them (OPS_GATHER_AXIS) as
    `result`, so the gradient reaches the winners through the gather. Session ops only: a captured Program records
    the same calls."""
    var fs = List[Float32]()
    var hs: List[Int] = [x]
    var ints: List[Int] = [pool_code]
    _append(ints, words)
    var idx = s.op(OPS_POOL_INDICES, hs, ints, fs)
    var xd = s.shape_nd(x)
    var od = s.shape_nd(idx)
    var planes = xd.d[0] * xd.d[1]
    var xv = _tns_reshape(s, x, [xd.d[0], xd.d[1], xd.count() // planes])
    var iv = _tns_reshape(s, idx, [xd.d[0], xd.d[1], od.count() // planes])
    var gh: List[Int] = [xv, iv]
    var gi: List[Int] = [2]
    var g = s.op(OPS_GATHER_AXIS, gh, gi, fs)
    sink.put_int(0, "result", _tns_reshape(s, g, od.dims()))
    sink.put_int(1, "indices", idx)


def tns_admit[E: Exec & Movable & Deinitable](
    mut s: OpsSession[E], op: Int, a: SessionArgs, mut sink: SessionSink,
) raises:
    """`tns_session_call_py` (bindings/tensor_ops_pyapi_door.mojo) over typed values: UNPACK, one typed entry, the
    id(s) into the sink."""
    if op == _SOP_TNS_EQUAL_ALL:
        # lane w642 (N5, defect 15): torch.equal(input, other) -> one truth value (1.0 / 0.0)
        sink.value = 1.0 if tns_equal_all(s, a.integer(0, "input", 1), a.integer(1, "other", 1)) else 0.0
        return
    if op == _SOP_TNS_EINSUM:
        sink.put_int(0, "result", tns_einsum(s, _tns_text(a, 0, "equation"), _tns_handles(a, 1, "operand")))
        return
    if op == _SOP_TNS_STACK:
        # lane w642b (N6): torch.stack(tensors, dim=0), NumPy's axis the alias of dim (slot 2): one nil read each
        var st_at = a.alias(1, 2, "dim", "axis")
        sink.put_int(0, "result", tns_stack(s, _tns_handles(a, 0, "tensor"),
                                            0 if a.nil(st_at) else a.integer(st_at, "dim")))
        return
    if op == _SOP_TNS_SLICE:
        var start = 0 if a.nil(2) else a.integer(2, "start")
        var stop = _PAST_END if a.nil(3) else a.integer(3, "stop")
        sink.put_int(0, "result", tns_slice(s, a.integer(0, "input", 1), _dim_required(a, 1, 5, "slice"), start, stop,
                                            a.integer(4, "step")))
        return
    if op == _SOP_TNS_INDEX_SELECT:
        sink.put_int(0, "result", tns_index_select(s, a.integer(0, "input", 1), a.integer(1, "dim"),
                                                   a.integer(2, "index", 1)))
        return
    if op == _SOP_TNS_ROLL:
        sink.put_int(0, "result", tns_roll(s, a.integer(0, "input", 1), a.ints(1, "shifts"), a.axes(2)))
        return
    if op == _SOP_TNS_TILE:
        sink.put_int(0, "result", tns_tile(s, a.integer(0, "input", 1), a.ints(1, "reps")))
        return
    if op == _SOP_TNS_REPEAT_INTERLEAVE:
        sink.put_int(0, "result", tns_repeat_interleave(s, a.integer(0, "input", 1), a.integer(1, "repeats"),
                                                        a.integer(2, "dim")))
        return
    if op == _SOP_TNS_TRIL or op == _SOP_TNS_TRIU:
        sink.put_int(0, "result", tns_tri(s, a.integer(0, "input", 1), a.integer(1, "diagonal"), op == _SOP_TNS_TRIU))
        return
    if op == _SOP_TNS_MASKED_FILL:
        sink.put_int(0, "result", tns_masked_fill(s, a.integer(0, "input", 1), a.integer(1, "mask", 1),
                                                  _tns_real(a, 2, "value")))
        return
    if op == _SOP_TNS_CLAMP:
        # lane w647 (PyTorch alignment row 14): torch.clamp(input, min=None, max=None), each bound a tensor of this
        # session (its INT id) or a NUMBER (a FLOAT / BOOL value), told apart by the value's kind once per call. Number
        # bounds (or None) run the one clip body (tns_clamp_numbers: x's shape, torch's min > max rule); a tensor bound
        # the elementwise maximum / minimum (tns_clamp), a number beside it a constant of x's rank
        var x = a.integer(0, "input", 1)
        if a.nil(1) and a.nil(2):
            raise Error("ValueError: clamp: give min, max or both (a tensor of this session or a number)")
        var lo_tensor = (not a.nil(1)) and a.is_int(1)
        var hi_tensor = (not a.nil(2)) and a.is_int(2)
        var bound_text = "TypeError: clamp: min and max are each None, a tensor of this session or a number"
        var lo_v = clip_low_unbounded() if a.nil(1) or lo_tensor else Float32(a.real(1, bound_text))
        var hi_v = clip_high_unbounded() if a.nil(2) or hi_tensor else Float32(a.real(2, bound_text))
        if not lo_tensor and not hi_tensor:
            sink.put_int(0, "result", tns_clamp_numbers(s, x, lo_v, hi_v))
            return
        var lo = a.integer(1, "min", 1) if lo_tensor else 0
        var hi = a.integer(2, "max", 1) if hi_tensor else 0
        sink.put_int(0, "result", tns_clamp_mixed(s, x, lo, (not a.nil(1)) and not lo_tensor, lo_v, hi,
                                                  (not a.nil(2)) and not hi_tensor, hi_v))
        return
    if op == _SOP_TNS_LOGICAL_XOR:
        sink.put_int(0, "result", tns_logical_xor(s, a.integer(0, "a", 1), a.integer(1, "b", 1)))
        return
    if op == _SOP_TNS_ONE_HOT:
        sink.put_int(0, "result", tns_one_hot(s, a.integer(0, "codes", 1), a.integer(1, "num_classes")))
        return
    if op == _SOP_TNS_MIN:
        # lane w642b (N6): torch's dim / keepdim, NumPy's axis (3) / keepdims (4) their aliases
        sink.put_int(0, "result", tns_min(s, a.integer(0, "input", 1), a.axes(a.alias(1, 3, "dim", "axis")),
                                          _tns_keep(a, a.alias(2, 4, "keepdim", "keepdims"))))
        return
    if op == _SOP_TNS_ARGMIN:
        # lane w642 (N5 defect 11, N6): torch.argmin(input, dim=None, keepdim=False, *, int32, axis, keepdims), the
        # one body of argmax (slots as Session.argmax's)
        var d_at = a.alias(1, 4, "dim", "axis")
        var k_at = a.alias(2, 5, "keepdim", "keepdims")
        sink.put_int(0, "result", tns_arg_best(s, a.integer(0, "input", 1), not a.nil(d_at),
                                               0 if a.nil(d_at) else a.integer(d_at, "dim"),
                                               (not a.nil(k_at)) and a.flag(k_at, "keepdim") == 1,
                                               a.flag(3, "int32") == 1, True))
        return
    if op == _SOP_TNS_VAR or op == _SOP_TNS_STD:
        # lane w642b (N6): dim (1) / keepdim (3), NumPy's axis (4) / keepdims (5) their aliases
        sink.put_int(0, "result", tns_var(s, a.integer(0, "input", 1), a.axes(a.alias(1, 4, "dim", "axis")),
                                          a.integer(2, "correction"),
                                          _tns_keep(a, a.alias(3, 5, "keepdim", "keepdims")), op == _SOP_TNS_STD))
        return
    if op == _SOP_TNS_SORT or op == _SOP_TNS_ARGSORT:
        # lane w642b (N6): torch.sort(input, dim=-1, descending=False), NumPy's axis (3) the alias of dim
        var r = tns_sort(s, a.integer(0, "input", 1), _dim_or(a, 1, 3, -1), a.flag(2, "descending") == 1)
        if op == _SOP_TNS_ARGSORT:
            sink.put_int(0, "result", r[1])
            return
        sink.put_int(0, "values", r[0])
        sink.put_int(1, "indices", r[1])
        return
    if op == _SOP_TNS_CUMPROD or op == _SOP_TNS_CUMMAX or op == _SOP_TNS_CUMMIN:
        var kind = TNS_CUMPROD if op == _SOP_TNS_CUMPROD else (TNS_CUMMAX if op == _SOP_TNS_CUMMAX else TNS_CUMMIN)
        # lane w642b (N6): torch's required dim, NumPy's axis (3) its alias
        sink.put_int(0, "result", tns_cumulative(s, a.integer(0, "input", 1), _dim_required(a, 1, 3, "a cumulative operation"), kind,
                                                 a.flag(2, "reverse") == 1))
        return
    if op == _SOP_TNS_SCATTER or op == _SOP_TNS_SCATTER_REDUCE:
        var plain = op == _SOP_TNS_SCATTER
        var include_self = True if plain else a.flag(5, "include_self") == 1
        sink.put_int(0, "result", tns_scatter(s, a.integer(0, "input", 1), a.integer(1, "dim"), a.integer(2, "index", 1),
                                              a.integer(3, "src", 1), _tns_scatter_reduce(a, 4, plain), include_self))
        return
    if op == _SOP_TNS_NEG:
        sink.put_int(0, "result", tns_neg(s, a.integer(0, "input", 1)))
        return
    if op == _SOP_TNS_SQUARE:
        sink.put_int(0, "result", tns_square(s, a.integer(0, "input", 1)))
        return
    if op == _SOP_TNS_RSQRT:
        sink.put_int(0, "result", tns_rsqrt(s, a.integer(0, "input", 1)))
        return
    if op == _SOP_TNS_OUTER:
        sink.put_int(0, "result", tns_outer(s, a.integer(0, "a", 1), a.integer(1, "b", 1)))
        return
    if op == _SOP_TNS_ARANGE:
        if a.nil(1):
            sink.put_int(0, "result", tns_arange(s, 0.0, _tns_real(a, 0, "stop"), _tns_real(a, 2, "step")))
            return
        sink.put_int(0, "result", tns_arange(s, _tns_real(a, 0, "start"), _tns_real(a, 1, "stop"),
                                             _tns_real(a, 2, "step")))
        return
    if op == _SOP_TNS_EYE:
        var n = a.integer(0, "n", 1)
        sink.put_int(0, "result", tns_eye(s, n, n if a.nil(1) else a.integer(1, "m", 1)))
        return
    raise Error("unknown native session operation code " + String(op))


# ---------------------------------------------------------------- THE EAGER OPERATIONS


def session_eager[E: Exec & Movable & Deinitable, KIND: Int](
    mut s: OpsSession[E], sid: Int, op: Int, a: SessionArgs, mut hs: List[Int], mut ints: List[Int],
    mut fs: List[Float32], mut sink: SessionSink,
) raises -> Bool:
    """One eager Session operation of frontend code `op` (the door's chain from `_SOP_COPY` to the tensor-op
    library, bindings/autograd_ops_frontend_pyapi_door.mojo:1258-1924, word for word), over the method's finals
    `a`; `hs` / `ints` / `fs` are the member's scratch lists (cleared here: their capacity is kept), the new id(s)
    go to `sink`. False: `op` is no eager operation (the caller's other methods). `sid` is the session's id for the
    frontends that look it up themselves (`session_split`)."""
    hs.clear()
    ints.clear()
    fs.clear()
    var code = 0
    if op == _SOP_COPY:
        code = 31
        hs.append(session_h(a, 0))
    elif op == _SOP_DETACH:
        code = 29
        hs.append(session_h(a, 0))
    elif (op == _SOP_ADD or op == _SOP_SUB or op == _SOP_MUL or op == _SOP_DIV) and not a.is_int(1):
        # lane w1453 (lane w1451's task 1): `other` A NUMBER (a FLOAT or BOOL value; a tensor is its INT id, below), as
        # torch.add(x, 2.0) is written and as Session.pow takes its exponent. The constant is made here, beside the
        # tensor (`_number_operand`), where every adapter made it with two calls more (`shape`, `full`); the words are
        # those calls' words. The kind is read once a call
        code = 2 if op == _SOP_ADD else (3 if op == _SOP_SUB else (4 if op == _SOP_MUL else 5))
        var x = session_h(a, 0, "input")
        var y = _number_operand(s, x, a.real(1, "TypeError: other must be a tensor of this session or a number"))
        if op == _SOP_ADD and not a.nil(2):
            var alpha = a.real(2, "TypeError: add: alpha must be a number")
            if alpha != 1.0:
                var scaled = _tns_scale(s, y, alpha)  # alpha * other, as the branch of two tensors makes it
                s.free(y)
                y = scaled
        var made = _with_number(s, code, x, y, ints)
        if op == _SOP_DIV and not a.nil(2):
            var mode = a.word(2)
            if mode != "floor" and mode != "trunc":
                raise Error("ValueError: div expected rounding_mode to be one of None, 'trunc', or 'floor' but found '"
                            + mode + "'")
            if mode == "floor":
                sink.put_int(0, "result", _w647_op(s, 58, made, 0, 0.0, False))
                return True
            var mag = _w647_op(s, 58, _w647_op(s, 57, made, 0, 0.0, False), 0, 0.0, False)
            sink.put_int(0, "result", _w647_op(s, 4, _w647_op(s, 63, made, 0, 0.0, False), mag, 0.0, False))
            return True
        sink.put_int(0, "result", made)
        return True
    elif op == _SOP_MATMUL or op == _SOP_ADD or op == _SOP_SUB or op == _SOP_MUL or op == _SOP_DIV:
        code = 1 if op == _SOP_MATMUL else (2 if op == _SOP_ADD else (3 if op == _SOP_SUB else (
            4 if op == _SOP_MUL else 5)))
        hs.append(session_h(a, 0))
        hs.append(session_h(a, 1))
        # lane w647 (PyTorch alignment row 14): torch.add(input, other, *, alpha=1) and torch.div(input, other, *,
        # rounding_mode=None), read once per call at slot 2; the default call does what it did (one kind read)
        if op == _SOP_ADD and not a.nil(2):
            var alpha = a.real(2, "TypeError: add: alpha must be a number")
            if alpha != 1.0:
                hs[1] = _tns_scale(s, hs[1], alpha)  # alpha * other (operation 12, scale), then the add
        elif op == _SOP_DIV and not a.nil(2):
            var mode = a.word(2)
            if mode != "floor" and mode != "trunc":
                raise Error("ValueError: div expected rounding_mode to be one of None, 'trunc', or 'floor' but found '"
                            + mode + "'")
            var q = s.op(5, hs, ints, fs)
            if mode == "floor":
                sink.put_int(0, "result", _w647_op(s, 58, q, 0, 0.0, False))  # floor(input / other), torch's
                return True
            # trunc: the quotient rounded toward zero, sign(q) * floor(|q|) (each a body of its own; no gradient, as
            # torch's)
            var mag = _w647_op(s, 58, _w647_op(s, 57, q, 0, 0.0, False), 0, 0.0, False)
            sink.put_int(0, "result", _w647_op(s, 4, _w647_op(s, 63, q, 0, 0.0, False), mag, 0.0, False))
            return True
    elif op == _SOP_RELU:
        code = 6
        hs.append(session_h(a, 0))
    elif op == _SOP_SIGMOID:
        code = 7
        hs.append(session_h(a, 0))
    elif op == _SOP_TANH:
        code = 8
        hs.append(session_h(a, 0))
    elif op == _SOP_EXP:
        code = 9
        hs.append(session_h(a, 0))
    elif op == _SOP_LOG:
        code = 10
        hs.append(session_h(a, 0))
    elif op == _SOP_SQRT:
        code = 11
        hs.append(session_h(a, 0))
    elif op == _SOP_ERF:
        code = 48
        hs.append(session_h(a, 0))
    elif op == _SOP_SOFTPLUS:
        code = 50
        hs.append(session_h(a, 0))
        # lane w647 (PyTorch alignment row 14): torch.nn.functional.softplus(input, beta=1.0, threshold=20.0):
        # log(1 + exp(beta x)) / beta, and x itself where beta x > threshold. At the defaults the softplus body is
        # torch's (above 20 it rounds to x in float32); other values compose the same bodies, once per call
        var beta = Float32(1) if a.nil(1) else Float32(a.real(1, "TypeError: softplus: beta must be a number"))
        var threshold = Float32(20) if a.nil(2) else Float32(a.real(2, "TypeError: softplus: threshold must be a number"))
        if beta != Float32(1) or threshold != Float32(20):
            if not (beta > Float32(0)):
                raise Error("ValueError: softplus: beta must be positive")
            var x = hs[0]
            var bx = _w647_op(s, 12, x, 0, beta, True) if beta != Float32(1) else x
            var soft = _w647_op(s, 50, bx, 0, 0.0, False)
            if beta != Float32(1):
                soft = _w647_op(s, 5, soft, _like_rank_constant(s, x, beta), 0.0, False)
            var over: List[Int] = [bx, _like_rank_constant(s, x, threshold)]
            var cmp_ints: List[Int] = [1]  # greater
            var cond = s.op(69, over, cmp_ints, List[Float32]())
            var pick: List[Int] = [cond, x, soft]
            sink.put_int(0, "result", s.op(68, pick, List[Int](), List[Float32]()))
            return True
    elif op == _SOP_SILU:
        code = 51
        hs.append(session_h(a, 0))
    elif op == _SOP_HARD_SWISH:
        code = 55
        hs.append(session_h(a, 0))
    elif op == _SOP_ABS:
        code = 57
        hs.append(session_h(a, 0))
    elif op == _SOP_FLOOR:
        code = 58
        hs.append(session_h(a, 0))
    elif op == _SOP_CEIL:
        code = 59
        hs.append(session_h(a, 0))
    elif op == _SOP_ROUND:
        code = 60
        hs.append(session_h(a, 0))
        # lane w647 (PyTorch alignment row 14): torch.round(input, *, decimals=0), torch's own composition: with
        # decimals d > 0 round(x * 10**d) / 10**d, with d < 0 round(x / 10**-d) * 10**-d (half to even, as torch)
        var d = 0 if a.nil(1) else a.integer(1, "decimals")
        if d != 0:
            if d > 30 or d < -30:
                raise Error("ValueError: round: decimals must be in [-30, 30] for float32 values")
            var ten = Float32(1)
            for _ in range(d if d > 0 else -d):  # small-loop(at most 30 decimals): one constant, no data
                ten = ten * Float32(10)
            var x = hs[0]
            if d > 0:
                var r = _w647_op(s, 60, _w647_op(s, 12, x, 0, ten, True), 0, 0.0, False)
                sink.put_int(0, "result", _w647_op(s, 5, r, _like_rank_constant(s, x, ten), 0.0, False))
            else:
                var r = _w647_op(s, 60, _w647_op(s, 5, x, _like_rank_constant(s, x, ten), 0.0, False), 0, 0.0, False)
                sink.put_int(0, "result", _w647_op(s, 12, r, 0, ten, True))
            return True
    elif op == _SOP_SIN:
        code = 61
        hs.append(session_h(a, 0))
    elif op == _SOP_COS:
        code = 62
        hs.append(session_h(a, 0))
    elif op == _SOP_SIGN:
        code = 63
        hs.append(session_h(a, 0))
    elif op == _SOP_RECIPROCAL:
        code = 64
        hs.append(session_h(a, 0))
    elif op == _SOP_POW and not a.is_int(1):
        # lane w647 (PyTorch alignment, Session leftover a): torch.pow(input, exponent) with a NUMBER exponent (a FLOAT
        # or BOOL value; a tensor is its INT id, below): the constant-exponent body (operation 65 with one tensor and
        # the exponent float, imp_unary IMP_POW_SCALAR) that Session.pow_scalar ran. The kind is read once per call
        code = 65
        hs.append(session_h(a, 0, "input"))
        var exponent = a.real(1, "TypeError: pow: exponent must be a tensor of this session or a number")
        fs.append(Float32(exponent))
        sink.put_int(0, "result", s.op_literal(code, hs, ints, fs, exponent))
        return True
    elif (op == _SOP_MINIMUM or op == _SOP_MAXIMUM) and not a.is_int(1):
        # lane w1453: `other` a number (the note at the arithmetic operations above)
        var x = session_h(a, 0, "input")
        var y = _number_operand(s, x, a.real(1, "TypeError: other must be a tensor of this session or a number"))
        sink.put_int(0, "result", _with_number(s, 66 if op == _SOP_MINIMUM else 67, x, y, ints))
        return True
    elif op == _SOP_POW or op == _SOP_MINIMUM or op == _SOP_MAXIMUM:
        code = 65 if op == _SOP_POW else (66 if op == _SOP_MINIMUM else 67)
        hs.append(session_h(a, 0))
        hs.append(session_h(a, 1))
    elif op == _SOP_WHERE:
        code = 68
        hs.append(session_h(a, 0))
        hs.append(session_h(a, 1))
        hs.append(session_h(a, 2))
    elif op == _SOP_FULL or op == _SOP_EXPAND:
        code = 30 if op == _SOP_FULL else 71
        var shape = a.ints(0 if op == _SOP_FULL else 1, "shape", 1 if op == _SOP_FULL else -1)
        if len(shape) < 1 or len(shape) > 8:
            raise Error("ValueError: shape must have one to eight dimensions")
        if op == _SOP_EXPAND:
            # lane w647 (row 14): torch.Tensor.expand's -1 keeps that dim's size (the dims align from the last); a new
            # leading dim cannot be -1, as torch. Shape words, once per call
            var sh = s.shape_nd(session_h(a, 0))
            var lead = len(shape) - sh.ndim
            for k in range(len(shape)):  # small-loop(at most 8 dims): shape words, no data
                if shape[k] == -1:
                    if k < lead:
                        raise Error("RuntimeError: expand: -1 is not allowed in a leading, non-existing dimension "
                                    + String(k))
                    shape[k] = sh.d[k - lead]
                elif shape[k] < 1:
                    raise Error("ValueError: expand: each size is positive or -1 (keep that dim)")
        _append(ints, shape)
        if op == _SOP_FULL:
            var value = a.real(1, "TypeError: value must be a native real scalar without conversion hooks")
            fs.append(Float32(value))
            sink.put_int(0, "result", s.op_literal(code, hs, ints, fs, value))
            return True
        hs.append(session_h(a, 0))
    # TOMBSTONE: Session.pow_scalar (query 79, operation 65 with one tensor) deleted 2026-12-23 by lane w647 (PyTorch
    # alignment, AGENTS.md "No duplicates"): torch's pow(input, exponent) takes the number (the branch above); code
    # recoverable at lane/w647-nn-join 54d8c8cd79. docs/TOMBSTONES.md "Session.pow_scalar and gather_rows deleted".
    elif op == _SOP_SCALE:
        hs.append(session_h(a, 0))
        var factor = a.real(1, "TypeError: factor must be a native real scalar without conversion hooks")
        fs.append(Float32(factor))
        sink.put_int(0, "result", s.op_literal(12, hs, ints, fs, factor))
        return True
    elif op == _SOP_LEAKY_RELU or op == _SOP_ELU:
        code = 52 if op == _SOP_LEAKY_RELU else 53
        hs.append(session_h(a, 0))
        fs.append(a.f32(1, "alpha"))
    elif op == _SOP_HARD_SIGMOID:
        code = 54
        hs.append(session_h(a, 0))
        fs.append(a.f32(1, "alpha"))
        fs.append(a.f32(2, "beta"))
    elif op == _SOP_TRANSPOSE:
        hs.append(session_h(a, 0))
        var first = a.integer(1, "a")
        var second = a.integer(2, "b")
        code = 13 if first == -2 and second == -1 else 34
        if code == 34:
            ints.append(1)
            ints.append(first)
            ints.append(second)
    elif op == _SOP_PERMUTE:
        code = 34
        hs.append(session_h(a, 0))
        ints.append(0)
        # lane w642b (N6): torch.permute(input, dims), NumPy's axes (2) the alias of dims
        var p_at = a.alias(1, 2, "dims", "axes")
        if a.nil(p_at):
            raise Error("TypeError: permute() missing the argument dims (or its NumPy name axes)")
        _append(ints, a.axes(p_at))
    elif op == _SOP_RESHAPE:
        hs.append(session_h(a, 0))
        var dims = a.ints(1, "shape")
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
        hs.append(session_h(a, 0))
        if op == _SOP_FLATTEN:
            # lane w642 (N5, defect 14): torch.flatten(input, start_dim=0, end_dim=-1)
            ints.append(1)
            ints.append(a.integer(1, "start_dim"))
            ints.append(a.integer(2, "end_dim"))
        elif op == _SOP_SQUEEZE:
            # lane w642b (N6): torch.squeeze(input, dim=None), NumPy's axis (2) the alias
            var listed = a.axes(a.alias(1, 2, "dim", "axis"))
            if len(listed) == 0:
                ints.append(2)
            else:
                # lane w647 (row 14): torch leaves a listed dim whose size is not 1 as it is (it was refused): only
                # the listed size-1 dims are squeezed; none of them, a free view of the same shape. An axis outside
                # the rank stays listed, for the operation's own refusal. Shape words, once per call
                var sh = s.shape_nd(hs[0])
                var kept = List[Int]()
                for k in range(len(listed)):  # small-loop(at most 8 listed dims): shape words, no data
                    var ax = listed[k] + sh.ndim if listed[k] < 0 else listed[k]
                    if ax < 0 or ax >= sh.ndim or sh.d[ax] == 1:
                        kept.append(listed[k])
                if len(kept) == 0:
                    ints.append(0)
                    for k in range(sh.ndim):  # small-loop(the rank, at most 8): shape words, no data
                        ints.append(sh.d[k])
                else:
                    ints.append(2)
                    _append(ints, kept)
        else:
            # lane w642b (N6): torch.unsqueeze(input, dim), NumPy's axis (2) the alias
            ints.append(3)
            ints.append(_dim_required(a, 1, 2, "unsqueeze"))
    elif op == _SOP_SUM or op == _SOP_MEAN or op == _SOP_MAX or op == _SOP_ANY or op == _SOP_ALL:
        code = 35 if op == _SOP_SUM else (36 if op == _SOP_MEAN else (37 if op == _SOP_MAX else 74))
        hs.append(session_h(a, 0))
        if code == 74:
            ints.append(1 if op == _SOP_ALL else 0)
        # lane w642b (N6): torch's dim (1) / keepdim (2), NumPy's axis (3) / keepdims (4) their aliases
        ints.append(a.keep(a.alias(2, 4, "keepdim", "keepdims")))
        _append(ints, a.axes(a.alias(1, 3, "dim", "axis")))
    elif op == _SOP_SOFTMAX or op == _SOP_LOG_SOFTMAX:
        hs.append(session_h(a, 0))
        # lane w642b (N6): dim (None: the last axis), NumPy's axis (2) the alias
        var axis = _dim_or(a, 1, 2, -1)
        code = 17 if op == _SOP_SOFTMAX else 18
        if axis != -1:
            code = 42 if op == _SOP_SOFTMAX else 43
            ints.append(axis)
    elif op == _SOP_CONCAT:
        # lane w642b (N6, row 13): Session.cat(tensors, dim=0), torch's name; NumPy's axis (2) the alias of dim
        code = 39
        _append(hs, a.ints(0, "handle", 1))
        if len(hs) == 0:
            raise Error("ValueError: cat needs at least one tensor")
        ints.append(_dim_or(a, 1, 2, 0))
    elif op == _SOP_SPLIT:
        hs.append(session_h(a, 0))
        # lane w642b (N6): torch.split(tensor, split_size_or_sections, dim=0), NumPy's axis (3) the alias
        var axis = _dim_or(a, 2, 3, 0)
        var count: Int
        var tail = List[Int]()
        if a.is_int(1):
            count = a.integer(1, "sections", 1)
            tail.append(1)
            tail.append(count)
        else:
            var sizes = a.ints(1, "sizes", 1)
            count = len(sizes)
            if count == 0:
                raise Error("ValueError: sizes must list at least one length")
            tail.append(0)
            _append(tail, sizes)
        var views = session_split[E, KIND](sid, hs, axis, tail, count, fs)
        sink.put_ids("views", views)
        return True
    elif op == _SOP_EMBEDDING or op == _SOP_TAKE:
        # ops door:1453: the index operand is an ids() tensor (an int id); an index ARRAY given directly is the
        # door's other form (program_input over the array): through C it is the array block's first array.
        # lane w642 (PyTorch alignment N4): embedding takes torch's F.embedding order, (input, weight, ...): the
        # ids at slot 0, the table at slot 1; the words handed to the op are the same
        if op == _SOP_TAKE:
            # lane w642 (N5, defect 13): torch.take(input, index), input read flat, the result index's shape; the
            # axis form of before is Session.index_select (the same launch)
            # TOMBSTONE: Session.take's axis= (slices along an axis, slot 2) deleted 2026-12-21 by lane w642 (the axis
            # form is index_select); code recoverable at this lane's base, lane/w506 b32436ef50.
            var take_index = a.integer(1, "index", 1)
            sink.put_int(0, "result", session_take_flat(s, session_h(a, 0), take_index, List[Int](),
                                                         rn_dims(s.shape_nd(take_index))))
            return True
        code = 32
        hs.append(session_h(a, 1))
        var option = -1 if a.nil(2) else a.integer(2, "padding_idx")
        if not a.nil(2) and option < 0:
            raise Error("ValueError: padding_idx must be >= 0")
        var emb_ids = a.integer(0, "handle", 1)
        hs.append(emb_ids)
        ints.append(option)
        session_embedding_options(a, ints, fs)
        # lane w642b (N6 item 5): torch.nn.functional.embedding returns input.shape + (D,); operation 32 gives the
        # (n, D) rows of the flat ids, which is that shape for a 1-D input. An input of rank 2 or more takes one free
        # view (operation 33, reshape) to its own shape plus D: one shape read per call, nothing for a 1-D input.
        var emb_shape = s.shape_nd(emb_ids)
        if emb_shape.ndim >= 2:
            var rows = s.op(code, hs, ints, fs)
            var view_words: List[Int] = [0]
            _append(view_words, rn_dims(emb_shape))
            var table_shape = s.shape_nd(hs[0])
            view_words.append(table_shape.d[table_shape.ndim - 1])
            var view_hs: List[Int] = [rows]
            fs.clear()  # (max_norm's words were the embedding's)
            sink.put_int(0, "result", s.op(33, view_hs, view_words, fs))
            return True
    elif op == _SOP_CONV2D or op == _SOP_LINEAR:
        code = 44 if op == _SOP_CONV2D else 19
        hs.append(a.integer(0, "input", 1))
        hs.append(a.integer(1, "weight", 1))
        if not a.nil(2):
            hs.append(a.integer(2, "bias", 1))
        if op == _SOP_CONV2D:
            # ops door:1481: int stride / padding and dilation 1 keep OPS_CONV2D's old words; anything else 131
            if a.is_int(3) and a.is_int(4) and a.is_int(5) and a.integer(5, "dilation", 1) == 1:
                ints.append(a.integer(3, "stride", 1))
                ints.append(a.integer(4, "padding", 0))
                ints.append(a.integer(6, "groups", 1))
            else:
                code = OPS_CONV2D_ND
                _append(ints, _conv_words(a, 2, "conv2d", s.shape_nd(hs[1])))
        else:
            var act = String("none") if a.nil(3) else a.word(3)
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
            # lane w601 (PyTorch alignment N1): the weight is torch's F.linear (outputs, inputs), read
            # transposed through the GEMM's strides by OPS_LINEAR's layout word (no copy per call)
            ints.append(1)
    elif op == _SOP_MAX_POOL2D and a.truthy(6):
        _pool_with_indices(s, session_h(a, 0), OPS_POOL_MAX2D, _pool_words(a, 2, True), sink)
        return True
    elif op == _SOP_MAX_POOL2D or op == _SOP_AVG_POOL2D:
        hs.append(session_h(a, 0))
        if _pool2d_plain_args(a, op == _SOP_MAX_POOL2D):
            code = 45 if op == _SOP_MAX_POOL2D else 46
            var kernel = a.integer(1, "kernel_size", 1)
            ints.append(kernel)
            ints.append(kernel if a.nil(2) else a.integer(2, "stride", 1))
        else:
            var pool2d = _pool_words(a, 2, op == _SOP_MAX_POOL2D)
            if _pool2d_plain(pool2d, op == _SOP_MAX_POOL2D):
                code = 45 if op == _SOP_MAX_POOL2D else 46
                ints.append(pool2d[0])
                ints.append(pool2d[2])
            else:
                code = OPS_POOL_MAX2D if op == _SOP_MAX_POOL2D else OPS_POOL_AVG2D
                _append(ints, pool2d)
    elif op == _SOP_GELU:
        code = 49
        hs.append(session_h(a, 0))
        var approx = a.word(1)
        if approx != "none" and approx != "tanh":
            raise Error("ValueError: approximate must be 'none' or 'tanh'")
        ints.append(1 if approx == "tanh" else 0)
    # TOMBSTONE: Session.clip (query 103, operation 56) deleted 2026-12-21 by lane w642b (PyTorch alignment N6, AGENTS.md
    # "No duplicates"): torch's clamp(x, min, max) is the one name (tensor_ops.mojo tns_clamp); code recoverable at
    # lane/w642-nn-n4 b7170fd4c8. docs/TOMBSTONES.md "Session's second spellings deleted".
    elif (op == _SOP_EQUAL or op == _SOP_NOT_EQUAL or op == _SOP_GREATER or op == _SOP_GREATER_EQUAL
          or op == _SOP_LESS or op == _SOP_LESS_EQUAL):
        code = 69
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
        if not a.is_int(1):
            # lane w1453: `other` a number (the note at the arithmetic operations above); one kind read a call
            var x = session_h(a, 0, "input")
            var y = _number_operand(s, x, a.real(1, "TypeError: other must be a tensor of this session or a number"))
            sink.put_int(0, "result", _with_number(s, code, x, y, ints))
            return True
        hs.append(session_h(a, 0))
        hs.append(session_h(a, 1))
    elif op == _SOP_LOGICAL_NOT or op == _SOP_LOGICAL_AND or op == _SOP_LOGICAL_OR:
        code = 70
        hs.append(session_h(a, 0))
        if op != _SOP_LOGICAL_NOT:
            hs.append(session_h(a, 1))
        ints.append(0 if op == _SOP_LOGICAL_NOT else (1 if op == _SOP_LOGICAL_AND else 2))
    elif op == _SOP_ARGMAX:
        # lane w642 (PyTorch alignment N5 defect 11, N6): torch.argmax(input, dim=None, keepdim=False), then
        # Mojolearn's keyword-only int32 (3) and NumPy's names axis (4) / keepdims (5) as aliases of dim / keepdim.
        # dim=None (the default) is the index into the flattened input (tensor_ops.mojo tns_arg_best, argmin's body)
        var d_at = a.alias(1, 4, "dim", "axis")
        var k_at = a.alias(2, 5, "keepdim", "keepdims")
        sink.put_int(0, "result", tns_arg_best(s, session_h(a, 0), not a.nil(d_at),
                                               0 if a.nil(d_at) else a.integer(d_at, "dim"), a.truthy(k_at),
                                               a.truthy(3), False))
        return True
    elif op == _SOP_PAD:
        # lane w642 (PyTorch alignment N5, defect 12): torch.nn.functional.pad(input, pad, mode='constant',
        # value=None): `pad` lists (before, after) pairs from the LAST axis backwards, covering the last len(pad) // 2
        # axes. Converted here, once per call, to the importer's words (every axis's before count, then every axis's
        # after count: autograd/import_api.mojo imp_pad unchanged); the one metadata read is input's rank
        code = 73
        hs.append(session_h(a, 0))
        var torch_pad = a.ints(1, "pad")
        var pairs = len(torch_pad) // 2
        if len(torch_pad) == 0 or len(torch_pad) % 2 != 0:
            raise Error("ValueError: pad: pad must list (before, after) pairs of counts, from the last axis")
        var pad_rank = s.shape_nd(hs[0]).ndim
        if pad_rank < 1 or pairs > pad_rank:
            raise Error("ValueError: pad: pad lists " + String(pairs) + " (before, after) pairs for a tensor of "
                        + String(pad_rank) + " dimensions")
        var pad_words = List[Int](length=2 * pad_rank, fill=0)
        for p in range(pairs):  # small-loop(pad's pairs: at most eight axes): admission words
            pad_words[pad_rank - 1 - p] = torch_pad[2 * p]
            pad_words[2 * pad_rank - 1 - p] = torch_pad[2 * p + 1]
        _append(ints, pad_words)
        if not a.nil(2):
            var pad_mode = _pad_mode(a, 2, 3)
            if pad_mode != 0:
                code = OPS_PAD_MODE
                ints.insert(0, pad_mode)
        if code == 73:
            if a.nil(3):
                fs.append(Float32(0))
            elif s.int_words[s._slot(hs[0])]:
                fs = tns_integer_fill(
                    a.real(3, "TypeError: value must be a native real scalar without conversion hooks"))
            else:
                fs.append(a.f32(3, "value"))
    elif op == _SOP_CUMSUM:
        code = 75
        hs.append(session_h(a, 0))
        # lane w642b (N6): torch.cumsum(input, dim), NumPy's axis (4) the alias
        ints.append(_dim_required(a, 1, 4, "cumsum"))
        ints.append(Int(a.truthy(2)))
        ints.append(Int(a.truthy(3)))
    elif op == _SOP_INDEX:
        code = 76
        hs.append(session_h(a, 0))
        var indices = a.ints(1, "indices", 1)
        if len(indices) < 1 or len(indices) > 8:
            raise Error("ValueError: index takes one to eight index tensors")
        _append(hs, indices)
        if a.nil(2):
            for k in range(len(indices)):  # small-loop(indices: at most eight index axes): metadata only
                ints.append(k)
        else:
            _append(ints, a.ints(2, "axes"))
        if len(ints) != len(indices):
            raise Error("ValueError: index takes one axis for each index tensor")
    elif op == _SOP_LAYER_NORM:
        # lane w642 (PyTorch alignment N4): torch's F.layer_norm(input, normalized_shape, weight=None, bias=None,
        # eps=1e-5): slots 0-4. normalized_shape goes to the op as its one int word (the op compares it with the last
        # axis it reads anyway); a weight or bias given as None is a constant (1, features) of ones or zeros made here,
        # paid only by the caller who leaves it out
        code = 20
        var features = _normalized_features(a, 1, "layer_norm")
        var eps = a.f32(4, "eps")
        if not eps > 0:
            raise Error("ValueError: eps must be positive")
        var ln_input = a.integer(0, "input", 1)
        var ln_weight = _norm_affine(s, a, 2, "weight", features, Float32(1))
        var ln_bias = _norm_affine(s, a, 3, "bias", features, Float32(0))
        hs.append(ln_input)
        hs.append(ln_weight)
        hs.append(ln_bias)
        ints.append(features)
        fs.append(eps)
    elif op == _SOP_TRANSFORMER_SOFTMAX:
        if not a.is_int(0):
            raise Error("TypeError: transformer handles must be exact native integers")
        code = 80
        hs.append(a.integer(0, "input", 1))
    elif op == _SOP_TRANSFORMER_LINEAR:
        if not a.is_int(0) or not a.is_int(1):
            raise Error("TypeError: transformer handles must be exact native integers")
        code = 79
        hs.append(a.integer(0, "input", 1))
        hs.append(a.integer(1, "weight", 1))
    elif op == _SOP_RMS_NORM:
        # lane w642 (PyTorch alignment N4): torch's F.rms_norm(input, normalized_shape, weight=None, eps=None):
        # slots 0-3; eps None is float32's machine epsilon (torch.finfo(torch.float32).eps, 2**-23)
        if not a.is_int(0) or not (a.nil(2) or a.is_int(2)):
            raise Error("TypeError: transformer handles must be exact native integers")
        if not (a.nil(3) or a.is_float(3) or a.is_int(3)):
            raise Error("TypeError: RMSNorm epsilon must be an exact native scalar")
        code = 77
        var rms_features = _normalized_features(a, 1, "rms_norm")
        var rms_input = a.integer(0, "input", 1)
        var rms_weight = _norm_affine(s, a, 2, "weight", rms_features, Float32(1))
        hs.append(rms_input)
        hs.append(rms_weight)
        ints.append(rms_features)
        fs.append(_FLOAT32_EPS if a.nil(3) else Float32(a.real(3, "")))
    elif op == _SOP_ROTARY:
        if not a.is_int(0) or not a.is_int(1) or not a.is_int(2):
            raise Error("TypeError: rotary handles and positions must be exact native integers")
        if not (a.is_float(3) or a.is_int(3)):
            raise Error("TypeError: rotary theta must be an exact native scalar")
        code = 78
        hs.append(a.integer(0, "input", 1))
        ints.append(a.integer(1, "head_dim", 1))
        ints.append(a.integer(2, "offset", 0))
        fs.append(a.f32(3, "theta"))
    elif op == _SOP_DROPOUT:
        code = 21
        hs.append(session_h(a, 0))
        var prob = a.f32(1, "p")
        if not (prob >= 0 and prob < 1):
            raise Error("ValueError: p must be in [0, 1)")
        fs.append(prob)
        a.draw_words(2, "counter", s.draws, ints)
    elif op == _SOP_PERMUTATION:
        code = 23
        ints.append(a.integer(0, "n", 1))
        a.draw_words(1, "epoch", s.draws, ints)
    # TOMBSTONE: Session.gather_rows (query 124, operation 22) deleted 2026-12-23 by lane w647 (PyTorch alignment, AGENTS.md
    # "No duplicates"): index_select(input, 0, index) gathers the rows randperm's integer ids name (torch's
    # x[torch.randperm(n)[i:j]]); code recoverable at lane/w647-nn-join 54d8c8cd79. docs/TOMBSTONES.md
    # "Session.pow_scalar and gather_rows deleted".
    # TOMBSTONE: Session.bce_with_logits (query 128, operation 27 from the Session) deleted 2026-12-21 by lane w642b
    # (PyTorch alignment N6, "No duplicates"): binary_cross_entropy_with_logits (session-ops-rest) is the one name;
    # code recoverable at lane/w642-nn-n4 b7170fd4c8. docs/TOMBSTONES.md "Session's second spellings deleted".
    elif op == _SOP_MSE or op == _SOP_MAE or op == _SOP_HUBER or op == _SOP_CROSS_ENTROPY:
        code = 24 if op == _SOP_MSE else (25 if op == _SOP_MAE else (26 if op == _SOP_HUBER else 28))
        hs.append(session_h(a, 0))
        hs.append(session_h(a, 1))
        # lane w601 (PyTorch alignment N2): cross_entropy takes torch's F.cross_entropy order, (input, target,
        # weight (one per CLASS), size_average, ignore_index=-100, reduce, reduction, label_smoothing), then
        # Mojolearn's keyword-only probabilities (8) and position_weight (9, one value per position)
        var is_ce = op == _SOP_CROSS_ENTROPY
        # lane w642 (N4): huber_loss takes torch's order (input, target, reduction, delta, weight): reduction at 2 as
        # the other losses, delta 3, weight 4
        var reduction = a.word(6 if is_ce else 2)
        if is_ce and not (a.nil(3) and a.nil(5)):
            # lane w1415: torch's deprecated size_average (3) and reduce (5), read as torch reads them (None is True) and
            # as the loss classes do (autograd/sequential_loss_spec.mojo): once per call, two kinds read where they are left out
            if reduction != "mean":
                raise Error("ValueError: cross_entropy: give reduction or PyTorch's deprecated size_average / reduce, "
                            + "not both")
            if not (a.nil(5) or a.truthy(5)):
                reduction = String("none")
            elif not (a.nil(3) or a.truthy(3)):
                reduction = String("sum")
        if reduction != "mean" and reduction != "sum" and reduction != "none":
            raise Error("ValueError: reduction must be 'mean', 'sum' or 'none'")
        # 'none' (losses.REDUCTION_NONE, 3): the per-element (cross_entropy: per-position) losses themselves
        ints.append(0 if reduction == "mean" else (1 if reduction == "sum" else 3))
        var delta = Float32(1)
        if op == _SOP_HUBER:
            delta = a.f32(3, "delta")
            if not delta > 0:
                raise Error("ValueError: delta must be positive")
            fs.append(delta)
        # the per-element (cross_entropy: per-position) weight's slot: huber 4, cross_entropy's position_weight 9
        var weight = 4 if op == _SOP_HUBER else (9 if is_ce else 3)
        # cross_entropy's class weight (torch's weight=), its slot 2
        var class_at = 2
        var soft = False
        # cross_entropy's torch options (2026-12-16; lane w601: torch's order): ignore_index (4, torch's -100 by
        # default), label_smoothing (7), the class weight (2); given (or reduction='none' with probabilities) they take
        # the general bodies' codes, otherwise the codes of before, word for word. ignore_index=None (every code a
        # class) keeps the fused row codes for class codes; ignore_index applies to class codes only (torch: not to
        # a target of class probabilities)
        var ce_options = False
        var ce_ignore = False
        var ce_smooth = Float32(0)
        if is_ce:
            soft = a.truthy(8)
            ce_ignore = not a.nil(4)
            if ce_ignore and not a.is_int(4):
                raise Error("TypeError: cross_entropy: ignore_index must be an integer or None")
            ce_smooth = a.f32(7, "label_smoothing")
            if not (ce_smooth >= Float32(0) and ce_smooth <= Float32(1)):
                raise Error("ValueError: cross_entropy: label_smoothing must be in [0, 1], got " + String(ce_smooth))
            ce_options = (ce_smooth > Float32(0) or not a.nil(class_at) or (ce_ignore and not soft)
                          or (soft and ints[0] == 3))
            # lane w601a: class codes with no smoothing and no position weight (the DEFAULT call, ignore_index=-100,
            # and torch's per-class weight) stay on the fused code 28 (Tape.cross_entropy_classes: one row launch,
            # the fold, one one-word step; ignore and weight read once here). Its words: ints [reduction, ignore
            # given, ignore_index, class weight given], handles [logits, codes, (class weight)]. Smoothing,
            # probabilities and the position weight keep the general bodies below.
            if not soft and ce_smooth == Float32(0) and a.nil(weight):
                ce_options = False
                ints.append(1 if ce_ignore else 0)
                ints.append(a.integer(4, "ignore_index") if ce_ignore else 0)
                ints.append(0 if a.nil(class_at) else 1)
                if not a.nil(class_at):
                    hs.append(a.integer(class_at, "weight", 1))
        if ce_options:
            var red_word = ints[0]
            ints.clear()
            fs.clear()
            if soft:
                # [logits, target distribution, (position weight), (class weight)], ints [reduction, position
                # weight given, class weight given], floats [label_smoothing]
                code = OPS_SOFT_CROSS_ENTROPY_OPTIONS
                ints.append(red_word)
                ints.append(0 if a.nil(weight) else 1)
                ints.append(0 if a.nil(class_at) else 1)
            else:
                # [logits, codes, (class weight), (position weight)], ints [reduction, ignore given, ignore_index,
                # class weight given, position weight given], floats [label_smoothing]
                code = SOR_CE_CLASSES
                ints.append(red_word)
                ints.append(1 if ce_ignore else 0)
                ints.append(a.integer(4, "ignore_index") if ce_ignore else 0)
                ints.append(0 if a.nil(class_at) else 1)
                ints.append(0 if a.nil(weight) else 1)
            if soft:
                if not a.nil(weight):
                    hs.append(a.integer(weight, "position_weight" if is_ce else "weight", 1))
                if not a.nil(class_at):
                    hs.append(a.integer(class_at, "weight", 1))
            else:
                if not a.nil(class_at):
                    hs.append(a.integer(class_at, "weight", 1))
                if not a.nil(weight):
                    hs.append(a.integer(weight, "position_weight" if is_ce else "weight", 1))
            fs.append(ce_smooth)
        elif soft:
            code = OPS_SOFT_CROSS_ENTROPY
            if not a.nil(weight):
                hs.append(a.integer(weight, "position_weight", 1))
                code = OPS_SOFT_CROSS_ENTROPY_WEIGHTED
        elif not a.nil(weight):
            hs.append(a.integer(weight, "position_weight" if is_ce else "weight", 1))
            var red = ints[0]
            ints.clear()
            ints.append(code)
            ints.append(red)
            fs.clear()
            fs.append(delta)
            code = OPS_WEIGHTED_LOSS
    elif op == _SOP_SMALL_MLP:
        code = 88
        hs.append(a.integer(0, "input", 1))
        hs.append(a.integer(1, "weight1", 1))
        hs.append(a.integer(2, "bias1", 1))
        hs.append(a.integer(3, "weight2", 1))
        hs.append(a.integer(4, "bias2", 1))
    elif op == _SOP_CONV_BLOCK:
        code = 90
        hs.append(a.integer(0, "input", 1))
        hs.append(a.integer(1, "weight", 1))
        hs.append(a.integer(2, "bias", 1))
        ints.append(a.integer(3, "padding", 0))
        ints.append(0 if a.nil(4) else 1)
        ints.append(1 if a.nil(4) else a.integer(4, "pool_size", 1))
    elif op == _SOP_CONV_LINEAR:
        code = 91
        hs.append(a.integer(0, "input", 1))
        hs.append(a.integer(1, "weight", 1))
        hs.append(a.integer(2, "bias", 1))
    elif op == _SOP_LM_EMBEDDING:
        code = 93
        hs.append(a.integer(0, "table", 1))
        hs.append(a.integer(1, "ids", 1))
        if not a.nil(2) and a.integer(2, "padding_idx") < 0:
            raise Error("ValueError: padding_idx must be >= 0")
        ints.append(-1 if a.nil(2) else a.integer(2, "padding_idx", 0))
    elif op == _SOP_LM_HEAD_LOSS:
        code = 87
        hs.append(a.integer(0, "hidden", 1))
        hs.append(a.integer(1, "weight", 1))
        hs.append(a.integer(2, "codes", 1))
        # ignore_index (3): torch's -100 by default; None ignores no code (every code must then be a token)
        if not a.nil(3) and not a.is_int(3):
            raise Error("TypeError: lm_head_loss: ignore_index must be an integer or None")
        ints.append(0 if a.nil(3) else 1)
        ints.append(0 if a.nil(3) else a.integer(3, "ignore_index"))
    elif op == _SOP_ACCURACY or op == _SOP_LOG_LOSS or op == _SOP_ROC_AUC:
        var metric = 1 if op == _SOP_ACCURACY else (2 if op == _SOP_LOG_LOSS else 3)
        hs.append(session_h(a, 0))
        hs.append(session_h(a, 1))
        sink.value = Float64(s.metric(metric, hs))
        return True
    elif op == _SOP_ATTENTION_QKV:
        # lane w642 (PyTorch alignment N4): torch's scaled_dot_product_attention order, (query, key, value,
        # attn_mask, dropout_p, is_causal, scale, enable_gqa): slots 0-7, read once per call
        code = 122
        hs.append(a.integer(0, "query", 1))
        hs.append(a.integer(1, "key", 1))
        hs.append(a.integer(2, "value", 1))
        var mask_kind = 0
        if not a.nil(3):
            var mask_handle = a.integer(3, "attn_mask", 1)
            hs.append(mask_handle)
            mask_kind = 1 if s.int_words[s._slot(mask_handle)] else 2
        var dropped = Float32(0) if a.nil(4) else _sor_dropout_p(a, 4, "attention")
        ints.append(Int(a.truthy(5)))
        ints.append(0 if a.nil(6) else 1)
        ints.append(mask_kind)
        # torch's enable_gqa=False (the default): query heads that differ from the key/value heads raise
        ints.append(Int(a.truthy(7)))
        fs.append(Float32(0) if a.nil(6) else a.f32(6, "scale"))
        if dropped != Float32(0):  # (lane w1415; without it the one operation below, as before)
            sink.put_int(0, "result", _attention_dropped(s, hs, ints, fs, dropped))
            return True
    elif op == _SOP_SCATTER_ADD:
        code = OPS_SCATTER_ADD
        if not a.is_int(2):
            raise Error("TypeError: scatter_add: index must be an integer tensor made with Session.ids")
        hs.append(a.integer(0, "input", 1))
        hs.append(a.integer(2, "index", 1))
        hs.append(a.integer(3, "src", 1))
        ints.append(a.integer(1, "dim"))
    elif op == _SOP_SEGMENT_SUM or op == _SOP_SEGMENT_MEAN or op == _SOP_SEGMENT_MAX:
        code = OPS_SEGMENT_SUM + (0 if op == _SOP_SEGMENT_SUM else (1 if op == _SOP_SEGMENT_MEAN else 2))
        if not a.is_int(1):
            raise Error("TypeError: segment_ids must be an integer tensor made with Session.ids")
        hs.append(a.integer(0, "data", 1))
        hs.append(a.integer(1, "segment_ids", 1))
        ints.append(a.integer(2, "num_segments"))
    elif op == _SOP_INTERPOLATE and _resample_wanted(a):
        # 'bicubic', 'trilinear', 'area', 'nearest-exact' and antialias=True: the separable resampling body
        # (autograd/session_resample.mojo); the other modes keep OPS_INTERPOLATE below, word for word
        code = OPS_RESAMPLE
        hs.append(a.integer(0, "input", 1))
        _append(ints, _resample_words(a))
        var rs = _resample_scales(a)
        for k in range(3):  # small-loop(three scale slots): admission words
            fs.append(rs[k])
    elif op == _SOP_INTERPOLATE:
        code = OPS_INTERPOLATE
        hs.append(a.integer(0, "input", 1))
        _append(ints, _interpolate_words(a))
        var scales = _interpolate_scales(a)
        fs.append(scales[0])
        fs.append(scales[1])
        fs.append(scales[2])
    elif op == _SOP_PIXEL_SHUFFLE:
        code = OPS_PIXEL_SHUFFLE
        hs.append(a.integer(0, "input", 1))
        ints.append(a.integer(1, "upscale_factor", 1))
    elif op == _SOP_PIXEL_UNSHUFFLE:
        code = OPS_PIXEL_UNSHUFFLE
        hs.append(a.integer(0, "input", 1))
        ints.append(a.integer(1, "downscale_factor", 1))
    elif op == _SOP_CONV1D or op == _SOP_CONV3D:
        code = OPS_CONV1D if op == _SOP_CONV1D else OPS_CONV3D
        hs.append(a.integer(0, "input", 1))
        hs.append(a.integer(1, "weight", 1))
        if not a.nil(2):
            hs.append(a.integer(2, "bias", 1))
        _append(ints, _conv_words(a, 1 if op == _SOP_CONV1D else 3, "conv1d" if op == _SOP_CONV1D else "conv3d",
                                  s.shape_nd(hs[1])))
    elif op == _SOP_CONV_TRANSPOSE1D or op == _SOP_CONV_TRANSPOSE2D or op == _SOP_CONV_TRANSPOSE3D:
        var n = 1 if op == _SOP_CONV_TRANSPOSE1D else (2 if op == _SOP_CONV_TRANSPOSE2D else 3)
        code = OPS_CONV_TRANSPOSE1D if n == 1 else (OPS_CONV_TRANSPOSE2D if n == 2 else OPS_CONV_TRANSPOSE3D)
        hs.append(a.integer(0, "input", 1))
        hs.append(a.integer(1, "weight", 1))
        if not a.nil(2):
            hs.append(a.integer(2, "bias", 1))
        _append(ints, _conv_transpose_words(a, n, "conv_transpose" + String(n) + "d"))
    elif op == _SOP_MAX_POOL1D or op == _SOP_AVG_POOL1D or op == _SOP_MAX_POOL3D or op == _SOP_AVG_POOL3D:
        var pool_max = op == _SOP_MAX_POOL1D or op == _SOP_MAX_POOL3D
        var pool_n = 1 if (op == _SOP_MAX_POOL1D or op == _SOP_AVG_POOL1D) else 3
        if pool_max and a.truthy(6):
            _pool_with_indices(s, a.integer(0, "input", 1), OPS_POOL_MAX1D if pool_n == 1 else OPS_POOL_MAX3D,
                               _pool_words(a, pool_n, True), sink)
            return True
        hs.append(a.integer(0, "input", 1))
        _append(ints, _pool_words(a, pool_n, pool_max))
        if pool_n == 1:
            code = OPS_POOL_MAX1D if pool_max else OPS_POOL_AVG1D
        else:
            code = OPS_POOL_MAX3D if pool_max else OPS_POOL_AVG3D
    elif (op == _SOP_ADAPTIVE_AVG_POOL1D or op == _SOP_ADAPTIVE_AVG_POOL2D or op == _SOP_ADAPTIVE_MAX_POOL1D
          or op == _SOP_ADAPTIVE_MAX_POOL2D):
        var adapt_max = op == _SOP_ADAPTIVE_MAX_POOL1D or op == _SOP_ADAPTIVE_MAX_POOL2D
        var adapt_n = 2 if (op == _SOP_ADAPTIVE_AVG_POOL2D or op == _SOP_ADAPTIVE_MAX_POOL2D) else 1
        var sizes = _adaptive_sizes(a, 1, adapt_n)
        if adapt_max and a.truthy(2):
            var aw: List[Int] = [adapt_n, sizes[0], sizes[1] if adapt_n == 2 else 0]
            _pool_with_indices(s, a.integer(0, "input", 1), OPS_POOL_ADAPTIVE_MAX, aw, sink)
            return True
        hs.append(a.integer(0, "input", 1))
        ints.append(adapt_n)
        ints.append(sizes[0])
        ints.append(sizes[1] if adapt_n == 2 else 0)
        code = OPS_POOL_ADAPTIVE_MAX if adapt_max else OPS_POOL_ADAPTIVE_AVG
    elif op == _SOP_ADAPTIVE_AVG_POOL3D:
        code = OPS_POOL_ADAPTIVE_AVG3D
        hs.append(a.integer(0, "input", 1))
        _append(ints, _adaptive_sizes(a, 1, 3))
    elif op == _SOP_SEQUENCE_MASK:
        code = OPS_SEQUENCE_MASK
        hs.append(a.integer(0, "lengths", 1))
        ints.append(a.integer(1, "max_length"))
    elif op == _SOP_TOPK:
        # ops door:1829: the indices (181), then the values as gather(x, axis, indices) (182)
        var tx = a.integer(0, "input", 1)
        var tk = a.integer(1, "k", 1)
        # lane w642b (N6): torch.topk(input, k, dim=-1, ...), NumPy's axis (5) the alias of dim
        var taxis = _dim_or(a, 2, 5, -1)
        hs.append(tx)
        ints.append(tk)
        ints.append(taxis)
        ints.append(Int(a.truthy(3)))
        var tidx = s.op(OPS_TOPK_INDICES, hs, ints, fs)
        hs.clear()
        hs.append(tx)
        hs.append(tidx)
        ints.clear()
        ints.append(taxis)
        var tval = s.op(OPS_GATHER_AXIS, hs, ints, fs)
        sink.put_int(0, "values", tval)
        sink.put_int(1, "indices", tidx)
        return True
    elif op == _SOP_GATHER:
        code = OPS_GATHER_AXIS
        if not a.is_int(2):
            raise Error("TypeError: gather: index must be an integer tensor made with Session.ids")
        hs.append(a.integer(0, "input", 1))
        hs.append(a.integer(2, "index", 1))
        # lane w642b (N6): torch.gather(input, dim, index), NumPy's axis (3) the alias of dim
        ints.append(_dim_required(a, 1, 3, "gather"))
    elif op == _SOP_LOGSUMEXP:
        code = OPS_LOGSUMEXP
        # lane w642b (N6): torch.logsumexp(input, dim, keepdim=False), NumPy's axis (3) / keepdims (4) the aliases
        var l_at = a.alias(1, 3, "dim", "axis")
        if a.nil(l_at):
            raise Error("TypeError: logsumexp() missing the argument dim (or its NumPy name axis)")
        if not a.is_int(l_at):
            # lane w647 (row 14): the refusal names the supported form (torch also takes a tuple of dims)
            raise Error("TypeError: logsumexp: dim must be one integer (a tuple of dims is not served: reshape the "
                        + "dims into one, or reduce one dim at a time)")
        hs.append(a.integer(0, "input", 1))
        ints.append(a.integer(l_at, "dim"))
        ints.append(Int(a.truthy(a.alias(2, 4, "keepdim", "keepdims"))))
    elif op >= _SOP_SOR_FIRST and op <= _SOP_SOR_LAST:
        code = sor_admit(op, a, hs, ints, fs, s.draws)
    if code == 0:
        if op >= _SOP_SPF_FIRST and op <= _SOP_SPF_LAST:
            code = _spf_unpack(op, a, hs, ints, fs, s.draws)
        elif op == _SOP_FLIP:
            code = OPS_FLIP
            hs.append(a.integer(0, "input", 1))
            _append(ints, a.ints(1, "dims"))
        elif op >= _SOP_GNN_FIRST and op <= _SOP_GNN_LAST:
            code = gnn_admit(op, a, hs, ints, fs, s.draws)
        elif op == _SOP_SCATTER_ND:
            if not a.is_text(3):
                raise Error("TypeError: scatter_nd: reduction must be a string")
            code = OPS_SCATTER_ND
            hs.append(a.integer(0, "data", 1))
            hs.append(a.integer(1, "indices", 1))
            hs.append(a.integer(2, "updates", 1))
            ints.append(scatter_nd_kind(a.text(3)))
        elif op == _SOP_NMS:
            # ops door:1898: the selected indices (250), then their count (251)
            hs.append(a.integer(0, "boxes", 1))
            hs.append(a.integer(1, "scores", 1))
            ints.append(a.integer(2, "max_output_boxes_per_class"))
            ints.append(a.integer(5, "center_point_box"))
            ints.append(0 if a.nil(4) else 1)
            fs.append(a.f32(3, "iou_threshold"))
            fs.append(Float32(0) if a.nil(4) else a.f32(4, "score_threshold"))
            var nsel = s.op(OPS_NMS, hs, ints, fs)
            hs.clear()
            hs.append(nsel)
            ints.clear()
            fs.clear()
            var ncnt = s.op(OPS_NMS_COUNT, hs, ints, fs)
            sink.put_int(0, "selected", nsel)
            sink.put_int(1, "count", ncnt)
            return True
        elif op >= _SOP_SPX_FIRST and op <= _SOP_SPX_LAST:
            code = _spx_unpack(op, a, hs, ints, fs)
        elif op >= _SOP_TNS_FIRST and op <= _SOP_TNS_LAST:
            tns_admit(s, op, a, sink)
            return True
        elif op == _SOP_EMBEDDING_BAG:
            sink.put_int(0, "result", session_embedding_bag(s, a))
            return True
        else:
            return False
    sink.put_int(0, "result", s.op(code, hs, ints, fs))
    return True
