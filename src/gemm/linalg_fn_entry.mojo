# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LINEAR ALGEBRA'S TYPED FUNCTION ENTRY (lane P3-F3a FN-LINALG, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md
4.4 "a RUN the door sequences" and row F3a of 7.1): the work the Python doors of `mojolearn.linalg`,
`mojolearn.linalg_fast` (has_bf16) and `mojolearn.lowbit` do between their UNPACK and the
kernels, moved into core, Python-free. The generic C function call (core/function_call.mojo) reaches it through the
route row of core/function_rows_f3a.mojo. ONE BODY: the kernels are the column's own tables, called through the
companion entries the route row names by address (never imported here, so this file is the same on every column):

  address 0  the linalg operations table `mojolearn.linalg.v1` (gemm/host/linalg_dispatch.mojo on the CPU column,
             gemm/linalg_dispatch.mojo on a GPU column: the GEMMs, the low-bit codecs, svdvals, qr(mode='r'),
             the profile read-backs)
  address 1  the decomposition kit `mojolearn.x_decomp.native.v1` (x_decomp/descriptor_host.mojo `x_decomp_host_v1`
             / x_decomp/descriptor_device.mojo `x_decomp_device_v1`: the TSQR, geqrf, orgqr, the Jacobi eigh / SVD,
             driven by core/linalg_ops_kit_run.mojo `LinKit`, the Python door's own typed kit)
  address 2  the pharmacometrics table `mojolearn.pkpd.native.v1` (pkpd/pkpd_host.mojo / pkpd/pkpd_device.mojo:
             the matrix exponentials, through pkpd/pkpd_api.mojo `PkpdDriver`)

The hand-tuned kernels are not touched: this file only SEQUENCES them, in the order and with the words of the doors
it replaces (each op names its door); the Python pass switches those doors to this entry and deletes their copies.
The same kernels on the same words in the same order: bits unchanged against the Python path on the same column.

  op  public function(s)                    the door sequence it holds
   0  linalg.matmul                         bindings/linalg_ops_lowbit_door.mojo `_lin_matmul` (:418)
   1  (linalg.numeric_mode, deleted by lane w520-d1: numeric_mode() of the library answers it)
   2  linalg.profile                        `_lin_profile` (:1460)
   3  linalg.require_identical              `lin_require_identical` (:262)
   4  linalg.to_bf16                        `_lin_to_bf16` (:585)
   5  linalg.from_bf16                      `_lin_from_bf16` (:599)
   6  linalg.quantize_int8                  `_lin_quantize_int8` (:640)
   7  linalg.dequantize_int8                `_lin_dequantize_int8` (:647)
   8  linalg.matmul_bf16                    `_lin_matmul_bf16` (:751)
   9  linalg.matmul_int8                    `_lin_matmul_int8` (:685), `_lin_int8_operand` (:666)
  10  linalg.quantize_int15                 `_lin_quantize_int15` (:791)
  11  linalg.dequantize_int15               `_lin_dequantize_int15` (:811)
  12  linalg.matmul_int15                   `_lin_matmul_int15` (:863), `_lin_int15_operand` (:832)
  13  linalg.qr                             bindings/linalg_ops_decomp_door.mojo `_lin_qr` (:496), `_lin_qr_q`, `_lin_qr_kit`
  14  linalg.eigh                           `_lin_eigh` (:355); audit w530-t8a: scipy.linalg.eigh's signature (`_eigh`)
  15  linalg.svdvals                        `_lin_svdvals` (:252), `lin_svdvals_of` (:228)
  16  linalg.svd                            `_lin_svd` (:621), `_lin_svd_kit` (:584)
  17  linalg.expm                           bindings/pkpd_native_door.mojo `_pk_expm` (:109)
  18  linalg.expm_multiply                  `_pk_expm_multiply` (:155) (pharmacometrics.expm / _multiply, second names
                                            of 17 and 18, deleted by lane w520-d1)
  19  retired (linalg_fast.matmul_fused, deleted 2026-12-16)
  20  retired (linalg_fast.has_fused, deleted 2026-12-16)
  21  retired (linalg_fast.has_bf16, removed 2026-12-23 by lane w641: the field has_bf16 of op 2 linalg.profile)
  22  lowbit.widen_bf16                     bindings/lowbit_weight_pyapi_door.mojo (:321)
  23  lowbit.pack_one                       (:335), `low_pack_admitted` (:196)
  24  lowbit.materialize_one                `low_materialize_on` (:165)
  25  lowbit.is_packed                      (:290)
  26  lowbit.format_of                      `low_formats` (:234)
  27  lowbit.pack                           (:356)
  28  lowbit.unpack                         (:344) (lowbit.materialize, its second name, deleted by lane w520-d1)
  29  lowbit.BF16Weight                     (:302, kind 1), `low_admit` (:91)
  30  lowbit.Int8Weight                     (:302, kind 2), `low_exponents` (:110)
  31  models.safetensors.widen_f16          bindings/causal_checkpoint_door.mojo `checkpoint_widen_f16` (:690-760 at
                                            838ad63a2e), its `_lin_from_f16` (bindings/linalg_ops_lowbit_door.mojo :613)
  32  linalg.solve_triangular               (lane w530-t6, no door: scipy.linalg's function) the table's LIN_OP_TRSM
  33  linalg.cholesky                       (lane w530-t6) the table's LIN_OP_CHOL_FACTOR: the Cholesky estimator's body
  34  linalg.cho_factor                     (lane w530-t6) op 33 plus the lower flag
  35  linalg.cho_solve                      (lane w530-t6) the table's LIN_OP_CHOL_SOLVE: the estimator's solve
  36  linalg.eigvalsh                       (audit w530-t8a) op 14's `_eigh` with eigvals_only (SciPy's second name)
  37  linalg.pinv                           (lane w530-t13, scipy.linalg's; renumbered from 36 by audit w530-t13a when
                                            t8a's eigvalsh took 36) op 16's thin SVD on the kit, the pinv cell
  38  linalg.norm                           (lane w530-t13, scipy.linalg's) the kit's XD_NORM (x_decomp/norm_cell.mojo);
                                            the singular-value orders through op 15's svdvals body
  39  linalg.polar                          (lane w530-t13, scipy.linalg's) op 16's thin SVD, then two GEMMs
  40  linalg.orthogonal_procrustes          (lane w530-t13, scipy.linalg's) one GEMM, op 16's SVD, one GEMM, XD_NORM
  41  linalg.null_space                     (lane w729, scipy.linalg's) op 16's SVD, the null columns of Vh^T
  42  linalg.orth                           (lane w729, scipy.linalg's) op 16's thin SVD, the leading columns of U
  43  spatial.procrustes                    (lane w780, scipy.spatial's) two standardizations, then op 40's steps
  44  linalg.to_mxfp8                       (lane w946, no door: OCP Microscaling Formats v1.0) the table's LIN_OP_TO_MX
  45  linalg.from_mxfp8                     (lane w946) the table's LIN_OP_FROM_MX
  46  linalg.to_mxfp4                       (lane w946) op 44 with 4-bit elements
  47  linalg.from_mxfp4                     (lane w946) op 45 with 4-bit elements
  (linalg.inv, det, slogdet, cond and lu are the decomposition table's: x_decomp/fn_entry.mojo, on lu_factor's and
  solve's routes; audit w530-t13a moved cond there so its inverse is linalg.inv's; linalg.eig, eigvals, schur and
  hessenberg have their own table, decomposition/eig_general_fn_entry.mojo)

THE REQUEST (all words borrowed until return; the generic call keeps every buffer):
  addresses (LINALG_FN_ADDRESSES):
     0 1 2   the companion entries above (the address of a `NativeDescriptorCall`; 0: not on this route)
     3 .. 8  inputs 0 .. 5 (the function's arrays in the schema's order; 0: an optional array not given)
     9 .. 12 outputs 0 .. 3 (an ARRAY output's buffer: the caller's dst or the core's; a scalar's frame words)
     13      reserved: the entry's OWN copy of the address words puts its RESULT fields' `List[ResultArray]` here (lane
             W2-CORE: the entry mints its RESULT, audit-p3-f3b SN2 "entry_result": true; the fields whose shape only
             the run knows, a decomposition's factors, a text, are appended to it and minted at the end)
     14      a value lent by address (float64 words: expm_multiply's list `t`), its count in ints 15
     15 .. 20 reserved: the entry's own copy puts here the address of input 0 .. 5's SHAPE BLOCK (N9's form: rank, then
             the extents, Int64; 0 not given), which is the input's rank_pack / extents_pack words at ints 16 + 9 j
     21      a TEXT value lent by address (lowbit.pack_one's `name`), its byte count in ints 15
     22      the ARRAY LIST of a dict of named tensors (LINALG_FN_LIST_WORDS; its count is the table's word 0)
     23      a second value lent by address (float64 words: eigh / eigvalsh's subset_by_value; its count in ints 7)
  ints (LINALG_FN_INTS): 0 .. 7 the params of the op (below), 8 .. 13 the dtype of input 0 .. 5 (MEMBER_* codes;
     LINALG_FN_DT_BF16 / LINALG_FN_DT_I8 for bfloat16 bits / int8 codes, SHARED NEED N1), 14 the column's
     capabilities (the route row's word: LINALG_FN_CAP_BF16), 15 a lent count, 16 + 9 j ..
     24 + 9 j input j's rank and eight extents (rank -1: not given; lane W2-CORE), 70 expm_multiply's num given (1) or
     None (0)
  floats (LINALG_FN_FLOATS): 0 .. 7 the float params of the op (expm_multiply's grid and times)
THE RESULT word: the handle of the RESULT this entry minted (0: no field).

Care: once per call: the doors' checks over the shape words (a handful of compares), at most one quantization or
copy the door makes too, the kernels. Nothing per element in this file but the copies a door makes into its own
output (a kit matrix into the result) and the int15 / int8 operand quantization the door runs. No serial row loop.
State: none (nothing is kept between calls; two libraries in one process share nothing of this file).
"""
from std.memory import unsafe_memcpy
from std.os import getenv
from std.collections import Dict
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.py_str_repr import py_str_repr
from core.native_descriptor_call import native_descriptor_report
from core.entry_table import EntryRef, entry_ref_call
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U16
from core.member_convert import member_convert
from core.member_dtypes import MEMBER_C64, member_dtype_bytes, member_dtype_name
from core.device_write import DEVICE_ARRAY_BIT
from core.result_store import ResultArray, result_mint
from core.result_array import ResultNesting, result_shaped
from core.result_words import result_bytes, result_words  # lane w781: a typed list as a field
from core.tensor_view import shape_text
from x_decomp.linalg_ops_lowbit_run import (
    LIN_OP_GEMM, LIN_OP_GEMM_BF16, LIN_OP_GEMM_INT8, LIN_OP_QUANTIZE_INT8, LIN_OP_DEQUANTIZE_INT8, LIN_OP_GEMM_INT15,
    LIN_OP_QUANTIZE_INT15, LIN_OP_DEQUANTIZE_INT15, LIN_OP_TO_BF16, LIN_OP_FROM_BF16,
    LIN_OP_SVDVALS, LIN_OP_QR_R, LIN_OP_FROM_F16, LIN_OP_LENT,
)
from x_decomp.linalg_ops_kit_run import LinKit, lin_svd_tall_run, lin_svd_hermitian_run, _lin_tsqr_on
# lane w530-t13: linalg.pinv / norm / polar / orthogonal_procrustes (ops 37-40) and the SVD and QR sign rules
from x_decomp.linalg_ops_kit_run import F32_INDEX_MAX, OP_MUL, OP_SELECT, OP_RECIP
from x_decomp.linalg_ops_kit_run import OP_DIV, OP_SUB, OP_SCALE  # lane w780: spatial.procrustes
# lane w890: a call given an array where it lies on the device
from core.device_lent import LentAnswers, device_view, lent_home, publish_words
from core.device_write import on_device
from core.session_context import sequence_ctx
from x_decomp.descriptor_schema import XD_PART_SYM_LOWER, XD_PART_SYM_UPPER
from core.lent_call import LentCall, lent_fill, lent_finite, lent_inputs
from core.lent_sparse import HomeSparse
from x_decomp.linalg_ops_kit_run import OP_LE
from checks.numerics import identical_sqrt
from x_decomp.pinv_cell import pinv_cutoff, pinv_rtol_default
from x_decomp.norm_cell import NORM_SUMSQ, NORM_SUMABS, NORM_MAXABS, NORM_MINABS, NORM_NONZERO, NORM_POWP
# audit w530-t13a: numpy's norm orders over XD_NORM and the svdvals body, one module linalg.norm and linalg.cond share
from x_decomp.matrix_norm_run import (
    NORM_ORD_NONE, NORM_ORD_NUMBER, NORM_ORD_FRO, NORM_ORD_NUC, NORM_ORD_F, norm_inf64, norm_reduce_into,
    matrix_ord_ok, matrix_norms, matrix_norms_there,
)
# lane w530-t6: SciPy's triangular solve and Cholesky functions over the column's linalg table (ops 32-35 below)
from x_decomp.linalg_ops_lowbit_run import LIN_OP_TRSM, LIN_OP_CHOL_FACTOR, LIN_OP_CHOL_SOLVE
# lane w705b: matmul of a stack in one table call, its leading axes' form
from x_decomp.linalg_ops_lowbit_run import LIN_OP_GEMM_STACK
# lane w946: the block-scaled formats' two table operations and the layout of their arrays
from x_decomp.linalg_ops_lowbit_run import LIN_OP_TO_MX, LIN_OP_FROM_MX
from gemm.mx_cells import MX_E2M1, mx_blocks, mx_code_bytes
from core.member_dtypes import MEMBER_U8
from gemm.stack_axes import STACK_AXIS_WORDS, stack_axes_collapsed, stack_axes_words, stack_product_at
from core.host_finite_scan import host_all_finite_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from x_decomp.descriptor_schema import XD_CAPABILITIES, XD_TSQR_R, XD_TSQR_Q, XD_R_SIGNS
from x_decomp.lstsq_pivoted_run import linalg_order_row, linalg_pivot_order
from gemm.contract import (
    GEMM_NUMERICAL_PROFILE, GEMM_NUMERICAL_PROFILE_VERSION, LOWBIT_PROFILE_VERSION, INT15_PROFILE_VERSION, OP_NN, OP_NT,
    OP_TN,
)
# the build's numeric mode: the value the linalg table answers for LIN_OP_LINALG_NUMERIC_MODE (gemm/linalg_dispatch.mojo)
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL, NUMERIC_FAST
from core.accelerator_target import TARGET_HAS_APPLE_GPU
# lane w641 (T3, decision D5): the fast Apple library's BF16 kernels serve linalg.to_bf16 / from_bf16 / matmul_bf16 there
# (the gate's compile-time constant; the kernels' module is imported only inside its branches, false in every identical
# build)
from gemm.afn_apple_gate import AFN_GEMM_BF16_MMA
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_F64_OPEN
# (`gemm_f64_host`, gemm/gemm_f64_fast.mojo, is fast-only: imported inside `_matmul_f64`'s
# `comptime if LINALG_FN_F64_OPEN` branch, never here)
from pkpd.pkpd_api import PkpdDriver
from pkpd.expm_call import PK_NMAX, PK_EXPM_SINGULAR, PK_EXPM_OK, PK_EXPM_NONFINITE, pk_time_grid
from gemm.linalg_expm_wide import EXPM_WIDE_MIN_ORDER, lin_expm_wide, lin_expm_wide_on  # lane w649: expm of one large matrix

comptime LINALG_FN_ABI = "mojolearn.linalg.functions.v1"
comptime LINALG_FN_OPERATION_COUNT = 48
comptime LINALG_FN_ADDRESSES = 24
#: the entry's own copy of the address words, and one more: the call's LentCall, 0 when no array lies on the device
comptime LINALG_FN_CALL = LINALG_FN_ADDRESSES
comptime LINALG_FN_OWN_WORDS = LINALG_FN_ADDRESSES + 1
#: lane W2-CORE (the ONE spelling, W2-GEN's conversion of the linalg / lowbit / pharmacometrics rows): ints 0 .. 15 as
#: before, then input j's [rank, extent 0 .. 7] at ints 16 + 9 j .. 24 + 9 j (its rank_pack / extents_pack: the nine
#: words are N9's shape block; rank -1: not given), then expm_multiply's num None flag at int 70 (none_flag_word: 1
#: given, 0 None; was the in-band -2**63)
comptime LINALG_FN_INTS = 71
comptime LINALG_FN_SHAPE_INT0 = 16
comptime LINALG_FN_NUM_GIVEN = 70
comptime LINALG_FN_FLOATS = 8

#: The operation list a later tool reads (code, public name, the float words' parameter).
comptime LINALG_FN_OPERATIONS = "0 matmul -;2 profile -;3 require_identical -;4 to_bf16 -;5 from_bf16 -;6 quantize_int8 -;7 dequantize_int8 -;8 matmul_bf16 -;9 matmul_int8 -;10 quantize_int15 -;11 dequantize_int15 -;12 matmul_int15 -;13 qr -;14 eigh -;15 svdvals -;16 svd -;17 expm -;18 expm_multiply grid;22 widen_bf16 -;23 pack_one -;24 materialize_one -;25 is_packed -;26 format_of -;27 pack -;28 unpack -;29 BF16Weight -;30 Int8Weight -;31 widen_f16 -;32 solve_triangular -;33 cholesky -;34 cho_factor -;35 cho_solve -;36 eigvalsh -;37 pinv -;38 norm -;39 polar -;40 orthogonal_procrustes -;41 null_space -;42 orth -;43 procrustes -;44 to_mxfp8 -;45 from_mxfp8 -;46 to_mxfp4 -;47 from_mxfp4 -"

#: fast-kernels2 (2026-12-07): matmul's float64 route (gemm/gemm_f64_fast.mojo) exists in a fast GPU library off
#: Apple (no float64 on Metal); in an identical library, the CPU column and Apple the C call casts float64 operands
#: to float32 once at admission (lane core-owed-d: core/function_call.mojo `_admit_view`, the one rule both read).
comptime LINALG_FN_F64_OPEN = MEMBER_ROUTE_F64_OPEN
#: matmul's ints word 15 (the lent count, which matmul does not lend): the product dst's dtype (MEMBER_* code; 0
#: float32). The C call writes MEMBER_F64 there when the product follows float64 inputs (WIRING fast-kernels2); the
#: float64 route runs only then, so a float32 dst is never written with float64 words.
comptime LINALG_FN_OUT_DTYPE = 15
comptime LINALG_FN_MATMUL = 0
# (code 1, linalg.numeric_mode, deleted by lane w520-d1, plan NO_DUPLICATES T7: the library's numeric_mode() answers it)
# TOMBSTONE: W520_D1_WAVE1_SECOND_PATHS (removed API) deleted 2026-12-20 by lane w520-d1; code recoverable at
# 064887f131: linalg.numeric_mode, op 1.
# Restore: ~/mojolearn-evidence/experiments-removed/W520_D1_WAVE1_SECOND_PATHS.patch (docs/TOMBSTONES.md).
comptime LINALG_FN_PROFILE_OP = 2
comptime LINALG_FN_REQUIRE_IDENTICAL = 3
comptime LINALG_FN_TO_BF16 = 4
comptime LINALG_FN_FROM_BF16 = 5
comptime LINALG_FN_QUANTIZE_INT8 = 6
comptime LINALG_FN_DEQUANTIZE_INT8 = 7
comptime LINALG_FN_MATMUL_BF16 = 8
comptime LINALG_FN_MATMUL_INT8 = 9
comptime LINALG_FN_QUANTIZE_INT15 = 10
comptime LINALG_FN_DEQUANTIZE_INT15 = 11
comptime LINALG_FN_MATMUL_INT15 = 12
comptime LINALG_FN_QR = 13
comptime LINALG_FN_EIGH = 14
comptime LINALG_FN_SVDVALS = 15
comptime LINALG_FN_SVD = 16
comptime LINALG_FN_EXPM = 17
comptime LINALG_FN_EXPM_MULTIPLY = 18
# 19 and 20 are retired (linalg_fast.matmul_fused / has_fused, deleted 2026-12-16): the numbers are not reused, so
# every later operation and every recorded descriptor keeps its number.
# 21 is retired (linalg_fast.has_bf16, removed by lane w641 2026-12-23: linalg.profile's field has_bf16)
comptime LINALG_FN_WIDEN_BF16 = 22
comptime LINALG_FN_PACK_ONE = 23
comptime LINALG_FN_MATERIALIZE_ONE = 24
comptime LINALG_FN_IS_PACKED = 25
comptime LINALG_FN_FORMAT_OF = 26
comptime LINALG_FN_PACK = 27
comptime LINALG_FN_UNPACK = 28
comptime LINALG_FN_BF16_WEIGHT = 29
comptime LINALG_FN_INT8_WEIGHT = 30
comptime LINALG_FN_WIDEN_F16 = 31
# lane w530-t6 (2026-12-20): scipy.linalg's triangular solve and Cholesky functions
comptime LINALG_FN_SOLVE_TRIANGULAR = 32
comptime LINALG_FN_CHOLESKY = 33
comptime LINALG_FN_CHO_FACTOR = 34
comptime LINALG_FN_CHO_SOLVE = 35
comptime LINALG_FN_EIGVALSH = 36
# lane w530-t13 (2026-12-20): scipy.linalg's pinv, norm, polar and orthogonal_procrustes (audit w530-t13a: 37-40, after
# t8a's eigvalsh took 36; linalg.cond moved to the decomposition table's operation 10)
comptime LINALG_FN_PINV = 37
comptime LINALG_FN_NORM = 38
comptime LINALG_FN_POLAR = 39
comptime LINALG_FN_ORTHOGONAL_PROCRUSTES = 40
# lane w729 (2026-12-23): scipy.linalg's null_space and orth
comptime LINALG_FN_NULL_SPACE = 41
comptime LINALG_FN_ORTH = 42
# lane w780: scipy.spatial.procrustes, on op 40's steps
comptime LINALG_FN_PROCRUSTES = 43
# lane w946: block-scaled FP8 and FP4 (gemm/mx_cells.mojo)
comptime LINALG_FN_TO_MXFP8 = 44
comptime LINALG_FN_FROM_MXFP8 = 45
comptime LINALG_FN_TO_MXFP4 = 46
comptime LINALG_FN_FROM_MXFP4 = 47

# ---- the request's slots (module note)
comptime LINALG_FN_LIN = 0
comptime LINALG_FN_XD = 1
comptime LINALG_FN_PKPD = 2
comptime LINALG_FN_IN0 = 3
comptime LINALG_FN_OUT0 = 9
comptime LINALG_FN_RESULTS = 13
comptime LINALG_FN_LENT = 14
comptime LINALG_FN_SHAPE0 = 15
comptime LINALG_FN_TEXT = 21
comptime LINALG_FN_TENSORS = 22
comptime LINALG_FN_DTYPE0 = 8
comptime LINALG_FN_CAPS = 14
comptime LINALG_FN_COUNT = 15

#: The column's capabilities (the route row's word into ints 14): the Apple fast BF16 GEMM (gemm/afn_apple_gate.mojo
#: AFN_GEMM_BF16_MMA, `has_bf16`). Bit 2 (LINALG_FN_CAP_FUSED, the deleted fused-epilogue arm) is retired.
comptime LINALG_FN_CAP_BF16 = 1
# TOMBSTONE (lane W2-CORE): LINALG_FN_NONE (expm_multiply's num None packed as -2**63, an in-band sentinel a caller could
# give) is gone for the num's none_flag_word (int LINALG_FN_NUM_GIVEN, audit-p3-f3b SN5). Recoverable at a506095879.

#: The element types of the function surface: core/member_abi.mojo MEMBER_* 0 .. 4, the TEXT of a result field
#: (MOJOLEARN_DTYPE_TEXT 5, the RESULT TEXT form of wiring-contracts.md decision (a): rank 1, rows the value count,
#: cols 0, NUL-ended UTF-8 values), float16 6 and bfloat16 bits 7 (capi MOJOLEARN_DTYPE_F16 / _BF16, Python's uint16
#: buffers), and int8 codes: MOJOLEARN_DTYPE_I8 10 of the ONE dtype list of audit-p3-f3a-RESULT.md SHARED NEEDS D1
#: (8 is CSR's, 9 U32's: the numbers are that list's; this file only reads them).
comptime LINALG_FN_DT_TEXT = 5
comptime LINALG_FN_DT_F16 = 6
comptime LINALG_FN_DT_BF16 = 7
comptime LINALG_FN_DT_I8 = 10

#: THE ARRAY LIST (the ONE list form of the function call: audit-p3-f8 R2-F8e' / F0-F8e', `"list": true`, with the
#: two optional parts of audit-p3-f3a-RESULT.md SHARED NEEDS L1: `"named": true` and `"any_rank": true`). Address 22
#: holds the address of a table of Int64 words (0: the list not given, no items): word 0 the item count, then
#: LINALG_FN_LIST_WORDS words per item in the caller's order: its address, its cols (f8's word: the extents after the
#: first multiplied, 0 for a vector), its MOJOLEARN dtype; then (named) its name's UTF-8 address and byte count (the
#: rest of the caller's array key "weights.<name>"; address 0: an unnamed item, the plain key "weights"); then
#: (any_rank) the address of its N9 shape block [rank, extent 0 .. 7]. A dict of named tensors is the named list; an
#: Int8Weight in it is two items, its codes "<key>" (int8) and its exponents "<key>.exponents" (int32).
comptime LINALG_FN_LIST_WORDS = 6

# ---- the Python package's profile words (bindings/mojolearn/_linalg_impl.py:91-115: what the wrapper EXPECTS of the
# binary; the binary's own answer comes from the linalg table, as the door reads it)
comptime LINALG_FN_PROFILE = "mojolearn.identical.gemm.fp32.v1"
comptime LINALG_FN_PROFILE_VERSION = 1
comptime LINALG_FN_LOWBIT_VERSION = 1
comptime LINALG_FN_INT15_VERSION = 1
comptime LINALG_FN_PROFILE_INT15 = "mojolearn.identical.gemm.int15i64.v1"
comptime LINALG_FN_INT15_MAX_K = 65536
comptime _EXPECTED_PROFILE_ENV = "MOJOLEARN_EXPERIMENT_GEMM_PROFILE"
comptime _BUILD_SCRIPT = "bindings/build_linalg.sh"
#: bindings/mojolearn/_linalg_impl.py:740 `_SVD_NULL_RTOL_MODULE` (the rank cut `_svd_tall` reads): 2^-20
comptime LINALG_FN_SVD_NULL_RTOL = 9.5367431640625e-07
#: bindings/admitted_input_run.mojo:81 RESHAPE_HINT (admit_typed's 2-D hint)
comptime _RESHAPE_HINT = "Reshape your data either using array.reshape(-1, 1) if your data has a single feature or array.reshape(1, -1) if it contains a single sample."

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _ResultsP = MutPointer[List[ResultArray], MutUntrackedOrigin]


# ---- the request (module note)


def _layout() raises:
    raise Error("RuntimeError: linalg function entry: the request layout differs")


def linalg_fn_entry_ref(a: _IntP, slot: Int) raises -> EntryRef:
    """The companion entry the route row put at address `slot` (its resolved C pointer; the layout word is not read
    by a direct call)."""
    if not a[slot]:
        _layout()
    return EntryRef(MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[slot])[0], 0)


def _lin_call(lin: EntryRef, op: Int, addresses: List[Int], params: List[Int]) raises -> Int:
    """One operation of the linalg table (no float words: `linalg_native_v1` refuses any)."""
    return entry_ref_call(lin, op, addresses, params, List[Float64]())


def linalg_fn_given(a: _IntP, which: Int) -> Bool:
    """Input `which` was given (its shape block is lent for every given array, N9; an optional one not given has
    none)."""
    return a[LINALG_FN_SHAPE0 + which] != 0


def linalg_fn_shape(a: _IntP, which: Int) raises -> List[Int]:
    """Input `which`'s shape as the caller gave it (its N9 shape block: the rank, then that many extents)."""
    var at = a[LINALG_FN_SHAPE0 + which]
    if not at:
        _layout()
    var block = _I64P(unsafe_from_address=at)
    var rank = Int(block[0])
    if rank < 0 or rank > 8:
        _layout()
    var dims = List[Int](capacity=8)
    for axis in range(rank):  # small-loop(one array's axes: at most 8, once per array per call)
        dims.append(Int(block[1 + axis]))
    return dims^


def linalg_fn_count(shape: List[Int]) -> Int:
    var n = 1
    for axis in range(len(shape)):  # small-loop(one array's axes: at most 8)
        n *= shape[axis]
    return n


def linalg_fn_dtype_name(code: Int) -> String:
    """The dtype name Python prints in a refusal: core/member_dtypes.mojo `member_dtype_name`; bfloat16 bits are Python's
    uint16."""
    return String("uint16") if code == LINALG_FN_DT_BF16 else member_dtype_name(code)


def linalg_fn_empty_refuse(name: String, shape: List[Int]) raises:
    """THE EMPTY-INPUT REFUSAL of the linalg and low-bit doors (bindings/lowbit_weight_run.mojo `low_empty` and
    bindings/admitted_input_unpack.mojo:1231-1237 `admit_typed`, the same words; their core body from this lane on:
    the Python pass switches both to it). Always raises."""
    var what = "feature(s)" if len(shape) == 2 and shape[0] != 0 else "sample(s)"
    var text = shape_text(shape)
    raise Error("mojolearn: " + name + " is empty, shape " + text + ": Found array with 0 " + what
        + " (shape=" + text + ") while a minimum of 1 is required.")


def linalg_fn_admit_rank(name: String, shape: List[Int], ndim: Int) raises:
    """`admit_typed(x, typestr, ndim, name)`'s rank and emptiness refusals, in its order (ndim -1: any rank)."""
    var nd = len(shape)
    if ndim >= 0 and nd != ndim:
        var hint = String("")
        if ndim == 2 and nd < 2:
            hint = ". " + String(_RESHAPE_HINT)
        raise Error("mojolearn: " + name + " must be " + String(ndim) + "-D, got " + String(nd) + "-D shape "
            + shape_text(shape) + hint)
    if linalg_fn_count(shape) == 0:
        linalg_fn_empty_refuse(name, shape)


def _profile_dtype_refuse(name: String, dtype: Int) raises:
    """A float32-profile operand of another dtype, in the profile's words. Float64 never reaches here: the schema
    casts it to float32 once at admission (core/function_call.mojo, "cast": "F32", "cast_from": ["F64"]; lane w3-core,
    2026-12-12: R's doubles reach every float32-profile function as they reach matmul)."""
    if (dtype & ~DEVICE_ARRAY_BIT) != MEMBER_F32:  # (float32 words lent on the device are float32 words)
        raise Error("TypeError: mojolearn.linalg: " + name + " has dtype " + linalg_fn_dtype_name(dtype) + ", and "
            + "only float32 is in this profile (" + String(LINALG_FN_PROFILE) + "; FP16, BF16 and TF32 are "
            + "excluded). A float64 array is "
            + "cast to float32 once; convert any other dtype yourself with np.asarray(" + name
            + ", dtype=np.float32) if that is what you want.")


def _operand(name: String, dtype: Int, shape: List[Int]) raises:
    """`lin_operand(x, name)` (bindings/linalg_ops_lowbit_door.mojo:313-347): float32 (float64 cast once at
    admission), 2-D, not empty; in its words and order."""
    _profile_dtype_refuse(name, dtype)
    if len(shape) != 2:
        raise Error("mojolearn.linalg: " + name + " must be 2-D, got " + String(len(shape)) + "-D shape "
            + shape_text(shape) + ". A vector product is OP_NT at n == 1; "
            + "pass it as a 2-D array of shape (n, k) or (k, 1).")
    if linalg_fn_count(shape) == 0:
        raise Error("mojolearn.linalg: " + name + " has shape " + shape_text(shape) + " and no elements. "
            + "Contract section 8 does specify the degenerate shapes (k == 0 "
            + "writes +0.0 into every cell; m == 0 or n == 0 writes nothing), "
            + "but no gate in this tree has run them through the Python "
            + "surface, so they are refused here rather than answered "
            + "unchecked.")


def _rank_at(a: _IntP, which: Int) raises -> Int:
    """Input `which`'s rank, read from its N9 shape block in place (no list: the GEMM path's form)."""
    var at = a[LINALG_FN_SHAPE0 + which]
    if not at:
        _layout()
    var rank = Int(_I64P(unsafe_from_address=at)[0])
    if rank < 0 or rank > 8:
        _layout()
    return rank


def _dim_at(a: _IntP, which: Int, axis: Int) -> Int:
    """Extent `axis` of input `which` (its shape block was checked by `_rank_at`)."""
    return Int(_I64P(unsafe_from_address=a[LINALG_FN_SHAPE0 + which])[1 + axis])


def _operand_at(name: StaticString, a: _IntP, q: _IntP, which: Int) raises:
    """`_operand` of input `which` read in place: the same refusals in the same order (dtype, rank, empty), and on the
    accepted path no allocation (the shape list and the name text are built only to refuse). The GEMM ops' form
    (audit P3-F3a: matmul is the product's most repeated call)."""
    var dtype = q[LINALG_FN_DTYPE0 + which]
    var rank = _rank_at(a, which)
    if dtype != MEMBER_F32 or rank != 2 or _dim_at(a, which, 0) == 0 or _dim_at(a, which, 1) == 0:
        _operand(String(name), dtype, linalg_fn_shape(a, which))


def _gemm_call(lin: EntryRef, op_code: Int, dst: Int, left: Int, right: Int, m: Int, n: Int, k: Int, op: Int) raises:
    """One fp32 GEMM of the linalg table over inline request envelopes (core/entry_table.mojo `entry_ref_call` over
    `Array`s: no heap). ORDER MATCHES gemm/linalg_native.mojo gemm_native (the door's words): the output address
    first, then a and b; params (m, n, k, op)."""
    var addresses: Array[Int, 3] = [dst, left, right]
    var params: Array[Int, 4] = [m, n, k, op]
    var no_floats: Array[Float64, 0] = []
    _ = entry_ref_call(lin, op_code, addresses, params, no_floats)


def _operand_bits(name: String, dtype: Int, shape: List[Int]) raises:
    """`lin_operand_bits(x, name)` (:350-369): bf16 BITS (Python's uint16 buffer), 2-D, not empty."""
    if dtype != LINALG_FN_DT_BF16:
        raise Error("TypeError: mojolearn.linalg: " + name + " has dtype " + linalg_fn_dtype_name(dtype) + "; the "
            + "bf16 profile takes bf16 BITS in a uint16 buffer, which "
            + "to_bf16() produces. Refused rather than reinterpreted.")
    if len(shape) != 2:
        raise Error("mojolearn.linalg: " + name + " must be 2-D, got " + String(len(shape)) + "-D")
    if linalg_fn_count(shape) == 0:
        raise Error("mojolearn.linalg: " + name + " has no elements")


# lane lm1b (2026-12-07): `_repr_text` (repr(str) for a text without quotes or escapes only) is the core's ONE helper,
# core/py_str_repr.mojo `py_str_repr`


def _text_at(address: Int, length: Int) raises -> String:
    """A lent UTF-8 text (the caller's value, alive for the call)."""
    if length <= 0 or address == 0:
        return String("")
    var bytes = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=address), length=length)
    return String(from_utf8=bytes)


# ---- the result fields (SHARED NEED N2: the call lends its RESULT list at address 13)


def _results(a: _IntP) raises -> _ResultsP:
    if not a[LINALG_FN_RESULTS]:
        _layout()
    return _ResultsP(unsafe_from_address=a[LINALG_FN_RESULTS])


def _copy_bytes(address: Int, nbytes: Int) -> List[UInt8]:
    """`nbytes` bytes at `address` into a new buffer (at least 8 bytes, a real address)."""
    var data = List[UInt8](unsafe_uninit_length=max(nbytes, 8))
    if nbytes > 0:
        unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(data.unsafe_ptr())), src=_U8P(unsafe_from_address=address),
                      count=nbytes)
    return data^


def linalg_fn_field(a: _IntP, var name: String, dtype: Int, shape: List[Int], var data: List[UInt8]) raises:
    """Append one result field of `shape` (rank 0: a scalar, 1 x 0) holding `data`, row-major."""
    var rank = len(shape)
    var rows = shape[0] if rank >= 1 else 1
    var cols = 0
    if rank >= 2:
        cols = 1
        for axis in range(1, rank):  # small-loop(the field's axes: at most 8)
            cols *= shape[axis]
    var field = ResultArray(name^, dtype, rank, rows, cols, data^)
    if rank > 2:
        for axis in range(rank):  # small-loop(the field's axes: at most 8)
            field.shape.append(shape[axis])
    _results(a)[].append(field^)


def linalg_fn_texts(a: _IntP, var name: String, texts: List[String]) raises:
    """Append a TEXT field in the RESULT TEXT form of wiring-contracts.md decision (a) (W1C-CORE): rank 1, rows = the
    value count, cols 0, `data` the values' UTF-8 bytes back to back, each followed by a NUL (no padding: the field's
    byte count is its data; result_get answers it). Audit P3-F3a: was rows 1 x cols bytes, rank 2 (the attribute form
    of ABI 9), which the decided RESULT form reads as one row of `n` columns."""
    var data = List[UInt8]()
    for i in range(len(texts)):  # small-loop(the field's values: a few profile words)
        var bytes = texts[i].as_bytes()
        for j in range(len(bytes)):  # small-loop(one short text's bytes)
            data.append(bytes[j])
        data.append(UInt8(0))
    _results(a)[].append(ResultArray(name^, LINALG_FN_DT_TEXT, 1, len(texts), 0, data^))


def linalg_fn_text(a: _IntP, var name: String, text: String) raises:
    var one = List[String]()
    one.append(text.copy())
    linalg_fn_texts(a, name^, one)


def linalg_fn_int(a: _IntP, var name: String, value: Int) raises:
    """Append an int64 scalar field (a Python int or bool of a result object)."""
    var data = List[UInt8](length=8, fill=UInt8(0))
    _I64P(unsafe_from_address=Int(data.unsafe_ptr()))[] = Int64(value)
    _results(a)[].append(ResultArray(name^, MEMBER_I64, 0, 1, 0, data^))


def _kit_field(a: _IntP, mut kit: LinKit, m: Int, var name: String, shape: List[Int]) raises:
    """PACK `_lin_out` / `_lin_out_vector`: kit matrix `m`'s first count(shape) float32 words into a field (a device
    matrix is downloaded once: it moves)."""
    var count = linalg_fn_count(shape)
    var src = kit.addr(m) if count > 0 else 0
    linalg_fn_field(a, name^, MEMBER_F32, shape, _copy_bytes(src, count * 4))


def _scalar_out(a: _IntP, slot: Int, value: Int) raises:
    """A scalar output's frame word (an Int64 the schema reads as I64)."""
    if not a[slot]:
        _layout()
    _I64P(unsafe_from_address=a[slot])[] = Int64(value)


# ---- the mode and the profiles (bindings/linalg_ops_lowbit_door.mojo:217-300)


def _experiment_profile(version: Int) -> String:
    """`_EXPERIMENT_PROFILES` (bindings/mojolearn/_linalg_impl.py:97-100); "" is None."""
    if version == 2:
        return String("mojolearn.identical.gemm.fp32.i04-leaf64")
    if version == 3:
        return String("mojolearn.identical.gemm.fp32.ni08-leaf256")
    return String("")


def _profile_check() raises:
    """`lin_mode`'s profile checks in the door's words and order. The compiled mode and the profile version are this
    library's own build constants: the linalg table answers LIN_OP_LINALG_NUMERIC_MODE / _PROFILE_VERSION with these
    very comptime values (gemm/linalg_dispatch.mojo and gemm/host/linalg_dispatch.mojo ops 11-12, compiled into the
    same library with the same defines), so they are read at compile time here, never by a table call per call
    (audit P3-F3a: the lane's form made two table calls per matmul where the door reads its once-per-process cache).
    What is left per call is the door's environment read (MOJOLEARN_EXPERIMENT_GEMM_PROFILE) and two compares; no
    allocation on the accepted path."""
    comptime version = GEMM_NUMERICAL_PROFILE_VERSION
    var configured = getenv(_EXPECTED_PROFILE_ENV)
    var known_ok: Bool
    comptime if version == LINALG_FN_PROFILE_VERSION:
        known_ok = GEMM_NUMERICAL_PROFILE == LINALG_FN_PROFILE
    else:
        var known = _experiment_profile(version)
        known_ok = known.byte_length() > 0 and known == GEMM_NUMERICAL_PROFILE
    var expected_ok = (GEMM_NUMERICAL_PROFILE == LINALG_FN_PROFILE) if configured.byte_length() == 0 else (
        configured == GEMM_NUMERICAL_PROFILE)
    if not known_ok or not expected_ok:
        var expected = String(LINALG_FN_PROFILE) if configured.byte_length() == 0 else configured
        raise Error("RuntimeError: mojolearn.linalg: binary numerical profile " + py_str_repr(String(GEMM_NUMERICAL_PROFILE))
            + " (version " + String(version) + ") does not match the supported expected profile "
            + py_str_repr(expected) + ". The version names the arithmetic; unknown or stale "
            + "profiles cannot be substituted. Experimental arms require their "
            + "exact " + String(_EXPECTED_PROFILE_ENV) + " value and remain unqualified.")
    comptime if version != LINALG_FN_PROFILE_VERSION and GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL:
        raise Error("RuntimeError: Experimental neural GEMM profiles require IDENTICAL mode")


def _compiled_identical() -> Bool:
    """This library's compiled mode is `identical` (the linalg table's LIN_OP_LINALG_NUMERIC_MODE answer)."""
    return GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL


def linalg_fn_mode(lin: EntryRef) raises -> String:
    """`lin_mode` / `numeric_mode()`: this library's compiled mode, checked against its profile version and name in
    the door's words (`_profile_check`; `lin` is not read: the answers are the library's build constants). The door's
    first check (the binary compiled in another mode than the process selected: a .so in the wrong directory) has no
    C form: a C library IS one column and mode (capi/mojolearn_core.h DEVICE AND NUMERIC MODE)."""
    _profile_check()
    if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        return String("identical")
    return String("fast") if GLOBAL_NUMERIC_MODE == NUMERIC_FAST else String("unknown")


def linalg_fn_require_identical(lin: EntryRef) raises:
    """`lin_require_identical` (`require_identical()`), the door's words. The accepted path builds no text."""
    _profile_check()
    if not _compiled_identical():
        var loaded = linalg_fn_mode(lin)
        raise Error("RuntimeError: mojolearn.linalg: this process loaded the " + loaded.upper()
            + " build, which makes NO cross-vendor identity claim; " + String(LINALG_FN_PROFILE)
            + " is what the IDENTICAL build computes.\n"
            + "  Select it with mojolearn.set_numeric_mode('identical') "
            + "before the call, or set MOJOLEARN_NUMERIC_MODE=identical "
            + "before importing mojolearn; "
            + "the identical binary builds with\n      "
            + "MOJOLEARN_NUMERIC_MODE=identical bash " + String(_BUILD_SCRIPT) + "\n"
            + "  Or pass identical=False to say in the source that you want "
            + "the " + loaded + " product and are making no identity claim about it.")


def linalg_fn_lowbit(lin: EntryRef) raises:
    """`lin_lowbit` (`_lowbit_binding()`): the identical build with the low-bit profile version the wrapper expects."""
    linalg_fn_require_identical(lin)
    # the table's LIN_OP_LOWBIT_PROFILE_VERSION answer is this build constant (no table call per call: _profile_check)
    comptime v = LOWBIT_PROFILE_VERSION
    comptime if v != LINALG_FN_LOWBIT_VERSION:
        raise Error("RuntimeError: mojolearn.linalg: the loaded extension implements low-bit "
            + "profile version " + String(v) + ", this wrapper expects " + String(LINALG_FN_LOWBIT_VERSION))


def _int15(lin: EntryRef) raises:
    """`lin_int15` (`_int15_binding()`)."""
    linalg_fn_require_identical(lin)
    # the table's LIN_OP_INT15_PROFILE_VERSION answer is this build constant (no table call per call: _profile_check)
    comptime v = INT15_PROFILE_VERSION
    comptime if v != LINALG_FN_INT15_VERSION:
        raise Error("RuntimeError: mojolearn.linalg: the loaded extension implements fifteen-bit "
            + "profile version " + String(v) + ", this wrapper expects " + String(LINALG_FN_INT15_VERSION))


def _profile(a: _IntP, lin: EntryRef) raises:
    """`_lin_profile` (:1460-1492): the profile receipt as result fields (the dict's keys, its values' types: text,
    int, a bool as 0 / 1, a tuple of texts as one TEXT field of several values). `binary` is the loaded file in
    Python; a C library names its column (no file path is known to the core: DOUBT in p3-f3a-RESULT.md)."""
    var mode = linalg_fn_mode(lin)
    var version = GEMM_NUMERICAL_PROFILE_VERSION  # the table's LIN_OP_LINALG_PROFILE_VERSION answer (_profile_check)
    var experiment = version != LINALG_FN_PROFILE_VERSION
    linalg_fn_text(a, String("profile"), String(GEMM_NUMERICAL_PROFILE))
    linalg_fn_int(a, String("profile_version"), version)
    linalg_fn_text(a, String("numeric_mode"), mode)
    linalg_fn_int(a, String("identity_claimed"), 1 if (mode == "identical" and not experiment) else 0)
    linalg_fn_text(a, String("dtype"), String("float32"))
    var ops: List[String] = ["OP_NN", "OP_NT", "OP_TN"]
    linalg_fn_texts(a, String("ops"), ops)
    linalg_fn_text(a, String("contract"),
                   String("gemm/contract.mojo") if experiment else String("gemm/IDENTICAL_FP32_CONTRACT.md"))
    linalg_fn_text(a, String("kernel"), String("gemm/checks/gemm_identical.mojo"))
    linalg_fn_text(a, String("oracle"), String("gemm/host/gemm_oracle.mojo::gemm_oracle"))
    linalg_fn_int(a, String("certified_shapes"), 0 if experiment else 62)
    var vendors = List[String]()
    if not experiment:
        vendors.append(String("Apple M4"))
        vendors.append(String("NVIDIA H100"))
        vendors.append(String("AMD MI325X"))
    linalg_fn_texts(a, String("certified_vendors"), vendors)
    if not experiment:
        # (an experiment's certification_source is Python's None: the field is absent)
        linalg_fn_text(a, String("certification_source"), String("gemm/README.md"))
    linalg_fn_text(a, String("binary"), String("libmojolearn_core (") + mode + " column)")
    if experiment:
        linalg_fn_int(a, String("identity_required"), 1)
        linalg_fn_text(a, String("qualification"), String("UNVERIFIED_EXPERIMENT"))
        linalg_fn_text(a, String("experiment_source"),
                       String("experiments/neural_identical_20261006/gemm_cnn.json"))


# ---- the GEMMs (bindings/linalg_ops_lowbit_door.mojo)


def _transposed_op(ta: Bool, tb: Bool) raises -> Int:
    """`lin_matmul_op` (:401-415): the GEMM op of matmul's two flags, the both-transposed refusal in its words."""
    if ta and tb:
        raise Error("mojolearn.linalg.matmul: transpose_a=True with transpose_b=True "
            + "is refused. " + String(LINALG_FN_PROFILE) + " has exactly three operations "
            + "(OP_NN, OP_NT, OP_TN) and a.T @ b.T is not one of "
            + "them. This function will not materialize a transpose to fake a "
            + "fourth. If you want it, write the identity yourself:\n"
            + "    np.ascontiguousarray(np.asarray(matmul(b, a)).T)\n"
            + "which is (b @ a).T == a.T @ b.T, runs as OP_NN, and leaves the "
            + "extra step visible in your source where you can price it.")
    return OP_NN if not ta and not tb else (OP_NT if tb else OP_TN)


def _bool_text(v: Bool) -> String:
    return String("True") if v else String("False")


def _matmul(a: _IntP, q: _IntP) raises:
    """Op 0 `matmul(a, b, *, transpose_a, transpose_b, out, identical, device)` (`_lin_matmul`, :418-475): ints 0
    transpose_a, 1 transpose_b, 2 identical; inputs a, b; output 0 the m x n product (the caller's dst when given:
    Python's `out`)."""
    # CARE (audit P3-F3a): per call this op does the door's checks on the shape words in place, the mode check over
    # build constants (`_profile_check`: one environment read), and ONE table call over inline envelopes. No heap
    # allocation, no copy of an operand (a and b are the caller's buffers, borrowed), no lookup by name (the table is
    # the route row's companion, resolved once per plan), and the product is written straight into the caller's dst.
    var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)
    if q[2] != 0:
        linalg_fn_require_identical(lin)
    else:
        _profile_check()
    var ta = q[0] != 0
    var tb = q[1] != 0
    var op = _transposed_op(ta, tb)
    comptime if LINALG_FN_F64_OPEN:
        # fast-kernels2: float64 a and b with a float64 product dst take the float64 GEMM (three compares per call
        # in a fast GPU library; an identical build compiles nothing here)
        if (q[LINALG_FN_DTYPE0] == MEMBER_F64 and q[LINALG_FN_DTYPE0 + 1] == MEMBER_F64
                and q[LINALG_FN_OUT_DTYPE] == MEMBER_F64):
            _matmul_f64(a, q, lin, ta, tb, op)
            return
        if q[LINALG_FN_DTYPE0] == MEMBER_F64 or q[LINALG_FN_DTYPE0 + 1] == MEMBER_F64:
            # lane core-owed-d: one float64 operand in a library with the float64 route (the float32 profile's words
            # below spoke of a cast this library does not make); refusal path only
            raise Error("TypeError: mojolearn.linalg.matmul: a is " + linalg_fn_dtype_name(q[LINALG_FN_DTYPE0])
                + " and b is " + linalg_fn_dtype_name(q[LINALG_FN_DTYPE0 + 1]) + " with a "
                + linalg_fn_dtype_name(q[LINALG_FN_OUT_DTYPE] if q[LINALG_FN_OUT_DTYPE] != 0 else MEMBER_F32)
                + " product; this fast library multiplies float64 a and b into a float64 product, or float32 a and b "
                + "into a float32 product: give both operands and the product one dtype")
    # lane w641 (T3): the degenerate shapes of the contract's section 8 (gemm/IDENTICAL_FP32_CONTRACT.md: k == 0 writes
    # +0.0 into every cell, m == 0 or n == 0 writes nothing), as numpy's matmul answers them; were refused. Four
    # compares per call on the accepted path, outside every loop
    var rank_a = _rank_at(a, 0)
    var rank_b = _rank_at(a, 1)
    if rank_a > 2 or rank_b > 2 or rank_a == 1 or rank_b == 1:
        # lane w649 (item 2; owed by audit w641a): numpy's matmul of stacks, (..., m, k) @ (..., k, n), the leading
        # axes broadcast; the product's buffer was sized and allocated by the call (core/function_call.mojo
        # `function_output_lead`). Audit w649a: and numpy's 1-D operands (a row a, a column b, the added axis
        # removed by the call's shape words). Four compares on the rank-2 path, which is unchanged below
        _matmul_stack(a, q, lin, ta, tb, op, rank_a, rank_b, False)
        return
    if (_dtype_at(q, 0) == MEMBER_F32 and _dtype_at(q, 1) == MEMBER_F32 and rank_a == 2
            and rank_b == 2 and (_dim_at(a, 0, 0) == 0 or _dim_at(a, 0, 1) == 0 or _dim_at(a, 1, 0) == 0
                                         or _dim_at(a, 1, 1) == 0)):
        _matmul_degenerate(a, ta, tb)
        return
    _operand_at("a", a, q, 0)
    _operand_at("b", a, q, 1)
    var m = _dim_at(a, 0, 1) if ta else _dim_at(a, 0, 0)
    var k = _dim_at(a, 0, 0) if ta else _dim_at(a, 0, 1)
    var n = _dim_at(a, 1, 0) if tb else _dim_at(a, 1, 1)
    var kb = _dim_at(a, 1, 1) if tb else _dim_at(a, 1, 0)
    if k != kb:
        raise Error("mojolearn.linalg.matmul: contracted extents disagree, a gives "
            + "k=" + String(k) + " and b gives k=" + String(kb) + " (a.shape=" + shape_text(linalg_fn_shape(a, 0))
            + ", b.shape=" + shape_text(linalg_fn_shape(a, 1)) + ", transpose_a=" + _bool_text(ta) + ", "
            + "transpose_b=" + _bool_text(tb) + "). The row-major shapes for each "
            + "op are in this function's documentation.")
    if a[LINALG_FN_CALL] != 0:
        var none = List[Int]()  # no leading axis: one product
        _stack_lent(a, lin, m, n, k, op, none, none, none, 1, True, True, True)
        return
    if not a[LINALG_FN_OUT0]:
        _layout()
    _gemm_call(lin, LIN_OP_GEMM, a[LINALG_FN_OUT0], a[LINALG_FN_IN0], a[LINALG_FN_IN0 + 1], m, n, k, op)


def _matmul_degenerate(a: _IntP, ta: Bool, tb: Bool) raises:
    """matmul of float32 operands with a zero extent (lane w641, T3; the contract's section 8): the contracted extents
    checked in matmul's words, then k == 0 writes +0.0 into each of the m n cells of the product (the empty sum) and
    m == 0 or n == 0 writes nothing. No GEMM runs; the zeros are written across the host's cores."""
    var m = _dim_at(a, 0, 1) if ta else _dim_at(a, 0, 0)
    var k = _dim_at(a, 0, 0) if ta else _dim_at(a, 0, 1)
    var n = _dim_at(a, 1, 0) if tb else _dim_at(a, 1, 1)
    var kb = _dim_at(a, 1, 1) if tb else _dim_at(a, 1, 0)
    if k != kb:
        raise Error("mojolearn.linalg.matmul: contracted extents disagree, a gives "
            + "k=" + String(k) + " and b gives k=" + String(kb) + " (a.shape=" + shape_text(linalg_fn_shape(a, 0))
            + ", b.shape=" + shape_text(linalg_fn_shape(a, 1)) + ", transpose_a=" + _bool_text(ta) + ", "
            + "transpose_b=" + _bool_text(tb) + "). The row-major shapes for each "
            + "op are in this function's documentation.")
    if a[LINALG_FN_CALL] != 0:
        var none = List[Int]()  # no leading axis: one product
        _stack_lent(a, linalg_fn_entry_ref(a, LINALG_FN_LIN), m, n, k, 0, none, none, none, 1, True, True, True)
        return
    var cells = m * n
    if cells == 0:
        return
    if not a[LINALG_FN_OUT0]:
        _layout()
    _zero_product(_F32P(unsafe_from_address=a[LINALG_FN_OUT0]), m, n)


def _stack_gemm(lin: EntryRef, f64: Bool, dst: Int, left: Int, right: Int, m: Int, n: Int, k: Int, op: Int) raises:
    """One GEMM of `_matmul_stack`: the column's float32 table GEMM (`_gemm_call`), or in a fast library with the
    float64 route the float64 GEMM (gemm/gemm_f64_fast.mojo, imported only under that build's constant, as
    `_matmul_f64` does: an identical build compiles no float64 call here)."""
    comptime if LINALG_FN_F64_OPEN:
        from gemm.gemm_f64_fast import gemm_f64_host
        if f64:
            gemm_f64_host(dst, left, right, m, n, k, op)
            return
    _gemm_call(lin, LIN_OP_GEMM, dst, left, right, m, n, k, op)


def _matmul_stack(a: _IntP, q: _IntP, lin: EntryRef, ta: Bool, tb: Bool, op: Int, rank_a: Int, rank_b: Int,
                  f64: Bool) raises:
    """numpy's matmul beyond two matrices (lane w649, item 2; audit w649a): a (..., m, k) and b (..., k, n), the
    leading axes broadcast as numpy broadcasts them (right-aligned, an extent 1 stretched; a mismatch was refused by
    the call in numpy's words); transpose_a / transpose_b apply to every matrix of the stack. A 1-D a is the row
    (1, k), a 1-D b the column (k, 1), as numpy promotes them (the call bound them so and drops the added axis from
    the product's shape: no data moves); a transpose flag on a 1-D operand is refused in words. Also every float64
    product of the fast float64 route (`f64`: stacks, 1-D operands and zero extents, which `_matmul_f64` refused) and
    the zero extents of a stack. The product is (broadcast ..., m, n), contiguous, row-major, in the buffer the call
    allocated (or the caller's dst).
    LAUNCHES: when b is one matrix (no leading axes, or all of extent 1) and a's leading axes are the broadcast's
    (never stretched) and a is not transposed, the a matrices lie one after another as ONE (count m) x k row-major
    matrix and the whole stack is ONE GEMM (the identical contract's numerical plan sees k only,
    gemm/IDENTICAL_FP32_CONTRACT.md section 6.1: every row answers the words it answers alone). Every other stack is
    one call of the table's LIN_OP_GEMM_STACK (lane w705b; gemm/gemm_stack_device.mojo, gemm/host/gemm_stack_host.mojo):
    one launch over all its cells on a GPU column, its products split over the cores on the host, while they are small;
    products that each fill the machine one after another. Every product has the words of a rank-2 call of its
    matrices."""
    for which in range(2):  # small-loop(the two operands)
        var name = String("a") if which == 0 else String("b")
        var rank = rank_a if which == 0 else rank_b
        if not f64:
            _profile_dtype_refuse(name, q[LINALG_FN_DTYPE0 + which])
        var flag = ta if which == 0 else tb
        if rank == 1 and flag:
            raise Error("mojolearn.linalg.matmul: transpose_" + name + "=True transposes a matrix and " + name
                + " is 1-D (numpy's matmul takes a 1-D " + name + " as a " + (String("row") if which == 0 else
                String("column")) + "); pass transpose_" + name + "=False")
    # numpy's promotion of a 1-D operand (audit w649a): a (k,) is the row (1, k), b (k,) the column (k, 1)
    var m = 1
    var k = 0
    if rank_a == 1:
        k = _dim_at(a, 0, 0)
    else:
        m = _dim_at(a, 0, rank_a - 1) if ta else _dim_at(a, 0, rank_a - 2)
        k = _dim_at(a, 0, rank_a - 2) if ta else _dim_at(a, 0, rank_a - 1)
    var n = 1
    var kb = 0
    if rank_b == 1:
        kb = _dim_at(a, 1, 0)
    else:
        n = _dim_at(a, 1, rank_b - 2) if tb else _dim_at(a, 1, rank_b - 1)
        kb = _dim_at(a, 1, rank_b - 1) if tb else _dim_at(a, 1, rank_b - 2)
    if k != kb:
        raise Error("mojolearn.linalg.matmul: contracted extents disagree, a gives "
            + "k=" + String(k) + " and b gives k=" + String(kb) + " (a.shape=" + shape_text(linalg_fn_shape(a, 0))
            + ", b.shape=" + shape_text(linalg_fn_shape(a, 1)) + ", transpose_a=" + _bool_text(ta) + ", "
            + "transpose_b=" + _bool_text(tb) + "). The row-major shapes for each "
            + "op are in this function's documentation.")
    # the broadcast's extents and each operand's stride over it (0 where its axis is 1 or missing: stretched)
    var la = max(rank_a - 2, 0)
    var lb = max(rank_b - 2, 0)
    var lead = max(la, lb)
    var extents = List[Int](length=lead, fill=1)
    var step_a = List[Int](length=lead, fill=0)
    var step_b = List[Int](length=lead, fill=0)
    var count = 1
    var sa = 1
    var sb = 1
    for back in range(lead):  # small-loop(the broadcast's axes, last first: at most 6)
        var axis = lead - 1 - back
        var ea = _dim_at(a, 0, axis - (lead - la)) if axis >= lead - la else 1
        var eb = _dim_at(a, 1, axis - (lead - lb)) if axis >= lead - lb else 1
        var e = ea if eb == 1 else eb
        extents[axis] = e
        step_a[axis] = sa if ea != 1 else 0
        step_b[axis] = sb if eb != 1 else 0
        sa *= ea
        sb *= eb
        count *= e
    if a[LINALG_FN_CALL] != 0:
        # (float32 operands: the schema lends no float64 one)
        _stack_lent(a, lin, m, n, k, op, extents, step_a, step_b, count, sb == 1 and sa == count and not ta,
                    rank_a > 1, rank_b > 1)
        return
    if not a[LINALG_FN_OUT0]:
        _layout()
    var cells = m * n
    if count == 0 or cells == 0:
        return  # an empty product: nothing to write
    var dst = a[LINALG_FN_OUT0]
    # the element's bytes: float32, or float64 on the fast float64 route (audit w649a)
    var size = 8 if f64 else 4
    if k == 0:
        # every product the empty sum: +0.0 is the all-zero word in float32 and in float64 (two float32 words each)
        _zero_product(_F32P(unsafe_from_address=dst), count * m, n * (size // 4))
        return
    var left = a[LINALG_FN_IN0]
    var right = a[LINALG_FN_IN0 + 1]
    if sb == 1 and sa == count and not ta:
        # audit w649a: b is one matrix and a's matrices lie one after another (never stretched): the stack is ONE
        # (count m) x k by k x n GEMM, one launch (numerical plan by k only: the same words per row as per product)
        _stack_gemm(lin, f64, dst, left, right, count * m, n, k, op)
        return
    var axes = stack_axes_collapsed(extents, step_a, step_b)
    comptime if LINALG_FN_F64_OPEN:
        if f64:
            # the fast library's float64 GEMM (gemm/gemm_f64_fast.mojo) takes one product a call
            var words = stack_axes_words(axes)
            var at = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(words.unsafe_ptr()))
            for t in range(count):  # driver-loop: over the stack's products, each one parallel GEMM of the column
                var p = stack_product_at(t, len(axes) // STACK_AXIS_WORDS, at)
                _stack_gemm(lin, True, dst + t * cells * size, left + p[0] * m * k * size, right + p[1] * k * n * size,
                            m, n, k, op)
            _ = len(words)  # read through `at` above
            return
    # lane w705b: every other stack is one call of the column's stack operation (was one table call a product)
    var addresses: List[Int] = [dst, left, right]
    var params: List[Int] = [m, n, k, op]
    params.extend(axes^)
    _ = entry_ref_call(lin, LIN_OP_GEMM_STACK, addresses, params, List[Float64]())


def _zero_product(dst: _F32P, m: Int, n: Int) raises:
    """+0.0 into the m x n cells at dst (the empty sum of contract section 8), the rows split across the host's cores
    (matmul's k == 0: `_matmul_degenerate` and, lane w649, a stack's `_matmul_stack` over all its products' rows)."""
    var cells = m * n
    var tasks = host_predict_task_count_work(m, cells)
    var chunk = host_predict_chunk(m, tasks)

    def _rows(t: Int) {imm dst, imm m, imm n, imm chunk}:
        for i in range(t * chunk, min(m, (t + 1) * chunk)):  # parallel: this task's product rows
            for j in range(n):
                dst.unsafe_store(i * n + j, Float32(0.0))

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)


def _matmul_f64(a: _IntP, q: _IntP, lin: EntryRef, ta: Bool, tb: Bool, op: Int) raises:
    """fast-kernels2 (2026-12-07): matmul over float64 a and b into the float64 dst (gemm/gemm_f64_fast.mojo), the
    float32 route's shape refusals in its words (a 0-D operand, the contracted extents). Audit w649a: `fast` needs no
    identity, so the float64 route serves what numpy's matmul serves, as the float32 route does: a stack, a 1-D
    operand and a zero extent go to `_matmul_stack` with the float64 GEMM (they were refused here)."""
    var rank_a = _rank_at(a, 0)
    var rank_b = _rank_at(a, 1)
    for which in range(2):  # small-loop(the two operands)
        var name = String("a") if which == 0 else String("b")
        if _rank_at(a, which) == 0:
            raise Error("mojolearn.linalg: " + name + " must be 2-D, got " + String(_rank_at(a, which))
                + "-D shape " + shape_text(linalg_fn_shape(a, which)) + ".")
    if (rank_a != 2 or rank_b != 2 or _dim_at(a, 0, 0) == 0 or _dim_at(a, 0, 1) == 0 or _dim_at(a, 1, 0) == 0
            or _dim_at(a, 1, 1) == 0):
        _matmul_stack(a, q, lin, ta, tb, op, rank_a, rank_b, True)
        return
    var m = _dim_at(a, 0, 1) if ta else _dim_at(a, 0, 0)
    var k = _dim_at(a, 0, 0) if ta else _dim_at(a, 0, 1)
    var n = _dim_at(a, 1, 0) if tb else _dim_at(a, 1, 1)
    var kb = _dim_at(a, 1, 1) if tb else _dim_at(a, 1, 0)
    if k != kb:
        raise Error("mojolearn.linalg.matmul: contracted extents disagree, a gives "
            + "k=" + String(k) + " and b gives k=" + String(kb) + " (a.shape=" + shape_text(linalg_fn_shape(a, 0))
            + ", b.shape=" + shape_text(linalg_fn_shape(a, 1)) + ", transpose_a=" + _bool_text(ta) + ", "
            + "transpose_b=" + _bool_text(tb) + ").")
    if not a[LINALG_FN_OUT0]:
        _layout()
    # the one caller of this function is inside `comptime if LINALG_FN_F64_OPEN` (False in every identical build:
    # core/member_route_rule.mojo, MEMBER_ROUTE_MODE == 0); the same constant names the fast-only kernel module here
    comptime if LINALG_FN_F64_OPEN:
        from gemm.gemm_f64_fast import gemm_f64_host
        gemm_f64_host(a[LINALG_FN_OUT0], a[LINALG_FN_IN0], a[LINALG_FN_IN0 + 1], m, n, k, op)


def _matmul_bf16(a: _IntP, q: _IntP) raises:
    """Op 8 `matmul_bf16(a, b, *, transpose_a, transpose_b, out, device)` (`_lin_matmul_bf16`, :751-772): ints 0
    transpose_a, 1 transpose_b; a float32 or bf16 bits, b bf16 bits; output 0 the product."""
    var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)
    var sa = linalg_fn_shape(a, 0)
    var a_bits = _dtype_at(q, 0) == LINALG_FN_DT_BF16
    if a_bits:
        _operand_bits(String("a"), LINALG_FN_DT_BF16, sa)
    else:
        _operand(String("a"), _dtype_at(q, 0), sa)
    var sb = linalg_fn_shape(a, 1)
    _operand_bits(String("b"), _dtype_at(q, 1), sb)
    # `_lin_op_and_shape` (:716-748)
    var ta = q[0] != 0
    var tb = q[1] != 0
    if ta and tb:
        raise Error("mojolearn.linalg.matmul_bf16: transpose_a and transpose_b together "
            + "is not one of the contract's three operations (section 0.1); "
            + "write (b @ a).T with the flags swapped, in your own source.")
    var op: Int
    var m: Int
    var n: Int
    var k: Int
    var kb: Int
    if ta:
        op = OP_TN
        k = sa[0]
        m = sa[1]
        kb = sb[0]
        n = sb[1]
    elif tb:
        op = OP_NT
        m = sa[0]
        k = sa[1]
        n = sb[0]
        kb = sb[1]
    else:
        op = OP_NN
        m = sa[0]
        k = sa[1]
        kb = sb[0]
        n = sb[1]
    if k != kb:
        raise Error("mojolearn.linalg.matmul_bf16: contracted extents differ, a gives "
            + "k=" + String(k) + " and b gives k=" + String(kb) + " (a.shape=" + shape_text(sa)
            + ", b.shape=" + shape_text(sb) + ", transpose_a=" + _bool_text(ta)
            + ", transpose_b=" + _bool_text(tb) + ")")
    var there = _inputs_there(a, 0, 2) << 1
    var dst = _matrix_out_at(a, 0, "product", MEMBER_F32, m, n, there)
    comptime if AFN_GEMM_BF16_MMA:
        # lane w641 (T3, decision D5): the fast Apple library's BF16 simdgroup GEMM, the removed linalg_fast.matmul_bf16
        # (no identity claim; its accumulation order is the kernel's); false in every identical build. It takes host
        # addresses: a call given an array on the device runs the table's operation below
        from gemm.apple_fast_bf16_public_run import afn_matmul_bf16_run
        if there == 0:
            afn_matmul_bf16_run(a[LINALG_FN_IN0], linalg_fn_count(sa), a_bits, a[LINALG_FN_IN0 + 1],
                                linalg_fn_count(sb), dst, m, n, k, op)
            return
    linalg_fn_lowbit(lin)
    # params (mirrored in gemm_bf16_binding): m, n, k, op, a_bf16
    _lin_run(lin, LIN_OP_GEMM_BF16, there, [dst, a[LINALG_FN_IN0], a[LINALG_FN_IN0 + 1]],
             [m, n, k, op, 1 if a_bits else 0])


struct _Int8Operand(Movable):
    """One int8 operand of matmul_int8: its codes and exponents (the caller's, or this call's quantization)."""
    var codes: Int
    var exponents: Int
    #: lane w910: bit 0, the codes are on the device; bit 1, the exponents
    var there: Int
    var rows: Int
    var cols: Int
    var owned_codes: List[Int8]
    var owned_exponents: List[Int32]

    def __init__(out self):
        self.codes = 0
        self.exponents = 0
        self.there = 0
        self.rows = 0
        self.cols = 0
        self.owned_codes = List[Int8]()
        self.owned_exponents = List[Int32]()


def _int8_operand(lin: EntryRef, a: _IntP, q: _IntP, which: Int, name: String) raises -> _Int8Operand:
    """`_lin_int8_operand(x, name)` (:666-682): a (codes, exponents) pair (C: an int8 array `name` with its
    exponents in `name`_exponents, SHARED NEED N3), or a float32 matrix quantized by `quantize_int8` (the door's
    `lin_quantize_int8`, which reads the low-bit profile first)."""
    var operand = _Int8Operand()
    var shape = linalg_fn_shape(a, which)
    var dtype = _dtype_at(q, which)
    var has_exponents = linalg_fn_given(a, which + 1)
    if dtype == LINALG_FN_DT_I8:
        if not has_exponents:
            raise Error("TypeError: mojolearn core C API: matmul_int8(): " + name + " is int8 codes; give its "
                + "exponents as " + name + "_exponents (Python's (codes, exponents) pair from quantize_int8)")
        linalg_fn_admit_rank(name + " codes", shape, 2)
        var se = linalg_fn_shape(a, which + 1)
        linalg_fn_admit_rank(name + " exponents", se, 1)
        if se[0] != shape[0]:
            raise Error("mojolearn.linalg.matmul_int8: " + name + " exponents has shape " + shape_text(se)
                + ", want (" + String(shape[0]) + ",)")
        operand.codes = a[LINALG_FN_IN0 + which]
        operand.exponents = a[LINALG_FN_IN0 + which + 1]
        operand.there = _inputs_there(a, which, 2)
        operand.rows = shape[0]
        operand.cols = shape[1]
        return operand^
    if has_exponents:
        raise Error("TypeError: mojolearn core C API: matmul_int8(): " + name + "_exponents goes with int8 codes in "
            + name + "; a float32 " + name + " is quantized by the call")
    _operand(name, dtype, shape)
    operand.rows = shape[0]
    operand.cols = shape[1]
    if _inputs_there(a, which, 1) != 0:
        # lane w910: a float32 matrix on the device is quantized there, into words this call's `LentCall` holds
        operand.codes = _lent_call(a)[].made.room((operand.rows * operand.cols + 3) // 4)
        operand.exponents = _lent_call(a)[].made.room(operand.rows)
        operand.there = 3
        linalg_fn_lowbit(lin)
        _lin_run(lin, LIN_OP_QUANTIZE_INT8, 7, [operand.codes, operand.exponents, a[LINALG_FN_IN0 + which]],
                 [operand.rows, operand.cols])
        return operand^
    # unfilled, as the door's `lin_quantize_int8` allocates them (admitted_unfilled): the quantizer writes every code
    # and every row exponent
    operand.owned_codes = List[Int8](unsafe_uninit_length=max(operand.rows * operand.cols, 1))
    operand.owned_exponents = List[Int32](unsafe_uninit_length=max(operand.rows, 1))
    operand.codes = Int(operand.owned_codes.unsafe_ptr())
    operand.exponents = Int(operand.owned_exponents.unsafe_ptr())
    linalg_fn_lowbit(lin)
    _ = _lin_call(lin, LIN_OP_QUANTIZE_INT8, [operand.codes, operand.exponents, a[LINALG_FN_IN0 + which]],
                  [operand.rows, operand.cols])
    return operand^


def _matmul_int8(a: _IntP, q: _IntP) raises:
    """Op 9 `matmul_int8(a, b, *, out, device)` (`_lin_matmul_int8`, :685-713): inputs a, a_exponents, b,
    b_exponents (N3: the pair's parts); output 0 the m x n product a @ b.T."""
    var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)
    var oa = _int8_operand(lin, a, q, 0, String("a"))
    var ob = _int8_operand(lin, a, q, 2, String("b"))
    var m = oa.rows
    var k = oa.cols
    var n = ob.rows
    var kb = ob.cols
    if k != kb:
        raise Error("mojolearn.linalg.matmul_int8: contracted extents differ, a "
            + "gives k=" + String(k) + " and b gives k=" + String(kb))
    var there = (oa.there << 1) | (ob.there << 3)
    var dst = _matrix_out_at(a, 0, "product", MEMBER_F32, m, n, there)
    linalg_fn_lowbit(lin)
    # `params` is `[m, n, k]`, mirrored in `gemm_int8_binding`
    _lin_run(lin, LIN_OP_GEMM_INT8, there, [dst, oa.codes, oa.exponents, ob.codes, ob.exponents], [m, n, k])
    _ = len(oa.owned_codes)  # read through their addresses above
    _ = len(oa.owned_exponents)
    _ = len(ob.owned_codes)
    _ = len(ob.owned_exponents)


struct _Int15Operand(Movable):
    """One fifteen-bit operand of matmul_int15: its two planes and exponents."""
    var hi: Int
    var lo: Int
    var exponents: Int
    #: lane w910: which of the three lie on the device, bits 0 to 2
    var there: Int
    var rows: Int
    var cols: Int
    var owned_hi: List[Int8]
    var owned_lo: List[Int8]
    var owned_exponents: List[Int32]

    def __init__(out self):
        self.hi = 0
        self.lo = 0
        self.exponents = 0
        self.there = 0
        self.rows = 0
        self.cols = 0
        self.owned_hi = List[Int8]()
        self.owned_lo = List[Int8]()
        self.owned_exponents = List[Int32]()


def _int15_planes(a: _IntP, which: Int, name: String, who: String, mut dst: _Int15Operand) raises:
    """`_lin_int15_planes((hi, lo, exponents), name, who)` (:798-808): inputs `which` .. `which` + 2."""
    var sh = linalg_fn_shape(a, which)
    linalg_fn_admit_rank(name + " hi", sh, 2)
    var sl = linalg_fn_shape(a, which + 1)
    linalg_fn_admit_rank(name + " lo", sl, 2)
    var se = linalg_fn_shape(a, which + 2)
    linalg_fn_admit_rank(name + " exponents", se, 1)
    if len(sl) != len(sh) or sl[0] != sh[0] or sl[1] != sh[1]:
        raise Error("mojolearn.linalg." + who + ": " + name + " lo has shape " + shape_text(sl) + ", hi has "
            + shape_text(sh))
    if len(se) != 1 or se[0] != sh[0]:
        raise Error("mojolearn.linalg." + who + ": " + name + " exponents has shape " + shape_text(se) + ", want ("
            + String(sh[0]) + ",)")
    dst.hi = a[LINALG_FN_IN0 + which]
    dst.lo = a[LINALG_FN_IN0 + which + 1]
    dst.exponents = a[LINALG_FN_IN0 + which + 2]
    dst.there = _inputs_there(a, which, 3)
    dst.rows = sh[0]
    dst.cols = sh[1]


def _int15_quantize_into(lin: EntryRef, x: Int, rows: Int, cols: Int, mut dst: _Int15Operand) raises:
    """`lin_quantize_int15` (:775-788) into owned planes."""
    # unfilled, as the door's `lin_quantize_int15` (admitted_unfilled): the quantizer writes every plane word
    dst.owned_hi = List[Int8](unsafe_uninit_length=max(rows * cols, 1))
    dst.owned_lo = List[Int8](unsafe_uninit_length=max(rows * cols, 1))
    dst.owned_exponents = List[Int32](unsafe_uninit_length=max(rows, 1))
    dst.hi = Int(dst.owned_hi.unsafe_ptr())
    dst.lo = Int(dst.owned_lo.unsafe_ptr())
    dst.exponents = Int(dst.owned_exponents.unsafe_ptr())
    dst.rows = rows
    dst.cols = cols
    _int15(lin)
    # addrs (mirrored in quantize_int15_binding): hi, lo, exponents, x
    _ = _lin_call(lin, LIN_OP_QUANTIZE_INT15, [dst.hi, dst.lo, dst.exponents, x], [rows, cols])


def _int15_operand(lin: EntryRef, a: _IntP, q: _IntP, which: Int, name: String) raises -> _Int15Operand:
    """`_lin_int15_operand(x, name)` (:832-847): a (hi, lo, exponents) triple (C: `name` int8 hi with `name`_lo
    and `name`_exponents, N3), or a float32 matrix quantized here."""
    var operand = _Int15Operand()
    var dtype = _dtype_at(q, which)
    var parts = (1 if linalg_fn_given(a, which + 1) else 0) + (1 if linalg_fn_given(a, which + 2) else 0)
    if parts == 2 and (dtype == MEMBER_I32 or dtype == MEMBER_I64):
        # lane w64-r-int-arrays (box job cpc1-0006, conv_c.or298: "a_lo of dtype code 2 is not accepted"): the hi plane
        # given beside its lo plane and exponents as int32 / int64 codes (R's integer: a language with no int8 type;
        # the schema's lo plane casts the same codes, linalg.json a_lo / b_lo) is narrowed ONCE into an owned int8
        # plane, range-checked by core/member_convert.mojo (a code outside int8 refused, never wrapped), then read as
        # the int8 triple. Once per operand per call (row tasks inside member_convert); an int8 hi plane is untouched
        var sh = linalg_fn_shape(a, which)
        linalg_fn_admit_rank(name + " hi", sh, 2)
        operand.owned_hi = List[Int8](unsafe_uninit_length=max(sh[0] * sh[1], 1))
        try:
            member_convert(a[LINALG_FN_IN0 + which], dtype, sh[1], Int(operand.owned_hi.unsafe_ptr()), LINALG_FN_DT_I8,
                           sh[0], sh[1], False)
        except e:
            if not String(e).startswith("OverflowError"):
                raise e  # (audit w64a-admission: the repo's re-raise form, as core/interchange_out.mojo)
            raise Error("OverflowError: mojolearn core C API: matmul_int15(): " + name + " (the hi plane) holds a code "
                + "outside the int8 range (refused, never wrapped)")
        _int15_planes(a, which, name, String("matmul_int15"), operand)
        operand.hi = Int(operand.owned_hi.unsafe_ptr())
        operand.there &= 6  # (the narrowed plane is this call's host words)
        return operand^
    if dtype == LINALG_FN_DT_I8:
        if parts != 2:
            raise Error("TypeError: mojolearn.linalg.matmul_int15: " + name + " is a tuple of " + String(parts + 1)
                + "; a fifteen-bit operand is (hi, lo, exponents) from quantize_int15, or a float32 matrix")
        _int15_planes(a, which, name, String("matmul_int15"), operand)
        return operand^
    if parts != 0:
        raise Error("TypeError: mojolearn core C API: matmul_int15(): " + name + "_lo and " + name + "_exponents go "
            + "with the int8 hi plane in " + name + "; a float32 " + name + " is quantized by the call")
    var shape = linalg_fn_shape(a, which)
    _operand(name, dtype, shape)
    if _inputs_there(a, which, 1) != 0:
        # lane w910: quantized on the device, into words this call's `LentCall` holds
        operand.rows = shape[0]
        operand.cols = shape[1]
        operand.hi = _lent_call(a)[].made.room((shape[0] * shape[1] + 3) // 4)
        operand.lo = _lent_call(a)[].made.room((shape[0] * shape[1] + 3) // 4)
        operand.exponents = _lent_call(a)[].made.room(shape[0])
        operand.there = 7
        _int15(lin)
        _lin_run(lin, LIN_OP_QUANTIZE_INT15, 15,
                 [operand.hi, operand.lo, operand.exponents, a[LINALG_FN_IN0 + which]], [shape[0], shape[1]])
        return operand^
    _int15_quantize_into(lin, a[LINALG_FN_IN0 + which], shape[0], shape[1], operand)
    return operand^


def _matmul_int15(a: _IntP, q: _IntP) raises:
    """Op 12 `matmul_int15(a, b, *, out, device)` (`_lin_matmul_int15`, :863-899): inputs a, a_lo, a_exponents, b,
    b_lo, b_exponents (N3); output 0 the m x n product a @ b.T."""
    var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)
    var oa = _int15_operand(lin, a, q, 0, String("a"))
    var ob = _int15_operand(lin, a, q, 3, String("b"))
    var m = oa.rows
    var k = oa.cols
    var n = ob.rows
    var kb = ob.cols
    if k != kb:
        raise Error("mojolearn.linalg.matmul_int15: contracted extents differ, a "
            + "gives k=" + String(k) + " and b gives k=" + String(kb))
    # `_lin_int15_max_k` (:850-860): contract W-4
    if k > LINALG_FN_INT15_MAX_K:
        raise Error("mojolearn.linalg.matmul_int15: k=" + String(k) + " is above " + String(LINALG_FN_INT15_MAX_K)
            + ", the largest contracted extent " + String(LINALG_FN_PROFILE_INT15) + " accepts (contract W-4)")
    var there = (oa.there << 1) | (ob.there << 4)
    var dst = _matrix_out_at(a, 0, "product", MEMBER_F32, m, n, there)
    _int15(lin)
    # addrs (mirrored in gemm_int15_binding): c, a hi, a lo, a exponents, b hi, b lo, b exponents
    _lin_run(lin, LIN_OP_GEMM_INT15, there, [dst, oa.hi, oa.lo, oa.exponents, ob.hi, ob.lo, ob.exponents], [m, n, k])
    _ = len(oa.owned_hi)  # read through their addresses above
    _ = len(oa.owned_lo)
    _ = len(oa.owned_exponents)
    _ = len(ob.owned_hi)
    _ = len(ob.owned_lo)
    _ = len(ob.owned_exponents)


# TOMBSTONE: MOJOLEARN_AFN_GEMM_EPILOGUE's public function: op 19 `linalg_fast.matmul_fused` (refused on every column:
# no build set LINALG_FN_CAP_FUSED) and op 20 `linalg_fast.has_fused` (0 on every column) deleted 2026-12-16; code
# recoverable at 83a4028f3c. The two operation numbers are retired, not reused. See docs/TOMBSTONES.md.


# ---- the low-bit codecs (bindings/linalg_ops_lowbit_door.mojo:585-829)


def _to_bf16(a: _IntP, q: _IntP) raises:
    """Op 4 `to_bf16(x, *, device)` (`_lin_to_bf16`): x of any rank (cast once to float32 by the call, as the door's
    `admit_typed` converts it), not empty; the result field `bits` (bfloat16 bits, x's shape)."""
    var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)
    var shape = linalg_fn_shape(a, 0)
    linalg_fn_admit_rank(String("x"), shape, -1)
    var n = linalg_fn_count(shape)
    if a[LINALG_FN_CALL] != 0:
        linalg_fn_lowbit(lin)
        var there = _inputs_there(a, 0, 1) << 1
        var dst = _out_at(a, 0, "bits", LINALG_FN_DT_BF16, shape, there)
        _lin_run(lin, LIN_OP_TO_BF16, there, [dst, a[LINALG_FN_IN0]], [n])
        return
    comptime if AFN_GEMM_BF16_MMA:
        # lane w641 (T3, decision D5): the fast Apple library's own BF16 kernel, the removed linalg_fast.to_bf16's
        # (the same rounding: checks/numerics.mojo f32_to_bf16_bits_rne); a compile-time branch false in every
        # identical build, so no identical library compiles the fast module
        from gemm.apple_fast_bf16_public_run import afn_to_bf16_run
        if a[LINALG_FN_OUT0]:
            afn_to_bf16_run(a[LINALG_FN_IN0], a[LINALG_FN_OUT0], n)
            return
        var fast_bits = List[UInt8](unsafe_uninit_length=max(n * 2, 8))
        afn_to_bf16_run(a[LINALG_FN_IN0], Int(fast_bits.unsafe_ptr()), n)
        linalg_fn_field(a, String("bits"), LINALG_FN_DT_BF16, shape, fast_bits^)
        return
    linalg_fn_lowbit(lin)
    if a[LINALG_FN_OUT0]:
        # the caller's dst of x's shape (SHARED NEED S-SHAPE-OF of audit-p3-f3a-RESULT.md: an output "shape_of" an
        # array, written in place as the door writes its new array; no RESULT copy)
        _ = _lin_call(lin, LIN_OP_TO_BF16, [a[LINALG_FN_OUT0], a[LINALG_FN_IN0]], [n])
        return
    var bits = List[UInt8](unsafe_uninit_length=max(n * 2, 8))
    _ = _lin_call(lin, LIN_OP_TO_BF16, [Int(bits.unsafe_ptr()), a[LINALG_FN_IN0]], [n])
    linalg_fn_field(a, String("bits"), LINALG_FN_DT_BF16, shape, bits^)


def _widen(a: _IntP, name: String, field: String, who: String) raises:
    """`_lin_from_bf16` / lowbit `widen_bf16` (:599-610; lowbit door :321-334): bf16 bits of any rank, not empty
    (`who` names the empty refusal of lowbit's door), widened exactly; the field `field` (float32, the bits'
    shape)."""
    var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)
    var shape = linalg_fn_shape(a, 0)
    if who == "":
        linalg_fn_admit_rank(name, shape, -1)
    elif linalg_fn_count(shape) == 0:
        raise Error(who + ": " + name + " has no elements")
    var n = linalg_fn_count(shape)
    if a[LINALG_FN_CALL] != 0:
        linalg_fn_lowbit(lin)
        var there = _inputs_there(a, 0, 1) << 1
        var dst = _out_at(a, 0, "values", MEMBER_F32, shape, there)
        _lin_run(lin, LIN_OP_FROM_BF16, there, [dst, a[LINALG_FN_IN0]], [n])
        return
    comptime if AFN_GEMM_BF16_MMA:
        # lane w641 (T3, decision D5): linalg.from_bf16 in the fast Apple library runs its own BF16 kernel, the
        # removed linalg_fast.from_bf16's (an exact widening either way); false in every identical build (the import
        # sits directly under the compile-time branch: AGENTS.md part 6)
        from gemm.apple_fast_bf16_public_run import afn_from_bf16_run
        if who == "":
            if a[LINALG_FN_OUT0]:
                afn_from_bf16_run(a[LINALG_FN_IN0], a[LINALG_FN_OUT0], n)
                return
            var fast_values = List[UInt8](unsafe_uninit_length=max(n * 4, 8))
            afn_from_bf16_run(a[LINALG_FN_IN0], Int(fast_values.unsafe_ptr()), n)
            linalg_fn_field(a, field.copy(), MEMBER_F32, shape, fast_values^)
            return
    linalg_fn_lowbit(lin)
    if a[LINALG_FN_OUT0]:
        # the caller's dst of the bits' shape (SHARED NEED S-SHAPE-OF): written in place, no RESULT copy
        _ = _lin_call(lin, LIN_OP_FROM_BF16, [a[LINALG_FN_OUT0], a[LINALG_FN_IN0]], [n])
        return
    var values = List[UInt8](unsafe_uninit_length=max(n * 4, 8))
    _ = _lin_call(lin, LIN_OP_FROM_BF16, [Int(values.unsafe_ptr()), a[LINALG_FN_IN0]], [n])
    linalg_fn_field(a, field.copy(), MEMBER_F32, shape, values^)


def _widen_f16(a: _IntP) raises:
    """Op 31 `models.safetensors.widen_f16(bits, *, device)` (lane verify-in-core sub-lane M, 2026-12-08: the old
    package's door bindings/causal_checkpoint_door.mojo `checkpoint_widen_f16` :690-760, recoverable at 838ad63a2e, and
    its `_lin_from_f16`, bindings/linalg_ops_lowbit_door.mojo :613-624): float16 or uint16 bits of any rank (the same
    two-byte storage, taken as given by the C call: core/schema/functions/safetensors.json), widened exactly by the
    linalg table's LIN_OP_FROM_F16 (gemm/f16_widen.mojo's construction, the column's own: the host table on the CPU
    column, `from_f16_device` on a GPU column); the field `values` (float32, the bits' shape). An empty array answers an
    empty float32 array of its shape (the door's `checkpoint_zeros` :745-746), never a refusal and no table call.
    Once per call: one table call, no element loop here."""
    var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)
    var shape = linalg_fn_shape(a, 0)
    var n = linalg_fn_count(shape)
    if n > 0:
        # the door's `_lin_from_f16` reached the low-bit binding first (`lin_lowbit`), as widen_bf16 here
        linalg_fn_lowbit(lin)
    if a[LINALG_FN_CALL] != 0:
        # lane w910a: the bits lie on the device (an empty array too: `_out_at` answers its host field)
        var there = _inputs_there(a, 0, 1) << 1
        var dst = _out_at(a, 0, "values", MEMBER_F32, shape, there)
        if n > 0:
            _lin_run(lin, LIN_OP_FROM_F16, there, [dst, a[LINALG_FN_IN0]], [n])
        return
    if a[LINALG_FN_OUT0]:
        # the caller's dst of the bits' shape (SHARED NEED S-SHAPE-OF): written in place, no RESULT copy
        if n > 0:
            _ = _lin_call(lin, LIN_OP_FROM_F16, [a[LINALG_FN_OUT0], a[LINALG_FN_IN0]], [n])
        return
    var values = List[UInt8](unsafe_uninit_length=max(n * 4, 8))
    if n > 0:
        _ = _lin_call(lin, LIN_OP_FROM_F16, [Int(values.unsafe_ptr()), a[LINALG_FN_IN0]], [n])
    linalg_fn_field(a, String("values"), MEMBER_F32, shape, values^)


def _quantize_int8(a: _IntP, q: _IntP) raises:
    """Op 6 `quantize_int8(x, *, device)` (`_lin_quantize_int8`, `lin_quantize_int8`): x the float32 operand;
    outputs 0 codes (int8, x's shape), 1 exponents (int32, one per row)."""
    var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)
    var shape = linalg_fn_shape(a, 0)
    _operand(String("x"), q[LINALG_FN_DTYPE0], shape)
    var there = _inputs_there(a, 0, 1) << 2
    var codes = _matrix_out_at(a, 0, "codes", LINALG_FN_DT_I8, shape[0], shape[1], there)
    var exponents = _matrix_out_at(a, 1, "exponents", MEMBER_I32, shape[0], -1, there)
    linalg_fn_lowbit(lin)
    _lin_run(lin, LIN_OP_QUANTIZE_INT8, there, [codes, exponents, a[LINALG_FN_IN0]], [shape[0], shape[1]])


def _dequantize_int8(a: _IntP, q: _IntP) raises:
    """Op 7 `dequantize_int8(codes, exponents, *, device)` (`_lin_dequantize_int8`, :647-663): codes (int8, 2-D),
    exponents (int32, one per row); output 0 the float32 values."""
    var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)
    var sq = linalg_fn_shape(a, 0)
    linalg_fn_admit_rank(String("codes"), sq, 2)
    var se = linalg_fn_shape(a, 1)
    linalg_fn_admit_rank(String("exponents"), se, 1)
    if len(se) != 1 or se[0] != sq[0]:
        raise Error("mojolearn.linalg.dequantize_int8: exponents has shape " + shape_text(se) + ", want ("
            + String(sq[0]) + ",)")
    var there = _inputs_there(a, 0, 2) << 1
    var dst = _matrix_out_at(a, 0, "values", MEMBER_F32, sq[0], sq[1], there)
    linalg_fn_lowbit(lin)
    _lin_run(lin, LIN_OP_DEQUANTIZE_INT8, there, [dst, a[LINALG_FN_IN0], a[LINALG_FN_IN0 + 1]], [sq[0], sq[1]])


# BLOCK-SCALED FP8 AND FP4 (lane w946): ops 44 .. 47. The conversion, its layout and its rules are gemm/mx_cells.mojo's;
# here are the shapes. Both numeric modes serve them: every step is integer arithmetic, so there is one answer.


def _mx_extents(a: _IntP, which: Int, name: String, who: String) raises -> List[Int]:
    """Input `which`'s shape: at least one axis, and an element."""
    var shape = linalg_fn_shape(a, which)
    if len(shape) == 0:
        raise Error("ValueError: mojolearn.linalg." + who + ": " + name + " must have at least one axis (the blocks lie "
            + "along the last one)")
    linalg_fn_admit_rank(name, shape, -1)
    return shape^


def _to_mx(a: _IntP, element: Int, saturate: Int, who: String) raises:
    """Ops 44 `to_mxfp8(x, element, *, saturate, device)` and 46 `to_mxfp4(x, *, device)`: x of any rank from 1 (cast once
    to float32 by the call); the fields `codes` and `scales` (uint8), x's shape with its last extent the row's code bytes
    and blocks. `saturate` is 0 for the specification's overflow method (an 8-bit element's only), else 1."""
    var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)
    var shape = _mx_extents(a, 0, String("x"), who)
    var last = len(shape) - 1
    var cols = shape[last]
    var rows = linalg_fn_count(shape) // cols
    var code_shape = shape.copy()
    code_shape[last] = mx_code_bytes(element, cols)
    var scale_shape = shape.copy()
    scale_shape[last] = mx_blocks(cols)
    if a[LINALG_FN_CALL] != 0:
        var there = _inputs_there(a, 0, 1) << 2
        var codes_at = _out_at(a, 0, "codes", MEMBER_U8, code_shape, there)
        var scales_at = _out_at(a, 1, "scales", MEMBER_U8, scale_shape, there)
        _lin_run(lin, LIN_OP_TO_MX, there, [codes_at, scales_at, a[LINALG_FN_IN0]], [rows, cols, element, saturate])
        return
    var codes = List[UInt8](unsafe_uninit_length=max(linalg_fn_count(code_shape), 8))
    var scales = List[UInt8](unsafe_uninit_length=max(linalg_fn_count(scale_shape), 8))
    _ = _lin_call(lin, LIN_OP_TO_MX, [Int(codes.unsafe_ptr()), Int(scales.unsafe_ptr()), a[LINALG_FN_IN0]],
                  [rows, cols, element, saturate])
    linalg_fn_field(a, String("codes"), MEMBER_U8, code_shape, codes^)
    linalg_fn_field(a, String("scales"), MEMBER_U8, scale_shape, scales^)


def _mx_bytes(a: _IntP, q: _IntP, which: Int, count: Int, name: String, who: String, mut owned: List[UInt8]) raises -> Int:
    """The address of input `which`'s `count` bytes: the caller's own, or, given as int32 or int64 (a language with no
    unsigned byte), `owned`, converted once and range-checked, never wrapped."""
    var dtype = _dtype_at(q, which)
    if dtype == MEMBER_U8:
        return a[LINALG_FN_IN0 + which]
    owned = List[UInt8](unsafe_uninit_length=max(count, 8))
    try:
        member_convert(a[LINALG_FN_IN0 + which], dtype, count, Int(owned.unsafe_ptr()), MEMBER_U8, 1, count, False)
    except e:
        if not String(e).startswith("OverflowError"):
            raise e
        raise Error("OverflowError: mojolearn.linalg." + who + ": " + name + " holds a value outside 0 to 255")
    return Int(owned.unsafe_ptr())


def _from_mx(a: _IntP, q: _IntP, element: Int, who: String) raises:
    """Ops 45 `from_mxfp8(codes, scales, element, *, count, device)` and 47 `from_mxfp4(codes, scales, *, count, device)`:
    the field or the caller's dst `values` (float32), the codes' shape with its last extent the row's elements, which
    `count` (ints 1, given where ints 2 is 1) states: one form for both widths, though only two 4-bit elements a byte
    leave a choice."""
    var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)
    var shape = _mx_extents(a, 0, String("codes"), who)
    var given = _mx_extents(a, 1, String("scales"), who)
    var last = len(shape) - 1
    var code_count = linalg_fn_count(shape)
    var rows = code_count // shape[last]
    var held = 2 * shape[last] if element == MX_E2M1 else shape[last]
    var least = held - 1 if element == MX_E2M1 else held
    if q[2] != 0 and (q[1] < least or q[1] > held):
        raise Error("ValueError: mojolearn.linalg." + who + ": count is " + String(q[1]) + ", and rows of "
            + String(shape[last]) + " code bytes hold " + (String(least) + " or " if least != held else String(""))
            + String(held) + " elements")
    var cols = q[1] if q[2] != 0 else held
    shape[last] = cols
    var wanted = shape.copy()
    wanted[last] = mx_blocks(cols)
    var fits = len(given) == len(wanted)
    if fits:
        for axis in range(len(wanted)):  # small-loop(the scales' axes: at most 8)
            fits = fits and given[axis] == wanted[axis]
    if not fits:
        raise Error("ValueError: mojolearn.linalg." + who + ": scales has shape " + shape_text(given) + ", want "
            + shape_text(wanted) + ": one scale for every 32 elements of a row")
    var scale_count = linalg_fn_count(wanted)
    var owned_codes = List[UInt8]()
    var owned_scales = List[UInt8]()
    var codes = _mx_bytes(a, q, 0, code_count, String("codes"), who, owned_codes)
    var scales = _mx_bytes(a, q, 1, scale_count, String("scales"), who, owned_scales)
    var params: List[Int] = [rows, cols, element]
    if a[LINALG_FN_CALL] != 0:
        var there = _inputs_there(a, 0, 2) << 1
        var dst = _out_at(a, 0, "values", MEMBER_F32, shape, there)
        _lin_run(lin, LIN_OP_FROM_MX, there, [dst, codes, scales], params)
    elif a[LINALG_FN_OUT0]:
        # from_mxfp8: the caller's dst of the codes' shape, written in place
        _ = _lin_call(lin, LIN_OP_FROM_MX, [a[LINALG_FN_OUT0], codes, scales], params)
    else:
        var count = rows * cols
        var values = List[UInt8](unsafe_uninit_length=max(count * 4, 8))
        _ = _lin_call(lin, LIN_OP_FROM_MX, [Int(values.unsafe_ptr()), codes, scales], params)
        linalg_fn_field(a, String("values"), MEMBER_F32, shape, values^)
    _ = len(owned_codes)  # read through their addresses above
    _ = len(owned_scales)


def _mx(operation: Int, a: _IntP, q: _IntP) raises:
    """Ops 44 .. 47: ints 0 the element of the FP8 pair; ints 1 to_mxfp8's saturate, or the count of an unpacking with ints
    2 (1 given, 0 None)."""
    if operation == LINALG_FN_TO_MXFP8:
        _to_mx(a, q[0], q[1], String("to_mxfp8"))
    elif operation == LINALG_FN_FROM_MXFP8:
        _from_mx(a, q, q[0], String("from_mxfp8"))
    elif operation == LINALG_FN_TO_MXFP4:
        _to_mx(a, MX_E2M1, 1, String("to_mxfp4"))
    else:
        _from_mx(a, q, MX_E2M1, String("from_mxfp4"))


def _quantize_int15(a: _IntP, q: _IntP) raises:
    """Op 10 `quantize_int15(x, *, device)`: outputs 0 hi, 1 lo (int8, x's shape), 2 exponents (int32 per row)."""
    var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)
    var shape = linalg_fn_shape(a, 0)
    _operand(String("x"), q[LINALG_FN_DTYPE0], shape)
    var there = _inputs_there(a, 0, 1) << 3
    var hi = _matrix_out_at(a, 0, "hi", LINALG_FN_DT_I8, shape[0], shape[1], there)
    var lo = _matrix_out_at(a, 1, "lo", LINALG_FN_DT_I8, shape[0], shape[1], there)
    var exponents = _matrix_out_at(a, 2, "exponents", MEMBER_I32, shape[0], -1, there)
    _int15(lin)
    _lin_run(lin, LIN_OP_QUANTIZE_INT15, there, [hi, lo, exponents, a[LINALG_FN_IN0]], [shape[0], shape[1]])


def _dequantize_int15(a: _IntP, q: _IntP) raises:
    """Op 11 `dequantize_int15(hi, lo, exponents, *, device)` (`_lin_dequantize_int15`, :811-829): output 0 the
    float32 values."""
    var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)
    var planes = _Int15Operand()
    _int15_planes(a, 0, String("operand"), String("dequantize_int15"), planes)
    var there = planes.there << 1
    var dst = _matrix_out_at(a, 0, "values", MEMBER_F32, planes.rows, planes.cols, there)
    _int15(lin)
    # addrs: y, hi, lo, exponents (mirrored in the binding)
    _lin_run(lin, LIN_OP_DEQUANTIZE_INT15, there, [dst, planes.hi, planes.lo, planes.exponents],
             [planes.rows, planes.cols])


# ---- the decompositions (bindings/linalg_ops_decomp_door.mojo; the host operand's sequences: a C caller's array
# is a host array, so the doors' TrainDeviceArray forms have no C form)


def _kit(a: _IntP) raises -> LinKit:
    """`_lin_kit(_lin_xd(device))`: the typed kit over the column's x_decomp table and its capability word (read
    once per call, as the door's connection snapshot holds it)."""
    var xd = linalg_fn_entry_ref(a, LINALG_FN_XD)
    var caps = entry_ref_call(xd, XD_CAPABILITIES, List[Int](), List[Int](), List[Float64]())
    return LinKit(xd, caps)


def _tsqr_release(xd: EntryRef, owner: Int):
    """`_lin_tsqr_release` (:168-177): free the factorization `owner` names (XD_TSQR_Q with k == 0)."""
    try:
        var one = List[Float32](length=1, fill=0.0)
        var addresses: List[Int] = [Int(one.unsafe_ptr()), Int(one.unsafe_ptr())]
        _ = entry_ref_call(xd, XD_TSQR_Q, addresses, [1, 1, 0, owner], List[Float64]())
        _ = len(one)  # keep the word alive through the call above
    except:
        pass


def _f32_zeros(count: Int) -> List[Float32]:
    return List[Float32](length=max(count, 1), fill=0.0)


def _f32_field(a: _IntP, var name: String, words: List[Float32], shape: List[Int]) raises:
    linalg_fn_field(a, name^, MEMBER_F32, shape, _copy_bytes(Int(words.unsafe_ptr()), linalg_fn_count(shape) * 4))


def _svdvals_into(a: _IntP, rows: Int, cols: Int, var name: String) raises:
    """`lin_svdvals_of` (:228-249): the singular values of the operand at input 0 (a wide A's through A^T, the entry's
    `wide` word); the field `name`."""
    var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)
    var wide = rows < cols
    var params: List[Int] = [rows, cols]
    if wide:
        params = [cols, rows, 1]
    var n_values = rows if wide else cols
    var values = _f32_zeros(n_values)
    _ = _lin_call(lin, LIN_OP_SVDVALS, [a[LINALG_FN_IN0], Int(values.unsafe_ptr())], params)
    _f32_field(a, name^, values, [n_values])


def _svd_admit(a: _IntP, q: _IntP, check_word: Int) raises -> List[Int]:
    """scipy.linalg.svd's admission (SciPy 1.18, scipy/linalg/_decomp_svd.py:143-160; svdvals is svd(compute_uv=0)):
    the float32 profile's dtype, the finite scan when int `check_word` is set (`_asarray_validated`), then fewer than
    two dimensions refused in SciPy's words. Returns a's shape. Once per call (lane w641, T3)."""
    var shape = linalg_fn_shape(a, 0)
    _profile_dtype_refuse(String("a"), q[LINALG_FN_DTYPE0])
    if q[check_word] != 0:
        _finite_or_refuse(a, 0, linalg_fn_count(shape))
    if len(shape) < 2:
        raise Error("ValueError: Expected at least ndim=2, got a1.ndim=" + String(len(shape)))
    return shape^


def _svdvals(a: _IntP, q: _IntP) raises:
    """Op 15 `svdvals(a, overwrite_a=False, check_finite=True, *, device)` (scipy.linalg.svdvals, SciPy 1.18; lane
    w641, T3: was numpy's svdvals(a)): int 0 check_finite; the field `values`, (..., K) for a stack; an empty a gives
    (..., 0)."""
    var shape = _svd_admit(a, q, 0)
    var nd = len(shape)
    var batch = _batch_of(shape, 2)
    if linalg_fn_count(shape) == 0:
        var s_shape = batch.copy()
        s_shape.append(0)
        linalg_fn_field(a, String("values"), MEMBER_F32, s_shape, _f32_words(0))
        return
    if a[LINALG_FN_CALL] != 0:
        _svd_lent(a, batch, shape[nd - 2], shape[nd - 1], False, False, False, String("values"))
        return
    if len(batch) > 0:
        _over_stack(a, q, LINALG_FN_SVDVALS, shape)
        return
    _svdvals_into(a, shape[nd - 2], shape[nd - 1], String("values"))


#: scipy.linalg.eigh's request (audit w530-t8a; core/schema/functions/linalg.json eigh's note): ints 0 .. 7, the lent
#: subsets at addresses 14 (int 15 its count) and 23 (int 7 its count), the driver's code at float 0
comptime _EIGH_Q_LOWER = 0
comptime _EIGH_Q_VALUES_ONLY = 1
comptime _EIGH_Q_TYPE = 2
comptime _EIGH_Q_CHECK_FINITE = 3
comptime _EIGH_Q_INDEX = 4
comptime _EIGH_Q_INDEX_EXACT = 5
comptime _EIGH_Q_VALUE = 6
comptime _EIGH_Q_VALUE_COUNT = 7
comptime _EIGH_A_INDEX = 14
comptime _EIGH_A_VALUE = 23
comptime _EIGH_F_DRIVER = 0


def _eigh_driver_name(code: Int) -> String:
    """SciPy's driver name of a code (the schema's spellings: 1 ev, 2 evd, 3 evr, 4 evx, and the generalized problem's
    5 gv, 6 gvd, 7 gvx)."""
    if code == 1:
        return "ev"
    if code == 2:
        return "evd"
    if code == 3:
        return "evr"
    if code == 4:
        return "evx"
    if code == 5:
        return "gv"
    if code == 6:
        return "gvd"
    return "gvx"


def _eigh_factors(mut kit: LinKit, lin: EntryRef, a: _IntP, n: Int, lower: Bool, count: Int) raises -> Int:
    """The generalized problem's b (`count` matrices, input 1): each one's Cholesky factor L, b = L L^T, from the triangle
    `lower` names, as `linalg.cholesky` factors it: a kit matrix of count n rows and n columns. A b that has none is
    refused in SciPy's words."""
    var factors = kit.zeros(count * n, n)
    var sym = kit.zeros(n, n)
    var factors_at = kit.ptr(factors)
    var sym_at = kit.ptr(sym)
    var src = _f32_at(a, 1)
    var scalars = List[Float64](length=4, fill=Float64(0.0))
    for k in range(count):  # driver-loop: over b's matrices (each factor is parallel inside its table)
        if lower:
            _lin_move[_MOVE_SYM_LOWER](src + k * n * n, sym_at, n)
        else:
            _lin_move[_MOVE_SYM_UPPER](src + k * n * n, sym_at, n)
        var info = _chol_factor(lin, Int(sym_at), Int(factors_at + k * n * n), scalars, n)
        if info != 0:
            raise Error("LinAlgError: The leading minor of order " + String(info) + " of B is not positive definite. The "
                + "factorization of B could not be completed and no eigenvalues or eigenvectors were computed.")
    return factors


def _eigh_reduced(
    mut kit: LinKit, lin: EntryRef, a: _IntP, n: Int, lower: Bool, itype: Int, factors: Int, items: Int,
    out_batch: List[Int], abatch: List[Int], bbatch: List[Int],
) raises -> Int:
    """The standard problem each generalized one becomes with b = L L^T (LAPACK sygst): C = L^-1 a L^-T for type 1
    (a x = w b x), C = L^T a L for type 2 (a b x = w x) and type 3 (b a x = w x). A kit matrix of items n rows and n
    columns; a is read from the triangle `lower` names. One matrix's work is two solves or two products of the table."""
    var made = kit.zeros(items * n, n)
    var sym = kit.zeros(n, n)
    var half = kit.zeros(n, n)
    var turned = kit.zeros(n, n)
    var made_at = kit.ptr(made)
    var sym_at = kit.ptr(sym)
    var half_at = kit.ptr(half)
    var turned_at = kit.ptr(turned)
    var factors_at = kit.ptr(factors)
    var src = _f32_at(a, 0)
    var cells = n * n
    var solve: List[Int] = [n, n, 1, 0, 0]  # L, its lower triangle, not transposed, its own diagonal
    for item in range(items):  # driver-loop: over the stack's matrices (each step is parallel inside its table)
        var at = src + _bcast_index(item, out_batch, abatch) * cells
        var l_at = Int(factors_at + _bcast_index(item, out_batch, bbatch) * cells)
        var c_at = Int(made_at + item * cells)
        if lower:
            _lin_move[_MOVE_SYM_LOWER](at, sym_at, n)
        else:
            _lin_move[_MOVE_SYM_UPPER](at, sym_at, n)
        if itype == 1:
            _ = _lin_call(lin, LIN_OP_TRSM, [l_at, Int(sym_at), Int(half_at)], solve)  # L^-1 a
            _lin_move[_MOVE_TRANSPOSE](half_at, turned_at, n)  # a L^-T
            _ = _lin_call(lin, LIN_OP_TRSM, [l_at, Int(turned_at), c_at], solve)
        else:
            # (lane w890: the kit's product, which a matrix lent on the device takes too: was the linalg table's GEMM)
            var l = kit.borrow(l_at, n, n)
            var s = kit.borrow(Int(sym_at), n, n)
            var right = kit.mm(s, l)
            var product = kit.mm(l, right, ta=True)  # L^T (a L)
            unsafe_memcpy(dest=_F32P(unsafe_from_address=c_at), src=kit.ptr(product), count=cells)
    if not host_all_finite_f32(made_at, items * cells):
        raise Error("LinAlgError: eigh: the reduction of the generalized problem by b's Cholesky factor passes float32's "
            + "range; scale a or b")
    return made


def _eigh_turned_back(
    mut kit: LinKit, lin: EntryRef, n: Int, m: Int, itype: Int, factors: Int, items: Int, out_batch: List[Int],
    bbatch: List[Int], v_at: Int,
) raises:
    """The generalized problems' vectors in the place of the standard ones' at address `v_at` (`items` matrices of n rows
    and m columns): x = L^-T y for types 1 and 2 (x^T b x = 1) and x = L y for type 3 (x^T b^-1 x = 1), LAPACK sygv's, each
    with its entry of largest magnitude positive. The last product, by the signs, is written there itself: no copy."""
    var factors_at = kit.addr(factors)
    for item in range(items):  # driver-loop: over the stack's matrices (each step is parallel inside its table)
        var y_at = v_at + item * n * m * 4
        var l_at = factors_at + _bcast_index(item, out_batch, bbatch) * n * n * 4
        var x: Int
        if itype == 3:
            var l = kit.borrow(l_at, n, n)
            var y = kit.borrow(y_at, n, m)
            x = kit.mm(l, y)
        else:
            x = kit.zeros(n, m)
            _ = _lin_call(lin, LIN_OP_TRSM, [l_at, y_at, kit.addr(x)], [n, m, 1, 1, 0])
        var signs = kit.absmax_signs(x, True)
        kit.mul_into(x, signs, y_at)


def _eigh_unpack_text(count: Int, generator: Bool) -> String:
    """Python's words for `lo, hi = <count values>` (a generator's too-many form names no count)."""
    if count < 2:
        return "ValueError: not enough values to unpack (expected 2, got " + String(count) + ")"
    if generator:
        return "ValueError: too many values to unpack (expected 2)"
    return "ValueError: too many values to unpack (expected 2, got " + String(count) + ")"


def _eigh_int_of(x: Float64) raises -> Int:
    """Python's int() of a float (toward zero), in its words for NaN and infinity. A finite float beyond the int64
    range (Python's int is unbounded) is held at the range's edge: it is an index out of bounds either way."""
    if x != x:
        raise Error("ValueError: cannot convert float NaN to integer")
    if abs(x) > Float64(1.7976931348623157e308):
        raise Error("OverflowError: cannot convert float infinity to integer")
    if x > Float64(9.2e18):
        return Int(Float64(9.2e18))
    if x < Float64(-9.2e18):
        return Int(Float64(-9.2e18))
    return Int(x)


def _eigh(a: _IntP, q: _IntP, f: _F64P, values_only: Bool) raises:
    """Ops 14 `eigh` and 36 `eigvalsh` (scipy.linalg.eigh / eigvalsh under `_apply_over_batch(('a', 2), ('b', 2))`;
    audit w530-t8a: SciPy's signature, the linalg namespace being SciPy's): (a, b=None, *, lower=True,
    eigvals_only=False, overwrite_a, overwrite_b, type=1, check_finite=True, subset_by_index=None,
    subset_by_value=None, driver=None). ONE BODY: each matrix of the stack is the kit's eigh (XD_EIGH, the round-robin
    Jacobi of `_lin_eigh`, uplo 1 for lower, 2 for upper: the old UPLO codes, so the default call keeps its words), its
    ascending answer's selected columns packed. Fields w (the stack's extents, then M) and, unless eigvals_only, v
    (the stack's extents, then (N, M)). SciPy's order: the driver's name (the schema), the stack's broadcast and
    zero-size refusal, a's finiteness, a square, the empty matrix, b's checks, the two subsets, the driver's checks.
    With b (lane w844: was refused, and `type` with it) the stack is first replaced by the standard problems of
    `_eigh_reduced`, and the vectors kept turned back by `_eigh_turned_back`; the loop between is the same. Once per
    call outside the stack's loop; the solves are the kit's (parallel inside)."""
    var who = String("mojolearn.linalg.eigvalsh") if values_only else String("mojolearn.linalg.eigh")
    var fname = String("eigvalsh") if values_only else String("eigh")
    var eigvals_only = values_only or q[_EIGH_Q_VALUES_ONLY] != 0
    var check_finite = q[_EIGH_Q_CHECK_FINITE] != 0
    var uplo = 1 if q[_EIGH_Q_LOWER] != 0 else 2
    _profile_dtype_refuse(String("a"), q[LINALG_FN_DTYPE0])
    var shape = linalg_fn_shape(a, 0)
    var has_b = a[LINALG_FN_SHAPE0 + 1] != 0  # input 1's shape block: 0 when b is None
    var bshape = linalg_fn_shape(a, 1) if has_b else List[Int]()
    if has_b:
        _profile_dtype_refuse(String("b"), q[LINALG_FN_DTYPE0 + 1])
    # _apply_over_batch: a's and b's batches (the extents before the last two), broadcast; a zero-size batch refused
    var abatch = _batch_of(shape, 2)
    var bbatch = _batch_of(bshape, 2) if has_b else List[Int]()
    var batched = len(abatch) > 0 or len(bbatch) > 0
    var out_batch = _broadcast_batch(abatch, bbatch) if batched else List[Int]()
    var items = _batch_items(fname, batched, out_batch)
    # _asarray_validated(a, check_finite), then the square
    var acount = linalg_fn_count(shape)
    var finite = acount <= 0 or _finite_words(a, 0, acount)
    if check_finite and not finite:
        raise Error("ValueError: array must not contain infs or NaNs")
    var r = len(shape)
    if r < 2 or shape[r - 1] != shape[r - 2]:
        raise Error("ValueError: expected square \"a\" matrix")
    var n = shape[r - 1]
    var vshape = out_batch.copy()
    if n == 0:
        # SciPy's square empty matrix: w (0,), v (0, 0), before any other check
        var wshape = out_batch.copy()
        wshape.append(0)
        linalg_fn_field(a, String("w"), MEMBER_F32, wshape, _f32_words(0))
        if not eigvals_only:
            vshape.append(0)
            vshape.append(0)
            linalg_fn_field(a, String("v"), MEMBER_F32, vshape, _f32_words(0))
        return
    var b_finite = True
    if has_b:
        var bcount = linalg_fn_count(bshape)
        b_finite = bcount <= 0 or _finite_words(a, 1, bcount)
        if check_finite and not b_finite:
            raise Error("ValueError: array must not contain infs or NaNs")
        var rb = len(bshape)
        if rb < 2 or bshape[rb - 1] != bshape[rb - 2]:
            raise Error("ValueError: expected square \"b\" matrix")
        if bshape[rb - 1] != n:
            raise Error("ValueError: wrong b dimensions (" + String(bshape[rb - 1]) + ", " + String(bshape[rb - 1])
                + "), should be (" + String(n) + ", " + String(n) + ")")
        var itype = q[_EIGH_Q_TYPE]
        if itype < 1 or itype > 3:
            raise Error("ValueError: \"type\" keyword only accepts 1, 2, and 3.")
    # the subsets (SciPy reads each when it is truthy: a non-empty sequence)
    var by_index = q[_EIGH_Q_INDEX] != 0 and q[LINALG_FN_COUNT] > 0 and a[_EIGH_A_INDEX] != 0
    var by_value = q[_EIGH_Q_VALUE] != 0 and q[_EIGH_Q_VALUE_COUNT] > 0 and a[_EIGH_A_VALUE] != 0
    var subset = q[_EIGH_Q_INDEX] != 0 or q[_EIGH_Q_VALUE] != 0
    if by_index and by_value:
        raise Error("ValueError: Either index or value subset can be requested.")
    var first = 0
    var m = n
    var vlo = Float32(0.0)
    var vhi = Float32(0.0)
    if by_index:
        var count = q[LINALG_FN_COUNT]
        if count != 2:
            raise Error(_eigh_unpack_text(count, True))
        var lo = 0
        var hi = 0
        if q[_EIGH_Q_INDEX_EXACT] != 0:
            var iv = _I64P(unsafe_from_address=a[_EIGH_A_INDEX])
            lo = Int(iv[0])
            hi = Int(iv[1])
        else:
            var fv = _F64P(unsafe_from_address=a[_EIGH_A_INDEX])
            lo = _eigh_int_of(fv[0])
            hi = _eigh_int_of(fv[1])
        if not (0 <= lo and lo <= hi and hi < n):
            raise Error("ValueError: Requested eigenvalue indices are not valid. Valid range is [0, " + String(n - 1)
                + "] and start <= end, but start=" + String(lo) + ", end=" + String(hi) + " is given")
        first = lo
        m = hi - lo + 1
    if by_value:
        var count = q[_EIGH_Q_VALUE_COUNT]
        if count != 2:
            raise Error(_eigh_unpack_text(count, False))
        var fv = _F64P(unsafe_from_address=a[_EIGH_A_VALUE])
        var lo = fv[0]
        var hi = fv[1]
        # -inf <= lo < hi <= inf (a NaN bound fails every comparison)
        if not (lo < hi):
            raise Error("ValueError: Requested eigenvalue bounds are not valid. Valid range is (-inf, inf) and low < "
                + "high, but low=" + String(lo) + ", high=" + String(hi) + " is given")
        # LAPACK's single-precision driver compares in float32 (SciPy hands it vl, vu as REAL)
        vlo = Float32(lo)
        vhi = Float32(hi)
    var driver = Int(f[_EIGH_F_DRIVER])
    if driver != 0:
        var name = _eigh_driver_name(driver)
        if not has_b and driver >= 5:
            raise Error("ValueError: " + name + " requires input b array to be supplied for generalized eigenvalue "
                + "problems.")
        if has_b and driver <= 4:
            raise Error("ValueError: \"" + name + "\" does not accept input b array for standard eigenvalue problems.")
        if subset and (driver == 1 or driver == 2 or driver == 5 or driver == 6):
            raise Error("ValueError: \"" + name + "\" cannot compute subsets of eigenvalues")
    # (lane w768a: past SciPy's own checks every driver word is answered by the one Jacobi: a LAPACK routine's name names
    # no other mathematical result; the parameter's doc says so)
    if not finite or not b_finite:
        # check_finite=False: SciPy's LAPACK answer is undefined on an infinity or NaN; the Jacobi has none
        raise Error("ValueError: " + who + ": " + ("b" if finite else "a") + " must be finite (check_finite=False skips "
            + "SciPy's check, whose LAPACK answer is then undefined; this library refuses instead)")
    # every matrix of the stack: the kit's eigh, its selected values and columns copied once, straight from the kit
    # into the fields (the no-subset call copies w and v once, as the old door copied them into its outputs).
    # subset_by_value: each matrix's run of indices in (low, high], the same count for every matrix (SciPy stacks the
    # results: numpy's words otherwise)
    if a[LINALG_FN_CALL] != 0:
        _eigh_lent(a, n, m, first, by_value, vlo, vhi, uplo, q[_EIGH_Q_TYPE] if has_b else 0, eigvals_only, items, out_batch,
                   abatch, bbatch)
        return
    var cells = n * n
    var firsts = List[Int](length=max(items, 1), fill=first)
    var wout = _f32_words(0)
    var vout = _f32_words(0)
    var kit = _kit(a)
    try:
        var src = a[LINALG_FN_IN0]
        var factors = 0
        if has_b:
            # the standard problems of the generalized ones, one for each item of the stack, whole symmetric matrices
            var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)
            factors = _eigh_factors(kit, lin, a, n, uplo == 1, _items_of(bbatch))
            var reduced = _eigh_reduced(kit, lin, a, n, uplo == 1, q[_EIGH_Q_TYPE], factors, items, out_batch, abatch,
                                        bbatch)
            src = kit.addr(reduced)
            abatch = out_batch.copy()
            uplo = 1
        for item in range(items):  # driver-loop: over the stack's matrices (each solve is parallel inside the kit)
            var at = src + _bcast_index(item, out_batch, abatch) * cells * 4
            var v = 0
            var x = kit.borrow(at, n, n)
            var w = kit.eigh(x, uplo, v)
            var wsrc = kit.ptr(w)
            if by_value:
                var lo_k = 0
                var hi_k = 0
                for k in range(n):  # small-loop(one matrix's eigenvalues, ascending: two compares each)
                    if wsrc[k] <= vlo:
                        lo_k = k + 1
                    if wsrc[k] <= vhi:
                        hi_k = k + 1
                var m_k = max(hi_k - lo_k, 0)
                if item == 0:
                    m = m_k
                elif m_k != m:
                    raise Error("ValueError: all input arrays must have the same shape")
                firsts[item] = lo_k
            if item == 0:
                wout = _f32_words(items * m)
                if not eigvals_only:
                    vout = _f32_words(items * n * m)
            var f0 = firsts[item]
            if m > 0:
                unsafe_memcpy(dest=_F32P(unsafe_from_address=Int(wout.unsafe_ptr()) + item * m * 4), src=wsrc + f0,
                              count=m)
            if not eigvals_only and m > 0:
                var vsrc = kit.ptr(v)
                var vdst = _F32P(unsafe_from_address=Int(vout.unsafe_ptr()) + item * n * m * 4)
                if m == n:
                    unsafe_memcpy(dest=vdst, src=vsrc, count=cells)
                else:
                    for i in range(n):  # small-loop(the rows: the selected columns of each, one copy)
                        unsafe_memcpy(dest=vdst + i * m, src=vsrc + i * n + f0, count=m)
        if has_b and not eigvals_only and m > 0:
            _eigh_turned_back(kit, linalg_fn_entry_ref(a, LINALG_FN_LIN), n, m, q[_EIGH_Q_TYPE], factors, items,
                              out_batch, bbatch, Int(vout.unsafe_ptr()))
    finally:
        kit.close()
    var wshape = out_batch.copy()
    wshape.append(m)
    linalg_fn_field(a, String("w"), MEMBER_F32, wshape, wout^)
    if not eigvals_only:
        vshape.append(n)
        vshape.append(m)
        linalg_fn_field(a, String("v"), MEMBER_F32, vshape, vout^)


#: qr's mode codes (lane w641, T3: scipy.linalg.qr's modes; the numbers are the old numpy codes of the same shapes:
#: 'reduced' was 1, 'complete' 2): int 0 of the request
comptime _QR_R = 0
comptime _QR_ECONOMIC = 1
comptime _QR_FULL = 2
comptime _QR_RAW = 3


def _qr_nest(a: _IntP, path: String, count: Int) raises:
    """The RESULT's nesting words saying output `path` is a tuple of `count` items (its fields "<path>.<i>"):
    SciPy's ((h, tau), R) of mode 'raw' and its (R,) of mode 'r' (core/result_array.mojo `ResultNesting`). Once per
    call."""
    var nesting = ResultNesting()
    nesting.as_tuple(path, count)
    var reserved = nesting.fields()
    for i in range(len(reserved)):  # small-loop(the three reserved nesting fields)
        _results(a)[].append(reserved[i].copy())


def linalg_order_bytes(order: List[Int32], cols: Int, mut data: List[UInt8]):
    """The order appended to an int32 field's bytes."""
    for c in range(cols):  # small-loop(the matrix's columns: one int32 each)
        var word = order[c].cast[DType.uint32]()
        for shift in range(4):  # small-loop(a word's bytes)
            data.append(UInt8((word >> UInt32(8 * shift)) & UInt32(255)))


def _qr_kit(a: _IntP, rows: Int, cols: Int, mode: Int, pivoting: Bool) raises:
    """`_lin_qr_kit` (:404-441): geqrf, then orgqr / triu on the kit. mode `_QR_*` (lane w641: scipy.linalg.qr's
    answers): 'r' (R, M x N, as the tuple (R,)), 'economic' (Q (M, K), R (K, N)), 'full' (Q (M, M), R (M, N)), 'raw'
    (the tuple (h, tau) of geqrf's own words, h the factored matrix (M, N) as SciPy returns it, then R (K, N), the
    upper part of h with geqrf's signs). pivoting (lane w844): the factors of a[:, P], P the order `linalg_pivot_order`
    finds, and the field P after them; mode 'r' then answers the pair (R, P)."""
    var kit = _kit(a)
    var pivots = List[UInt8](capacity=4 * cols)
    try:
        var tau = 0
        var factor = 0
        var kk = min(rows, cols)
        var x = kit.borrow(a[LINALG_FN_IN0], rows, cols)
        if pivoting:
            var order = linalg_pivot_order(kit, a[LINALG_FN_IN0], rows, cols, False)
            var index = linalg_order_row(kit, order, cols)
            x = kit.take_cols_m(x, index, cols)
            linalg_order_bytes(order, cols, pivots)
        var h = kit.geqrf(x, tau)
        if mode == _QR_RAW:
            # SciPy's 'raw': ((qr, tau), R), qr geqrf's factored matrix (M, N) and R its upper K x N part, no sign rule
            # (lane w641: was numpy's (h, tau) with h transposed (N, M))
            _kit_field(a, kit, h, String("Q.0"), [kit.r(h), kit.c(h)])
            _kit_field(a, kit, tau, String("Q.1"), [kk])
            _qr_nest(a, String("Q"), 2)
            var r_raw = kit.triu(h, kk)
            _kit_field(a, kit, r_raw, String("R"), [kit.r(r_raw), kit.c(r_raw)])
            if pivoting:
                linalg_fn_field(a, String("P"), MEMBER_I32, [cols], pivots.copy())
            return
        if mode == _QR_FULL:
            factor = kit.orgqr(h, tau, rows)
        elif mode == _QR_ECONOMIC:
            factor = kit.orgqr(h, tau, kk)
        # R (M x N, upper trapezoidal) for 'r' and 'full', (K x N) for 'economic'
        var r_rows = rows if (mode == _QR_FULL or mode == _QR_R) else kk
        var r_cut = kit.triu(h, r_rows)
        # lane w530-t13: THE SIGN RULE of every mode but 'raw' (the TSQR route's already): R's diagonal is made
        # non-negative, its rows and Q's columns flipped together (Householder's geqrf leaves -sign(alpha) there)
        var signs = _qr_diag_signs(kit, r_cut, kk)
        var row_signs = _signs_to(kit, signs, kk, r_rows)
        var row_column = kit.reshape(row_signs, r_rows, 1)
        r_cut = kit.ew(OP_MUL, r_cut, row_column)
        if mode == _QR_R and pivoting:  # SciPy's (R, P)
            _kit_field(a, kit, r_cut, String("R"), [kit.r(r_cut), kit.c(r_cut)])
            linalg_fn_field(a, String("P"), MEMBER_I32, [cols], pivots.copy())
            return
        if mode == _QR_R:
            # SciPy's 'r' answers the tuple (R,)
            _kit_field(a, kit, r_cut, String("R.0"), [kit.r(r_cut), kit.c(r_cut)])
            _qr_nest(a, String("R"), 1)
            return
        var q_cols = kit.c(factor)
        var column_signs = _signs_to(kit, signs, kk, q_cols)
        factor = kit.ew(OP_MUL, factor, column_signs)
        _kit_field(a, kit, factor, String("Q"), [kit.r(factor), kit.c(factor)])
        _kit_field(a, kit, r_cut, String("R"), [kit.r(r_cut), kit.c(r_cut)])
        if pivoting:
            linalg_fn_field(a, String("P"), MEMBER_I32, [cols], pivots.copy())
    finally:
        kit.close()


def _qr_diag_signs(mut kit: LinKit, r: Int, k: Int) raises -> Int:
    """lane w530-t13: -1 where R's diagonal entry i < k is negative, else +1 (zero, NaN and -0.0 keep their row):
    a 1 x k matrix, the kit's strided diagonal through `neg_signs` (two elementwise launches; once per call)."""
    var diagonal = kit.strided(r, k, kit.c(r) + 1, 0)
    return kit.neg_signs(diagonal)


def _signs_to(mut kit: LinKit, signs: Int, k: Int, width: Int) raises -> Int:
    """The 1 x k signs extended to 1 x width with +1 (the rows of a complete R and the columns of a complete Q
    beyond K pair with nothing)."""
    if width <= k:
        return signs
    var ones = kit.constant(1.0, 1, width - k)
    return kit.hstack2(signs, ones)


def _qr_tsqr(a: _IntP, rows: Int, cols: Int) raises:
    """`_lin_qr_q`'s TSQR route (:451-476, 'reduced' of a tall matrix at most TS_MAX_N wide): R of the TSQR, its
    rows signed so the diagonal is non-negative (XD_R_SIGNS), Q = the kept reflectors applied to the signs matrix.
    The factorization is freed on every path. Fields Q, R."""
    var xd = linalg_fn_entry_ref(a, LINALG_FN_XD)
    # the signs matrix first: nothing that can raise sits between the kept factorization and the try that frees it
    var signs = _f32_zeros(cols * cols)
    var r = _f32_zeros(cols * cols)
    # ORDER MATCHES x_decomp/api.mojo tsqr_r_run: (a, b, r_out), params (m, d, nrhs, keep); b unread when nrhs is 0
    var owner = entry_ref_call(xd, XD_TSQR_R, [a[LINALG_FN_IN0], a[LINALG_FN_IN0], Int(r.unsafe_ptr())],
                               [rows, cols, 0, 1], List[Float64]())
    var signed = False
    try:
        _ = entry_ref_call(xd, XD_R_SIGNS, [Int(r.unsafe_ptr()), Int(signs.unsafe_ptr())], [cols], List[Float64]())
        signed = True
    finally:
        if not signed:
            _tsqr_release(xd, owner)
    var qm = _f32_zeros(rows * cols)
    # XD_TSQR_Q frees the owner whether it applies or refuses
    _ = entry_ref_call(xd, XD_TSQR_Q, [Int(signs.unsafe_ptr()), Int(qm.unsafe_ptr())], [rows, cols, cols, owner],
                       List[Float64]())
    _f32_field(a, String("Q"), qm, [rows, cols])
    _f32_field(a, String("R"), r, [cols, cols])
    _ = len(signs)  # read through its address above


def _qr(a: _IntP, q: _IntP) raises:
    """Op 13 `qr(a, overwrite_a=False, lwork=None, mode='full', pivoting=False, check_finite=True, *, device)`
    (scipy.linalg._decomp_qr.qr, SciPy 1.18; lane w641, T3: was numpy.linalg.qr(a, mode='reduced')): int 0 the mode
    (`_QR_*`; the schema refused any other spelling in SciPy's words), int 1 the Q word, int 2 check_finite, int 3
    pivoting (lane w844: was refused; the field P, the columns' order, comes last). SciPy's
    order: the finite scan, fewer than two dimensions refused, an empty a answered (`_qr_empty`), a stack (..., M, N)
    factored matrix by matrix (`_over_stack`), one matrix by `_qr_matrix`. The fields: Q, R ('full', 'economic'); Q
    as the tuple (h, tau) and R ('raw'); R as the tuple (R,) ('r')."""
    var mode = q[0]
    var shape = linalg_fn_shape(a, 0)
    _profile_dtype_refuse(String("a"), q[LINALG_FN_DTYPE0])
    var count = linalg_fn_count(shape)
    if q[2] != 0:
        _finite_or_refuse(a, 0, count)
    var nd = len(shape)
    if nd < 2:
        raise Error("ValueError: Expected at least a 2-D array")
    var rows = shape[nd - 2]
    var cols = shape[nd - 1]
    var batch = _batch_of(shape, 2)
    if count == 0:
        _qr_empty(a, mode, batch, rows, cols, q[3] != 0)
        return
    if a[LINALG_FN_CALL] != 0:
        _qr_lent(a, mode, batch, rows, cols, q[3] != 0)
        return
    if len(batch) > 0:
        _over_stack(a, q, LINALG_FN_QR, shape)
        return
    _qr_matrix(a, mode, rows, cols, q[3] != 0)


def _qr_matrix(a: _IntP, mode: Int, rows: Int, cols: Int, pivoting: Bool) raises:
    """qr of the one rows x cols matrix at input 0 (rows, cols >= 1): 'economic' of a tall matrix at most TS_MAX_N
    wide by the TSQR (`_qr_tsqr`), 'r' of a tall matrix by the linalg table's QR_R with its rows signed, then R padded
    with M - N zero rows to SciPy's (M, N); every other call, and every pivoted one, by the kit (`_qr_kit`)."""
    if mode != _QR_R or pivoting:
        if mode == _QR_ECONOMIC and not pivoting and _lin_tsqr_on(rows, cols):
            _qr_tsqr(a, rows, cols)
            return
        _qr_kit(a, rows, cols, mode, pivoting)
        return
    if rows < cols:
        # a wide R (M x N, upper trapezoidal) is geqrf's; the TSQR route is tall only
        _qr_kit(a, rows, cols, _QR_R, False)
        return
    var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)
    var r = _f32_zeros(cols * cols)
    # ORDER MATCHES qr_r IN BOTH TABLES: addrs (a, r_out), params (n_rows, n_cols). The Python door calls it in two
    # phases (LIN_OP_LOAD / ON_LOADED / FREE) only to copy `a` with the GIL held; op 31 makes the same copy and runs the
    # same factorization in one call (gemm/host/linalg_dispatch.mojo `linalg_decomp_host_address`): same bits.
    _ = _lin_call(lin, LIN_OP_QR_R, [a[LINALG_FN_IN0], Int(r.unsafe_ptr())], [rows, cols])
    # lane w530-t13: the sign rule (`_qr_kit`): R's diagonal non-negative, on the kit (two elementwise launches and
    # one product by the row signs; once per call)
    var kit = _kit(a)
    try:
        var held = kit.borrow(Int(r.unsafe_ptr()), cols, cols)
        var r_signs = _qr_diag_signs(kit, held, cols)
        var r_column = kit.reshape(r_signs, cols, 1)
        var signed = kit.ew(OP_MUL, held, r_column)
        # lane w641: SciPy's 'r' R is (M, N): the N x N factor then M - N zero rows (one copy of the factor's words,
        # once per call), answered as the tuple (R,)
        var data = List[UInt8](length=max(rows * cols * 4, 8), fill=UInt8(0))
        if cols > 0:
            unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(data.unsafe_ptr())),
                          src=_U8P(unsafe_from_address=kit.addr(signed)), count=cols * cols * 4)
        linalg_fn_field(a, String("R.0"), MEMBER_F32, [rows, cols], data^)
        _qr_nest(a, String("R"), 1)
    finally:
        kit.close()
    _ = len(r)  # read by the kit through its address above


def _identity_words(items: Int, m: Int) -> List[UInt8]:
    """`items` stacked m x m identities as float32 bytes (at least 8): SciPy's Q of an empty matrix. Once per call."""
    var data = List[UInt8](length=max(items * m * m * 4, 8), fill=UInt8(0))
    var words = _F32P(unsafe_from_address=Int(data.unsafe_ptr()))
    for t in range(items):  # small-loop(an empty input's identities: the diagonal words only)
        for i in range(m):
            words[t * m * m + i * m + i] = Float32(1.0)
    return data^


def _qr_empty(a: _IntP, mode: Int, batch: List[Int], rows: Int, cols: Int, pivoting: Bool) raises:
    """SciPy's answer for an a holding no element (scipy/linalg/_decomp_qr.py:186-207): 'full' Q the identity of
    order M per matrix and R of a's shape; 'economic' Q (..., M, K) and R (..., K, N); 'r' (R,) of a's shape; 'raw'
    ((qr (..., M, N), tau zeros (..., K)), R (..., K, N)). Every array but Q's identity holds no element. With pivoting the
    columns' order after them, 0 .. N - 1 for each matrix."""
    _qr_empty_factors(a, mode, batch, rows, cols, pivoting)
    if not pivoting:
        return
    var order = List[Int32](capacity=cols)
    for c in range(cols):  # small-loop(the matrix's columns)
        order.append(Int32(c))
    var data = List[UInt8]()
    for _ in range(_items_of(batch)):  # small-loop(an empty input's matrices)
        linalg_order_bytes(order, cols, data)
    if len(data) == 0:
        data = _f32_words(0)
    var shape = batch.copy()
    shape.append(cols)
    linalg_fn_field(a, String("P"), MEMBER_I32, shape, data^)


def _qr_empty_factors(a: _IntP, mode: Int, batch: List[Int], rows: Int, cols: Int, pivoting: Bool) raises:
    """`_qr_empty`'s factors; 'r' with pivoting is R itself, as `_qr_kit`'s."""
    var items = _items_of(batch)
    var kk = min(rows, cols)
    var full: List[Int] = [rows, cols]
    var a_shape = batch.copy()
    a_shape.extend(full.copy())
    if mode == _QR_R and pivoting:
        linalg_fn_field(a, String("R"), MEMBER_F32, a_shape, _f32_words(0))
        return
    if mode == _QR_R:
        linalg_fn_field(a, String("R.0"), MEMBER_F32, a_shape, _f32_words(0))
        _qr_nest(a, String("R"), 1)
        return
    var kn: List[Int] = [kk, cols]
    var k_shape = batch.copy()
    k_shape.extend(kn.copy())
    if mode == _QR_RAW:
        linalg_fn_field(a, String("Q.0"), MEMBER_F32, a_shape, _f32_words(0))
        var tau_shape = batch.copy()
        tau_shape.append(kk)
        linalg_fn_field(a, String("Q.1"), MEMBER_F32, tau_shape, List[UInt8](length=max(items * kk * 4, 8),
                                                                              fill=UInt8(0)))
        _qr_nest(a, String("Q"), 2)
        linalg_fn_field(a, String("R"), MEMBER_F32, k_shape, _f32_words(0))
        return
    if mode == _QR_FULL:
        var mm: List[Int] = [rows, rows]
        var q_shape = batch.copy()
        q_shape.extend(mm.copy())
        linalg_fn_field(a, String("Q"), MEMBER_F32, q_shape, _identity_words(items, rows))
        linalg_fn_field(a, String("R"), MEMBER_F32, a_shape, _f32_words(0))
        return
    var mk: List[Int] = [rows, kk]
    var q_shape = batch.copy()
    q_shape.extend(mk.copy())
    linalg_fn_field(a, String("Q"), MEMBER_F32, q_shape, _f32_words(0))
    linalg_fn_field(a, String("R"), MEMBER_F32, k_shape, _f32_words(0))


def _over_stack(a: _IntP, q: _IntP, op: Int, shape: List[Int]) raises:
    """A stack (..., M, N) of qr, svd or svdvals (lane w641, T3; SciPy 1.18 factors each matrix of the stack): the
    matrices one by one through the op's ONE body of one matrix, the request pointed at each matrix in turn (input 0's
    address and a two-word shape block of this call's own; both restored after), then the fields each matrix appended
    laid out as one field each over the stack (the stack's extents, then the matrix's field shape; the nesting words
    once). Every matrix of a stack has the same shape, so each appends the same fields in the same order. The loop is
    over the stack's matrices; each factor is parallel inside its tables."""
    var nd = len(shape)
    var rows = shape[nd - 2]
    var cols = shape[nd - 1]
    var batch = _batch_of(shape, 2)
    var items = _items_of(batch)
    var cells = rows * cols
    var block = List[Int64](length=9, fill=Int64(0))
    block[0] = 2
    block[1] = Int64(rows)
    block[2] = Int64(cols)
    var base = a[LINALG_FN_IN0]
    var saved_shape = a[LINALG_FN_SHAPE0]
    var results = _results(a)
    var start = len(results[])
    a[LINALG_FN_SHAPE0] = Int(block.unsafe_ptr())
    try:
        for m in range(items):  # driver-loop: over the stack's matrices (each factor is parallel in its tables)
            a[LINALG_FN_IN0] = base + m * cells * 4
            if op == LINALG_FN_QR:
                _qr_matrix(a, q[0], rows, cols, q[3] != 0)
            elif op == LINALG_FN_SVD:
                _svd_matrix(a, q, rows, cols)
            else:
                _svdvals_into(a, rows, cols, String("values"))
    finally:
        a[LINALG_FN_IN0] = base
        a[LINALG_FN_SHAPE0] = saved_shape
    _ = len(block)  # read through its address by every matrix's call above
    var produced = len(results[]) - start
    var per = produced // items
    var merged = List[ResultArray]()
    for j in range(per):  # small-loop(the fields one matrix appends: at most four)
        var first = results[][start + j].copy()
        if first.name.startswith("@"):
            merged.append(first^)  # the nesting words: the same for every matrix, kept once
            continue
        var core = List[Int]()
        for axis in range(first.rank):  # small-loop(the field's axes)
            core.append(first.extent(axis))
        var nbytes = first.byte_count()
        var data = List[UInt8](unsafe_uninit_length=max(items * nbytes, 8))
        for m in range(items):  # driver-loop: over the stack's matrices (one copy of each matrix's field words)
            if nbytes > 0:
                unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(data.unsafe_ptr()) + m * nbytes),
                              src=_U8P(unsafe_from_address=Int(results[][start + m * per + j].data.unsafe_ptr())),
                              count=nbytes)
        var out_shape = batch.copy()
        out_shape.extend(core.copy())
        var name = first.name.copy()
        merged.append(result_shaped(name^, first.dtype, out_shape, data^))
    while len(results[]) > start:  # driver-loop: over this call's per-matrix fields, dropped once merged
        _ = results[].pop()
    for j in range(len(merged)):  # small-loop(the merged fields)
        results[].append(merged[j].copy())


def _svd_kit(
    mut kit: LinKit, x: Int, rows: Int, cols: Int, full: Bool, hermitian: Bool, mut u: Int, mut s: Int, mut vt: Int
) raises:
    """THE SVD's one sequence on the kit (op 16's routes; lane w530-t13: moved out of `_svd` so linalg.pinv, polar and
    orthogonal_procrustes factor exactly as linalg.svd does): the rows x cols float32 matrix at host address `x`
    (rows, cols >= 1) into kit matrices U, S (1 x K, descending) and Vh. full_matrices=False of a tall matrix at most
    TS_MAX_N wide: the SVD of the TSQR's R, then U = Q U_R; hermitian: through eigh (square only); else the tall
    route (a wide matrix through its transpose). The signs are each route's own: `_svd_flip` makes them one rule."""
    var rtol = Float64(LINALG_FN_SVD_NULL_RTOL)
    if not hermitian and not full and _lin_tsqr_on(rows, cols):
        # `_svd_tsqr`: the SVD of the TSQR's R, then U = Q U_R. R and U are kit stores (the same words the door's
        # Lists held), so the result is a kit matrix like every other route's.
        var r = kit.zeros(cols, cols)
        var owner = entry_ref_call(kit.entry, XD_TSQR_R, [x, x, kit.addr(r)], [rows, cols, 0, 1], List[Float64]())
        var c_store = List[Float32]()
        var done = False
        try:
            var ur = lin_svd_tall_run(kit, r, False, rtol, s, vt)
            # `_lin_out(kit, ur)`: U_R's words on the host (cols x cols), the C the TSQR applies
            var count = kit.r(ur) * kit.c(ur)
            c_store = List[Float32](unsafe_uninit_length=max(count, 1))  # unfilled, as `_lin_out`'s
            if count > 0:
                unsafe_memcpy(dest=_F32P(unsafe_from_address=Int(c_store.unsafe_ptr())), src=kit.ptr(ur),
                              count=count)
            done = True
        finally:
            if not done:
                _tsqr_release(kit.entry, owner)
        u = kit.zeros(rows, cols)
        _ = entry_ref_call(kit.entry, XD_TSQR_Q, [Int(c_store.unsafe_ptr()), kit.addr(u)],
                           [rows, cols, cols, owner], List[Float64]())
        _ = len(c_store)  # read through its address above
        return
    var m = kit.borrow(x, rows, cols)
    _svd_routes(kit, m, rows, cols, full, hermitian, u, s, vt)


def _svd_routes(
    mut kit: LinKit, m: Int, rows: Int, cols: Int, full: Bool, hermitian: Bool, mut u: Int, mut s: Int, mut vt: Int
) raises:
    """`_svd_kit`'s routes past the TSQR's, on kit matrix m."""
    var rtol = Float64(LINALG_FN_SVD_NULL_RTOL)
    if hermitian and rows != cols:
        raise Error("ValueError: mojolearn.linalg.svd: hermitian=True needs a square matrix")
    if hermitian:
        rtol = 0.0
    if hermitian:
        u = lin_svd_hermitian_run(kit, m, rows, s, vt)
    elif rows >= cols:
        u = lin_svd_tall_run(kit, m, full, rtol, s, vt)
    else:
        var vt2 = 0
        var mt = kit.transpose(m)
        var u2 = lin_svd_tall_run(kit, mt, full, rtol, s, vt2)
        u = kit.transpose(vt2)
        vt = kit.transpose(u2)


def _svd_flip(mut kit: LinKit, mut u: Int, mut vt: Int, k: Int) raises:
    """lane w530-t13: THE SVD's SIGN RULE, the same for every route and every column: each column of U is signed so
    that its largest-magnitude entry is positive (the first such entry on a tie; x_decomp/cells.mojo
    `absmax_sign_cell`, scikit-learn's svd_flip), and the first K rows of Vh with it, so U diag(S) Vh is unchanged;
    the rows of a full Vh beyond K pair with no column of U and are signed by their own largest entry. Two sign
    passes and two elementwise products on the kit, once per call (K = min(M, N))."""
    var su = kit.absmax_signs(u, True)  # 1 x cols(U)
    var rows_vt = kit.r(vt)
    var sv = 0
    if rows_vt <= k:
        var paired = kit.take_cols(su, 0, rows_vt) if kit.c(su) > rows_vt else su
        sv = kit.reshape(paired, rows_vt, 1)
    else:
        # a full Vh of a wide matrix (N > M = K, so U is K x K and su has K columns): its first K rows take U's signs,
        # the rest their own. Two column moves and one stack on the kit (on the device where su and the signs live;
        # audit w530-t13a: was a host loop over the downloaded signs, AGENTS.md "The GPU path")
        var own = kit.absmax_signs(vt, False)  # rows(Vh) x 1
        var own_row = kit.reshape(own, 1, rows_vt)  # the same words, as one row
        var head = kit.take_cols(su, 0, k) if kit.c(su) > k else su
        var tail = kit.take_cols(own_row, k, rows_vt)
        var stacked = kit.hstack2(head, tail)  # a named local: no kit call inside another's arguments
        sv = kit.reshape(stacked, rows_vt, 1)
    u = kit.ew(OP_MUL, u, su)
    vt = kit.ew(OP_MUL, vt, sv)


#: svd's request (lane w641, T3: scipy.linalg.svd's signature): ints 0 full_matrices, 1 compute_uv, 2 hermitian
#: (this library's, keyword-only), 3 check_finite, 4 lapack_driver (0: 'gesdd' and 'gesvd', two LAPACK routines for the
#: one decomposition, computed by one method here; not read)
comptime _SVD_Q_CHECK_FINITE = 3


def _svd(a: _IntP, q: _IntP) raises:
    """Op 16 `svd(a, full_matrices=True, compute_uv=True, overwrite_a=False, check_finite=True, lapack_driver='gesdd',
    *, hermitian=False, device)` (scipy.linalg.svd, SciPy 1.18; lane w641, T3: was numpy.linalg.svd(a, full_matrices,
    compute_uv, hermitian) with numpy's SVDResult). SciPy's order: the driver's word (the schema's; 'gesdd' and 'gesvd'
    are one method here), the finite scan, fewer than two dimensions refused, an empty
    a answered as SciPy's (S (..., 0); U and Vh identities of orders M and N with full_matrices, else (..., M, 0) and
    (..., 0, N)), a stack factored matrix by matrix (`_over_stack`), one matrix by `_svd_matrix`. Fields U, S, Vh, or
    S alone when compute_uv is false."""
    var shape = _svd_admit(a, q, _SVD_Q_CHECK_FINITE)
    var nd = len(shape)
    var rows = shape[nd - 2]
    var cols = shape[nd - 1]
    var batch = _batch_of(shape, 2)
    if linalg_fn_count(shape) == 0:
        var items = _items_of(batch)
        # lane w641a: the full / economic extents as named locals (a conditional inside a typed list literal does not
        # compile, the orchestrator's first local compile, 2026-12-21)
        var u_cols = 0
        var v_rows = 0
        if q[0] != 0:
            u_cols = rows
            v_rows = cols
        if q[1] != 0:
            var u_core: List[Int] = [rows, u_cols]
            var u_shape = batch.copy()
            u_shape.extend(u_core.copy())
            linalg_fn_field(a, String("U"), MEMBER_F32, u_shape,
                            _identity_words(items, rows) if q[0] != 0 else _f32_words(0))
        var s_shape = batch.copy()
        s_shape.append(0)
        linalg_fn_field(a, String("S"), MEMBER_F32, s_shape, _f32_words(0))
        if q[1] != 0:
            var v_core: List[Int] = [v_rows, cols]
            var v_shape = batch.copy()
            v_shape.extend(v_core.copy())
            linalg_fn_field(a, String("Vh"), MEMBER_F32, v_shape,
                            _identity_words(items, cols) if q[0] != 0 else _f32_words(0))
        return
    if a[LINALG_FN_CALL] != 0:
        _svd_lent(a, batch, rows, cols, q[1] != 0, q[0] != 0, q[2] != 0, String("S"))
        return
    if len(batch) > 0:
        _over_stack(a, q, LINALG_FN_SVD, shape)
        return
    _svd_matrix(a, q, rows, cols)


def _svd_matrix(a: _IntP, q: _IntP, rows: Int, cols: Int) raises:
    """svd of the one rows x cols matrix at input 0 (rows, cols >= 1): the factors are `_svd_kit`'s, signed by
    `_svd_flip` (the old body of op 16, lane w641's split). Without the vectors a hermitian a is still read as one: by
    its lower triangle, square only (numpy's svd(compute_uv=False, hermitian=True) is |eigvalsh(a)|, descending)."""
    var vectors = q[1] != 0
    if not vectors and q[2] == 0:
        _svdvals_into(a, rows, cols, String("S"))
        return
    var kit = _kit(a)
    try:
        var u = 0
        var s = 0
        var vt = 0
        _svd_kit(kit, a[LINALG_FN_IN0], rows, cols, q[0] != 0, q[2] != 0, u, s, vt)
        if vectors:
            _svd_flip(kit, u, vt, kit.n(s))
            _kit_field(a, kit, u, String("U"), [kit.r(u), kit.c(u)])
        _kit_field(a, kit, s, String("S"), [kit.n(s)])
        if vectors:
            _kit_field(a, kit, vt, String("Vh"), [kit.r(vt), kit.c(vt)])
    finally:
        kit.close()


# ---- the matrix exponentials (bindings/pkpd_native_door.mojo `_pk_expm`, `_pk_expm_multiply`)


def _pkpd(a: _IntP) raises -> PkpdDriver:
    """`_connection`: the column's pkpd table and its compiled-mode check."""
    if not a[LINALG_FN_PKPD]:
        _layout()
    var driver = PkpdDriver(MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[LINALG_FN_PKPD])[0])
    var mode = driver.mode()
    if mode != 0 and mode != 1:
        raise Error("pkpd native provider: unsupported compiled numeric mode")
    return driver^


def _square_stack(shape: List[Int], where: String, mut batch: Int, mut n: Int) raises:
    """A square matrix (n, n) or a stack (b, n, n), in the door's words."""
    var nd = len(shape)
    batch = 1
    n = 0
    if nd == 2 and shape[0] == shape[1]:
        n = shape[0]
    elif nd == 3 and shape[1] == shape[2]:
        batch = shape[0]
        n = shape[1]
    else:
        raise Error("ValueError: " + where + ": A must be a square matrix (n, n) or a stack of them (b, n, n)")


def _expm(a: _IntP, q: _IntP) raises:
    """Op 17 `expm(A, *, numeric_mode, device)` (`_pk_expm`, :109-151): A (cast once to float32 by the call); the
    field `expm` (A's shape)."""
    # lane w641 (T3): scipy.linalg.expm's admission (SciPy 1.18, scipy/linalg/_matfuncs.py `expm`): one element of
    # fewer than two dimensions is the 1 x 1 matrix [[exp(a)]]; fewer than two dimensions otherwise, or last two not
    # square, LinAlgError in SciPy's words; an empty a answers an empty array of its shape; a stack of any rank. Any
    # order (the body's workspace and pivots are the launch's: pkpd/units.mojo `pk_expm_unit`); was refused above
    # PK_MMAX (17 x 17), an empty a refused, a stack of rank above 3 refused.
    var shape = linalg_fn_shape(a, 0)
    var count = linalg_fn_count(shape)
    var nd = len(shape)
    if count == 1 and nd < 2:
        shape = [1, 1]
        nd = 2
    if nd < 2:
        raise Error("LinAlgError: The input array must be at least two-dimensional")
    if shape[nd - 1] != shape[nd - 2]:
        raise Error("LinAlgError: Last 2 dimensions of the array must be square")
    var pairs = _dtype_at(q, 0) == MEMBER_C64
    if count == 0:
        linalg_fn_field(a, String("expm"), MEMBER_C64 if pairs else MEMBER_F32, shape, _f32_words(0))
        return
    if a[LINALG_FN_CALL] != 0:
        _expm_lent(a, shape, count, shape[nd - 1], pairs)
        return
    if pairs:
        var order = shape[nd - 1]
        var both = _f32_zeros(2 * count)
        linalg_fn_expm_pairs_into(a, a[LINALG_FN_IN0], both, count // (order * order), order)
        linalg_fn_field(a, String("expm"), MEMBER_C64, shape, _copy_bytes(Int(both.unsafe_ptr()), count * 8))
        _ = len(both)  # read through its address above
        return
    var n = shape[nd - 1]
    var batch = count // (n * n)
    var dst = _f32_zeros(count)
    linalg_fn_expm_into(a, a[LINALG_FN_IN0], dst, batch, n)
    _f32_field(a, String("expm"), dst, shape)


def linalg_fn_expm_pairs_into(a: _IntP, src: Int, mut dst: List[Float32], batch: Int, n: Int, turn: Int = 0) raises:
    """exp(w A) of the `batch` complex64 n x n matrices at `src` into dst (pairs), w = 1, i, -1, -i for turn 0 .. 3. With w A =
    X + i Y, exp([[X, -Y], [Y, X]]) is that real form of exp(X + i Y), so each matrix is the real one of order 2 n on
    `linalg_fn_expm_into`'s routes and its first block column the answer. The forms are made, and the answers read, by the
    kit's moves on the call's column: a fixed number of them for the stack. On a GPU column the forms and their exponentials
    stay on the device (lane w910a: they went down and up again): A up once, the answer down once."""
    # (the kit's row moves take their indices as exact float32 numbers)
    var most = (F32_INDEX_MAX - 1) // (2 * n)
    for first in range(0, batch, most):  # driver-loop: over the parts of a stack of more than 2^24 rows (one, else)
        var items = min(most, batch - first)
        var cells = items * n * n
        var kit = _kit(a)
        try:
            var source = kit.borrow(src + first * n * n * 8, cells, 2)
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                var side = 2 * n
                var whole = _f32_zeros(items * side * side)
                var form = _expm_form(kit, source, items, n, turn)
                linalg_fn_expm_into(a, kit.addr(form), whole, items, side)
                var made = kit.borrow(Int(whole.unsafe_ptr()), 2 * items * n, side)
                var answer = _expm_column(kit, made, items, n)
                unsafe_memcpy(dest=dst.unsafe_ptr() + 2 * first * n * n, src=kit.ptr(answer), count=2 * cells)
                _ = len(whole)  # lent to the kit above
            else:
                var rooms = LentAnswers(True)
                var answer = _expm_pairs_there(a, rooms, kit, source, items, n, turn)
                unsafe_memcpy(dest=dst.unsafe_ptr() + 2 * first * n * n, src=kit.ptr(answer), count=2 * cells)
                _ = rooms^  # the forms' words: the kit's download above has waited
        finally:
            kit.close()


def _expm_form(mut kit: LinKit, source: Int, items: Int, n: Int, turn: Int) raises -> Int:
    """The stack of real forms of i^turn A, one under another: `source` the (re, im) pairs of the matrices, items n n x 2."""
    # the rows of the real parts, then those of the imaginary parts
    var turned = kit.transpose(source)
    var parts = kit.reshape(turned, 2 * items * n, n)
    var left = _expm_half(kit, parts, items, n, turn)
    var right = _expm_half(kit, parts, items, n, (turn + 1) % 4)  # (-Y above X: the first half of i w A)
    return kit.hstack2(left, right)


def _expm_column(mut kit: LinKit, made: Int, items: Int, n: Int) raises -> Int:
    """The (re, im) pairs (2 x items n n turned: items n n x 2) of the first block column of the forms' exponentials `made`."""
    var side = 2 * n
    var lines = items * n
    var place = kit.zeros(1, 2 * lines)
    var p = kit.ptr(place)
    for t in range(2 * lines):  # small-loop(a row's index)
        var row = t % lines
        p[t] = Float32((row // n) * side + (n if t >= lines else 0) + row % n)
    var ordered = kit.take_rows(made, place)
    var column = kit.take_cols(ordered, 0, n)
    return kit.transpose(kit.reshape(column, 2, lines * n))


def _expm_pairs_there(a: _IntP, mut rooms: LentAnswers, mut kit: LinKit, source: Int, items: Int, n: Int,
                      turn: Int) raises -> Int:
    """`linalg_fn_expm_pairs_into`'s run with every step on the device, a GPU column's: the answer's pairs as a kit matrix.
    `rooms` holds the forms and their exponentials past the call."""
    var side = 2 * n
    var form = _expm_form(kit, source, items, n, turn)
    var form_at = rooms.room(items * side * side)
    var whole_at = rooms.room(items * side * side)
    kit.land(form, form_at)
    linalg_fn_expm_there(a, form_at, whole_at, items, side)
    var made = kit.lend(whole_at, 2 * items * n, side)
    return _expm_column(kit, made, items, n)


def _expm_refusal(which: Int, code: Int) -> String:
    """expm's refusal of matrix `which` of a stack (its status PK_EXPM_*)."""
    return "ValueError: expm: matrix " + String(which) + " has " + (
        String("a singular Pade denominator") if code == PK_EXPM_SINGULAR else String("a non-finite entry"))


def linalg_fn_expm_there(a: _IntP, src: Int, dst: Int, batch: Int, n: Int) raises:
    """`linalg_fn_expm_into` with both stacks in device memory on the session's queue (lane w910a): the same two routes, the
    same order bound, the same words. A GPU column's; waits."""
    if n >= EXPM_WIDE_MIN_ORDER:
        var nn = n * n
        for i in range(batch):  # driver-loop: over the stack's large matrices, each spread over the column
            var code = PK_EXPM_NONFINITE
            if lent_finite(src + i * nn * 4, nn):
                var kit = _kit(a)
                try:
                    var x = 0
                    var matrix = kit.lend(src + i * nn * 4, n, n)
                    code = lin_expm_wide_on(kit, matrix, x)
                    if code == PK_EXPM_OK:
                        kit.land(x, dst + i * nn * 4)
                finally:
                    kit.close()
                if code == PK_EXPM_OK and not lent_finite(dst + i * nn * 4, nn):
                    code = PK_EXPM_NONFINITE
            if code != PK_EXPM_OK:
                raise Error(_expm_refusal(i, code))
        return
    var status = List[Int32](length=batch, fill=Int32(0))
    var failed = _pkpd(a).expm(src, dst, Int(status.unsafe_ptr()), batch, n, 3)
    if failed >= 0:
        raise Error(_expm_refusal(failed, Int(status[failed])))


def _expm_lent(a: _IntP, shape: List[Int], count: Int, n: Int, pairs: Bool) raises:
    """`_expm` of matrices read where they lie, the field `expm` in device memory (lane w910a)."""
    var batch = count // (n * n)
    if not pairs:
        var dst = _lent_call(a)[].make(_results(a)[], String("expm"), shape)
        linalg_fn_expm_there(a, a[LINALG_FN_IN0], dst, batch, n)
        return
    var dst = _lent_call(a)[].made.make(String("expm"), MEMBER_C64, shape, 8 * count, len(_results(a)[]))
    var most = (F32_INDEX_MAX - 1) // (2 * n)
    for first in range(0, batch, most):  # driver-loop: over the parts of a stack of more than 2^24 rows (one, else)
        var items = min(most, batch - first)
        var at = first * n * n * 8
        var kit = _kit(a)
        try:
            var source = kit.lend(a[LINALG_FN_IN0] + at, items * n * n, 2)
            var answer = _expm_pairs_there(a, _lent_call(a)[].made, kit, source, items, n, 0)
            kit.land(answer, dst + at)
        finally:
            kit.close()


def _expm_half(mut kit: LinKit, parts: Int, items: Int, n: Int, turn: Int) raises -> Int:
    """The first block column of the real forms of i^turn A for the stack: per matrix the n rows of the real part, then those
    of the imaginary part. parts: A's rows, the real parts' and then the imaginary parts'."""
    var side = 2 * n
    var rows = items * side
    var place = kit.zeros(1, rows)
    var signs = kit.zeros(rows, 1)
    var p = kit.ptr(place)
    var s = kit.ptr(signs)
    for t in range(rows):  # small-loop(a row's index and sign)
        var item = t // side
        var r = t - item * side
        var low = r >= n
        # i (X + i Y) = -Y + i X, -(X + i Y), -i (X + i Y) = Y - i X
        var from_low = low != (turn % 2 == 1)
        p[t] = Float32((items * n if from_low else 0) + item * n + (r - n if low else r))
        s[t] = Float32(-1.0) if turn == 2 or (turn == 1 and not low) or (turn == 3 and low) else Float32(1.0)
    return kit.ew(OP_MUL, kit.take_rows(parts, place), signs)


def linalg_fn_expm_into(a: _IntP, src: Int, mut dst: List[Float32], batch: Int, n: Int) raises:
    """THE MATRIX EXPONENTIAL of the `batch` n x n float32 matrices at host address `src` (batch, n >= 1) into `dst`: the
    routes of `_expm`, which linalg.cosm, expm_frechet and the other functions of the exponential take too (lane w746:
    decomposition/matfun_run.mojo; the statements moved here from `_expm`, unchanged)."""
    if n >= EXPM_WIDE_MIN_ORDER:
        # lane w649 (item 1): a matrix of order >= EXPM_WIDE_MIN_ORDER takes the wide route (gemm/linalg_expm_wide.mojo:
        # its products, norms and solve on the parallel kit, all host cores or the device), chosen by the order alone
        # so one matrix answers the same words on every column and in any stack; the per-matrix unit below ran such a
        # matrix in ONE thread. Smaller matrices keep one unit per matrix across the column. Bits change for these
        # orders on every column together. One order compare per call; nothing added on the per-matrix route
        var nn = n * n
        for i in range(batch):  # driver-loop: over the stack's large matrices, each spread over the column
            var at = src + i * nn * 4
            var code = PK_EXPM_NONFINITE
            if host_all_finite_f32(_F32P(unsafe_from_address=at), nn):
                var kit = _kit(a)
                try:
                    code = lin_expm_wide(kit, at, _F32P(unsafe_from_address=Int(dst.unsafe_ptr()) + i * nn * 4), n)
                finally:
                    kit.close()
            if code != PK_EXPM_OK:
                raise Error(_expm_refusal(i, code))
        return
    var status = List[Int32](length=batch, fill=Int32(0))
    var driver = _pkpd(a)
    var failed = driver.expm(src, Int(dst.unsafe_ptr()), Int(status.unsafe_ptr()), batch, n)
    if failed >= 0:
        raise Error(_expm_refusal(failed, Int(status[failed])))


#: lane w786 (2026-12-23): the request's word 13 is the exponential action's entry (decomposition/sparse_direct_fn_entry.mojo
#: `sparse_expm_action_v1` of the column, the route row's companion), read before this entry's own copy of the words
#: takes the slot (LINALG_FN_RESULTS). 0 where a route names none
comptime LINALG_FN_ACTION = LINALG_FN_RESULTS
#: the sparse layout bit of an input's dtype word (core/sparse_admit.mojo SPARSE_LAYOUT_BIT)
comptime _SPARSE_BIT = 1024


def _expm_action(a: _IntP, q: _IntP, action: Int, u: Int, times: List[Float32], batch: Int, n: Int, k: Int,
                 mut dst: List[Float32]) raises:
    """`_expm_multiply` for a sparse A, an order past PK_NMAX or a matrix B: the truncated Taylor series over A's stored
    entries. u: 0 for none. dst: batch x times x n x k words."""
    if not action:
        _layout()
    var entry = EntryRef(MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=action)[0], 0)
    var m = len(times)
    var when = List[Float64]()
    for i in range(m):  # small-loop(times: the caller's time points)
        when.append(Float64(times[i]))
    var dtype = MEMBER_F32 if (q[LINALG_FN_DTYPE0] & _SPARSE_BIT) == 0 else q[LINALG_FN_DTYPE0]
    for i in range(batch):  # driver-loop: over the stack's matrices, each spread over the column
        var words = i * n * k * 4
        var addresses: List[Int] = [
            a[LINALG_FN_IN0] + i * n * n * 4, a[LINALG_FN_IN0 + 1] + words, u + words if u != 0 else 0,
            Int(when.unsafe_ptr()), Int(dst.unsafe_ptr()) + m * words,
        ]
        var ints: List[Int] = [dtype, n, k, m]
        _ = entry_ref_call(entry, 0, addresses, ints, List[Float64]())
    _ = len(when)  # read through its address above


def _expm_multiply(a: _IntP, q: _IntP, f: _F64P, action: Int) raises:
    """Op 18 `expm_multiply(A, B, start, stop, num, endpoint, traceA, *, t, u, numeric_mode, device)`
    (`_pk_expm_multiply`, :155-260): inputs A, B, u (optional); int 0 num (INT64_MIN: None); floats 0 start, 1 stop,
    2 t (a number), 3 t's form (0 None, 1 a number, 2 a list lent at address 14 with its count in ints 15), 4 start
    given, 5 stop given, 6 endpoint given, 7 endpoint's value (its truth). traceA is accepted and not read (Python
    does not read it). The field `values`: (n,), (m, n), with a leading b for a stack; (n, k), (m, n, k) for an n x k B
    of one matrix. A sparse A, an order past PK_NMAX and a matrix B take `_expm_action` (lane w786: a larger order was
    refused, and so were they); the others one launch over the stack, as before."""
    var where = String("expm_multiply")
    var shape = linalg_fn_shape(a, 0)
    linalg_fn_admit_rank(String("A"), shape, -1)
    var batch = 1
    var n = 0
    _square_stack(shape, where, batch, n)
    var nd = len(shape)
    var sb = linalg_fn_shape(a, 1)
    linalg_fn_admit_rank(String("B"), sb, -1)
    if (nd == 2 and not ((len(sb) == 1 or len(sb) == 2) and sb[0] == n)) or (
        nd == 3 and not (len(sb) == 2 and sb[0] == batch and sb[1] == n)
    ):
        raise Error("ValueError: expm_multiply: B must have shape (n,) or (n, k) for one matrix, or (b, n) for a stack")
    var matrix_b = nd == 2 and len(sb) == 2
    var wide = matrix_b or n > PK_NMAX or (q[LINALG_FN_DTYPE0] & _SPARSE_BIT) != 0
    # lane w928: the one launch reads lent arrays where they lie and leaves `values` there. The series walks A's stored
    # entries and widens every word on the host: what was lent comes home for it, counted, once
    var there = _inputs_there(a, 0, 3)
    var sparse_home = HomeSparse()
    var homes = List[List[Float32]]()
    if (q[LINALG_FN_DTYPE0] & _SPARSE_BIT) != 0:
        a[LINALG_FN_IN0] = sparse_home.address_of(a[LINALG_FN_IN0])
        there = there & ~1
    if wide and there != 0:
        for which in range(3):  # small-loop(the three arrays)
            if ((there >> which) & 1) != 0:
                homes.append(lent_home(a[LINALG_FN_IN0 + which], linalg_fn_count(linalg_fn_shape(a, which))))
                a[LINALG_FN_IN0 + which] = Int(homes[len(homes) - 1].unsafe_ptr())
        there = 0
    var u = 0
    var zeros_u = List[Float32]()
    if linalg_fn_given(a, 2):
        var su = linalg_fn_shape(a, 2)
        linalg_fn_admit_rank(String("u"), su, -1)
        if len(su) != len(sb) or su[0] != sb[0] or su[len(su) - 1] != sb[len(sb) - 1]:
            raise Error("ValueError: expm_multiply: u must have the shape of B")
        u = a[LINALG_FN_IN0 + 2]
    elif not wide:
        zeros_u = _f32_zeros(linalg_fn_count(sb))
        u = Int(zeros_u.unsafe_ptr())
    # the times: SciPy's (start, stop, num, endpoint), or t (a number or a 1-D array), default t = 1
    var start_given = f[4] != 0.0
    var stop_given = f[5] != 0.0
    var num_given = q[LINALG_FN_NUM_GIVEN] != 0  # the num's none_flag_word (lane W2-CORE: was q[0] != -2**63)
    var endpoint_given = f[6] != 0.0
    var t_form = Int(f[3])
    var times = List[Float32]()
    var scalar_t = False
    if start_given or stop_given or num_given or endpoint_given:
        if t_form != 0:
            raise Error("ValueError: expm_multiply: pass either t or start, stop and num, not both")
        if not start_given or not stop_given or not num_given:
            raise Error("ValueError: expm_multiply: start, stop and num are all required for a time grid")
        var m = q[0]
        var ep = True if not endpoint_given else f[7] != 0.0
        if m < 1:
            raise Error("ValueError: expm_multiply: num must be at least 1")
        times = pk_time_grid(f[0], f[1], m, ep)
    elif t_form == 0:
        times.append(Float32(1.0))
        scalar_t = True
    elif t_form == 1:
        times.append(Float32(f[2]))
        scalar_t = True
    else:
        var count = q[LINALG_FN_COUNT]
        if count <= 0:
            # `_f32(args[7], "t")`: admit_typed's empty refusal
            linalg_fn_empty_refuse(String("t"), [0])
        if not a[LINALG_FN_LENT]:
            _layout()
        var src = _F64P(unsafe_from_address=a[LINALG_FN_LENT])
        for k in range(count):  # small-loop(times: the caller's time points)
            times.append(Float32(src[k]))
    var m = len(times)
    for k in range(m):  # small-loop(times: the time points, refused when not finite)
        var tk = times[k]
        if not (tk == tk) or tk - tk != Float32(0):
            raise Error("ValueError: expm_multiply: every time must be finite")
    var out_shape = List[Int]()
    if nd == 3:
        out_shape.append(batch)
    if not scalar_t:
        out_shape.append(m)
    out_shape.append(n)
    if matrix_b:
        out_shape.append(sb[1])
    var dst = _f32_zeros(linalg_fn_count(out_shape) if there == 0 else 0)
    if wide:
        if len(dst) > 0 and linalg_fn_count(out_shape) > 0:
            _expm_action(a, q, action, u, times, batch, n, sb[1] if matrix_b else 1, dst)
        _ = len(homes)  # read through their addresses above, as the sparse matrix's copy is
        _ = len(sparse_home.words)
        _f32_field(a, String("values"), dst, out_shape)
        return
    var status = List[Int32](length=max(batch * m, 1), fill=Int32(0))
    var driver = _pkpd(a)
    var values = Int(dst.unsafe_ptr())
    if there != 0:
        values = _lent_call(a)[].make(_results(a)[], String("values"), out_shape)
        there |= 8
    var failed = driver.expm_affine(a[LINALG_FN_IN0], a[LINALG_FN_IN0 + 1], u, Int(times.unsafe_ptr()), values,
                                    Int(status.unsafe_ptr()), batch, n, m, there)
    _ = len(dst)  # written through its address above
    _ = len(zeros_u)  # read through its address above
    _ = len(times)
    # lane fnfix2: `status` is written by the entry and read by its first-failure scan; it was named last in the argument
    # list, so Mojo freed it BEFORE the call (its last named use) and the pkpd entry wrote b * m Int32 words into freed
    # heap and read them back: the "matrix 0 at time index 0 has a non-finite entry" refusal of a clean matrix, the
    # signal 11 of function smoke cases 118 / 569, and the allocator crash of every later call in one process
    _ = len(status)
    if failed >= 0:
        raise Error("ValueError: expm_multiply: matrix " + String(failed // m) + " at time index " + String(failed % m)
            + " has a non-finite entry")
    if there == 0:
        _f32_field(a, String("values"), dst, out_shape)
    _ = len(homes)  # (empty on this path: the arrays came home for the wide series alone; named past `a`'s last read)


# ---- SciPy's triangular solve and Cholesky functions (lane w530-t6, 2026-12-20; ops 32-35)
#
# `linalg.solve_triangular`, `linalg.cholesky`, `linalg.cho_factor` and `linalg.cho_solve` with scipy.linalg's names,
# signatures and answers, on the Cholesky estimator's ONE body: the column's linalg table's LIN_OP_CHOL_FACTOR /
# LIN_OP_CHOL_SOLVE (the CPU column: cholesky/host/chol_oracle.mojo, the estimator's host route; a GPU column:
# cholesky/estimator.mojo `cholesky_factor_run` / `cholesky_solve_run`, the estimator's device route) and LIN_OP_TRSM
# (the same substitution, cholesky/trsm_cell.mojo's cell, host driver or the estimator solve's kernels). What this
# file adds is SciPy's layout around them, done at admission and pack, once per call (or per matrix of a stack): the
# one triangle SciPy reads made into the symmetric matrix the factor reads, an upper factor as the transpose of the
# lower one, a stack of matrices one factor each, and SciPy's refusals in its words. Every copy here is a parallel
# data move over the caller's host words (`_lin_move`); nothing is computed on the host for a GPU column.
#
# Differences from SciPy, each stated in the function's doc: float32 results (float64 input is cast once);
# check_finite=False skips every finite scan, as SciPy's does (a NaN reaching the factor's pivot is its LinAlgError, as
# LAPACK potrf's; a NaN in an answer is published as the one NaN word); overwrite_a / overwrite_b are accepted and
# never write the caller's array; cho_factor's unused triangle is zero (SciPy's with overwrite_a=False).

#: the factor's ridge word, the bits of the float64 0.0: none (SciPy adds none)
comptime _NO_RIDGE = 0
comptime _MOVE_COPY = 0
comptime _MOVE_TRANSPOSE = 1
comptime _MOVE_SYM_LOWER = 2
comptime _MOVE_SYM_UPPER = 3


def _lin_move[how: Int](src: _F32P, dst: _F32P, n: Int):
    """dst (n x n) from src (n x n): a copy, the transpose, or the symmetric matrix of src's lower (upper) triangle
    (cell (i, j) = src[max(i, j), min(i, j)], resp. src[min, max]). Data movement only, the form chosen at compile
    time, rows split across the host's cores (each output row is its own task's)."""
    var tasks = host_predict_task_count_work(n, n * n)
    var chunk = host_predict_chunk(n, tasks)

    def _rows(t: Int) {imm src, imm dst, imm n, imm chunk}:
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        for i in range(lo, hi):  # parallel: this task's output rows
            for j in range(n):
                var at = i * n + j
                comptime if how == _MOVE_TRANSPOSE:
                    at = j * n + i
                elif how == _MOVE_SYM_LOWER:
                    at = max(i, j) * n + min(i, j)
                elif how == _MOVE_SYM_UPPER:
                    at = min(i, j) * n + max(i, j)
                dst.unsafe_store(i * n + j, src.unsafe_load(at))

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)


def _f32_at(a: _IntP, which: Int) -> _F32P:
    return _F32P(unsafe_from_address=a[LINALG_FN_IN0 + which])


def _finite_words(a: _IntP, which: Int, count: Int) raises -> Bool:
    """Whether input `which`'s count >= 1 float32 words are finite: one parallel scan, on the device of an array lent
    there."""
    if a[LINALG_FN_CALL] != 0:
        return _lent_call(a)[].finite(which, a[LINALG_FN_IN0 + which], count)
    return host_all_finite_f32(_f32_at(a, which), count)


def _finite_or_refuse(a: _IntP, which: Int, count: Int) raises:
    """SciPy's check_finite (`_asarray_validated` / `asarray_chkfinite`): numpy's words (`_finite_words`)."""
    if count > 0 and not _finite_words(a, which, count):
        raise Error("ValueError: array must not contain infs or NaNs")


def _f32_words(count: Int) -> List[UInt8]:
    return List[UInt8](unsafe_uninit_length=max(count * 4, 8))


def _broadcast_batch(first: List[Int], second: List[Int]) raises -> List[Int]:
    """numpy's broadcast of two batch shapes (`np.broadcast_shapes`, in its refusal words): the shapes right-aligned,
    an extent of 1 or a missing axis taking the other's. Once per call (scipy's `_apply_over_batch`)."""
    var r_out = max(len(first), len(second))
    var out = List[Int](length=r_out, fill=1)
    for k in range(r_out):  # small-loop(the batch axes)
        var fe = first[len(first) - 1 - k] if k < len(first) else 1
        var se = second[len(second) - 1 - k] if k < len(second) else 1
        if fe != se and fe != 1 and se != 1:
            raise Error("ValueError: shape mismatch: objects cannot be broadcast to a single shape.  Mismatch is "
                        + "between arg 0 with shape " + shape_text(first) + " and arg 1 with shape "
                        + shape_text(second) + ".")
        out[r_out - 1 - k] = se if fe == 1 else fe
    return out^


def _batch_of(shape: List[Int], core: Int) -> List[Int]:
    """The leading extents of `shape` before its `core` trailing ones (none when the rank is at most `core`)."""
    var out = List[Int]()
    for axis in range(len(shape) - core):  # small-loop(the batch axes)
        out.append(shape[axis])
    return out^


def _batch_items(fname: String, batched: Bool, out_batch: List[Int]) raises -> Int:
    """The number of stack items; scipy's `_apply_over_batch` refusal of a zero-size batch, in its words."""
    var items = 1
    for k in range(len(out_batch)):  # small-loop(the batch axes)
        items *= out_batch[k]
    if batched and items == 0:
        raise Error("ValueError: `" + fname + "` does not support zero-size batches.")
    return items


def _solve_triangular(a: _IntP, q: _IntP) raises:
    """Op 32 `solve_triangular(a, b, trans=0, lower=False, unit_diagonal=False, overwrite_b=False,
    check_finite=True, *, device)` (scipy.linalg._basic.solve_triangular under `_apply_over_batch(('a', 2),
    ('b', '1|2'))`): ints 0 trans (0, 1, 2: the schema took 'N' / 'T' / 'C' as their codes), 1 lower, 2
    unit_diagonal, 3 check_finite; the field `x` (the broadcast stack's extents, then b's core shape). a is (..., M,
    M); b is (..., M) when it has one extent, else (..., M, N); their leading extents broadcast as numpy's do, each
    item solved by the column's LIN_OP_TRSM (audit w530-t6a: the stacks SciPy takes). SciPy's order: a stack's
    broadcast and its zero-size refusal, then both arrays' finiteness, a square, b's rows, LAPACK trtrs' exact-zero
    diagonal of each item (not with unit_diagonal), then the solve. trans 2 is trans 1 for a real matrix."""
    var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)
    var ashape = linalg_fn_shape(a, 0)
    var bshape = linalg_fn_shape(a, 1)
    var trans = q[0] != 0
    var lower = q[1] != 0
    var unit = q[2] != 0
    var a_batch = _batch_of(ashape, 2)
    var b_batch = _batch_of(bshape, 2 if len(bshape) >= 2 else 1)
    var batched = len(a_batch) > 0 or len(b_batch) > 0
    var out_batch = _broadcast_batch(a_batch, b_batch)
    var items = _batch_items(String("solve_triangular"), batched, out_batch)
    if q[3] != 0:
        _finite_or_refuse(a, 0, linalg_fn_count(ashape))
        _finite_or_refuse(a, 1, linalg_fn_count(bshape))
    var ra = len(ashape)
    if ra < 2 or ashape[ra - 1] != ashape[ra - 2]:
        raise Error("ValueError: expected square matrix")
    var n = ashape[ra - 1]
    var core = List[Int]()
    for axis in range(len(b_batch), len(bshape)):  # small-loop(b's core axes: one or two)
        core.append(bshape[axis])
    if len(core) == 0 or core[0] != n:
        # SciPy's words name the item's shapes: the whole arrays unbatched, (M, M) and b's core in a stack
        if batched:
            var square: List[Int] = [n, n]
            raise Error("ValueError: shapes of a " + shape_text(square) + " and b " + shape_text(core)
                        + " are incompatible")
        raise Error("ValueError: shapes of a " + shape_text(ashape) + " and b " + shape_text(bshape)
                    + " are incompatible")
    var nrhs = core[1] if len(core) == 2 else 1
    var per = n * nrhs
    var cells = n * n
    if a[LINALG_FN_CALL] != 0:
        _solve_triangular_lent(a, n, nrhs, lower, trans, unit, items, out_batch, a_batch, b_batch, core)
        return
    var x = _f32_words(items * per)
    if per > 0:
        var a_at = _f32_at(a, 0)
        var b_at = _f32_at(a, 1)
        var x_at = _F32P(unsafe_from_address=Int(x.unsafe_ptr()))
        var params: List[Int] = [n, nrhs, 1 if lower else 0, 1 if trans else 0, 1 if unit else 0]
        for m in range(items):  # driver-loop: over the broadcast stack's items (each solve is parallel in its table)
            var t_at = a_at + _bcast_index(m, out_batch, a_batch) * cells
            if not unit:
                for i in range(n):  # small-loop(the diagonal: n words, trtrs' singularity refusal, once per item)
                    if t_at.unsafe_load(i * n + i) == Float32(0.0):
                        raise Error("LinAlgError: singular matrix: resolution failed at diagonal " + String(i))
            var addresses: List[Int] = [Int(t_at), Int(b_at + _bcast_index(m, out_batch, b_batch) * per),
                                        Int(x_at + m * per)]
            _ = _lin_call(lin, LIN_OP_TRSM, addresses, params)
    var out_shape = out_batch.copy()
    for k in range(len(core)):  # small-loop(b's core axes)
        out_shape.append(core[k])
    linalg_fn_field(a, String("x"), MEMBER_F32, out_shape, x^)


def _chol_stack(shape: List[Int], mut batch: Int, mut n: Int) raises -> List[Int]:
    """SciPy's `_cholesky` shape rule: `np.atleast_2d(a)`, then the last two extents square (a stack of matrices:
    the leading extents); returns the answer's shape."""
    var s = List[Int]()
    if len(shape) == 0:
        s = [1, 1]
    elif len(shape) == 1:
        s = [1, shape[0]]
    else:
        s = shape.copy()
    var r = len(s)
    if s[r - 1] != s[r - 2]:
        raise Error("ValueError: Expected a square matrix or batch thereof, got a1.shape=" + shape_text(s))
    n = s[r - 1]
    batch = 1
    for axis in range(r - 2):  # small-loop(the stack's axes: at most 6)
        batch *= s[axis]
    return s^


@always_inline
def _chol_factor(lin: EntryRef, sym_at: Int, factor_at: Int, mut scalars: List[Float64], n: Int) raises -> Int:
    """The table's Cholesky factor of the whole symmetric n x n matrix at `sym_at`, no ridge, into `factor_at` (its lower
    triangle, zeros above): 0, or the order of the leading minor that is not positive definite. `scalars`: the call's
    four words, the caller's for all its matrices."""
    # check_finite 0 to the factor (audit w530-t6a): SciPy's scan, when asked for, ran before over the whole of a, so the
    # factor's own scan of the symmetric copy would be the same probe twice; when not asked for, none
    var addresses: List[Int] = [sym_at, factor_at, Int(scalars.unsafe_ptr())]
    var params: List[Int] = [n, _NO_RIDGE, 0]
    return _lin_call(lin, LIN_OP_CHOL_FACTOR, addresses, params)


def _cholesky_into(a: _IntP, q: _IntP, with_lower: Bool) raises:
    """Ops 33 `cholesky` and 34 `cho_factor` `(a, lower=False, overwrite_a=False, check_finite=True, *, device)`
    (scipy.linalg._decomp_cholesky): ints 0 lower, 1 check_finite; the field `c` (a's shape after atleast_2d): L
    (lower) or U = L^T, the other triangle zero; cho_factor also `lower` (an int64 scalar, SciPy's flag). Each
    matrix of a stack: the triangle SciPy reads made symmetric (`_lin_move`), the estimator's factor with no ridge
    (jitter 0: SciPy adds none), a failed factor refused in SciPy's words, the factor (or its transpose) packed."""
    var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)
    var lower = q[0] != 0
    var shape = linalg_fn_shape(a, 0)
    if q[1] != 0:
        _finite_or_refuse(a, 0, linalg_fn_count(shape))
    var batch = 1
    var n = 0
    var out_shape = _chol_stack(shape, batch, n)
    var cells = n * n
    if a[LINALG_FN_CALL] != 0:
        _cholesky_lent(a, lower, batch, n, out_shape)
        if with_lower:
            linalg_fn_int(a, String("lower"), 1 if lower else 0)
        return
    var c = _f32_words(batch * cells)
    if cells > 0 and batch > 0:
        var sym = List[Float32](unsafe_uninit_length=cells)
        var factor = List[Float32](unsafe_uninit_length=cells)
        var scalars = List[Float64](length=4, fill=Float64(0.0))
        var src = _f32_at(a, 0)
        var dst = _F32P(unsafe_from_address=Int(c.unsafe_ptr()))
        var sym_at = _F32P(unsafe_from_address=Int(sym.unsafe_ptr()))
        var factor_at = _F32P(unsafe_from_address=Int(factor.unsafe_ptr()))
        for m in range(batch):  # driver-loop: over the stack's matrices (each factor is parallel inside its table)
            if lower:
                _lin_move[_MOVE_SYM_LOWER](src + m * cells, sym_at, n)
            else:
                _lin_move[_MOVE_SYM_UPPER](src + m * cells, sym_at, n)
            var info = _chol_factor(lin, Int(sym_at), Int(factor_at), scalars, n)
            if info != 0:
                raise Error("LinAlgError: " + String(info) + "-th leading minor of the array is not positive definite")
            if lower:
                _lin_move[_MOVE_COPY](factor_at, dst + m * cells, n)
            else:
                _lin_move[_MOVE_TRANSPOSE](factor_at, dst + m * cells, n)
        _ = len(sym)  # written and read through their addresses above
        _ = len(factor)
        _ = len(scalars)
    linalg_fn_field(a, String("c"), MEMBER_F32, out_shape, c^)
    if with_lower:
        linalg_fn_int(a, String("lower"), 1 if lower else 0)


def _bcast_index(m: Int, out_batch: List[Int], src_batch: List[Int]) -> Int:
    """The flat index, in an operand's own batch, of the output's batch item `m` (numpy broadcasting: the batch
    shapes right-aligned, an extent of 1 or a missing axis repeated). Once per stack item."""
    var index = 0
    var stride = 1
    var rest = m
    var r_out = len(out_batch)
    var r_src = len(src_batch)
    for k in range(r_out):  # small-loop(the batch axes: at most 6)
        var axis = r_out - 1 - k
        var coord = rest % out_batch[axis]
        rest //= out_batch[axis]
        var s_axis = r_src - 1 - k
        if s_axis >= 0:
            var extent = src_batch[s_axis]
            index += (coord if extent != 1 else 0) * stride
            stride *= extent
    return index


def _cho_solve(a: _IntP, q: _IntP) raises:
    """Op 35 `cho_solve(c_and_lower, b, overwrite_b=False, check_finite=True)` (scipy.linalg._decomp_cholesky:
    `cho_solve` over `_cho_solve`, batched by `_apply_over_batch(('c', 2), ('b', '1|2'))`): inputs c (cho_factor's
    c) and b; ints 0 lower (the tuple's flag), 1 check_finite; the field `x` (the broadcast batch, then b's core
    shape). Python's (c, lower) tuple is the arrays c and the flag (python_tuple). Each item: c's factor triangle as
    the lower L the estimator's solve reads (lower: c itself, never copied; upper: its transpose, the other triangle
    never read), the estimator's solve (LIN_OP_CHOL_SOLVE) on b's slice into x's."""
    var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)
    var lower = q[0] != 0
    var cshape = linalg_fn_shape(a, 0)
    var bshape = linalg_fn_shape(a, 1)
    # SciPy's order (audit w530-t6a): `_apply_over_batch` first (the broadcast of the stacks, a zero-size stack's
    # refusal), then `_cho_solve` on each item: b's and c's finiteness, c square, b's rows
    var c_batch = _batch_of(cshape, 2)
    var b_batch = _batch_of(bshape, 2 if len(bshape) >= 2 else 1)
    var batched = len(c_batch) > 0 or len(b_batch) > 0
    var out_batch = _broadcast_batch(c_batch, b_batch)
    var items = _batch_items(String("cho_solve"), batched, out_batch)
    if q[1] != 0:
        _finite_or_refuse(a, 1, linalg_fn_count(bshape))
        _finite_or_refuse(a, 0, linalg_fn_count(cshape))
    var rc = len(cshape)
    if rc < 2 or cshape[rc - 1] != cshape[rc - 2]:
        raise Error("ValueError: The factored matrix c is not square.")
    var n = cshape[rc - 1]
    var core = List[Int]()
    for axis in range(len(b_batch), len(bshape)):  # small-loop(b's core axes: one or two)
        core.append(bshape[axis])
    if len(core) == 0 or core[0] != n:
        var square: List[Int] = [n, n]
        raise Error("ValueError: incompatible dimensions (" + shape_text(square) + " and " + shape_text(core) + ")")
    var nrhs = core[1] if len(core) == 2 else 1
    var out_shape = out_batch.copy()
    for k in range(len(core)):  # small-loop(b's core axes)
        out_shape.append(core[k])
    var per = n * nrhs
    if a[LINALG_FN_CALL] != 0:
        _cho_solve_lent(a, n, nrhs, lower, items, out_batch, c_batch, b_batch, out_shape)
        return
    var x = _f32_words(items * per)
    if per > 0 and items > 0:
        var cells = n * n
        var scratch = List[Float32](unsafe_uninit_length=cells if not lower else 1)
        var scratch_at = _F32P(unsafe_from_address=Int(scratch.unsafe_ptr()))
        var c_at = _f32_at(a, 0)
        var b_at = _f32_at(a, 1)
        var x_at = _F32P(unsafe_from_address=Int(x.unsafe_ptr()))
        # the estimator's solve words: a complete factor (info 0); nb, logdet and jitter are not read by a solve; the
        # last word, check_finite 0 (audit w530-t6a): SciPy's scan of b and c ran above when asked for, never twice
        var params: List[Int] = [n, nrhs, 0, 0, 0, 0, 0]
        for m in range(items):  # driver-loop: over the broadcast stack's items (each solve is parallel in its table)
            var l_at = c_at + _bcast_index(m, out_batch, c_batch) * cells
            if not lower:
                _lin_move[_MOVE_TRANSPOSE](l_at, scratch_at, n)
                l_at = scratch_at
            var addresses: List[Int] = [Int(l_at), Int(b_at + _bcast_index(m, out_batch, b_batch) * per),
                                        Int(x_at + m * per)]
            _ = _lin_call(lin, LIN_OP_CHOL_SOLVE, addresses, params)
        _ = len(scratch)  # read through its address above
    linalg_fn_field(a, String("x"), MEMBER_F32, out_shape, x^)


# ---- SciPy's pseudo-inverse, norms, polar decomposition and orthogonal Procrustes (lane w530-t13, 2026-12-20;
# ops 37-40; w522-expose-result.md task T13, AGENTS.md "What we compute and is useful, we expose")
#
# `linalg.pinv`, `linalg.norm`, `linalg.polar` and `linalg.orthogonal_procrustes` with scipy.linalg's names,
# signatures and answers, on bodies the library already has: linalg.svd's factor (`_svd_kit`, op 16's routes) for
# pinv, polar and Procrustes; the svdvals body (the linalg table's LIN_OP_SVDVALS, op 15) for the singular-value
# norms, as numpy's norm calls svd(compute_uv=False); the x_decomp table's XD_NORM (x_decomp/norm_cell.mojo: the GEMM
# profile's leaf and tree, on the host column's loop or a GPU column's kernels) for every other norm and for
# Procrustes' scale; the pinv cell (x_decomp/pinv_cell.mojo) for pinv's cutoff and weights. What this file adds is
# SciPy's layout, done once per call (or per matrix of a stack): the stack loops, an axis permutation (a parallel data
# move over the caller's host words), the refusals in SciPy's and numpy's words.
#
# Differences from SciPy, each stated in the function's doc: float32 results (float64 input is cast once); the sums
# in one fixed order and the sum of squares with an exact power-of-two prescale (the same bits on every column).
#
# THE REQUESTS:
#   37 pinv     input a (any rank, a stack of (M, N) matrices); floats 0 atol, 1 rtol, 2 atol given, 3 rtol given;
#               ints 0 return_rank, 1 check_finite. Fields B ((..., N, M)), rank (int64; with return_rank).
#   38 norm     input a (any rank); ints 0 ord's form (0 None, 1 a number in float 0, 2 'fro', 3 'nuc', 4 'f'),
#               1 axis's form (0 None, 1 a sequence: float64 words at address 14, their count at int 15, 2 one int at
#               int 2), 3 keepdims, 4 check_finite; float 0 ord. Field norm.
#   39 polar    input a (any rank >= 2: a stack of (M, N) matrices); int 0 side (0 'right', 1 'left'). Fields u
#               ((..., M, N)), p ((..., N, N) or (..., M, M)).
#   40 orthogonal_procrustes  inputs A, B (stacks of (M, N), broadcast); int 0 check_finite. Fields R, scale.
# (linalg.cond, the lane's op 40, is since audit w530-t13a the decomposition table's operation 10: x_decomp/fn_entry.mojo
# `_cond`, where linalg.inv's route gives it the inverse; numpy's matrix norms both functions take are
# x_decomp/matrix_norm_run.mojo.)


def _items_of(batch: List[Int]) -> Int:
    var items = 1
    for axis in range(len(batch)):  # small-loop(the stack's axes)
        items *= batch[axis]
    return items


def _pinv(a: _IntP, q: _IntP, f: _F64P) raises:
    """Op 37 `pinv(a, *, atol=None, rtol=None, return_rank=False, check_finite=True, device)`
    (scipy.linalg._basic.pinv). Each matrix of a stack: linalg.svd's thin factor (`_svd_kit`), the pinv cell's cutoff
    atol + s_max rtol (rtol None: max(M, N) eps32), the weights 1 / s above it (OP_SELECT, OP_RECIP) and
    B = Vh^T diag(w) U^T (one GEMM); the rank SciPy returns is the count above the cutoff. SciPy's order: the
    finiteness of a, its rank, then atol and rtol's sign."""
    var shape = linalg_fn_shape(a, 0)
    if q[1] != 0:
        _finite_or_refuse(a, 0, linalg_fn_count(shape))
    var nd = len(shape)
    if nd < 2:
        raise Error("ValueError: Expected at least ndim=2, got a1.ndim=" + String(nd))
    var m = shape[nd - 2]
    var n = shape[nd - 1]
    var atol = f[0] if f[2] != 0.0 else 0.0
    var rtol = f[1] if f[3] != 0.0 else Float64(pinv_rtol_default(m, n))
    if atol < 0.0 or rtol < 0.0:
        raise Error("ValueError: atol and rtol values must be positive.")
    var batch = _batch_of(shape, 2)
    var items = _items_of(batch)
    var cells = m * n
    if a[LINALG_FN_CALL] != 0:
        _pinv_lent(a, m, n, Float32(atol), Float32(rtol), q[0] != 0, batch, items)
        return
    var out = _f32_words(items * cells)
    var ranks = List[UInt8](length=max(items * 8, 8), fill=UInt8(0))
    if cells > 0 and items > 0:
        var out_at = _F32P(unsafe_from_address=Int(out.unsafe_ptr()))
        var rank_at = _I64P(unsafe_from_address=Int(ranks.unsafe_ptr()))
        # SciPy's Python floats take the float32 array's dtype (NEP 50): one rounding each, once per call
        var cut_atol = Float32(atol)
        var cut_rtol = Float32(rtol)
        var want_rank = q[0] != 0  # read once per call
        for item in range(items):  # driver-loop: over the stack's matrices (each factor is parallel in its table)
            var kit = _kit(a)
            try:
                var u = 0
                var s = 0
                var vt = 0
                _svd_kit(kit, a[LINALG_FN_IN0] + item * cells * 4, m, n, False, False, u, s, vt)
                var k = kit.n(s)
                var cut = pinv_cutoff(kit.word(s), cut_atol, cut_rtol)
                var zero = kit.shared_zero()
                var kept = kit.ew(OP_SELECT, s, s, zero, scalar=Float64(cut))
                if want_rank:
                    # SciPy's rank, sum(s > val): the nonzero count of the kept values (a kept s is above a cutoff
                    # >= 0, so it is nonzero; a NaN is not kept), XD_NORM's NORM_NONZERO on the column's executor.
                    # Only when return_rank asks for it (audit w530-t13a: was a host loop over the downloaded values
                    # on every call, AGENTS.md "The GPU path")
                    var kept_at = kit.addr(kept)
                    var counted = List[Float32](length=1, fill=Float32(0))
                    norm_reduce_into(kit.entry, kept_at, _F32P(unsafe_from_address=Int(counted.unsafe_ptr())), 1, k,
                                     1, NORM_NONZERO, Float32(0))
                    rank_at[item] = Int64(Int(counted[0]))
                var w = kit.ew(OP_RECIP, kept)
                var scaled = kit.ew(OP_MUL, u, w)
                var b = kit.mm(vt, scaled, ta=True, tb=True)
                unsafe_memcpy(dest=out_at + item * cells, src=kit.ptr(b), count=cells)
            finally:
                kit.close()
    var out_shape = batch.copy()
    out_shape.append(n)
    out_shape.append(m)
    linalg_fn_field(a, String("B"), MEMBER_F32, out_shape, out^)
    if q[0] != 0:
        linalg_fn_field(a, String("rank"), MEMBER_I64, batch, ranks^)


def _permute_axes(src: _F32P, dst: _F32P, shape: List[Int], order: List[Int]):
    """dst = src with its axes in `order` (dst axis t is src axis order[t]), both C order. Data movement only, the
    output split across the host's cores (each task writes its own range); once per call."""
    var nd = len(shape)
    var count = linalg_fn_count(shape)
    var src_stride = List[Int](length=max(nd, 1), fill=1)
    var acc = 1
    for axis in range(nd - 1, -1, -1):  # small-loop(the array's axes: at most 8)
        src_stride[axis] = acc
        acc *= shape[axis]
    var ext = List[Int](length=max(nd, 1), fill=1)
    var stride = List[Int](length=max(nd, 1), fill=1)
    for t in range(nd):  # small-loop(the array's axes)
        ext[t] = shape[order[t]]
        stride[t] = src_stride[order[t]]
    var pe = Int(ext.unsafe_ptr())
    var pst = Int(stride.unsafe_ptr())
    var tasks = host_predict_task_count_work(count, count * nd)
    var chunk = host_predict_chunk(count, tasks)

    def _range(t: Int) {imm src, imm dst, imm pe, imm pst, imm nd, imm count, imm chunk}:
        var e = _IntP(unsafe_from_address=pe)
        var st = _IntP(unsafe_from_address=pst)
        for i in range(t * chunk, min(count, (t + 1) * chunk)):  # parallel: this task's output words
            var rest = i
            var offset = 0
            for axis in range(nd - 1, -1, -1):
                var extent = e[axis]
                offset += (rest % extent) * st[axis]
                rest //= extent
            dst.unsafe_store(i, src.unsafe_load(offset))

    if tasks <= 1:
        _range(0)
    else:
        host_parallelize(_range, tasks)
    _ = len(ext)  # read through their addresses by the tasks above
    _ = len(stride)


def _norm_kind(ord_form: Int, ordv: Float64, mut p: Float32) -> Int:
    """A vector norm's XD_NORM kind for numpy's ord (None or 2: the root of the sum of squares; inf: max |x|; -inf:
    min |x|; 0: the nonzero count; 1: sum |x|; any other number: (sum |x|^p)^(1/p))."""
    p = Float32(0)
    if ord_form == NORM_ORD_NONE or ordv == 2.0:
        return NORM_SUMSQ
    if ordv == norm_inf64():
        return NORM_MAXABS
    if ordv == -norm_inf64():
        return NORM_MINABS
    if ordv == 0.0:
        return NORM_NONZERO
    if ordv == 1.0:
        return NORM_SUMABS
    p = Float32(ordv)
    return NORM_POWP


def _norm_ord_text(ord_form: Int) -> String:
    if ord_form == NORM_ORD_FRO:
        return String("fro")
    if ord_form == NORM_ORD_NUC:
        return String("nuc")
    return String("f")


def _norm(a: _IntP, q: _IntP, f: _F64P) raises:
    """Op 38 `norm(a, ord=None, axis=None, keepdims=False, check_finite=True, *, device)` (scipy.linalg._misc.norm,
    numpy.linalg.norm's semantics): the field `norm`, float32. numpy's order: the flattened 2-norm fast path (ord None
    with axis None; 'fro' / 'f' of a matrix; 2 of a vector), then axis normalized (None: every axis), one axis a
    vector norm, two a matrix norm, more refused. A matrix norm's two axes are moved last (a parallel data move,
    only when they are not already), then: 'fro' one XD_NORM over both; 1 / -1 the column sums then their max / min;
    inf / -inf the row sums then their max / min; 2 / -2 / 'nuc' each matrix's singular values (op 15's body) then
    the largest, the smallest or their sum (XD_NORM)."""
    var shape = linalg_fn_shape(a, 0)
    var nd = len(shape)
    var count = linalg_fn_count(shape)
    if q[4] != 0:
        _finite_or_refuse(a, 0, count)
    var ord_form = q[0]
    var ordv = f[0]
    var keepdims = q[3] != 0
    var src = a[LINALG_FN_IN0]
    var kit = _kit(a)
    try:
        var xd = kit.entry  # the column's x_decomp table (XD_NORM), x_decomp/matrix_norm_run.mojo's first table
        if q[1] == 0 and (ord_form == NORM_ORD_NONE or ((ord_form == NORM_ORD_FRO or ord_form == NORM_ORD_F)
                          and nd == 2) or (ord_form == NORM_ORD_NUMBER and ordv == 2.0 and nd == 1)):
            # numpy's fast path: sqrt(x . x) of the raveled array
            var flat = List[Int]()
            if keepdims:
                flat = List[Int](length=nd, fill=1)
            if a[LINALG_FN_CALL] != 0:
                _norm_lent(a, kit, flat, 1, count, 1, NORM_SUMSQ, Float32(0))
                return
            var one = _f32_words(1)
            var at = _F32P(unsafe_from_address=Int(one.unsafe_ptr()))
            norm_reduce_into(xd, src, at, 1, count, 1, NORM_SUMSQ, Float32(0))
            linalg_fn_field(a, String("norm"), MEMBER_F32, flat, one^)
            return
        var axes = List[Int]()
        if q[1] == 0:
            for axis in range(nd):  # small-loop(the array's axes)
                axes.append(axis)
        elif q[1] == 2:
            axes.append(q[2])
        else:
            var given = q[LINALG_FN_COUNT]
            if given > 0 and not a[LINALG_FN_LENT]:
                _layout()
            var lent = _F64P(unsafe_from_address=a[LINALG_FN_LENT])
            for i in range(given):  # small-loop(the axis tuple's entries)
                var v = lent[i]
                if not (v == v) or v - Float64(Int(v)) != 0.0:
                    raise Error("TypeError: 'axis' must be None, an integer or a tuple of integers")
                axes.append(Int(v))
        for i in range(len(axes)):  # small-loop(the axis tuple's entries)
            var axis = axes[i]
            if axis < -nd or axis >= nd:
                raise Error("ValueError: axis " + String(axis) + " is out of bounds for array of dimension "
                            + String(nd))
            axes[i] = axis + nd if axis < 0 else axis
        if len(axes) == 1:
            if ord_form >= NORM_ORD_FRO:
                raise Error("ValueError: Invalid norm order '" + _norm_ord_text(ord_form) + "' for vectors")
            var p = Float32(0)
            var kind = _norm_kind(ord_form, ordv, p)
            var ax = axes[0]
            var outer = 1
            for axis in range(ax):  # small-loop(the array's axes)
                outer *= shape[axis]
            var inner = 1
            for axis in range(ax + 1, nd):  # small-loop(the array's axes)
                inner *= shape[axis]
            var out_shape = List[Int]()
            for axis in range(nd):  # small-loop(the array's axes)
                if axis != ax:
                    out_shape.append(shape[axis])
                elif keepdims:
                    out_shape.append(1)
            if a[LINALG_FN_CALL] != 0:
                _norm_lent(a, kit, out_shape, outer, shape[ax], inner, kind, p)
                return
            var out = _f32_words(outer * inner)
            norm_reduce_into(xd, src, _F32P(unsafe_from_address=Int(out.unsafe_ptr())), outer, shape[ax], inner,
                             kind, p)
            linalg_fn_field(a, String("norm"), MEMBER_F32, out_shape, out^)
            return
        if len(axes) != 2:
            raise Error("ValueError: Improper number of dimensions to norm.")
        var row = axes[0]
        var col = axes[1]
        if row == col:
            raise Error("ValueError: Duplicate axes given.")
        if not matrix_ord_ok(ord_form, ordv):
            raise Error("ValueError: Invalid norm order for matrices.")
        # the stack: every other axis, in order; then the row axis, then the column axis
        var order = List[Int]()
        var out_shape = List[Int]()
        var stack = 1
        for axis in range(nd):  # small-loop(the array's axes)
            if axis != row and axis != col:
                order.append(axis)
                out_shape.append(shape[axis])
                stack *= shape[axis]
            elif keepdims:
                out_shape.append(1)
        order.append(row)
        order.append(col)
        var rows = shape[row]
        var cols = shape[col]
        if a[LINALG_FN_CALL] != 0:
            _matrix_norm_lent(a, kit, shape, order, not (row == nd - 2 and col == nd - 1), stack, rows, cols, ord_form,
                              ordv, out_shape)
            return
        var moved = List[Float32]()
        var x = src
        if count > 0 and not (row == nd - 2 and col == nd - 1):
            moved = List[Float32](unsafe_uninit_length=count)
            _permute_axes(_F32P(unsafe_from_address=src), _F32P(unsafe_from_address=Int(moved.unsafe_ptr())), shape,
                          order)
            x = Int(moved.unsafe_ptr())
        var out = _f32_words(stack)
        var out_at = _F32P(unsafe_from_address=Int(out.unsafe_ptr()))
        var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)  # the svdvals body of the singular-value orders
        matrix_norms(xd, lin, x, stack, rows, cols, ord_form, ordv, out_at)
        _ = len(moved)  # read through its address above (when the axes moved)
        linalg_fn_field(a, String("norm"), MEMBER_F32, out_shape, out^)
    finally:
        kit.close()


def _polar(a: _IntP, q: _IntP) raises:
    """Op 39 `polar(a, side='right', *, device)` (scipy.linalg._decomp_polar.polar under `_apply_over_batch(('a',
    2))`): for each matrix of a stack (..., M, N), `w, s, vh = svd(a, full_matrices=False)` (linalg.svd's factor,
    `_svd_kit`), u = w @ vh, and p = (vh^T * s) @ vh ('right') or (w * s) @ w^T ('left'); fields u ((..., M, N)) and
    p ((..., N, N) or (..., M, M)). SciPy's order: a zero-size stack refused (`_apply_over_batch`), then the rank (a
    1-D or 0-D a is not batched and reaches polar's own 2-D refusal), then svd's finiteness check (its default);
    side's spelling is refused by the schema before. audit w530-t13a: SciPy 1.18 batches polar; the lane refused
    every stack with the 2-D words."""
    var shape = linalg_fn_shape(a, 0)
    var batch = _batch_of(shape, 2)
    var items = _batch_items(String("polar"), len(batch) > 0, batch)
    if len(shape) < 2:
        raise Error("ValueError: `a` must be a 2-D array.")
    _finite_or_refuse(a, 0, linalg_fn_count(shape))
    var nd = len(shape)
    var rows = shape[nd - 2]
    var cols = shape[nd - 1]
    var right = q[0] == 0
    var side = cols if right else rows
    var cells = rows * cols
    var per_p = side * side
    if a[LINALG_FN_CALL] != 0:
        _polar_lent(a, right, rows, cols, batch, items)
        return
    # svd of an empty matrix has no singular value: u is (M, N) of zeros and p a zero (side x side) matrix
    var u_out = List[UInt8](length=max(items * cells * 4, 8), fill=UInt8(0))
    var p_out = List[UInt8](length=max(items * per_p * 4, 8), fill=UInt8(0))
    if cells > 0:
        var u_at = _F32P(unsafe_from_address=Int(u_out.unsafe_ptr()))
        var p_at = _F32P(unsafe_from_address=Int(p_out.unsafe_ptr()))
        for item in range(items):  # driver-loop: over the stack's matrices (each factor is parallel in its table)
            var kit = _kit(a)
            try:
                var w = 0
                var s = 0
                var vt = 0
                _svd_kit(kit, a[LINALG_FN_IN0] + item * cells * 4, rows, cols, False, False, w, s, vt)
                var u = kit.mm(w, vt)
                var p = 0
                if right:
                    var v = kit.transpose(vt)
                    var vs = kit.ew(OP_MUL, v, s)
                    p = kit.mm(vs, vt)
                else:
                    var ws = kit.ew(OP_MUL, w, s)
                    p = kit.mm(ws, w, tb=True)
                unsafe_memcpy(dest=u_at + item * cells, src=kit.ptr(u), count=cells)
                unsafe_memcpy(dest=p_at + item * per_p, src=kit.ptr(p), count=per_p)
            finally:
                kit.close()
    var u_shape = batch.copy()
    u_shape.append(rows)
    u_shape.append(cols)
    var p_shape = batch.copy()
    p_shape.append(side)
    p_shape.append(side)
    linalg_fn_field(a, String("u"), MEMBER_F32, u_shape, u_out^)
    linalg_fn_field(a, String("p"), MEMBER_F32, p_shape, p_out^)


def _basis(a: _IntP, q: _IntP, f: _F64P, null: Bool) raises:
    """Ops 41 `null_space(A, rcond=None, *, overwrite_a=False, check_finite=True, lapack_driver='gesdd', device)` and 42
    `orth(A, rcond=None, *, device)` (scipy.linalg._decomp_svd, SciPy 1.18, both under `_apply_over_batch(('A', 2))`;
    lane w729): ints 0 check_finite, 1 lapack_driver (0 for either word: one SVD method; not read), floats 0 rcond, 1
    rcond given. For each matrix of a stack (..., M, N), linalg.svd's factor (`_svd_kit`; Vh whole, U only as wide as it
    is needed), the rank `num` = the count of singular values above rcond max(s) (rcond None: max(M, N) eps32, pinv's
    default), then the columns num .. N - 1 of Vh^T (null_space) or 0 .. num - 1 of U (orth), each signed so that its entry of largest magnitude
    is positive (linalg.svd's sign rule). The matrices of a stack must have one rank (SciPy stacks the answers; numpy's
    words otherwise). An empty matrix: every direction is null, no direction is in the range. The field Q."""
    var name = String("null_space") if null else String("orth")
    var shape = linalg_fn_shape(a, 0)
    var batch = _batch_of(shape, 2)
    var items = _batch_items(name, len(batch) > 0, batch)
    if not null or q[0] != 0:  # orth has no check_finite: SciPy's svd call there always checks
        _finite_or_refuse(a, 0, linalg_fn_count(shape))
    var nd = len(shape)
    if nd < 2:
        raise Error("ValueError: Expected at least ndim=2, got a1.ndim=" + String(nd))
    var rows = shape[nd - 2]
    var cols = shape[nd - 1]
    var length = cols if null else rows  # one basis vector's words
    var kk = min(rows, cols)
    var rcond = f[0] if f[1] != 0.0 else Float64(pinv_rtol_default(rows, cols))
    if a[LINALG_FN_CALL] != 0:
        _basis_lent(a, null, rcond, rows, cols, batch, items)
        return
    var width = length if null else 0  # the empty matrix's answer; else the first matrix's
    var data = _identity_words(items, length) if (null and kk == 0) else _f32_words(0)
    if kk > 0:
        for item in range(items):  # driver-loop: over the stack's matrices (each factor is parallel in its table)
            var kit = _kit(a)
            try:
                var u = 0
                var s = 0
                var vt = 0
                _svd_kit(kit, a[LINALG_FN_IN0] + item * rows * cols * 4, rows, cols, null and rows < cols, False, u, s,
                         vt)
                var num = kit.rank_above(s, kk, rcond)
                if rcond < 0.0 and num > 0:
                    num = kk  # SciPy's s > tol with a negative tol: every value, the zeros too
                var found = cols - num if null else num
                if item == 0:
                    width = found
                    data = _f32_words(items * length * width)
                elif found != width:
                    raise Error("ValueError: all input arrays must have the same shape")
                if width > 0:
                    var basis = 0
                    if null:
                        var v = kit.transpose(vt)
                        basis = kit.take_cols(v, num, cols) if num > 0 else v
                    else:
                        basis = kit.take_cols(u, 0, num) if num < kit.c(u) else u
                    var signs = kit.absmax_signs(basis, True)
                    basis = kit.ew(OP_MUL, basis, signs)
                    unsafe_memcpy(dest=_U8P(unsafe_from_address=Int(data.unsafe_ptr()) + item * length * width * 4),
                                  src=_U8P(unsafe_from_address=kit.addr(basis)), count=length * width * 4)
            finally:
                kit.close()
    var out_shape = batch.copy()
    out_shape.append(length)
    out_shape.append(width)
    linalg_fn_field(a, String("Q"), MEMBER_F32, out_shape, data^)


def _procrustes(a: _IntP, q: _IntP) raises:
    """Op 40 `orthogonal_procrustes(A, B, check_finite=True, *, device)` (scipy.linalg._procrustes, under
    `_apply_over_batch(('A', 2), ('B', 2))`): for each item of the broadcast stack, `u, w, vt = svd((B.T @ A).T)` (one
    GEMM, A^T B, then linalg.svd's factor), R = u @ vt, scale = sum(w) (XD_NORM's sum, w >= 0). SciPy's order: the
    stacks' broadcast and zero-size refusal, then each item's finiteness, rank and shapes. Fields R ((..., N, N)) and
    scale (float32: a scalar, or the stack's extents)."""
    var ashape = linalg_fn_shape(a, 0)
    var bshape = linalg_fn_shape(a, 1)
    var a_batch = _batch_of(ashape, 2)
    var b_batch = _batch_of(bshape, 2)
    var batched = len(a_batch) > 0 or len(b_batch) > 0
    var out_batch = _broadcast_batch(a_batch, b_batch)
    var items = _batch_items(String("orthogonal_procrustes"), batched, out_batch)
    if q[0] != 0:
        _finite_or_refuse(a, 0, linalg_fn_count(ashape))
        _finite_or_refuse(a, 1, linalg_fn_count(bshape))
    if len(ashape) < 2:
        raise Error("ValueError: expected ndim to be 2, but observed " + String(len(ashape)))
    var ra = len(ashape)
    var rb = len(bshape)
    var m = ashape[ra - 2]
    var n = ashape[ra - 1]
    if rb < 2 or bshape[rb - 2] != m or bshape[rb - 1] != n:
        var a_core: List[Int] = [m, n]
        var b_core = List[Int]()
        for axis in range(len(b_batch), rb):  # small-loop(b's core axes)
            b_core.append(bshape[axis])
        raise Error("ValueError: the shapes of A and B differ (" + shape_text(a_core) + " vs " + shape_text(b_core)
                    + ")")
    var per = n * n
    if a[LINALG_FN_CALL] != 0:
        _procrustes_lent(a, m, n, items, out_batch, a_batch, b_batch)
        return
    var r_out = _f32_words(items * per)
    var scales = _f32_words(items)
    var r_at = _F32P(unsafe_from_address=Int(r_out.unsafe_ptr()))
    var s_at = _F32P(unsafe_from_address=Int(scales.unsafe_ptr()))
    for item in range(items):  # driver-loop: over the broadcast stack's items (each factor is parallel in its table)
        if n == 0:
            s_at[item] = Float32(0)
            continue
        var kit = _kit(a)
        try:
            var am = kit.borrow(a[LINALG_FN_IN0] + _bcast_index(item, out_batch, a_batch) * m * n * 4, m, n)
            var bm = kit.borrow(a[LINALG_FN_IN0 + 1] + _bcast_index(item, out_batch, b_batch) * m * n * 4, m, n)
            # (B^T A)^T = A^T B, the (N, N) matrix SciPy factors (no conjugate: real input); with M == 0 its zeros
            var product = kit.mm(am, bm, ta=True) if m > 0 else kit.zeros(n, n)
            var u = 0
            var w = 0
            var vt = 0
            _svd_own(kit, product, n, n, u, w, vt)
            var rot = kit.mm(u, vt)
            unsafe_memcpy(dest=r_at + item * per, src=kit.ptr(rot), count=per)
            var w_at = kit.addr(w)
            var w_count = kit.n(w)
            norm_reduce_into(kit.entry, w_at, s_at + item, 1, w_count, 1, NORM_SUMABS, Float32(0))
        finally:
            kit.close()
    var r_shape = out_batch.copy()
    r_shape.append(n)
    r_shape.append(n)
    linalg_fn_field(a, String("R"), MEMBER_F32, r_shape, r_out^)
    linalg_fn_field(a, String("scale"), MEMBER_F32, out_batch, scales^)


def _spatial_procrustes(a: _IntP) raises:
    """Op 43 `spatial.procrustes(data1, data2, *, device)` (scipy/spatial/_procrustes.py; lane w780): both matrices
    centered on their columns' means and brought to Frobenius norm 1, then the second turned and scaled onto the first
    by op 40's R and scale (A^T B's SVD). Every pass over the rows is a kit operation, on this library's column. Fields
    mtx1, mtx2 (m x n), disparity (the sum of squared differences: a scalar)."""
    var ashape = linalg_fn_shape(a, 0)
    var bshape = linalg_fn_shape(a, 1)
    if len(ashape) != 2 or len(bshape) != 2:
        raise Error("ValueError: Input matrices must be two-dimensional")
    var m = ashape[0]
    var n = ashape[1]
    if bshape[0] != m or bshape[1] != n:
        raise Error("ValueError: Input matrices must be of same shape")
    if m * n == 0:
        raise Error("ValueError: Input matrices must be >0 rows and >0 cols")
    _finite_or_refuse(a, 0, m * n)
    _finite_or_refuse(a, 1, m * n)
    var lent = a[LINALG_FN_CALL] != 0  # lane w910: a matrix on the device is copied from there and the two stay there
    var first = List[UInt8]()
    var second = List[UInt8]()
    var left: List[Float32] = [Float32(0)]  # the disparity
    var kit = _kit(a)
    try:
        var rows = kit.constant(Float32(m))
        var unit = List[Int]()  # the two standardized matrices
        for which in range(2):  # small-loop(the two inputs)
            var x = _lent_matrix(a, kit, which, 0, m, n) if lent else kit.borrow(a[LINALG_FN_IN0 + which], m, n)
            var mean = kit.ew(OP_DIV, kit._sum(x, True), rows)
            var z = kit.ew(OP_SUB, x, mean)
            var size = identical_sqrt(kit.total_word(kit.ew(OP_MUL, z, z)))
            if size == Float32(0):
                raise Error("ValueError: Input matrices must contain >1 unique points")
            var length = kit.constant(size)
            unit.append(kit.ew(OP_DIV, z, length))
        var u = 0
        var w = 0
        var vt = 0
        var product = kit.mm(unit[0], unit[1], ta=True)
        _svd_own(kit, product, n, n, u, w, vt)
        var scale = kit.total_word(w)
        var turned = kit.mm(unit[1], kit.mm(u, vt), tb=True)
        var fitted = kit.ew(OP_SCALE, turned, scalar=Float64(scale))
        var gap = kit.ew(OP_SUB, unit[0], fitted)
        left[0] = kit.total_word(kit.ew(OP_MUL, gap, gap))
        if lent:
            kit.land(unit[0], _lent_field(a, String("mtx1"), List[Int](), m, n))
            kit.land(fitted, _lent_field(a, String("mtx2"), List[Int](), m, n))
        else:
            first = result_bytes(kit.ptr(unit[0]), m * n)
            second = result_bytes(kit.ptr(fitted), m * n)
    finally:
        kit.close()
    if not lent:
        linalg_fn_field(a, String("mtx1"), MEMBER_F32, ashape, first^)
        linalg_fn_field(a, String("mtx2"), MEMBER_F32, ashape, second^)
    _results(a)[].append(result_words(String("disparity"), left, 0))


# ---- the packed weights (bindings/lowbit_weight_pyapi_door.mojo)


comptime _FMT_FLOAT32 = 0
comptime _FMT_BF16 = 1
comptime _FMT_INT8 = 2


def _format_name(kind: Int) -> String:
    if kind == _FMT_BF16:
        return String("bfloat16")
    if kind == _FMT_INT8:
        return String("int8")
    return String("float32")


def _kind_of(dtype: Int) -> Int:
    """`low_kind`: the packed format a C value stands for (bf16 bits: a BF16Weight; int8 codes: an Int8Weight's)."""
    if dtype == LINALG_FN_DT_BF16:
        return _FMT_BF16
    if dtype == LINALG_FN_DT_I8:
        return _FMT_INT8
    return _FMT_FLOAT32


def _item_bytes(dtype: Int) -> Int:
    if dtype == MEMBER_F32 or dtype == MEMBER_I32:
        return 4
    if dtype == MEMBER_F64 or dtype == MEMBER_I64:
        return 8
    if dtype == LINALG_FN_DT_BF16 or dtype == LINALG_FN_DT_F16:
        return 2
    return 1


# A WEIGHT ON THE DEVICE (lane w910a): the packed forms' bodies below take `there`, which of a value's arrays lie on the
# device (bit 0 its words, bit 1 its exponents). 0, every call given host arrays, is the statements as they were; else each
# array the value answers with is a device field of the same name, by the same table operation on the same words.


def _field_there(a: _IntP, var name: String, dtype: Int, shape: List[Int], count: Int) raises -> Int:
    """The field `name` of `count` >= 1 elements made in device memory (the call's `LentCall`): its address."""
    return _lent_call(a)[].made.make(name^, dtype, shape, count * member_dtype_bytes(dtype), len(_results(a)[]))


@always_inline
def _copy_field(a: _IntP, var name: String, dtype: Int, shape: List[Int], data: Int, there: Bool) raises:
    """A value answered as it is: a copy of its words in its own dtype, on the side they lie."""
    var count = linalg_fn_count(shape)
    if there and count > 0:
        _copy_there(a, name^, dtype, shape, data, count)
        return
    linalg_fn_field(a, name^, dtype, shape, _copy_bytes(data, count * _item_bytes(dtype)))


def _copy_there(a: _IntP, var name: String, dtype: Int, shape: List[Int], data: Int, count: Int) raises:
    """`_copy_field` of `count` >= 1 elements at device `data`: one device copy, published."""
    var dst = _field_there(a, name^, dtype, shape, count)
    if dtype == LINALG_FN_DT_BF16:
        # widened and narrowed, both exact: every bfloat16 is its own rounding, and a NaN leaves as the format's one word
        # (what the publishing pass makes of a host field)
        var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)
        var wide = _lent_call(a)[].made.room(count)
        _lin_run(lin, LIN_OP_FROM_BF16, 3, [wide, data], [count])
        _lin_run(lin, LIN_OP_TO_BF16, 3, [dst, wide], [count])
        return
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        var ctx = sequence_ctx()
        var nbytes = count * _item_bytes(dtype)
        var target = device_view[DType.uint8](ctx, dst, nbytes)
        var source = device_view[DType.uint8](ctx, data, nbytes)
        ctx.enqueue_copy(dst_buf=target, src_buf=source)
        publish_words(ctx, dst, count, dtype)
        ctx.synchronize()
        _ = target^  # views, read by the copy above
        _ = source^


def linalg_fn_pack_one(a: _IntP, lin: EntryRef, data: Int, dtype: Int, shape: List[Int], fmt: Int, name: String,
                       var field: String, var exponents_name: String, there: Bool = False) raises:
    """`low_pack_admitted` (:196-222): a float32 2-D tensor packed to `fmt` (float32: a copy), the fields `field`
    (the copy, or the bf16 bits / int8 codes) and, for int8, `exponents_name` (the Int8Weight's two arrays). The
    refusals in its words and order (dtype, rank, empty)."""
    if dtype != MEMBER_F32:
        raise Error("TypeError: mojolearn.lowbit: " + name + " has dtype " + linalg_fn_dtype_name(dtype)
            + "; pack takes float32")
    if len(shape) != 2:
        raise Error("mojolearn.lowbit: " + name + " must be 2-D to pack, got shape " + shape_text(shape))
    var count = linalg_fn_count(shape)
    if count == 0:
        linalg_fn_empty_refuse(name, shape)
    if fmt == _FMT_FLOAT32:
        _copy_field(a, field^, MEMBER_F32, shape, data, there)
        return
    if there:
        linalg_fn_lowbit(lin)
        if fmt == _FMT_BF16:
            var stays = _field_there(a, field^, LINALG_FN_DT_BF16, shape, count)
            _lin_run(lin, LIN_OP_TO_BF16, 3, [stays, data], [count])
            return
        var codes_at = _field_there(a, field^, LINALG_FN_DT_I8, shape, count)
        var exponents_at = _field_there(a, exponents_name^, MEMBER_I32, [shape[0]], shape[0])
        _lin_run(lin, LIN_OP_QUANTIZE_INT8, 7, [codes_at, exponents_at, data], [shape[0], shape[1]])
        return
    if fmt == _FMT_BF16:
        var bits = List[UInt8](unsafe_uninit_length=max(count * 2, 8))
        linalg_fn_lowbit(lin)
        _ = _lin_call(lin, LIN_OP_TO_BF16, [Int(bits.unsafe_ptr()), data], [count])
        linalg_fn_field(a, field^, LINALG_FN_DT_BF16, shape, bits^)
        return
    var codes = List[UInt8](unsafe_uninit_length=max(count, 8))
    var exponents = List[UInt8](unsafe_uninit_length=max(shape[0] * 4, 8))
    linalg_fn_lowbit(lin)
    _ = _lin_call(lin, LIN_OP_QUANTIZE_INT8, [Int(codes.unsafe_ptr()), Int(exponents.unsafe_ptr()), data],
                  [shape[0], shape[1]])
    linalg_fn_field(a, field^, LINALG_FN_DT_I8, shape, codes^)
    linalg_fn_field(a, exponents_name^, MEMBER_I32, [shape[0]], exponents^)


def _low_exponents_check(shape: List[Int], rows: Int) raises:
    """`low_exponents` (:110-115) of an Int8Weight's exponents: int32 of shape (rows,), not empty."""
    if len(shape) != 1:
        raise Error("TypeError: mojolearn.lowbit.Int8Weight: exponents must be int32 of shape (rows,)")
    if linalg_fn_count(shape) == 0:
        linalg_fn_empty_refuse(String("exponents"), shape)
    if shape[0] != rows:
        raise Error("TypeError: mojolearn.lowbit.Int8Weight: exponents must be int32 of shape (rows,)")


def linalg_fn_materialize(a: _IntP, lin: EntryRef, data: Int, dtype: Int, shape: List[Int], exponents: Int,
                          exponents_shape: List[Int], exponents_dtype: Int, var field: String, there: Int = 0) raises:
    """`low_materialize_on` (:165-193) of one C value: bf16 bits widened, int8 codes with their exponents
    dequantized (both 2-D, checked as `low_admit` checks a stored weight, with Python's name 'weight'), any other
    value returned as it is (a copy in its own dtype: a C result holds its own words). The field `field`."""
    if _kind_of(dtype) == _FMT_FLOAT32:
        _copy_field(a, field^, dtype, shape, data, there & 1 != 0)
        return
    if there != 0:
        var count = _packed_count(dtype, shape, exponents, exponents_shape, exponents_dtype)
        var stays = _field_there(a, field^, MEMBER_F32, shape, count)
        _widened_there(lin, stays, data, dtype, shape, exponents, there)
        return
    linalg_fn_field(a, field^, MEMBER_F32, shape,
                    _materialized(lin, data, dtype, shape, exponents, exponents_shape, exponents_dtype))


def _widened_there(lin: EntryRef, dst: Int, data: Int, dtype: Int, shape: List[Int], exponents: Int, there: Int) raises:
    """`_materialized`'s two table operations with the float32 words left at device `dst`; `there` says which of the value's
    arrays lie on the device."""
    linalg_fn_lowbit(lin)
    if _kind_of(dtype) == _FMT_BF16:
        _lin_run(lin, LIN_OP_FROM_BF16, 1 | (there & 1) << 1, [dst, data], [linalg_fn_count(shape)])
        return
    _lin_run(lin, LIN_OP_DEQUANTIZE_INT8, 1 | there << 1, [dst, data, exponents], [shape[0], shape[1]])


def _packed_count(dtype: Int, shape: List[Int], exponents: Int, exponents_shape: List[Int],
                  exponents_dtype: Int) raises -> Int:
    """The element count of a PACKED value (bf16 bits or int8 codes with exponents), refused in `low_materialize_on`'s order
    and words when it is no weight."""
    var kind = _kind_of(dtype)
    if len(shape) != 2:
        if kind == _FMT_BF16:
            raise Error("TypeError: mojolearn.lowbit.BF16Weight: bits must be a 2-D uint16 array")
        raise Error("TypeError: mojolearn.lowbit.Int8Weight: codes must be a 2-D int8 array")
    var count = linalg_fn_count(shape)
    if count == 0:
        linalg_fn_empty_refuse(String("weight"), shape)
    if kind != _FMT_BF16:
        if exponents == 0:
            raise Error("TypeError: mojolearn core C API: an int8 weight is its codes with their exponents; give "
                + "the exponents beside the codes (Python's Int8Weight)")
        if exponents_dtype != MEMBER_I32:
            raise Error("TypeError: mojolearn.lowbit.Int8Weight: exponents must be int32 of shape (rows,)")
        _low_exponents_check(exponents_shape, shape[0])
    return count


def _materialized(lin: EntryRef, data: Int, dtype: Int, shape: List[Int], exponents: Int,
                  exponents_shape: List[Int], exponents_dtype: Int) raises -> List[UInt8]:
    """The float32 words of a PACKED value (`_packed_count`); shared by `materialize_one`, `unpack` and the repacking of
    `pack`."""
    var count = _packed_count(dtype, shape, exponents, exponents_shape, exponents_dtype)
    var values = List[UInt8](unsafe_uninit_length=max(count * 4, 8))
    linalg_fn_lowbit(lin)
    if _kind_of(dtype) == _FMT_BF16:
        _ = _lin_call(lin, LIN_OP_FROM_BF16, [Int(values.unsafe_ptr()), data], [count])
    else:
        _ = _lin_call(lin, LIN_OP_DEQUANTIZE_INT8, [Int(values.unsafe_ptr()), data, exponents], [shape[0], shape[1]])
    return values^


def _pack_one(a: _IntP, q: _IntP) raises:
    """Op 23 `lowbit.pack_one(value, fmt, name, *, device)` (:335-342): int 0 fmt (0 'float32', 1 'bfloat16', 2
    'int8'; the schema refused another spelling and a non-str value in the door's words), the name lent as text
    (address 21, its byte count in ints 15). The fields `values` (float32), `bits` (bfloat16) or `codes` and
    `exponents` (int8)."""
    var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)
    var name = _text_at(a[LINALG_FN_TEXT], q[LINALG_FN_COUNT])
    var field = String("values") if q[0] == _FMT_FLOAT32 else (String("bits") if q[0] == _FMT_BF16 else String("codes"))
    linalg_fn_pack_one(a, lin, a[LINALG_FN_IN0], _dtype_at(q, 0), linalg_fn_shape(a, 0), q[0], name, field^,
                       String("exponents"), _inputs_there(a, 0, 1) != 0)


def _materialize_one(a: _IntP, q: _IntP) raises:
    """Op 24 `lowbit.materialize_one(value, name, *, device)`: inputs value, value_exponents (an Int8Weight's
    second array, N3). Python reads no `name` here (the door names a stored weight 'weight'). The field `values`."""
    var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)
    var exponents_shape = List[Int]()
    var exponents = 0
    if linalg_fn_given(a, 1):
        exponents_shape = linalg_fn_shape(a, 1)
        exponents = a[LINALG_FN_IN0 + 1]
    linalg_fn_materialize(a, lin, a[LINALG_FN_IN0], _dtype_at(q, 0), linalg_fn_shape(a, 0), exponents,
                          exponents_shape, _dtype_at(q, 1), String("values"), _inputs_there(a, 0, 2))


struct _Tensor(Copyable, Movable):
    """One item of the ARRAY LIST at address 22 (LINALG_FN_LIST_WORDS words), with its pairing: an int8 codes item
    `K` takes the item `K.exponents` as its second array (an Int8Weight), which is then `paired` (not an item of the
    dict by itself)."""
    var data: Int
    var dtype: Int
    var shape: List[Int]
    var key: String
    var named: Bool
    var second: Int
    var second_shape: List[Int]
    var second_dtype: Int
    var paired: Bool
    #: lane w910a: `data` is device memory (its exponents, int32, are host words always: the schema lends no int32 item)
    var there: Bool
    var owned: List[UInt8]  # lane w27-core: int8 codes the core narrowed from int32 / int64 (`data` points here)

    def __init__(out self, var key: String):
        self.there = False
        self.data = 0
        self.dtype = -1
        self.shape = List[Int]()
        self.key = key^
        self.named = False
        self.second = 0
        self.second_shape = List[Int]()
        self.second_dtype = -1
        self.paired = False
        self.owned = List[UInt8]()


def _block_shape(at: Int) raises -> List[Int]:
    var dims = List[Int](capacity=8)
    if at == 0:
        return dims^
    var block = _I64P(unsafe_from_address=at)
    var rank = Int(block[0])
    if rank < 0 or rank > 8:
        _layout()
    for axis in range(rank):  # small-loop(one tensor's axes: at most 8)
        dims.append(Int(block[1 + axis]))
    return dims^


def linalg_fn_tensors(a: _IntP) raises -> List[_Tensor]:
    """The items of the ARRAY LIST at address 22 (module note) in the caller's order: every item named (a dict of
    named tensors: Python's dict) or none named (Python's list or tuple of tensors); a mix is refused in words. In a
    dict, each int8 codes item `K` is paired with the item `K.exponents` (an Int8Weight's two arrays), found once
    through a name index (not a scan per item)."""
    var found = List[_Tensor]()
    var at = a[LINALG_FN_TENSORS]
    if not at:
        return found^  # the list not given: no items (Python's empty dict)
    var table = _I64P(unsafe_from_address=at)
    var count = Int(table[0])
    if count < 0:
        _layout()
    var named = 0
    for i in range(count):  # driver-loop: over the named tensors of a weight dict (the door's own loop)
        var w = table + 1 + i * LINALG_FN_LIST_WORDS
        var t = _Tensor(_text_at(Int(w[3]), Int(w[4])))
        t.data = Int(w[0])
        t.dtype = Int(w[2])
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            if on_device(t.dtype):  # lane w910a: one bit test an array of the list, in a GPU library
                t.dtype &= ~DEVICE_ARRAY_BIT
                t.there = True
                a[LINALG_FN_CALL] = 1  # an item lies there: `_pack` and `_unpack` open the call's `LentCall`
        t.named = Int(w[3]) != 0
        t.shape = _block_shape(Int(w[5]))
        if t.named:
            named += 1
        found.append(t^)
    if named != 0 and named != count:
        raise Error("TypeError: mojolearn core C API: weights mixes named items (the key 'weights.<name>') and "
            + "unnamed ones (the key 'weights'); give a dict (every item named) or a list (none named)")
    if named == 0:
        return found^
    var index = Dict[String, Int]()
    for i in range(count):  # driver-loop: over the dict's names, once per call
        index[found[i].key.copy()] = i
    for i in range(count):  # driver-loop: over the dict's int8 weights (their exponents found by name)
        if not _low_integer_words(found[i].dtype, LINALG_FN_DT_I8) or found[i].key.endswith(".exponents"):
            continue
        var partner = found[i].key + ".exponents"
        if partner not in index:
            continue
        if found[i].dtype != LINALG_FN_DT_I8:
            # lane w27-core (wave27-core-causes-w27-jr 2: R has no int8; its glue sends an int8 array as int32): an
            # item beside its `.exponents` IS an Int8Weight's codes, so int32 / int64 codes are narrowed ONCE to int8
            # here, a value outside [-128, 127] refused (never wrapped), as the Int8Weight constructor takes them
            # (`_low_words`); an int32 item with no exponents stays an ordinary tensor. Once per such item per call
            if len(found[i].shape) != 2:
                raise Error("TypeError: mojolearn.lowbit: weights['" + found[i].key + "'] (an Int8Weight's codes, "
                    + "beside its exponents) must be a 2-D int8 array")
            found[i].owned = _low_words(found[i].data, found[i].dtype, found[i].shape, LINALG_FN_DT_I8,
                                        String("Int8Weight: codes"))
            found[i].data = Int(found[i].owned.unsafe_ptr())
            found[i].dtype = LINALG_FN_DT_I8
        var j = index[partner]
        var data = found[j].data
        var shape = found[j].shape.copy()
        var dtype = found[j].dtype
        found[j].paired = True
        found[i].second = data
        found[i].second_shape = shape^
        found[i].second_dtype = dtype
    return found^


def _item_name(t: _Tensor, i: Int) -> String:
    """The field name of item `i`: its key in a dict, `weights_<i>` in a list (the ARRAY LIST's per-item rule)."""
    if t.named:
        return t.key.copy()
    return String("weights_") + String(i)


def _formats(tensors: List[_Tensor]) raises -> Int:
    """`low_formats` (:234-243): the format shared by the packed tensors, float32 when none; mixed refused."""
    var kind = _FMT_FLOAT32
    for i in range(len(tensors)):  # driver-loop: over named packed-storage owners
        var current = _kind_of(tensors[i].dtype)
        if current != _FMT_FLOAT32:
            if kind != _FMT_FLOAT32 and current != kind:
                raise Error("mojolearn.lowbit: weights mix formats ['bfloat16', 'int8']; store a model one way")
            kind = current
    return kind


def _format_of(a: _IntP, q: _IntP) raises:
    """Op 26 `lowbit.format_of(weights)`: the field `format` (text)."""
    var tensors = linalg_fn_tensors(a)
    linalg_fn_text(a, String("format"), _format_name(_formats(tensors)))


def _pack(a: _IntP, q: _IntP) raises:
    """Op 27 `lowbit.pack(weights, fmt, *, device)` (:356-420): int 0 fmt; weights the named ARRAY LIST (a dict;
    a list of unnamed items is refused in Python's words). Per tensor in the dict's order (one field per tensor, named
    by its key; an int8 weight's exponents as `key`.exponents; an item that is another's exponents is not a tensor by
    itself): a packed tensor of the same format is copied (never widened and requantized), another packed tensor is
    materialized then packed, a 2-D tensor is packed (dtype float32), any other tensor passes through unchanged (a
    copy)."""
    var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)
    var fmt = q[0]
    var tensors = linalg_fn_tensors(a)
    if len(tensors) > 0 and not tensors[0].named:
        raise Error("TypeError: mojolearn.lowbit.pack: weights must be a dict keyed by name; Python mapping hooks are "
            + "not supported")
    if a[LINALG_FN_CALL] == 0:
        _pack_tensors(a, lin, fmt, tensors)
        return
    var call = LentCall(1)
    a[LINALG_FN_CALL] = Int(MutPointer(to=call))
    _pack_tensors(a, lin, fmt, tensors)
    call.give(_results(a)[])


def _pack_tensors(a: _IntP, lin: EntryRef, fmt: Int, tensors: List[_Tensor]) raises:
    """`_pack`'s walk over the dict: each tensor's fields on the side its words lie."""
    for i in range(len(tensors)):  # driver-loop: over named weights through one admitted provider
        ref t = tensors[i]
        if t.paired:
            continue
        var kind = _kind_of(t.dtype)
        if kind != _FMT_FLOAT32 and kind == fmt:
            # same-format repacking copies the packed storage: the bits, or the codes and the exponents
            if len(t.shape) != 2:
                if kind == _FMT_BF16:
                    raise Error("TypeError: mojolearn.lowbit.BF16Weight: bits must be a 2-D uint16 array")
                raise Error("TypeError: mojolearn.lowbit.Int8Weight: codes must be a 2-D int8 array")
            if linalg_fn_count(t.shape) == 0:
                linalg_fn_empty_refuse(t.key, t.shape)
            _copy_field(a, t.key.copy(), t.dtype, t.shape, t.data, t.there)
            if kind == _FMT_INT8:
                if t.second == 0:
                    raise Error("TypeError: mojolearn core C API: an int8 weight is its codes with their exponents; "
                        + "give the exponents beside the codes (Python's Int8Weight)")
                # `low_exponents` (:110-115): int32 of shape (rows,), not empty
                if t.second_dtype != MEMBER_I32:
                    raise Error("TypeError: mojolearn.lowbit.Int8Weight: exponents must be int32 of shape (rows,)")
                _low_exponents_check(t.second_shape, t.shape[0])
                linalg_fn_field(a, t.key + ".exponents", MEMBER_I32, t.second_shape,
                                _copy_bytes(t.second, t.second_shape[0] * 4))
            continue
        if kind != _FMT_FLOAT32:
            # materialize, then pack the float32 words (`low_materialize` then `low_pack_admitted`)
            if t.there:
                var count = _packed_count(t.dtype, t.shape, t.second, t.second_shape, t.second_dtype)
                var words = _lent_call(a)[].made.room(count)
                _widened_there(lin, words, t.data, t.dtype, t.shape, t.second, 1)
                linalg_fn_pack_one(a, lin, words, MEMBER_F32, t.shape, fmt, t.key, t.key.copy(), t.key + ".exponents",
                                   True)
                continue
            var widened = _materialized(lin, t.data, t.dtype, t.shape, t.second, t.second_shape, t.second_dtype)
            linalg_fn_pack_one(a, lin, Int(widened.unsafe_ptr()), MEMBER_F32, t.shape, fmt, t.key, t.key.copy(),
                               t.key + ".exponents")
            _ = len(widened)  # read through its address above
            continue
        if fmt != _FMT_FLOAT32 and len(t.shape) == 2:
            linalg_fn_pack_one(a, lin, t.data, t.dtype, t.shape, fmt, t.key, t.key.copy(), t.key + ".exponents",
                               t.there)
        else:
            _copy_field(a, t.key.copy(), t.dtype, t.shape, t.data, t.there)


def _unpack(a: _IntP, q: _IntP) raises:
    """Op 28 `lowbit.unpack(weights, what, *, device)` (:344-355; `lowbit.materialize`, its second name, was deleted
    by lane w520-d1): the format of the dict
    (the field `format`), every tensor materialized to float32 (a float32 dict comes back as it is: copies), one
    field per key (an Int8Weight's exponents item is part of its weight, not a field). A list of unnamed items is not
    a dict: Python returns it unchanged with 'float32' (fields `weights_<i>`, copies). Python reads no `what` here."""
    var lin = linalg_fn_entry_ref(a, LINALG_FN_LIN)
    var tensors = linalg_fn_tensors(a)
    if a[LINALG_FN_CALL] == 0:
        _unpack_tensors(a, lin, tensors)
        return
    var call = LentCall(1)
    a[LINALG_FN_CALL] = Int(MutPointer(to=call))
    _unpack_tensors(a, lin, tensors)
    call.give(_results(a)[])


def _unpack_tensors(a: _IntP, lin: EntryRef, tensors: List[_Tensor]) raises:
    """`_unpack`'s walk over the dict, or the list: each tensor's field on the side its words lie."""
    if len(tensors) > 0 and not tensors[0].named:
        for i in range(len(tensors)):  # driver-loop: over the list's items (returned as given)
            ref t = tensors[i]
            _copy_field(a, _item_name(t, i), t.dtype, t.shape, t.data, t.there)
        linalg_fn_text(a, String("format"), _format_name(_FMT_FLOAT32))
        return
    var fmt = _formats(tensors)
    for i in range(len(tensors)):  # driver-loop: over named weights through one admitted provider
        ref t = tensors[i]
        if t.paired:
            continue
        linalg_fn_materialize(a, lin, t.data, t.dtype, t.shape, t.second, t.second_shape, t.second_dtype,
                              t.key.copy(), 1 if t.there else 0)
    linalg_fn_text(a, String("format"), _format_name(fmt))


@always_inline
def _low_integer_words(dtype: Int, packed: Int) -> Bool:
    """A weight's packed array given as its own dtype, or as int32 / int64 integers (lane w3-core: the old class took
    any integer array; R's integers are int32)."""
    return dtype == packed or dtype == MEMBER_I32 or dtype == MEMBER_I64


def _low_words(data: Int, dtype: Int, shape: List[Int], packed: Int, what: String) raises -> List[UInt8]:
    """The weight's packed words (`packed`: bfloat16 bits as uint16, or int8 codes): a copy when given in its packed
    dtype, else int32 / int64 integers converted once (row tasks, a value out of the packed range refused, never
    wrapped: core/member_convert.mojo), refused in the weight's words (lane w3-audit: was member_convert's output
    words 'ask int64 or float64')."""
    var item = 2 if packed == LINALG_FN_DT_BF16 else 1
    var count = linalg_fn_count(shape)
    if dtype == packed:
        return _copy_bytes(data, count * item)
    var words = List[UInt8](unsafe_uninit_length=max(count * item, 8))
    try:
        member_convert(data, dtype, shape[1], Int(words.unsafe_ptr()), MEMBER_U16 if item == 2 else LINALG_FN_DT_I8,
                       shape[0], shape[1], False)
    except e:
        raise Error("OverflowError: mojolearn.lowbit." + what + " holds a value outside the "
            + (String("uint16") if item == 2 else String("int8")) + " range (refused, never wrapped)")
    return words^


def _low_weight(a: _IntP, q: _IntP, kind: Int) raises:
    """Ops 29 `BF16Weight(bits)` / 30 `Int8Weight(codes, exponents)` (:302-318, `low_admit` :91-107): the weight's
    arrays admitted (2-D uint16 bits / 2-D int8 codes, int32 exponents of shape (rows,)), in the door's words; the
    fields of the object: `bits` (or `codes`, `exponents`), `shape`, `format`, `repr` (its `__repr__`)."""
    var shape = linalg_fn_shape(a, 0)
    var dtype = _dtype_at(q, 0)
    var there = _inputs_there(a, 0, 2)  # lane w910a: words on the device are copied there (the schema lends the packed dtypes)
    if kind == _FMT_BF16:
        if len(shape) != 2 or not _low_integer_words(dtype, LINALG_FN_DT_BF16):
            raise Error("TypeError: mojolearn.lowbit.BF16Weight: bits must be a 2-D uint16 array")
        if linalg_fn_count(shape) == 0:
            linalg_fn_empty_refuse(String("bits"), shape)
        if there != 0:
            _copy_field(a, String("bits"), LINALG_FN_DT_BF16, shape, a[LINALG_FN_IN0], True)
        else:
            linalg_fn_field(a, String("bits"), LINALG_FN_DT_BF16, shape,
                            _low_words(a[LINALG_FN_IN0], dtype, shape, LINALG_FN_DT_BF16, String("BF16Weight: bits")))
    else:
        if len(shape) != 2 or not _low_integer_words(dtype, LINALG_FN_DT_I8):
            raise Error("TypeError: mojolearn.lowbit.Int8Weight: codes must be a 2-D int8 array")
        if linalg_fn_count(shape) == 0:
            linalg_fn_empty_refuse(String("codes"), shape)
        var se = linalg_fn_shape(a, 1)
        if _dtype_at(q, 1) != MEMBER_I32:
            raise Error("TypeError: mojolearn.lowbit.Int8Weight: exponents must be int32 of shape (rows,)")
        _low_exponents_check(se, shape[0])
        if there & 1 != 0:
            _copy_field(a, String("codes"), LINALG_FN_DT_I8, shape, a[LINALG_FN_IN0], True)
        else:
            linalg_fn_field(a, String("codes"), LINALG_FN_DT_I8, shape,
                            _low_words(a[LINALG_FN_IN0], dtype, shape, LINALG_FN_DT_I8, String("Int8Weight: codes")))
        _copy_field(a, String("exponents"), MEMBER_I32, se, a[LINALG_FN_IN0 + 1], there & 2 != 0)
    var shape_words = List[UInt8](length=16, fill=UInt8(0))
    var sw = _I64P(unsafe_from_address=Int(shape_words.unsafe_ptr()))
    sw[0] = Int64(shape[0])
    sw[1] = Int64(shape[1])
    linalg_fn_field(a, String("shape"), MEMBER_I64, [2], shape_words^)
    linalg_fn_text(a, String("format"), _format_name(kind))
    var cls = String("BF16Weight") if kind == _FMT_BF16 else String("Int8Weight")
    linalg_fn_text(a, String("repr"), cls + "(shape=" + shape_text(shape) + ")")


# ---- the entry


# ---- A CALL GIVEN AN ARRAY WHERE IT LIES (lane w890, 2026-12-25; docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2)
#
# A call one of whose arrays has the schema's "device_read" and lies on the device runs the function's own admission above
# (its finite scan on the device, `_finite_words`) and then the `_*_lent` body here, in the place of the body that reads host
# words: the same kit operations on the same words in the same order, with the matrix copied from where it lies
# (`LinKit.lend`) and every array answer made in device memory (`LinKit.land`). What still comes to the host is what the
# algorithm decides by: a rank, a sign count, a status, a diagonal's zero test, a column order. The table's Cholesky,
# triangular solve, svdvals and R factor (host addresses) are the kit's `chol`, `trsm`, `svdvals` and `qr_r`: the same
# kernels on pool ids (x_decomp/resident_lent.mojo).


def _lent_call(a: _IntP) -> MutPointer[LentCall, MutUntrackedOrigin]:
    return MutPointer[LentCall, MutUntrackedOrigin](unsafe_from_address=a[LINALG_FN_CALL])


@always_inline
def _dtype_at(q: _IntP, which: Int) -> Int:
    """Input `which`'s dtype, wherever its words lie."""
    return q[LINALG_FN_DTYPE0 + which] & ~DEVICE_ARRAY_BIT


# THE PRODUCTS AND THE CONVERSIONS (lane w910): ops 0 and 4 .. 12 of a call given an array where it lies run the table
# operation they always run, told which of its addresses are device memory (LIN_OP_LENT, gemm/linalg_native.mojo WHERE THE
# WORDS OF A CALL LIE). `there` is that word: the outputs' bits first, then the inputs', in the operation's own order.


def _out_at(a: _IntP, which: Int, name: StaticString, dtype: Int, shape: List[Int], mut there: Int) raises -> Int:
    """Where output `which` is written: the buffer the call has for it (the caller's, or the core's kept one), else, in a
    call given an array on the device, the field `name` made in device memory (its bit of `there` set). An output of no
    element is a host field with no word: address 0, never written. An ordinary call pays its one test of the address."""
    var given = a[LINALG_FN_OUT0 + which]
    if given != 0:
        return given
    if a[LINALG_FN_CALL] == 0:
        _layout()
    var bytes = linalg_fn_count(shape) * member_dtype_bytes(dtype)
    if bytes == 0:
        linalg_fn_field(a, String(name), dtype, shape, List[UInt8](length=8, fill=UInt8(0)))
        return 0
    there |= 1 << which
    return _lent_call(a)[].made.make(String(name), dtype, shape, bytes, len(_results(a)[]))


def _matrix_out_at(a: _IntP, which: Int, name: StaticString, dtype: Int, rows: Int, cols: Int,
                   mut there: Int) raises -> Int:
    """`_out_at` of a (rows, cols) output, or of a (rows,) one (cols < 0): its shape is a list only where a field is made."""
    if a[LINALG_FN_OUT0 + which] != 0:
        return a[LINALG_FN_OUT0 + which]
    var shape: List[Int] = [rows]
    if cols >= 0:
        shape.append(cols)
    return _out_at(a, which, name, dtype, shape, there)


@always_inline
def _inputs_there(a: _IntP, first: Int, count: Int) -> Int:
    """Which of inputs `first` .. `first` + count - 1 lie on the device, a bit each from bit 0; 0 in an ordinary call."""
    if a[LINALG_FN_CALL] == 0:
        return 0
    return (_lent_call(a)[].there >> first) & ((1 << count) - 1)


def _lin_run(lin: EntryRef, op: Int, there: Int, addresses: List[Int], params: List[Int]) raises:
    """One operation of the linalg table, `there` saying which addresses are device memory (0: none, the plain call)."""
    if there == 0:
        _ = _lin_call(lin, op, addresses, params)
        return
    var words: List[Int] = [op, there]
    words.extend(params.copy())
    _ = _lin_call(lin, LIN_OP_LENT, addresses, words)


def _stack_lent(a: _IntP, lin: EntryRef, m: Int, n: Int, k: Int, op: Int, extents: List[Int], step_a: List[Int],
                step_b: List[Int], count: Int, one: Bool, rows_kept: Bool, cols_kept: Bool) raises:
    """matmul's product, or its stack of `count` (`_matmul_stack`'s broadcast words), of operands read where they lie, by the
    table operation the host operands take; `one`: the stack is one (count m) x k product. `rows_kept`, `cols_kept`: the
    product has its row axis and its column axis (a 1-D operand's added axis is dropped, as numpy drops it)."""
    var shape = extents.copy()
    if rows_kept:
        shape.append(m)
    if cols_kept:
        shape.append(n)
    var there = _inputs_there(a, 0, 2) << 1
    var dst = _out_at(a, 0, "product", MEMBER_F32, shape, there)
    var cells = count * m * n
    if cells == 0:
        return
    if k == 0:
        # the empty sum (contract section 8), written where the product is
        if there & 1 != 0:
            lent_fill(dst, cells, Float32(0.0))
        else:
            _zero_product(_F32P(unsafe_from_address=dst), count * m, n)
        return
    var addresses: List[Int] = [dst, a[LINALG_FN_IN0], a[LINALG_FN_IN0 + 1]]
    if one:
        var whole: List[Int] = [count * m, n, k, op]
        _lin_run(lin, LIN_OP_GEMM, there, addresses, whole)
        return
    var params: List[Int] = [m, n, k, op]
    params.extend(stack_axes_collapsed(extents, step_a, step_b))
    _lin_run(lin, LIN_OP_GEMM_STACK, there, addresses, params)


def _lent_matrix(a: _IntP, mut kit: LinKit, which: Int, item: Int, rows: Int, cols: Int) raises -> Int:
    """Matrix `item` of input `which` on the kit: copied from where it lies, or a host array's words borrowed."""
    var at = a[LINALG_FN_IN0 + which] + item * rows * cols * 4
    if _lent_call(a)[].lies(which):
        return kit.lend(at, rows, cols)
    return kit.borrow(at, rows, cols)


def _lent_field(a: _IntP, var name: String, batch: List[Int], rows: Int, cols: Int = -1) raises -> Int:
    """The device field `name` of shape batch + (rows,) or batch + (rows, cols): its address."""
    var shape = batch.copy()
    shape.append(rows)
    if cols >= 0:
        shape.append(cols)
    return _lent_call(a)[].make(_results(a)[], name^, shape)


def _qr_lent(a: _IntP, mode: Int, batch: List[Int], rows: Int, cols: Int, pivoting: Bool) raises:
    """`_qr_matrix` / `_qr_kit` / `_qr_tsqr` of each matrix."""
    var kk = min(rows, cols)
    var r_only = mode == _QR_R and not pivoting
    var r_rows = rows if (mode == _QR_FULL or mode == _QR_R) else kk
    var q_cols = rows if mode == _QR_FULL else kk
    var q_at = 0
    var tau_at = 0
    if mode == _QR_RAW:
        q_at = _lent_field(a, String("Q.0"), batch, rows, cols)
        tau_at = _lent_field(a, String("Q.1"), batch, kk)
        _qr_nest(a, String("Q"), 2)
    elif mode != _QR_R:
        q_at = _lent_field(a, String("Q"), batch, rows, q_cols)
    var r_at = _lent_field(a, String("R.0") if r_only else String("R"), batch, r_rows, cols)
    if r_only:
        _qr_nest(a, String("R"), 1)
    var tsqr = mode == _QR_ECONOMIC and not pivoting and _lin_tsqr_on(rows, cols)
    var pivots = List[UInt8]()
    for item in range(_items_of(batch)):  # driver-loop: over the stack's matrices (each factor is parallel in its tables)
        var kit = _kit(a)
        try:
            var x = _lent_matrix(a, kit, 0, item, rows, cols)
            var r_to = r_at + item * r_rows * cols * 4
            if tsqr:
                var r = kit.device_output(cols, cols)
                var owner = kit.tsqr(x, r)
                var signed = False
                var signs = 0
                try:
                    signs = kit.r_signs(r)
                    signed = True
                finally:
                    if not signed:
                        _tsqr_release(kit.entry, owner)
                var qm = kit.tsqr_apply(owner, signs, rows)
                kit.land(qm, q_at + item * rows * cols * 4)
                kit.land(r, r_to)
            elif r_only and rows >= cols:
                var r = kit.qr_r(x)
                var r_signs = _qr_diag_signs(kit, r, cols)
                var r_column = kit.reshape(r_signs, cols, 1)
                var signed = kit.ew(OP_MUL, r, r_column)
                kit.land(signed, r_to)
                if rows > cols:
                    lent_fill(r_to + cols * cols * 4, (rows - cols) * cols, Float32(0))
            else:
                if pivoting:
                    var order = kit.pivot_order(x)
                    var index = linalg_order_row(kit, order, cols)
                    x = kit.take_cols_m(x, index, cols)
                    linalg_order_bytes(order, cols, pivots)
                var tau = 0
                var h = kit.geqrf(x, tau)
                var r_cut = kit.triu(h, r_rows)
                if mode == _QR_RAW:
                    kit.land(h, q_at + item * rows * cols * 4)
                    kit.land(tau, tau_at + item * kk * 4)
                else:
                    var signs = _qr_diag_signs(kit, r_cut, kk)
                    if mode != _QR_R:
                        var factor = kit.orgqr(h, tau, q_cols)
                        var column_signs = _signs_to(kit, signs, kk, q_cols)
                        var turned = kit.ew(OP_MUL, factor, column_signs)
                        kit.land(turned, q_at + item * rows * q_cols * 4)
                    var row_signs = _signs_to(kit, signs, kk, r_rows)
                    var row_column = kit.reshape(row_signs, r_rows, 1)
                    r_cut = kit.ew(OP_MUL, r_cut, row_column)
                kit.land(r_cut, r_to)
        finally:
            kit.close()
    if pivoting:
        var shape = batch.copy()
        shape.append(cols)
        linalg_fn_field(a, String("P"), MEMBER_I32, shape, pivots^)


def _svd_there(
    mut kit: LinKit, x: Int, rows: Int, cols: Int, full: Bool, hermitian: Bool, mut u: Int, mut s: Int, mut vt: Int
) raises:
    """`_svd_kit` of a device matrix: the TSQR's R, its SVD and Q U_R stay on the device."""
    if hermitian or full or not _lin_tsqr_on(rows, cols):
        _svd_routes(kit, x, rows, cols, full, hermitian, u, s, vt)
        return
    var r = kit.device_output(cols, cols)
    var owner = kit.tsqr(x, r)
    var done = False
    var ur = 0
    try:
        ur = lin_svd_tall_run(kit, r, False, Float64(LINALG_FN_SVD_NULL_RTOL), s, vt)
        done = True
    finally:
        if not done:
            _tsqr_release(kit.entry, owner)
    u = kit.tsqr_apply(owner, ur, rows)


def _svd_own(mut kit: LinKit, x: Int, rows: Int, cols: Int, mut u: Int, mut s: Int, mut vt: Int) raises:
    """`_svd_kit`, thin, of a matrix the kit made: factored where it lies (lane w910a: a GPU's product came down and went up
    again)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _svd_kit(kit, kit.addr(x), rows, cols, False, False, u, s, vt)
    else:
        _svd_there(kit, x, rows, cols, False, False, u, s, vt)


def _svd_lent(
    a: _IntP, batch: List[Int], rows: Int, cols: Int, vectors: Bool, full: Bool, hermitian: Bool, var s_name: String
) raises:
    """`_svd_matrix` / `_svdvals_into` of each matrix."""
    var kk = min(rows, cols)
    var u_cols = rows if full else kk
    var v_rows = cols if full else kk
    var u_at = _lent_field(a, String("U"), batch, rows, u_cols) if vectors else 0
    var s_at = _lent_field(a, s_name^, batch, kk)
    var v_at = _lent_field(a, String("Vh"), batch, v_rows, cols) if vectors else 0
    for item in range(_items_of(batch)):  # driver-loop: over the stack's matrices (each factor is parallel in its table)
        var kit = _kit(a)
        try:
            var x = _lent_matrix(a, kit, 0, item, rows, cols)
            var s = 0
            if not vectors and not hermitian:
                s = kit.svdvals(x)
            else:
                var u = 0
                var vt = 0
                _svd_there(kit, x, rows, cols, full, hermitian, u, s, vt)
                if vectors:
                    _svd_flip(kit, u, vt, kk)
                    kit.land(u, u_at + item * rows * u_cols * 4)
                    kit.land(vt, v_at + item * v_rows * cols * 4)
            kit.land(s, s_at + item * kk * 4)
        finally:
            kit.close()


def _eigh_lent(
    a: _IntP, n: Int, given_m: Int, given_first: Int, by_value: Bool, vlo: Float32, vhi: Float32, uplo: Int, itype: Int,
    eigvals_only: Bool, items: Int, out_batch: List[Int], abatch: List[Int], bbatch: List[Int],
) raises:
    """`_eigh`'s solves, past its admission: `itype` 0 the standard problem, 1 to 3 the generalized one (`_eigh_factors`,
    `_eigh_reduced` and `_eigh_turned_back` on the device). subset_by_value counts each matrix's values on the device."""
    var m = given_m
    var w_at = 0
    var v_at = 0
    var triangle = XD_PART_SYM_LOWER if uplo == 1 else XD_PART_SYM_UPPER
    var held = _kit(a)  # the factors of b, kept for the stack
    try:
        var factors = List[Int]()
        if itype != 0:
            for k in range(_items_of(bbatch)):  # driver-loop: over b's matrices (each factor is parallel inside its table)
                var b = _lent_matrix(a, held, 1, k, n, n)
                var whole = held.part(b, triangle)
                var info = 0
                var l = held.chol(whole, info)
                if info != 0:
                    raise Error("LinAlgError: The leading minor of order " + String(info) + " of B is not positive definite. "
                        + "The factorization of B could not be completed and no eigenvalues or eigenvectors were computed.")
                factors.append(held.device(l))
        for item in range(items):  # driver-loop: over the stack's matrices (each solve is parallel inside the kit)
            var kit = _kit(a)
            try:
                var x = _lent_matrix(a, kit, 0, _bcast_index(item, out_batch, abatch), n, n)
                var l = 0
                var code = uplo
                if itype != 0:
                    l = kit.add(-1, n, n, factors[_bcast_index(item, out_batch, bbatch)])
                    var s = kit.part(x, triangle)
                    if itype == 1:
                        var half = kit.trsm(l, s, True, False)
                        var turned = kit.transpose(half)
                        x = kit.trsm(l, turned, True, False)
                    else:
                        var right = kit.mm(s, l)
                        x = kit.mm(l, right, ta=True)
                    if not kit.finite(x):
                        raise Error("LinAlgError: eigh: the reduction of the generalized problem by b's Cholesky factor "
                            + "passes float32's range; scale a or b")
                    code = 1
                var v = 0
                var w = kit.eigh(x, code, v)
                var first = given_first
                if by_value:
                    var low = kit.constant(vlo)
                    var below = kit.ew(OP_LE, w, low)
                    first = Int(kit.total_word(below))
                    var high = kit.constant(vhi)
                    var within = kit.ew(OP_LE, w, high)
                    var found = max(Int(kit.total_word(within)) - first, 0)
                    if item == 0:
                        m = found
                    elif found != m:
                        raise Error("ValueError: all input arrays must have the same shape")
                if item == 0:
                    w_at = _lent_field(a, String("w"), out_batch, m)
                    if not eigvals_only:
                        v_at = _lent_field(a, String("v"), out_batch, n, m)
                if m > 0:
                    var values = kit.take_cols(w, first, first + m) if m < n else w
                    kit.land(values, w_at + item * m * 4)
                    if not eigvals_only:
                        var y = kit.take_cols(v, first, first + m) if m < n else v
                        if itype != 0:
                            var back = 0
                            if itype == 3:
                                back = kit.mm(l, y)
                            else:
                                back = kit.trsm(l, y, True, True)
                            var signs = kit.absmax_signs(back, True)
                            y = kit.ew(OP_MUL, back, signs)
                        kit.land(y, v_at + item * n * m * 4)
            finally:
                kit.close()
    finally:
        held.close()


def _solve_triangular_lent(
    a: _IntP, n: Int, nrhs: Int, lower: Bool, trans: Bool, unit: Bool, items: Int, out_batch: List[Int],
    a_batch: List[Int], b_batch: List[Int], core: List[Int],
) raises:
    """`_solve_triangular`'s solves; the diagonal (n words) comes to the host for its exact-zero test."""
    var shape = out_batch.copy()
    shape.extend(core.copy())
    var x_at = _lent_call(a)[].make(_results(a)[], String("x"), shape)
    for m in range(items if n * nrhs > 0 else 0):  # driver-loop: over the broadcast stack's items (each solve is parallel)
        var kit = _kit(a)
        try:
            var t = _lent_matrix(a, kit, 0, _bcast_index(m, out_batch, a_batch), n, n)
            if not unit:
                var diagonal = kit.strided(t, n, n + 1)
                var words = kit.ptr(diagonal)
                for i in range(n):  # small-loop(the diagonal: n words, trtrs' singularity refusal, once per item)
                    if words[i] == Float32(0.0):
                        raise Error("LinAlgError: singular matrix: resolution failed at diagonal " + String(i))
            var b = _lent_matrix(a, kit, 1, _bcast_index(m, out_batch, b_batch), n, nrhs)
            var x = kit.trsm(t, b, lower, trans, unit)
            kit.land(x, x_at + m * n * nrhs * 4)
        finally:
            kit.close()


def _cholesky_lent(a: _IntP, lower: Bool, batch: Int, n: Int, out_shape: List[Int]) raises:
    """`_cholesky_into`'s factors."""
    var c_at = _lent_call(a)[].make(_results(a)[], String("c"), out_shape)
    for m in range(batch if n > 0 else 0):  # driver-loop: over the stack's matrices (each factor is parallel in its table)
        var kit = _kit(a)
        try:
            var x = _lent_matrix(a, kit, 0, m, n, n)
            var whole = kit.part(x, XD_PART_SYM_LOWER if lower else XD_PART_SYM_UPPER)
            var info = 0
            var c = kit.chol(whole, info)
            if info != 0:
                raise Error("LinAlgError: " + String(info) + "-th leading minor of the array is not positive definite")
            if not lower:
                c = kit.transpose(c)
            kit.land(c, c_at + m * n * n * 4)
        finally:
            kit.close()


def _cho_solve_lent(
    a: _IntP, n: Int, nrhs: Int, lower: Bool, items: Int, out_batch: List[Int], c_batch: List[Int], b_batch: List[Int],
    out_shape: List[Int],
) raises:
    """`_cho_solve`'s solves."""
    var x_at = _lent_call(a)[].make(_results(a)[], String("x"), out_shape)
    for m in range(items if n * nrhs > 0 else 0):  # driver-loop: over the broadcast stack's items (each solve is parallel)
        var kit = _kit(a)
        try:
            var l = _lent_matrix(a, kit, 0, _bcast_index(m, out_batch, c_batch), n, n)
            if not lower:
                l = kit.transpose(l)
            var b = _lent_matrix(a, kit, 1, _bcast_index(m, out_batch, b_batch), n, nrhs)
            var x = kit.cho_solve(l, b)
            kit.land(x, x_at + m * n * nrhs * 4)
        finally:
            kit.close()


def _pinv_lent(
    a: _IntP, m: Int, n: Int, atol: Float32, rtol: Float32, want_rank: Bool, batch: List[Int], items: Int
) raises:
    """`_pinv`'s matrices; the rank, a count SciPy answers as an integer, is a host field."""
    var b_at = _lent_field(a, String("B"), batch, n, m)
    var ranks = List[UInt8](length=max(items * 8, 8), fill=UInt8(0))
    var rank_at = _I64P(unsafe_from_address=Int(ranks.unsafe_ptr()))
    for item in range(items):  # driver-loop: over the stack's matrices (each factor is parallel in its table)
        var kit = _kit(a)
        try:
            var x = _lent_matrix(a, kit, 0, item, m, n)
            var u = 0
            var s = 0
            var vt = 0
            _svd_there(kit, x, m, n, False, False, u, s, vt)
            var cut = pinv_cutoff(kit.word(s), atol, rtol)
            var zero = kit.shared_zero()
            var kept = kit.ew(OP_SELECT, s, s, zero, scalar=Float64(cut))
            if want_rank:
                var counted = kit.norm(kept, 1, kit.n(s), 1, NORM_NONZERO)
                rank_at[item] = Int64(Int(kit.word(counted)))
            var w = kit.ew(OP_RECIP, kept)
            var scaled = kit.ew(OP_MUL, u, w)
            var b = kit.mm(vt, scaled, ta=True, tb=True)
            kit.land(b, b_at + item * m * n * 4)
        finally:
            kit.close()
    if want_rank:
        linalg_fn_field(a, String("rank"), MEMBER_I64, batch, ranks^)


def _norm_lent(
    a: _IntP, mut kit: LinKit, shape: List[Int], outer: Int, length: Int, inner: Int, kind: Int, p: Float32
) raises:
    """One reduction of the whole array: the field `norm` of `shape`."""
    var x = _lent_matrix(a, kit, 0, 0, 1, outer * length * inner)
    var made = kit.norm(x, outer, length, inner, kind, p)
    kit.land(made, _lent_call(a)[].make(_results(a)[], String("norm"), shape))


def _matrix_norm_lent(
    a: _IntP, mut kit: LinKit, shape: List[Int], order: List[Int], moved: Bool, stack: Int, rows: Int, cols: Int,
    ord_form: Int, ordv: Float64, out_shape: List[Int],
) raises:
    """`_norm`'s matrix orders: the two axes moved last on the device when they are not (`_permute_axes`' move), then
    `matrix_norms_there`."""
    var x = _lent_matrix(a, kit, 0, 0, 1, stack * rows * cols)
    if moved:
        var nd = len(shape)
        var stride = List[Int](length=nd, fill=1)
        for axis in range(nd - 2, -1, -1):  # small-loop(the array's axes: at most 8)
            stride[axis] = stride[axis + 1] * shape[axis + 1]
        var extents = List[Int](capacity=nd)
        var strides = List[Int](capacity=nd)
        for t in range(nd):  # small-loop(the array's axes)
            extents.append(shape[order[t]])
            strides.append(stride[order[t]])
        x = kit.permute(x, extents, strides)
    var made = matrix_norms_there(kit, x, stack, rows, cols, ord_form, ordv)
    kit.land(made, _lent_call(a)[].make(_results(a)[], String("norm"), out_shape))


def _polar_lent(a: _IntP, right: Bool, rows: Int, cols: Int, batch: List[Int], items: Int) raises:
    """`_polar`'s matrices."""
    var side = cols if right else rows
    var u_at = _lent_field(a, String("u"), batch, rows, cols)
    var p_at = _lent_field(a, String("p"), batch, side, side)
    for item in range(items):  # driver-loop: over the stack's matrices (each factor is parallel in its table)
        var kit = _kit(a)
        try:
            var x = _lent_matrix(a, kit, 0, item, rows, cols)
            var w = 0
            var s = 0
            var vt = 0
            _svd_there(kit, x, rows, cols, False, False, w, s, vt)
            var u = kit.mm(w, vt)
            var p = 0
            if right:
                var v = kit.transpose(vt)
                var vs = kit.ew(OP_MUL, v, s)
                p = kit.mm(vs, vt)
            else:
                var ws = kit.ew(OP_MUL, w, s)
                p = kit.mm(ws, w, tb=True)
            kit.land(u, u_at + item * rows * cols * 4)
            kit.land(p, p_at + item * side * side * 4)
        finally:
            kit.close()


def _basis_lent(a: _IntP, null: Bool, rcond: Float64, rows: Int, cols: Int, batch: List[Int], items: Int) raises:
    """`_basis`' matrices."""
    var length = cols if null else rows
    var kk = min(rows, cols)
    var width = 0
    var q_at = 0
    for item in range(items):  # driver-loop: over the stack's matrices (each factor is parallel in its table)
        var kit = _kit(a)
        try:
            var x = _lent_matrix(a, kit, 0, item, rows, cols)
            var u = 0
            var s = 0
            var vt = 0
            _svd_there(kit, x, rows, cols, null and rows < cols, False, u, s, vt)
            var num = kit.rank_above(s, kk, rcond)
            if rcond < 0.0 and num > 0:
                num = kk  # SciPy's s > tol with a negative tol: every value, the zeros too
            var found = cols - num if null else num
            if item == 0:
                width = found
                q_at = _lent_field(a, String("Q"), batch, length, width)
            elif found != width:
                raise Error("ValueError: all input arrays must have the same shape")
            if width > 0:
                var basis = 0
                if null:
                    var v = kit.transpose(vt)
                    basis = kit.take_cols(v, num, cols) if num > 0 else v
                else:
                    basis = kit.take_cols(u, 0, num) if num < kit.c(u) else u
                var signs = kit.absmax_signs(basis, True)
                var signed = kit.ew(OP_MUL, basis, signs)
                kit.land(signed, q_at + item * length * width * 4)
        finally:
            kit.close()


def _procrustes_lent(
    a: _IntP, m: Int, n: Int, items: Int, out_batch: List[Int], a_batch: List[Int], b_batch: List[Int]
) raises:
    """`_procrustes`' items (m, n >= 1: one of the arrays lies on the device, and both have its extents)."""
    var r_at = _lent_field(a, String("R"), out_batch, n, n)
    var s_at = _lent_call(a)[].make(_results(a)[], String("scale"), out_batch)
    for item in range(items):  # driver-loop: over the broadcast stack's items (each factor is parallel in its table)
        var kit = _kit(a)
        try:
            var am = _lent_matrix(a, kit, 0, _bcast_index(item, out_batch, a_batch), m, n)
            var bm = _lent_matrix(a, kit, 1, _bcast_index(item, out_batch, b_batch), m, n)
            var product = kit.mm(am, bm, ta=True)
            var u = 0
            var w = 0
            var vt = 0
            _svd_there(kit, product, n, n, False, False, u, w, vt)
            var rot = kit.mm(u, vt)
            kit.land(rot, r_at + item * n * n * 4)
            var scale = kit.norm(w, 1, kit.n(w), 1, NORM_SUMABS)
            kit.land(scale, s_at + item * 4)
        finally:
            kit.close()


def _serve_lent(operation: Int, a: _IntP, q: _IntP, f: _F64P, there: Int, action: Int) raises:
    """One operation given an array where it lies: its context lent, its admission, its `_*_lent` body, its fields.
    `action`: the request's word LINALG_FN_ACTION."""
    var call = LentCall(there)
    a[LINALG_FN_CALL] = Int(MutPointer(to=call))
    if operation == LINALG_FN_MATMUL:
        _matmul(a, q)
    elif operation == LINALG_FN_TO_BF16:
        _to_bf16(a, q)
    elif operation == LINALG_FN_FROM_BF16:
        _widen(a, String("bits"), String("values"), String(""))
    elif operation == LINALG_FN_QUANTIZE_INT8:
        _quantize_int8(a, q)
    elif operation == LINALG_FN_DEQUANTIZE_INT8:
        _dequantize_int8(a, q)
    elif operation == LINALG_FN_MATMUL_BF16:
        _matmul_bf16(a, q)
    elif operation == LINALG_FN_MATMUL_INT8:
        _matmul_int8(a, q)
    elif operation == LINALG_FN_QUANTIZE_INT15:
        _quantize_int15(a, q)
    elif operation == LINALG_FN_DEQUANTIZE_INT15:
        _dequantize_int15(a, q)
    elif operation == LINALG_FN_MATMUL_INT15:
        _matmul_int15(a, q)
    elif operation == LINALG_FN_QR:
        _qr(a, q)
    elif operation == LINALG_FN_EIGH or operation == LINALG_FN_EIGVALSH:
        _eigh(a, q, f, operation == LINALG_FN_EIGVALSH)
    elif operation == LINALG_FN_SVDVALS:
        _svdvals(a, q)
    elif operation == LINALG_FN_SVD:
        _svd(a, q)
    elif operation == LINALG_FN_SOLVE_TRIANGULAR:
        _solve_triangular(a, q)
    elif operation == LINALG_FN_CHOLESKY or operation == LINALG_FN_CHO_FACTOR:
        _cholesky_into(a, q, operation == LINALG_FN_CHO_FACTOR)
    elif operation == LINALG_FN_CHO_SOLVE:
        _cho_solve(a, q)
    elif operation == LINALG_FN_PINV:
        _pinv(a, q, f)
    elif operation == LINALG_FN_NORM:
        _norm(a, q, f)
    elif operation == LINALG_FN_POLAR:
        _polar(a, q)
    elif operation == LINALG_FN_ORTHOGONAL_PROCRUSTES:
        _procrustes(a, q)
    elif operation == LINALG_FN_NULL_SPACE or operation == LINALG_FN_ORTH:
        _basis(a, q, f, operation == LINALG_FN_NULL_SPACE)
    elif operation == LINALG_FN_PROCRUSTES:
        _spatial_procrustes(a)
    elif operation == LINALG_FN_EXPM:
        _expm(a, q)
    elif operation == LINALG_FN_EXPM_MULTIPLY:
        _expm_multiply(a, q, f, action)
    elif operation == LINALG_FN_WIDEN_BF16:
        _widen(a, String("bits"), String("values"), String("mojolearn.linalg.from_bf16"))
    elif operation == LINALG_FN_WIDEN_F16:
        _widen_f16(a)
    elif operation == LINALG_FN_PACK_ONE:
        _pack_one(a, q)
    elif operation == LINALG_FN_MATERIALIZE_ONE:
        _materialize_one(a, q)
    elif operation == LINALG_FN_IS_PACKED:
        _scalar_out(a, LINALG_FN_OUT0, 1 if _kind_of(_dtype_at(q, 0)) != _FMT_FLOAT32 else 0)
    elif operation == LINALG_FN_BF16_WEIGHT:
        _low_weight(a, q, _FMT_BF16)
    elif operation == LINALG_FN_INT8_WEIGHT:
        _low_weight(a, q, _FMT_INT8)
    elif operation >= LINALG_FN_TO_MXFP8 and operation <= LINALG_FN_FROM_MXFP4:
        _mx(operation, a, q)
    else:
        raise Error("RuntimeError: linalg function " + String(operation) + " reads no array on the device")
    call.give(_results(a)[])


def linalg_fn_own_words(aa: Int, pp: Int, mut own: List[Int], mut fields: List[ResultArray]):
    """The entry's OWN copy of the request's address words (lane W2-CORE; lane GENFIX moved it here so the fast BF16
    entry read the same request; that entry was removed with linalg_fast by lane w641, 2026-12-23, and its kernels
    serve this entry's ops 4, 5 and 8 in the fast Apple library): `own` (LINALG_FN_ADDRESSES words, filled by the
    caller) gets the request's words, slot 13 the address of the caller's `fields` (the RESULT fields the ops
    append), slots 15 + j the address of input j's [rank, extents] words inside the request's ints (16 + 9 j: its
    rank_pack / extents_pack, N9's block form), 0 for an input not given. The caller keeps `own` and `fields` alive
    past its last op (names them after it). Once per call: 24 words and six rank compares."""
    var src = _IntP(unsafe_from_address=aa)
    for k in range(LINALG_FN_ADDRESSES):  # small-loop(the request's address words, once per call)
        own[k] = src[k]
    own[LINALG_FN_RESULTS] = Int(MutPointer(to=fields))
    var words = _IntP(unsafe_from_address=pp)
    for j in range(6):  # small-loop(the six input slots)
        var block = LINALG_FN_SHAPE_INT0 + 9 * j
        var rank = words[block]
        var given = rank > 0 or (rank == 0 and src[LINALG_FN_IN0 + j] != 0)
        own[LINALG_FN_SHAPE0 + j] = pp + 8 * block if given else 0


def linalg_fn_mint(mut fields: List[ResultArray]) raises -> Int:
    """The RESULT word of a call: the handle of the fields its ops appended (moved, never copied), 0 when none."""
    if len(fields) == 0:
        return 0
    var minted = List[ResultArray]()
    swap(minted, fields)
    return result_mint(-1, minted^)


def linalg_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != LINALG_FN_ADDRESSES or np != LINALG_FN_INTS or nf != LINALG_FN_FLOATS
                or not aa or not pp or not ff or not result):
            _layout()
        if operation < 0 or operation >= LINALG_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown linalg function " + String(operation))
        # THE ENTRY MINTS ITS RESULT (lane W2-CORE: audit-p3-f3b SN2, the ONE form; F3a's "the call lends its RESULT
        # list at address 13" is gone): this entry's OWN copy of the address words (the precedent of
        # core/graph_fn_entry.mojo, core/fn_entry_kit.mojo `fn_own_addresses`) with slot 13 = its own field list and
        # slots 15 + j = the address of input j's [rank, extents] words inside the request's ints (16 + 9 j: its
        # rank_pack / extents_pack, N9's block form), 0 for an input not given; every op below reads them as before.
        # Once per call: 24 words copied (linalg_fn_own_words). lane w641: `_over_stack` points input 0's address and
        # shape words at each matrix of a stack in turn and restores them: these words are this call's own
        var own = List[Int](length=LINALG_FN_OWN_WORDS, fill=0)
        var fields = List[ResultArray]()
        linalg_fn_own_words(aa, pp, own, fields)
        var a = _IntP(unsafe_from_address=Int(own.unsafe_ptr()))
        var q = _IntP(unsafe_from_address=pp)
        var f = _F64P(unsafe_from_address=ff)
        var there = lent_inputs(q[LINALG_FN_DTYPE0], q[LINALG_FN_DTYPE0 + 1], a[LINALG_FN_IN0], a[LINALG_FN_IN0 + 1])
        # lane w910: inputs 2 to 5, the parts of a quantized operand (matmul_int8, dequantize_int15, matmul_int15)
        there |= lent_inputs(q[LINALG_FN_DTYPE0 + 2], q[LINALG_FN_DTYPE0 + 3], a[LINALG_FN_IN0 + 2],
                             a[LINALG_FN_IN0 + 3]) << 2
        there |= lent_inputs(q[LINALG_FN_DTYPE0 + 4], q[LINALG_FN_DTYPE0 + 5], a[LINALG_FN_IN0 + 4],
                             a[LINALG_FN_IN0 + 5]) << 4
        if there != 0:
            _serve_lent(operation, a, q, f, there, _IntP(unsafe_from_address=aa)[LINALG_FN_ACTION])
        elif operation == LINALG_FN_MATMUL:
            _matmul(a, q)
        elif operation == LINALG_FN_PROFILE_OP:
            _profile(a, linalg_fn_entry_ref(a, LINALG_FN_LIN))
            # lane w641 (T3, decision D5): the removed linalg_fast.has_bf16 (op 21, retired) is this field: 1 where the
            # fast Apple library's BF16 kernels serve to_bf16 / from_bf16 / matmul_bf16 (the route row's capability)
            linalg_fn_int(a, String("has_bf16"), 1 if (q[LINALG_FN_CAPS] & LINALG_FN_CAP_BF16) != 0 else 0)
        elif operation == LINALG_FN_REQUIRE_IDENTICAL:
            linalg_fn_require_identical(linalg_fn_entry_ref(a, LINALG_FN_LIN))
        elif operation == LINALG_FN_TO_BF16:
            _to_bf16(a, q)
        elif operation == LINALG_FN_FROM_BF16:
            _widen(a, String("bits"), String("values"), String(""))
        elif operation == LINALG_FN_QUANTIZE_INT8:
            _quantize_int8(a, q)
        elif operation == LINALG_FN_DEQUANTIZE_INT8:
            _dequantize_int8(a, q)
        elif operation == LINALG_FN_MATMUL_BF16:
            _matmul_bf16(a, q)
        elif operation == LINALG_FN_MATMUL_INT8:
            _matmul_int8(a, q)
        elif operation == LINALG_FN_QUANTIZE_INT15:
            _quantize_int15(a, q)
        elif operation == LINALG_FN_DEQUANTIZE_INT15:
            _dequantize_int15(a, q)
        elif operation == LINALG_FN_MATMUL_INT15:
            _matmul_int15(a, q)
        elif operation == LINALG_FN_QR:
            _qr(a, q)
        elif operation == LINALG_FN_EIGH or operation == LINALG_FN_EIGVALSH:
            _eigh(a, q, f, operation == LINALG_FN_EIGVALSH)
        elif operation == LINALG_FN_SVDVALS:
            _svdvals(a, q)
        elif operation == LINALG_FN_SVD:
            _svd(a, q)
        elif operation == LINALG_FN_EXPM:
            _expm(a, q)
        elif operation == LINALG_FN_EXPM_MULTIPLY:
            _expm_multiply(a, q, f, _IntP(unsafe_from_address=aa)[LINALG_FN_ACTION])
        # TOMBSTONE: LINALG_FAST_MODULE (removed API, decision D5 of docs/plans/SCIPY_NUMPY_ALIGNMENT_2026-12-21.md)
        # deleted 2026-12-23 by lane w641; code recoverable at 6e3cb34ef2: op 21 linalg_fast.has_bf16 (now
        # linalg.profile's field has_bf16, above); retired, the number not reused. Restore: docs/TOMBSTONES.md.
        elif operation == LINALG_FN_WIDEN_BF16:
            _widen(a, String("bits"), String("values"), String("mojolearn.linalg.from_bf16"))
        elif operation == LINALG_FN_PACK_ONE:
            _pack_one(a, q)
        elif operation == LINALG_FN_MATERIALIZE_ONE:
            _materialize_one(a, q)
        elif operation == LINALG_FN_IS_PACKED:
            _scalar_out(a, LINALG_FN_OUT0, 1 if _kind_of(q[LINALG_FN_DTYPE0]) != _FMT_FLOAT32 else 0)
        elif operation == LINALG_FN_FORMAT_OF:
            _format_of(a, q)
        elif operation == LINALG_FN_PACK:
            _pack(a, q)
        elif operation == LINALG_FN_UNPACK:
            _unpack(a, q)
        elif operation == LINALG_FN_BF16_WEIGHT:
            _low_weight(a, q, _FMT_BF16)
        elif operation == LINALG_FN_WIDEN_F16:
            _widen_f16(a)
        elif operation == LINALG_FN_INT8_WEIGHT:
            _low_weight(a, q, _FMT_INT8)
        elif operation == LINALG_FN_SOLVE_TRIANGULAR:
            _solve_triangular(a, q)
        elif operation == LINALG_FN_CHOLESKY:
            _cholesky_into(a, q, False)
        elif operation == LINALG_FN_CHO_FACTOR:
            _cholesky_into(a, q, True)
        elif operation == LINALG_FN_CHO_SOLVE:
            _cho_solve(a, q)
        elif operation == LINALG_FN_PINV:
            _pinv(a, q, f)
        elif operation == LINALG_FN_NORM:
            _norm(a, q, f)
        elif operation == LINALG_FN_POLAR:
            _polar(a, q)
        elif operation == LINALG_FN_ORTHOGONAL_PROCRUSTES:
            _procrustes(a, q)
        elif operation == LINALG_FN_NULL_SPACE or operation == LINALG_FN_ORTH:
            _basis(a, q, f, operation == LINALG_FN_NULL_SPACE)
        elif operation == LINALG_FN_PROCRUSTES:
            _spatial_procrustes(a)
        elif operation >= LINALG_FN_TO_MXFP8 and operation <= LINALG_FN_FROM_MXFP4:
            _mx(operation, a, q)
        else:
            # 19 and 20, the retired linalg_fast.matmul_fused / has_fused (no schema row routes them)
            raise Error("RuntimeError: unknown linalg function " + String(operation))
        # the RESULT word: the handle of the fields this call appended (moved, never copied), 0 when none
        var handle = linalg_fn_mint(fields)
        _ = len(fields)  # appended through `own[13]` by the ops above
        _ = len(own)  # read through `a` by every op above
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = handle
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
