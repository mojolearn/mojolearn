# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""RUN half of `providers/python/autograd_ops_frontend_pyapi.mojo` (wave 8 run
split): the session operation codes and the metadata append helper (the name
table is deleted, lane w642b: no reader). Typed Mojo only: no Python import."""


# Session operation codes (row N089, lesson 12): the operation name is looked up
# once per call in one native table built at first use, and the dispatch below
# compares integers. The codes are private to this file (the public entry still
# takes the operation name); 0 = unknown.  Dispatch only, no arithmetic.
comptime _SOP_PROGRAM_PUBLIC = 1
comptime _SOP_PROGRAM_INIT = 2
comptime _SOP_ENTER = 3
comptime _SOP_FREE_PROGRAM = 4
comptime _SOP_CLOSE = 5
comptime _SOP_EXIT = 6
comptime _SOP_PROFILE_RESET = 7
comptime _SOP_PROFILE_REPORT = 8
comptime _SOP_LOAD_PARTITIONED = 9
comptime _SOP_LOAD_DISTRIBUTED = 10
comptime _SOP_PROGRAM_RUN = 11
comptime _SOP_FIT = 12
comptime _SOP_FIT_IF = 13
comptime _SOP_GRADIENT_REPORT = 14
comptime _SOP_EXECUTION_PROFILE_BEGIN = 15
comptime _SOP_EXECUTION_PROFILE_END = 16
comptime _SOP_SAVE_CONTROL = 17
comptime _SOP_LOAD_CONTROL = 18
comptime _SOP_SAVE_PROGRAM = 19
comptime _SOP_LOAD_WEIGHTS = 20
comptime _SOP_TENSOR = 21
comptime _SOP_IDS = 22
comptime _SOP_SHAPE = 23
comptime _SOP_NUMPY = 24
comptime _SOP_GRAD = 25
comptime _SOP_SCALAR = 26
comptime _SOP_CAPTURE = 27
comptime _SOP_LOAD_PROGRAM = 28
comptime _SOP_SAVE_STATE = 29
comptime _SOP_LOAD_STATE = 30
comptime _SOP_RESET = 31
comptime _SOP_FREE = 32
comptime _SOP_BACKWARD = 33
comptime _SOP_GRAD_TENSOR = 34
comptime _SOP_VJP = 35
comptime _SOP_HVP = 36
comptime _SOP_JVP = 37
comptime _SOP_ZERO_GRAD = 38
comptime _SOP_OPTIMIZER = 39
comptime _SOP_STEP = 40
comptime _SOP_SCHEDULER_STEP = 41
comptime _SOP_LEARNING_RATE = 42
comptime _SOP_OPTIMIZER_STATE = 43
comptime _SOP_LOAD_OPTIMIZER_STATE = 44
comptime _SOP_COPY = 45
comptime _SOP_DETACH = 46
comptime _SOP_MATMUL = 47
comptime _SOP_ADD = 48
comptime _SOP_SUB = 49
comptime _SOP_MUL = 50
comptime _SOP_DIV = 51
comptime _SOP_RELU = 52
comptime _SOP_SIGMOID = 53
comptime _SOP_TANH = 54
comptime _SOP_EXP = 55
comptime _SOP_LOG = 56
comptime _SOP_SQRT = 57
comptime _SOP_ERF = 58
comptime _SOP_SOFTPLUS = 59
comptime _SOP_SILU = 60
comptime _SOP_HARD_SWISH = 61
comptime _SOP_ABS = 62
comptime _SOP_FLOOR = 63
comptime _SOP_CEIL = 64
comptime _SOP_ROUND = 65
comptime _SOP_SIN = 66
comptime _SOP_COS = 67
comptime _SOP_SIGN = 68
comptime _SOP_RECIPROCAL = 69
comptime _SOP_POW = 70
comptime _SOP_MINIMUM = 71
comptime _SOP_MAXIMUM = 72
comptime _SOP_WHERE = 73
comptime _SOP_FULL = 74
comptime _SOP_EXPAND = 75
comptime _SOP_SCALE = 76
comptime _SOP_LEAKY_RELU = 77
comptime _SOP_ELU = 78
# TOMBSTONE: _SOP_POW_SCALAR = 79 (Session.pow_scalar) deleted 2026-12-23 by lane w647: pow takes a number exponent;
# query 79 retired
comptime _SOP_HARD_SIGMOID = 80
comptime _SOP_TRANSPOSE = 81
comptime _SOP_PERMUTE = 82
comptime _SOP_RESHAPE = 83
comptime _SOP_FLATTEN = 84
comptime _SOP_SQUEEZE = 85
comptime _SOP_UNSQUEEZE = 86
comptime _SOP_SUM = 87
comptime _SOP_MEAN = 88
comptime _SOP_MAX = 89
comptime _SOP_ANY = 90
comptime _SOP_ALL = 91
comptime _SOP_SOFTMAX = 92
comptime _SOP_LOG_SOFTMAX = 93
comptime _SOP_CONCAT = 94
comptime _SOP_SPLIT = 95
comptime _SOP_EMBEDDING = 96
comptime _SOP_TAKE = 97
comptime _SOP_CONV2D = 98
comptime _SOP_LINEAR = 99
comptime _SOP_MAX_POOL2D = 100
comptime _SOP_AVG_POOL2D = 101
comptime _SOP_GELU = 102
# TOMBSTONE: _SOP_CLIP = 103 (Session.clip) deleted 2026-12-21 by lane w642b: clamp is the one name; query 103 retired
comptime _SOP_EQUAL = 104
comptime _SOP_NOT_EQUAL = 105
comptime _SOP_GREATER = 106
comptime _SOP_GREATER_EQUAL = 107
comptime _SOP_LESS = 108
comptime _SOP_LESS_EQUAL = 109
comptime _SOP_LOGICAL_NOT = 110
comptime _SOP_LOGICAL_AND = 111
comptime _SOP_LOGICAL_OR = 112
comptime _SOP_ARGMAX = 113
comptime _SOP_PAD = 114
comptime _SOP_CUMSUM = 115
comptime _SOP_INDEX = 116
comptime _SOP_LAYER_NORM = 117
comptime _SOP_TRANSFORMER_SOFTMAX = 118
comptime _SOP_TRANSFORMER_LINEAR = 119
comptime _SOP_RMS_NORM = 120
comptime _SOP_ROTARY = 121
comptime _SOP_DROPOUT = 122
comptime _SOP_PERMUTATION = 123
# TOMBSTONE: _SOP_GATHER_ROWS = 124 (Session.gather_rows) deleted 2026-12-23 by lane w647: index_select is the one
# gather; query 124 retired
comptime _SOP_MSE = 125
comptime _SOP_MAE = 126
comptime _SOP_HUBER = 127
# TOMBSTONE: _SOP_BCE_WITH_LOGITS = 128 (Session.bce_with_logits) deleted 2026-12-21 by lane w642b:
# binary_cross_entropy_with_logits is the one name; query 128 retired
comptime _SOP_CROSS_ENTROPY = 129
comptime _SOP_ACCURACY = 130
comptime _SOP_LOG_LOSS = 131
comptime _SOP_ROC_AUC = 132
# lane x1: an uploaded tensor declared carried state (OpsSession.declare_state)
comptime _SOP_STATE = 133
# lane fx-ops-session-blocks (2026-11-18): the block ops' public names. The
# two block makers pack a block's weights, zero state and state words
# (OpsSession.upload_block_grad); the two steps run OPS_M{1,2,3}_STEP 81-83 /
# OPS_ATTN_STEP 84; small_mlp is OPS_SMALL_MLP 88, lm_head_loss OPS_LM_HEAD_V2 87.
comptime _SOP_MAMBA_BLOCK = 134
comptime _SOP_ATTENTION_BLOCK = 135
comptime _SOP_MAMBA_STEP = 136
comptime _SOP_ATTENTION_STEP = 137
comptime _SOP_SMALL_MLP = 138
comptime _SOP_LM_HEAD_LOSS = 139
# 2026-11-19: the generation ops (85, 86) with their rows state, and the LM
# trainer's embedding (93)
comptime _SOP_LM_ROWS = 140
comptime _SOP_LM_PICK = 141
comptime _SOP_LM_ALIVE = 142
comptime _SOP_LM_EMBEDDING = 143
# the fused CNN block and head (90, 91)
comptime _SOP_CONV_BLOCK = 144
comptime _SOP_CONV_LINEAR = 145
# one recurrent layer over a sequence (94)
comptime _SOP_LSTM = 146
comptime _SOP_GRU = 147
comptime _SOP_RNN = 148
# lane doors-device (P13): Session.upload(x, a), a host array written into an existing tensor in place
# (autograd/ops_api.mojo `OpsSession.upload_into`; the old sequence device door's UPLOAD)
comptime _SOP_UPLOAD = 149
# nn-blocks-qkv begin: attention over explicit q, k, v (122); its own name code, clear of the shared 1xx run
comptime _SOP_ATTENTION_QKV = 1122
# nn-blocks-qkv end
# nn-blocks-pg begin: optimizer parameter groups (bindings/nn_pg_pyapi_door.mojo); a range of its own,
# clear of the shared sequence above
comptime _SOP_PG_OPTIMIZER = 1190
comptime _SOP_PG_LEARNING_RATES = 1191
comptime _SOP_PG_STATE_DICT = 1192
comptime _SOP_PG_LOAD_STATE_DICT = 1193
comptime _SOP_PG_FIRST = _SOP_PG_OPTIMIZER
comptime _SOP_PG_LAST = _SOP_PG_LOAD_STATE_DICT
# nn-blocks-pg end
# nn-blocks-scatter begin: scatter_add and the segment reductions (session codes 113..116); private codes
# 1113..1116 so the nn-blocks sub-lanes' additions cannot collide
comptime _SOP_SCATTER_ADD = 1113
comptime _SOP_SEGMENT_SUM = 1114
comptime _SOP_SEGMENT_MEAN = 1115
comptime _SOP_SEGMENT_MAX = 1116
# nn-blocks-scatter end
# nn-blocks-scan begin: the scan over a captured cell (OPS 118; the frontend code is 1000 + 118, outside the
# shared 1..999 sequence so the parallel nn-blocks lanes cannot collide)
comptime _SOP_SCAN = 1118
# nn-blocks-scan end
# activation-ckpt begin: Session.checkpoint (OPS 119, autograd/nn_ckpt.mojo; 1000 + the session code)
comptime _SOP_CHECKPOINT = 1119
# activation-ckpt end
# nn-blocks-cbw begin: a user-defined backward rule (autograd/nn_cbw.mojo);
# codes from the sub-lane's own range, so no other lane's next code collides
comptime _SOP_CUSTOM_OP = 1260
comptime _SOP_CUSTOM = 1261
# nn-blocks-cbw end
# p090n-gradcheck begin: mojolearn.ops.gradcheck (autograd/nn_gradcheck.mojo), in the cbw range; a name with no
# Session method: the wrapper in bindings/mojolearn/_gradcheck.py is its one caller
comptime _SOP_GRADCHECK = 1262
# p090n-gradcheck end
# lane w877 begin: a public function as a node of the session (autograd/function_node.mojo): Session.function,
# Session.function_value and Session.function_report. Not 1000 + a session code: the method packs the node's words
# itself (autograd/session_member.mojo), so no eager frontend claims them
comptime _SOP_FUNCTION = 1263
comptime _SOP_FUNCTION_VALUE = 1264
comptime _SOP_FUNCTION_REPORT = 1265
# lane w877 end
# lane w1456 begin: Session.to(input, dtype), the cast between a float32 tensor and a float64 one (autograd/ops_api.mojo
# `wide_cast`; torch.Tensor.to(dtype): ONE method, the width its parameter, where torch also has .double() and
# .float()). Not 1000 + a session code: a cast is one custom operation the session binds itself, so no eager frontend
# claims it
comptime _SOP_TO = 1266
# lane w1456 end
# lane batch-source: Session.load_training (autograd/program_training_checkpoint.mojo), its own range
comptime _SOP_LOAD_TRAINING = 1270
# session-ops-resize begin: interpolate, pixel_shuffle, pixel_unshuffle (1000 + session codes 150..152); pad with
# a mode keeps the name "pad" (_SOP_PAD): the door chooses session code 153 when the call names a mode
comptime _SOP_INTERPOLATE = 1150
comptime _SOP_PIXEL_SHUFFLE = 1151
comptime _SOP_PIXEL_UNSHUFFLE = 1152
# session-ops-resize end
# session-ops-conv begin: Sequential's convolutions as Session ops (session codes 130, 132..134; 131, conv2d with
# dilation or per-axis words, is chosen by Session.conv2d's door and has no name of its own)
comptime _SOP_CONV1D = 1130
comptime _SOP_CONV3D = 1132
comptime _SOP_CONV_TRANSPOSE1D = 1133
comptime _SOP_CONV_TRANSPOSE2D = 1134
# lane conv3d-direct-1: conv_transpose3d (session code 135), unpacked on the door's no-match path
comptime _SOP_CONV_TRANSPOSE3D = 1135
# session-ops-conv end
# session-ops-pool begin: Sequential's pools as Session ops (session codes 140..148, autograd/session_ops_pool.mojo);
# frontend codes inside this sub-lane's 1140..1149 (the door chooses the session code: max_pool2d / avg_pool2d keep
# their names' codes and take 142 / 143 only with an option; the adaptive 2-D names use the free 1142 / 1143 and
# record 147 / 148 with rank word 2)
comptime _SOP_MAX_POOL1D = 1140
comptime _SOP_AVG_POOL1D = 1141
comptime _SOP_MAX_POOL3D = 1144
comptime _SOP_AVG_POOL3D = 1145
comptime _SOP_ADAPTIVE_AVG_POOL3D = 1146
comptime _SOP_ADAPTIVE_AVG_POOL1D = 1147
comptime _SOP_ADAPTIVE_MAX_POOL1D = 1148
comptime _SOP_ADAPTIVE_AVG_POOL2D = 1142
comptime _SOP_ADAPTIVE_MAX_POOL2D = 1143
# session-ops-pool end
# session-ops-extra begin: 1000 + the session codes (180..183; the soft-target cross-entropy is cross_entropy's name)
comptime _SOP_SEQUENCE_MASK = 1180
comptime _SOP_TOPK = 1181
comptime _SOP_GATHER = 1182
comptime _SOP_LOGSUMEXP = 1183
# lane w1088: embedding_bag (its bags are session code 187, autograd/session_ops_extra.mojo OPS_BAG_IDS)
comptime _SOP_EMBEDDING_BAG = 1187
# nn-3d-infer: flip (session code 189, autograd/session_ops_extra.mojo OPS_FLIP)
comptime _SOP_FLIP = 1189
# session-ops-extra end
# scvi-1 begin: the special-function family, 1000 + the session codes 240..245 (autograd/special_session.mojo)
comptime _SOP_SPF_LGAMMA = 1240
comptime _SOP_SPF_DIGAMMA = 1241
comptime _SOP_SPF_RANDN_LIKE = 1242
comptime _SOP_SPF_NB = 1243
comptime _SOP_SPF_ZINB = 1244
comptime _SOP_SPF_POISSON = 1245
comptime _SOP_SPF_GAMMA_SAMPLE = 1246  # scvi-2
comptime _SOP_SPF_POISSON_SAMPLE = 1247  # scvi-2
comptime _SOP_SPF_FIRST = 1240
comptime _SOP_SPF_LAST = 1249
# scvi-1 end
# gnn-edge-1 begin: message passing with edge features, 1000 + the session codes 300..302 (autograd/gnn_edge.mojo)
comptime _SOP_GNN_NN_CONV = 1300
comptime _SOP_GNN_DMPNN = 1301
comptime _SOP_GNN_MESH_BLOCK = 1302
comptime _SOP_GNN_FIRST = 1300
comptime _SOP_GNN_LAST = 1309
# gnn-edge-1 end
# onnx-ops-4 begin: ONNX ScatterND and NonMaxSuppression, 1000 + the session codes 117 and 250
comptime _SOP_SCATTER_ND = 1117
comptime _SOP_NMS = 1250
# onnx-ops-4 end
# fft-2 begin: the spectral family (autograd/spectral_session.mojo, session codes 260..264). 1280..1283 the one-axis
# forms (x, n, dim, norm), 1285..1288 the n-axis forms (x, s, dim, norm) of the same session codes, 1284 afno2d.
# merge-wave-7: renumbered from 1260..1269, which nn-blocks-cbw's custom_op / custom (1260 / 1261) already held, so
# "fft" and "ifft" dispatched as custom_op / custom in the door; 1270 is load_training, 1280..1289 is free. The door
# maps a code to its session code by the offset from _SOP_SPX_FIRST / _SOP_SPX_FFTN, not by 1000 + the session code.
comptime _SOP_SPX_FFT = 1280
comptime _SOP_SPX_IFFT = 1281
comptime _SOP_SPX_RFFT = 1282
comptime _SOP_SPX_IRFFT = 1283
comptime _SOP_SPX_AFNO2D = 1284
comptime _SOP_SPX_FFTN = 1285
comptime _SOP_SPX_IFFTN = 1286
comptime _SOP_SPX_RFFTN = 1287
comptime _SOP_SPX_IRFFTN = 1288
comptime _SOP_SPX_FIRST = 1280
comptime _SOP_SPX_LAST = 1289
# fft-2 end

# tensor-ops begin: the broader tensor-op library (autograd/tensor_ops.mojo typed entries; door
# providers/python/tensor_ops_pyapi_door.mojo); frontend codes 1400..1439, no session code of their own (each records
# existing session operations)
comptime _SOP_TNS_EINSUM = 1400
comptime _SOP_TNS_STACK = 1401
comptime _SOP_TNS_SLICE = 1402
comptime _SOP_TNS_INDEX_SELECT = 1403
comptime _SOP_TNS_ROLL = 1404
comptime _SOP_TNS_TILE = 1405
comptime _SOP_TNS_REPEAT_INTERLEAVE = 1406
comptime _SOP_TNS_TRIL = 1407
comptime _SOP_TNS_TRIU = 1408
comptime _SOP_TNS_MASKED_FILL = 1409
comptime _SOP_TNS_CLAMP = 1410
comptime _SOP_TNS_LOGICAL_XOR = 1411
comptime _SOP_TNS_ONE_HOT = 1412
comptime _SOP_TNS_MIN = 1413
comptime _SOP_TNS_ARGMIN = 1414
comptime _SOP_TNS_VAR = 1415
comptime _SOP_TNS_STD = 1416
comptime _SOP_TNS_SORT = 1417
comptime _SOP_TNS_ARGSORT = 1418
comptime _SOP_TNS_CUMPROD = 1419
comptime _SOP_TNS_CUMMAX = 1420
comptime _SOP_TNS_CUMMIN = 1421
comptime _SOP_TNS_SCATTER = 1422
comptime _SOP_TNS_SCATTER_REDUCE = 1423
comptime _SOP_TNS_NEG = 1424
comptime _SOP_TNS_SQUARE = 1425
comptime _SOP_TNS_RSQRT = 1426
comptime _SOP_TNS_OUTER = 1427
comptime _SOP_TNS_ARANGE = 1428
comptime _SOP_TNS_EYE = 1429
comptime _SOP_TNS_FIRST = 1400
comptime _SOP_TNS_LAST = 1439
# tensor-ops end

# session-ops-rest begin: Sequential's norms, prelu, mish, multi-head attention, positional encoding, losses and raw
# SSM scans (session codes 160..174, autograd/session_ops_rest.mojo); frontend codes 1000 + the session code
comptime _SOP_SOR_BATCH_NORM = 1160
comptime _SOP_SOR_GROUP_NORM = 1161
comptime _SOP_SOR_INSTANCE_NORM = 1162
comptime _SOP_SOR_PRELU = 1163
comptime _SOP_SOR_MISH = 1164
comptime _SOP_SOR_MULTI_HEAD_ATTENTION = 1165
comptime _SOP_SOR_POSITIONAL_ENCODING = 1166
comptime _SOP_SOR_SMOOTH_L1_LOSS = 1167
comptime _SOP_SOR_NLL_LOSS = 1168
comptime _SOP_SOR_KL_DIV = 1169
comptime _SOP_SOR_BINARY_CROSS_ENTROPY_WITH_LOGITS = 1170
comptime _SOP_SOR_CTC_LOSS = 1171
comptime _SOP_SOR_SELECTIVE_SCAN = 1172
comptime _SOP_SOR_SSD_SCAN = 1173
comptime _SOP_SOR_TRAPEZOID_SCAN = 1174
comptime _SOP_SOR_FIRST = 1160
comptime _SOP_SOR_LAST = 1174
# session-ops-rest end


# lane w642b (2026-12-21): the name table `_SessionOpCodes` and its process slot `_SESSION_OP_CODES`
# ("MojolearnSessionOpCodesV11") are deleted: no reader was left in src/ or tests/ (rg _SessionOpCodes,
# _SESSION_OP_CODES, MojolearnSessionOpCodes: only their own lines), and the door that read them
# (bindings/autograd_ops_frontend_pyapi_door.mojo) is gone. Each Session operation reaches its code through the
# schema's query number (core/schema/nn_session.json, autograd/session_member.mojo); the codes below stay.
# Recoverable at lane/w642-nn-n4 b7170fd4c8.


def _append(mut dest: List[Int], src: List[Int]):
    for k in range(len(src)):  # driver-loop: over operation metadata
        dest.append(src[k])
