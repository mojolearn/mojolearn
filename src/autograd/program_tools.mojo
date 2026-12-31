# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Graph metadata transformations and diagnostics; no tensor arithmetic here.
from std.memory import bitcast
from autograd.program import OpsProgram


def program_op_name(code: Int) -> String:
    if code == 0:
        return "invalid"
    # nn-blocks-qkv begin (placed here, away from lane rnn-parity's insertion after 94)
    if code == 122:
        return "attention"
    # nn-blocks-qkv end
    if code == 1:
        return "matmul"
    if code == 2:
        return "add"
    if code == 3:
        return "subtract"
    if code == 4:
        return "multiply"
    if code == 5:
        return "divide"
    if code == 6:
        return "relu"
    if code == 7:
        return "sigmoid"
    if code == 8:
        return "tanh"
    if code == 9:
        return "exp"
    if code == 10:
        return "log"
    if code == 11:
        return "sqrt"
    if code == 12:
        return "scale"
    if code == 13:
        return "transpose"
    if code == 14:
        return "reshape"
    if code == 15:
        return "sum"
    if code == 16:
        return "mean"
    if code == 17:
        return "softmax"
    if code == 18:
        return "log_softmax"
    if code == 19:
        return "linear"
    if code == 20:
        return "layer_norm"
    if code == 21:
        return "dropout"
    # TOMBSTONE: code 22 "gather_rows" deleted 2026-12-23 by lane w647 (the operation is gone; index_select gathers)
    if code == 23:
        return "randperm"  # lane w647: torch's name (Session.permutation was renamed randperm by lane w642b)
    if code == 24:
        return "mse"
    if code == 25:
        return "mae"
    if code == 26:
        return "huber"
    if code == 27:
        return "bce_with_logits"
    if code == 28:
        return "cross_entropy"
    if code == 29:
        return "detach"
    if code == 30:
        return "full"
    if code == 31:
        return "copy"
    if code == 32:
        return "embedding"
    if code == 33:
        return "reshape_nd"
    if code == 34:
        return "permute"
    if code == 35:
        return "sum_nd"
    if code == 36:
        return "mean_nd"
    if code == 37:
        return "max"
    if code == 38:
        return "matmul_nd"
    if code == 39:
        return "concat"
    if code == 40:
        return "narrow"
    if code == 41:
        return "take"
    if code == 42:
        return "softmax_nd"
    if code == 43:
        return "log_softmax_nd"
    if code == 44:
        return "conv2d"
    if code == 45:
        return "max_pool2d"
    if code == 46:
        return "avg_pool2d"
    if code == 47:
        return "reserved"
    if code == 48:
        return "erf"
    if code == 49:
        return "gelu"
    if code == 50:
        return "softplus"
    if code == 51:
        return "silu"
    if code == 52:
        return "leaky_relu"
    if code == 53:
        return "elu"
    if code == 54:
        return "hard_sigmoid"
    if code == 55:
        return "hard_swish"
    if code == 56:
        return "clip"
    if code == 57:
        return "abs"
    if code == 58:
        return "floor"
    if code == 59:
        return "ceil"
    if code == 60:
        return "round"
    if code == 61:
        return "sin"
    if code == 62:
        return "cos"
    if code == 63:
        return "sign"
    if code == 64:
        return "reciprocal"
    if code == 65:
        return "pow"
    if code == 66:
        return "minimum"
    if code == 67:
        return "maximum"
    if code == 68:
        return "where"
    if code == 69:
        return "compare"
    if code == 70:
        return "logical"
    if code == 71:
        return "expand"
    if code == 72:
        return "argmax"
    if code == 73:
        return "pad"
    if code == 74:
        return "any_all"
    if code == 75:
        return "cumsum"
    if code == 76:
        return "index"
    if code == 77:
        return "rms_norm"
    if code == 78:
        return "rotary"
    if code == 79:
        return "transformer_linear"
    if code == 80:
        return "transformer_softmax"
    if code == 81:
        return "mamba1_step"
    if code == 82:
        return "mamba2_step"
    if code == 83:
        return "mamba3_step"
    if code == 84:
        return "attention_step"
    if code == 85:
        return "lm_pick"
    if code == 86:
        return "lm_alive"
    if code == 87:
        return "lm_head_v2"
    if code == 88:
        return "small_mlp"
    if code == 89:
        return "linear15"
    if code == 90:
        return "cnn_conv_block"
    if code == 91:
        return "cnn_linear"
    if code == 93:
        return "lm_embedding"
    if code == 94:
        return "rnn_scan"
    if code == 95:
        return "weighted_loss"
    # nn-blocks-scatter begin
    if code == 113:
        return "scatter_add"
    if code == 114:
        return "segment_sum"
    if code == 115:
        return "segment_mean"
    if code == 116:
        return "segment_max"
    # nn-blocks-scatter end
    # nn-blocks-scan begin
    if code == 118 or code == 120:
        return "scan"
    if code == 119:
        return "checkpoint"
    # nn-blocks-scan end
    # nn-blocks-cbw begin
    if code == 126:
        return "custom"
    # nn-blocks-cbw end
    # session-ops-resize begin
    if code == 150:
        return "interpolate"
    if code == 151:
        return "pixel_shuffle"
    if code == 152:
        return "pixel_unshuffle"
    if code == 153:
        return "pad_mode"
    # session-ops-resize end
    # session-ops-conv begin
    if code == 130:
        return "conv1d"
    if code == 131:
        return "conv2d_dilated"
    if code == 132:
        return "conv3d"
    if code == 133:
        return "conv_transpose1d"
    if code == 134:
        return "conv_transpose2d"
    # session-ops-conv end
    # session-ops-pool begin: Sequential's pools (autograd/session_ops_pool.mojo)
    if code == 140:
        return "max_pool1d"
    if code == 141:
        return "avg_pool1d"
    if code == 142:
        return "max_pool2d"
    if code == 143:
        return "avg_pool2d"
    if code == 144:
        return "max_pool3d"
    if code == 145:
        return "avg_pool3d"
    if code == 146:
        return "adaptive_avg_pool3d"
    if code == 147:
        return "adaptive_avg_pool1d / adaptive_avg_pool2d"
    if code == 148:
        return "adaptive_max_pool1d / adaptive_max_pool2d"
    # session-ops-pool end
    # session-ops-extra begin
    if code == 180:
        return "sequence_mask"
    if code == 181:
        return "topk"
    if code == 182:
        return "gather"
    if code == 183:
        return "logsumexp"
    if code == 184 or code == 185:
        return "cross_entropy"
    if code == 187:
        return "embedding_bag"
    # session-ops-extra end
    # session-ops-rest begin: codes 160..174 (autograd/session_ops_rest.mojo sor_name)
    if code == 160:
        return "batch_norm"
    if code == 161:
        return "group_norm"
    if code == 162:
        return "instance_norm"
    if code == 163:
        return "prelu"
    if code == 164:
        return "mish"
    if code == 165:
        return "multihead_attention"
    if code == 166:
        return "positional_encoding"
    if code == 167:
        return "smooth_l1_loss"
    if code == 168:
        return "nll_loss"
    if code == 169:
        return "kl_div"
    if code == 170:
        return "binary_cross_entropy_with_logits"
    if code == 171:
        return "ctc_loss"
    if code == 172:
        return "selective_scan"
    if code == 173:
        return "ssd_scan"
    if code == 174:
        return "trapezoid_scan"
    # session-ops-rest end
    if code == 190:
        return "projected_lstm"
    if code == 191:
        return "projected_lstm_output"
    # scvi-1 begin: the special-function family (autograd/special_session.mojo spf_session_name)
    if code == 240:
        return "lgamma"
    if code == 241:
        return "digamma"
    if code == 242:
        return "randn_like"
    if code == 243:
        return "nb_log_prob"
    if code == 244:
        return "zinb_log_prob"
    if code == 245:
        return "poisson_log_prob"
    # scvi-1 end
    # lane conv3d-direct-1: session-ops-conv's conv_transpose3d, after every older code
    if code == 135:
        return "conv_transpose3d"
    # scvi-2: the count samplers (autograd/special_session.mojo)
    if code == 246:
        return "gamma_sample"
    if code == 247:
        return "poisson_sample"
    # gnn-edge-1 begin: message passing with edge features (autograd/gnn_edge.mojo gnn_session_name)
    if code == 300:
        return "nn_conv"
    if code == 301:
        return "dmpnn"
    if code == 302:
        return "mesh_block"
    # gnn-edge-1 end
    # fft-2: the spectral family (autograd/spectral_session.mojo)
    if code == 260:
        return "fft"
    if code == 261:
        return "ifft"
    if code == 262:
        return "rfft"
    if code == 263:
        return "irfft"
    if code == 264:
        return "afno2d"
    if code == 265:
        return "fft adjoint"
    if code == 266:
        return "ifft adjoint"
    if code == 267:
        return "rfft adjoint"
    if code == 268:
        return "irfft adjoint"
    # lane onnx-ops-5: the codes lane onnx-ops-4 added (ScatterND, NonMaxSuppression and its count) and the seeded
    # Bernoulli (autograd/special_session.mojo), after every older code
    if code == 117:
        return "scatter_nd"
    if code == 250:
        return "non_max_suppression"
    if code == 251:
        return "non_max_suppression count"
    if code == 248:
        return "bernoulli"
    # lane w877: a public function as a node and one more output of its call (autograd/function_node.mojo)
    if code == 310:
        return "function"
    if code == 311:
        return "function output"
    if code == 312:
        return "row adjoint"
    if code == 313:  # lane w1026 (autograd/pair_adjoint.mojo)
        return "pair adjoint"
    if code == 314:  # lane w1026 (autograd/wide.mojo)
        return "wide"
    if code == 315:  # lane w1176: a chain of elementwise steps (autograd/op_declared.mojo OPC_CHAIN), a plan's own node
        return "chain"
    # lane onnx-ops-5: the other unnamed session codes found by the audit (every OPS_* code below 1000 under
    # autograd/ against this function): 154 (lane onnx-ops-3's 3-D interpolate) and 189 (flip)
    if code == 154:
        return "interpolate (3-D)"
    if code == 189:
        return "flip"
    # lane w1213: the codes of sessions' operations that had no name (a report said "op_155"): a max pool's positions,
    # interpolate's other modes, two forms of cross_entropy, and the picks of beam search and of generation rules
    if code == 149:
        return "max_pool indices"
    if code == 155:
        return "interpolate"
    if code == 175 or code == 186:
        return "cross_entropy"
    if code == 280:
        return "lm_beam"
    if code == 281:
        return "lm_beam_cache"
    if code == 282:
        return "lm_ruled_pick"
    return "op_" + String(code)


# (Deleted, lane w1122: `_cse_safe`, a range test of the operation codes. Which operations may be shared when two nodes
# are the same is what the operation DECLARES: autograd/op_declared.mojo OPD_REPEATABLE, the same set, which
# autograd/program_optimize.mojo `_duplicates` reads. Sharing is inference-only: sharing nodes during training changes
# gradient sums.)


def _node_key(p: OpsProgram, k: Int, args: List[Int]) -> Int:
    """A key of what `_same_node` compares of node k with the inputs `args`: equal nodes have equal keys, and two nodes
    of one key are compared before either is taken for the other. One multiply and one exclusive-or a word (the FNV-1a
    step, over whole words)."""
    var h = UInt64(14695981039346656037)
    h = (h ^ UInt64(p.code[k])) * UInt64(1099511628211)
    for i in range(len(args)):  # driver-loop: over node input references
        # (a parameter's reference is negative: moved up, so that the conversion is of a non-negative number)
        h = (h ^ UInt64(args[i] + (1 << 40))) * UInt64(1099511628211)
    for i in range(p.i_at[k], p.i_at[k + 1]):  # driver-loop: over integer argument words
        h = (h ^ UInt64(p.ints[i] & 0x7FFFFFFFFFFFFFFF)) * UInt64(1099511628211)
    for i in range(p.f_at[k], p.f_at[k + 1]):  # driver-loop: over float argument words
        h = (h ^ UInt64(bitcast[DType.uint32](p.fs[i]))) * UInt64(1099511628211)
    return Int(h >> 1)


def _same_node(p: OpsProgram, k: Int, q: OpsProgram, j: Int, args: List[Int]) -> Bool:
    if p.code[k] != q.code[j] or len(args) != q.a_at[j + 1] - q.a_at[j]:
        return False
    if p.i_at[k + 1] - p.i_at[k] != q.i_at[j + 1] - q.i_at[j]:
        return False
    if p.f_at[k + 1] - p.f_at[k] != q.f_at[j + 1] - q.f_at[j]:
        return False
    for i in range(len(args)):  # driver-loop: over node input references
        if args[i] != q.args[q.a_at[j] + i]:
            return False
    for i in range(p.i_at[k + 1] - p.i_at[k]):  # driver-loop: over integer argument words
        if p.ints[p.i_at[k] + i] != q.ints[q.i_at[j] + i]:
            return False
    for i in range(p.f_at[k + 1] - p.f_at[k]):  # driver-loop: over float argument words
        # Bitwise words preserve signed zero and NaN payload distinctions.
        if bitcast[DType.uint32](p.fs[p.f_at[k] + i]) != bitcast[DType.uint32](q.fs[q.f_at[j] + i]):
            return False
    return True


struct ProgramTrace(Movable):
    var enabled: Bool
    var nodes: List[Int]
    var codes: List[Int]
    var shapes: List[String]
    var enqueue_ns: List[Int]
    var wait_ns: List[Int]
    var output_bytes: List[Int]
    var sync_count: Int
    var sync_ns: Int
    var peak_tape_bytes: Int

    def __init__(out self):
        self.enabled = False
        self.nodes = List[Int]()
        self.codes = List[Int]()
        self.shapes = List[String]()
        self.enqueue_ns = List[Int]()
        self.wait_ns = List[Int]()
        self.output_bytes = List[Int]()
        self.sync_count = 0
        self.sync_ns = 0
        self.peak_tape_bytes = 0
