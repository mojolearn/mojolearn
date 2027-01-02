# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT AN OPERATION OF A CAPTURED PROGRAM ANSWERS ABOUT A RUN BEFORE IT RUNS (lane w1213, 2026-12-31; Program.validate,
autograd/program_validate.mojo): of one node of a program, from its code and its recorded words alone,

  op_gradient     what a backward does with operand k: carries a gradient to it, gives it none, or refuses
  op_answers_ids  whether its value is int32 words (which carry no gradient)
  op_reads_back   the numbers its forward reads back from a GPU before it goes on

WHERE EACH ANSWER COMES FROM (audit w1213a)
  a refusal       the table the operations' own refusals read (autograd/op_refusals.mojo): one fact, asked twice
  int32 words     what the operation declares, which the session records a result by (autograd/op_declared.mojo
                  `op_result_ints`), and, for the operations that mark their result themselves, the row here
  the rest        where a backward gives nothing (a position, a step function) and where a forward reads numbers back is
                  the code of each operation, which no table drives. THOSE ROWS ARE HELD BY RUNNING EVERY ONE OF THEM:
                  checks/native_tests/op_facts_rows.mojo runs each operation this file answers for, asks a gradient of each
                  operand in turn, and compares what the real backward did, the kind of the result and the downloads the
                  executor counted. It goes through every code there is: a row here without a sample there fails it.

An operation with no row answers GRAD_UNKNOWN: a new operation is "unknown" in a report until its row is written, never
wrongly "yes". A public function's node (310, 311) is not answered here: its rule is asked of the family that owns it
(autograd/program_validate.mojo).

Leaf over the program's words. State: none. Asked once per node per Program.validate, never by a run."""
from autograd.program import OpsProgram
from autograd.op_declared import (
    op_result_ints, OPC_ARGMAX, OPR_INTS, OPR_AS_FIRST, OPR_AS_ALL, OPR_AS_LAST_TWO,
)
from autograd.op_refusals import DRAW_WORDS, op_constant_operand, op_draws, op_inference_only, op_scatter_ruled

#: `op_gradient`
comptime GRAD_FLOWS = 0    # the backward carries a gradient to the operand
comptime GRAD_STOPS = 1    # the operation reads the operand as a constant (positions, a detach): its value does not require one
comptime GRAD_REFUSED = 2  # a backward that needs the operand's gradient raises
comptime GRAD_BARRED = 3   # the operation itself raises when the operand requires a gradient, whatever is done with it
comptime GRAD_UNKNOWN = 4  # not decided by the program's words
comptime GRAD_ZERO = 5     # a step function or a condition: the operation is on the tape, so its value requires a gradient as the
#                            operand does, and what comes back to the operand is zeros

#: autograd/ops_api.mojo OPS_CROSS_ENTROPY, the loss word of a weighted loss
comptime _CROSS_ENTROPY = 28


def _word(p: OpsProgram, node: Int, j: Int) -> Int:
    """Recorded integer `j` of the node, 0 where it has fewer."""
    var at = p.i_at[node] + j
    return p.ints[at] if at < p.i_at[node + 1] else 0


def op_gradient(p: OpsProgram, node: Int, k: Int) -> Int:
    """What a backward does with operand `k` of node `node` (GRAD_*). An operand that holds integers takes no gradient
    whatever this answers: the caller knows which values do (`op_answers_ids`)."""
    var code = p.code[node]
    var operands = p.a_at[node + 1] - p.a_at[node]
    if op_constant_operand(code, k) or op_inference_only(code):
        return GRAD_BARRED
    if op_draws(code):
        return GRAD_REFUSED
    if code <= 0 or code == 47:
        return GRAD_UNKNOWN
    if code <= 76:  # the session's own tensor operations
        if (code >= 58 and code <= 60) or code == 63 or code == 69 or code == 70 or code == 72 or code == 74:
            # floor, ceil, round; sign; comparisons; and, or, not; argmax; any, all
            return GRAD_ZERO
        if code == 23 or code == 29 or code == 30:  # randperm and full (no operand), detach
            return GRAD_STOPS
        if code == 32 or code == 41 or code == 76:  # embedding, take, index: the table; the rest are positions
            return GRAD_FLOWS if k == 0 else GRAD_STOPS
        if code == 68:  # where: the condition, then the two branches
            return GRAD_ZERO if k == 0 else GRAD_FLOWS
        return GRAD_FLOWS
    if code <= 80:  # rms_norm, rotary, the transformer's projection and softmax
        return GRAD_FLOWS
    if code <= 84:  # the block steps: x, the weights, then the state written in place
        return GRAD_FLOWS if k <= 1 else GRAD_STOPS
    if code == 87:  # the language model's head: hidden, weight, codes
        return GRAD_FLOWS if k <= 1 else GRAD_STOPS
    if code == 88 or code == 90 or code == 91:
        return GRAD_FLOWS
    if code == 93:  # the byte embedding: table, ids
        return GRAD_FLOWS if k == 0 else GRAD_STOPS
    if code == 94:  # a recurrent layer; `lengths`, when given, is the last operand
        return GRAD_STOPS if _word(p, node, 6) != 0 and k == operands - 1 else GRAD_FLOWS
    if code == 95:  # a weighted loss: input, target; class codes that require a gradient are refused, as 28 refuses them
        return GRAD_BARRED if k == 1 and _word(p, node, 0) == _CROSS_ENTROPY else GRAD_FLOWS
    if code == 113:  # scatter_add: x, index, src
        return GRAD_STOPS if k == 1 else GRAD_FLOWS
    if code >= 114 and code <= 116:  # segment sum, mean, max: data, segment ids
        return GRAD_FLOWS if k == 0 else GRAD_STOPS
    if code == 117:  # scatter_nd: data, indices, updates
        if k == 1:
            return GRAD_STOPS
        return GRAD_FLOWS if op_scatter_ruled(_word(p, node, 0)) else GRAD_BARRED
    if code == 118 or code == 120:  # a scan: xs, the states, `lengths` when given, the parameters
        if _word(p, node, 5) != 0 and k == 1 + _word(p, node, 3):  # (compared with the steps: a condition)
            return GRAD_ZERO if code == 118 else GRAD_BARRED
        return GRAD_FLOWS
    if code == 119 or code == 126:  # a checkpointed segment; a custom operation, whose backward program answers
        return GRAD_FLOWS
    if code == 122:  # attention over q, k, v; a boolean mask takes none, a float mask does
        return GRAD_STOPS if k == 3 and _word(p, node, 2) == 1 else GRAD_FLOWS
    if (code >= 130 and code <= 135) or (code >= 140 and code <= 148) or (code >= 150 and code <= 155):
        return GRAD_FLOWS  # convolutions, pools, resampling and padding
    if code == 149:  # the positions of a max pool
        return GRAD_STOPS
    if code == 160 or code == 162:  # batch norm, instance norm: the running statistics take none
        return GRAD_STOPS if _word(p, node, 1) == 1 and (k == 1 or k == 2) else GRAD_FLOWS
    if code == 161 or code == 163 or code == 164 or code == 166 or code == 167 or code == 169:
        return GRAD_FLOWS  # group norm, prelu, mish, the positional encoding, smooth_l1, kl_div
    if code == 165:  # multi-head attention: key_lengths stands before the mask and the value, each when given
        if k == 1 and _word(p, node, 1) == 1:  # self-attention reads its keys from the query: the key operand is not read
            return GRAD_STOPS
        var lengths_at = operands - 1 - (1 if _word(p, node, 9) == 1 else 0) - (1 if _word(p, node, 10) == 1 else 0)
        return GRAD_STOPS if _word(p, node, 4) == 1 and k == lengths_at else GRAD_FLOWS
    if code == 168:  # nll_loss: input, class ids
        return GRAD_FLOWS if k == 0 else GRAD_STOPS
    if code == 170 or code == 175 or (code >= 184 and code <= 186):  # losses: input, a target of values (its weights: barred)
        return GRAD_FLOWS
    if code == 171:  # ctc_loss: log_probs, then the targets and the lengths
        return GRAD_FLOWS if k == 0 else GRAD_STOPS
    if code >= 172 and code <= 174:  # the state-space scans
        return GRAD_FLOWS
    if code == 180 or code == 181 or code == 187:  # sequence_mask, topk's positions, embedding_bag's positions
        return GRAD_STOPS
    if code == 182:  # gather: x, index
        return GRAD_FLOWS if k == 0 else GRAD_STOPS
    if code == 183 or code == 189:  # logsumexp, flip
        return GRAD_FLOWS
    if code == 190:  # the projected LSTM; `lengths`, when given, is the last operand
        return GRAD_STOPS if _word(p, node, 4) == 1 and k == operands - 1 else GRAD_FLOWS
    if code == 191:  # one of its outputs: the packed answer, then two tensors read for their shapes
        return GRAD_FLOWS if k == 0 else GRAD_STOPS
    if code == 240 or code == 241:  # lgamma, digamma
        return GRAD_FLOWS
    if code == 242:  # randn_like: x is read for its shape
        return GRAD_STOPS
    if code >= 243 and code <= 245:  # the count likelihoods' parameters (the counts: barred)
        return GRAD_FLOWS
    if code == 250 or code == 251:  # non-maximum suppression and its count
        return GRAD_STOPS
    if code >= 260 and code <= 268:  # the Fourier operations, their adjoints and the spectral block
        return GRAD_FLOWS
    if code == 301 and _word(p, node, 17) == 1 and k >= operands - 2:  # dmpnn's batch norm: its running statistics
        return GRAD_STOPS
    if code >= 300 and code <= 302:  # message passing
        return GRAD_FLOWS
    if code >= 320 and code <= 324:  # log1p, expm1, arctan, arcsin, tan (audit w1474a)
        return GRAD_FLOWS
    return GRAD_UNKNOWN


def op_refusal(p: OpsProgram, node: Int, k: Int) -> String:
    """Why node `node` refuses the gradient of operand `k` that `op_gradient` says it refuses: the refusal's own words."""
    var code = p.code[node]
    if op_draws(code):
        return String(DRAW_WORDS)
    if op_inference_only(code):
        return String("it runs in an inference session alone")
    if code == 117:
        return String("no gradient is defined through ScatterND with reduction 'mul', 'min' or 'max'")
    if code == 120:
        return String("checkpoint_every needs lengths that take no gradient")
    return String("no derivative with respect to ") + op_operand_name(p, node, k) + " is implemented"


def op_operand_name(p: OpsProgram, node: Int, k: Int) -> String:
    """The name of the argument that operand `k` of the node is, where the operation refuses a gradient of some operand;
    "operand k" elsewhere."""
    var code = p.code[node]
    if code == 28 or code == 95 or code == 168 or code == 170 or code == 175 or (code >= 184 and code <= 186):
        if k <= 1:
            return String("input") if k == 0 else String("target")
        if code == 170:  # (the element weight, then the weight of the positive class, each when given)
            return String("weight") if k == 2 and _word(p, node, 1) == 1 else String("pos_weight")
        if code == 175:  # (the class weight, then the positions')
            return String("weight") if k == 2 and _word(p, node, 3) == 1 else String("position_weight")
        if code == 186:  # (the positions' weight, then the class weight)
            return String("position_weight") if k == 2 and _word(p, node, 1) == 1 else String("weight")
        if code == 185 or (code == 95 and _word(p, node, 0) == _CROSS_ENTROPY):
            return String("position_weight")
        return String("weight")
    if code == 117:
        return String("data") if k == 0 else (String("indices") if k == 1 else String("updates"))
    if code >= 243 and code <= 245:
        if k == 0:
            return String("input")
        if code == 245:
            return String("rate")
        return String("mu") if k == 1 else (String("theta") if k == 2 else String("pi_logits"))
    if code == 246:
        return String("concentration") if k == 0 else String("rate")
    if code == 247:
        return String("rate")
    return String("operand ") + String(k)


def op_answers_ids(p: OpsProgram, node: Int, ids: List[Bool]) -> Bool:
    """Whether the node's value is int32 words; `ids`: the same of the node's operands, in order."""
    var code = p.code[node]
    if (code == 23 or code == 85 or code == 149 or code == 181 or code == 187 or code == 251
            or (code >= 280 and code <= 282)):
        return True
    if code == 30:  # full: a second number says that the value is an integer
        return p.f_at[node + 1] - p.f_at[node] == 2
    if code == 250:  # non_max_suppression: its form word 1 answers the positions as float values
        return _word(p, node, 3) == 0
    var said = op_result_ints(code, _word(p, node, 2) if code == OPC_ARGMAX else 0)
    if said == OPR_INTS:
        return True
    if said == OPR_AS_FIRST:
        return len(ids) > 0 and ids[0]
    if said == OPR_AS_LAST_TWO:
        return len(ids) > 2 and ids[1] and ids[2]
    if said == OPR_AS_ALL:
        for k in range(len(ids)):  # small-loop(a node's operands)
            if not ids[k]:
                return False
        return len(ids) > 0
    return False


def op_reads_back(p: OpsProgram, node: Int) -> String:
    """What the node's forward reads back from a GPU before it goes on, "" for nothing: a check of values the caller
    gave, or a state's position, a few numbers whatever the tensors' sizes. The answers of the class losses' checks come
    with the run's outputs and are not such a read."""
    var code = p.code[node]
    if (code == 32 or code == 41 or code == 76 or code == 93 or (code >= 113 and code <= 117) or code == 182
            or (code >= 300 and code <= 302)):
        return String("every id is checked before a row is read, and the answer of the check, two numbers, is read back")
    if code >= 82 and code <= 84:
        return String("the first step on a state reads back the state's position, one or two numbers")
    if code == 171:
        return String("the targets and lengths are checked first, and the answer of the check, two numbers, is read back")
    if code == 187 and p.a_at[node + 1] - p.a_at[node] == 2:
        return String("the offsets are checked first, and the answer of the check, four numbers, is read back")
    if code == 190 and _word(p, node, 4) == 1:
        return String("the lengths are checked first, and the answer of the check, one number, is read back")
    return String("")
