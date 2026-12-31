# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT AN OPERATION OF A CAPTURED PROGRAM ANSWERS ABOUT A RUN BEFORE IT RUNS (lane w1213, 2026-12-31; Program.validate,
autograd/program_validate.mojo): of one node of a program, from its code and its recorded words alone,

  op_gradient     what a backward does with operand k: carries a gradient to it, gives it none, or refuses
  op_answers_ids  whether its value is int32 words (which carry no gradient)
  op_device_form  which device its kernel exists on, where that is one device
  op_reads_back   the numbers its forward reads back from a GPU before it goes on

A STATEMENT ABOUT THE OPERATIONS, NOT A SECOND RULE: the rules themselves are the tape's (autograd/tape.mojo and the
`BackwardRules` beside each operation), and nothing that runs reads this file. Each line was read in the operation's
session code (autograd/ops_api.mojo `_op_run_tensors` and the function it calls), and
tests/native/program_validate_check.mojo holds lines of it against real backwards. An operation with no line answers
GRAD_UNKNOWN: a new operation is "unknown" in a report until its line is written, never wrongly "yes".

A public function's node (310, 311) is not answered here: its rule is asked of the family that owns it
(autograd/program_validate.mojo). A leaf over the program's words. State: none. Asked once per node per
Program.validate, never by a run."""
from autograd.program import OpsProgram
from autograd.op_declared import (
    op_result_ints, OPC_ARGMAX, OPR_INTS, OPR_AS_FIRST, OPR_AS_ALL, OPR_AS_LAST_TWO,
)

#: `op_gradient`
comptime GRAD_FLOWS = 0    # the backward carries a gradient to the operand
comptime GRAD_STOPS = 1    # it gives the operand none (integers, a condition), or zeros (a step function, a detach)
comptime GRAD_REFUSED = 2  # a backward that needs the operand's gradient raises
comptime GRAD_BARRED = 3   # the operation itself raises when the operand requires a gradient, whatever is done with it
comptime GRAD_UNKNOWN = 4  # not decided by the program's words

#: `op_device_form`
comptime FORM_BOTH = 0
comptime FORM_GPU_ONLY = 1

#: the reductions of scatter_nd that have a backward (autograd/nn_scatter_ops.mojo SCT_ND_NONE, SCT_ND_ADD)
comptime _SCATTER_ADD = 1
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
    if code <= 0 or code == 47:
        return GRAD_UNKNOWN
    if code <= 76:  # the session's own tensor operations
        if code == 29 or (code >= 58 and code <= 60) or code == 63 or code == 69 or code == 70 or code == 72 or code == 74:
            # detach; floor, ceil, round; sign; comparisons; and, or, not; argmax; any, all
            return GRAD_STOPS
        if code == 28:  # cross_entropy: logits, codes, a weight per class
            return GRAD_FLOWS if k == 0 else (GRAD_STOPS if k == 1 else GRAD_BARRED)
        if code == 32 or code == 41 or code == 76:  # embedding, take, index: the table; the rest are positions
            return GRAD_FLOWS if k == 0 else GRAD_STOPS
        if code == 68:  # where: the condition, then the two branches
            return GRAD_STOPS if k == 0 else GRAD_FLOWS
        return GRAD_FLOWS
    if code <= 80:  # rms_norm, rotary, the transformer's projection and softmax
        return GRAD_FLOWS
    if code <= 84:  # the block steps: x, the weights, then the state written in place
        return GRAD_FLOWS if k <= 1 else GRAD_STOPS
    if code == 85 or code == 86 or code == 89 or (code >= 280 and code <= 282):
        return GRAD_BARRED  # the token picks, beam search and the fixed15 head run in an inference session alone
    if code == 87:  # the language model's head: hidden, weight, codes
        return GRAD_FLOWS if k <= 1 else GRAD_STOPS
    if code == 88 or code == 90 or code == 91:
        return GRAD_FLOWS
    if code == 93:  # the byte embedding: table, ids
        return GRAD_FLOWS if k == 0 else GRAD_STOPS
    if code == 94:  # a recurrent layer; `lengths`, when given, is the last operand
        return GRAD_STOPS if _word(p, node, 6) != 0 and k == operands - 1 else GRAD_FLOWS
    if code == 95:  # a weighted loss: input, target, weight
        if k == 2:
            return GRAD_BARRED
        return GRAD_STOPS if k == 1 and _word(p, node, 0) == _CROSS_ENTROPY else GRAD_FLOWS
    if code == 113:  # scatter_add: x, index, src
        return GRAD_STOPS if k == 1 else GRAD_FLOWS
    if code >= 114 and code <= 116:  # segment sum, mean, max: data, segment ids
        return GRAD_FLOWS if k == 0 else GRAD_STOPS
    if code == 117:  # scatter_nd: data, indices, updates; no rule for the reductions mul, min and max
        if k == 1:
            return GRAD_STOPS
        return GRAD_FLOWS if _word(p, node, 0) <= _SCATTER_ADD else GRAD_BARRED
    if code == 118 or code == 120:  # a scan: xs, the states, `lengths` when given, the parameters
        if _word(p, node, 5) != 0 and k == 1 + _word(p, node, 3):
            return GRAD_STOPS if code == 118 else GRAD_BARRED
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
        var lengths_at = operands - 1 - (1 if _word(p, node, 9) == 1 else 0) - (1 if _word(p, node, 10) == 1 else 0)
        return GRAD_STOPS if _word(p, node, 4) == 1 and k == lengths_at else GRAD_FLOWS
    if code == 168 or code == 175:  # nll_loss, cross_entropy's general form: input, codes, weights
        return GRAD_FLOWS if k == 0 else (GRAD_STOPS if k == 1 else GRAD_BARRED)
    if code == 170 or (code >= 184 and code <= 186):  # losses on a target of values: input, target, weights
        return GRAD_FLOWS if k <= 1 else GRAD_BARRED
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
    if code >= 243 and code <= 245:  # the count likelihoods: the counts, then the parameters
        return GRAD_BARRED if k == 0 else GRAD_FLOWS
    if code >= 246 and code <= 248:  # a draw is no smooth map of its parameters
        return GRAD_REFUSED
    if code == 250 or code == 251:  # non-maximum suppression and its count
        return GRAD_STOPS
    if code >= 260 and code <= 268:  # the Fourier operations, their adjoints and the spectral block
        return GRAD_FLOWS
    if code >= 300 and code <= 302:  # message passing
        return GRAD_FLOWS
    if code >= 312 and code <= 314:  # what a derivative rule's own program holds
        return GRAD_BARRED
    return GRAD_UNKNOWN


def op_refusal(code: Int) -> String:
    """Why operation `code` refuses the gradient `op_gradient` says it refuses."""
    if code >= 246 and code <= 248:
        return String("its answer is a random draw, which has no derivative in its parameters")
    if code == 85 or code == 86 or code == 89 or (code >= 280 and code <= 282):
        return String("it runs in an inference session alone")
    if code == 117:
        return String("scatter_nd has a derivative for the reductions 'none' and 'add' alone")
    if code == 120:
        return String("a scan with checkpoint_every takes lengths that require no gradient")
    if code >= 312 and code <= 314:
        return String("it is an operation of a derivative rule's own program, which has no derivative")
    return String("no derivative with respect to this argument is implemented")


def op_operand_name(code: Int, k: Int) -> String:
    """The name a caller gives operand `k` of operation `code`, where the operation refuses a gradient of some operand;
    "operand k" elsewhere."""
    if code == 28 or code == 95 or code == 168 or code == 170 or code == 175 or (code >= 184 and code <= 186):
        if k == 0:
            return String("input")
        return String("target") if k == 1 else String("weight")
    if code == 117:
        return String("data") if k == 0 else (String("indices") if k == 1 else String("updates"))
    if code >= 243 and code <= 245:
        if k == 0:
            return String("input")
        if code == 245:
            return String("rate")
        return String("mu") if k == 1 else (String("theta") if k == 2 else String("pi_logits"))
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


def op_device_form(code: Int) -> Int:
    """The device operation `code` has a kernel on (FORM_*). The fixed15 head and the picks of beam search and of
    generation rules exist on a GPU alone (autograd/ops_api.mojo `_linear15`, `_ruled_generation_op`)."""
    return FORM_GPU_ONLY if code == 89 or (code >= 280 and code <= 282) else FORM_BOTH


def op_reads_back(p: OpsProgram, node: Int) -> String:
    """What the node's forward reads back from a GPU before it goes on, "" for nothing: a check of values the caller
    gave, whose answer is a few numbers whatever the tensors' sizes. The answers of the class losses' checks come with
    the run's outputs and are not such a read."""
    var code = p.code[node]
    if (code == 32 or code == 41 or code == 93 or (code >= 113 and code <= 116) or code == 182
            or (code >= 300 and code <= 302)):
        return String("every id is checked before a row is read, and the answer of the check, two numbers, is read back")
    if code == 171:
        return String("the targets and lengths are checked first, and the answer of the check, two numbers, is read back")
    if code == 187 and p.a_at[node + 1] - p.a_at[node] == 2:
        return String("the offsets are checked first, and the answer of the check, four numbers, is read back")
    if code == 190 and _word(p, node, 4) == 1:
        return String("the lengths are checked first, and the answer of the check, one number, is read back")
    return String("")
