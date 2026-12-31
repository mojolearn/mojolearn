# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE RULE ROWS OF THE OPTIMIZERS AND OF GradScaler (lane w1250; AGENTS.md "Where a body lives"; autograd/rule_door.mojo THE RULE
INTERFACE): `rule_rows_optim(operation, ask, made)`, as autograd/member_family.mojo asks a family of classes (A LINE: the methods | the
form | the fitted attribute | the parameters | the statement's word). The statements are training/rules_optimizer_steps.mojo's: `step`,
one step in the parameters, the gradients and the settings given as tensors, and `scale`.

WHICH UNIT COMPILES IT: `nnsession`, which holds the member family NN_OPTIM. The single library calls it from autograd/rule_rows.mojo.

CARE: as the door's note says of each operation. State: none. Unsafe memory operations: none."""
from autograd.function_rule_kit import RuleCall
from autograd.function_rule_state import RuleStatement
from autograd.member_family import MEMBER_FIRST, MEMBER_WIDTH, MemberFamily, member_rows_of
from autograd.rule_door import RuleAsk, RuleMade
from training.rules_optimizer_steps import scaled_reads, scaled_state, steps_reads, steps_state

comptime OPTIM_LINES: StaticString = """
SGD.step_functional|stated||lr,momentum,dampening,weight_decay,nesterov,maximize|step
Adam.step_functional,AdamW.step_functional|stated||lr,betas,eps,weight_decay,amsgrad,maximize,decoupled_weight_decay|step
RMSprop.step_functional|stated||lr,alpha,eps,weight_decay,momentum,centered,maximize|step
Adagrad.step_functional|stated||lr,lr_decay,weight_decay,eps,maximize|step
Lion.step_functional|stated||lr,betas,weight_decay|step
Adafactor.step_functional|stated||lr,beta2_decay,eps,d,weight_decay,maximize|step
LAMB.step_functional|stated||lr,bias_correction,betas,eps,weight_decay,grad_averaging,max_grad_norm,trust_clip,always_adapt|step
Adamax.step_functional|stated||lr,betas,eps,weight_decay,maximize|step
NAdam.step_functional|stated||lr,betas,eps,weight_decay,momentum_decay,decoupled_weight_decay,maximize|step
RAdam.step_functional|stated||lr,betas,eps,weight_decay,decoupled_weight_decay,maximize|step
Adadelta.step_functional|stated||lr,rho,eps,weight_decay,maximize|step
GradScaler.scale|stated||enabled|scale
"""


struct OptimRules(MemberFamily):
    @staticmethod
    def first() -> Int:
        return MEMBER_FIRST + 33 * MEMBER_WIDTH

    @staticmethod
    def lines() -> StaticString:
        return OPTIM_LINES

    @staticmethod
    def words(name: String) raises -> String:
        if name.startswith("GradScaler."):
            return String(". Its rule serves outputs, for scale; the scale itself is a number its updates choose")
        if name == "Lion.step_functional":
            return String(". Its rule serves params_and_grads for the parameters alone, with lr and weight_decay given as tensors, for one step of an optimizer whose ") + (
                "state no earlier step on tensors of this graph left. The step takes the sign of an average of the gradients: a step ") + (
                "function of them and of betas")
        if name.endswith(".step_functional"):
            return String(". Its rule serves params_and_grads, with the settings the optimizer was made with as tensors (lr, betas, momentum ") + (
                "and the like), for one step of an optimizer whose state no earlier step on tensors of this graph left")
        return String("")

    @staticmethod
    def reads_settings(word: String) -> Bool:
        return word == "step"

    @staticmethod
    def output_of(word: String) -> Int:
        return -1  # (each parameter, each scaled array)

    @staticmethod
    def state_reads(call: RuleCall, word: String, mut names: List[String], mut dims: List[List[Int]]) raises -> Bool:
        return steps_reads(call, names, dims) if word == "step" else scaled_reads(call, names, dims)

    @staticmethod
    def state(call: RuleCall, mut s: RuleStatement, word: String) raises -> Int:
        return steps_state(call, s) if word == "step" else scaled_state(call, s)


def rule_rows_optim(operation: Int, ask: RuleAsk, mut made: RuleMade) raises -> Bool:
    """The answer of the optimizers' classes to one question of the rule door (module note)."""
    return member_rows_of[OptimRules](operation, ask, made)
