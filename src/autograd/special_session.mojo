# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE SPECIAL-FUNCTION FAMILY AS SESSION OPERATIONS (lane scvi-1, 2026-11-29).
#
# Session codes 240..249 (bindings/mojolearn/ops.py, the ops door; 246..249 reserved for this family), tested by
# OpsSession._op_run_tensors (autograd/ops_api.mojo) on its no-match path, after every other operation's test, so
# no existing operation pays a compare. Frontend codes are 1000 + the session code
# (autograd/autograd_ops_frontend_run.mojo), unpacked by bindings/autograd_ops_frontend_pyapi_door.mojo
# only where every older name has failed. A Program captures and replays them like every operation
# (autograd/program.mojo PROGRAM_MAX_CODE); randn_like's last integer is its counter, which a training replay
# advances from the captured one each step (autograd/program_replay_metadata.mojo, resolved once per fit).
#
#   240 lgamma(x)                      no integers, no floats
#   241 digamma(x)                     no integers, no floats
#   242 randn_like(x)                  ints [seed low 32, seed high 32, counter]
#   243 nb_log_prob(x, mu, theta)      floats [eps]
#   244 zinb_log_prob(x, mu, theta, pi_logits)  floats [eps]
#   245 poisson_log_prob(x, rate)      no integers, no floats
#   246 gamma_sample(concentration, rate)  ints [seed low 32, seed high 32, counter]   (lane scvi-2, no gradient)
#   247 poisson_sample(rate)           ints [seed low 32, seed high 32, counter]       (lane scvi-2, no gradient)
#   248 bernoulli(p)                   ints [seed low 32, seed high 32, counter]       (lane onnx-ops-5, no gradient:
#                                      ONNX Bernoulli with a seed, the importer's node; no public Session method)
#   320 log1p(x), 321 expm1(x), 322 arctan(x), 323 arcsin(x), 324 tan(x)   no integers, no floats (audit w1474a: the codes a
#                                      program the library wrote holds them by, src/equations/expr.mojo; a Session that loads one
#                                      replays them, their gradient and their recorded backward; no public Session method)
# 249 reserved. randn_like, gamma_sample, poisson_sample and bernoulli are the family's random nodes
# (autograd/program_random.mojo program_node_random): a training replay advances their counter. A backward that
# needs the gradient of a draw's parameters is refused (autograd/ops_api.mojo `_drawn`, lane w1097: it was a silent 0).
from sequence.exec_trait import Exec
from autograd.tape import Tape, Tensor
from autograd.constant_operand import constant_operand  # lane w1097
from autograd.special_fn import SPF_LGAMMA, SPF_DIGAMMA, SPF_NB, SPF_ZINB, SPF_POISSON
from autograd.special_api import spf_unary, spf_randn_like, spf_count_log_prob, spf_gamma_sample, spf_poisson_sample
from autograd.special_api import spf_bernoulli  # lane onnx-ops-5
# audit w1474a: the five functions of a program the library wrote
from autograd.op_declared import OPC_ELEMENTARY, OPC_ELEMENTARY_LAST, op_is_elementary
from autograd.program_tools import program_op_name
from autograd.special_api import spf_elementary
from core.elementary_words import EW_CODE, EW_COUNT

comptime OPS_SPF_LGAMMA = 240
comptime OPS_SPF_DIGAMMA = 241
comptime OPS_SPF_RANDN_LIKE = 242
comptime OPS_SPF_NB_LOG_PROB = 243
comptime OPS_SPF_ZINB_LOG_PROB = 244
comptime OPS_SPF_POISSON_LOG_PROB = 245
comptime OPS_SPF_GAMMA_SAMPLE = 246
comptime OPS_SPF_POISSON_SAMPLE = 247
comptime OPS_SPF_BERNOULLI = 248  # lane onnx-ops-5
comptime OPS_SPF_FIRST = 240
comptime OPS_SPF_LAST = 249


def spf_session_name(code: Int) -> String:
    """The public name of session code `code` (240..245), for the program tools and refusals."""
    if code == OPS_SPF_LGAMMA:
        return "lgamma"
    if code == OPS_SPF_DIGAMMA:
        return "digamma"
    if code == OPS_SPF_RANDN_LIKE:
        return "randn_like"
    if code == OPS_SPF_NB_LOG_PROB:
        return "nb_log_prob"
    if code == OPS_SPF_ZINB_LOG_PROB:
        return "zinb_log_prob"
    if code == OPS_SPF_POISSON_LOG_PROB:
        return "poisson_log_prob"
    if code == OPS_SPF_GAMMA_SAMPLE:
        return "gamma_sample"
    if code == OPS_SPF_POISSON_SAMPLE:
        return "poisson_sample"
    if code == OPS_SPF_BERNOULLI:
        return "bernoulli"
    if op_is_elementary(code):
        return program_op_name(code)
    return "op_" + String(code)


def _spf_seed(name: String, ints: List[Int]) raises -> UInt64:
    var lo = ints[0]
    var hi = ints[1]
    if lo < 0 or hi < 0 or lo > 0xFFFFFFFF or hi > 0xFFFFFFFF:
        raise Error("ValueError: ops: " + name + ": the seed words must be 32-bit non-negative values")
    return (UInt64(hi) << 32) | UInt64(lo)


def _spf_need(name: String, n: Int, want: Int, ni: Int, want_i: Int, nf: Int, want_f: Int) raises:
    if n != want or ni != want_i or nf != want_f:
        raise Error("ValueError: ops: " + name + " takes " + String(want) + " tensors, " + String(want_i)
                    + " integers and " + String(want_f) + " floats; got " + String(n) + ", " + String(ni)
                    + " and " + String(nf))


def spf_session_op[E: Exec](
    mut tape: Tape, mut ex: E, code: Int, x: List[Tensor], ints: List[Int], fs: List[Float32],
) raises -> Tensor:
    """Record session operation `code` (240..245) on the tape. The caller has refused integer (ids) tensors."""
    var name = spf_session_name(code)
    var n = len(x)
    if code == OPS_SPF_LGAMMA or code == OPS_SPF_DIGAMMA:
        _spf_need(name, n, 1, len(ints), 0, len(fs), 0)
        return spf_unary(tape, ex, x[0], SPF_LGAMMA if code == OPS_SPF_LGAMMA else SPF_DIGAMMA)
    if code == OPS_SPF_RANDN_LIKE:
        _spf_need(name, n, 1, len(ints), 3, len(fs), 0)
        var lo = ints[0]
        var hi = ints[1]
        if lo < 0 or hi < 0 or lo > 0xFFFFFFFF or hi > 0xFFFFFFFF:
            raise Error("ValueError: ops: randn_like: the seed words must be 32-bit non-negative values")
        return spf_randn_like(tape, ex, x[0], (UInt64(hi) << 32) | UInt64(lo), ints[2])
    # lane w1097: the counts x of the three likelihoods take no gradient: refused where they require one (it was a 0)
    if code == OPS_SPF_NB_LOG_PROB:
        _spf_need(name, n, 3, len(ints), 0, len(fs), 1)
        constant_operand[OPS_SPF_NB_LOG_PROB, 0](tape, x[0], "nb_log_prob", "the counts x")
        return spf_count_log_prob(tape, ex, SPF_NB, x, fs[0])
    if code == OPS_SPF_ZINB_LOG_PROB:
        _spf_need(name, n, 4, len(ints), 0, len(fs), 1)
        constant_operand[OPS_SPF_ZINB_LOG_PROB, 0](tape, x[0], "zinb_log_prob", "the counts x")
        return spf_count_log_prob(tape, ex, SPF_ZINB, x, fs[0])
    if code == OPS_SPF_POISSON_LOG_PROB:
        _spf_need(name, n, 2, len(ints), 0, len(fs), 0)
        constant_operand[OPS_SPF_POISSON_LOG_PROB, 0](tape, x[0], "poisson_log_prob", "the counts x")
        return spf_count_log_prob(tape, ex, SPF_POISSON, x, Float32(0))
    if code == OPS_SPF_GAMMA_SAMPLE:
        _spf_need(name, n, 2, len(ints), 3, len(fs), 0)
        return spf_gamma_sample(tape, ex, x[0], x[1], _spf_seed(name, ints), ints[2])
    if code == OPS_SPF_POISSON_SAMPLE:
        _spf_need(name, n, 1, len(ints), 3, len(fs), 0)
        return spf_poisson_sample(tape, ex, x[0], _spf_seed(name, ints), ints[2])
    if code == OPS_SPF_BERNOULLI:
        # lane onnx-ops-5 (after every older code)
        _spf_need(name, n, 1, len(ints), 3, len(fs), 0)
        return spf_bernoulli(tape, ex, x[0], _spf_seed(name, ints), ints[2])
    if op_is_elementary(code):
        # audit w1474a (after every older code)
        comptime assert OPC_ELEMENTARY == EW_CODE and OPC_ELEMENTARY_LAST == EW_CODE + EW_COUNT - 1, "autograd/op_declared.mojo: the five codes"
        _spf_need(name, n, 1, len(ints), 0, len(fs), 0)
        return spf_elementary(tape, ex, x[0], code - EW_CODE)
    raise Error("ops: unknown operation code " + String(code))
