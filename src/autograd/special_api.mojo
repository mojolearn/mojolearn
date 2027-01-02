# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE SPECIAL-FUNCTION FAMILY ON THE TAPE (lane scvi-1, 2026-11-29): the tape ops a count-data variational model
# (scVI) needs and the tape did not have, recorded as custom nodes with first-order rules.
#
#   spf_unary(x, SPF_LGAMMA | SPF_DIGAMMA)   lgamma(x), digamma(x): one OP_SPF_UNARY launch; backward one
#                                            OP_SPF_UNARY_VJP launch (lgamma' = digamma, digamma' = trigamma).
#   spf_elementary(x, EW_*)                  log1p, expm1, arctan, arcsin, tan of x (audit w1474a: what a program the
#                                            library wrote may hold; core/elementary_words.mojo): one launch of a
#                                            kernel of their own; backward one.
#   spf_randn_like(x, seed, counter)         a standard-normal tensor of x's shape (no gradient): one OP_SPF_RANDN
#                                            launch; the reparameterised sample is mu + sigma * eps with the
#                                            tape's own multiply and add, so its gradient is theirs.
#   spf_count_log_prob(kind, x, mu, theta, pi, eps)
#                                            the elementwise NB / ZINB / Poisson log-likelihood of counts x (one
#                                            OP_SPF_COUNT_FWD launch); backward one OP_SPF_COUNT_VJP launch that
#                                            writes every operand's destination (x's is +0.0). The operands share
#                                            one shape: a per-gene theta is broadcast first with the tape's expand,
#                                            whose gradient is the tape's fixed-order fold.
# What the tape already had and is reused, not rewritten: softplus (autograd/import_ops.mojo IMP_SOFTPLUS),
# logsumexp (autograd/session_ops_extra.mojo), exp, log, the elementwise binaries and the reductions.
#
# TAGS 204 (SPF_TAG_UNARY) and 205 (SPF_TAG_COUNT), in the import family's tag range (autograd/import_api.mojo
# IMP_TAG_FIRST..IMP_TAG_LAST), answered by SpecialRules from ImportRules' branch that no older tag reaches (after
# NnScatterRules and QkvRules), so every rule set built on ImportRules (sessions, Program.fit, Sequential's
# ModelRules) differentiates them and no existing tag pays a compare. A second-order backward writes lgamma's and
# digamma's VJPs as nodes (autograd/higher_import.mojo, lane w1301c) and refuses the count likelihoods by name
# (autograd/higher_ops.mojo).
#
# Nothing here is launched per row or per element; one launch a forward and one a backward, any shape.
from sequence.exec_trait import Exec
from sequence.ops import FP, Args, OP_FILL, dummy_ptr
from autograd.tape import Tape, Tensor, BackwardRules
from autograd.rankn import ShapeN
from autograd.special_fn import SPF_LGAMMA, SPF_DIGAMMA, SPF_NB, SPF_ZINB, SPF_POISSON
from autograd.special_fn import SPF_TRIGAMMA  # lane w1301c
from autograd.special_ops import (
    OP_SPF_UNARY, OP_SPF_UNARY_VJP, OP_SPF_RANDN, OP_SPF_COUNT_FWD, OP_SPF_COUNT_VJP,
    spf_seed_args,
    OP_SPF_GAMMA_DRAW, OP_SPF_POISSON_DRAW, OP_SPF_ZI_ZERO, OP_SPF_LN_MEAN, OP_SPF_CSR_ROWS, OP_SPF_TAKE_COLS,
)
from autograd.special_ops import OP_SPF_BERNOULLI  # lane onnx-ops-5
from autograd.special_ops import OP_SPF_TRIGAMMA_VJP  # audit w1333: the trigamma node's VJP, its own kernel
from autograd.special_ops import OP_SPF_ELEMENTARY, OP_SPF_ELEMENTARY_VJP  # audit w1474a
from core.elementary_words import EW_COUNT, elementary_of_value

comptime SPF_TAG_UNARY = 204
comptime SPF_TAG_COUNT = 205
comptime SPF_TAG_FIRST = 204
comptime SPF_TAG_LAST = 205
#: the saved kind of a node of SPF_TAG_UNARY that is function k of core/elementary_words.mojo: this + k (the kinds below it are
#: autograd/special_fn.mojo's: lgamma, digamma, trigamma)
comptime SPF_ELEMENTARY = 16

#: scvi-tools' guard inside the NB / ZINB logarithms
comptime SPF_EPS_DEFAULT = Float32(1.0e-8)


def _spf_same(a: ShapeN, b: ShapeN) -> Bool:
    if a.ndim != b.ndim:
        return False
    for k in range(a.ndim):  # small-loop(ndim <= 8: tensor rank, shape metadata)
        if a.d[k] != b.d[k]:
            return False
    return True


def spf_unary[E: Exec](mut tape: Tape, mut ex: E, x: Tensor, kind: Int) raises -> Tensor:
    """lgamma(x) (kind SPF_LGAMMA) or digamma(x) (SPF_DIGAMMA) elementwise: x's shape, one launch. SPF_TRIGAMMA
    (lane w1301c): the trigamma, which the recorded backward of a digamma node makes (autograd/higher_import.mojo)."""
    if kind != SPF_LGAMMA and kind != SPF_DIGAMMA and kind != SPF_TRIGAMMA:
        raise Error("special: unknown unary kind " + String(kind))
    var s = tape.shape_of(x)
    var n = s.count()
    var src = tape.value_of(ex, x)
    var output = tape.reserve(ex, n)
    var a = Args()
    a.p0 = src
    a.p1 = output
    a.i1 = kind
    ex.launch[OP_SPF_UNARY](a, n)
    var saved = Args()
    saved.i0 = n
    saved.i1 = kind
    return tape.custom_nd(ex, [x], output, s, SPF_TAG_UNARY, saved)


def spf_elementary[E: Exec](mut tape: Tape, mut ex: E, x: Tensor, function: Int) raises -> Tensor:
    """log1p, expm1, arctan, arcsin or tan (core/elementary_words.mojo EW_*) elementwise: x's shape, one OP_SPF_ELEMENTARY launch;
    backward one OP_SPF_ELEMENTARY_VJP launch (audit w1474a). A node of SPF_TAG_UNARY whose saved kind is SPF_ELEMENTARY + the
    function."""
    if function < 0 or function >= EW_COUNT:
        raise Error("special: unknown elementary function " + String(function))
    var s = tape.shape_of(x)
    var n = s.count()
    var src = tape.value_of(ex, x)
    var output = tape.reserve(ex, n)
    var a = Args()
    a.p0 = src
    a.p1 = output
    a.i1 = function
    ex.launch[OP_SPF_ELEMENTARY](a, n)
    var saved = Args()
    saved.i0 = n
    saved.i1 = SPF_ELEMENTARY + function
    return tape.custom_nd(ex, [x], output, s, SPF_TAG_UNARY, saved)


def spf_randn_like[E: Exec](mut tape: Tape, mut ex: E, x: Tensor, seed: UInt64, counter: Int) raises -> Tensor:
    """A tensor of x's shape holding standard-normal words drawn from the neural stream at (seed, counter): a pure
    function of (seed, counter, element). It takes no gradient; x's values are not read. Use a new counter for
    every training step (Program.fit advances it from the captured one each step, as it does a dropout's)."""
    if counter < 0:
        raise Error("ValueError: randn_like: counter must be in [0, 2^63)")
    var s = tape.shape_of(x)
    var n = s.count()
    var output = tape.reserve(ex, n)
    var a = spf_seed_args(seed, counter)
    a.p0 = output
    ex.launch[OP_SPF_RANDN](a, n)
    return tape.variable_nd(ex, output, s, False)


def spf_gamma_sample[E: Exec](
    mut tape: Tape, mut ex: E, alpha: Tensor, rate: Tensor, seed: UInt64, counter: Int,
) raises -> Tensor:
    """Gamma(concentration, rate) draws of alpha's shape (lane scvi-2; autograd/special_fn.mojo spf_gamma_draw):
    one OP_SPF_GAMMA_DRAW launch, a pure function of (seed, counter, element, operands); no gradient."""
    if counter < 0:
        raise Error("ValueError: gamma_sample: counter must be in [0, 2^63)")
    var s = tape.shape_of(alpha)
    if not _spf_same(tape.shape_of(rate), s):
        raise Error("ValueError: gamma_sample: concentration and rate must have the same shape (use expand)")
    var n = s.count()
    var output = tape.reserve(ex, n)
    var a = spf_seed_args(seed, counter)
    a.p0 = tape.value_of(ex, alpha)
    a.p1 = tape.value_of(ex, rate)
    a.p2 = output
    ex.launch[OP_SPF_GAMMA_DRAW](a, n)
    return tape.variable_nd(ex, output, s, False)


def spf_poisson_sample[E: Exec](mut tape: Tape, mut ex: E, rate: Tensor, seed: UInt64, counter: Int) raises -> Tensor:
    """Poisson(rate) counts (float32 integers) of rate's shape (lane scvi-2; spf_poisson_draw): one
    OP_SPF_POISSON_DRAW launch; no gradient."""
    if counter < 0:
        raise Error("ValueError: poisson_sample: counter must be in [0, 2^63)")
    var s = tape.shape_of(rate)
    var n = s.count()
    var output = tape.reserve(ex, n)
    var a = spf_seed_args(seed, counter)
    a.p0 = tape.value_of(ex, rate)
    a.p1 = output
    ex.launch[OP_SPF_POISSON_DRAW](a, n)
    return tape.variable_nd(ex, output, s, False)


def spf_bernoulli[E: Exec](mut tape: Tape, mut ex: E, p: Tensor, seed: UInt64, counter: Int) raises -> Tensor:
    """Bernoulli(p) draws (1.0 or 0.0) of p's shape (lane onnx-ops-5: ONNX Bernoulli with a seed; special_ops.mojo
    op_spf_bernoulli): one OP_SPF_BERNOULLI launch, a pure function of (seed, counter, element, p); no gradient."""
    if counter < 0:
        raise Error("ValueError: bernoulli: counter must be in [0, 2^63)")
    var s = tape.shape_of(p)
    var n = s.count()
    var output = tape.reserve(ex, n)
    var a = spf_seed_args(seed, counter)
    a.p0 = tape.value_of(ex, p)
    a.p1 = output
    ex.launch[OP_SPF_BERNOULLI](a, n)
    return tape.variable_nd(ex, output, s, False)


def spf_zi_zero_into[E: Exec](mut ex: E, counts: FP, logits: FP, n: Int, seed: UInt64, counter: Int) raises:
    """Zero-inflate n counts in place (lane scvi-2; spf_zi_zero): one OP_SPF_ZI_ZERO launch. The posterior
    predictive sample of a ZINB model calls it after its Poisson draw, on another counter."""
    if counter < 0:
        raise Error("ValueError: zero inflation: counter must be in [0, 2^63)")
    var a = spf_seed_args(seed, counter)
    a.p0 = counts
    a.p1 = logits
    ex.launch[OP_SPF_ZI_ZERO](a, n)


# ---------------------------------------------------------------- lane scvi-3: sparse rows, columns, the ln mean
@fieldwise_init
struct SpfCsr(ImplicitlyCopyable, Movable):
    """A CSR matrix on the executor (lane scvi-3): `indptr` (rows + 1 int32 words), `indices` (nnz int32 words),
    `data` (nnz float32), `cols` columns. Its structure was checked at admission (core/csr_structure_check.mojo);
    the owner of the three buffers frees them. `rows` 0 is no matrix (a dense input)."""
    var indptr: FP
    var indices: FP
    var data: FP
    var rows: Int
    var cols: Int
    var nnz: Int


def spf_no_csr() -> SpfCsr:
    return SpfCsr(dummy_ptr(), dummy_ptr(), dummy_ptr(), 0, 0, 0)


def spf_csr_rows_into[E: Exec](
    mut ex: E, csr: SpfCsr, table: FP, table_offset: Int, has_table: Bool, order: FP, has_order: Bool,
    start: Int, count: Int, dst: FP,
) raises:
    """`count` rows of `csr` as dense float32 rows at `dst` (count, csr.cols): destination row b is CSR row
    table[table_offset + order[start + b]] (each index only when given; float32 row numbers, as permutation and
    gather_rows hold them). Two launches whatever the count: one OP_FILL of the block, one OP_SPF_CSR_ROWS (a
    thread a row)."""
    if count < 1:
        return
    var f = Args()
    f.p0 = dst
    f.f0 = Float32(0)
    ex.launch[OP_FILL](f, count * csr.cols)
    var a = Args()
    a.p0 = csr.indptr
    a.p1 = csr.indices
    a.p2 = csr.data
    a.p3 = dst
    if has_table:
        a.p4 = table
    if has_order:
        a.p5 = order
    a.i0 = csr.cols
    a.i1 = start
    a.i2 = 1 if has_table else 0
    a.i3 = 1 if has_order else 0
    a.i4 = table_offset
    ex.launch[OP_SPF_CSR_ROWS](a, count)


def spf_take_cols_into[E: Exec](mut ex: E, src: FP, width: Int, cols: FP, kept: Int, rows: Int, dst: FP) raises:
    """dst (rows, kept) = the columns `cols` (float32 column numbers) of src (rows, width): one launch."""
    var a = Args()
    a.p0 = src
    a.p1 = cols
    a.p2 = dst
    a.i0 = width
    a.i1 = kept
    ex.launch[OP_SPF_TAKE_COLS](a, rows * kept)


def spf_ln_mean_into[E: Exec](
    mut ex: E, q_m: FP, q_v: FP, rows: Int, k_dim: Int, draws: Int, first_cell: Int, seed: UInt64, counter: Int,
    dst: FP, scratch: FP, scale: FP,
) raises:
    """The mean over `draws` logistic-normal draws of each row (special_ops.op_spf_ln_mean): ONE launch for every
    draw of every row; `scratch` and `scale` hold rows * k_dim words each."""
    if counter < 0:
        raise Error("ValueError: logistic-normal mean: counter must be in [0, 2^63)")
    if draws < 1:
        raise Error("ValueError: mc_samples must be a positive integer")
    var a = spf_seed_args(seed, counter)
    a.p0 = q_m
    a.p1 = q_v
    a.p2 = dst
    a.p3 = scratch
    a.p4 = scale
    a.i6 = k_dim
    a.i7 = draws
    a.i8 = first_cell
    ex.launch[OP_SPF_LN_MEAN](a, rows)


def spf_count_name(kind: Int) -> String:
    if kind == SPF_NB:
        return "nb_log_prob"
    if kind == SPF_ZINB:
        return "zinb_log_prob"
    return "poisson_log_prob"


def spf_count_log_prob[E: Exec](
    mut tape: Tape, mut ex: E, kind: Int, operands: List[Tensor], eps: Float32,
) raises -> Tensor:
    """The elementwise log-likelihood of counts under model `kind`: operands [x, mu] (SPF_POISSON),
    [x, mu, theta] (SPF_NB) or [x, mu, theta, pi_logits] (SPF_ZINB), every one of x's shape. One launch; the
    gradient reaches mu, theta and pi (autograd/special_fn.mojo header)."""
    var want = 2 if kind == SPF_POISSON else (3 if kind == SPF_NB else 4)
    if kind != SPF_POISSON and kind != SPF_NB and kind != SPF_ZINB:
        raise Error("special: unknown count model " + String(kind))
    var name = spf_count_name(kind)
    if len(operands) != want:
        raise Error("ValueError: " + name + " takes " + String(want) + " tensors, got " + String(len(operands)))
    if not (eps >= Float32(0)) or not (eps < Float32(1)):
        raise Error("ValueError: " + name + ": eps must be in [0, 1)")
    var s = tape.shape_of(operands[0])
    for k in range(1, want):  # small-loop(operands: two to four tensors): shape metadata
        if not _spf_same(tape.shape_of(operands[k]), s):
            raise Error("ValueError: " + name + ": every operand must have x's shape (expand a per-gene parameter "
                        + "first); operand " + String(k) + " differs")
    var n = s.count()
    var a = Args()
    a.p0 = tape.value_of(ex, operands[0])
    a.p1 = tape.value_of(ex, operands[1])
    if want >= 3:
        a.p2 = tape.value_of(ex, operands[2])
    if want == 4:
        a.p3 = tape.value_of(ex, operands[3])
    var output = tape.reserve(ex, n)
    a.p4 = output
    a.i1 = kind
    a.f0 = eps
    ex.launch[OP_SPF_COUNT_FWD](a, n)
    var saved = Args()
    saved.i0 = n
    saved.i1 = kind
    saved.f0 = eps
    return tape.custom_nd(ex, operands, output, s, SPF_TAG_COUNT, saved)


@fieldwise_init
struct SpecialRules(BackwardRules, ImplicitlyCopyable, Movable):
    """The VJPs of lgamma / digamma (tag 204) and the count log-likelihoods (tag 205)."""

    @staticmethod
    def owns(tag: Int) -> Bool:
        return tag >= SPF_TAG_FIRST and tag <= SPF_TAG_LAST

    def supports(self, tag: Int) -> Bool:
        return tag >= SPF_TAG_FIRST and tag <= SPF_TAG_LAST

    def zeroed_destination(self, tag: Int, saved: Args, edge: Int) -> Bool:
        # both VJP kernels write every word of every destination
        return False

    def writes_total(self, tag: Int, saved: Args, edge: Int) -> Bool:
        return False

    def reads(self, tag: Int, saved: Args, edge: Int, k: Int) -> Bool:
        # `BackwardRules.reads` (the version counter; audit of lane w1009), from `apply` below: both launches are
        # handed the node's inputs and the upstream, never its result (lgamma's derivative is digamma of the input,
        # digamma's the trigamma of it; a count log-likelihood's are formulas of its operands): every input. Audit w1474a: expm1's
        # and tan's read the result and no input
        if tag == SPF_TAG_UNARY and saved.i1 >= SPF_ELEMENTARY and elementary_of_value(saved.i1 - SPF_ELEMENTARY):
            return k == -1
        return k >= 0

    def apply[E: Exec](
        self, mut ex: E, tag: Int, saved: Args, output: FP, upstream: FP,
        inputs: List[FP], gradients: List[FP], rows: List[Int], cols: List[Int],
    ) raises:
        if tag == SPF_TAG_UNARY:
            if saved.i1 == SPF_TRIGAMMA:
                # audit w1333: the trigamma node (a recorded backward of digamma alone makes one) has its VJP in a
                # kernel of its own, so that the kernel below holds lgamma's and digamma's words alone. One compare a
                # backward of a special unary node, before its launch. (Stated before the launch below, whose
                # statements two fault patches read as they stand: autograd/checks/sabotage/coverage_special_digamma_*)
                var third = Args()
                third.p0 = inputs[0]
                third.p2 = upstream
                third.p3 = gradients[0]
                ex.launch[OP_SPF_TRIGAMMA_VJP](third, saved.i0)
                return
            if saved.i1 >= SPF_ELEMENTARY:  # audit w1474a: one compare more, before the launch of the backward of lgamma and digamma
                var own = Args()
                own.i1 = saved.i1 - SPF_ELEMENTARY
                own.p0 = inputs[0]
                if elementary_of_value(own.i1):
                    own.p0 = output
                own.p2 = upstream
                own.p3 = gradients[0]
                ex.launch[OP_SPF_ELEMENTARY_VJP](own, saved.i0)
                return
            var a = Args()
            a.p0 = inputs[0]
            a.p2 = upstream
            a.p3 = gradients[0]
            a.i1 = saved.i1
            ex.launch[OP_SPF_UNARY_VJP](a, saved.i0)
            return
        if tag == SPF_TAG_COUNT:
            var kind = saved.i1
            var a = Args()
            a.p0 = inputs[0]
            a.p1 = inputs[1]
            a.p5 = upstream
            a.p6 = gradients[0]
            a.p7 = gradients[1]
            if kind != SPF_POISSON:
                a.p2 = inputs[2]
                a.p8 = gradients[2]
            if kind == SPF_ZINB:
                a.p3 = inputs[3]
                a.p9 = gradients[3]
            a.i1 = kind
            a.f0 = saved.f0
            ex.launch[OP_SPF_COUNT_VJP](a, saved.i0)
            return
        raise Error("special rules: unknown tag")
