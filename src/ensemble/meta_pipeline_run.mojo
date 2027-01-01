# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PIPELINE KIND'S RUN (lane w25-pipeline, 2026-12-12; Andrew: "it should be in core no?"): scikit-learn's
Pipeline as a META member kind (core/meta_words.mojo META_PIPE_CLASSIFIER 17 / META_PIPE_REGRESSOR 18), its nested
members the steps that are not 'passthrough' / None, in step order, in the META state's own `plans` / `states` (so
the META machinery's export, import, restore walk, digest, archive, clone, `estimators_`-style results and nested
`step__param` get / set_params serve it unchanged: ensemble/ensemble_member.mojo calls these bodies, holds nothing
here). Imports no META member: plain functions over the nested plans, masks, states and the kind's words.

THE WORDS (the plan entry's settings words, `MetaPlanSlot.words`, written by ensemble/meta_admit_pipeline.mojo):
[0] the step count S (>= 1), then one word per step: the index of its nested plan, or PIPE_PASSTHROUGH (-1) for a
step given as 'passthrough' or None (scikit-learn treats both alike). The declared final step is step S - 1; the
LAST FITTED step is the last step that is not passthrough (-1: every step is passthrough).

THE NODES (`PipeNodes`, lane w887): the fitted steps as ONE CHAIN of whole steps (core/member_chain.mojo), resolved from
the words when the state is made (`pipe_nodes`): each step's plan and mask, what follows it, whether its block may stay
on the device, and what the Pipeline answers. A fit and a call walk the resolved steps; the chaining itself is that
module's.
FIT (`pipe_fit`, scikit-learn's `Pipeline.fit`: `_fit` then the final's fit): each fitted step in order is fitted on
the current block (the caller's X for the first one), with y as the step reads it (`_step_y`), its own construction
words (core/member_abi.mojo `member_fit_own`), and every step before the last fitted one sends the training rows
through its TRANSFORM (`member_step_through`) into the next block. A step's float32 output is the next block as it is (no
copy); another dtype is rounded once to float32 (core/member_convert.mojo `member_convert`), the rounding the C
admission of the next estimator's X makes when the steps are run by hand, so the answer equals the steps run by
hand bit for bit. The blocks live in the META state until its next fit or FREE (a nested state may borrow its fit
block: THE LIFETIME RULE). A fit_output (fit_transform, fit_predict) is the last fitted step's own fit output into
the caller's dst (scikit-learn's `fit_transform` / `fit_predict` of the final step on the transformed rows).
PREDICT / PREDICT_PROBA / DECISION / SCORE / SCORE_SAMPLES / TRANSFORM (`pipe_call`): X through every fitted step
before the last fitted one (`member_step_through`), then the last fitted step's own call into the caller's dst (transform), or
the declared final's (every other call; a passthrough final has none: refused in the ABI's words).
predict_log_proba: PREDICT_PROBA with MEMBER_FAMILY_QUERY and block PIPE_QUERY_LOG_PROBA, the final's probabilities
then their natural log in their own dtype by the product's identical log (checks/numerics.mojo `identical_log` /
`identical_log64`: the same bits on every vendor; scikit-learn's ClassifierMixin `predict_log_proba` is log of
predict_proba), row tasks on the host cores over the caller's host dst.
A TABLE X WITH COLUMNS OF TEXTS (lane w938a; `_texts_first`): the first fitted step reads them (an encoder, a
ColumnTransformer or another composition that does); every block after it is numbers.
A SPARSE BLOCK (lane w1095; core/member_abi.mojo MEMBER_CAN_X_CSR): a step made to answer a sparse matrix, before one that
reads a CSR, hands on the entries its transform stores (`ChainStep.csr`, core/member_chain.mojo `member_step_csr`), never
rows x columns words (a FeatureUnion, a ColumnTransformer or a Pipeline as the step: where its fit made its answer one); and
a sparse X given to the Pipeline goes to its first fitted step as it is when that step reads one.
On a GPU route the entries stay in hand-off slots where the step leaves them there and the next one reads them there
(MEMBER_DEVICE_DST_CSR; `ChainStep.csr_there`); a CSR made on the host (a vectorizer's counts) goes up once, with the step
that reads it, and `execution_` and the step's notice say so.
DOCUMENTS (audit w1095a; MEMBER_X_DOCUMENTS): a Pipeline whose first fitted step is a text vectorizer takes a list of texts,
which that step alone reads; its fit answers the training rows' CSR too (`ChainStep.csr_fit`).
SCORE of a final step without a member SCORE: composed from its PREDICT (accuracy over the class codes for a
classifier, R^2 for a regressor, weighted when weights are given), as the core scores the class itself
(`meta_score_composed`, ONE BODY with THE RFE KIND's composed score).
INVERSE_TRANSFORM (`pipe_inverse`): the fitted steps in reverse, the first fitted step writing the caller's dst.

DATA STAYS WHERE IT IS: on the host column the only copy between steps is a non-float32 output's one rounding (the
next estimator's own admission). On a GPU route (lane w29-device-io, THE DEVICE HAND-OFF: core/member_abi.mojo,
core/member_device_io.mojo) a block between two steps is a HAND-OFF SLOT when the producing step writes its TRANSFORM
dst on the device (MEMBER_DEVICE_DST_TRANSFORM) and the consuming step reads its X there for every call the chain
makes of it (FIT and its TRANSFORM of the training rows; at a call its TRANSFORM, or the final's operation): the
block never visits the host. Otherwise the block is a host block, as on the host column, and every step that keeps
the chain on host views is NAMED at fit (`_host_step_notices`: one MEMBER_NOTICE_HOST_STEP fit notice per step and
operation, raised in that step's context), so the remaining host steps are visible, never silent. The slots of one
fit or call are the carrier's and are freed when it returns (a hand-off X is never kept by a FIT: a kind that
keeps its rows copies them on the device). A slot holds the bytes the host block holds: the same bits as the steps run by hand.

PARALLEL: the steps are serial by nature (each reads its predecessor's output); each step's member runs its own work
on every core. Cost (AGENTS.md "Care"): per fit and per call, one OUTPUTS question and one block per transforming step
(the transform output itself) and nothing per row outside the members' kernels and the one rounding pass.
"""
# the log of a probability block: the one pass, by the product's identical log (the same bits on every vendor)
from core.log_words import log_words32, log_words64
from core.abi.abi_core import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_call_of, member_new, member_outputs, member_output_dtype,
    member_outputs_of, member_unsupported, MEMBER_DTYPE_UNSAID, MEMBER_FAMILY_QUERY, MEMBER_OP_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_SCORE, MEMBER_OP_TRANSFORM, MEMBER_OP_INVERSE_TRANSFORM, MEMBER_CAN_FIT,
    MEMBER_CAN_PREDICT, MEMBER_CAN_PREDICT_PROBA, MEMBER_CAN_DECISION, MEMBER_CAN_SCORE, MEMBER_CAN_TRANSFORM,
    MEMBER_CAN_INVERSE_TRANSFORM, MEMBER_CAN_SCORE_SAMPLES, MEMBER_CAN_EXPORT, MEMBER_CAN_IMPORT, MEMBER_CAN_CLASSIFIER,
    MEMBER_CAN_MULTI_OUTPUT, MEMBER_CAN_NOTICES, MEMBER_BORROWS_FIT, MEMBER_GIL_FREE, MEMBER_GIL_DOOR, MEMBER_IGNORES_Y,
)
from core.abi.abi_nested import member_call_staged, member_call_options, member_fit_own
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.abi.abi_sparse import member_said_sparse, MEMBER_OUTPUTS_ENTRIES, MEMBER_OUTPUTS_SPARSE
from core.abi.abi_residency import MEMBER_DEVICE_DST_TRANSFORM
from core.abi.abi_sparse import MEMBER_OUTPUTS_ENTRIES_F32  # lane w1108
from core.member_chain import member_writes_csr
from core.abi.abi_fit_output import MEMBER_FIT_OUTPUT_SLOT  # lane w1027: a step's own training output in a slot its fit makes
from core.abi.abi_given import MEMBER_X_TEXTS  # lane w938a: a table X with columns of texts
from core.abi.abi_given import MEMBER_Y_OPTIONAL  # a step whose fit reads y when there is one (UMAP)
from core.label_values import label_values_texts
from ensemble.meta_union_run import meta_reads_classes  # (it imports no META member)
from core.result_array import ResultArray  # a step's own training output (`_held_block`)
from core.abi.abi_core import MEMBER_CAN_TEST_ROWS, MEMBER_X_UNTESTED  # `_prove_step`
from core.abi.abi_finite import MEMBER_X_FINITE, member_x_told, member_x_told_made  # what a step is told of the rows it reads
from core.member_families import MEMBER_FAMILY_ENSEMBLE
from core.admitted_refusals import META_NONFINITE
from ensemble.missing_rows import member_nonfinite_named, member_rows_finite, member_takes_missing
from ensemble.missing_rows import member_tree_takes_missing  # lane w1101
from core.admission_table import table_numbers
from core.member_chain import (
    MemberChain, member_chain_resolve, member_chain_on_device, member_step_block, member_step_through, member_step_no_column,
    member_step_notices, member_steps_free, member_steps_refused, member_step_texts, member_step_answer, member_fit_answered,
    member_fit_slotted, member_step_csr, member_fit_csr, member_step_writes_csr, member_fit_sparse, member_step_entries,
)
from core.member_csr_x import CsrStep, csr_answer_asked, csr_slots_asked, member_csr_mark, member_documents_given
from core.abi.abi_sparse import MEMBER_CAN_X_CSR, MEMBER_X_CSR, MEMBER_X_DOCUMENTS
from core.sparse_admit import sparse_given
from core.member_convert import member_convert
from core.member_fit_handed import MemberFitViews, StepArrays  # what a step's fit is handed beside its rows and y
from core.meta_words import meta_pipe_keyword_words  # scikit-learn's refusal of a keyword that names no step
from core.member_notices import member_notice_add, MEMBER_NOTICE_HOST_STEP
from core.io.io_core import (
    MemberHandoff, member_device_x, member_device_dst, member_handoffs_free, member_is_handoff, member_word_view,
)
from core.device_route import DEVICE_CPU  # audit w1042a: `execution_`, and this fit's own answer in a slot
from core.io.io_core import member_handoff_free, member_handoff_home, member_handoff_put, member_handoff_write_view
from core.io.io_fit_output import member_slot_asked, member_slot_unmade
from core.device_array_rule import member_fit_labels_there  # `pipe_fit_labels_there`
from core.abi.abi_residency import MEMBER_DEVICE_Y_FIT  # lane w1090: `pipe_y_on_device`
from core.resident_upload_count import handoff_crossings_at, handoff_host_blocks_at
from core.host_parallel import host_parallelize
from core.native_unit_os_threads_run import native_unit_cores
from core.seam_metrics import seam_score_accuracy, seam_score_accuracy_weighted, seam_score_r2_weighted

comptime PIPE_STEPS = 0
comptime PIPE_HEAD = 1
comptime PIPE_PASSTHROUGH = -1
#: predict_log_proba of a Pipeline (core/schema/pipeline.json): PREDICT_PROBA with MEMBER_FAMILY_QUERY and this block
comptime PIPE_QUERY_LOG_PROBA = 1
#: `execution_` of a Pipeline (audit w1042a; AGENTS.md "A result can say which solver ran and where"), int32 words about its
#: last fit, COUNTED WHERE THE ROWS MOVE and not read from what a step says it can do: the blocks an estimator handed the
#: next one in host memory on a GPU (each came down and went up again: core/resident_upload_count.mojo RUC_HANDOFF_BLOCKS,
#: noted in core/member_chain.mojo where the block is made), and the times rows of a hand-off slot moved between the two
#: memories inside a step or an entry (RUC_HANDOFF, noted in core/member_device_io.mojo's three moves and beside a family's
#: own upload into a slot). Both 0 in a CPU library, which has one memory, and where every block stayed on the device: the
#: same words on every device. The counters are of the device a fit holds from its first word to its last
#: (core/device_work_lock.mojo THE COUNTS OF A DEVICE'S HOLDER), so a fit at the same time on another device, or one that
#: waits for this one, adds nothing to them (lane w1073).
comptime PIPE_RAN_BLOCKS = 0
comptime PIPE_RAN_CROSSINGS = 1
comptime PIPE_RAN_WORDS = 2

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]

#: A step that reads its target as numbers inside a classifier Pipeline is handed the labels' values, which every fit's
#: admission writes beside its codes (ensemble/meta_admit_pipeline.mojo `meta_pipe_renew`, ensemble/meta_admit_named.mojo
#: `_values_given`); a fit without them came another way.
comptime PIPE_STEP_Y_CODES = (
    "mojolearn: internal error (please report it): a classifier Pipeline's fit has no values of its labels for the step "
    "that reads y as numbers, step "
)


# ------------------------------------------------------------------ the words


@always_inline
def pipe_steps(words: List[Float64]) -> Int:
    """The step count S of a Pipeline's words (0 for words that hold none)."""
    return Int(words[PIPE_STEPS]) if len(words) > PIPE_STEPS else 0


@always_inline
def pipe_plan_at(words: List[Float64], s: Int) -> Int:
    """The nested plan index of step `s`, PIPE_PASSTHROUGH for 'passthrough' / None."""
    return Int(words[PIPE_HEAD + s])


def pipe_last_step(words: List[Float64]) -> Int:
    """The LAST FITTED step: the last step that is not passthrough (-1: none)."""
    var count = pipe_steps(words)
    var s = count - 1
    while s >= 0:  # small-loop(the steps, from the end: a handful)
        if pipe_plan_at(words, s) >= 0:
            return s
        s -= 1
    return -1


def pipe_final_plan(words: List[Float64]) -> Int:
    """The nested plan index of the declared final step (PIPE_PASSTHROUGH: a passthrough final)."""
    var count = pipe_steps(words)
    if count < 1:
        return PIPE_PASSTHROUGH
    return pipe_plan_at(words, count - 1)


def pipe_words_ok(words: List[Float64], plans: Int) -> Bool:
    """The words name S >= 1 steps, each a distinct plan index in order or a passthrough, every plan named once."""
    var count = pipe_steps(words)
    if count < 1 or len(words) != PIPE_HEAD + count:
        return False
    var next = 0
    for s in range(count):  # small-loop(the steps)
        var u = pipe_plan_at(words, s)
        if u == PIPE_PASSTHROUGH:
            continue
        if u != next:
            return False
        next += 1
    return next == plans


# ------------------------------------------------------------------ the capability mask


def pipe_mask(classifier: Bool, masks: List[Int], words: List[Float64]) -> Int:
    """The kind-exact capability mask of a Pipeline state (scikit-learn's `available_if` of each Pipeline method):
    fit always; predict / predict_proba / decision_function / score_samples / a 2-D y as the declared final step
    answers them; score when the final scores or predicts (a composed score); transform when the final transforms
    or is passthrough; inverse_transform when every fitted step has it; no sample weights (Pipeline.fit takes none,
    scikit-learn routes them by step name); MEMBER_IGNORES_Y when no step reads y; the GIL bits every step has."""
    # MEMBER_CAN_NOTICES always (lane w29-device-io): a fit on a GPU route names its host steps
    # (MEMBER_NOTICE_HOST_STEP), whichever steps carry notices of their own; one notices read per fitted Pipeline
    var mask = MEMBER_CAN_FIT | MEMBER_CAN_EXPORT | MEMBER_CAN_IMPORT | MEMBER_BORROWS_FIT | MEMBER_CAN_NOTICES
    if classifier:
        mask |= MEMBER_CAN_CLASSIFIER
    var final = pipe_final_plan(words)
    if final >= 0 and final < len(masks):
        var f = masks[final]
        mask |= f & (MEMBER_CAN_PREDICT | MEMBER_CAN_PREDICT_PROBA | MEMBER_CAN_DECISION | MEMBER_CAN_SCORE
                     | MEMBER_CAN_SCORE_SAMPLES | MEMBER_CAN_MULTI_OUTPUT)
        if (f & MEMBER_CAN_PREDICT) != 0:
            mask |= MEMBER_CAN_SCORE
        if (f & MEMBER_CAN_TRANSFORM) != 0:
            mask |= MEMBER_CAN_TRANSFORM
    else:
        mask |= MEMBER_CAN_TRANSFORM  # a passthrough final: transform is the last fitted step's (or X itself)
    var inverse = True
    var ignores = True
    var optional = True
    var free = True
    var either = True
    for u in range(len(masks)):  # driver-loop: over the fitted steps (one mask each)
        var m = masks[u]
        if (m & MEMBER_CAN_INVERSE_TRANSFORM) == 0:
            inverse = False
        if (m & MEMBER_IGNORES_Y) == 0:
            ignores = False
            optional = optional and (m & MEMBER_Y_OPTIONAL) != 0
        if (m & MEMBER_GIL_FREE) == 0:
            free = False
        if (m & (MEMBER_GIL_FREE | MEMBER_GIL_DOOR)) == 0:
            either = False
        if (m & MEMBER_CAN_NOTICES) != 0:
            mask |= MEMBER_CAN_NOTICES
    if inverse:
        mask |= MEMBER_CAN_INVERSE_TRANSFORM
    if len(masks) > 0:
        # the first fitted step reads the caller's X (`_texts_first`; a CSR or documents: module note)
        mask |= masks[0] & (MEMBER_X_TEXTS | MEMBER_CAN_X_CSR | MEMBER_X_DOCUMENTS)
        # THE DEVICE HAND-OFF (lane w999): transform's dst is the last fitted step's own (`pipe_call`), a slot too
        mask |= masks[len(masks) - 1] & MEMBER_DEVICE_DST_TRANSFORM
    if ignores:
        mask |= MEMBER_IGNORES_Y
    elif optional:
        mask |= MEMBER_Y_OPTIONAL
    if free:
        mask |= MEMBER_GIL_FREE
    elif either:
        mask |= MEMBER_GIL_DOOR
    return mask


# ------------------------------------------------------------------ the nodes


struct PipeNodes(Copyable, Movable, Defaultable):
    """A Pipeline's steps resolved once, when its state is made (module note, THE NODES)."""
    var chain: MemberChain
    #: the place in the chain of the declared final step (-1: it is passthrough, or no step is fitted)
    var final: Int
    #: what the Pipeline answers (`pipe_mask`)
    var answers: Int

    def __init__(out self):
        self.chain = MemberChain()
        self.final = -1
        self.answers = 0


def pipe_nodes(words: List[Float64], plans: List[MemberPlan], masks: List[Int], classifier: Bool) -> PipeNodes:
    """The nodes the words describe. Once per state made."""
    var numbers = List[Int]()
    var indices = List[Int]()
    for s in range(pipe_steps(words)):  # small-loop(the steps)
        var u = pipe_plan_at(words, s)
        if u >= 0:
            numbers.append(s)
            indices.append(u)
    var nodes = PipeNodes()
    nodes.chain = member_chain_resolve(plans, masks, numbers, indices)
    nodes.final = nodes.chain.last() if pipe_final_plan(words) >= 0 else -1
    nodes.answers = pipe_mask(classifier, masks, words)
    return nodes^


# ------------------------------------------------------------------ FIT


struct PipeFit(Movable):
    """What one Pipeline fit made: the nested states by plan index (0: not fitted), the training blocks between the
    steps (float32, owned by the META state from the fit's end), the fit notices in fit order (owner plan index and
    words)."""
    var states: List[Int]
    var blocks: List[List[Float32]]
    var owner: List[Int]
    var notices: List[List[Float64]]
    # lane w28-compose: a classifier pipeline's label values by class code (empty: no step reads y as numbers), and
    # which of `blocks` holds the float32 targets made of them once per fit for such steps (`_step_y`; -1: none): a
    # block, so a step that borrows its fit y keeps it alive with the state, as its X blocks (THE LIFETIME RULE)
    var label_values: List[Float64]
    var label_block: Int
    # lane w973: the pipeline ends in an estimator that reads the label -1 as no label (the code -1 of the fit's y), and a
    # step before it reads y, for which -1 is a class: the codes of y with it, the first class, in one of `blocks` (their
    # address; 0: every step reads the fit's codes), and how many classes they are of
    var step_codes: Int
    var step_classes: Int
    # audit w1087a: the table that made those codes, `step_places[c + 1]` the class of the fit's code c to such a step ([0]:
    # that of the code -1; -1: a class that no row holds), for the step's held-out labels; empty: the fit's codes are theirs
    var step_places: List[Int32]
    # lane w1001: `step__sample_weight`, the float32 weight column of each step's fit by its place in the chain (an empty one:
    # that step was given none); no lists at all for a fit given no such keyword
    var step_weights: List[List[Float32]]
    # lane w1034a: the arrays each step's fit declares that this fit's keywords gave it (core/meta_words.mojo
    # STEP_TAKES_ARRAY), as long as `step_weights`; the step that takes the held-out set, group ids and pairs of this fit's
    # own call (-1: none); and those of each step that was given its own (lane w1087: `MemberFitViews.words`; empty: none).
    # The arrays BY VIEW (the merge of lanes w1086a and w1087): where each one's words are (core/member_fit_handed.mojo AN
    # ARRAY'S WORDS), which this fit's maker keeps until it has returned; they were copies of the words
    var step_arrays: List[List[Int]]
    var views_at: Int
    var step_views: List[List[Float64]]
    # by plan index: the step's fit_transform is not its transform of the training rows (ensemble/ensemble_member.mojo
    # `_own_output`), so the next step is fitted on what its fit answered, as scikit-learn's Pipeline.fit calls
    # fit_transform on every step before the last; empty: no step's differs
    var own: List[Bool]
    # the training blocks among them that are such an answer as the step wrote it (`_held_block`), kept as `blocks` are
    var held: List[ResultArray]
    # this fit's X held a NaN or an infinity (ensemble/ensemble_member.mojo `_prove_nested_finite`), and no step so far
    # has handed on a block that is finite (`_prove_step`)
    var unproven: Bool
    # audit w1042a: what this fit answers in a slot it was asked to make (MEMBER_FIT_OUTPUT_SLOT), the caller's when the fit
    # succeeds (`pipe_fit`); and `execution_` of a fit on a GPU route (`counted`): PIPE_RAN_*
    var answer: MemberHandoff
    var counted: Bool
    var ran: List[Int32]
    # audit w1108a: by place in the chain, each step before the last that hands its block on as a CSR, asked as it was
    # fitted (`member_step_writes_csr`): the state's calls read it (`ChainStep.writes`) and ask nothing
    var writes: List[Bool]

    def __init__(out self, plans: Int):
        self.answer = MemberHandoff()
        self.counted = False
        self.ran = List[Int32]()
        self.writes = List[Bool]()
        self.own = List[Bool]()
        self.held = List[ResultArray]()
        self.unproven = False
        self.states = List[Int](length=plans, fill=0)
        self.blocks = List[List[Float32]]()
        self.owner = List[Int]()
        self.notices = List[List[Float64]]()
        self.label_values = List[Float64]()
        self.label_block = -1
        self.step_codes = 0
        self.step_classes = 0
        self.step_places = List[Int32]()
        self.step_weights = List[List[Float32]]()
        self.step_arrays = List[List[Int]]()
        self.views_at = -1
        self.step_views = List[List[Float64]]()


def pipe_y_on_device(nodes: PipeNodes, classifier: Bool) -> Bool:
    """Whether a Pipeline's fit takes its y in a hand-off slot (lane w1090; MEMBER_DEVICE_Y_FIT): the declared final step
    reads one there, as the kind the Pipeline is, and so does every step before it that reads y (lane w1143: a SelectKBest
    before a classifier; `_fit_step` brings y home for a step whose X is a host block). A compare a step, once per
    capability question."""
    if nodes.final < 0:
        return False
    var mask = nodes.chain.steps[nodes.final].mask
    if (mask & MEMBER_DEVICE_Y_FIT) == 0 or ((mask & MEMBER_CAN_CLASSIFIER) != 0) != classifier:
        return False
    for i in range(nodes.final):  # small-loop(the steps before the last)
        var step = nodes.chain.steps[i].mask
        if (step & MEMBER_IGNORES_Y) == 0 and ((step & MEMBER_DEVICE_Y_FIT) == 0
                                               or ((step & MEMBER_CAN_CLASSIFIER) != 0) != classifier):
            return False
    return True


def _y_reads(call: MemberCall, dtype: Int) -> Bool:
    """The fit's y as dense host words of `dtype`, or as words in a slot (lane w1090; the door gives one to a Pipeline that
    `pipe_y_on_device` answers for, coded and tested as a host y is)."""
    return call.y.dense_host(dtype) or (member_is_handoff(call.y) and call.y.dtype == dtype)


def pipe_fit_check(masks: List[Int], words: List[Float64], call: MemberCall, classifier: Bool) raises:
    """A Pipeline FIT's y and weights checks, in scikit-learn's words, before anything is fitted (CHECK FIRST): y's
    rows against X's; a classifier pipeline's y one column of class codes with its count; a regressor pipeline's y
    float32 (several columns only when the final step takes them); no y when a step reads one (check_X_y's words);
    no sample weights (Pipeline.fit takes none: they are its steps', stepname__sample_weight, `PipeFit.step_weights`)."""
    if call.y.given() and call.y.rows != call.x.rows:
        raise Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(call.x.rows)
                    + ", " + String(call.y.rows) + "]")
    var reads_y = False
    for u in range(len(masks)):  # small-loop(the fitted steps)
        if (masks[u] & (MEMBER_IGNORES_Y | MEMBER_Y_OPTIONAL)) == 0:
            reads_y = True
    if not call.y.given():
        if reads_y:
            raise Error("ValueError: estimator requires y to be passed, but the target y is None")
    elif classifier:
        if not _y_reads(call, MEMBER_I32) or call.y.cols != 1:
            raise Error("TypeError: a Pipeline member reads y as one dense host column of int32 class codes")
        if call.classes < 1:
            raise Error("mojolearn: internal error (please report it): a Pipeline member needs its class count at fit")
    elif call.classes > 0:
        # the fit's admission coded a y of texts (ensemble/meta_admit_pipeline.mojo `meta_pipe_renew`)
        if not call.y.dense_host(MEMBER_I32) or call.y.cols != 1 or not meta_reads_classes(masks):
            raise Error("TypeError: a Pipeline member reads y as one dense host column of int32 class codes")
    else:
        var final = pipe_final_plan(words)
        var multi = final >= 0 and final < len(masks) and (masks[final] & MEMBER_CAN_MULTI_OUTPUT) != 0
        if not _y_reads(call, MEMBER_F32) or (call.y.cols != 1 and not multi):
            raise Error("TypeError: a Pipeline member reads y as dense host float32 targets")
    if call.weights.given():
        raise Error(meta_pipe_keyword_words(String("sample_weight")))


def _step_y(mask: Int, classifier: Bool, call: MemberCall, mut step: MemberCall, s: Int, before: Bool,
            mut out: PipeFit) raises:
    """The y step `s` is fitted on: none for a step whose fit reads no target; the fit's class codes with their count
    (classifier pipeline) or its float32 targets (any other), as scikit-learn hands every step the pipeline's y. A
    step of a classifier pipeline that reads y as numbers (lane w28-compose) gets the labels' VALUES, one float32 per
    row (`out.label_values` by class code, written by the fit-time admission; made once per fit into one of
    `out.blocks`, which the state keeps). A step before one that reads -1 as no label reads -1 as a class, or its value
    (`out.step_codes`; the values then start with -1's)."""
    if (mask & MEMBER_IGNORES_Y) != 0 or not call.y.given():
        return
    var step_classifier = (mask & MEMBER_CAN_CLASSIFIER) != 0
    if classifier and not step_classifier:
        if len(out.label_values) == 0 or not call.y.dense_host(MEMBER_I32):
            raise Error(String(PIPE_STEP_Y_CODES) + String(s))
        if label_values_texts(out.label_values):  # (the admission refuses such a fit first, naming the text)
            raise Error("ValueError: could not convert string to float: step " + String(s) + " reads y as numbers")
        if out.label_block < 0:
            # each row's label value by its class code, row tasks across the host cores (was one serial pass over the
            # rows); a code outside the values flags its task and is refused after the tasks
            var n = call.y.rows
            var k = len(out.label_values)
            var numbers = List[Float32](capacity=k)  # (a target is float32)
            for c in range(k):  # small-loop(the classes)
                numbers.append(Float32(out.label_values[c]))
            var targets = List[Float32](length=max(n, 1), fill=Float32(0.0))
            var tasks = max(1, min(n, native_unit_cores()))
            var per = (n + tasks - 1) // tasks
            var flags = List[UInt8](length=tasks, fill=UInt8(0))
            var codes_at = call.y.data if out.step_codes == 0 else out.step_codes
            var t_at = Int(targets.unsafe_ptr())
            var v_at = Int(numbers.unsafe_ptr())
            var f_at = Int(flags.unsafe_ptr())

            def _part(t: Int) {imm codes_at, imm t_at, imm v_at, imm f_at, imm k, imm n, imm per}:
                var codes = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes_at)
                var dst = _F32P(unsafe_from_address=t_at)
                var values = _F32P(unsafe_from_address=v_at)
                for i in range(t * per, min(n, t * per + per)):
                    var c = Int(codes[unsafe_offset=i])
                    if c < 0 or c >= k:
                        MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=f_at)[unsafe_offset=t] = UInt8(1)
                    else:
                        dst[unsafe_offset=i] = values[unsafe_offset=c]

            host_parallelize(_part, tasks, 4 * n)
            for t in range(tasks):  # small-loop(the row tasks' flags)
                if flags[t] != UInt8(0):
                    raise Error("mojolearn: internal error (please report it): a Pipeline's class code is outside its label values")
            _ = len(numbers)  # read by the tasks above
            out.blocks.append(targets^)
            out.label_block = len(out.blocks) - 1
        step.y = MemberMatrix(Int(out.blocks[out.label_block].unsafe_ptr()), call.y.rows, 1, MEMBER_F32)
        return
    if step_classifier and not classifier:
        # y's classes, coded once for the fit (ensemble/ensemble_member.mojo `_own_codes`): scikit-learn hands such a step
        # (SelectKBest(f_classif) before a PCA or a KMeans) the pipeline's y, whose distinct values are its classes
        step.y = MemberMatrix(out.step_codes, call.y.rows, 1, MEMBER_I32)
        step.classes = out.step_classes
        return
    step.y = call.y
    if classifier:
        step.classes = call.classes
        step.class_counts = call.class_counts
        if before and out.step_codes != 0:
            step.y = MemberMatrix(out.step_codes, call.y.rows, 1, MEMBER_I32)
            step.classes = out.step_classes


def pipe_held_out(mask: Int, classifier: Bool, mut y: MemberMatrix, before: Bool, fitted: PipeFit,
                  mut codes: List[Int32], mut numbers: List[Float32]) raises:
    """The held-out `y` of a step, lent to its fit or told in words to a Pipeline or a search that is that step
    (ensemble/ensemble_member.mojo `_fit_pipe`), as `_step_y` hands the step the fit's: the same table from this
    Pipeline's y to the step's, so a held-out label is the class, or the number, that a row of it is (audit w1087a).
      * a Pipeline that ends in a classifier has them as the fit's codes (int32; float32 ones are a regressor's targets, which
        stay): a step before the last reads them through `out.step_places`, and a step that reads y as numbers, a Pipeline
        with a classifier step among them, is handed what each class stands for;
      * one that ends in no classifier has them as numbers, as its y: a step that reads y as classes is handed their places
        among this fit's (`out.label_values`; int32: the fit was handed codes, and so were they).
    One that is no class of the step's rows is refused in the words of its fit. Into `codes` or `numbers`, which the caller
    keeps past the fit. A few compares for a step whose held-out y stays as it is, else one pass over the held-out rows
    on every core, once per fit of such a step."""
    # (the merge of lanes w1086a and w1087: the parameter was named `out`, which is no parameter's name, AGENTS.md part 6:
    # "expected argument name"; `out` below is this local name of it)
    ref out = fitted
    if not y.given() or (mask & MEMBER_IGNORES_Y) != 0:
        return
    var reads = (mask & MEMBER_CAN_CLASSIFIER) != 0
    var coded = y.dtype == MEMBER_I32
    var placed = before and len(out.step_places) > 0
    if (classifier and (not coded or (reads and not placed))) or (not classifier and (coded or not reads)):
        return
    if not y.dense_host(y.dtype) or (not coded and y.dtype != MEMBER_F32):
        raise Error("eval_set contains labels outside the training vocabulary")  # (texts beside a y of numbers)
    var n = y.rows * y.cols
    var told = List[Float32](capacity=len(out.label_values))  # what the classes stand for, as a float32 y has them
    for c in range(len(out.label_values)):  # small-loop(the classes)
        told.append(Float32(out.label_values[c]))
    # row tasks across the host cores, as `_step_y`'s of the fit's own rows (both columns: a held-out y is a host array and
    # the step's fit is lent one); a label that is no class flags its task and is refused after the tasks
    if reads:
        codes = List[Int32](length=n, fill=Int32(0))
    else:
        numbers = List[Float32](length=n, fill=Float32(0.0))
    var k = len(told)
    var n_places = len(out.step_places) if placed else 0
    var tasks = max(1, min(n, native_unit_cores()))
    var per = (n + tasks - 1) // tasks
    var flags = List[UInt8](length=tasks, fill=UInt8(0))
    var y_at = y.data
    var c_at = Int(codes.unsafe_ptr())
    var v_at = Int(numbers.unsafe_ptr())
    var t_at = Int(told.unsafe_ptr())
    var p_at = Int(out.step_places.unsafe_ptr())
    var f_at = Int(flags.unsafe_ptr())

    def _coded(t: Int) {imm y_at, imm c_at, imm v_at, imm t_at, imm p_at, imm f_at, imm k, imm n, imm n_places, imm placed,
                        imm reads, imm per}:
        var given = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=y_at)
        var places = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=p_at)
        var values = _F32P(unsafe_from_address=t_at)
        for i in range(t * per, min(n, t * per + per)):
            var c = Int(given[unsafe_offset=i])
            if placed:
                c = Int(places[unsafe_offset=c + 1]) if c >= -1 and c + 1 < n_places else -1
            if c < 0 or (not reads and c >= k):
                MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=f_at)[unsafe_offset=t] = UInt8(1)
            elif reads:
                MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=c_at)[unsafe_offset=i] = Int32(c)
            else:
                _F32P(unsafe_from_address=v_at)[unsafe_offset=i] = values[unsafe_offset=c]

    def _numbered(t: Int) {imm y_at, imm c_at, imm t_at, imm f_at, imm k, imm n, imm per}:
        var given = _F32P(unsafe_from_address=y_at)
        var values = _F32P(unsafe_from_address=t_at)
        var codes_to = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=c_at)
        for i in range(t * per, min(n, t * per + per)):
            var label = given[unsafe_offset=i]
            var low = 0  # the first class whose number is not below the label's (they ascend: core/member_labels.mojo)
            var high = k
            while low < high:  # small-loop(the halvings of the classes; was a walk of them all, k compares a row)
                var mid = (low + high) // 2
                if values[unsafe_offset=mid] < label:
                    low = mid + 1
                else:
                    high = mid
            if low < k and values[unsafe_offset=low] == label:
                codes_to[unsafe_offset=i] = Int32(low)
            else:
                MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=f_at)[unsafe_offset=t] = UInt8(1)

    if classifier:
        host_parallelize(_coded, tasks, 4 * n)
    else:
        host_parallelize(_numbered, tasks, 16 * n)
    _ = len(told)  # read by the tasks above
    _ = len(out.step_places)
    for t in range(tasks):  # small-loop(the row tasks' flags)
        if flags[t] != UInt8(0):
            raise Error("eval_set contains labels outside the training vocabulary")
    if reads:
        y = MemberMatrix(Int(codes.unsafe_ptr()), n, 1, MEMBER_I32)
    else:
        y = MemberMatrix(Int(numbers.unsafe_ptr()), n, 1, MEMBER_F32)


def _final_operation(mask: Int, operation: Int) -> Int:
    """The operation the last fitted step runs on its input block for a Pipeline call `operation`: a SCORE of a step
    with no member SCORE is its PREDICT (`meta_score_composed`)."""
    if operation == MEMBER_OP_SCORE and (mask & MEMBER_CAN_SCORE) == 0:
        return MEMBER_OP_PREDICT
    return operation


def _host_step_notices(chain: MemberChain, mut out: PipeFit):
    """THE HOST STEPS of a chain on a GPU route (module note): for every fitted step that is handed a block or hands
    one on and lacks the device form of that operation, one MEMBER_NOTICE_HOST_STEP notice [step, operation], owned by
    the step (raised in its context). The last fitted step is named for its predict (a predictor) or its transform (a
    transformer final) when it lacks the device X of it. Once per fit; nothing for a chain of one fitted step."""
    var last = chain.last()
    if last < 1:
        return
    for i in range(last + 1):  # driver-loop: over the fitted steps (once per fit)
        var m = chain.steps[i].mask
        var s = Float64(chain.steps[i].step)
        var found = List[Float64]()
        if i > 0 and not member_device_x(m, MEMBER_OP_FIT):
            member_notice_add(found, MEMBER_NOTICE_HOST_STEP, s, Float64(MEMBER_OP_FIT))
        if i < last:
            # (lane w1042: a step whose own fit answers its rows, `_fit_step`'s `own`, and makes no slot for them too: that
            # output came home as a result and the next step uploaded it)
            var at = chain.steps[i].plan
            var home = at < len(out.own) and out.own[at] and (m & MEMBER_FIT_OUTPUT_SLOT) == 0
            # (audit w1095a: a CSR stays on the device by its own rule, `ChainStep.csr_there`; it crossed unsaid)
            # (lane w1108: a composition's by what its fit decided, `PipeFit.writes`)
            var leaves = (chain.steps[i].csr_there and chain.steps[i].fit_slot) if out.writes[i] else (
                member_device_dst(m, MEMBER_OP_TRANSFORM))
            if (home or not leaves
                    or (i > 0 and not member_device_x(m, MEMBER_OP_TRANSFORM))):
                member_notice_add(found, MEMBER_NOTICE_HOST_STEP, s, Float64(MEMBER_OP_TRANSFORM))
        elif (m & MEMBER_CAN_PREDICT) != 0:
            if not member_device_x(m, MEMBER_OP_PREDICT):
                member_notice_add(found, MEMBER_NOTICE_HOST_STEP, s, Float64(MEMBER_OP_PREDICT))
        elif (m & MEMBER_CAN_TRANSFORM) != 0 and not member_device_x(m, MEMBER_OP_TRANSFORM):
            member_notice_add(found, MEMBER_NOTICE_HOST_STEP, s, Float64(MEMBER_OP_TRANSFORM))
        if len(found) > 0:
            out.owner.append(chain.steps[i].plan)
            out.notices.append(found^)


def pipe_x_into(x: MemberMatrix, mut dst: MemberMatrix) raises:
    """transform(X) of a Pipeline whose every step is passthrough: X itself in the caller's dst dtype (one
    conversion pass, `member_convert`)."""
    if not dst.given() or dst.rows != x.rows or dst.cols != x.cols:
        raise Error("TypeError: a Pipeline member writes transform as dense host rows of X's " + String(x.cols)
                    + " columns")
    member_convert(x.data, MEMBER_F32, x.cols, dst.data, dst.dtype, x.rows, x.cols, False)


def _texts_first(chain: MemberChain, info: MemberMatrix) raises:
    """A table X with columns of texts given to a Pipeline (lane w938a; `MemberCall.x_text`, core/admission_table.mojo):
    its FIRST fitted step takes them (MEMBER_X_TEXTS: an encoder, or a composition that holds one), as scikit-learn's
    first step reads the caller's frame; else, or with every step passthrough, a column that is not numbers is refused.
    Once per fit or call of such a table."""
    if chain.last() < 0 or (chain.steps[0].mask & MEMBER_X_TEXTS) == 0:
        table_numbers(info)


def _held_block(var held: ResultArray, mut out: PipeFit) raises -> MemberMatrix:
    """A step's own training output (`_fit_step`) as the next step's X: its float32 words where they are, kept with the
    fit's blocks; of another type, a float32 block rounded once (`member_convert`), as `member_step_through` rounds a
    transform. Once per such step of a fit."""
    if held.dtype == MEMBER_F32:
        var words = MemberMatrix(Int(held.data.unsafe_ptr()), held.rows, held.cols)
        out.held.append(held^)  # its bytes do not move with it
        return words
    var block = List[Float32](length=max(held.rows * held.cols, 1), fill=Float32(0.0))
    member_convert(Int(held.data.unsafe_ptr()), held.dtype, held.cols, Int(block.unsafe_ptr()), MEMBER_F32, held.rows,
                   held.cols, False)
    var view = MemberMatrix(Int(block.unsafe_ptr()), held.rows, held.cols)
    out.blocks.append(block^)  # the List's words do not move with it
    return view


def _prove_step(plan: MemberPlan, mask: Int, cur: MemberMatrix, mut fit: MemberCall, mut out: PipeFit) raises:
    """THE FINITE TEST BETWEEN THE STEPS, in a fit whose X held a NaN or an infinity (`PipeFit.unproven`; no other fit asks
    it): scikit-learn's steps each test the X they read, so a NaN that a scaler hands on is refused by the step that takes
    none. A step that takes one is given it; a meta-estimator makes the test for what it holds (MEMBER_X_UNTESTED); a step
    whose own fit refuses one is left to; any other's block is tested here, on the device where it is, and the blocks after
    a finite one are finite. One scan a step at most."""
    if plan.family == MEMBER_FAMILY_ENSEMBLE and (mask & MEMBER_CAN_TEST_ROWS) != 0:
        fit.flags |= MEMBER_X_UNTESTED
        return
    if sparse_given(cur):  # (a CSR's stored values are tested by the step that reads it)
        return
    if member_takes_missing(plan):
        if member_tree_takes_missing(plan):
            # (lane w1101) a tree or a forest that takes a NaN makes its own test of this block (an infinity refused)
            fit.flags |= MEMBER_X_UNTESTED
        return
    out.unproven = False
    if (mask & MEMBER_CAN_TEST_ROWS) != 0:
        return
    if member_is_handoff(cur):
        fit.flags |= MEMBER_X_UNTESTED
    elif not member_rows_finite(cur):
        raise Error(String(META_NONFINITE) + "0 X")


def _answer_slot(block: MemberMatrix, mut slots: List[MemberHandoff], mut call: MemberCall, mut out: PipeFit) raises:
    """The last step's answer `block` as the fit's own (`out.answer`): the slot at the end of `slots` that it was written
    in, taken out of what the fit frees; an answer that is not float32 is a host block, rounded, which goes up once
    (counted). Its width in `call`. Once per fit asked for a slot."""
    call.out_cols = block.cols
    if member_is_handoff(block):
        out.answer = slots.pop()
    elif block.rows * block.cols > 0:
        out.answer = member_handoff_put(call.route, block.data, block.rows, block.cols)


@always_inline
def pipe_fit_labels_there(plan: MemberPlan) -> Bool:
    """Whether a Pipeline's last step, of `plan`, is handed the slot its fit_predict's labels are asked in: a kind of the one
    list (core/device_array_rule.mojo), or a composition, which asks it of its own last step. Once per such fit."""
    return (plan.family == MEMBER_FAMILY_ENSEMBLE or member_fit_labels_there(plan.family, MEMBER_I32)
            or member_fit_labels_there(plan.family, MEMBER_I64))


@always_inline
def _fit_step[texts: Bool](nodes: PipeNodes, plans: List[MemberPlan], mut call: MemberCall, classifier: Bool, i: Int,
                           device: Bool, mut cur: MemberMatrix, mut slots: List[MemberHandoff], mut csr: List[CsrStep],
                           mut out: PipeFit) raises:
    """Fitted step `i` of `pipe_fit`: fitted on `cur`, and unless it is the last its transform of `cur` is the next one.
    `texts` (the first step alone): the caller's X is a table with columns of texts, whose keys go with it."""
    ref chain = nodes.chain
    var last = chain.last()
    var at = chain.steps[i]
    ref plan = plans[at.plan]
    var fit = member_new(plan)
    out.states[at.plan] = fit.state
    fit.x = cur
    comptime if texts:
        fit.x_text = call.x_text
        fit.x_text_info = call.x_text_info
    _step_y(at.mask, classifier, call, fit, at.step, i < last, out)
    if member_is_handoff(fit.y) and not member_is_handoff(cur):
        # (lane w1090) the step before it handed on a host block: an estimator reads y in a slot beside a slot X alone, so y
        # comes home, once and counted, into a block the state keeps. One compare for any other fit
        out.blocks.append(member_handoff_home(call.route, fit.y))
        fit.y = MemberMatrix(Int(out.blocks[len(out.blocks) - 1].unsafe_ptr()), fit.y.rows, fit.y.cols, fit.y.dtype)
    var arrays = List[StepArrays]()
    var held_codes = List[Int32]()  # the step's held-out labels as its classes, or as numbers (`pipe_held_out`)
    var held_numbers = List[Float32]()
    if len(out.step_weights) > 0:  # (one length test for a fit whose steps are given no keyword)
        if len(out.step_weights[i]) > 0:
            fit.weights = MemberMatrix(Int(out.step_weights[i].unsafe_ptr()), cur.rows, 1, MEMBER_F32)
        if i == out.views_at:
            MemberFitViews(call).lend(fit)  # (the held-out set, group ids and pairs of this Pipeline's own fit)
        elif len(out.step_views[i]) > 0:
            MemberFitViews(out.step_views[i], 0).lend(fit)  # (the step's own)
        pipe_held_out(at.mask, classifier, fit.eval_y, i < last, out, held_codes, held_numbers)
        if len(out.step_arrays[i]) > 0:
            arrays.append(StepArrays(out.step_arrays[i]))
            arrays[0].lend(fit)
    member_fit_own(plan, fit)
    var own = at.plan < len(out.own) and out.own[at.plan]
    var sunk = call.fit_output == MEMBER_OP_TRANSFORM and not call.dst.given() and call.result_sink != 0
    member_csr_mark(fit)
    # audit w1042a: this Pipeline is itself a step or an entry whose next reader takes the answer on the device
    # (MEMBER_FIT_OUTPUT_SLOT, `_pipe_slot_bits`)
    var asked = i == last and call.fit_output == MEMBER_OP_TRANSFORM and member_slot_asked(call.dst)
    if asked:
        pass  # (the last step's own answer, or its transform, is taken into `out.answer` below)
    elif i == last and call.fit_output != 0 and (nodes.final >= 0 or call.fit_output == MEMBER_OP_TRANSFORM):
        # fit_transform / fit_predict: the last fitted step's own fit output into the caller's dst
        if own or not sunk:
            fit.fit_output = call.fit_output
            fit.dst = call.dst
            fit.result_sink = call.result_sink if sunk else 0
    # (lane w1196) fit_predict's labels asked in a slot: the last step's fit writes them there, or, of a kind whose fit writes
    # host words alone, they go up once, counted
    var labels_home = List[Int32]()
    if (i == last and call.fit_output == MEMBER_OP_PREDICT and member_is_handoff(fit.dst)
            and not pipe_fit_labels_there(plan)):
        labels_home = List[Int32](length=max(cur.rows, 1), fill=Int32(0))
        fit.dst = MemberMatrix(Int(labels_home.unsafe_ptr()), cur.rows, 1, MEMBER_I32)
    var held = List[ResultArray]()  # THE STEP'S OWN TRAINING OUTPUT (ensemble/ensemble_member.mojo `_own_output`)
    var handed = MemberMatrix()  # what a fit that answers its CSR too hands on (`ChainStep.csr_fit`)
    try:
        if out.unproven:
            _prove_step(plan, at.mask, cur, fit, out)
        if own and i < last and at.csr:
            # (audit w1108a) its training output may be a CSR, which the next step reads: the fit says what it answered. It
            # was one dense block. (A step with an output of its own and a sparse answer is a composition)
            cur = member_fit_sparse(plan, fit, device and at.fit_slot and at.csr_there, csr, slots, held, chain.counts)
        elif own and i < last:
            # lane w1027: that output left in a slot its fit makes, when the next step reads the block on the device and
            # this step's kind makes one (core/member_abi.mojo MEMBER_FIT_OUTPUT_SLOT): `cur` is then the carrier's slot
            # (`slots`, freed when the fit returns) and `held` stays empty. Three tests, for a step that holds its own
            # output alone; before: the output came home as a result and the next step's fit and transform uploaded it
            # (not for a table with columns of texts, which a composition reads on the host: `texts`, known when this
            # compiles)
            if not texts and device and at.fit_slot and (at.mask & MEMBER_FIT_OUTPUT_SLOT) != 0:
                cur = member_fit_slotted(plan, fit, slots)
            else:
                held.append(member_fit_answered(plan, fit, chain.counts))
        elif asked and own:
            _answer_slot(member_fit_slotted(plan, fit, slots), slots, call, out)
        elif at.csr_fit:  # (the fit and its transform of these rows in one pass over them: the next step's X)
            handed = member_fit_csr(plan, fit, device and at.fit_slot and at.csr_there, csr, chain.counts)
        else:
            _ = member_call(plan.member, MEMBER_OP_FIT, fit)
    except error:
        member_nonfinite_named(String(error), at.plan)
        raise error^
    _ = len(arrays)  # read by the step's fit through the call's words
    _ = len(held_codes)
    _ = len(held_numbers)
    member_step_notices(plan, fit.state, at.plan, out.owner, out.notices)
    var writes = i < last and member_step_writes_csr(at, plan, fit.state)
    if i < last:
        out.writes.append(writes)
    if i == last:
        if asked:
            if not own:  # (an earlier step's own answer is what makes this fit's not its transform)
                comptime if texts:  # (one step, which holds no own answer: `_pipe_slot_bits` answers no slot for it)
                    raise Error("TypeError: a Pipeline member leaves no answer of a table with texts on a device")
                else:
                    _answer_slot(member_step_through(plan, fit.state, at.mask, MEMBER_OP_TRANSFORM, cur, True, out.blocks,
                                                     slots, chain.counts), slots, call, out)
        elif fit.fit_output != 0:
            call.out_cols = fit.out_cols
            if len(labels_home) > 0:
                member_handoff_write_view(call.route, call.dst, Int(labels_home.unsafe_ptr()))
            if sunk:
                call.dst = fit.dst  # (as given, or the slot of a dense answer asked as a CSR in slots: `member_fit_sparse`)
            _ = len(labels_home)  # written by the fit and read by the upload through its address
        elif sunk:
            # fit_transform asked with no dst (its width is the fit's): the last step's transform of its training block
            var rows = MemberCall(plan.route, 0)
            rows.x = cur
            comptime if texts:
                rows.x_text = call.x_text
                rows.x_text_info = call.x_text_info
            # (audit w1108a) asked as a CSR: the entries the last step writes, where it writes them
            call.out_cols = member_step_entries(plan, fit.state, at.mask, rows, call.dst, call.result_sink) if (
                csr_answer_asked(call.dst)) else -1
            if call.out_cols < 0 and not texts and csr_slots_asked(call.dst) and member_device_dst(at.mask, MEMBER_OP_TRANSFORM):
                # a dense answer after all, left on the device as `asked` leaves one (`pipe_fit` hands it over)
                call.dst = member_slot_unmade(cur.rows)
                _answer_slot(member_step_through(plan, fit.state, at.mask, MEMBER_OP_TRANSFORM, cur, True, out.blocks, slots,
                                                 chain.counts), slots, call, out)
            elif call.out_cols < 0:
                call.out_cols = member_step_answer(plan, fit.state, at.mask, rows, call.result_sink)
        return
    if own:
        if len(held) > 0:  # (empty: `cur` is what the fit left, above)
            cur = _held_block(held.pop(), out)
        member_step_no_column(cur, chain.steps[i + 1].mask)
        return
    # the next fitted step reads this block at its FIT and (unless it is the last) its TRANSFORM
    if at.csr_fit:
        cur = handed
        member_step_no_column(cur, chain.steps[i + 1].mask)
        return
    if writes:  # (its entries alone)
        var rows = MemberCall(plan.route, 0)
        rows.x = cur
        comptime if texts:
            rows.x_text = call.x_text
            rows.x_text_info = call.x_text_info
        cur = member_step_csr(plan, fit.state, at.mask, rows, device and at.fit_slot and at.csr_there, csr, chain.counts)
        member_step_no_column(cur, chain.steps[i + 1].mask)
        return
    comptime if texts:
        cur = member_step_texts(plan, fit.state, call, out.blocks, chain.counts)
    else:
        cur = member_step_through(plan, fit.state, at.mask, MEMBER_OP_TRANSFORM, cur, device and at.fit_slot,
                                  out.blocks, slots, chain.counts)
    member_step_no_column(cur, chain.steps[i + 1].mask)


def pipe_fit(nodes: PipeNodes, plans: List[MemberPlan], mut call: MemberCall, classifier: Bool,
             mut out: PipeFit) raises:
    """Pipeline.fit (module note, FIT) over the caller's float32 X (`call.x`: dense host rows, or a hand-off slot the first
    step reads on the device, audit w1042a) and y as the checks admitted it. `plans`: the state's, or their seeded copies.
    `out.states` holds each fitted step's state; on a raise every state made is freed and nothing is kept."""
    ref chain = nodes.chain
    var last = chain.last()
    var cur = call.x if (member_is_handoff(call.x) or sparse_given(call.x)) else MemberMatrix(call.x.data, call.x.rows,
                                                                                              call.x.cols)
    cur.steps = call.x.steps  # (rows x steps x features: the first step's X, a recurrent network's; no other step's)
    # `execution_` (PIPE_RAN_*): the two counters read around the fit, on a GPU route alone
    out.counted = last >= 0 and plans[chain.steps[0].plan].route.device != DEVICE_CPU
    # (lane w1086a2: read at the address the chain keeps, `MemberChain.counts`; before, four lookups of the table by name
    # a fit)
    var blocks = handoff_host_blocks_at(chain.counts) if out.counted else 0
    var crossings = handoff_crossings_at(chain.counts) if out.counted else 0
    # THE DEVICE HAND-OFF (module note): the training blocks between GPU steps are slots, freed when the fit returns
    var device = member_chain_on_device(chain, plans)
    var slots = List[MemberHandoff]()
    var csr = List[CsrStep]()  # the sparse blocks between the steps, read until the fit returns
    var start = 0
    try:
        if call.x_text.rows > 0:
            _texts_first(chain, call.x_text_info)
            if last >= 0:
                _fit_step[True](nodes, plans, call, classifier, 0, device, cur, slots, csr, out)
                start = 1
        for i in range(start, last + 1):  # driver-loop: over the steps in order (serial by nature: each reads its predecessor)
            _fit_step[False](nodes, plans, call, classifier, i, device, cur, slots, csr, out)
        if last < 0 and call.fit_output == MEMBER_OP_TRANSFORM:
            pipe_x_into(call.x, call.dst)
            call.out_cols = call.x.cols
        if device:
            _host_step_notices(chain, out)
    except error:
        _ = member_handoffs_free(slots)
        member_steps_refused(plans, out.states, out.owner, out.notices)
        member_steps_free(plans, out.states)
        out.blocks = List[List[Float32]]()
        out.held = List[ResultArray]()
        raise error^
    _ = len(csr)  # read by the steps' fits above (no FIT keeps a CSR: MEMBER_CAN_X_CSR)
    # every step that read a slot has returned (no FIT keeps a hand-off X: `member_device_x`)
    var failure = member_handoffs_free(slots)
    if failure.byte_length() > 0:
        member_steps_free(plans, out.states)
        out.blocks = List[List[Float32]]()
        out.held = List[ResultArray]()
        try:
            member_handoff_free(out.answer)
        except:
            pass  # (the words below say it)
        raise Error("RuntimeError: a Pipeline member's device hand-off slot was not freed: " + failure)
    if out.counted:
        out.ran = [Int32(handoff_host_blocks_at(chain.counts) - blocks),
                   Int32(handoff_crossings_at(chain.counts) - crossings)]
    if member_slot_asked(call.dst):
        # the slot is the caller's from here (core/member_abi.mojo MEMBER_FIT_OUTPUT_SLOT); none for an answer of no word
        if out.answer.given():
            call.dst = out.answer.view()
            out.answer.slot = -1
        else:
            call.dst.cols = call.out_cols
            call.dst.stride = call.out_cols


# ------------------------------------------------------------------ the calls


def meta_score_composed(plan: MemberPlan, state: Int, x: Int, n: Int, k: Int, classifier: Bool, classes: Int,
                        call: MemberCall, name: String) raises -> Float64:
    """The score of a fitted estimator whose member has no SCORE, composed from its PREDICT on the n x k float32 rows
    at `x`: accuracy over the caller's int32 class codes (a classifier) or R^2 over its float32 targets (a
    regressor), weighted when the call gives sample_weight, as the core scores the class itself
    (core/member_host_door.mojo `_score_composed`). ONE BODY: THE RFE KIND (its kept columns) and THE PIPELINE KIND
    (its transformed rows) call it. One predict and one metric pass per call."""
    return meta_score_composed(plan, state, member_word_view(x, n, k), classifier, classes, call, name)


def meta_score_composed(plan: MemberPlan, state: Int, x: MemberMatrix, classifier: Bool, classes: Int,
                        call: MemberCall, name: String, made: Bool = False) raises -> Float64:
    """`meta_score_composed` over the rows of the view `x` (a host block, or a hand-off slot the estimator reads on
    the device: THE DEVICE HAND-OFF, the Pipeline's last block). The estimator is told of `x` what the call was told of
    its X; `made`: `x` is a block the steps made of it."""
    var n = x.rows
    var y = call.y
    # a regressor's y may hold several targets (a MEMBER_CAN_MULTI_OUTPUT final: its predict writes n x t, scored as
    # scikit-learn's uniform-average R^2); a classifier's is one column of codes (its fit admitted no other)
    var t = max(y.cols, 1)
    if not y.dense_host(MEMBER_I32 if classifier else MEMBER_F32) or y.rows != n or (classifier and t != 1):
        raise Error("TypeError: " + name + " member scores y as " + (
            String("one dense host column of int32 class codes") if classifier
            else String("dense host float32 targets")) + " of the call's rows")
    var weighted = call.weights.rows > 0
    if weighted and not call.weights.dense_host(MEMBER_F32):
        raise Error("TypeError: " + name + " member reads sample_weight as one dense host float32 column")
    var predict = member_call_staged(plan, state)  # its call-stage option words (lane nested-meta)
    predict.x = x
    predict.flags |= member_x_told_made(call.flags) if made else member_x_told(call.flags)
    member_csr_mark(predict)
    if classifier:
        var codes = List[Int32](length=max(n, 1), fill=Int32(0))
        predict.dst = MemberMatrix(Int(codes.unsafe_ptr()), n, 1, MEMBER_I32)
        _ = member_call(plan.member, MEMBER_OP_PREDICT, predict)
        var value: Float64
        if weighted:
            value = seam_score_accuracy_weighted(y.data, Int(codes.unsafe_ptr()), n, classes, call.weights.data)
        else:
            value = seam_score_accuracy(y.data, Int(codes.unsafe_ptr()), n)
        _ = len(codes)  # read by the metric above
        return value
    # n x t predictions (was n x 1 whatever y's width: a multi-output final wrote past the block)
    # in the dtype the member says (lane w904a: a VotingRegressor, BaggingRegressor or StackingRegressor writes float64
    # and refused the float32 block, so a Pipeline that ends in one had no score), as the core scores the class itself
    # (`_score_composed`). One OUTPUTS question per score call, as there; a member that does not
    # answer it predicts float32 or refuses in its own words. A float32 member writes into `pred`: no copy
    var dtype = MEMBER_F32
    try:
        var asked = member_call_of(plan, state)
        asked.x.cols = x.cols
        asked.y.cols = t
        _ = member_outputs_of(plan, asked, MEMBER_OP_PREDICT)
        if asked.out_dtype != MEMBER_DTYPE_UNSAID:
            dtype = asked.out_dtype
    except:
        pass
    # the one R^2 body, every estimator's own score (weights 0: none), over the predictions as they were written
    var weights = call.weights.data if weighted else 0
    var r2: Float64
    if dtype == MEMBER_F64:
        var wide = List[Float64](length=max(n * t, 1), fill=0.0)
        predict.dst = MemberMatrix(Int(wide.unsafe_ptr()), n, t, MEMBER_F64)
        _ = member_call(plan.member, MEMBER_OP_PREDICT, predict)
        r2 = seam_score_r2_weighted(y.data, Int(wide.unsafe_ptr()), n, t, weights, True)
        _ = len(wide)  # read by the metric above
    else:
        var pred = List[Float32]()
        member_step_block(plan, predict, MEMBER_OP_PREDICT, n, t, dtype, pred)
        r2 = seam_score_r2_weighted(y.data, Int(pred.unsafe_ptr()), n, t, weights)
        _ = len(pred)  # read by the metric above
    return r2


def meta_log_in_place(dst: MemberMatrix) raises:
    """The natural log of every element of the caller's dense host float64 or float32 dst, in its own dtype
    (core/log_words.mojo): predict_log_proba from predict_proba."""
    var n = dst.rows
    var k = dst.cols
    if n * k <= 0:
        return
    if dst.dtype != MEMBER_F64 and dst.dtype != MEMBER_F32:
        raise Error("TypeError: a meta-estimator member writes predict_log_proba as float64 or float32 rows")
    if dst.dtype == MEMBER_F64:
        log_words64(dst.data, n * k)
    else:
        log_words32(dst.data, n * k)


def meta_log_proba_own(plan: MemberPlan, mut inner: MemberCall, flags: Int) raises -> Bool:
    """THE FINAL ESTIMATOR'S OWN predict_log_proba (lane w695b): when the nested `plan` carries its class's own method
    (core/member_abi.mojo MemberPlan.log_proba_op, set at the META's admission: ensemble/meta_admit.mojo
    `_nested_log_proba`), `inner` (its state, x and dst set by the caller) is made that method's call (its family
    query and block on the caller's `flags`, the plan's call-stage option words) and CALLED here; True: the dst holds
    the answer and the caller takes no log. False: `inner` untouched and nothing called; the caller asks
    predict_proba and takes `meta_log_in_place` (a class without its own method, or one whose dtype cannot fill the
    dst). scikit-learn's RFE, Pipeline and searches call `estimator_.predict_log_proba`, which a discriminant or
    naive Bayes class answers in the log domain (finite where its probability rounds to 0; the log of predict_proba
    answered -inf there). THE DST'S DTYPE: the caller sized it by predict_proba, which an image with float64
    probabilities (NB_ROUTE_PROBA64) writes as float64 while the class's log method writes float32: the method then
    answers into its own float32 rows and each word is widened into the dst (exact; row tasks across the host
    cores). A few integer compares once per predict_log_proba call of a META, and that one n x k pass in place of
    the log pass; nothing for any other call."""
    if plan.log_proba_op < 0 or plan.log_proba_query < 0:
        return False
    var same = plan.log_proba_dtype == inner.dst.dtype
    if not same and not (plan.log_proba_dtype == MEMBER_F32 and inner.dst.dense_host(MEMBER_F64)):
        return False
    inner.flags = flags | MEMBER_FAMILY_QUERY
    inner.block = plan.log_proba_query
    member_call_options(plan, inner)
    if same:
        _ = member_call(plan.member, plan.log_proba_op, inner)
        return True
    var wide = inner.dst
    var n = wide.rows
    var k = wide.cols
    var narrow = List[Float32](length=max(n * k, 1), fill=Float32(0.0))
    var src = Int(narrow.unsafe_ptr())
    inner.dst = MemberMatrix(src, n, k, MEMBER_F32)
    _ = member_call(plan.member, plan.log_proba_op, inner)
    inner.dst = wide
    var data = wide.data
    var tasks = max(1, min(n, native_unit_cores()))
    var per = (n + tasks - 1) // tasks

    def _widen(t: Int) {imm src, imm data, imm n, imm k, imm per}:
        var from32 = _F32P(unsafe_from_address=src)
        var to64 = _F64P(unsafe_from_address=data)
        for i in range(t * per * k, min(n, (t + 1) * per) * k):
            to64[unsafe_offset=i] = Float64(from32[unsafe_offset=i])

    if n * k > 0:
        host_parallelize(_widen, tasks, n * k)
    _ = len(narrow)  # read through `src` by the call and the tasks above
    return True


def _csr_home(csr: List[CsrStep]) -> Bool:
    """Whether a step of this call answered its CSR in host memory. One length test a sparse block."""
    for i in range(len(csr)):  # small-loop(the sparse blocks between the steps)
        if len(csr[i].slots) == 0:
            return True
    return False


def pipe_call(nodes: PipeNodes, plans: List[MemberPlan], states: List[Int], mut call: MemberCall, operation: Int,
              classifier: Bool, classes: Int, name: String) raises:
    """predict / predict_proba / decision_function / score / score_samples / transform of a fitted Pipeline (module
    note): X through every fitted step before the last fitted one, then that step's own call (transform) or the
    declared final's (every other). The caller's dst, y, weights and flags are the last call's."""
    ref chain = nodes.chain
    var last = chain.last()
    if operation != MEMBER_OP_TRANSFORM and nodes.final < 0:
        member_unsupported(name, operation)  # a passthrough final step answers transform only
    if call.row_index.rows > 0 or call.column_index.rows > 0:
        raise Error("TypeError: a Pipeline member reads whole host views (no row or column index)")
    var given = member_is_handoff(call.x)  # (a transform's X in a slot: audit w1042a)
    # (or a CSR or documents, which the first fitted step reads: module note, A SPARSE BLOCK)
    var sparse = ((call.flags & MEMBER_X_CSR) != 0 and (nodes.answers & MEMBER_CAN_X_CSR) != 0) or (
        member_documents_given(call.x) and (nodes.answers & MEMBER_X_DOCUMENTS) != 0)
    if not given and not sparse and not call.x.dense_host(MEMBER_F32):
        raise Error("TypeError: a Pipeline member reads X as a dense host float32 view")
    # the caller's rows, or the slot a prediction was handed (lane w833), which the first fitted step reads
    var cur = call.x if (given or sparse) else member_word_view(call.x.data, call.x.rows, call.x.cols)
    cur.steps = call.x.steps  # (as its fit read them)
    var texts = call.x_text.rows > 0  # lane w938a: a table with columns of texts, which the first fitted step reads
    var start = 0  # (1: the first step's transform is made before the loop, `member_step_texts`)
    if texts:
        _texts_first(chain, call.x_text_info)
    if last < 0:
        pipe_x_into(call.x, call.dst)  # every step passthrough: transform(X) is X
        call.out_cols = call.x.cols
        return
    var blocks = List[List[Float32]]()
    # THE DEVICE HAND-OFF (module note): the blocks between GPU steps are slots, freed when the call returns
    var device = member_chain_on_device(chain, plans)
    var slots = List[MemberHandoff]()
    var csr = List[CsrStep]()  # the sparse blocks between the steps
    var u = chain.steps[last].plan
    var final_op = _final_operation(chain.steps[last].mask, operation)
    var own_log = False  # the final step answered its own predict_log_proba (lane w695b): no log is taken below
    var log_proba = (operation == MEMBER_OP_PREDICT_PROBA and (call.flags & MEMBER_FAMILY_QUERY) != 0
                     and call.block == PIPE_QUERY_LOG_PROBA)
    # the final step's class has its own predict_log_proba: its block is a host block, which that method reads (lane
    # w702a: a chain of GPU steps took the log of predict_proba instead, -inf where the CPU column's answer is finite).
    # Two compares per predict_log_proba call
    var own_ask = log_proba and plans[u].log_proba_op >= 0 and plans[u].log_proba_query >= 0
    # the block the last step reads stays on the device when that step reads this call's X there
    var last_slot = device and not own_ask and member_device_x(chain.steps[last].mask, final_op)
    try:
        if texts and last > 0:
            var at = chain.steps[0]
            if at.writes:
                cur = member_step_csr(plans[at.plan], states[at.plan], at.mask, call,
                                      at.csr_there and (last_slot if last == 1 else (device and at.call_slot)), csr,
                                      chain.counts)
            else:
                cur = member_step_texts(plans[at.plan], states[at.plan], call, blocks, chain.counts)
            member_step_no_column(cur, chain.steps[1].mask)
            start = 1
        for i in range(start, last):  # driver-loop: over the steps before the last fitted one (serial by nature)
            var at = chain.steps[i]
            # the next fitted step reads this block at its TRANSFORM, or (the last) at the call's operation
            var to_device = last_slot if i + 1 == last else (device and at.call_slot)
            if at.writes:  # (one test a step: said once, when the state was fitted or loaded)
                var rows = MemberCall(plans[at.plan].route, 0)
                rows.x = cur
                cur = member_step_csr(plans[at.plan], states[at.plan], at.mask, rows, at.csr_there and to_device, csr,
                                      chain.counts)
            else:
                cur = member_step_through(plans[at.plan], states[at.plan], at.mask, MEMBER_OP_TRANSFORM, cur, to_device,
                                          blocks, slots, chain.counts,
                                          member_x_told(call.flags) if i == 0 else member_x_told_made(call.flags))
            member_step_no_column(cur, chain.steps[i + 1].mask)
        ref plan = plans[u]
        if final_op != operation:
            call.value = meta_score_composed(plan, states[u], cur, classifier, classes, call, "a Pipeline", last > 0)
        else:
            var inner = member_call_of(plan, states[u])
            inner.x = cur
            if last == 0:  # the first step is the only one: a table's columns of texts are its own (none: empty views)
                inner.x_text = call.x_text
                inner.x_text_info = call.x_text_info
            inner.y = call.y
            inner.labels_told = call.labels_told  # (a score's: the numbers of labels the fit did not see)
            inner.weights = call.weights
            inner.dst = call.dst
            if operation == MEMBER_OP_SCORE and call.classes > classes:
                inner.classes = call.classes  # (y is among more classes than this fit's: a search as the final step reads it)
            if operation == MEMBER_OP_TRANSFORM and not call.dst.given():
                inner.result_sink = call.result_sink  # (audit w1095a: the last step's CSR, MEMBER_OUTPUTS_ENTRIES)
            # lane w695b: the final step's own predict_log_proba where its class has one (`meta_log_proba_own`), on the
            # host block planned above, on every column
            # (what the last step reads is a CSR or it is not, whatever the Pipeline's own X was)
            var asks = (call.flags & ~MEMBER_X_CSR) | (MEMBER_X_CSR if sparse_given(cur) and not member_documents_given(cur)
                                                        else 0)
            if last > 0 and member_x_told(asks) != 0:
                asks = asks & ~MEMBER_X_FINITE  # (the block the last step reads was made by the steps before it: nobody read it)
            own_log = own_ask and meta_log_proba_own(plan, inner, asks)
            if not own_log:
                inner.flags = (asks & ~MEMBER_FAMILY_QUERY) if log_proba else asks
                member_call_options(plan, inner)  # the step's call-stage option words, after the flags (lane nested-meta)
                _ = member_call(plan.member, operation, inner)
            call.value = inner.value
            call.out_cols = inner.out_cols
            if len(blocks) > 0 or _csr_home(csr):
                call.came_home()  # (steps' blocks that the next one read in host memory: one count a call)
            call.crossed += inner.crossed
    except error:
        _ = member_handoffs_free(slots)
        raise error^
    _ = len(blocks)  # read through the calls above
    _ = len(csr)
    var failure = member_handoffs_free(slots)  # every call that read a slot has returned
    if failure.byte_length() > 0:
        raise Error("RuntimeError: a Pipeline member's device hand-off slot was not freed: " + failure)
    if log_proba and not own_log:
        meta_log_in_place(call.dst)


def pipe_inverse(nodes: PipeNodes, plans: List[MemberPlan], states: List[Int], mut call: MemberCall) raises:
    """Pipeline.inverse_transform: the fitted steps in reverse order (scikit-learn's `reversed(self._iter())`), each
    one's INVERSE_TRANSFORM, the first fitted step writing the caller's dst in its own dtype; X itself when every step
    is passthrough."""
    if not call.x.dense_host(MEMBER_F32):
        raise Error("TypeError: a Pipeline member reads X as a dense host float32 view")
    if call.x_text.rows > 0:
        table_numbers(call.x_text_info)  # (lane w938a: inverse_transform's X is what transform answers: numbers)
    ref chain = nodes.chain
    if chain.last() < 0:
        pipe_x_into(call.x, call.dst)
        call.out_cols = call.x.cols
        return
    var cur = MemberMatrix(call.x.data, call.x.rows, call.x.cols)
    var blocks = List[List[Float32]]()
    # inverse_transform has no device form in the member interface (no MEMBER_DEVICE_* bit): host blocks only
    var slots = List[MemberHandoff]()
    var i = chain.last()
    while i > 0:  # driver-loop: over the fitted steps after the first, in reverse (serial by nature)
        var w = chain.steps[i].plan
        cur = member_step_through(plans[w], states[w], 0, MEMBER_OP_INVERSE_TRANSFORM, cur, False, blocks, slots,
                                  chain.counts)
        i -= 1
    var u = chain.steps[0].plan
    var inner = member_call_staged(plans[u], states[u])
    inner.x = cur
    inner.dst = call.dst
    inner.result_sink = call.result_sink  # (lane w938a: an encoder fitted on texts answers them in the call's result)
    _ = member_call(plans[u].member, MEMBER_OP_INVERSE_TRANSFORM, inner)
    _ = len(blocks)  # read through the call above
    call.out_cols = inner.out_cols


# ------------------------------------------------------------------ OUTPUTS


def pipe_outputs_fitted(nodes: PipeNodes, plans: List[MemberPlan], states: List[Int], features: Int,
                        mut call: MemberCall, classes: Int, name: String) raises:
    """OUTPUTS of a fitted Pipeline: transform the last fitted step's (X's width when every step is passthrough,
    float32), inverse_transform the first fitted step's, every other call the declared final's."""
    var asked = call.flags
    ref chain = nodes.chain
    var place = nodes.final
    if asked == MEMBER_OP_TRANSFORM:
        place = chain.last()
    elif asked == MEMBER_OP_INVERSE_TRANSFORM:
        place = min(chain.last(), 0)
    elif place < 0:
        member_unsupported(name, asked)
    var target = chain.steps[place].plan if place >= 0 else PIPE_PASSTHROUGH
    if target < 0:
        call.out_cols = features
        call.out_dtype = MEMBER_F32
        call.classes = classes
        return
    var inner = member_call_of(plans[target], states[target])
    call.out_cols = member_outputs_of(plans[target], inner, asked)
    call.out_dtype = inner.out_dtype
    call.classes = classes
    if asked == MEMBER_OP_TRANSFORM and member_said_sparse(plans[target], inner):
        call.dst.dtype |= MEMBER_OUTPUTS_SPARSE  # the last step's transform is a sparse matrix, so the Pipeline's is
        if member_writes_csr(plans[target], chain.steps[place].mask) or (inner.dst.dtype & MEMBER_OUTPUTS_ENTRIES) != 0:
            call.dst.dtype |= MEMBER_OUTPUTS_ENTRIES  # ... and that step (or a Pipeline there) writes its entries itself
        call.dst.dtype |= inner.dst.dtype & MEMBER_OUTPUTS_ENTRIES_F32  # (or rounded, for a step that reads float32)


def pipe_outputs_plan(plans: List[MemberPlan], words: List[Float64], mut call: MemberCall, classes: Int,
                      name: String) raises:
    """OUTPUTS of a Pipeline before its fit (a caller sizing a fit_transform / fit_predict dst, or a search sizing its
    candidates' responses): the width chained through each transforming step's plan (`member_outputs` over the
    caller's X width; a step that cannot say it before a fit refuses in its own words), then the asked call of the
    last fitted step (transform) or of the declared final (every other)."""
    var asked = call.flags
    if asked == MEMBER_OP_INVERSE_TRANSFORM:
        raise Error("NotFittedError: This " + name + " instance is not fitted yet: call fit before inverse_transform")
    var last = pipe_last_step(words)
    var target_step = last if asked == MEMBER_OP_TRANSFORM else pipe_steps(words) - 1
    if asked != MEMBER_OP_TRANSFORM and pipe_final_plan(words) < 0:
        member_unsupported(name, asked)
    var width = max(call.x.cols, 1)
    for s in range(max(target_step, 0)):  # small-loop(the steps before the asked one, once per sizing)
        var u = pipe_plan_at(words, s)
        if u >= 0:
            width = member_outputs(plans[u], MEMBER_OP_TRANSFORM, width, 1)
            if width <= 0:
                # (lane w696c: a step that keeps no column, SelectKBest(k=0): the zero-width word went into the next
                # step's sizing as its feature count. The fit refuses the n x 0 block or fits it (`member_step_no_column`); its
                # answer's width is read then: core/member_present_entry.mojo `_WIDTH_AFTER_FIT`)
                raise Error("NotFittedError: This " + name + " instance is not fitted yet (its output width is known after its fit)")
    if target_step < 0:
        call.out_cols = width
        call.out_dtype = MEMBER_F32
        call.classes = classes
        return
    var u = pipe_plan_at(words, target_step)
    var plan = plans[u].copy()
    plan.classes = classes if (plan.member.can(MEMBER_CAN_CLASSIFIER) and classes > 0) else plan.classes
    call.out_cols = member_outputs(plan, asked, width, max(call.y.cols, 1))
    call.out_dtype = member_output_dtype(plan, asked, width, max(call.y.cols, 1), MEMBER_DTYPE_UNSAID)
    call.classes = classes
