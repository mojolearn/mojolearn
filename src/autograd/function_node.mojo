# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A PUBLIC FUNCTION AS A NODE OF A SESSION AND OF A CAPTURED PROGRAM (lane w877, 2026-12-25; Andrew: "we should
refactor to put things into the composition format so we do not have code bloat"; docs/plans/SCIENTIFIC_COMPOSITION.md
part (b), THE ONE FORMAT). A session's functions (`s.fft.rfft(x)`; through C the method `function(function, positional,
arguments)`, whose arguments autograd/function_bind.mojo binds, lane w885) run any public function of the library
(its SciPy / scikit-learn path: "signal.sosfilt", "fft.rfft", "stats.ttest_1samp") on tensors of the session and
answers its outputs as tensors of the session, so scientific functions chain with each other and with the session's
own operations, are captured, saved and replayed with them, and are differentiated where a rule exists.

THE NODE RUNS THE SINGLE CALL. The function is called through the body of the library's own C function,
mojolearn_function_call (core/verify_c.mojo `verify_c_function_call_kept`: the C root's inside entry, which is that
body with no dsts). Its admission, its casts, its refusals, its route and its kernels are the single call's, word for
word: there is no second admission, no second handle table and no second body, and the bits of a node are the bits of
the call. The session lives in the nnsession unit and compiles no function table and no entry of another unit.
THE VALUES OF A NODE ARE PACKED ONCE (lane w1382; before, at every call): a node whose values no call changes (no
tensor stands for a value, no estimator of the session is among them) keeps their C form beside its plan
(`FnNodes.requests`, core/verify_c.mojo `VerifyCPacked`), and the C root keeps its decoded copy of them after the
node's first call, so a training step's or a replay's call of the node packs nothing, reads no key and decodes no
value. Every check of the call itself still runs at every call.

THE WORDS OF A NODE (the integer arguments of one OPS_FUNCTION operation, so the session's log, a captured program and
a saved program carry a function node with no new record field; the float arguments are empty):
    ints [FN_NODE_FORMAT, key low 32 bits, key high 32 bits, n, the n bytes of the function's path, m, the m bytes of
          the arguments' JSON text]
The key is FNV-1a over every word after the first three (autograd/nn_cbw.mojo's form). The arguments are ONE JSON
object, the C name of each argument -> value: None, a bool, a number, a string, a list or a mapping of these, or the
marker {"@input": i}, which names tensor i of the node's inputs for an array argument (the marker form of the single-cell
workflow's {"@object": i}; an array list, a sparse matrix by its parts, a text array, numbers and a tensor given for a
value have markers beside it: autograd/function_args.mojo), or {"@make": "<Class>", ...}: an object of the library made
once from the other members, objects among them
(curve_fit's `f`: {"@make": "UserObjective", "program": "<the saved model's path>"}), kept for the session's life and
handed to each call as its handle. A number is kept as its JSON text, so a float64 argument round-trips exactly.
{"@value": i} (lanes w883, w885) names tensor i for an argument the function takes as a value, not as an array (SciPy's
args of optimize.root and optimize.least_squares, find_peaks' height): the tensor's words are read at each call and are
that call's value, so the argument can carry a gradient where a rule reads it as an input (autograd/function_args.mojo,
optimize/rules_solvers.mojo).
AN ESTIMATOR IS A NODE TOO (lane w887): the path "PCA" or "PCA.transform" with the reserved argument "@new" or "@state":
autograd/member_node.mojo holds what differs, a state; every other line of this module serves both.
OPS_FUNCTION_OUTPUT [k] over a function node answers output number k of the same call (no second run; `fn_outputs` THE
NUMBERS). A SPARSE ANSWER is its parts, each an output of its own in SciPy's order, data, indices, indptr and shape, and
a LIST answer is its items: a later node names them by the same markers, so they pass with no copy and no cast.

ONE HANDLE, TWO STORES. An output is a tensor of the session (the handle every operation takes) AND, beside it, the
field of the call's RESULT it was made from (core/result_store.mojo: the function's own words in their own width,
float64, int64, complex128, ...), kept by the session for the life of the graph. A later FUNCTION node given that
tensor is lent the FIELD (its address, dtype and extents: a view, no copy, no cast: the next function reads exactly
the words the single call returned); a session OPERATION given it reads the tensor. On a host session a float32 (or
complex64, or int32) field IS the tensor's storage: one buffer, no copy in either direction. Every other width, and
every host field of a device session, is a LAZY LEAF of the tape (autograd/tape.mojo `lazy_leaf`, lane w878): its words are
made by one cast or one upload when a session operation first reads it, and never when only functions do. Each
transfer is counted where the bytes move and written in the node's record (`FnRecord`; a lazy leaf's when the record is
read, from the tape's own state), with where the function ran: nothing is silent. AN EMPTY OUTPUT (find_peaks of a
signal with no peak) is a tensor of length 0: read back, or given to the next function, as the single call's.

LIFETIME. The RESULTs a graph's function nodes kept are released by the public Session.reset (`release_records`), by a
later function node that joins the next graph of a tape a replay reset (`enter`), or when the session closes
(`release_all`): a tensor that views a field never outlives the field. A host executor's launches have run when they
return and a device upload stages its source at once, so nothing queued reads a released host field; a device field's
words are released after the session's queue drained (`FnNodes._release`).

ON THE DEVICE (lane w880; autograd/function_lend.mojo). In a device session an array the function reads in device memory
(its schema's "device_read") is lent where it lies, a tensor's words and an earlier answer's field alike, and the
function answers a device field: float32, complex64 and int32 words of it ARE the tensor's storage, as a host session's,
and another width is cast on the device when an operation first reads it. A chain of such functions crosses to the host
nowhere; a function that reads the host downloads what it is given, once per call.

WHAT A NODE ANSWERS WHEN ITS FUNCTION ANSWERS NO ARRAY OF NUMBERS (lane w998, 2026-12-28; before, each was refused):
  texts alone       (signal.choose_conv_method's word, metrics.classification_report's text): the tensor that stands for
                    them, as a member's texts have one (autograd/member_node.mojo AN ANSWER OF TEXTS): output
                    "<name>.@texts", the number of the texts. Session.function_value of it answers the texts; a later
                    node reads them as an array of texts, {"@input": i, "@text": "<name>.texts"}, or, where it takes a
                    value that may be a text, as that value, {"@value": i} (lane w1009: a parameter that takes
                    numbers alone reads the tensor's number, FN_SP_TEXT_VALUE); Session.function_report lists the
                    first text.
  a state           (import_model's program, importers.onnx.read's graph, adapters.h5ad.read_h5ad's data; a state
                    answered as a number: check_cv's splitter; the function's signature lists them, its fifth part,
                    autograd/function_bind.mojo): a state of the session, a
                    tensor of one word whose record owns the library's state, exactly as an estimator node's is. A
                    later node names it as its "@state" ("ImportedProgram.run": A LOADED PROGRAM IS A NODE, its inputs
                    lent as every node's are), and Session.function_value saves it.
  nothing           (linalg.require_identical, datasets.dump_svmlight_file, adapters.h5ad.write_h5ad): its TOKEN,
                    output "@done", one int32 word 1. The call is a node of the graph: a program replays it in its
                    place. A capture keeps a node whose tensor some output of the program depends on, so a program
                    that must write its file names the token among its outputs.
A TENSOR WRITTEN IN PLACE (lane w998; {"@input": i, "@inplace": true}, autograd/function_args.mojo): torch.nn.init's
tensor, clip_grad_norm_'s gradients, an out=. The meaning is PyTorch's (2.11.0, torch/nn/init.py and
torch/nn/utils/clip_grad.py; behaviour read, nothing copied): the function writes the tensor's own
words under no_grad, so NOTHING is recorded on the tape for the write and a parameter that requires a gradient still
does; a function given ONE such tensor returns it, so the node answers that tensor itself under one more handle
(nn.init.eye_(w) returns w), while a function given a list of them returns what it computes (clip_grad_norm_'s total
norm). THE VERSION COUNTER IS PYTORCH'S (lane w998a; autograd/tape.mojo `written_in_place`, `_vjp_needs`): each write
moves the version of the tensor's storage, which a reshape, a flatten, a detach and a transpose of it share; a backward
that needs a value saved before the write raises in torch's words ("one of the variables needed for gradient computation
has been modified by an inplace operation"), and one that needs none runs: a backward through an ADDITION of the written
tensor runs, one through a PRODUCT needs the other operand, one through exp needs exp's own result, so a backward from a
tensor that was itself written is refused when its producer saved it. WHICH WRITES ARE MADE is PyTorch's rule too
(autograd/ops_api.mojo `_function_lend_written`): torch.nn.init's functions and clip_grad_norm_ write under no_grad, a
leaf that requires a gradient included; every other in-place array is an out=, refused while the session records and
an argument requires a gradient, the written tensor included, a leaf or not ("functions with out=... arguments don't
support automatic differentiation, but one of the arguments requires grad.": lane w1009, what PyTorch gives an out=).
A VIEW IS WRITTEN THROUGH (lane w1009): a reshape, a transpose, a permutation and a sliced view alike, the base's
version moving; only a view whose elements share a word is refused, in PyTorch's words. A tensor of a device session is written
on its device; a function that writes host memory alone refuses it in words.

WHAT AN ORDINARY CALL PAYS: nothing. No operation of the session, no single function call and no admission was changed;
the two operation codes sit on the no-match path of the operation dispatch, after every other test. The public
Session.reset pays one length test (autograd/session_member.mojo).

State: per session (`FnNodes`, a field of OpsSession), touched only by function nodes. Serial by nature: one node is
one call; the function's own work is parallel inside."""
from std.memory import bitcast
from core.native_json_value import (
    JsonDoc, JSON_OBJECT, json_parse, json_kind, json_count,
)
from core.c_array_block import CArrayBlock  # lane w884: the one builder of a C call's array block
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_NONE, SCHEMA_VALUE_TEXT
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.host_ran import HOST_RAN_MARK
from core.result_array import (
    ResultArray, RESULT_DTYPE_TEXT, RESULT_NOTICES, RESULT_NOTICE_CATEGORIES, RESULT_LAYOUT_DEVICE, RESULT_RAN_ON_CPU,
)
from core.result_store import result_at, FunctionResultPtr
from core.fn_entry_kit import field_f64, fields_mint, fn_field_dims
from core.member_dtypes import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64, MEMBER_U8, MEMBER_U32, MEMBER_I8, MEMBER_C64, MEMBER_C128,
    MEMBER_BOOL, MEMBER_I16, MEMBER_U16, MEMBER_U64, MEMBER_F16, MEMBER_BF16,
)
from core.verify_c import (
    verify_c_function_find, verify_c_function_describe, verify_c_function_output,
    verify_c_result_free, verify_c_free, verify_c_function_reads, verify_c_function_signature,
    verify_c_member_signature, verify_c_method,
)
# lane w1382: a node's named values packed once, and the call that hands them on (THE VALUES OF A NODE ARE PACKED ONCE)
from core.verify_c import VerifyCPacked, verify_c_repack, verify_c_function_call_kept
from autograd.function_args import (
    FnArgs, fn_array_marker, fn_array_argument, fn_value_marker, fn_value_argument, FN_ARG_CONST, FN_ARG_SPARSE, FN_NEW_MARK,
    FN_STATE_MARK, FN_ARG_WRITTEN, FN_ARG_WRITTEN_ITEM, FN_ARG_PAIRS, FN_ARG_STATE_HELD, FN_ARG_MARKED, FN_ARG_WIDE,
)
from autograd.function_bind import (
    COMPOSED_YES, FnBinding, FnBlock, FnSignature, PATH_FUNCTION, fn_bind, fn_composed_word, fn_signature, fn_member_call,
    fn_member_signature, fn_signature_states,
)
from autograd.function_lend import fn_disown  # lane w880: a device answer the executor named as its own
from sequence.exec_trait import Exec
# lane w887: a member of an estimator as a node's target
from autograd.member_node import (
    MemberTarget, MemberHeld, MEMBER_NONE, member_value, member_plan_read, member_token,
    member_release, member_lent_places, MemberTexts,
)
from autograd.nn_cbw import _fnv
from autograd.program import OpsProgram
from autograd.rankn import ShapeN, RN_MAX_RANK
from autograd.tape import Tensor

#: The session operation codes OPS_FUNCTION and OPS_FUNCTION_OUTPUT (a function call, and one more visible output of the
#: call a function node made) and FN_NODE_FORMAT are autograd/function_node_words.mojo's (lane w1110), imported below.
from autograd.function_node_words import (
    OPS_FUNCTION, OPS_FUNCTION_OUTPUT, FN_NODE_FORMAT, FN_KEPT_NUMBER, FN_EXTENT_NONE, FN_EXTENT_DET, FN_EXTENT_KEPT,
    FN_EXTENT_PAIRS, FN_EXTENT_PARTS, FnGuard, FnOut, fn_node_words, fn_words_of, fn_words_key as _fn_key, fn_key_of,
    fn_refusal_words,
)
#: lane w998: core/function_call.mojo FUNCTION_KEEPS_THERE and FUNCTION_WRITES_THERE, restated (the session's unit compiles
#: nothing of the call): the key that ends the array block of a node that keeps device answers, which is also the name the
#: front is asked under whether the function has the slot; and the name it is asked under where it writes an in-place array
comptime FN_KEEPS_THERE = "@answers"
comptime FN_WRITES_THERE = "@writes:"
#: lane w998a: core/function_call.mojo FUNCTION_WRITES_NO_GRAD, restated: the name the front is asked under whether the
#: reference writes an in-place array under no_grad (torch.nn.init's tensor, clip_grad_norm_'s gradients)
comptime FN_WRITES_NO_GRAD = "@nograd:"
#: lane w1267: core/function_call.mojo FUNCTION_WRITES_ANY, restated: the name the front is asked under whether the
#: function writes an array in place at all (`fn_plan_marks`: the refusal of a tensor lent there without the mark)
comptime FN_WRITES_ANY = "@inplace:"
#: core/function_call.mojo FUNCTION_TAKES_COMPLEX, restated: whether an array takes complex elements
comptime FN_TAKES_COMPLEX = "@complex:"
#: lanes w998, w998a: the bits of `FnPlan.special`, the ONE word a node call reads for everything lane w998 added. A
#: node whose word is 0 (every node that writes no tensor in place, lends no pairs, holds no state of its own, answers
#: a number, no state and keeps nothing on a device) runs the statements it ran before, and tests this word alone.
#:   FN_SP_MARKED    an argument is of a marked form (autograd/function_args.mojo FN_ARG_MARKED and up)
#:   FN_SP_WRITES    an argument is a tensor the function writes in place
#:   FN_SP_RETURNED  exactly one is, given alone: the node answers that tensor itself, as the reference returns it
#:   FN_SP_NO_GRAD   the reference writes it under no_grad (torch.nn.init, torch.nn.utils.clip_grad_norm_): the write
#:                   is recorded nowhere and a parameter that requires a gradient may be written; without the bit the
#:                   write is an out=, which PyTorch refuses to differentiate through (`_function_lend_written`)
#:   FN_SP_TEXTS     the function answered no array of numbers at the node's first call: its texts get their tensor
#:   FN_SP_TOKEN     it answered nothing a tensor holds: the node answers its token
#:   FN_SP_KEEPS     a device session's node whose function answers its arrays on the device for such a caller
#:   FN_SP_STATES    an output is a state; bit FN_SP_STATE_SHIFT + k: visible output k is one
#:   FN_SP_TEXT_VALUE  (lane w1009) a tensor given for a value ({"@value": i}) names a parameter that may take a TEXT
#:                   (the front's answer, core/function_call.mojo FUNCTION_TAKES_TEXT: an enum's word, a union with a
#:                   text form): each call then asks whether the tensor stands for an earlier call's texts
#:                   (signal.choose_conv_method's word given as signal.convolve's method). Without the bit (find_peaks'
#:                   height, SciPy's args: numbers alone) a call reads each value's words and asks nothing; such a
#:                   parameter given a tensor that stands for texts reads its number, the count of the texts, as it
#:                   reads any tensor's
comptime FN_SP_MARKED = 1
comptime FN_SP_WRITES = 2
comptime FN_SP_RETURNED = 4
comptime FN_SP_NO_GRAD = 8
comptime FN_SP_TEXTS = 16
comptime FN_SP_TOKEN = 32
comptime FN_SP_KEEPS = 64
comptime FN_SP_STATES = 128
comptime FN_SP_STATE_SHIFT = 8
#: the visible outputs one word's state bits can name
comptime FN_SP_STATE_MAX = 48
#: lane w1009: above the state bits (FN_SP_STATE_SHIFT + FN_SP_STATE_MAX = 56)
comptime FN_SP_TEXT_VALUE = 72057594037927936
#: audit w1040a: the function writes ONE value to every element of its written tensor (torch.nn.init's constant_, ones_ and
#: zeros_, which are torch's `fill_` and `zero_`): made on a tensor that repeats words, where PyTorch refuses every
#: other write (torch 2.11.0, autograd/PROVENANCE.md). The bit above FN_SP_KEPT (below), 1 << 58
comptime FN_SP_FILLS = 288230376151711744
#: core/function_call.mojo FUNCTION_TAKES_TEXT, restated: whether a parameter may take a text
comptime FN_TAKES_TEXT = "@text:"
#: lane w1277: core/function_call.mojo FUNCTION_VALUE_THERE and FUNCTION_VALUE_SEVERAL, restated (A VALUE LENT ON THE DEVICE,
#: there): the name the front is asked under in which dtypes the function reads the VALUE of a param in device memory, and
#: the bit of its answer that says a tensor of more than one element is taken. FN_VALUE_DTYPES: the answer's dtype bits
#: (the numeric dtype codes are below 20)
comptime FN_VALUE_THERE = "@value:"
comptime FN_VALUE_SEVERAL = 1 << 40
comptime FN_VALUE_DTYPES = (1 << 20) - 1
#: lane w998: the number (`fn_outputs` THE NUMBERS) and the name of the TOKEN a node answers whose function answered no
#: array of numbers, no text and no state in its first call (linalg.require_identical, datasets.dump_svmlight_file): one
#: int32 word, 1, so that the call is a node of the graph, a program holds it, and a later node can follow it
comptime FN_TOKEN_NUMBER = 1073741824
comptime FN_TOKEN_OUTPUT = "@done"
#: lane w1026 (lane w917a's need 5): A FUNCTION'S KEPT OUTPUT. core/function_call.mojo FUNCTION_KEEPS_OUTPUT, restated: the
#: key a recording node whose rule reads the kept output (autograd/function_rules.mojo `fn_rule_kept`) adds to its array
#: block when an input requires a gradient, and the name of the field the call then answers it in (never public;
#: `fn_kept_entry`). FN_KEPT_NUMBER: the number (`fn_outputs` THE NUMBERS) a rule reads it by
#: (autograd/function_rule_kit.mojo `RuleBuild.keep_kept`). FN_SP_KEPT: the bit of `FnPlan.special` of such a node, above
#: the state bits (FN_SP_STATE_SHIFT + FN_SP_STATE_MAX = 56)
comptime FN_KEEPS_OUTPUT = "@kept"
comptime FN_SP_KEPT = 144115188075855872
# (FN_KEPT_NUMBER and FN_EXTENT_*, what the binding of a node's gradient depends on beside its shapes: lane w1110 moved them
# to autograd/function_node_words.mojo, imported above)

#: the kinds mojolearn_function_output answers (capi/mojolearn_core.h MOJOLEARN_OUTPUT_KIND_*)
comptime FN_KIND_SCALAR = 0
comptime FN_KIND_STATE = 3
#: mojolearn_function_describe's device bits (capi/mojolearn_core.h MOJOLEARN_DEVICE_*: 1 << DEVICE_GPU)
comptime _DEVICE_GPU_BIT = 1
#: the field of a RESULT that says which visible outputs exist in this call (core/member_host_door.mojo)
comptime _PRESENT_FIELD = "@present"
#: lane w1098a: in the place of a program's number (`FnNodes.kept_programs`): the state stays until the session closes
comptime _KEPT_BY_SESSION = 0

#: how an input reached the function (FnRecord.in_kinds): the earlier node's own field, lent by address; the tensor's
#: own float32 or int32 words, lent by address; the tensor's words downloaded once from the device
comptime FN_IN_FIELD = 0
comptime FN_IN_TENSOR = 1
comptime FN_IN_DOWNLOAD = 2
#: how an output became a tensor (FnRecord.out_kinds): the field's words are the tensor's storage (no copy); one
#: upload of the field's words; one cast into tape storage; not a tensor (text, a state, absent in this call); kept in
#: the function's own width only (no session operation has read it, so nothing was copied: a lazy leaf, or an output
#: of no element)
comptime FN_OUT_ALIAS = 0
comptime FN_OUT_UPLOAD = 1
comptime FN_OUT_CAST = 2
comptime FN_OUT_NONE = 3
comptime FN_OUT_FIELD = 4
#: what a field is as a tensor (`fn_tensor_form`): float32 words as they are; a wider float, cast; int32 words as they
#: are; another integer, cast to int32 words; not a tensor
comptime FN_T_FLOAT = 0
comptime FN_T_FLOAT_CAST = 1
comptime FN_T_IDS = 2
comptime FN_T_IDS_CAST = 3
comptime FN_T_NONE = 4


# (Moved, lane w1110: `fn_node_words`, `fn_words_of`, the words' key (`fn_words_key`, here `_fn_key`), `fn_key_of`,
# `fn_refusal_words` and `FnGuard` are autograd/function_node_words.mojo's, imported above: the same names from here.)


def _fn_text(ints: List[Int], mut at: Int, what: String) raises -> String:
    """The text at `at` (its byte count, then its bytes, one a word); `at` moves past it."""
    if at >= len(ints):
        raise Error("ValueError: Session.function: a damaged function node record (" + what + ")")
    var n = ints[at]
    at += 1
    if n < 0 or n > len(ints) - at:
        raise Error("ValueError: Session.function: a damaged function node record (" + what + ")")
    var bytes = List[UInt8](capacity=max(n, 1))
    for i in range(n):  # small-loop(one text's bytes, once per node bound)
        var b = ints[at + i]
        if b < 0 or b > 255:
            raise Error("ValueError: Session.function: a damaged function node record (" + what + ")")
        bytes.append(UInt8(b))
    at += n
    return String(from_utf8=Span(bytes))


# (Deleted, lane w1098: `_own_named` and `fn_saved_refusal`, the refusal to save a program that holds an estimator of the
# caller's own by its handle. autograd/program_states.mojo captures the estimator's state into the file instead.)


def fn_refusal_name(ints: List[Int]) raises -> String:
    """The function's path those words carry."""
    var at = 1
    return _fn_text(ints, at, "the refusal's name")


def fn_refusal_text(name: String) -> String:
    """The refusal of a backward through function `name`, which has no derivative rule: raised before the backward
    touches a gradient (autograd/ops_api.mojo `_function_refuse`)."""
    return ("ValueError: backward: the function '" + name + "' has no derivative rule for these arguments, and the "
        + "loss depends on a tensor it was given that requires a gradient. Give it a detached tensor "
        + "(Session.detach) to use its result as a constant, or define the rule with Session.custom_op")


def fn_cell_refusal(name: String) -> String:
    """The refusal of a recorded call of `name` that depends on a tensor that requires a gradient, where no gradient can go
    through a function."""
    return ("ValueError: Session.function: " + name + " inside a scan cell, a checkpointed segment or a custom "
        + "operation's program cannot carry a gradient; call it outside, or give it a detached tensor (Session.detach)")


def fn_guard_text(name: String, why: String) -> String:
    """The refusal of a backward through function `name` whose rule does not hold at these numbers: raised before the
    backward touches a gradient, as `fn_refusal_text`."""
    # (lane w895's needs, lane w898: "the derivative ... does not exist" was untrue of linalg.det at a singular matrix,
    # whose derivative, the cofactors, exists where the rule, the determinant times the inverse, does not hold)
    return ("ValueError: backward: the function '" + name + "' has no derivative rule that holds at this input: " + why
        + ". Give it a detached tensor (Session.detach) to use its result as a constant")


struct FnPlan(Copyable, Movable):
    """One function node's words, read once per session: the function's id, what it answers and where this library
    runs it (the front's answers), its named values, and which input each array argument names."""
    var words: Int
    var key: Int
    var name: String
    var function: Int
    var devices: Int
    var keys: List[String]
    var values: List[SchemaValue]
    #: per array argument its name (a list's items repeat it) and the input it names (-1: a sparse matrix or a text, told
    #: by `args`, autograd/function_args.mojo)
    var array_keys: List[String]
    var array_inputs: List[Int]
    var args: FnArgs
    #: lane w880, a device session: per array argument, the dtypes the function reads in device memory (1 << MEMBER code
    #: each: `fn_device_reads`); empty: every array is read on the host
    var device_reads: List[Int]
    #: lane w1277, a device session: per tensor given for a VALUE ({"@value": i}, `FnArgs.value_at`'s order), the front's
    #: answer to FN_VALUE_THERE: the dtypes in which the function reads that value in device memory, with FN_VALUE_SEVERAL
    #: (`fn_value_reads`). EMPTY when it reads none of them there: every node of a host session, every estimator's, and
    #: every function without the schema's "device_value", whose calls read the value on the host as they did
    var value_reads: List[Int]
    var n_inputs: Int
    var out_names: List[String]
    var out_kinds: List[Int]
    var n_scalars: Int
    #: the number (`FnRecord.numbers`) of the output a function node itself answers: the first that is an array of numbers
    #: (of any length, 0 included) in the node's FIRST call in this session (-1 until then). Which outputs a call answers
    #: follows from its arguments (butter's output='sos' answers `sos` alone), so it is the same at every later call; a
    #: call in which that output is absent is refused in words (the node's tensor is a fixed value of a program)
    var primary: Int
    #: the derivative rule's handle (autograd/function_rules.mojo `fn_rule_find`: the rule door's answer, opaque here), -1
    #: none; and what the rule is beside its programs (autograd/rule_door.mojo RULE_T_*; lane w1110: the range compares of
    #: the rule's number the session made, answered once with the rule by the family that owns it)
    var rule: Int
    var rule_traits: Int
    #: audit w1106j: whether the two words above, `extent_kind` and the marks of a layer's method were asked for (autograd/
    #: ops_api.mojo `_function_rule`): at a function node's first call that a gradient is asked of, so never in an inference session
    var rule_read: Bool
    #: the custom operations bound for this node's gradients, by the signature of the output and the shapes they were
    #: bound with, whether each carries the function's rule (False: it refuses), and the rule's guard
    var bound_sigs: List[Int]
    var bound_ops: List[Int]
    var bound_ruled: List[Bool]
    var bound_guards: List[FnGuard]
    #: the objects made for {"@make": ...} arguments (their C states and families), freed with the session
    var made_states: List[Int]
    var made_families: List[Int]
    #: lane w883: the arguments' JSON text as the node's words hold it, for a derivative rule that calls the function's
    #: own family again at the solution (optimize/rules_solvers.mojo); read once per binding
    var arguments: String
    #: lane w887: the estimator's member the node calls (kind MEMBER_NONE: the node calls a function)
    var member: MemberTarget
    #: lane w906 (lane w899's needs): the method leaves a fitted Gaussian process' kernel_ at other numbers than its fit's
    #: (log_marginal_likelihood(theta, clone_kernel=False)), so what a rule has read of the state is read again
    var moves_kernel: Bool
    #: lane w906a: the method changes its estimator and its answer may hold floats (its schema's output dtype: fit_transform,
    #: not fit nor a fit_predict of integer labels), so where a recorded answer can carry no gradient (a scan cell, a
    #: checkpointed segment) the call is refused BEFORE it runs, not after the estimator has changed
    var changes_and_answers: Bool
    #: lane w906: by field of the call's RESULT, the visible output it was at the last call (-1: none of its own), where
    #: `fn_outputs` looks first: a replay's fields stand where the last run's did
    var field_outputs: List[Int]
    #: lane w906: the numbers of the call (`FnArgs.rule_numbers`) as the fields of ONE RESULT, minted by the node's first
    #: recorded call and freed with the session; how many (-1: not asked yet)
    var numbers: Int
    var n_numbers: Int
    #: lanes w998, w998a: THE ONE WORD of a node that is not the common one (FN_SP_* above), 0 for every other: what
    #: `_function_run` reads, once a call, in place of a test per feature. Decided when the plan is built
    #: (`fn_plan_marks`, the outputs that are states in `fn_plan_build`, FN_SP_KEEPS by the session), but for
    #: FN_SP_TEXTS and FN_SP_TOKEN, which the node's first call decides, as it decides `primary`
    var special: Int
    #: lane w1026: FN_EXTENT_* above, 0 for nearly every node: ONE compare of a word per differentiable call, where the
    #: rule's number was compared with the determinant's
    var extent_kind: Int

    def __init__(out self):
        self.special = 0
        self.extent_kind = FN_EXTENT_NONE
        self.moves_kernel = False
        self.changes_and_answers = False
        self.field_outputs = List[Int]()
        self.numbers = 0
        self.n_numbers = -1
        self.member = MemberTarget()
        self.made_states = List[Int]()
        self.made_families = List[Int]()
        self.arguments = String("")
        self.words = 0
        self.key = 0
        self.name = String("")
        self.function = -1
        self.devices = 0
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.array_keys = List[String]()
        self.array_inputs = List[Int]()
        self.args = FnArgs()
        self.device_reads = List[Int]()
        self.value_reads = List[Int]()
        self.n_inputs = 0
        self.out_names = List[String]()
        self.out_kinds = List[Int]()
        self.n_scalars = 0
        self.primary = -1
        self.rule = -1
        self.rule_traits = 0
        self.rule_read = False
        self.bound_sigs = List[Int]()
        self.bound_ops = List[Int]()
        self.bound_ruled = List[Bool]()
        self.bound_guards = List[FnGuard]()

    def reads(self, k: Int) -> Int:
        """The dtypes in which the function reads array argument `k` (a tensor, an item of a list, each part of a sparse
        matrix) where it lies on the device, one bit 1 << MEMBER dtype code each; 0: on the host. Of an argument written
        in place (FN_ARG_WRITTEN, lane w998): the dtypes in which the function writes it there."""
        return self.device_reads[k] if k < len(self.device_reads) else 0


def _fn_on_device(plan: FnPlan) -> Bool:
    """Whether a function node's call may read, write or answer in device memory: a function this library runs on its
    GPU, not asked for device='cpu' (lane w887: an estimator node's arrays are its state's, asked at the call:
    ops_api.mojo `_member_reads`)."""
    if (plan.devices & _DEVICE_GPU_BIT) == 0 or plan.member.kind != MEMBER_NONE:
        return False
    for j in range(len(plan.keys)):  # small-loop(the function's named values)
        if plan.keys[j] == "device" and plan.values[j].kind == SCHEMA_VALUE_TEXT and plan.values[j].text == "cpu":
            return False
    return True


def fn_device_reads(plan: FnPlan) raises -> List[Int]:
    """`FnPlan.device_reads` of a device session's node: asked of the front per array argument, once per node per
    session. None for a function this library runs on no GPU, or one asked for device='cpu'. An argument written in place
    is asked where the function writes it (lane w998: core/function_call.mojo FUNCTION_WRITES_THERE)."""
    var reads = List[Int]()
    if not _fn_on_device(plan):
        return reads^
    for k in range(len(plan.array_keys)):  # small-loop(the array arguments)
        if plan.args.forms[k] == FN_ARG_WRITTEN or plan.args.forms[k] == FN_ARG_WRITTEN_ITEM:
            reads.append(verify_c_function_reads(plan.function, String(FN_WRITES_THERE) + plan.array_keys[k]))
        else:
            reads.append(verify_c_function_reads(plan.function, plan.array_keys[k]))
    return reads^


def fn_value_reads(plan: FnPlan) raises -> List[Int]:
    """`FnPlan.value_reads` of a device session's node (lane w1277; core/function_call.mojo A VALUE LENT ON THE DEVICE): the
    front's answer for each tensor given for a value, asked once per node per session; empty when the node has no such
    tensor, when the function is run on no GPU here or was asked for device='cpu', and when it reads none of these values
    in device memory, so that a call of such a node tests one length and reads its values on the host as before."""
    var reads = List[Int]()
    if len(plan.args.value_at) == 0 or not _fn_on_device(plan):
        return reads^
    var some = False
    for v in range(len(plan.args.value_at)):  # small-loop(the tensors that stand for values: one or two)
        var word = verify_c_function_reads(plan.function, String(FN_VALUE_THERE) + plan.keys[plan.args.value_at[v]])
        reads.append(word)
        some = some or word != 0
    if not some:
        reads.clear()
    return reads^


def fn_keeps_there(plan: FnPlan) raises -> Bool:
    """FN_SP_KEEPS of a device session's node (lane w998): whether the function has the slot by which a caller
    that keeps device answers says so (core/function_call.mojo FUNCTION_KEEPS_THERE: datasets.make_*). One question of the
    front per node per session."""
    if not _fn_on_device(plan):
        return False
    return verify_c_function_reads(plan.function, String(FN_KEEPS_THERE)) != 0


def fn_plan_marks(mut plan: FnPlan) raises:
    """Lane w998a: the marked forms among a node's array arguments (autograd/function_args.mojo FN_ARG_MARKED and up)
    folded into `FnPlan.special`, ONCE per node per session, so that no call tests an argument for them: whether one is
    written in place, whether exactly one is and is given alone (the node then answers that tensor), and whether the
    reference writes it under no_grad (one question of the front per written argument: the schema's role of the array).
    An estimator's method takes no written tensor and no pairs: refused in words here, before anything runs."""
    # lane w1009: FN_SP_TEXT_VALUE, one question of the front per tensor given for a value, once per node per session
    # (an estimator's method is asked nothing: its values keep the test every value had)
    for v in range(len(plan.args.value_at)):  # small-loop(the tensors that stand for values: none for most nodes)
        if (plan.member.kind != MEMBER_NONE
                or verify_c_function_reads(plan.function, String(FN_TAKES_TEXT) + plan.keys[plan.args.value_at[v]]) != 0):
            plan.special |= FN_SP_TEXT_VALUE
    var alone = 0
    var of_function = plan.member.kind == MEMBER_NONE
    for k in range(len(plan.args.forms)):  # small-loop(the node's array arguments, once per node per session)
        var form = plan.args.forms[k]
        # lane w1267, THE MARK IS THE ONE SOURCE OF "THIS CALL WRITES AN OPERAND". The planner, the memory plan and the
        # solvers' replay read a call's words (autograd/op_declared.mojo `op_function_lifetime`: "@inplace"), and the
        # tape's version counter moves for a marked argument alone (FN_SP_WRITES below). Session.function's binding
        # writes the mark for every tensor given to an array the function writes (autograd/function_bind.mojo
        # `_put_written`), but a node's words may come from a program file nobody of this library wrote, and every
        # other form was lent as any input is (the tensor's own words, by address): the function then wrote a tensor
        # no word of the node named, no version moved, and each of those readers took the call for one that writes
        # nothing. Refused here, where the node's plan is made, before anything runs: an array the function writes
        # (its schema's "inplace": the front's answer, FN_WRITES_ANY) takes a tensor under the mark or nothing.
        # COST: one question of the front per array argument that is not marked as written, once per node per
        # session (never by a call); an estimator's method has no such array and is asked nothing.
        if (of_function and form != FN_ARG_WRITTEN and form != FN_ARG_WRITTEN_ITEM and form != FN_ARG_STATE_HELD
                and verify_c_function_reads(plan.function, String(FN_WRITES_ANY) + plan.array_keys[k]) != 0):
            raise Error("TypeError: Session.function: " + plan.name + ": argument '" + plan.array_keys[k] + "' is an "
                + "array the function writes in place, and the node's arguments do not say so: a tensor written in "
                + "place is named {\"@input\": i, \"@inplace\": true} (Session.function writes the mark for a tensor "
                + "given there); leave the argument out, or name the tensor so")
        if form < FN_ARG_MARKED:
            continue
        plan.special |= FN_SP_MARKED
        if form == FN_ARG_STATE_HELD or form == FN_ARG_WIDE:  # (lane w1026: a wide value is lent, written nowhere)
            continue
        if plan.member.kind != MEMBER_NONE:
            raise Error("TypeError: Session.function: " + plan.name + ": argument '" + plan.array_keys[k] + "' is marked "
                + "\"@inplace\" or \"@complex\": an estimator's method takes its arrays as tensors (a function's "
                + "argument takes the marks)")
        if form == FN_ARG_PAIRS:
            # (lane w998a) pairs read as complex64 are given to an argument that takes complex numbers; any other
            # refuses the mark in words, here, where the node is bound: the function never sees a dtype it would
            # refuse in words that do not name the mark
            if verify_c_function_reads(plan.function, String(FN_TAKES_COMPLEX) + plan.array_keys[k]) == 0:
                raise Error("TypeError: Session.function: " + plan.name + ": argument '" + plan.array_keys[k]
                    + "' is marked \"@complex\", and " + plan.name + " takes no complex numbers there: give the "
                    + "tensor without the mark (its last axis is then an axis of real numbers)")
            continue
        plan.special |= FN_SP_WRITES
        if (plan.name.endswith("nn.init.constant_") or plan.name.endswith("nn.init.ones_")
                or plan.name.endswith("nn.init.zeros_")):
            plan.special |= FN_SP_FILLS
        if form == FN_ARG_WRITTEN:
            alone += 1
        if verify_c_function_reads(plan.function, String(FN_WRITES_NO_GRAD) + plan.array_keys[k]) != 0:
            plan.special |= FN_SP_NO_GRAD
    if alone == 1:
        plan.special |= FN_SP_RETURNED


def fn_written_alone(plan: FnPlan) -> Int:
    """The array argument that is the one tensor written in place and given alone (FN_SP_RETURNED); -1: none. A scan
    of the node's few forms, by a call of such a node only."""
    for k in range(len(plan.args.forms)):  # small-loop(the node's array arguments)
        if plan.args.forms[k] == FN_ARG_WRITTEN:
            return k
    return -1


def fn_of_member(arguments: String) -> Bool:
    """Whether a node's arguments are an estimator node's: the mapping itself has the NAME "@new" or "@state". A text that
    is one of these words (a function's mode="@new", an array of texts), and a name inside a value, is the caller's data and
    marks nothing (lane w906: the words were looked for anywhere in the text, so a function given the text "@new" was read
    as an estimator's node and refused). One pass of the bytes up to the first mark; once per node per session."""
    var text = arguments.as_bytes()
    var new_word = String(FN_NEW_MARK)
    var state_word = String(FN_STATE_MARK)
    var made = new_word.as_bytes()
    var state = state_word.as_bytes()
    var n = len(text)
    var depth = 0
    var at = 0
    while at < n:  # small-loop(the arguments' JSON bytes, once per node per session)
        var c = Int(text[at])
        at += 1
        if c == ord("{") or c == ord("["):
            depth += 1
        elif c == ord("}") or c == ord("]"):
            depth -= 1
        elif c == ord('"'):
            var start = at
            while at < n and Int(text[at]) != ord('"'):  # small-loop(one text's bytes)
                at += 2 if Int(text[at]) == ord("\\") else 1
            var end = min(at, n)
            at += 1
            if depth != 1 or not (_same_bytes(text, start, end, made) or _same_bytes(text, start, end, state)):
                continue
            while at < n and Int(text[at]) <= ord(" "):  # small-loop(the space before a name's colon)
                at += 1
            if at < n and Int(text[at]) == ord(":"):
                return True
    return False


@always_inline
def _same_bytes(text: Span[UInt8, _], start: Int, end: Int, word: Span[UInt8, _]) -> Bool:
    """Whether bytes [start, end) of `text` are `word`."""
    if end - start != len(word):
        return False
    for i in range(len(word)):  # small-loop(a mark's six bytes)
        if text[start + i] != word[i]:
            return False
    return True


def fn_plan_build(ints: List[Int]) raises -> FnPlan:
    """The plan of the node these words describe: the words checked against their key, the function found by its path
    and described by the front (mojolearn_function_find, _describe, _output: once per function node per session), the
    arguments parsed once. A function this library does not know, an argument that is no JSON value and an input no
    argument names are refused here, in words, before anything runs."""
    if len(ints) < 5 or ints[0] != FN_NODE_FORMAT:
        raise Error("ValueError: Session.function: a damaged function node record")
    if _fn_key(ints) != fn_key_of(ints):
        raise Error("ValueError: Session.function: a damaged function node record (its key does not match its words)")
    var plan = FnPlan()
    plan.words = len(ints)
    plan.key = fn_key_of(ints)
    var at = 3
    plan.name = _fn_text(ints, at, "the function's path")
    var arguments = _fn_text(ints, at, "the arguments")
    if at != len(ints):
        raise Error("ValueError: Session.function: a damaged function node record (extra words)")
    if fn_of_member(arguments):  # lane w887: an estimator node
        try:
            member_plan_read(plan.name, arguments, plan.member, plan.keys, plan.values, plan.array_keys,
                             plan.array_inputs, plan.args, plan.out_names, plan.out_kinds, plan.n_scalars,
                             plan.made_states, plan.made_families)
            if plan.member.changes and len(plan.out_names) > 1:  # (the last output is the estimator)
                # the method's output dtype (mojolearn_estimator_method); -1, decided by the call, may be a float's
                var dtype = verify_c_method(plan.member.class_name, plan.member.member)[4]
                var form = fn_tensor_form(dtype)
                plan.changes_and_answers = not (form == FN_T_IDS or form == FN_T_IDS_CAST or dtype == RESULT_DTYPE_TEXT)
        except error:
            fn_plan_release(plan)
            raise error^
        plan.devices = _DEVICE_GPU_BIT  # (where a state runs is the state's own: MemberHeld.on_gpu)
        if plan.member.member == "log_marginal_likelihood":
            for j in range(len(plan.keys)):  # small-loop(the method's named values)
                if plan.keys[j] == "clone_kernel" and plan.values[j].number == 0.0:
                    plan.moves_kernel = True
        _plan_inputs(plan)
        return plan^
    plan.function = verify_c_function_find(plan.name)
    var devices = 0
    var n_out = verify_c_function_describe(plan.function, devices)
    plan.devices = devices
    for k in range(n_out):  # small-loop(the function's visible outputs, once per node per session)
        var kind = 0
        plan.out_names.append(verify_c_function_output(plan.function, k, kind))
        plan.out_kinds.append(kind)
        if kind == FN_KIND_SCALAR:
            plan.n_scalars += 1
    # (Deleted, lane w998: the refusal "answers no array or number" of a function without an output that is an array or a
    # number: such a node answers its state, its texts' tensor or its token, FN_TOKEN_OUTPUT)
    if n_out > 0:
        # lane w998: the outputs that are STATES, which the function's signature lists (its fifth part: the schema's kind
        # "state", import_model's program, whose field holds the family and the state; and "handle_of", check_cv's
        # splitter, a state answered as a number). The front's kind word says neither (a state output is described as
        # the int64 data it is stored as). The node answers each as a state of the session (autograd/member_node.mojo
        # `member_function_states`). One more question of the front per node per session
        # (lane w998a: kept as bits of the plan's one word, `FnPlan.special`: no list of the plan grows)
        var listed = fn_signature_states(verify_c_function_signature(plan.function))
        for j in range(len(listed)):  # small-loop(the outputs that are states: none for most, else one)
            for k in range(min(n_out, FN_SP_STATE_MAX)):  # small-loop(the function's visible outputs)
                if plan.out_names[k] == listed[j]:
                    plan.special |= FN_SP_STATES | (1 << (FN_SP_STATE_SHIFT + k))
    var doc = JsonDoc()
    var raw = List[UInt8](capacity=arguments.byte_length())
    var view = arguments.as_bytes()
    for i in range(len(view)):  # small-loop(the arguments' JSON bytes, once per node per session)
        raw.append(view[i])
    var root = json_parse(doc, raw)
    if json_kind(doc, root) != JSON_OBJECT:
        raise Error("TypeError: Session.function: arguments must be a mapping of the function's argument names to "
            + "their values")
    try:
        for i in range(json_count(doc, root)):  # small-loop(the function's arguments)
            var key = doc.names[root][i].copy()
            var node = doc.kids[root][i]
            if fn_array_marker(doc, node):
                fn_array_argument(plan.name, key, doc, node, plan.array_keys, plan.array_inputs, plan.args)
                continue
            if fn_value_marker(doc, node):
                # {"@value": i}: a tensor where the function takes a value (find_peaks' height, SciPy's args of
                # optimize.root): read by the one reader of the marks (autograd/function_args.mojo); its words become
                # the value at each call (autograd/ops_api.mojo `_function_values`), and the placeholder holds none
                # until then
                fn_value_argument(plan.name, key, doc, node, len(plan.values), plan.args)
                plan.values.append(SchemaValue(SCHEMA_VALUE_NONE, 0.0, String("")))
            else:
                # a plain value, or an object of the library by its construction, made ONCE, here, and handed to every
                # call of the node as its handle (curve_fit's UserObjective over a saved program's path, an estimator, a
                # list of them): autograd/member_node.mojo `member_value`, the one maker
                var value = member_value(doc, node, plan.name, key, plan.made_states, plan.made_families, False)
                plan.values.append(value^)
            plan.keys.append(key^)
        member_lent_places(plan.values, plan.args.used, plan.member.lent)  # lane w907a: the session's estimators among them
        if len(plan.args.column_names) > 0:  # lane w887
            raise Error("TypeError: Session.function: " + plan.name + ": a matrix with column names is an estimator's X; "
                + "a function takes the matrix, {\"@input\": i}")
    except error:
        fn_plan_release(plan)
        raise error^
    _plan_inputs(plan)
    plan.arguments = arguments^
    return plan^


def _plan_inputs(mut plan: FnPlan) raises:
    """How many inputs the node takes, every one named by some argument (else refused in words, and what the plan made
    freed)."""
    for i in range(len(plan.args.used)):  # small-loop(the inputs the arguments name)
        plan.n_inputs = max(plan.n_inputs, plan.args.used[i] + 1)
    var named = List[Bool](length=max(plan.n_inputs, 1), fill=False)
    for i in range(len(plan.args.used)):  # small-loop(as above)
        named[plan.args.used[i]] = True
    for i in range(plan.n_inputs):  # small-loop(the node's inputs)
        if not named[i]:
            fn_plan_release(plan)
            raise Error("ValueError: Session.function: " + plan.name + ": no argument names input " + String(i)
                + " ({\"@input\": " + String(i) + "})")
    # the numbers of the call stand after the tensors for a derivative rule (autograd/ops_api.mojo `_function_graph`)
    var after = plan.n_inputs
    for k in range(len(plan.array_inputs)):  # small-loop(the array arguments)
        if plan.args.forms[k] == FN_ARG_CONST:
            plan.array_inputs[k] = after
            after += 1
        elif plan.args.forms[k] == FN_ARG_SPARSE and plan.member.kind == MEMBER_NONE:
            # (lane w1106e: the parts of a sparse matrix, for a rule that reads them; `FnArgs.rule_numbers` in the same order)
            var at = plan.args.parts[k]
            for p in range(3):  # small-loop(the matrix's three parts)
                var given = plan.args.sparse[at].inputs[p]
                if given < 0:
                    given = after
                    after += 1
                plan.args.sparse[at].rule_inputs.append(given)


def fn_plan_release(mut plan: FnPlan):
    """The objects a plan made for its arguments ({"@make": ...}) freed, each once, an object before those it was made of,
    and the numbers of its call (the session's close, after every record's release; or a plan refused while it was
    built). Never raises."""
    for back in range(len(plan.made_states)):  # small-loop(the objects one node made: none or one)
        var j = len(plan.made_states) - 1 - back
        try:
            verify_c_free(plan.made_families[j], plan.made_states[j])
        except:
            pass
    plan.made_states.clear()
    plan.made_families.clear()
    if plan.numbers != 0:
        verify_c_result_free(plan.numbers)
        plan.numbers = 0
        plan.n_numbers = -1


# (`FnOut`, where one visible output of a call is: lane w1110 moved it, unchanged, to autograd/function_node_words.mojo,
# imported above, so that a family's rule that reads a call's record through the rule door compiles this one struct)


struct FnRecord(Copyable, Movable):
    """What one function node did, for Session.function_report and for the later nodes that name its outputs: the
    function, where it ran and why, how each input reached it, how each output became a tensor, and the transfers,
    counted where the bytes moved."""
    var serial: Int
    var owner: Int
    var generation: Int
    var dead: Bool
    #: the node's plan (FnNodes.plans), and the tensor its call made (its graph's: `Tape.leaf_state` says if it lives)
    var plan: Int
    var made: Tensor
    #: the outputs held as lazy leaves no read of the record has found made yet: the tensor and its output
    var lazy: List[Tensor]
    var lazy_out: List[Int]
    #: the inputs, and which hold integers, when one of them requires a gradient (else none): what the rule of a further
    #: output reads
    var grad_input: List[Tensor]
    var grad_ids: List[Bool]
    #: lane w1106e: rows and columns of each sparse argument of a recorded call whose rule reads them (-1, -1: not told); empty
    #: for every other call
    var part_shapes: List[Int]
    var name: String
    var ran_gpu: Bool
    var why: String
    var in_names: List[String]
    var in_kinds: List[Int]
    #: the call's outputs, one entry each in the function's order: every visible output, and in the place of one that the
    #: call answered in PARTS (a sparse matrix's data, indices, indptr and shape; a list's items) each part under its
    #: field's name ("span_tree.indptr", "coeffs.0"). `numbers`: the number a program names the entry by (`fn_outputs`)
    var numbers: List[Int]
    var out_names: List[String]
    var out_kinds: List[Int]
    var out_dtypes: List[Int]
    #: a TEXT output's value (a result's message), "" for every other output
    var out_texts: List[String]
    var outs: List[FnOut]
    var copies: Int
    var uploads: Int
    var downloads: Int
    var notices: List[String]
    var notice_categories: List[Int]
    var held: List[Int]
    #: lane w887: the state an estimator node ran on (none for a function)
    var member: MemberHeld
    #: lane w880: by output, whether its field lives on the device; whether any does; and the addresses of the fields'
    #: words the executor names as its own buffers (autograd/function_lend.mojo `fn_adopt`)
    var resident: List[Bool]
    var on_device: Bool
    var adopted: List[Int]
    #: lane w1456: THE CALL IS FLOAT64: an array it was lent is a float64 tensor of the session (a caller who wants
    #: float64 answers gives float64 tensors: the dtype= word of a function is the function's own and means what its
    #: schema says, an encoder's output type as well as a solver's width). Its float64 answers are then float64 tensors
    #: of the session, the function's own words where they lie (autograd/ops_api.mojo `_function_tensor`); False: every
    #: answer is what it was
    var wide: Bool
    #: lane w1463: by input of `grad_input`, whether its tensor held float64 numbers when the call ran: what the rule of
    #: a further output is told of the inputs (autograd/ops_api.mojo `_function_output`). Filled by a float64 call alone
    #: (`_function_run`'s float64 instance): empty for every other call, which appends nothing to it
    var grad_wide: List[Bool]

    def __init__(out self):
        self.wide = False
        self.grad_wide = List[Bool]()
        self.member = MemberHeld()
        self.resident = List[Bool]()
        self.on_device = False
        self.adopted = List[Int]()
        self.notice_categories = List[Int]()
        self.serial = 0
        self.owner = 0
        self.generation = 0
        self.dead = False
        self.plan = -1
        self.made = Tensor(0, 0, 0)
        self.lazy = List[Tensor]()
        self.lazy_out = List[Int]()
        self.grad_input = List[Tensor]()
        self.grad_ids = List[Bool]()
        self.part_shapes = List[Int]()
        self.name = String("")
        self.ran_gpu = False
        self.why = String("")
        self.in_names = List[String]()
        self.in_kinds = List[Int]()
        self.numbers = List[Int]()
        self.out_names = List[String]()
        self.out_kinds = List[Int]()
        self.out_dtypes = List[Int]()
        self.out_texts = List[String]()
        self.outs = List[FnOut]()
        self.copies = 0
        self.uploads = 0
        self.downloads = 0
        self.notices = List[String]()
        self.held = List[Int]()

    def has_output(self, number: Int) -> Bool:
        """Whether this call answered output `number` (lane w1026: asked of a function's kept output, FN_KEPT_NUMBER, by
        the gradient of a node that keeps one)."""
        for k in range(len(self.numbers)):  # small-loop(one call's outputs)
            if self.numbers[k] == number:
                return True
        return False

    def entry_of(self, number: Int) raises -> Int:
        """The entry of output `number` in this call; refused in words when the call did not answer it."""
        for k in range(len(self.numbers)):  # small-loop(one call's outputs)
            if self.numbers[k] == number:
                return k
        raise Error("ValueError: Session.function: " + self.name + " did not answer output " + String(number)
            + " in this call")


struct FnRuleFound(ImplicitlyCopyable, Movable):
    """What a path's family answered for its derivative rule (autograd/function_rules.mojo `fn_rule_find`): the rule's handle (-1:
    none), what it is beside its programs (RULE_T_*) and what its binding depends on beside its shapes (FN_EXTENT_*)."""
    var rule: Int
    var traits: Int
    var extent_kind: Int

    def __init__(out self):
        self.rule = -1
        self.traits = 0
        self.extent_kind = FN_EXTENT_NONE


struct FnAttach(ImplicitlyCopyable, Movable):
    """The field beside one tensor: the handle's slot generation when it was made, the record that made it (its index
    and serial) and which entry of the record's outputs it is."""
    var generation: Int
    var record: Int
    var serial: Int
    var output: Int

    def __init__(out self, generation: Int, record: Int, serial: Int, output: Int):
        self.generation = generation
        self.record = record
        self.serial = serial
        self.output = output


struct FnRefusal(Copyable, Movable):
    """A tensor of a recording graph whose backward would need a derivative the function that made it has none of: the
    node of the graph, and the function's path. With a `flag` (lane w882) the function has a rule whose guard answered
    that one value: the backward is refused when it is not 0, with the words `text`. With a `why` (lane w883) the
    function has a rule whose condition THIS CALL did not meet, decided when the node ran (a solve that did not
    converge, a singular Jacobian): the backward is refused in those words."""
    var tensor: Tensor
    var name: String
    var flag: List[Tensor]
    var text: String
    var why: String
    #: lane w914: the layer's state this tensor's gradient reads (0: none) and the number of the node that made the tensor
    var state: Int
    var serial: Int

    def __init__(out self, tensor: Tensor, name: String):
        self.tensor = tensor
        self.name = name.copy()
        self.flag = List[Tensor]()
        self.text = String("")
        self.why = String("")
        self.state = 0
        self.serial = 0


struct FnNodes(Movable):
    """A session's function nodes: the plans by key, the records of the live graphs, and the field beside each output
    tensor (by slot). Touched only by function nodes."""
    var plans: List[FnPlan]
    #: lane w1382: by a plan's place, its named values packed for the C call (`fn_call`): empty until a function node's
    #: first call, then kept for the session's life for a node whose values no call changes. Its own list because a plan
    #: is copyable and a packed request is not (it owns what the C root keeps for it, freed once when it ends)
    var requests: List[VerifyCPacked]
    var by_key: Dict[Int, Int]
    #: the plans of a node that ran inside a call of the same words, whose own plan was out (`find`)
    var again: List[Int]
    var records: List[FnRecord]
    var attached: Dict[Int, FnAttach]
    var serial: Int
    #: the records whose graph is gone, taken by the next nodes: a program run many times holds one run's records
    var free: List[Int]
    #: by tape: the graph (its generation) the tape's last function node joined
    var graphs: Dict[Int, Int]
    #: the tensors a backward must not need, read once per backward of a graph that holds a custom operation
    #: (autograd/ops_api.mojo `_function_refuse`)
    var refusals: List[FnRefusal]
    #: by function path, its signature (lane w885): what each call's arguments are bound by and its answer's words
    var signatures: Dict[String, FnSignature]
    #: lane w914: by a layer's state, the number of the last node that replaced what its backward reads
    var replaced: Dict[Int, Int]
    #: audit w1106a (autograd/member_compose.mojo `_members`): by an estimator's state tensor and the attribute that shows its
    #: members ("<handle>:<path>"), the tensors of the states that attribute answered in the live graph, and their classes.
    #: The attribute answers a copy of each member (autograd/member_node.mojo MemberAnswered), so a second call of the
    #: same estimator in one graph reads these and copies nothing. Touched only by a recorded call of an estimator over
    #: others whose rows require a gradient; emptied when an entry is found whose graph is gone
    var member_tensors: Dict[String, List[Int]]
    var member_classes: Dict[String, List[String]]
    #: lane w1110e (autograd/member_compose.mojo THE LINE): by a class, the columns of the line its family has of how its answers
    #: are made of its members', none for a class made of none. Asked of the family once a class (`_line_asked`), by a session
    #: that records
    var composed: Dict[String, List[String]]
    #: audit w1106j: by function path, what its family answered when the session asked for its derivative rule (autograd/ops_api.mojo
    #: `_function_rule`): one question a path a session, however many nodes name it
    var rules: Dict[String, FnRuleFound]
    #: lane w998: the last node that answered the tensor it wrote in place: the handle it answered (its slot and
    #: generation) and its record (its place and serial). That handle has no field beside it, so the call's warnings are
    #: found here by Session.function, which asks them right after the call (-1: none)
    var returned_slot: Int
    var returned_generation: Int
    var returned_record: Int
    var returned_serial: Int
    #: lane w1098: the states rebuilt from a program file (autograd/program_states.mojo): the nodes of the loaded programs
    #: name them by their handles, and no plan or record owns one. One entry a state and program that uses it: its family,
    #: its handle, the program's number (`_KEPT_BY_SESSION`: until the session closes). A state is freed with its last entry
    var kept_families: List[Int]
    var kept_states: List[Int]
    var kept_programs: List[Int]
    #: the address of the process's counts of host crossings (core/resident_upload_count.mojo `handoff_counts`), which a device
    #: session reads around every function node's call: looked up by its name once per session, at the first (0: not yet)
    var crossings_at: Int
    #: lane w1284: the copies between host and device of every function node this session ran, those of a derivative rule's own programs
    #: included, whose records end with their program: the arrays that came home, added where a node's record is kept, and the uploads
    #: of a wide value's host field. (A lazy answer's upload is counted by the tape that makes it: `Tape.leaf_uploads`)
    var came_home: Int
    var went_up: Int
    #: by the code of an operation that draws (gamma_sample, poisson_sample, bernoulli), the place of its refusing node's plan
    #: (autograd/ops_api.mojo `_drawn`): the node's words are made once per code per session
    var draws: Dict[Int, Int]
    #: the saved forms of the caller's own estimators given as values (`bind`), each written as text once per value it has
    var saved_texts: MemberTexts
    #: the function or method `bind` bound last is also run as the nodes of the estimators it is over (`FnSignature.composed`):
    #: autograd/session_member.mojo reads it after the bind, one word a call
    var composes: Bool

    def __init__(out self):
        self.composes = False
        self.saved_texts = MemberTexts()
        self.crossings_at = 0
        self.came_home = 0
        self.went_up = 0
        self.draws = Dict[Int, Int]()
        self.kept_families = List[Int]()
        self.kept_states = List[Int]()
        self.kept_programs = List[Int]()
        self.returned_slot = -1
        self.returned_generation = 0
        self.returned_record = -1
        self.returned_serial = 0
        self.signatures = Dict[String, FnSignature]()
        self.replaced = Dict[Int, Int]()
        self.member_tensors = Dict[String, List[Int]]()
        self.member_classes = Dict[String, List[String]]()
        self.composed = Dict[String, List[String]]()
        self.rules = Dict[String, FnRuleFound]()
        self.plans = List[FnPlan]()
        self.requests = List[VerifyCPacked]()
        self.by_key = Dict[Int, Int]()
        self.again = List[Int]()
        self.records = List[FnRecord]()
        self.attached = Dict[Int, FnAttach]()
        self.serial = 0
        self.free = List[Int]()
        self.graphs = Dict[Int, Int]()
        self.refusals = List[FnRefusal]()

    def bind(mut self, name: String, var positional: SchemaValue, var arguments: SchemaValue, var listed: List[Int],
             block: FnBlock, mut inputs: List[Int]) raises -> List[Int]:
        """The words of the node that one call of function `name` is (autograd/function_bind.mojo THE BINDING): its
        positional and named values, `listed` the tensors a C caller names by {"@input": i}, `block` the call's arrays; the
        node's tensors into `inputs`. The signature is asked of the front at the path's first call in this session: a
        class's and a method's ("PCA", "PCA.fit"; lane w897), else a function's."""
        if name not in self.signatures:
            var text = String("")
            var path = verify_c_member_signature(name, text)
            if path == PATH_FUNCTION:
                var made = fn_signature(verify_c_function_signature(verify_c_function_find(name)))
                made.composed = fn_composed_word(name)
                self.signatures[name] = made^
            else:
                self.signatures[name] = fn_member_signature(path, text)
        ref sig = self.signatures[name]  # (lane w1250: read once a call; before, twice, and a third time for a member)
        self.composes = sig.composed == COMPOSED_YES
        if sig.path != PATH_FUNCTION:
            fn_member_call(name, sig, positional, arguments)
        var b = FnBinding(name.copy(), listed^, block)
        swap(b.saved, self.saved_texts)  # (a refused call drops them: the next one writes them again)
        fn_bind(name, sig, positional^, arguments^, b)
        swap(b.saved, self.saved_texts)
        swap(inputs, b.inputs)
        return fn_words_of(name, b.body)

    def leading(self, name: String) raises -> List[String]:
        """The outputs the answer of function `name`, bound in this session, unpacks into (none: every one)."""
        return self.signatures[name].leading.copy()

    def dropped(self, name: String) raises -> List[String]:
        """The outputs the reference's answer of function `name` leaves out."""
        return self.signatures[name].dropped.copy()

    def find(self, ints: List[Int]) raises -> Int:
        """The index of the plan these node words name, or -1: one dictionary read per node run. A plan that is taken out
        for a call this one runs inside (a derivative rule's program that puts the question the node itself put,
        optimize.least_squares with max_nfev=1) leaves a place without words: the node then has a plan of its own in
        `again`, bound at its first such run and used by every later one (lane w906a: it was bound, and the objects of its
        arguments made, at every run)."""
        if len(ints) < 5 or ints[0] != FN_NODE_FORMAT:
            raise Error("ValueError: Session.function: a damaged function node record")
        var key = fn_key_of(ints)
        var found = self.by_key.find(key)
        if not found:
            return -1
        var i = found.value()
        if self.plans[i].words == len(ints):
            return i
        if self.plans[i].words == 0:
            for j in range(len(self.again)):  # small-loop(the plans of nodes that ran inside their own call: none or one)
                if self.plans[self.again[j]].key == key and self.plans[self.again[j]].words == len(ints):
                    return self.again[j]
        return -1

    def add(mut self, var plan: FnPlan) -> Int:
        """Keep a plan until the session closes. Its place; once per node bound."""
        var key = plan.key
        var i = len(self.plans)
        var first = self.by_key.find(key)
        self.plans.append(plan^)
        self.requests.append(VerifyCPacked())  # (lane w1382: the plan's place in both lists; nothing allocated)
        if first and self.plans[first.value()].words == 0:
            self.again.append(i)  # (the first is out: `find`)
        else:
            self.by_key[key] = i
        return i

    def enter[E: Exec](mut self, mut ex: E, owner: Int, generation: Int) raises:
        """A function node joins the graph of tape `owner` at `generation`: the records that tape made before its
        last reset are dead (their tensors are gone), and the RESULTs they kept are released here, once. One dictionary
        read per node; the records are scanned only by the first function node of a tape's next graph."""
        var last = self.graphs.find(owner)
        if last and last.value() == generation:
            return
        self.graphs[owner] = generation
        var drained = False
        for k in range(len(self.records)):  # small-loop(the session's function nodes, once per graph)
            if self.records[k].owner == owner and self.records[k].generation != generation and not self.records[k].dead:
                self._release(ex, k, drained)
        var kept = List[FnRefusal]()
        for k in range(len(self.refusals)):  # small-loop(the refusing tensors, once per graph)
            if self.refusals[k].tensor._owner != owner or self.refusals[k].tensor._generation == generation:
                kept.append(self.refusals[k].copy())
        self.refusals = kept^

    def add_record(mut self, var rec: FnRecord) -> Int:
        """Keep the record of one node: in a dead record's place when there is one."""
        if len(self.free) > 0:
            var at = self.free.pop()
            self.records[at] = rec^
            return at
        self.records.append(rec^)
        return len(self.records) - 1

    def in_order(self) -> List[Int]:
        """The live records in the order their functions were called (a dead record's place is taken again, so the list
        itself is not in that order): an insertion sort by serial, for Session.function_report only."""
        var order = List[Int](capacity=max(len(self.records), 1))
        for k in range(len(self.records)):  # small-loop(the graph's function nodes, once per report)
            if self.records[k].dead:
                continue
            order.append(k)
            var j = len(order) - 1
            while j > 0 and self.records[order[j - 1]].serial > self.records[k].serial:  # small-loop(as above)
                order[j] = order[j - 1]
                j -= 1
            order[j] = k
        return order^

    def _release[E: Exec](mut self, mut ex: E, k: Int, mut drained: Bool) raises:
        """The RESULTs record `k` kept, freed. A device field's words (lane w880) may still be read by a queued launch:
        the queue is drained first, once for all the records one caller releases (`drained`)."""
        if self.records[k].on_device:
            if not drained:
                ex.sync()
                drained = True
            fn_disown(ex, self.records[k].adopted)
            self.records[k].adopted.clear()
        for j in range(len(self.records[k].held)):  # small-loop(the RESULTs one node kept: one or two)
            verify_c_result_free(self.records[k].held[j])
        if len(self.replaced) > 0 and self.records[k].member.state != 0:
            # lane w927: what a layer kept of this record's forward ends with the record (the words it borrowed are the
            # graph's), so a backward node in a later graph finds no forward before it and is refused by name (lane
            # w914's F1). One length test a released record for a session without layers
            var last = self.replaced.find(self.records[k].member.state)
            if last and last.value() == self.records[k].serial:
                _ = self.replaced.pop(self.records[k].member.state)
        member_release(self.records[k].member)  # lane w887: the state the node owns (none for a function)
        self.records[k].held.clear()
        self.records[k].outs.clear()
        self.records[k].lazy.clear()
        self.records[k].lazy_out.clear()
        self.records[k].grad_input.clear()
        self.records[k].grad_ids.clear()
        self.records[k].dead = True
        self.free.append(k)

    def release_records[E: Exec](mut self, mut ex: E) raises:
        """The session's graph was reset (the public Session.reset): no function node is left to report, and every
        kept RESULT is released, a replay's too (its tensors ended with its run). The plans stay."""
        var drained = False
        for k in range(len(self.records)):  # small-loop(the session's function nodes, once per reset)
            if not self.records[k].dead:
                self._release(ex, k, drained)
        self.records.clear()
        self.attached.clear()
        self.free.clear()
        self.graphs.clear()
        self.refusals.clear()
        self.replaced.clear()  # lane w914
        self.returned_slot = -1  # lane w998
        self.returned_record = -1

    def release_all[E: Exec](mut self, mut ex: E) raises:
        """The session closes: every kept RESULT released, every plan dropped."""
        self.release_records(ex)
        # (lane w1382: what the C root kept of each node's values is freed as its request ends, before the plans whose
        # values the requests were packed from and before the objects those plans made)
        self.requests.clear()
        for k in range(len(self.plans)):  # small-loop(the session's function node plans, once at close)
            fn_plan_release(self.plans[k])
        self.plans.clear()
        self.by_key.clear()
        self.again.clear()
        self.draws.clear()
        self.saved_texts = MemberTexts()
        while len(self.kept_states) > 0:  # small-loop(the states of the loaded programs; after the plans, which may hold one)
            self._drop_kept(len(self.kept_states) - 1)

    def keep_state(mut self, family: Int, state: Int, pid: Int):
        """A state rebuilt from a program file, this session's from here on, which program `pid` uses. Once per captured
        state per program of the file per load."""
        self.kept_families.append(family)
        self.kept_states.append(state)
        self.kept_programs.append(pid)

    def _drop_kept(mut self, at: Int):
        """Entry `at` of the kept states, gone, and its state freed when no other entry names it. Never raises."""
        var family = self.kept_families.pop(at)
        var state = self.kept_states.pop(at)
        _ = self.kept_programs.pop(at)
        if state in self.kept_states:
            return
        try:
            verify_c_free(family, state)
        except:
            pass

    def pin_states(mut self, pid: Int):
        """The states program `pid` uses stay until the session closes: another program of the session takes this one in (a
        scan's cell, a checkpoint's segment) and names the same ones. One length test in a session that loaded no program
        with states."""
        for k in range(len(self.kept_states)):  # small-loop(the states of the loaded programs)
            if self.kept_programs[k] == pid:
                self.kept_programs[k] = _KEPT_BY_SESSION

    def free_program(mut self, pid: Int):
        """Program `pid` is freed, and each state that it alone used, a later one before an earlier. A plan of its nodes
        stays, unasked: no other node's words name those handles. One length test in a session that loaded no program with
        states. Never raises."""
        var k = len(self.kept_states) - 1
        while k >= 0:  # small-loop(the states of the loaded programs)
            if self.kept_programs[k] == pid:
                self._drop_kept(k)
            k -= 1

    def record_of(self, slot: Int, generation: Int) -> Int:
        """The record whose output the tensor in `slot` (of handle generation `generation`) is, or -1: the tensor
        was not made by a function node, or its slot was freed and taken again since, or its graph was reset. (Audit
        w1374: the tests are `record_and_output`'s, the one body: a second copy of them stood here, so the fault arm
        w877-stale-field, which breaks the generation's test, no longer reached the lending of an input)"""
        var output = -1
        return self.record_and_output(slot, generation, output)

    def record_and_output(self, slot: Int, generation: Int, mut output: Int) -> Int:
        """`record_of`, and into `output` what `output_of` answers, in ONE read of the dictionary (lane w1351: the two
        read the same entry one after the other for every input of every function node's call, `_function_lend`). -1,
        `output` untouched: no such record (`record_of`)."""
        var found = self.attached.find(slot)
        if not found:
            return -1
        var a = found.value()
        if a.generation != generation or a.record >= len(self.records):
            return -1
        if self.records[a.record].dead or self.records[a.record].serial != a.serial:
            return -1
        output = a.output
        return a.record

    def output_of(self, slot: Int) -> Int:
        """Which entry of its record's outputs the tensor in `slot` is (after `record_of` answered its record)."""
        var found = self.attached.find(slot)
        if not found:
            return -1
        return found.value().output


# THE RESULT OF A NODE'S CALL IS FOUND IN THE STORE ONCE A CALL (audit w1374; lane w1351's T4): `answer` of the readers below
# is that RESULT (none: the call kept none), which autograd/ops_api.mojo `_function_run` finds right after the call and
# hands to each. Each found it again by the store's name, four to six times a node a step. A RESULT's block does not move
# while its handle lives (core/result_store.mojo), and the node's record frees it, after every reader here.


def fn_ran_gpu(plan: FnPlan, held: MemberHeld, notices: List[String], answer: Optional[FunctionResultPtr],
               mut why: String) raises -> Bool:
    """Where the call ran, in the library's own words (core/host_ran.mojo): a CPU library runs every call on the CPU;
    a GPU library runs it on the GPU unless it has no kernel of the function on its column (the call was forwarded to
    the CPU library beside it), the call's notices say a data-sized part ran on the CPU, or the entry left the
    where-it-ran word in the call's RESULT `answer` (core/result_array.mojo RESULT_RAN_ON_CPU: a function of a few numbers,
    which raises no notice; lane w927, the one form for the lanes that needed it). `why`: the reason it ran on the CPU
    for a GPU request, the notice or the word's clause. The fields are scanned from the last one, where an entry
    appends the word: one name compare of a few bytes a field, once per function node's call, on a GPU library only."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    else:
        if plan.member.kind != MEMBER_NONE and not held.on_gpu:  # lane w887
            why = String("the estimator was made on the CPU, or this library has no GPU kernel of it")
            return False
        if (plan.devices & _DEVICE_GPU_BIT) == 0:
            why = String("this library has no GPU kernel of ") + plan.name + ": the CPU library beside it ran the call"
            return False
        for k in range(len(notices)):  # small-loop(one call's notices: none or one)
            if notices[k].find(HOST_RAN_MARK) >= 0:
                why = notices[k].copy()
                return False
        if answer:
            var kept = answer.value()
            for back in range(len(kept[].arrays)):  # small-loop(the RESULT's fields: a handful)
                var i = len(kept[].arrays) - 1 - back
                if kept[].arrays[i].name == RESULT_RAN_ON_CPU:
                    why = String("")
                    for b in range(max(len(kept[].arrays[i].data) - 1, 0)):  # small-loop(one clause's bytes)
                        why += chr(Int(kept[].arrays[i].data[b]))
                    return False
        return True


def fn_result_notices(plan: FnPlan, answer: Optional[FunctionResultPtr], mut categories: List[Int]) raises -> List[String]:
    """The warnings the call's RESULT `answer` holds (its reserved fields: "notices", NUL-ended texts, and "notice_categories",
    one int64 word each, read byte by byte), the categories into `categories`. Asked after `fn_outputs`, which has said
    which fields are the function's outputs (`FnPlan.field_outputs`): two name compares for each of the others, so none
    for a call that answered its outputs alone."""
    var texts = List[String]()
    categories.clear()
    if not answer:
        return texts^
    var kept = answer.value()
    for i in range(len(kept[].arrays)):  # small-loop(the RESULT's fields: a handful)
        if plan.field_outputs[i] >= 0:
            continue
        if kept[].arrays[i].name == RESULT_NOTICE_CATEGORIES:
            var words = len(kept[].arrays[i].data) // 8
            for w in range(words):  # small-loop(one call's notices: none or one)
                var word = 0
                for b in range(8):  # small-loop(the 8 bytes of one little-endian word)
                    word |= Int(kept[].arrays[i].data[8 * w + b]) << (8 * b)
                categories.append(word)
            continue
        if kept[].arrays[i].name != RESULT_NOTICES:
            continue
        var one = List[UInt8]()
        for b in range(len(kept[].arrays[i].data)):  # small-loop(the notices' bytes: short texts)
            var c = kept[].arrays[i].data[b]
            if c == UInt8(0):
                texts.append(String(from_utf8=Span(one)))
                one.clear()
            else:
                one.append(c)
    while len(categories) < len(texts):  # small-loop(a notice without a category word: a user warning, category 1)
        categories.append(1)
    return texts^


def fn_call(plan: FnPlan, mut request: VerifyCPacked, block: CArrayBlock, mut scalars: List[Float64]) raises -> Int:
    """THE CALL of a function node: mojolearn_function_call's body run on the plan's function with its named values and
    the block's arrays, every output kept in the RESULT, the visible scalars into `scalars`. The RESULT's handle (0: none
    kept). (An estimator node's call is autograd/member_node.mojo `member_call`: the caller's branch, autograd/ops_api.mojo
    `_function_run`, which stood here.)
    `request`: the plan's packed values (`FnNodes.requests`, the plan's place). A node whose values no call changes
    packs them at its first call and never again (lane w1382; before, every call packed them and the C root decoded
    them back): `plan.keys` and `plan.values` of such a node are written nowhere after the plan is built (the writers
    are autograd/ops_api.mojo `_function_values`, `_function_values_there` and `_function_text_value`, which a node
    with a tensor for a value alone reaches, and `_member_values`, which a node with an estimator of the session among
    its values alone reaches), and their lists' buffers do not move with the plan. Any other node packs at each call, as
    before. Two length tests a call decide which."""
    var fixed = len(plan.args.value_at) == 0 and len(plan.member.lent) == 0
    if not fixed or not request.packed:
        verify_c_repack(request, plan.keys, plan.values)
    var handle = verify_c_function_call_kept(plan.function, request, fixed, block.keys, block.datas, block.ranks,
                                             block.shapes, block.dtypes, Int(scalars.unsafe_ptr()), plan.n_scalars)
    _ = len(plan.values)  # read through their addresses during the call (AGENTS.md part 6)
    _ = len(scalars)  # written through its address during the call (AGENTS.md part 6)
    _ = len(block.extents)  # read through their addresses during the call
    _ = len(block.descs)
    return handle


def _part_owner(out_names: List[String], field: String) -> Int:
    """The visible output a RESULT field that has no output's own name is a part of ("lap.indptr" of "lap", "coeffs.0" of
    "coeffs"), -1 none (the reserved fields)."""
    var f = field.as_bytes()
    for k in range(len(out_names)):  # small-loop(the function's visible outputs: name compares only)
        var n = out_names[k].byte_length()
        if len(f) > n + 1 and f[n] == UInt8(46) and field.startswith(out_names[k]):
            return k
        if len(f) > n + 1 and f[n] == UInt8(95) and field.startswith(out_names[k]):
            # lane w1106i: an item of a list a function answers one a layer or one a parameter ("combined_0" of "combined",
            # "branch_weights_1" of "branch_weights"): the name, then digits alone. Before, such an answer had no tensor
            var digits = True
            for i in range(n + 1, len(f)):  # small-loop(the characters of one field's name)
                digits = digits and f[i] >= UInt8(48) and f[i] <= UInt8(57)
            if digits:
                return k
    if len(out_names) == 1 and out_names[0] == "grads" and len(f) > 0 and f[0] != UInt8(64):
        return 0  # lane w1106i: mpnn_backward's one answer, a gradient a parameter under the parameter's own name
    if len(out_names) > 0 and len(f) > 0 and f[0] >= UInt8(48) and f[0] <= UInt8(57):
        # lane w1177: an item of an answer that is a list itself (a splitter's split: the (train, test) pairs "0.0", "0.1",
        # ..): no output's name begins with a digit
        return 0
    return -1


def _parts_in_order(kept: FunctionResultPtr, owner: String, at: List[Int]) -> List[Int]:
    """The fields `at` of the RESULT `kept` one output came in, in the order a caller names them: a sparse matrix's data,
    indices, indptr and shape as SciPy writes one (the entries keep them in orders of their own); a list's items as the
    call kept them."""
    if len(at) > 4:
        return at.copy()  # (more parts than a matrix has: a list, no name of which is asked for)
    var order = List[Int](capacity=len(at))
    var names: List[String] = [owner + ".data", owner + ".indices", owner + ".indptr", owner + ".shape"]
    for s in range(4):  # small-loop(a sparse matrix's four fields)
        for p in range(len(at)):  # small-loop(one output's fields: a handful)
            if kept[].arrays[at[p]].name == names[s]:
                order.append(at[p])
    if len(order) == len(at):
        return order^
    return at.copy()


def _output_entry(mut rec: FnRecord, place: FnOut, name: String, number: Int):
    rec.outs.append(place)
    rec.out_names.append(name.copy())
    rec.numbers.append(number)


def fn_outputs(mut plan: FnPlan, handle: Int, answer: Optional[FunctionResultPtr], scalars: List[Float64],
               mut rec: FnRecord, mut extra: Int) raises:
    """Where each output of the call is, into `rec` (`outs`, `out_names`, `numbers`): a field of the call's RESULT
    (`handle`, found as `answer`; 0 and none: none kept) by its name, or, for a scalar the call wrote into its values, a
    float64 field of one more RESULT minted here (`extra`, 0 when no scalar came that way) so that every output is a
    field. A visible output answered in parts is one entry a part. An output that does not exist in this call ("@present"
    0, or no field of its name) answers result 0.
    THE NUMBERS. Visible output k of a function of n outputs is number k; its part j is k + n (j + 1): a program names a
    part by a number that does not move when another output has more parts in a later run."""
    var n_out = len(plan.out_names)
    # each visible output's field in the RESULT (-1 none), the fields that are parts of one, and the call's presence
    # bytes, read in ONE pass of its fields; a field is asked first whether it is the output it was at the last call
    # (`FnPlan.field_outputs`: one name compare a field on a replay, not one an output)
    var at_of = List[Int](length=max(n_out, 1), fill=-1)
    var part_owner = List[Int]()
    var part_at = List[Int]()
    var present = List[UInt8]()
    if answer:
        var kept = answer.value()
        while len(plan.field_outputs) < len(kept[].arrays):  # small-loop(as below, at the node's first call)
            plan.field_outputs.append(-1)
        for i in range(len(kept[].arrays)):  # small-loop(the RESULT's fields: a handful)
            var before = plan.field_outputs[i]
            if before >= 0 and kept[].arrays[i].name == plan.out_names[before]:
                at_of[before] = i
                continue
            plan.field_outputs[i] = -1
            if kept[].arrays[i].name == _PRESENT_FIELD:
                present = kept[].arrays[i].data.copy()
                continue
            var own = False
            for k in range(n_out):  # small-loop(the function's visible outputs: name compares only)
                if kept[].arrays[i].name == plan.out_names[k]:
                    at_of[k] = i
                    own = True
                    plan.field_outputs[i] = k
            if not own:
                var owner = _part_owner(plan.out_names, kept[].arrays[i].name)
                if owner >= 0:
                    part_owner.append(owner)
                    part_at.append(i)
    var loose = List[ResultArray]()
    var loose_at = List[Int]()
    var s = 0
    for k in range(n_out):  # small-loop(the function's visible outputs)
        var exists = k >= len(present) or present[k] != UInt8(0)
        var at = at_of[k]
        if len(rec.member.answered) > 0:
            # lane w887: the states this output answers (best_estimator_, estimators_), each a tensor of one word.
            # (Lane w998: a function's too, `member_function_states`: the test was the node's kind, a length now)
            var first = len(rec.outs)
            for j in range(len(rec.member.answered)):  # small-loop(the states one call answered)
                if rec.member.answered[j].output != k:
                    continue
                loose.append(member_token())
                loose_at.append(len(rec.outs))
                rec.member.answered[j].entry = len(rec.outs)
                # _output_entry's three appends, written here: rec may not be passed beside its own field's name
                var state_name = rec.member.answered[j].name.copy()
                var state_number = k + n_out * (rec.member.answered[j].item + 1)
                rec.outs.append(FnOut(-1, len(loose) - 1))
                rec.out_names.append(state_name^)
                rec.numbers.append(state_number)
            if len(rec.outs) > first:
                if plan.out_kinds[k] == FN_KIND_SCALAR:
                    s += 1  # (lane w998: a state a function answered as a number took one of the call's values)
                continue
        if at >= 0:
            _output_entry(rec, FnOut(handle if exists else 0, at), plan.out_names[k], k)
            if plan.out_kinds[k] == FN_KIND_SCALAR:
                s += 1
            continue
        if plan.out_kinds[k] == FN_KIND_SCALAR:
            if exists and s < len(scalars):
                loose.append(field_f64(plan.out_names[k], scalars[s]))
                loose_at.append(len(rec.outs))
                _output_entry(rec, FnOut(-1, len(loose) - 1), plan.out_names[k], k)
            else:
                _output_entry(rec, FnOut(0, 0), plan.out_names[k], k)
            s += 1
            continue
        if plan.out_kinds[k] == FN_KIND_STATE and plan.member.kind != MEMBER_NONE:
            # lane w887: an estimator node's state, a tensor of one word whose record owns it
            loose.append(member_token())
            loose_at.append(len(rec.outs))
            rec.member.entry = len(rec.outs)
            _output_entry(rec, FnOut(-1, len(loose) - 1), plan.out_names[k], k)
            continue
        var fields = List[Int]()
        for p in range(len(part_owner)):  # small-loop(the RESULT's fields that are parts: none for most calls)
            if part_owner[p] == k:
                fields.append(part_at[p])
        if len(fields) == 0:
            _output_entry(rec, FnOut(0, 0), plan.out_names[k], k)
            continue
        var kept = answer.value()  # (a part is a field of the RESULT, so there is one)
        fields = _parts_in_order(kept, plan.out_names[k], fields)
        for j in range(len(fields)):  # small-loop(one output's parts)
            _output_entry(rec, FnOut(handle if exists else 0, fields[j]), kept[].arrays[fields[j]].name,
                          k + n_out * (j + 1))
    if len(loose) > 0:
        extra = fields_mint(loose^)
        for j in range(len(loose_at)):  # small-loop(the scalars the call wrote into its values)
            rec.outs[loose_at[j]] = FnOut(extra, rec.outs[loose_at[j]].field)


def fn_token_entry(mut rec: FnRecord) raises -> Int:
    """Lane w998: the TOKEN (FN_TOKEN_OUTPUT) as one more output of the call `rec` records, a field of a RESULT minted
    here and kept by the record; its place among the record's outputs. For a node whose function answered nothing a
    tensor can hold; once per call of such a node."""
    var data: List[UInt8] = [UInt8(1), UInt8(0), UInt8(0), UInt8(0)]
    var fields = List[ResultArray]()
    fields.append(ResultArray(String(FN_TOKEN_OUTPUT), MEMBER_I32, 1, 1, 0, data^))
    var minted = fields_mint(fields^)
    rec.held.append(minted)
    rec.outs.append(FnOut(minted, 0))
    rec.out_names.append(String(FN_TOKEN_OUTPUT))
    rec.numbers.append(FN_TOKEN_NUMBER)
    rec.out_kinds.append(FN_OUT_NONE)
    rec.out_dtypes.append(MEMBER_I32)
    rec.out_texts.append(String(""))
    rec.resident.append(False)
    return len(rec.outs) - 1


def fn_kept_entry(mut rec: FnRecord, handle: Int, answer: Optional[FunctionResultPtr]) raises:
    """Lane w1026: the function's KEPT OUTPUT (FN_KEEPS_OUTPUT), the field of RESULT `handle` (`answer`) the call added
    for this node, as one more entry of its record, after every output and part and under its own number: no visible output's entry
    moves. Its dtype word says "no tensor", which the answer's listing (`function_outputs`) already skips; a rule reads
    the field itself (autograd/ops_api.mojo `_function_tensor` asks the field its dtype). Nothing for a call that kept
    none: one whose inputs require no gradient, or a median. Once per call of a node with FN_SP_KEPT, and of no other
    (one pass of name compares over the RESULT's fields)."""
    if not answer:
        return
    var kept = answer.value()
    for i in range(len(kept[].arrays)):  # small-loop(the RESULT's fields: a handful)
        if kept[].arrays[i].name != FN_KEEPS_OUTPUT:
            continue
        rec.outs.append(FnOut(handle, i))
        rec.out_names.append(String(FN_KEEPS_OUTPUT))
        rec.numbers.append(FN_KEPT_NUMBER)
        rec.out_kinds.append(FN_OUT_NONE)
        rec.out_dtypes.append(-1)
        rec.out_texts.append(String(""))
        rec.resident.append(kept[].arrays[i].on_device())
        if kept[].arrays[i].on_device():
            rec.on_device = True
        return


def fn_outputs_clear(mut rec: FnRecord):
    """Lane w998: what `fn_outputs` and the pass after it wrote into `rec`, taken out again, for a second reading of the
    same call's RESULT after its texts were marked (autograd/ops_api.mojo `_function_run`, a node's first call only)."""
    rec.outs.clear()
    rec.out_names.clear()
    rec.numbers.clear()
    rec.out_kinds.clear()
    rec.out_dtypes.clear()
    rec.out_texts.clear()
    rec.resident.clear()
    rec.on_device = False


def fn_output_listed(names: List[String], entry: String) -> Bool:
    """Whether an output's entry ("statistic", or a part of one, "lap.data") is of an output `names` holds."""
    for k in range(len(names)):  # small-loop(a function's outputs: a handful)
        if entry == names[k]:
            return True
    return _part_owner(names, entry) >= 0


def fn_lend_text_field(rec: FnRecord, who: String, key: String, name: String, mut block: CArrayBlock) raises:
    """The TEXT output `name` of the call `rec` records, as the array `key` of a later call: its values lent in place."""
    for k in range(len(rec.out_names)):  # small-loop(one call's outputs)
        if rec.out_names[k] != name:
            continue
        var o = rec.outs[k]
        if o.result == 0:
            raise Error("ValueError: Session.function: " + who + ": argument '" + key + "': " + rec.name
                + " did not answer '" + name + "' in this call")
        ref f = result_at(o.result)[].arrays[o.field]
        if f.dtype != RESULT_DTYPE_TEXT:
            raise Error("TypeError: Session.function: " + who + ": argument '" + key + "': output '" + name + "' of "
                + rec.name + " is not text; name its tensor with {\"@input\": i}")
        var dims: List[Int] = [f.rows]
        block.add(key, Int(f.data.unsafe_ptr()), RESULT_DTYPE_TEXT, dims)
        return
    raise Error("ValueError: Session.function: " + who + ": argument '" + key + "': " + rec.name + " has no output '"
        + name + "'")


def fn_tensor_form(dtype: Int) -> Int:
    """What a field of MEMBER dtype `dtype` is as a tensor (FN_T_*). The 16-bit float words (linalg.to_bf16's bits, a stored
    float16 weight) are whole numbers here, as the single call's uint16 array: a function given the tensor is lent the
    field itself, its words as they are, on the device or the host (lane w910a)."""
    if dtype == MEMBER_F32 or dtype == MEMBER_C64:
        return FN_T_FLOAT
    if dtype == MEMBER_F64 or dtype == MEMBER_C128:
        return FN_T_FLOAT_CAST
    if dtype == MEMBER_I32:
        return FN_T_IDS
    if (dtype == MEMBER_I64 or dtype == MEMBER_U8 or dtype == MEMBER_U32 or dtype == MEMBER_I8 or dtype == MEMBER_BOOL
            or dtype == MEMBER_I16 or dtype == MEMBER_U16 or dtype == MEMBER_U64 or dtype == MEMBER_BF16
            or dtype == MEMBER_F16):
        return FN_T_IDS_CAST
    return FN_T_NONE


def fn_field_dtype(field: ResultArray) -> Int:
    """The MEMBER dtype of a field's elements, wherever they live (a device field's word carries the device bit)."""
    return field.dtype & ~RESULT_LAYOUT_DEVICE if field.on_device() else field.dtype


def fn_tensor_shape(field: ResultArray) raises -> ShapeN:
    """The tensor shape of a field: its extents (an extent of 0 kept: an empty answer), and a last axis of 2 for a
    complex field (its (re, im) pairs, as torch.view_as_real)."""
    var dims = fn_field_dims(field)
    var dtype = fn_field_dtype(field)
    if dtype == MEMBER_C64 or dtype == MEMBER_C128:
        dims.append(2)
    if len(dims) > RN_MAX_RANK:
        raise Error("ValueError: Session.function: output '" + field.name + "' has " + String(len(dims))
                    + " dimensions; a tensor has at most " + String(RN_MAX_RANK))
    var d = Array[Int, RN_MAX_RANK](fill=1)
    for k in range(len(dims)):  # small-loop(ndim: tensor rank, at most 8): shape metadata, no data
        d[k] = dims[k]
    return ShapeN(len(dims), d^)


def fn_text_of(field: ResultArray) raises -> String:
    """A TEXT field's first value (a result's message), for the record."""
    var one = List[UInt8]()
    if field.dtype != RESULT_DTYPE_TEXT:
        return String("")
    for b in range(len(field.data)):  # small-loop(one short text's bytes)
        if field.data[b] == UInt8(0):
            break
        one.append(field.data[b])
    return String(from_utf8=Span(one))
