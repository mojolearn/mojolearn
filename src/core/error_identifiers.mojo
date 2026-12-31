# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A REFUSAL IS, FOR A PROGRAM (lane w1212, 2026-12-31): the stable identifier of every error that leaves the core and
its fields, beside the human text, which stays as it is.

    error      the identifier (ERROR_ROWS: INVALID_ARGUMENT, NO_DEVICE_FORM, ...)
    operation  what was called: a function's path (linalg.solve), a class (Ridge), a method (Ridge.fit); "" unknown
    argument   the argument the refusal names, "" where it names none
    reason     the human words without their class word
    supported  what is taken instead: an argument's allowed values, the arguments that have a derivative rule, the device
               that runs the operation; "" where the refusal states none
    see        the command that says more; "" none

ONE MECHANISM, WHERE A REFUSAL IS READ. Every refusal is one text, "<Class>: <message>" (core/last_error.mojo), and every
language reads it as the RESULT of mojolearn_core_last_error_result, whose fields core/refusal_result.mojo mints. The
identity is worked out there, from what the site already says: a field line the site or its helper wrote ("@error: ...",
core/refusal_fields.mojo) stands as given; else the words a shared helper always writes (`error_marks`); else the class
word (`ERROR_KINDS`); an unknown class word is INTERNAL. No refusal site changes, and a call that succeeds runs nothing here.

THE TABLES are read by tools/ops/gen_member_schema.py (`error_identifier_rows`) into the manifest's "error_identifiers"
and the header's MOJOLEARN_ERROR_<NAME>. A new identifier is a row of `error_rows`; its number is never reused. The
generator refuses a mark whose words are no longer in the file the row names, so a helper cannot be reworded without the
row following it.

A leaf: imported by core/refusal_result.mojo alone, which the C library's front and the forms test's stand-in compile; no
unit's key reads it. No state. Unsafe memory operations: none."""


def error_rows() -> List[String]:
    """The identifiers: "<name>|<number>|<the fields it can carry besides error and reason>|<see>|<meaning>"."""
    var rows: List[String] = [
        "INVALID_ARGUMENT|1|operation argument supported see|mojolearn describe {operation}|An argument's value, type or shape is not one the operation takes.",
        "UNSUPPORTED_OPERATION|2|operation argument see|mojolearn describe {operation}|The operation does not exist here, or not for this request.",
        "NO_DEVICE_FORM|3|operation argument supported see|mojolearn installed|The operation or this installation does not run on the device asked for; supported names the device that runs it.",
        "UNSUPPORTED_GRADIENT|4|operation argument supported see|mojolearn describe {operation}|A backward needs a derivative the operation has no rule for; supported says which arguments have one.",
        "NOT_CONVERGED|5|operation see|mojolearn describe {operation}|An iteration ended without reaching its tolerance.",
        "OUT_OF_MEMORY|6|operation|-|The answer or its working memory does not fit in the memory there is.",
        "NOT_FITTED|7|operation see|mojolearn describe {operation}|The estimator has to be fitted before this call.",
        "NO_VERIFICATION_EVIDENCE|8|operation see|mojolearn verify|There is no recorded reference to verify this against.",
        "INTERNAL|9|operation see|mojolearn installed|The library met a condition it does not expect; please report it.",
        "IO_ERROR|10|operation|-|A file or a connection could not be opened, read or written.",
        "WRONG_STATE|11|operation see|mojolearn describe {operation}|The object is not in the state this call needs: closed, in use, or an earlier call is missing.",
        "VERIFICATION_FAILED|12|operation|-|A check ran and its results disagree.",
    ]
    return rows^


#: What a refusal's class word says of it: " <word>=<identifier> ...". A word that is not here is INTERNAL.
comptime ERROR_KINDS = (
    " ValueError=INVALID_ARGUMENT TypeError=INVALID_ARGUMENT KeyError=INVALID_ARGUMENT IndexError=INVALID_ARGUMENT"
    + " LookupError=INVALID_ARGUMENT OverflowError=INVALID_ARGUMENT ZeroDivisionError=INVALID_ARGUMENT"
    + " ArithmeticError=INVALID_ARGUMENT FloatingPointError=INVALID_ARGUMENT LinAlgError=INVALID_ARGUMENT"
    + " BufferError=INVALID_ARGUMENT SyntaxError=INVALID_ARGUMENT UnicodeError=INVALID_ARGUMENT"
    + " UnicodeDecodeError=INVALID_ARGUMENT UnicodeEncodeError=INVALID_ARGUMENT RecursionError=INVALID_ARGUMENT"
    + " NotImplementedError=UNSUPPORTED_OPERATION AttributeError=UNSUPPORTED_OPERATION"
    + " UnsupportedModel=UNSUPPORTED_OPERATION ImportError=UNSUPPORTED_OPERATION"
    + " ModuleNotFoundError=UNSUPPORTED_OPERATION NotFittedError=NOT_FITTED MemoryError=OUT_OF_MEMORY"
    + " FitError=NOT_CONVERGED CrossVendorMismatch=VERIFICATION_FAILED GradcheckError=VERIFICATION_FAILED"
    + " StopIteration=WRONG_STATE InterruptedError=IO_ERROR OSError=IO_ERROR IOError=IO_ERROR"
    + " FileNotFoundError=IO_ERROR FileExistsError=IO_ERROR PermissionError=IO_ERROR IsADirectoryError=IO_ERROR"
    + " NotADirectoryError=IO_ERROR EOFError=IO_ERROR TimeoutError=IO_ERROR ConnectionError=IO_ERROR"
    + " ConnectionAbortedError=IO_ERROR ConnectionRefusedError=IO_ERROR ConnectionResetError=IO_ERROR"
    + " BrokenPipeError=IO_ERROR "
)


def error_marks() -> List[String]:
    """The words a shared helper always writes: "<identifier>|<class word, or - for any>|<supported, or ->|<the file under
    src that writes them, or - for a driver's own words>|<the words>". The first row that is found decides."""
    var marks: List[String] = [
        "INTERNAL|-|-|autograd/function_rules_expr.mojo|internal error in ",
        "INTERNAL|-|-|cluster/clext_trees.mojo|internal error (please report it)",
        "INTERNAL|-|-|core/function_schema_rows_evidence.mojo|(an internal error: ",
        "UNSUPPORTED_GRADIENT|-|-|autograd/function_node.mojo|has no derivative rule ",
        "UNSUPPORTED_GRADIENT|-|-|autograd/function_node.mojo|cannot carry a gradient",
        "UNSUPPORTED_GRADIENT|-|-|autograd/constant_operand.mojo|no derivative with respect to ",
        "UNSUPPORTED_GRADIENT|-|-|autograd/nn_scatter.mojo|no gradient is defined through ",
        "UNSUPPORTED_GRADIENT|-|-|autograd/nn_block_kinds.mojo|has no backward",
        "UNSUPPORTED_GRADIENT|-|-|gaussian_process/gp_member.mojo|Gradient of log-marginal-likelihood not implemented",
        "NO_DEVICE_FORM|-|cpu|core/device_route.mojo|device='gpu' needs a GPU build of mojolearn",
        "NO_DEVICE_FORM|-|cpu|core/column_metal_rule.mojo|device='gpu' cannot run here",
        "NO_DEVICE_FORM|-|cpu|core/column_metal_rule.mojo|this fast Metal library cannot run here",
        "NO_DEVICE_FORM|-|cpu|core/member_route_rule.mojo|device='cpu' runs in the CPU column's library",
        "NO_DEVICE_FORM|-|gpu|core/function_route.mojo|a GPU column: load libmojolearn_core_",
        "NO_DEVICE_FORM|-|cpu|core/function_route.mojo|the CPU column: load libmojolearn_core ",
        "NO_DEVICE_FORM|-|cpu|ensemble/meta_union_run.mojo|has no device transform",
        "NO_VERIFICATION_EVIDENCE|-|-|core/member_digest.mojo|exists in identical mode only: fast mode promises no identical ",
        "NO_VERIFICATION_EVIDENCE|-|-|core/member_digest.mojo|has no digest_ through the C library",
        "NO_VERIFICATION_EVIDENCE|-|-|core/verify_documents.mojo|is a fast library, which makes no promise about bits",
        "NO_VERIFICATION_EVIDENCE|-|-|core/verify_data.mojo|this package's verify tables were not found",
        "NO_VERIFICATION_EVIDENCE|-|-|autograd/model_verify_entry.mojo|cannot read the expected report ",
        "OUT_OF_MEMORY|-|-|-|CUDA_ERROR_OUT_OF_MEMORY",
        "OUT_OF_MEMORY|-|-|-|cudaErrorMemoryAllocation",
        "OUT_OF_MEMORY|-|-|-|hipErrorOutOfMemory",
        "OUT_OF_MEMORY|-|-|-|hipErrorMemoryAllocation",
        "OUT_OF_MEMORY|-|-|-|HIP_ERROR_OUT_OF_MEMORY",
        "OUT_OF_MEMORY|-|-|-|out of memory",
        "OUT_OF_MEMORY|-|-|-|kIOGPUCommandBufferCallbackErrorOutOfMemory",
        "OUT_OF_MEMORY|-|-|-|MTLCommandBufferErrorOutOfMemory",
        "NOT_FITTED|-|-|core/member_refusals.mojo|is not fitted",
        "NOT_FITTED|-|-|neighbors/neighbors_kde_run.mojo|call fit() first",
        "NOT_CONVERGED|-|-|decomposition/tridiag_fn_run.mojo|did not converge",
        "NOT_CONVERGED|-|-|optimize/root_fn_entry.mojo|ailed to converge",
        "NOT_CONVERGED|-|-|x_decomp/pca_randomized.mojo|No convergence (",
        "NOT_CONVERGED|RuntimeError|-|optimize/root_fn_entry.mojo|no convergence within ",
        "NOT_CONVERGED|RuntimeError|-|decomposition/sparse_spectral_run.mojo|did not settle",
        "NOT_CONVERGED|RuntimeError|-|optimize/lsq_fn_entry.mojo|Optimal parameters not found",
        "NOT_CONVERGED|RuntimeError|-|optimize/lsq_fn_entry.mojo|Maximum number of iterations reached",
        "NOT_CONVERGED|RuntimeError|-|optimize/scalar_fn_entry.mojo|No valid bracket was found",
        "NOT_CONVERGED|RuntimeError|-|optimize/legacy_fn_entry.mojo|terminated without finding a valid bracket",
        "NOT_CONVERGED|RuntimeError|-|x_prep/stats_shares_entry.mojo|was not solved within its limit of ",
        "WRONG_STATE|RuntimeError|-|core/member_schema_types.mojo| has been closed",
        "WRONG_STATE|-|-|mamba/nn_block_member.mojo|the session is closed",
        "WRONG_STATE|-|-|sequence/nn_layer_member.mojo|call forward first",
        "WRONG_STATE|RuntimeError|-|sequence/nn_graph_layer_member.mojo|requires a prior forward",
        "WRONG_STATE|RuntimeError|-|training/optimizer_public.mojo|no gradient on the device ",
        "WRONG_STATE|RuntimeError|-|training/byte_lm_trainer_core.mojo|no step has completed since open",
        "INVALID_ARGUMENT|RuntimeError|-|decomposition/sparse_lu_plan.mojo|Factor is exactly singular",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_admit.mojo|boundary mode not supported",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_move_entry.mojo|spline order not supported",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_output.mojo|output shape not correct",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_output.mojo|data type not supported",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_admit.mojo|sequence argument must have length equal to input rank",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_admit.mojo|incorrect filter size",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_entry.mojo|rank not within filter footprint size",
        "INVALID_ARGUMENT|RuntimeError|-|image/ndi_objects_entry.mojo|marker should be of integer type",
        "INVALID_ARGUMENT|RuntimeError|-|training/nn_init_run.mojo|expects to return a [from, to) range",
        "UNSUPPORTED_OPERATION|RuntimeError|-|autograd/optim.mojo|does not support sparse gradients",
        "UNSUPPORTED_OPERATION|RuntimeError|-|autograd/optim.mojo|option is not compatible with sparse gradients",
    ]
    return marks^


struct ErrorIdentity(Movable):
    """One refusal's identity (module note); a field the refusal does not state is ""."""
    var error: String
    var operation: String
    var argument: String
    var reason: String
    var supported: String
    var see: String

    def __init__(out self):
        self.error = String("INTERNAL")
        self.operation = String("")
        self.argument = String("")
        self.reason = String("")
        self.supported = String("")
        self.see = String("")


def _word_byte(b: UInt8) -> Bool:
    """A byte of an identifier."""
    return (b >= 48 and b <= 57) or (b >= 65 and b <= 90) or (b >= 97 and b <= 122) or b == 95


def _between(text: String, head: String, tail: String) -> String:
    """What stands between `head` and the next `tail` in `text`, "" where either is absent."""
    var at = text.find(head)
    if at < 0:
        return String("")
    var start = at + head.byte_length()
    var end = text.find(tail, start)
    if end < 0:
        return String("")
    return String(text[byte=start:end])


def _until(text: String, start: Int, ends: List[String]) -> String:
    """`text` from byte `start` to the first of `ends` (to its end where none follows)."""
    var stop = text.byte_length()
    for i in range(len(ends)):  # small-loop(a few endings, on a refusal)
        var at = text.find(ends[i], start)
        if at >= 0 and at < stop:
            stop = at
    return String(text[byte=start:stop])


def _named_at(text: String, name: String) -> Int:
    """Where `text` speaks of the argument `name`: 'name' in quotes, or the bare word followed by what a refusal says of an
    argument; -1 where it does not."""
    if name.byte_length() == 0:
        return -1
    var best = text.find("'" + name + "'")
    var bytes = text.as_bytes()
    var says: List[String] = ["=", " must ", " should ", " takes ", " has ", " contains ", " is "]
    var at = text.find(name)
    while at >= 0 and (best < 0 or at < best):  # small-loop(the places of one word in one refusal)
        var end = at + name.byte_length()
        if at == 0 or not (_word_byte(bytes[at - 1]) or bytes[at - 1] == 46):
            for i in range(len(says)):  # small-loop(seven phrases)
                if text.find(says[i], end) == end:
                    return at
        at = text.find(name, end)
    return best


def _argument_of(reason: String, names: List[String]) -> String:
    """The argument a refusal names: the unexpected keyword of a call, else the first of the operation's own argument names
    it speaks of; with no names known, the quoted name of the form "The 'alpha' parameter of Ridge must be"."""
    var unexpected = _between(reason, String("unexpected keyword argument '"), String("'"))
    if unexpected.byte_length() > 0:
        return unexpected^
    var best = -1
    var which = -1
    for i in range(len(names)):  # small-loop(the operation's arguments, on a refusal)
        var at = _named_at(reason, names[i])
        if at >= 0 and (best < 0 or at < best):
            best = at
            which = i
    if which >= 0:
        return names[which].copy()
    if len(names) == 0 and reason.find("' parameter of ") > 0:
        return _between(reason, String("The '"), String("' parameter of "))
    return String("")


def _operation_of(reason: String) -> String:
    """The operation a refusal's own words begin with: "linalg.solve" of "mojolearn.linalg.solve: ...", "Ridge.fit" of
    "Ridge.fit() got ..."; "" where they begin with no such name."""
    var bytes = reason.as_bytes()
    var end = 0
    var dots = 0
    while end < len(bytes) and (_word_byte(bytes[end]) or bytes[end] == 46):  # small-loop(one leading name)
        dots += 1 if bytes[end] == 46 else 0
        end += 1
    if end == 0 or end + 1 >= len(bytes):
        return String("")
    if not ((bytes[end] == 58 and bytes[end + 1] == 32) or (bytes[end] == 40 and bytes[end + 1] == 41)):
        return String("")
    var name = String(reason[byte=0:end])
    if name.startswith("mojolearn."):
        return String(name[byte=10:end])
    if dots > 0 or (bytes[0] >= 65 and bytes[0] <= 90):
        return name^
    return String("")


def _allowed(reason: String, start: Int) -> String:
    """What an argument refusal says is taken: "a float in the range [0, inf)" of "... must be a float in the range [0,
    inf). Got -1 instead."; "" where it says none."""
    var at = -1
    var phrase = 0
    var says: List[String] = [" must be ", " should be ", " must hold ", " takes "]
    for i in range(len(says)):  # small-loop(four phrases)
        var found = reason.find(says[i], start)
        if found >= 0 and (at < 0 or found < at):
            at = found
            phrase = says[i].byte_length()
    if at < 0:
        return String("")
    var ends: List[String] = [", got", "; got", ". ", " Got ", " (got", "; ", ", not ", "\n"]
    var words = _until(reason, at + phrase, ends)
    if words.endswith("."):
        return String(words[byte=0:words.byte_length() - 1])
    return words^


def _derivable(reason: String) -> String:
    """What a gradient refusal says HAS a derivative rule: the argument names, "x, loc, scale", where the operation's words
    list them (autograd/function_rules_expr.mojo `rule_served_words`), else those words; "" where it has no rule."""
    var listed = String("gradients with respect to ")
    var ends: List[String] = [" only", ";", ". ", "\n"]
    var at = reason.find(listed)
    if at >= 0:
        return _until(reason, at + listed.byte_length(), ends).replace(" and ", ", ")
    var serves = String(". Its rule serves ")
    at = reason.find(serves)
    if at < 0:
        return String("")
    var whole: List[String] = ["\n"]
    return _until(reason, at + serves.byte_length(), whole)


def error_identity(message: String, kind: String, operation: String, names: List[String]) -> ErrorIdentity:
    """The identity of the refusal `message` (no field lines) of class word `kind`. `operation` and `names`: what was called
    and its arguments' names, where the caller knows them ("" and none otherwise: read from the words). Refusal path only."""
    var e = ErrorIdentity()
    var head = kind + ": "
    e.reason = String(message[byte=head.byte_length():]) if message.startswith(head) else message.copy()
    var found = False
    var marks = error_marks()
    for i in range(len(marks)):  # small-loop(the mark rows, once per refusal read)
        var row = marks[i].split("|")
        var only = String(row[1])
        if (only == "-" or only == kind) and e.reason.find(String(row[4])) >= 0:
            e.error = String(row[0])
            var instead = String(row[2])
            if instead != "-":
                e.supported = instead^
            found = True
            break
    if not found:
        var word = _between(String(ERROR_KINDS), " " + kind + "=", String(" "))
        if word.byte_length() > 0:
            e.error = word^
    e.operation = operation.copy() if operation.byte_length() > 0 else _operation_of(e.reason)
    if e.error == "UNSUPPORTED_GRADIENT":
        # (the operation without the derivative, not the backward that met it)
        var function = _between(e.reason, String("the function '"), String("'"))
        if function.byte_length() > 0:
            e.operation = function^
        else:
            var own = _operation_of(e.reason)
            if own.byte_length() > 0:
                e.operation = own^
        e.argument = _between(e.reason, String("no derivative with respect to "), String(" is implemented"))
        if e.argument.byte_length() == 0:
            e.argument = _between(e.reason, String("no gradient with respect to '"), String("'"))
        e.supported = _derivable(e.reason)
    elif e.error == "NO_DEVICE_FORM":
        e.argument = String("device")
    elif e.error == "INVALID_ARGUMENT" or e.error == "UNSUPPORTED_OPERATION":
        e.argument = _argument_of(e.reason, names)
        if e.error == "INVALID_ARGUMENT":
            var at = _named_at(e.reason, e.argument)
            e.supported = _allowed(e.reason, at if at >= 0 else 0)
    var rows = error_rows()
    for i in range(len(rows)):  # small-loop(the identifiers, once per refusal read)
        var row = rows[i].split("|")
        if String(row[0]) == e.error:
            var see = String(row[3])
            if see != "-" and (see.find("{operation}") < 0 or e.operation.byte_length() > 0):
                e.see = see.replace("{operation}", e.operation)
            break
    return e^
