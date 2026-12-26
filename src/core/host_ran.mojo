# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHERE A CALL RAN AND WHICH SOLVER RAN, IN ONE FORM OF WORDS (lane w749, 2026-12-23; AGENTS.md part 2 "A name runs
what it names; a GPU request is never silently served on the CPU": "A result can say which solver ran and where, so a
verify test reads it"). Every family uses these words and no family writes its own.

WHAT A CALL ON A GPU LIBRARY IS. A GPU library serves `device=None` and `device='gpu'` itself and forwards
`device='cpu'` to the CPU library beside it (core/member_route_rule.mojo `member_route_device_refusal`), so every call
that reaches an entry compiled into a GPU library is a request for the GPU. `HOST_RAN_REPORTS` is True in such a
library and False in the CPU library: a compile-time word, so the CPU library compiles none of the reporting.

THE NOTICE. An entry or a member that computes a data-sized part on the CPU inside a GPU library says so with ONE
notice per call or fit, in the words of `host_ran_text`:

    mojolearn <name>: <part> ran on the CPU for this GPU request: <why>

  - a function's entry appends the text to the notices of the RESULT it mints (core/result_array.mojo
    `result_notices_append`, or core/fn_entry_kit.mojo `FnResult.notice`), category
    core/member_notice_text.mojo MEMBER_NOTICE_CATEGORY_USER, under `comptime if HOST_RAN_REPORTS:`;
  - a member adds the fit notice core/member_notice_code_host_ran.mojo MEMBER_NOTICE_HOST_RAN with its part's code
    (`HOST_RAN_PART_*` below), which core/member_notice_text.mojo renders in the same words.
A test reads it as any notice: a function case of the GPU column expects `{"name": "notices", "contains":
HOST_RAN_MARK}` (capi/tests/function_conformance_*.json, "column": "gpu"); the CPU column's case expects no notice.
The notices are not part of a digest (core/member_digest.mojo), so the report never makes a GPU digest differ from
the CPU one.

WHEN IT IS OWED. Only for data-sized work (a pass over rows, elements or matrix cells) that the GPU library runs on
the CPU. A solve that is a chain of scalar steps on a handful of values (a root of a function of one variable) is
CPU work by nature: its function's doc says so in one sentence and it raises no notice. A part that is reported
here is also a task in docs/plans/OPEN_WORK_0.9.2.md until it runs on the device; the notice goes when the part
does.
A FUNCTION OF A FEW NUMBERS (a filter design, a quadrature rule's table; lane w830) holds no array of data, so no array work
runs on the CPU for a GPU request: it answers under either device word, its doc says no array of data is involved, and it
raises no notice. A caller then needs no branch on the device.
THE WORD (lane w927). Such a function, and any call whose body ran on the CPU without a notice (a solve of one start, a
matrix the caller gave on the host), still says WHERE it ran, to the one reader that records it: its entry appends the
reserved RESULT field core/result_array.mojo RESULT_RAN_ON_CPU with `result_ran_on_cpu(fields, why)`, under `comptime if
HOST_RAN_REPORTS:`. A Session's record then says "cpu" with that reason (autograd/function_node.mojo `fn_ran_gpu`); a
single call's answer shows nothing of it. This is the ONE form: no entry keeps a field name or a writer of its own, and
no schema word says it a second time.
AN ENTRY THAT MINTS NO RESULT (lane w930, for lane w923a's need 4: a file's text read, a hash, a runtime answer written
into the core's own buffer) has no field list to append to: it adds FUNCTION_RAN_ON_CPU to the result word it answers (a
count or 0, never negative), under the same `comptime if`, with `function_ran_on_cpu(word)`. core/function_call.mojo
takes the mark off before it reads the word and appends the same reserved field to the RESULT it makes itself. One
compare a call on a GPU library; nothing on a CPU library.

WHICH SOLVER RAN. A result names its solver where its reference does (SciPy's `message` of linprog, `method` of
RootResults); `solver_ran_text` is the sentence for a call whose word left the choice to the library ('auto',
'highs', None), so every family says it the same way.

Cost: nothing on the CPU library (the callers' `comptime if`). On a GPU library one short text per call or fit that
reports; nothing per row. No state: a second binary compiling this file holds nothing.
"""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST

#: True in a GPU library (every call that reaches an entry there is a request for the GPU: module note).
comptime HOST_RAN_REPORTS = not MEMBER_ROUTE_COLUMN_HOST
#: The mark added to the result word of an entry that mints no RESULT and ran on the CPU of a GPU library (module note):
#: the least Int, so a marked word is below FUNCTION_RAN_BELOW and no other word an entry answers is: a RESULT handle is
#: 2^62 or more (core/result_store.mojo THE HANDLE; lane w930a: the mark was 2^62, that tag itself), a state's handle and
#: a count are positive, an entry's own codes are small negative numbers
comptime FUNCTION_RAN_ON_CPU = Int.MIN
#: every marked word is below this, and nothing else is: -2^62
comptime FUNCTION_RAN_BELOW = -4611686018427387904


@always_inline
def function_ran_on_cpu(word: Int) -> Int:
    """An entry's result word `word` (a count or 0) with the mark that its body ran on the CPU; `word` itself in a CPU
    library, and for a negative word (a code of the entry's own), which is left as it is. The count is one the entry has
    held against its answer's buffer (each of the five refuses a longer answer), so it is far below the 2^62 at which a
    marked word would be read as unmarked."""
    comptime if HOST_RAN_REPORTS:
        if word >= 0:
            return word + FUNCTION_RAN_ON_CPU
    return word


#: The words every such notice holds, for a test's `contains`.
comptime HOST_RAN_MARK = "ran on the CPU for this GPU request"
#: The words every solver sentence holds, for a test's `contains`.
comptime SOLVER_RAN_MARK = "ran the solver"

#: THE PARTS a member reports (MEMBER_NOTICE_HOST_RAN's operand a). A new part takes the next number and its words in
#: `host_ran_part_owner` / `host_ran_part_name` / `host_ran_part_why`; the numbers are never reused.
#: Birch: the insertion of the rows into the CF tree, in the rows' order (hierarchy/cf_tree.mojo).
comptime HOST_RAN_PART_CF_TREE = 1
#: (2 and 3, the KDTree / BallTree build and query, are gone and not reused: lane w748 put both on the device, and a
#: tree that ran on another column than the one asked for is refused, cluster/clext_trees.mojo `_served`.)
#: DummyClassifier / DummyRegressor: the statistics of y at fit and the constant or drawn answers.
comptime HOST_RAN_PART_DUMMY = 4
#: AgglomerativeClustering / FeatureAgglomeration with single linkage and no connectivity: the merges put in order and named
#: from the spanning tree the device made (hierarchy/estimator.mojo, x_cluster/single_order.mojo; lanes w924a, w928).
comptime HOST_RAN_PART_SINGLE_ORDER = 5


def host_ran_text(name: String, part: String, why: String) -> String:
    """The one sentence of a part computed on the CPU inside a GPU library (module note). `name` is the public name
    ("optimize.nnls", "Birch"), `part` what ran ("the active-set solve"), `why` one plain clause with no full stop."""
    return "mojolearn " + name + ": " + part + " " + HOST_RAN_MARK + ": " + why


def host_ran_part_owner(part: Int) -> String:
    """The public name whose part `part` (HOST_RAN_PART_*) is, for `host_ran_text` (a state's notice words hold no
    name)."""
    if part == HOST_RAN_PART_CF_TREE:
        return String("Birch")
    if part == HOST_RAN_PART_DUMMY:
        return String("DummyClassifier / DummyRegressor")
    if part == HOST_RAN_PART_SINGLE_ORDER:
        return String("AgglomerativeClustering / FeatureAgglomeration")
    return String("estimator")


def host_ran_part_name(part: Int) -> String:
    """What part `part` (HOST_RAN_PART_*) is, for `host_ran_text`."""
    if part == HOST_RAN_PART_CF_TREE:
        return String("the insertion of the rows into the CF tree")
    if part == HOST_RAN_PART_DUMMY:
        return String("the statistics of y and the answers")
    if part == HOST_RAN_PART_SINGLE_ORDER:
        return String("the order of the merges")
    return "part " + String(part)


def host_ran_part_why(part: Int) -> String:
    """Why part `part` (HOST_RAN_PART_*) ran on the CPU, for `host_ran_text`."""
    if part == HOST_RAN_PART_CF_TREE:
        return String("each row is inserted into the tree the rows before it made, so the insertion is sequential")
    if part == HOST_RAN_PART_DUMMY:
        return String("y and the answer are host arrays and the fit is one pass over y")
    if part == HOST_RAN_PART_SINGLE_ORDER:
        return String("single linkage names each merge by the ones before it")
    return String("it has no device form yet")


def solver_ran_text(name: String, param: String, asked: String, ran: String) -> String:
    """The one sentence of a call whose solver word left the choice to the library: which solver ran. `param` is the
    parameter's name ("method"), `asked` the word given ("highs"), `ran` the solver that ran ("dual simplex")."""
    return "mojolearn " + name + ": " + param + "='" + asked + "' " + SOLVER_RAN_MARK + " " + ran
