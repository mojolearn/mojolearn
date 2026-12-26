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

A FUNCTION THAT NEVER HAS A KERNEL (lane w923): one that reads or writes files and texts, answers a setting or a count of this
process, or works out a few numbers. A GPU library lacks nothing of it and nobody asks a GPU for it, so it raises no notice;
but the record of a session (autograd/function_node.mojo `fn_ran_gpu`), which says "gpu" unless something here says
otherwise, asks `always_on_host` for it. The fact is the function's, not a call's: it is read once per node per session, and
no call of the function writes or pays anything for it. A function that launches nothing for SOME arguments says so in that
call's RESULT instead, and one with a data-sized pass on the CPU says so in a notice: neither is listed.

WHICH SOLVER RAN. A result names its solver where its reference does (SciPy's `message` of linprog, `method` of
RootResults); `solver_ran_text` is the sentence for a call whose word left the choice to the library ('auto',
'highs', None), so every family says it the same way.

Cost: nothing on the CPU library (the callers' `comptime if`). On a GPU library one short text per call or fit that
reports; nothing per row. No state: a second binary compiling this file holds nothing.
"""
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST

#: True in a GPU library (every call that reaches an entry there is a request for the GPU: module note).
comptime HOST_RAN_REPORTS = not MEMBER_ROUTE_COLUMN_HOST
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


#: the functions that never have a kernel (module note), each name between spaces: the public path, as a session names the
#: function. Each body was read (lane w923).
comptime ALWAYS_ON_HOST: StaticString = (
    # files and texts
    " adapters.h5ad.read_h5ad adapters.h5ad.write_h5ad adapters.medimage.read_image adapters.medimage.read_mask"
    " adapters.medimage.write_dicom adapters.medimage.write_mask adapters.medimage.write_nifti"
    " adapters.single_cell.category_codes adapters.single_cell.intersect_names adapters.single_cell.long_frame"
    " adapters.single_cell.name_positions adapters.single_cell.single_cell_plan chem.read_smiles compose.column_selection"
    " datasets.dump_svmlight_file datasets.load_svmlight_file datasets.load_svmlight_files exporters.onnx.write"
    " importers.onnx.read importers.supported_ops feature_extraction.text.strip_accents_ascii"
    " feature_extraction.text.strip_accents_unicode feature_extraction.text.strip_tags lm_corpus.require_vocabulary"
    " lm_corpus.tokenizer_for models.catalog models.plan_for models.tokenizer.pattern_name ops.BatchSource.seal"
    " pharmacometrics.read_nmtran recipe utils.murmurhash3_32"
    # this process, and the language packages' own host arrays
    " array_astype array_reduce check_verdict cite device_plan_log diagnostics.activity_begin diagnostics.activity_end"
    " diagnostics.mode_policy_mask digest get_config gpu_arch gpu_arch_how numeric_mode numeric_profile"
    " numeric_profile_measured numeric_profiles resident_close resident_open resident_stats runtime_report set_config"
    " set_numeric_mode set_numeric_profile vendor"
    # the verify commands that read or write documents and run no test
    " conformance_diff conformance_validate verification.check_fixture verification.commitment verification.compare verification.env"
    " verification.install_reference verification.report"
    # one hash chain; a few numbers; indices
    " cross_vendor.state_hash ensemble.catboost_auto_learning_rate LanguageModelTrainer.parameter_registry"
    " nn.init.calculate_gain training.accumulation_is_aligned utils.gen_batches utils.gen_even_slices "
)


def always_on_host(name: String) -> Bool:
    """Whether the public function `name` runs on the CPU in every library (module note). Once per node per session."""
    return (" " + name + " ") in String(ALWAYS_ON_HOST)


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
    return String("estimator")


def host_ran_part_name(part: Int) -> String:
    """What part `part` (HOST_RAN_PART_*) is, for `host_ran_text`."""
    if part == HOST_RAN_PART_CF_TREE:
        return String("the insertion of the rows into the CF tree")
    if part == HOST_RAN_PART_DUMMY:
        return String("the statistics of y and the answers")
    return "part " + String(part)


def host_ran_part_why(part: Int) -> String:
    """Why part `part` (HOST_RAN_PART_*) ran on the CPU, for `host_ran_text`."""
    if part == HOST_RAN_PART_CF_TREE:
        return String("each row is inserted into the tree the rows before it made, so the insertion is sequential")
    if part == HOST_RAN_PART_DUMMY:
        return String("y and the answer are host arrays and the fit is one pass over y")
    return String("it has no device form yet")


def solver_ran_text(name: String, param: String, asked: String, ran: String) -> String:
    """The one sentence of a call whose solver word left the choice to the library: which solver ran. `param` is the
    parameter's name ("method"), `asked` the word given ("highs"), `ran` the solver that ran ("dual simplex")."""
    return "mojolearn " + name + ": " + param + "='" + asked + "' " + SOLVER_RAN_MARK + " " + ran
