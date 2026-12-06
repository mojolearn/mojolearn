# SPDX-License-Identifier: Apache-2.0
"""HOSTFOREST.FROM_FILE IN CORE (audit of lane M-TREES, pass 3, 2026-12-06; C_LIBRARY_PASS3_SPEC.md 5.1 "FOREST /
GBDT import constructors"): the body of `HostForest.from_file` for the C library, over lane S1's model-file reader
(core/archive_member_common.mojo, core/archive_member_trees.mojo). Python-free.

THE PYTHON DOOR (bindings/host_archive_native_door.mojo `host_archive_forest` :2029, reached from the dispatcher
:2580 for a format of bindings/mojolearn/_forest_host.py `_FORMATS` and its `-parallel-groves-1` forms): the saving
estimator's registered kind first (`_ESTIMATORS`: RandomForestClassifier / Regressor -> 'rf', ExtraTreesClassifier /
Regressor -> 'et'; any other class a KeyError), the reader's forest plan (`native_archive_forest_plan`: the groves
file's identical mode, the meta words, the five model arrays, the classes), the file's device text read for its
refusal only (`native_archive_forest_device`), then the predict-only member state: bindings/
forest_member_common_boundary_door.mojo `forest_member_host_admit` :337 (family FOREST for 'rf', EXTRA_TREES for
'et'; NEW words `forest_member_saved_words(2.0 classifier / 3.0 regressor, et, groves)`, whose one body is
core/forest_member_run.mojo `fm_saved_words`), its five arrays imported (kinds 2 / 3, core/forest_member_run.mojo
module note).

THIS FILE: `host_forest_load(bytes, length)` -> `HostForestLoad`: the family, the NEW words and S1's `ArchiveLoad`
(the five FAMILY blocks, SCALARS, the class count and labels, the identical mode), the HostForest refusals first, in
the door's order and words. The blocks are S1's one mapping (core/archive_member_trees.mojo `archive_load_forest`,
called after this file's checks: the public plan it runs re-reads the members once per load, not per row).
THE WIRING (W1 / the wiring lane, in core/member_host_door.mojo and capi; audit RESULT "WIRING LINES"): the entry
makes the state on the family's route (`member_route_resolve(load.family, device)`; HostForest predicts on the CPU:
MOJOLEARN_DEVICE_CPU), MEMBER_OP_NEW with `load.words`, imports `load.load.blocks` in order (the last with
MEMBER_IMPORT_DONE and `load.load.classes`), restores the labels (`member_host_labels_restore`), as S1's
`archive_load_state` tail does for a state made by name. Once per load; nothing per row.
"""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_reader import NativeArchivePlan, native_archive_forest_plan, native_archive_forest_device
from core.archive_member_common import ArchiveLoad, archive_members_of, archive_saved_text, archive_c_refusal
from core.archive_member_trees import archive_load_forest
from core.member_families import MEMBER_FAMILY_FOREST, MEMBER_FAMILY_EXTRA_TREES
from core.forest_member_run import fm_saved_words

comptime _GROVES_SUFFIX: StaticString = "-parallel-groves-1"


struct HostForestLoad(Movable):
    """A loaded HostForest, ready to be made: its member family (FOREST 14 for a random-forest file, EXTRA_TREES 15
    for an extra-trees file), the saving estimator, its engine, the predict-only NEW words and S1's import plan."""
    var family: Int
    var estimator: String
    var classifier: Bool
    var groves: Bool
    var words: List[Float64]
    var load: ArchiveLoad
    #: the decoded members whose payloads `load.blocks` borrow (S1's ArchiveBlock): kept alive here until the caller
    #: has imported the blocks
    var members: List[NativeArchiveDecoded]

    def __init__(out self, family: Int, var estimator: String, classifier: Bool, groves: Bool,
                 var words: List[Float64], var load: ArchiveLoad, var members: List[NativeArchiveDecoded]):
        self.family = family
        self.estimator = estimator^
        self.classifier = classifier
        self.groves = groves
        self.words = words^
        self.load = load^
        self.members = members^


def host_forest_load(bytes: Int, length: Int) raises -> HostForestLoad:
    """`HostForest.from_file` over the model file `bytes[0 .. length)` (borrowed for the call): the door's checks in
    its order (module note), then the state's NEW words and S1's blocks. A file of another format is refused in the C
    library's words (the Python class method hands such a file to the generic loader: C callers use
    mojolearn_model_load for it)."""
    var members = archive_members_of(bytes, length)
    var tag = archive_saved_text(members, String("format"))
    var groves = tag.endswith(String(_GROVES_SUFFIX))
    var rf_file = tag == "mojolearn-randomforest-1" or (groves and tag.startswith("mojolearn-randomforest-1"))
    var et_file = tag == "mojolearn-extratrees-1" or (groves and tag.startswith("mojolearn-extratrees-1"))
    if not rf_file and not et_file:
        raise Error("ValueError: mojolearn core C API: HostForest.from_file reads a random forest or extra-trees "
            + "model file, got " + tag + " (load it with mojolearn_model_load)")
    # the saving estimator's registered kind, first (`_ESTIMATORS[estimator]`: a KeyError for another class)
    var estimator = archive_saved_text(members, String("estimator"))
    var et: Bool
    var classifier: Bool
    if estimator == "RandomForestClassifier" or estimator == "RandomForestRegressor":
        et = False
        classifier = estimator == "RandomForestClassifier"
    elif estimator == "ExtraTreesClassifier" or estimator == "ExtraTreesRegressor":
        et = True
        classifier = estimator == "ExtraTreesClassifier"
    else:
        raise Error("KeyError: '" + estimator + "'")
    # the reader's forest plan and the device text, in the door's order
    var plan = NativeArchivePlan()
    try:
        plan = native_archive_forest_plan(members, False, 0, groves, classifier)
        native_archive_forest_device(members, plan, False, 0)
    except error:
        raise Error(archive_c_refusal(String(error), members, List[List[String]]()))
    # the blocks, S1's one mapping (the model arrays, SCALARS, classes)
    var load = archive_load_forest(members, tag)
    var words = fm_saved_words(2.0 if classifier else 3.0, et, groves)
    # the decoded members move with the load: its blocks borrow their payloads until the caller imports them
    return HostForestLoad(MEMBER_FAMILY_EXTRA_TREES if et else MEMBER_FAMILY_FOREST, estimator^, classifier, groves,
                          words^, load^, members^)
