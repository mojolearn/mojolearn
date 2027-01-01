# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ComBat OVER A TABLE THAT LIES IN A SLOT OF THE DEVICE (lane w1178; core/member_device_io.mojo): the fit and the
transform of combat/combat.mojo for a table a session keeps on the device. The batch column and the categorical ones are
coded where they lie (survival/cox_tv_there.mojo `coded_column`: the distinct labels come home, which the fit publishes
and a transform looks up among the fitted ones), the batches' sizes are counted there, and combat/combat_device.mojo makes
Y, the design, the codes and the rows' grouping from the table (`CombatTable`). No row of the table comes home, and a
transform's answer is left in the caller's slot.

A transform's table with a site or a level the fit did not see comes home for the refusal alone, which the host's own
design of it says. No state."""
from core.device_route import DeviceRoute
from core.fold_x_word import fold_x_word
from core.abi.abi_core import MemberMatrix
from core.io.io_words import member_handoff_class_counts
from core.io.io_core import member_handoff_finite, member_handoff_home
from core.member_predict_dst import MemberLeft, member_left_keep
from combat.combat import (
    CombatLayout, CombatModel, combat_design, combat_find, combat_fit_design, combat_layout, combat_reference,
    combat_same_features, combat_transform_design, COMBAT_NONFINITE_TEXT, COMBAT_SUBJECTS_TEXT, COMBAT_S_DESIGN,
    COMBAT_S_FEATURES, COMBAT_S_REF,
)
from combat.combat_work import CombatDesign, CombatSpec
from survival.common import F64P
from survival.cox_tv_there import coded_column


struct _Labels(Movable):
    """The labels of a table's batch column and of each categorical one, as combat/combat.mojo `combat_labels` answers
    them, with the address words of the columns' codes, whose slots this value owns."""
    var batches: List[Float64]
    var levels: List[Float64]
    var counts: List[Float64]
    var codes: List[Int]
    var held: List[MemberLeft]

    def __init__(out self, route: DeviceRoute, table: MemberMatrix, layout: CombatLayout) raises:
        var held = List[MemberLeft]()
        var codes = List[Int]()
        var batches = List[Float64]()
        var levels = List[Float64]()
        var counts = List[Float64]()
        codes.append(member_left_keep(held, coded_column(route, table, layout.batch_col, batches)))
        for t in range(len(layout.categorical)):  # small-loop(the categorical columns)
            var own = List[Float64]()
            codes.append(member_left_keep(held, coded_column(route, table, layout.categorical[t], own)))
            for v in range(len(own)):  # small-loop(the column's levels)
                levels.append(own[v])
            counts.append(Float64(len(own)))
        self.batches = batches^
        self.levels = levels^
        self.counts = counts^
        self.codes = codes^
        self.held = held^


def _places(own: List[Float64], first: Int, count: Int, known: List[Float64], at: Int, known_count: Int) -> List[Int32]:
    """Which of the `known_count` ascending labels from place `at` of `known` each of the `count` labels from place `first`
    of `own` is; -1: none."""
    var out = List[Int32](capacity=count)
    var kp = F64P(unsafe_from_address=Int(known.unsafe_ptr()))
    for v in range(count):  # small-loop(the column's distinct labels)
        out.append(Int32(combat_find(kp, known_count, at, own[first + v])))
    _ = len(known)  # read through its address above
    return out^


def _design_there(route: DeviceRoute, table: MemberMatrix, layout: CombatLayout, own: _Labels, batches: List[Float64],
                  levels: List[Float64], level_counts: List[Float64], ref_i: Int) raises -> CombatDesign:
    """combat/combat.mojo `combat_design` of a table in a slot against known batches and levels: what the device makes the
    design's words from. Its rows' grouping is the fit's (`combat_fit_there`)."""
    var des = CombatDesign()
    des.n = table.rows
    des.d = len(layout.features)
    des.b = len(batches)
    des.there.word = fold_x_word(table.data)
    des.there.c = table.cols
    for f in range(des.d):  # small-loop(the feature columns)
        des.there.features.append(Int32(layout.features[f]))
    des.there.codes = own.codes.copy()
    des.there.places.append(_places(own.batches, 0, len(own.batches), batches, 0, des.b))
    var first = 0
    var at = 0
    var col = des.b
    for t in range(len(layout.categorical)):  # small-loop(categorical columns: each adds its levels but the first)
        var known = Int(level_counts[t])
        des.there.places.append(_places(own.levels, first, Int(own.counts[t]), levels, at, known))
        des.there.level_at.append(col)
        first += Int(own.counts[t])
        at += known
        col += known - 1
    for t in range(len(layout.continuous)):  # small-loop(the continuous columns)
        des.there.continuous.append(Int32(layout.continuous[t]))
    des.there.continuous_at = col
    des.q = col + len(layout.continuous)
    for t in range(len(des.there.places)):  # small-loop(the batch column and the categorical ones)
        for v in range(len(des.there.places[t])):  # small-loop(a column's distinct labels)
            if des.there.places[t][v] < 0:
                var home = member_handoff_home(route, table)
                _ = combat_design(Int(home.unsafe_ptr()), table.rows, layout, batches, levels, level_counts, ref_i >= 0,
                                  ref_i)  # (raises: a site or a level the fit did not see)
                _ = len(home)  # read through its address above
                raise Error("RuntimeError: mojolearn core: the device refused a ComBat table the host takes")
    return des^


def combat_fit_there(route: DeviceRoute, table: MemberMatrix, spec: CombatSpec) raises -> CombatModel:
    """`combat_fit` of the hand-off view `table`, on its device."""
    if table.rows < 2:
        raise Error(COMBAT_SUBJECTS_TEXT)
    if not member_handoff_finite(route, table):
        raise Error(COMBAT_NONFINITE_TEXT)
    var layout = combat_layout(spec, table.cols)
    var own = _Labels(route, table, layout)
    var ref_i = combat_reference(spec, layout, own.batches)
    var des = _design_there(route, table, layout, own, own.batches, own.levels, own.counts, ref_i)
    # the batches' bounds in the rows grouped by batch: their sizes, counted on the device
    var sizes = List[Int64]()
    if not member_handoff_class_counts(route, own.held[0].slot.view(), des.b, sizes):
        raise Error("RuntimeError: mojolearn core: ComBat: a batch code lies outside the table's batches")
    var start = 0
    for j in range(des.b):  # small-loop(batches)
        des.bounds.append(Int32(start))
        start += Int(sizes[j])
    des.bounds.append(Int32(start))
    var model = combat_fit_design(des, spec, layout, own.batches, own.levels, own.counts, ref_i, False)
    _ = len(own.held)  # the codes' slots are read by the fit above
    return model^


def combat_transform_there(route: DeviceRoute, blocks: List[List[Float64]], spec: CombatSpec, table: MemberMatrix,
                           dst: Int) raises:
    """`combat_transform_blocks` of the hand-off view `table`, on its device, into `dst`: a slot's word, or a host
    address."""
    ref scalars = blocks[0]
    if not member_handoff_finite(route, table):
        raise Error(COMBAT_NONFINITE_TEXT)
    var layout = combat_layout(spec, table.cols)
    combat_same_features(layout, Int(scalars[COMBAT_S_FEATURES]))
    var ref_i = Int(scalars[COMBAT_S_REF])
    var own = _Labels(route, table, layout)
    var des = _design_there(route, table, layout, own, blocks[1], blocks[14], blocks[15], ref_i)
    combat_transform_design(des, Int(scalars[COMBAT_S_DESIGN]), ref_i, blocks[4], blocks[3], blocks[2], blocks[5],
                            blocks[6], dst, False)
    _ = len(own.held)  # the codes' slots are read by the transform above
