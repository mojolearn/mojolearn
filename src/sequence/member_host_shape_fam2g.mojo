# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FITTED SHAPE OF THE NEURAL AND SEQUENCE FAMILIES (lane fam2-g, 2026-12-06; spec C30 "Shapes ... READER adds
the rows the lanes give", fam1-g N9): [features, outputs, classes, rows] of a FITTED Mlp, Sequence, Cnn, Forecast or
ForecastSeq state, read from the SCALARS block each member documents (one export, no copy). The orchestrator wires
it into core/member_host_surface.mojo `member_host_shape`, beside `decomp_families_host_shape`:

    if fam2g_host_shape_serves(family):
        return fam2g_host_shape(plan, state)

  MLP          SCALARS [n_iter, loss, best_loss, t, output activation, outputs, classes, features]
               (training/mlp_member.mojo): features [7], outputs [5] (n_outputs_, as the Python PACK reads it:
               bindings/member_mlp_boundary_door.mojo `outputs = Int(scalars[5])`), classes [6]
  SEQUENCE     SCALARS [n_iter, n_timesteps, features, outputs, classes] (sequence/sequence_member.mojo):
               features [2], outputs [3] (n_outputs_ as bindings/member_sequence_boundary_door.mojo PACK), classes [4]
  CNN          SCALARS [classes, features, blocks, arrays] (x_cnn/cnn_member.mojo): features [1], outputs 1 (one
               code per row), classes [0]
  FORECAST     SCALARS [kind, series, observations, n_exog, N] (tsa/forecast_member.mojo): features [3] (the
               regressors' width), outputs [1] (one forecast column per series), classes 0
  FORECAST_SEQ SCALARS [kind, series, observations, letter, series-major] (sequence/forecast_seq_member.mojo):
               features 0 (a forecaster reads no X), outputs [1], classes 0
`rows` (entry 3, n_samples_fit_) is -1: none of these states keeps its fit's sample count as a shape.

Light on purpose: it imports no kernel table (the members are called through the plan's entry), so a caller of
member_host_shape compiles nothing more. A metadata read per attribute query; serial by nature.
"""
from core.abi.abi_core import MemberPlan, MemberCall, MemberMatrix, MEMBER_OP_EXPORT, MEMBER_BLOCK_SCALARS, member_call
from core.member_families import (
    MEMBER_FAMILY_MLP, MEMBER_FAMILY_SEQUENCE, MEMBER_FAMILY_CNN, MEMBER_FAMILY_FORECAST, MEMBER_FAMILY_FORECAST_SEQ,
)

comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


# `fam2g_host_shape_serves`: core/member_admit_words.mojo (lane split-seams-b, moved unchanged: the shared host surface
# asks it without compiling this reader), imported back
from core.member_admit_words import fam2g_host_shape_serves


def fam2g_host_shape(plan: MemberPlan, state: Int) raises -> List[Int]:
    """[features, outputs, classes, rows] of a fitted state of the five families (module note). An unfitted state
    is refused by its SCALARS export, in the member's words."""
    var call = MemberCall(plan.route, state)
    call.block = MEMBER_BLOCK_SCALARS
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
    var view = call.dst
    var words = _F64P(unsafe_from_address=view.data)
    var count = view.rows * view.cols
    var shape = List[Int](length=4, fill=0)
    shape[3] = -1
    var family = plan.family
    if family == MEMBER_FAMILY_MLP and count >= 8:
        shape[0] = Int(words[unsafe_offset=7])
        shape[1] = Int(words[unsafe_offset=5])
        shape[2] = Int(words[unsafe_offset=6])
    elif family == MEMBER_FAMILY_SEQUENCE and count >= 5:
        shape[0] = Int(words[unsafe_offset=2])
        shape[1] = Int(words[unsafe_offset=3])
        shape[2] = Int(words[unsafe_offset=4])
    elif family == MEMBER_FAMILY_CNN and count >= 2:
        shape[0] = Int(words[unsafe_offset=1])
        shape[1] = 1
        shape[2] = Int(words[unsafe_offset=0])
    elif family == MEMBER_FAMILY_FORECAST and count >= 4:
        shape[0] = Int(words[unsafe_offset=3])
        shape[1] = Int(words[unsafe_offset=1])
    elif family == MEMBER_FAMILY_FORECAST_SEQ and count >= 2:
        shape[1] = Int(words[unsafe_offset=1])
    else:
        raise Error("RuntimeError: mojolearn core: the fitted scalars of this member family state hold "
            + String(count) + " words, fewer than its fitted shape reads")
    return shape^
