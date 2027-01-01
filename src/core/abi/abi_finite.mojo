# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""What a caller already knows of the numbers it hands over: tested, finite, or holding a value that is not
(MEMBER_X_UNTESTED, which every admission sets, is in core/abi/abi_core.mojo)."""

#: `call.flags` of MEMBER_OP_FIT / PREDICT / PREDICT_PROBA (lane w1101): the caller TESTED the whole X these rows are taken
#: from and found a value that is not finite (a meta-estimator's proof, an explainer's admission). Read by the trees and
#: forests alone: a fit keeps its nodes' missing sides though its own rows hold no NaN, and a prediction looks its rows
#: over for one. 0 (every call over an X without such a value, and every caller that tested nothing).
#: On a call that is no FIT it says as much of an X NOBODY has read: the C door sets it on every such call of a
#: meta-estimator (core/member_host_door.mojo), which hands it on with the rows it asks its estimators about; a
#: meta-estimator that asks several reads X once for them and adds MEMBER_X_FINITE where it is finite (ensemble/
#: ensemble_member.mojo `_x_told`): these rows are then known, and only a block made from them (a Pipeline's) is not.
comptime MEMBER_X_NONFINITE = 576460752303423488  # 2^59
#: `call.flags` of MEMBER_OP_FIT (appended, lane typed-core-L1 wave 4b; values
#: 64 and 128 are this lane's): the caller already admitted `weights` as the
#: estimator's public door does (finite, one per row, any class weight already
#: multiplied in); the member neither scans them nor applies a class-weight
#: tail again. 0 (the default, every existing caller): the member tests them.
comptime MEMBER_W_TESTED = 64
#: `call.flags` of MEMBER_OP_FIT / MEMBER_OP_PREDICT / MEMBER_OP_TRANSFORM
#: (lane typed-core-L2, wave 4b; PREDICT and y / weights wave 4c): the caller
#: already ran the estimator's own admission tests of X, and of y and the
#: sample weights where the same UNPACK admitted them (its public door's
#: finite tests where that door scans, a kernel's value rule such as chi2's
#: non-negative input, gamma='scale''s cell count). A member that tests its
#: inputs itself (MEMBER_CAN_TEST_ROWS) runs the view checks only and scans
#: nothing again. 0 (the default): the member tests as before.
comptime MEMBER_X_TESTED = 16384
#: `call.flags` of MEMBER_OP_FIT / MEMBER_OP_TRANSFORM (lane typed-core-L5,
#: wave 4c): the caller's admission already found X finite, so the member's
#: entry does not test it again (NMF: the public door's `not admitted.finite`
#: test word). 0 (the default, every existing caller): the member tests X as
#: it does today. (Beside MEMBER_X_NONFINITE, on any call but a FIT: its note.)
comptime MEMBER_X_FINITE = 512


@always_inline
def member_x_told(flags: Int) -> Int:
    """What a meta-estimator's call that is no FIT was told of its X (MEMBER_X_NONFINITE's note), as the bits its calls of
    the estimators it holds say it with over the same rows."""
    return flags & (MEMBER_X_NONFINITE | MEMBER_X_FINITE)


@always_inline
def member_x_told_made(flags: Int) -> Int:
    """`member_x_told` for a block made from those rows (a Pipeline's step's): that they are finite says nothing of it."""
    return flags & MEMBER_X_NONFINITE
#: `call.flags` of MEMBER_OP_TRANSFORM / MEMBER_OP_INVERSE_TRANSFORM (lane
#: typed-core-L5, wave 4d): the state's blocks are PUBLIC VIEWS a user may
#: have written in place since the last call, so the kind re-tests them
#: where its public door tested the public arrays on every call (PCA
#: whitening: components_ and mean_ finite, singular_values_ and
#: explained_variance_ finite and nonnegative). 0 (the default, every
#: existing caller): the state is trusted as fitted or imported.
comptime MEMBER_STATE_UNTESTED = 8388608
#: `call.flags` of MEMBER_OP_FIT of a kind that proves its caller's y (a
#: META kind's nested finite proof; lane typed-core-L7, wave 4i): the
#: caller has NOT tested a float `y` for non-finite values. Separate from
#: MEMBER_X_UNTESTED so that each of X and y is scanned at most once per
#: fit, exactly where the caller's old door scanned it (an X the caller
#: holds proved is not scanned again for a regressor's y). 0 (the
#: default): y is not scanned.
comptime MEMBER_Y_UNTESTED = 68719476736
