# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The request of RIDGE_FIT_MEMBERS (lane w1431): the fits of several Ridge members on the weighted / one-column /
several-target route (x_linear's Ridge entry, a member's `route.third`; core/abi/abi_members.mojo), fold group by fold
group. x_linear/ridge_members.mojo answers it on a device; the host column's entry refuses the operation (its members
are fitted across the host's cores).

A FOLD GROUP is the members that read the same rows of X, the same block [targets | sample weights] and the same
`fit_intercept`: one upload (or the slots where they lie), one finite test and one pass of statistics serve them all,
since none of those words depends on a member's alpha. Its members are `first .. first + count` of the member lists.
Flat lists of plain words, written by the member (glm/linear_member.mojo `_fit_members_chol`) and read through one
address; the member keeps every addressed buffer until the request returns. State: none."""

#: The operation of x_linear's Ridge entry (operation 0 is the lone fit, glm/linear_fit_types.mojo
#: `ridge_fit_check_spans`): a [the address of the caller's `RidgeMembers`]; no integers, no floats.
#: result 0: every member's status is written there; 1: not served (a fast build), nothing written.
comptime RIDGE_FIT_MEMBERS = 1

#: `RidgeMembers.status` words
comptime RIDGE_MEMBER_ALONE = 0
comptime RIDGE_MEMBER_FITTED = 1


struct RidgeMembers(Movable):
    # per fold group: X (rows x cols float32: a host address, or THE FOLD X WORD, below 0); the block the lone fit's
    # entry reads as y (rows x targets float32 row by row, then, weighted, the rows' weights: the same two forms); the
    # shape; whether the fit centers (1), whether the block ends in weights (1); its members' range
    var fold_x: List[Int]
    var fold_y: List[Int]
    var fold_rows: List[Int]
    var fold_cols: List[Int]
    var fold_targets: List[Int]
    var fold_center: List[Int]
    var fold_weighted: List[Int]
    var fold_first: List[Int]
    var fold_count: List[Int]
    # per member: its alpha; the host address of its result words (`ridge_fit_result_words(targets, cols)` float32
    # words, zeros from the caller: coefficients targets x cols | intercepts | alpha | score | one word | status, as the
    # lone entry writes them); positive=True's step cap (0: the unconstrained solve) and gradient tolerance
    var alpha: List[Float64]
    var values: List[Int]
    var cap: List[Int]
    var tol: List[Float64]
    # per member, written by the entry: RIDGE_MEMBER_FITTED (its result words are written, its status word 0), or
    # RIDGE_MEMBER_ALONE (its factor is not trusted in float32, its fold's rows are not finite, or a launch of its fold
    # did not land: its lone fit takes the second chance or raises in its own words; nothing of its result is read)
    var status: List[Int]
    # written by the entry: the waits of the whole request and the most members in one queue
    var waits: Int
    var queued: Int

    def __init__(out self):
        self.fold_x = List[Int]()
        self.fold_y = List[Int]()
        self.fold_rows = List[Int]()
        self.fold_cols = List[Int]()
        self.fold_targets = List[Int]()
        self.fold_center = List[Int]()
        self.fold_weighted = List[Int]()
        self.fold_first = List[Int]()
        self.fold_count = List[Int]()
        self.alpha = List[Float64]()
        self.values = List[Int]()
        self.cap = List[Int]()
        self.tol = List[Float64]()
        self.status = List[Int]()
        self.waits = 0
        self.queued = 0

    def fold(mut self, x: Int, y: Int, rows: Int, cols: Int, targets: Int, center: Bool, weighted: Bool):
        """A new fold group, whose members are the ones added until the next."""
        self.fold_x.append(x)
        self.fold_y.append(y)
        self.fold_rows.append(rows)
        self.fold_cols.append(cols)
        self.fold_targets.append(targets)
        self.fold_center.append(1 if center else 0)
        self.fold_weighted.append(1 if weighted else 0)
        self.fold_first.append(len(self.alpha))
        self.fold_count.append(0)

    def member(mut self, alpha: Float64, values: Int, cap: Int, tol: Float64):
        """A member of the group added last."""
        self.alpha.append(alpha)
        self.values.append(values)
        self.cap.append(cap)
        self.tol.append(tol)
        self.status.append(RIDGE_MEMBER_ALONE)
        var last = len(self.fold_count) - 1
        self.fold_count[last] = self.fold_count[last] + 1


def ridge_members_at(address: Int) -> MutPointer[RidgeMembers, MutUntrackedOrigin]:
    """The caller's `RidgeMembers` that a RIDGE_FIT_MEMBERS request names; the caller keeps it."""
    return MutPointer[RidgeMembers, MutUntrackedOrigin](unsafe_from_address=address)
