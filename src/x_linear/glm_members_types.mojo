# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The request of XL_OP_FIT_MEMBERS (lane w1431): the Newton fits of several generalized linear regressors
(PoissonRegressor, GammaRegressor, TweedieRegressor with solver='newton-cholesky'; core/abi/abi_members.mojo), fold group
by fold group. x_linear/glm_members.mojo answers it on a device; the host column's entry refuses the operation (its
members are fitted across the host's cores).

A FOLD GROUP is the members that read the same rows of X and the same block [targets | sample weights]: one upload (or
the slots where they lie), one finite test and one reading of the targets' range serve them all. A member's power, link,
alpha, tolerance, max_iter and fit_intercept are its own. Its members are `first .. first + count` of the member lists.
Flat lists of plain words, written by the member (x_linear/xlinear_member.mojo `_fit_members`) and read through one
address; the member keeps every addressed buffer until the request returns. State: none."""

#: `GlmMembers.status` words
comptime GLM_MEMBER_ALONE = 0
comptime GLM_MEMBER_FITTED = 1


struct GlmMembers(Movable):
    # per fold group: X (rows x cols float32: a host address, or THE FOLD X WORD, below 0); the block the lone fit's
    # entry reads as y (rows float32 targets, then, weighted, the rows' weights: the same two forms); the shape; whether
    # the block ends in weights (1); its members' range
    var fold_x: List[Int]
    var fold_y: List[Int]
    var fold_rows: List[Int]
    var fold_cols: List[Int]
    var fold_weighted: List[Int]
    var fold_first: List[Int]
    var fold_count: List[Int]
    # per member: the lone request's words (max_iter, fit_intercept, the link's code; power, alpha, tol, each rounded to
    # float32 by the entry as the lone request's are) and the host address of its result words (cols + 3 float32 words,
    # zeros from the caller: coefficients | intercept | iterations | converged, as the lone entry writes them)
    var max_iter: List[Int]
    var center: List[Int]
    var link: List[Int]
    var power: List[Float64]
    var alpha: List[Float64]
    var tol: List[Float64]
    var values: List[Int]
    # per member, written by the entry: GLM_MEMBER_FITTED (its result words are written), or GLM_MEMBER_ALONE (its fold's
    # rows are not finite or its targets are outside its loss's range: its lone fit raises in its own words; nothing of
    # its result is read)
    var status: List[Int]
    # written by the entry: the waits of the whole request and the most members in one queue
    var waits: Int
    var queued: Int

    def __init__(out self):
        self.fold_x = List[Int]()
        self.fold_y = List[Int]()
        self.fold_rows = List[Int]()
        self.fold_cols = List[Int]()
        self.fold_weighted = List[Int]()
        self.fold_first = List[Int]()
        self.fold_count = List[Int]()
        self.max_iter = List[Int]()
        self.center = List[Int]()
        self.link = List[Int]()
        self.power = List[Float64]()
        self.alpha = List[Float64]()
        self.tol = List[Float64]()
        self.values = List[Int]()
        self.status = List[Int]()
        self.waits = 0
        self.queued = 0

    def fold(mut self, x: Int, y: Int, rows: Int, cols: Int, weighted: Bool):
        """A new fold group, whose members are the ones added until the next."""
        self.fold_x.append(x)
        self.fold_y.append(y)
        self.fold_rows.append(rows)
        self.fold_cols.append(cols)
        self.fold_weighted.append(1 if weighted else 0)
        self.fold_first.append(len(self.values))
        self.fold_count.append(0)

    def member(mut self, max_iter: Int, center: Int, link: Int, power: Float64, alpha: Float64, tol: Float64, values: Int):
        """A member of the group added last."""
        self.max_iter.append(max_iter)
        self.center.append(center)
        self.link.append(link)
        self.power.append(power)
        self.alpha.append(alpha)
        self.tol.append(tol)
        self.values.append(values)
        self.status.append(GLM_MEMBER_ALONE)
        var last = len(self.fold_count) - 1
        self.fold_count[last] = self.fold_count[last] + 1


def glm_members_at(address: Int) -> MutPointer[GlmMembers, MutUntrackedOrigin]:
    """The caller's `GlmMembers` that an XL_OP_FIT_MEMBERS request names; the caller keeps it."""
    return MutPointer[GlmMembers, MutUntrackedOrigin](unsafe_from_address=address)
