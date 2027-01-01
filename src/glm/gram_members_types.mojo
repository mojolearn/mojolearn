# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The request of LF_GRAM_MEMBERS (glm/linear_fit_types.mojo): the centered-Gram fits of several Ridge members, fold
group by fold group (core/abi/abi_members.mojo; glm/impl/gram_members.mojo answers it on a device).

A FOLD GROUP is the members that read the same rows with the same `fit_intercept`: one upload of those rows, one pass of
sums and means, one Gram and one cross product serve them all, since those words do not depend on a member's alpha. Its
members are `first .. first + count` of the member lists. Flat lists of plain words, written by the member
(glm/linear_member.mojo `_fit_members`) and read through one address; the member keeps every addressed buffer until the
request returns. State: none."""

#: `GramMembers.status` words
comptime GRAM_MEMBER_ALONE = 0
comptime GRAM_MEMBER_FITTED = 1


struct GramMembers(Movable):
    # per fold group: X (rows x cols float32: a host address, or THE FOLD X WORD, below 0), y (rows float32, the same two
    # forms), the shape, whether the fit centers (1) and its members' range
    var fold_x: List[Int]
    var fold_y: List[Int]
    var fold_rows: List[Int]
    var fold_cols: List[Int]
    var fold_center: List[Int]
    var fold_first: List[Int]
    var fold_count: List[Int]
    # per member: its alpha, and the host addresses of its coefficients (cols float32 words), its column means (cols
    # float32 words, written only of a group that centers) and its y mean (one float64 word, likewise)
    var alpha: List[Float64]
    var coef: List[Int]
    var mean: List[Int]
    var ymean: List[Int]
    # per member, written by the entry: GRAM_MEMBER_FITTED (its words are written), or GRAM_MEMBER_ALONE (its factor is not
    # trusted: nothing of its coefficients is written, and its lone fit takes its second chances)
    var status: List[Int]
    # written by the entry: the waits of the whole request and the most members in one queue
    var waits: Int
    var queued: Int

    def __init__(out self):
        self.fold_x = List[Int]()
        self.fold_y = List[Int]()
        self.fold_rows = List[Int]()
        self.fold_cols = List[Int]()
        self.fold_center = List[Int]()
        self.fold_first = List[Int]()
        self.fold_count = List[Int]()
        self.alpha = List[Float64]()
        self.coef = List[Int]()
        self.mean = List[Int]()
        self.ymean = List[Int]()
        self.status = List[Int]()
        self.waits = 0
        self.queued = 0

    def fold(mut self, x: Int, y: Int, rows: Int, cols: Int, center: Bool):
        """A new fold group, whose members are the ones added until the next."""
        self.fold_x.append(x)
        self.fold_y.append(y)
        self.fold_rows.append(rows)
        self.fold_cols.append(cols)
        self.fold_center.append(1 if center else 0)
        self.fold_first.append(len(self.alpha))
        self.fold_count.append(0)

    def member(mut self, alpha: Float64, coef: Int, mean: Int, ymean: Int):
        """A member of the group added last."""
        self.alpha.append(alpha)
        self.coef.append(coef)
        self.mean.append(mean)
        self.ymean.append(ymean)
        self.status.append(GRAM_MEMBER_ALONE)
        var last = len(self.fold_count) - 1
        self.fold_count[last] = self.fold_count[last] + 1


def gram_members_at(address: Int) -> MutPointer[GramMembers, MutUntrackedOrigin]:
    """The caller's `GramMembers` that an LF_GRAM_MEMBERS request names; the caller keeps it."""
    return MutPointer[GramMembers, MutUntrackedOrigin](unsafe_from_address=address)
