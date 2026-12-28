# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A COVARIANCE ESTIMATOR FITTED INSIDE ANOTHER MEMBER'S FIT (lane w993): the caller's side.
LinearDiscriminantAnalysis and QuadraticDiscriminantAnalysis with a covariance_estimator fit it on each class's rows
('eigen' of the first: on every row too) and read its covariance_ (naive_bayes/discriminant_member.mojo). The estimator is
held as Birch holds a clusterer (core/nested_clusterer.mojo): its family, its kind and the words its own construction
handed NEW, copied when the holder is made, so the caller's handle may be freed, and a holder saved, loaded, cloned or
fitted inside a search needs no handle. Xdawn(estimator='mcd') and signal.covariances(estimator='mcd') fit MinCovDet with
its default words (signal/csp.mojo `_estimate`), a unit of samples a group.

THE LATE ENTRY, as there: the fits need the route of the estimator's family, and the resolver imports every family's
member, the holder's among them, so the holder calls core/nested_covariance_entry.mojo `nested_covariance_v1` through the
late-bound slot (core/member_late_entry.mojo), where core/member_host_params.mojo `_named_state` publishes it when a member
of the holder's family is made by name, and capi/mojolearn_core_capi.mojo `verify_publish_c_entries` at the library's
handshake or its first function lookup, for a function that asks (signal.covariances has no member to make).

ONE OWNED REQUEST. What goes in and what comes back is one struct the holder owns, `NestedCovarianceFit`: the entry of the
slot takes the address of that struct alone, and reads and writes its lists as lists. (An entry of the slot has the C
calling convention, which carries addresses and no Mojo reference.)

A leaf: no member, no route. One late-entry read (a lock and a scan of a few entries) per fit, never per row or class."""
from core.entry_table import EntryRef, entry_ref_call
from core.member_abi import MemberMatrix, MEMBER_SCOPE_NONE
from core.member_late_entry import member_late_entry

#: the late-bound slot's key (core/nested_clusterer.mojo NESTED_CLUSTERER_LATE_KEY names the others)
comptime NESTED_COVARIANCE_LATE_KEY = -1008
#: the entry's one operation; its one address is the request's
comptime NESTED_COVARIANCE_FIT = 1
#: `call.flags` of the FIT of a MinCovDet made for a `raw` request (decomposition/xdecomp_member.mojo `_fit_mcd`, the one
#: reader): fast_mcd's raw estimate alone, without the correction and the reweighting nobody reads there (nor the refusal
#: that belongs to them). 2^53, that member's own bit of its SCORE_SAMPLES (XDECOMP_MCD_MAHALANOBIS): no FIT read it
comptime MCD_FIT_RAW = 9007199254740992


struct NestedCovarianceFit(Movable):
    """One request: the estimator (`family`, `kind`, its NEW `words`), the holder's whole float32 `x` with the resident
    scope and pin it was offered under, and the groups of rows: group g's row numbers in `x` are `rows[starts[g] ..
    starts[g + 1])`. Or, with `blocks` above 0 and no row numbers, `x` is that many groups of equal size one after the
    other; it may then stand on this library's device (`home` MEMBER_HOME_DEVICE, `data` its address, every word written:
    the samples of signal/csp.mojo). `raw`: MinCovDet's raw_covariance_ in place of covariance_ (MCD_FIT_RAW). The answer:
    the groups' d x d matrices one after the other in `covariances`, the fits' notice words in `notices`."""
    var family: Int
    var kind: Int
    var words: List[Float64]
    var x: MemberMatrix
    var scope: Int
    var pin: Int
    var rows: List[Int32]
    var starts: List[Int32]
    var blocks: Int
    var raw: Bool
    var covariances: List[Float32]
    var notices: List[Float64]

    def __init__(out self, family: Int, kind: Int, var words: List[Float64], x: MemberMatrix):
        self.family = family
        self.kind = kind
        self.words = words^
        self.x = x
        self.scope = MEMBER_SCOPE_NONE
        self.pin = 0
        self.rows = List[Int32]()
        self.starts = List[Int32]()
        self.blocks = 0
        self.raw = False
        self.covariances = List[Float32]()
        self.notices = List[Float64]()


def nested_covariances(mut ask: NestedCovarianceFit) raises:
    """`ask`'s estimator fitted on each of its groups, the answer into `ask`. The estimator's refusal is raised in its own
    words."""
    var groups = ask.blocks if ask.blocks > 0 else max(len(ask.starts) - 1, 0)
    ask.covariances = List[Float32](length=groups * ask.x.cols * ask.x.cols, fill=Float32(0))
    var entry = EntryRef(member_late_entry(NESTED_COVARIANCE_LATE_KEY, String("nested covariance estimator")), 0)
    var request: List[Int] = [Int(MutPointer(to=ask))]
    _ = entry_ref_call(entry, NESTED_COVARIANCE_FIT, request, List[Int](), List[Float64]())
