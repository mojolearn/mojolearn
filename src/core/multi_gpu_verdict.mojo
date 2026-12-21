# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CROSS-VENDOR TEST'S VERDICT (lane w604, 2026-12-21): the rules the compare role of core/multi_gpu_evidence.mojo
applies to the role documents it read, as plain functions over typed values, so a native check
(checks/native_tests/cross_vendor_compare_check.mojo) holds every refusal without a GPU, a socket or a verify lane.
Verify is started and judged through the exported C functions: the compare runs inside the library's internal C
function `mojolearn_verify_multi_gpu`, which calls these; nothing here reads a file, a clock or a device.

WHAT PASSES (`xv_verdict`), in the order the refusals are reported:
  1. the ANCHOR ran (the transformer case: reference 0, the one-device, one-process run on the first machine; a
     DistributedProgram case: the compare's own one-process run of the lane). An anchor not on this column (the
     transformer on a CPU library) is NOT_ON_COLUMN in a rehearsal and REFUSED otherwise;
  2. the setup holds (every worker owns a shard; the caller's words);
  3. no worker, reference or Coordinator refused;
  4. with cross=vendors: every worker ran on a GPU column, no two workers of one vendor, the Coordinator recorded the
     same distinct vendors, and every worker's vendor has its own machine's reference (`xv_cross_refusal`);
  5. THE ROLES OVERLAPPED IN TIME: every worker recorded its start and end (unix milliseconds), every two workers'
     spans overlap and each overlaps the Coordinator's span (`xv_overlap_refusal`): a run of one machine after the
     other is refused in words;
  6. the Coordinator drove every round of the case with every worker joined: its rows are the case's rounds, each
     row holds one state per worker, and it admitted `workers` workers (`xv_rounds_refusal`);
  7. every worker and every reference equals the anchor after every step (the per-step digests, when the anchor
     has them) and at the end (the final digest): DIFFER names the first role and step that does not.

PARALLEL PLAN: none needed; a verdict is a few string compares per role and step, once per case of one compare."""

comptime XV_MATCH = "MATCH"
comptime XV_DIFFER = "DIFFER"
comptime XV_REFUSED = "REFUSED"
#: a case whose anchor cannot run on this library's column (a rehearsal only: never a pass of the real run)
comptime XV_NOT_ON_COLUMN = "NOT_ON_COLUMN"

#: the compare's `cross=` word: none (os processes), `vendors` (the real run: two vendors' GPUs), `rehearsal` (one
#: machine, any column: equal vendors accepted, no repository record)
comptime XV_CROSS_NONE = 0
comptime XV_CROSS_VENDORS = 1
comptime XV_CROSS_REHEARSAL = 2


struct XvRole(Copyable, Movable):
    """One worker's or reference's document as the compare read it (or the compare's own one-process run): its label
    in the verdict's words, its final digest, its per-step digests (empty for a case that records none), its refusal
    and its not-on-column words ("" none), where it ran (device, the library's vendor and column, the GPU model and
    driver words the caller probed) and its span in unix milliseconds (0 not recorded)."""
    var label: String
    var digest: String
    var steps: List[String]
    var error: String
    var skipped: String
    var device: Int
    var vendor: String
    var column: String
    var gpu: String
    var driver: String
    var start_ms: Int
    var end_ms: Int

    def __init__(out self, var label: String, var digest: String, var error: String):
        self.label = label^
        self.digest = digest^
        self.steps = List[String]()
        self.error = error^
        self.skipped = String("")
        self.device = -1
        self.vendor = String("")
        self.column = String("")
        self.gpu = String("")
        self.driver = String("")
        self.start_ms = 0
        self.end_ms = 0


struct XvCoordinator(Copyable, Movable):
    """The Coordinator's document as the compare read it: its refusal and not-on-column words, its span (unix
    milliseconds), the rounds its sessions drove (rows, every session), how many sessions' rows did not hold one
    state per worker, and the workers' names and declared vendors it admitted (its last session's)."""
    var error: String
    var skipped: String
    var start_ms: Int
    var end_ms: Int
    var rounds: Int
    var uneven: Int
    var names: List[String]
    var vendors: List[String]

    def __init__(out self, var error: String):
        self.error = error^
        self.skipped = String("")
        self.start_ms = 0
        self.end_ms = 0
        self.rounds = 0
        self.uneven = 0
        self.names = List[String]()
        self.vendors = List[String]()


struct XvVerdict(Copyable, Movable):
    """A case's verdict word (XV_MATCH, XV_DIFFER, XV_REFUSED, XV_NOT_ON_COLUMN) and why ("" for a MATCH)."""
    var verdict: String
    var why: String

    def __init__(out self, var verdict: String, var why: String):
        self.verdict = verdict^
        self.why = why^


def xv_failing(verdict: String) -> Bool:
    """DIFFER and REFUSED fail a compare; MATCH and a rehearsal's NOT_ON_COLUMN do not."""
    return verdict == XV_DIFFER or verdict == XV_REFUSED


def xv_tampered(digest: String) -> String:
    """THE COMPARE'S TAMPER (its `tamper=yes` word, and the native check): `digest` with its last hex digit moved by
    one (9 to a, f to 0; any other byte to 0), so a compare that cannot see one changed digest says MATCH where
    DIFFER is expected. "" stays "" (a role that wrote no digest is refused, never matched)."""
    var n = digest.byte_length()
    if n == 0:
        return String("")
    var last = Int(digest.as_bytes()[n - 1])
    var moved = 48
    if last >= 48 and last < 57:
        moved = last + 1
    elif last == 57:
        moved = 97
    elif last >= 97 and last < 102:
        moved = last + 1
    return String(digest[byte=0:n - 1]) + chr(moved)


def _ms_words(role: XvRole) -> String:
    return String(role.start_ms) + " to " + String(role.end_ms) + " ms"


def xv_cross_refusal(workers: List[XvRole], references: List[XvRole], coordinator: XvCoordinator) -> String:
    """The cross-vendor rule (`cross=vendors`): every worker on a GPU column, no two of one vendor; the Coordinator's
    own record of the vendors the workers declared holds as many distinct vendors; every worker's vendor has a
    reference of that vendor on a GPU column (each machine's own one-process run). The words of the refusal, else ""
    (a worker that refused is reported as its own refusal before this rule)."""
    for t in range(len(workers)):  # small-loop(the workers: two)
        if workers[t].column != "gpu":
            return (String("cross=vendors: ") + workers[t].label + " ran on the " + workers[t].column + " column ("
                    + workers[t].vendor + "), not a GPU")
        for u in range(t):  # small-loop(the workers before it)
            if workers[u].vendor == workers[t].vendor:
                return (String("cross=vendors: ") + workers[u].label + " and " + workers[t].label + " both ran on "
                        + workers[t].vendor + ": the cross-vendor test needs GPUs of different vendors (NVIDIA and "
                        + "AMD), never two of one vendor")
    if len(coordinator.vendors) != len(workers):
        return (String("cross=vendors: the Coordinator recorded ") + String(len(coordinator.vendors))
                + " worker vendors for " + String(len(workers)) + " workers")
    for t in range(len(coordinator.vendors)):  # small-loop(the vendors the Coordinator recorded: two)
        for u in range(t):  # small-loop(the vendors before it)
            if coordinator.vendors[u] == coordinator.vendors[t]:
                return (String("cross=vendors: the Coordinator admitted two workers that declared ")
                        + coordinator.vendors[t] + ": the cross-vendor test needs GPUs of different vendors")
    for t in range(len(workers)):  # small-loop(the workers: two)
        var found = False
        for r in range(len(references)):  # small-loop(the references: one per machine)
            if references[r].vendor == workers[t].vendor and references[r].column == "gpu":
                found = True
        if not found:
            return (String("cross=vendors: no one-process reference ran on ") + workers[t].vendor + " (the machine of "
                    + workers[t].label + "): each machine runs its own reference")
    return String("")


def xv_overlap_refusal(workers: List[XvRole], coordinator: XvCoordinator) -> String:
    """THE TIME-OVERLAP RULE: every worker recorded a span (start and end in unix milliseconds, end not before start),
    so did the Coordinator; every two workers' spans overlap (each started before the other ended), and each worker's
    span overlaps the Coordinator's. The words of the refusal, else "". A run of one machine after the other fails
    here in words."""
    if coordinator.start_ms <= 0 or coordinator.end_ms < coordinator.start_ms:
        return String("the Coordinator recorded no start and end time: that the roles ran at the same time cannot be "
                      + "checked")
    for t in range(len(workers)):  # small-loop(the workers: two)
        if workers[t].start_ms <= 0 or workers[t].end_ms < workers[t].start_ms:
            return (workers[t].label + " recorded no start and end time: that the roles ran at the same time cannot "
                    + "be checked")
    for t in range(len(workers)):  # small-loop(the workers: two)
        for u in range(t):  # small-loop(the workers before it)
            if workers[t].start_ms >= workers[u].end_ms or workers[u].start_ms >= workers[t].end_ms:
                return (workers[u].label + " ran from " + _ms_words(workers[u]) + " and " + workers[t].label
                        + " from " + _ms_words(workers[t]) + " (unix time): they did not train at the same time; "
                        + "the cross-vendor test trains on both GPUs at once, never one after the other")
        if workers[t].start_ms >= coordinator.end_ms or coordinator.start_ms >= workers[t].end_ms:
            return (workers[t].label + " ran from " + _ms_words(workers[t]) + " and the Coordinator from "
                    + String(coordinator.start_ms) + " to " + String(coordinator.end_ms)
                    + " ms (unix time): the worker was not joined while the Coordinator ran")
    return String("")


def xv_rounds_refusal(coordinator: XvCoordinator, workers: Int, rounds: Int) -> String:
    """Every worker joined for every round: the Coordinator drove `rounds` rows over its sessions, every session's
    rows held one state per worker, and it admitted `workers` workers. The words of the refusal, else ""."""
    if coordinator.rounds != rounds:
        return (String("the Coordinator drove ") + String(coordinator.rounds) + " rounds of the case's "
                + String(rounds))
    if coordinator.uneven > 0:
        return (String("the Coordinator's rows of ") + String(coordinator.uneven)
                + " session(s) do not hold one state per worker in every round")
    if len(coordinator.names) != workers:
        return (String("the Coordinator admitted ") + String(len(coordinator.names)) + " workers of "
                + String(workers))
    return String("")


def _against(role: XvRole, anchor: XvRole) -> String:
    """`role` against the anchor: the DIFFER words of its first step whose digest differs, or of its final digest;
    "" when every digest equals the anchor's."""
    if len(role.steps) != len(anchor.steps):
        return (role.label + " (" + role.vendor + ") recorded " + String(len(role.steps)) + " step digests, "
                + anchor.label + " " + String(len(anchor.steps)))
    for s in range(len(anchor.steps)):  # small-loop(the case's training steps: a few)
        if role.steps[s] != anchor.steps[s]:
            return (role.label + " (" + role.vendor + ") after step " + String(s + 1) + " gave " + role.steps[s]
                    + ", " + anchor.label + " (" + anchor.vendor + ") gave " + anchor.steps[s])
    if role.digest != anchor.digest:
        return (role.label + " (" + role.vendor + ") ended at " + role.digest + ", " + anchor.label + " ("
                + anchor.vendor + ") at " + anchor.digest)
    return String("")


def xv_verdict(anchor: XvRole, setup_error: String, workers: List[XvRole], references: List[XvRole],
               coordinator: XvCoordinator, cross: Int, rounds: Int) -> XvVerdict:
    """THE VERDICT of one case (module note: the rules in their order of report)."""
    if anchor.skipped.byte_length() > 0:
        if cross == XV_CROSS_REHEARSAL:
            return XvVerdict(String(XV_NOT_ON_COLUMN), anchor.label + ": " + anchor.skipped)
        return XvVerdict(String(XV_REFUSED), anchor.label + ": " + anchor.skipped)
    if anchor.error.byte_length() > 0:
        return XvVerdict(String(XV_REFUSED), anchor.label + ": " + anchor.error)
    if anchor.digest.byte_length() == 0:
        return XvVerdict(String(XV_REFUSED), anchor.label + " wrote no digest")
    if setup_error.byte_length() > 0:
        return XvVerdict(String(XV_REFUSED), setup_error.copy())
    for t in range(len(workers)):  # small-loop(the workers: two)
        if workers[t].error.byte_length() > 0:
            return XvVerdict(String(XV_REFUSED), workers[t].label + ": " + workers[t].error)
        if workers[t].skipped.byte_length() > 0:
            return XvVerdict(String(XV_REFUSED), workers[t].label + ": " + workers[t].skipped)
    for r in range(len(references)):  # small-loop(the references: one per machine)
        if references[r].error.byte_length() > 0:
            return XvVerdict(String(XV_REFUSED), references[r].label + ": " + references[r].error)
        if references[r].skipped.byte_length() > 0:
            return XvVerdict(String(XV_REFUSED), references[r].label + ": " + references[r].skipped)
    if coordinator.error.byte_length() > 0:
        return XvVerdict(String(XV_REFUSED), String("Coordinator run: ") + coordinator.error)
    if coordinator.skipped.byte_length() > 0:
        return XvVerdict(String(XV_REFUSED), String("Coordinator: ") + coordinator.skipped)
    if cross == XV_CROSS_VENDORS:
        var vendors = xv_cross_refusal(workers, references, coordinator)
        if vendors.byte_length() > 0:
            return XvVerdict(String(XV_REFUSED), vendors^)
    var overlap = xv_overlap_refusal(workers, coordinator)
    if overlap.byte_length() > 0:
        return XvVerdict(String(XV_REFUSED), overlap^)
    var joined = xv_rounds_refusal(coordinator, len(workers), rounds)
    if joined.byte_length() > 0:
        return XvVerdict(String(XV_REFUSED), joined^)
    for t in range(len(workers)):  # small-loop(the workers: two)
        var differ = _against(workers[t], anchor)
        if differ.byte_length() > 0:
            return XvVerdict(String(XV_DIFFER), differ^)
    for r in range(len(references)):  # small-loop(the references: one per machine)
        var differ = _against(references[r], anchor)
        if differ.byte_length() > 0:
            return XvVerdict(String(XV_DIFFER), differ^)
    return XvVerdict(String(XV_MATCH), String(""))
