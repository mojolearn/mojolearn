# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# ============================================================================================================
# THE JOINT AMD + NVIDIA TEST (two GPUs of DIFFERENT vendors, AT THE SAME TIME, training ONE model).
# ONE TIME. AD HOC. NEVER PART OF CI / CD. NEVER PART OF VERIFY. NEVER RUN BY A RELEASE, A BOX TIER OR A WORKFLOW.
# It is run ONCE, by hand, when Andrew asks for it, and its passing record is committed to the repository
# (docs/verification/cross-vendor-training.json), where the release archive (and so Zenodo) holds it.
# Do NOT add it to CI, to verify, to the release tool or to any tier. (Andrew, 2026-12-19 and 2026-12-23.)
# ============================================================================================================
"""THE CROSS-VENDOR TEST'S VERDICT (lane w604, 2026-12-21; audit w604a): the rules the compare role of
core/multi_gpu_evidence.mojo applies to the role documents it read, as plain functions over typed values, so a native
check (checks/native_tests/cross_vendor_compare_check.mojo) holds every refusal without a GPU, a socket or a verify
lane. Verify is started and judged through the exported C functions: the compare runs inside the library's internal C
function `mojolearn_verify_multi_gpu`, which calls these; nothing here reads a file, a clock or a device.

WHAT PASSES (`xv_verdict`), in the order the refusals are reported:
  1. the ANCHOR ran (the transformer case: reference 0, the one-device, one-process run on the first machine; a
     DistributedProgram case: the compare's own one-process run of the lane). An anchor not on this column (the
     transformer on a CPU library) is NOT_ON_COLUMN in a rehearsal and REFUSED otherwise;
  2. the setup holds (every worker owns a shard; the caller's words);
  3. no worker, reference or Coordinator refused;
  4. with cross=vendors (`xv_cross_refusal`): every worker ran on a GPU column; the workers' vendors, as each worker's
     LIBRARY reports the vendor it was compiled for (its install block, never the caller's `gpu=` / `driver=` words),
     are NVIDIA ("cuda") and AMD ("hip"), never two of one vendor; the vendor the Coordinator recorded for the name each
     worker joined with (the worker's hello, again its library's word) is that worker's; every worker's vendor has its
     own machine's reference on a GPU column;
  5. the Coordinator drove every round of the case with every worker joined: its rows are the case's rounds, each row
     holds one state per worker, and it admitted each worker by the name it joined with (`xv_rounds_refusal`);
  6. THE WORKERS TRAINED AT THE SAME TIME, judged on ONE clock, the Coordinator's (`xv_same_time_refusal`): in every
     round of every session the Coordinator received the commit of every admitted worker inside that round (its
     `applied_<name>` mark, milliseconds after the round began, not after the round ended): the lockstep cannot advance
     a round without every worker, so a run of one machine after the other never has them. The two machines' wall
     clocks are never compared with each other (a skew of minutes neither passes a sequential run nor fails a
     simultaneous one); each role's own start and end (its machine's clock) are required for the record only;
  7. every worker and every reference equals the anchor after every step (the per-step digests, when the anchor has
     them) and at the end (the final digest), and each worker's per-step digests are the states the Coordinator
     received from it: DIFFER names the first role and step that does not.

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

#: the library's vendor words (core/device_route.mojo `device_vendor_word`) of the two vendors the real run joins
comptime XV_VENDOR_NVIDIA = "cuda"
comptime XV_VENDOR_AMD = "hip"


struct XvRole(Copyable, Movable):
    """One worker's or reference's document as the compare read it (or the compare's own one-process run): its label
    in the verdict's words, its final digest, its per-step digests (empty for a case that records none), its refusal
    and its not-on-column words ("" none), the name a worker joined the Coordinator with ("" for a reference), where it
    ran (device, the library's vendor and column, the GPU model and driver words the caller probed: descriptive only)
    and its span in unix milliseconds on its own machine's clock (0 not recorded)."""
    var label: String
    var digest: String
    var steps: List[String]
    var error: String
    var skipped: String
    var joined_as: String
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
        self.joined_as = String("")
        self.device = -1
        self.vendor = String("")
        self.column = String("")
        self.gpu = String("")
        self.driver = String("")
        self.start_ms = 0
        self.end_ms = 0


struct XvCoordinator(Copyable, Movable):
    """The Coordinator's document as the compare read it: its refusal and not-on-column words, its span (unix
    milliseconds, its machine's clock), the rounds its sessions drove (rows, every session), how many sessions' rows
    did not hold one state per worker, the workers' names and declared vendors it admitted (its first session's order),
    every row's state of each worker in that order (rows x workers over the sessions, row-major), the receipts on its
    own clock (a worker's commit received inside its round: `xv_same_time_refusal`) and the words of an inconsistency
    found while reading its sessions ("" none)."""
    var error: String
    var skipped: String
    var start_ms: Int
    var end_ms: Int
    var rounds: Int
    var uneven: Int
    var names: List[String]
    var vendors: List[String]
    var states: List[String]
    var receipts: Int
    var reading: String

    def __init__(out self, var error: String):
        self.error = error^
        self.skipped = String("")
        self.start_ms = 0
        self.end_ms = 0
        self.rounds = 0
        self.uneven = 0
        self.names = List[String]()
        self.vendors = List[String]()
        self.states = List[String]()
        self.receipts = 0
        self.reading = String("")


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


def _name_at(names: List[String], name: String) -> Int:
    """The index of `name` in `names`, -1 when absent."""
    for k in range(len(names)):  # small-loop(the admitted workers: two)
        if names[k] == name:
            return k
    return -1


def _vendor_words(vendor: String) -> String:
    """A library vendor word as the verdict says it."""
    if vendor == XV_VENDOR_NVIDIA:
        return String("NVIDIA (cuda)")
    if vendor == XV_VENDOR_AMD:
        return String("AMD (hip)")
    return String("'") + vendor + "'"


def xv_cross_refusal(workers: List[XvRole], references: List[XvRole], coordinator: XvCoordinator) -> String:
    """The cross-vendor rule (`cross=vendors`, module note rule 4). The words of the refusal, else "" (a worker that
    refused is reported as its own refusal before this rule)."""
    var nvidia = False
    var amd = False
    for t in range(len(workers)):  # small-loop(the workers: two)
        if workers[t].column != "gpu":
            return (String("cross=vendors: ") + workers[t].label + " ran on the " + workers[t].column + " column ("
                    + workers[t].vendor + "), not a GPU")
        if workers[t].vendor != XV_VENDOR_NVIDIA and workers[t].vendor != XV_VENDOR_AMD:
            return (String("cross=vendors: ") + workers[t].label + "'s library is compiled for "
                    + _vendor_words(workers[t].vendor) + ": the cross-vendor test joins an NVIDIA GPU and an AMD GPU")
        for u in range(t):  # small-loop(the workers before it)
            if workers[u].vendor == workers[t].vendor:
                return (String("cross=vendors: ") + workers[u].label + " and " + workers[t].label + " both ran on "
                        + _vendor_words(workers[t].vendor) + ": the cross-vendor test needs an NVIDIA GPU and an AMD "
                        + "GPU at the same time, never two of one vendor")
        if workers[t].vendor == XV_VENDOR_NVIDIA:
            nvidia = True
        else:
            amd = True
    if not nvidia or not amd:
        return String("cross=vendors: the workers did not run on both an NVIDIA GPU and an AMD GPU")
    if len(coordinator.vendors) != len(coordinator.names) or len(coordinator.names) != len(workers):
        return (String("cross=vendors: the Coordinator recorded ") + String(len(coordinator.vendors))
                + " worker vendors and " + String(len(coordinator.names)) + " names for " + String(len(workers))
                + " workers")
    for t in range(len(workers)):  # small-loop(the workers: two)
        var k = _name_at(coordinator.names, workers[t].joined_as)
        if k < 0:
            return (String("cross=vendors: the Coordinator admitted no worker named '") + workers[t].joined_as + "' ("
                    + workers[t].label + ")")
        if coordinator.vendors[k] != workers[t].vendor:
            return (String("cross=vendors: ") + workers[t].label + "'s library is compiled for "
                    + _vendor_words(workers[t].vendor) + ", and the Coordinator recorded its hello as "
                    + _vendor_words(coordinator.vendors[k]))
    for t in range(len(workers)):  # small-loop(the workers: two)
        var found = False
        for r in range(len(references)):  # small-loop(the references: one per machine)
            if references[r].vendor == workers[t].vendor and references[r].column == "gpu":
                found = True
        if not found:
            return (String("cross=vendors: no one-process reference ran on ") + _vendor_words(workers[t].vendor)
                    + " (the machine of " + workers[t].label + "): each machine runs its own reference")
    return String("")


def xv_same_time_refusal(workers: List[XvRole], coordinator: XvCoordinator, rounds: Int) -> String:
    """THE SAME-TIME RULE (module note rule 6): every role recorded its own span for the record (start and end in unix
    milliseconds of its machine, end not before start; never compared across machines), and on the Coordinator's one
    clock every round of every session holds a receipt of every admitted worker's commit inside that round. The words
    of the refusal, else "". A run of one machine after the other fails here in words, whatever the two clocks read."""
    if coordinator.start_ms <= 0 or coordinator.end_ms < coordinator.start_ms:
        return String("the Coordinator recorded no start and end time (the record holds every role's span)")
    for t in range(len(workers)):  # small-loop(the workers: two)
        if workers[t].start_ms <= 0 or workers[t].end_ms < workers[t].start_ms:
            return workers[t].label + " recorded no start and end time (the record holds every role's span)"
    if coordinator.reading.byte_length() > 0:
        return coordinator.reading.copy()
    var wanted = rounds * len(workers)
    if coordinator.receipts != wanted:
        return (String("on the Coordinator's clock ") + String(coordinator.receipts) + " of the " + String(wanted)
                + " commits (" + String(len(workers)) + " workers x " + String(rounds) + " rounds) arrived inside "
                + "their round: the workers did not train at the same time; the cross-vendor test trains on both GPUs "
                + "at once, every round in lockstep, never one after the other")
    return String("")


def xv_rounds_refusal(coordinator: XvCoordinator, workers: List[XvRole], rounds: Int) -> String:
    """Every worker joined for every round: the Coordinator drove `rounds` rows over its sessions, every session's
    rows held one state per worker, and it admitted every worker by the name it joined with. The words of the
    refusal, else ""."""
    if coordinator.rounds != rounds:
        return (String("the Coordinator drove ") + String(coordinator.rounds) + " rounds of the case's "
                + String(rounds))
    if coordinator.uneven > 0:
        return (String("the Coordinator's rows of ") + String(coordinator.uneven)
                + " session(s) do not hold one state per worker in every round")
    if len(coordinator.names) != len(workers):
        return (String("the Coordinator admitted ") + String(len(coordinator.names)) + " workers of "
                + String(len(workers)))
    for t in range(len(workers)):  # small-loop(the workers: two)
        if _name_at(coordinator.names, workers[t].joined_as) < 0:
            return (String("the Coordinator admitted no worker named '") + workers[t].joined_as + "' ("
                    + workers[t].label + ")")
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


def _received(role: XvRole, coordinator: XvCoordinator) -> String:
    """A worker's per-step digests against the states the Coordinator received from it (its column of the rows): the
    DIFFER words of the first step that differs, "" when they agree or the worker records none."""
    var count = len(coordinator.names)
    var k = _name_at(coordinator.names, role.joined_as)
    if len(role.steps) == 0 or k < 0:
        return String("")
    if len(coordinator.states) != len(role.steps) * count:
        return (role.label + " recorded " + String(len(role.steps)) + " step digests, the Coordinator "
                + String(len(coordinator.states)) + " states of " + String(count) + " workers")
    for s in range(len(role.steps)):  # small-loop(the case's training steps: a few)
        if coordinator.states[s * count + k] != role.steps[s]:
            return (role.label + " (" + role.vendor + ") after step " + String(s + 1) + " recorded " + role.steps[s]
                    + ", the Coordinator received " + coordinator.states[s * count + k] + " from it")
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
    var joined = xv_rounds_refusal(coordinator, workers, rounds)
    if joined.byte_length() > 0:
        return XvVerdict(String(XV_REFUSED), joined^)
    var same_time = xv_same_time_refusal(workers, coordinator, rounds)
    if same_time.byte_length() > 0:
        return XvVerdict(String(XV_REFUSED), same_time^)
    for t in range(len(workers)):  # small-loop(the workers: two)
        var differ = _against(workers[t], anchor)
        if differ.byte_length() > 0:
            return XvVerdict(String(XV_DIFFER), differ^)
        var received = _received(workers[t], coordinator)
        if received.byte_length() > 0:
            return XvVerdict(String(XV_DIFFER), received^)
    for r in range(len(references)):  # small-loop(the references: one per machine)
        var differ = _against(references[r], anchor)
        if differ.byte_length() > 0:
            return XvVerdict(String(XV_DIFFER), differ^)
    return XvVerdict(String(XV_MATCH), String(""))
