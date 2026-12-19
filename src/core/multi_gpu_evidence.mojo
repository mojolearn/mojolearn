# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CROSS-VENDOR TEST (lane w507, 2026-12-19; Andrew: "a MULTI VENDOR GPU check one time ad hoc not rerun on every
release with evidence stored"): two different vendors' GPUs (an NVIDIA machine and an AMD machine) train ONE model at
the same time, joined over the network to one Coordinator, and every worker's state equals the one-device, one-process
run of the same model, bit for bit, in `identical` mode. Started once, on request, by tools/ops/cross_vendor_once.sh
(docs/verification/CROSS_VENDOR_ONCE.md); never by a release step. Its recorded result is the committed document
docs/verification/cross-vendor-training.json.

What every release checks on one GPU is the core verify's MULTI-DRIVER CHECK (core/verify_run.mojo): every multi-device
driver run with two ranks on the lane's one device gives the one-device digest. This file is the part that needs two
vendors' GPUs at once, and nothing else. (It replaced the release check tests/native/release_multi_gpu_check.mojo and its
in-process parts, the device counts, the optimizer and the program profiles, which the multi-driver check now covers on
every release; recoverable at the parent of the commit that removed them.)

The C library exports one internal symbol for it, `mojolearn_verify_multi_gpu` (capi/mojolearn_core_capi.mojo; no header
row, no adapter, no public verify entry: tools/ops/check_capi_header.py INTERNAL_EXPORTS), which only the test's program
tests/native/cross_vendor_once.mojo calls, once per role, each role its own OS process.

THE ROLES (the mode words, space-separated `key=value`, the first word the role; the words in [ ] are optional):
  coordinator case=C port=N workers=P [host=H] [timeout=S]
  worker case=C port=N worker=I workers=P device=D [address=A] [timeout=S] [gpu=G] [driver=V]
  reference case=C [index=R] [gpu=G] [driver=V]
  compare workers=P placement=<word> [references=R] [cross=vendors] [commit=<sha>] [date=<word>]
case: the index into `_joined_lanes()` (the core verify's DistributedProgram lanes, each worker the lane's own calls with
a `join` before its fit and a `leave` after it, owning a contiguous block of the logical shards). host: the
Coordinator's listening address; address: the Coordinator's host as a worker reaches it (127.0.0.1 when not given;
host=any listens on every address; the Coordinator and the workers speak TCP: training/cross_vendor_socket_run.mojo).
timeout: the join's connect, accept and round timeout in seconds (default 120). gpu, driver: the caller's probe of the
machine's GPU model and driver, one word each (spaces as `_`), recorded. A reference is the same lane in ONE process on
its machine's device 0. The compare (on either machine, with every role's document copied beside its unit document)
runs the lane in one process itself, requires every worker AND every reference to equal it, and with cross=vendors
refuses unless the workers ran on GPU columns of pairwise different vendors. It records the commit and date words, the
placement, and each worker's and reference's vendor, GPU and driver. A role refused, or a worker / Coordinator whose
run failed, writes its document with the words and then raises (the entry answers 1), so the driver stops and reaps
every other process at once.

PARALLEL PLAN: the roles are separate OS processes on separate machines, started together by the driver (they wait on
each other's sockets); each role runs its lane on the calling thread (the core verify's own rule for lanes that make
other states). The compare is one process. Nothing here is on a product path."""
from core.core_verify import verify_lane_find, verify_lane
from core.verify_run import _lane_digest, _made, _run_method, _free_handle, _free_held
from core.verify_types import VerifyLane, VerifyCall, VerifyArray
from core.verify_profiles import _install, _doc_text, _write_text, _read_text, _text_list
from core.verify_devices import verify_devices_rewrite
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT, SCHEMA_VALUE_TEXT
from core.native_json_value import (
    JsonDoc, json_add_object, json_add_array, json_add_string, json_add_int, json_put, json_push,
    json_parse, json_member, json_string, json_number_int,
)

comptime MGPU_FORMAT = "mojolearn-cross-vendor-training/1"
#: the largest device index and worker count a run may ask (a sanity bound on the caller's words)
comptime MGPU_MAX_DEVICES = 64
comptime MGPU_MAX_PROCESSES = 8
comptime _WORDS = "mojolearn cross-vendor test: "

#: THE JOINED LANES: core/schema/verify_lanes.json "distributed.uninterrupted_replay" and the two-output program
#: "distributed.session_two_output" (loss="output"); their Coordinator's logical shards and rounds are READ FROM THE
#: LANE (`_joined_words`)
comptime _JOINED_LANE = "distributed.uninterrupted_replay"
comptime _JOINED_TWO_OUTPUT_LANE = "distributed.session_two_output"
#: the join's connect / accept / round timeout in seconds when the mode names none (`timeout=`: the two machines start
#: at different moments, so the driver gives them longer)
comptime _JOINED_TIMEOUT = 120.0
comptime _JOINED_MAX_TIMEOUT = 86400
#: the Coordinator's listening host and the workers' address when the mode names none (`host=`, `address=`)
comptime _JOINED_HOST = "127.0.0.1"

comptime _ROLE_COORDINATOR = "coordinator"
comptime _ROLE_WORKER = "worker"
comptime _ROLE_REFERENCE = "reference"
comptime _ROLE_COMPARE = "compare"
#: the most references a compare reads (one per machine)
comptime _MAX_REFERENCES = 8


# ---------------------------------------------------------------- the lanes


def _int_named(keys: List[String], values: List[SchemaValue], name: String) -> Int:
    for k in range(min(len(keys), len(values))):  # small-loop(one call's values)
        if keys[k] == name and values[k].kind == SCHEMA_VALUE_INT:
            return Int(values[k].integer)
    return 0


def _logical_bound(lane: VerifyLane) -> Int:
    """The lane's logical_shards, 0 when it names none."""
    var bound = _int_named(lane.fit_keys, lane.fit_values, String("logical_shards"))
    for c in range(len(lane.calls)):  # small-loop(the lane's calls)
        var l = _int_named(lane.calls[c].keys, lane.calls[c].values, String("logical_shards"))
        if l > 0:
            bound = l
    return bound


def _joined_words(lane: VerifyLane) raises -> Tuple[Int, Int]:
    """THE JOINED LANE's Coordinator words, read from the lane: (its logical shards, its rounds = epochs x minibatches
    of its first fit on a program state, a minibatch min(rows, batch_size) rows). Refused in words when the fit names no
    epochs, batch_size, rows or logical shards."""
    for c in range(len(lane.calls)):  # small-loop(the lane's calls)
        if lane.calls[c].method == "fit" and lane.calls[c].on_call >= 0:
            var epochs = _int_named(lane.calls[c].keys, lane.calls[c].values, String("epochs"))
            var batch = _int_named(lane.calls[c].keys, lane.calls[c].values, String("batch_size"))
            var rows = 0
            for a in range(len(lane.calls[c].arrays)):  # small-loop(the fit's arrays: inputs and targets)
                if lane.calls[c].arrays[a].key == "arrays" and len(lane.calls[c].arrays[a].shape) > 0:
                    rows = Int(lane.calls[c].arrays[a].shape[0])
            var shards = _logical_bound(lane)
            if epochs < 1 or batch < 1 or rows < 1 or shards < 1:
                raise Error("RuntimeError: " + _WORDS + lane.name + ": its fit names no epochs, batch_size, rows "
                            + "or logical_shards, the joined form's Coordinator words")
            var bs = min(rows, batch)
            return (shards, epochs * ((rows + bs - 1) // bs))
    raise Error("RuntimeError: " + _WORDS + lane.name + " has no fit on a program state to join")


struct _Run(Copyable, Movable):
    """One run's answer: its digest ("" none) and the words of its refusal ("" none)."""
    var digest: String
    var error: String

    def __init__(out self, var digest: String, var error: String):
        self.digest = digest^
        self.error = error^


def _alone(which: Int) -> _Run:
    """Lane `which` in one process on this machine's device 0, never tampered."""
    try:
        var lane = verify_lane(which)
        var zero = List[Int](length=1, fill=0)
        _ = verify_devices_rewrite(lane, zero, zero)
        return _Run(_lane_digest(lane, False, 0), String(""))
    except error:
        return _Run(String(""), String(error))


def _run_node(mut doc: JsonDoc, label: String, count: Int, run: _Run) -> Int:
    var node = json_add_object(doc)
    json_put(doc, node, label, json_add_int(doc, count))
    json_put(doc, node, String("digest"), json_add_string(doc, run.digest))
    if run.error.byte_length() > 0:
        json_put(doc, node, String("error"), json_add_string(doc, run.error))
    return node


def _failing(verdict: String) -> Bool:
    return verdict == "DIFFER" or verdict == "REFUSED"


# ---------------------------------------------------------------- THE JOINED FORM


def _shift(index: Int, at: Int) -> Int:
    """An old call index after a call inserted at `at` and another after the old call `at` (the join before the fit, the
    leave after it)."""
    if index < 0 or index < at:
        return index
    if index == at:
        return at + 1
    return index + 2


def _joined(mut lane: VerifyLane, address: String, port: Int, shards: List[Int], worker: Int, timeout: Float64) raises:
    """THE JOINED FORM: a `join(address, shards, name=, connect_timeout=, timeout=)` call before the lane's first fit of a
    DistributedProgram (a fit on an earlier call's state) and a `leave()` after it, on the same state; every call index
    after them shifted. `address` is the Coordinator's host as this worker reaches it."""
    var at = -1
    for c in range(len(lane.calls)):  # small-loop(the lane's calls)
        if lane.calls[c].method == "fit" and lane.calls[c].on_call >= 0:
            at = c
            break
    if at < 0:
        raise Error("RuntimeError: " + _WORDS + lane.name + " has no fit on a program state to join")
    var target = lane.calls[at].on_call
    var join = VerifyCall(String("join"))
    join.on_call = target
    join.keys.append(String("address"))
    join.values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, address + ":" + String(port)))
    var owned = List[Float64](capacity=len(shards))
    for s in range(len(shards)):  # small-loop(the worker's logical shards)
        owned.append(Float64(shards[s]))
    join.keys.append(String("shards"))
    join.values.append(SchemaValue(owned^))
    join.keys.append(String("name"))
    join.values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, String("cross-vendor-") + String(worker)))
    join.keys.append(String("connect_timeout"))
    join.values.append(SchemaValue(SCHEMA_VALUE_FLOAT, timeout, String("")))
    join.keys.append(String("timeout"))
    join.values.append(SchemaValue(SCHEMA_VALUE_FLOAT, timeout, String("")))
    var leave = VerifyCall(String("leave"))
    leave.on_call = target
    var calls = List[VerifyCall](capacity=len(lane.calls) + 2)
    for c in range(len(lane.calls)):  # small-loop(the lane's calls)
        if c == at:
            calls.append(join.copy())
        var call = lane.calls[c].copy()
        call.on_call = _shift(call.on_call, at)
        for r in range(len(call.ref_calls)):  # small-loop(the call's references to products)
            call.ref_calls[r] = _shift(call.ref_calls[r], at)
        calls.append(call^)
        if c == at:
            calls.append(leave.copy())
    lane.calls = calls^
    if lane.digest_call >= 0:
        lane.digest_call = _shift(lane.digest_call, at)
    for r in range(len(lane.ref_calls)):  # small-loop(the lane's references to products)
        lane.ref_calls[r] = _shift(lane.ref_calls[r], at)


def _owned_shards(worker: Int, workers: Int, logical: Int) -> List[Int]:
    """Worker `worker`'s contiguous block of the logical shards (shard s belongs to s * workers // logical), ascending."""
    var out = List[Int]()
    for s in range(logical):  # small-loop(the logical shards)
        if s * workers // logical == worker:
            out.append(s)
    return out^


def _joined_lanes() -> List[String]:
    """The joined lanes, in the order of the roles' `case=` index."""
    var names: List[String] = [String(_JOINED_LANE), String(_JOINED_TWO_OUTPUT_LANE)]
    return names^


def _joined_coordinator(host: String, port: Int, workers: Int, shards: Int, rounds: Int, timeout: Float64) raises -> Int:
    """A Coordinator for `workers` joined workers listening on `host`:`port`, made by the core verify's own construction
    path; its handle."""
    var keys: List[String] = [String("port"), String("workers"), String("logical_shards"), String("steps"),
                              String("host"), String("timeout"), String("accept_timeout")]
    var values = List[SchemaValue]()
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(port), Int64(port), String("")))
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(workers), Int64(workers), String("")))
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(shards), Int64(shards), String("")))
    values.append(SchemaValue(SCHEMA_VALUE_INT, Float64(rounds), Int64(rounds), String("")))
    values.append(SchemaValue(SCHEMA_VALUE_TEXT, 0.0, host))
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, timeout, String("")))
    values.append(SchemaValue(SCHEMA_VALUE_FLOAT, timeout, String("")))
    return _made(String("Coordinator"), keys, values)


def _coordinator_run(coordinator: Int) raises:
    """The Coordinator's `run` (it listens, admits the group, folds every round), never tampered."""
    var none = True
    var done = _run_method(coordinator, String("run"), List[String](), List[SchemaValue](), List[VerifyArray](), none)
    _free_held(done.made)


def _worker_digest(k: Int, address: String, port: Int, worker: Int, workers: Int, shards: Int, device: Int,
                   timeout: Float64) raises -> String:
    """Worker `worker` of `workers`: lane `k` on device `device`, joined to the Coordinator at `address`:`port` owning
    its block of the `shards` logical shards; its state() digest."""
    var lane = verify_lane(k)
    var mine = List[Int](length=1, fill=device)
    _ = verify_devices_rewrite(lane, mine, mine)
    _joined(lane, address, port, _owned_shards(worker, workers, shards), worker, timeout)
    return _lane_digest(lane, False, 0)


struct _RoleRead(Copyable, Movable):
    """One role document as the compare reads it: its digest, its refusal ("" none), its device (-1 none), and where it
    ran: the library's vendor and column (its install block) and the GPU model and driver words the caller probed
    ("" when not given)."""
    var digest: String
    var error: String
    var device: Int
    var vendor: String
    var column: String
    var gpu: String
    var driver: String

    def __init__(out self, var digest: String, var error: String, device: Int):
        self.digest = digest^
        self.error = error^
        self.device = device
        self.vendor = String("")
        self.column = String("")
        self.gpu = String("")
        self.driver = String("")


def _where_node(mut doc: JsonDoc, node: Int, got: _RoleRead):
    """The words of where a role ran, written on its node of the compare's record (the two GPU models and drivers are
    stated in the record)."""
    json_put(doc, node, String("device"), json_add_int(doc, got.device))
    json_put(doc, node, String("vendor"), json_add_string(doc, got.vendor))
    json_put(doc, node, String("column"), json_add_string(doc, got.column))
    json_put(doc, node, String("gpu"), json_add_string(doc, got.gpu))
    json_put(doc, node, String("driver"), json_add_string(doc, got.driver))


def _joined_close(mut doc: JsonDoc, cases: Int, node: Int, alone: _Run, setup_error: String,
                  workers_read: List[_RoleRead], references: List[_RoleRead], coordinator_error: String) -> Bool:
    """THE VERDICT (the compare role's): every worker's digest must be the one-process digest `alone`, and so must every
    REFERENCE (the one-process run of the same lane on another machine's GPU); MATCH, DIFFER or REFUSED (the one-process
    run, the setup, a worker, a reference or the Coordinator's run refused, in that order of report). Writes the node's
    workers, references, verdict and why, pushes it; True when the case did not fail."""
    var verdict = String("MATCH")
    var why = String("")
    if alone.error.byte_length() > 0:
        verdict = String("REFUSED")
        why = String("one process: ") + alone.error
    elif setup_error.byte_length() > 0:
        verdict = String("REFUSED")
        why = setup_error.copy()
    var workers = json_add_array(doc)
    for t in range(len(workers_read)):  # small-loop(the workers)
        var w = _run_node(doc, String("worker"), t, _Run(workers_read[t].digest.copy(), workers_read[t].error.copy()))
        _where_node(doc, w, workers_read[t])
        json_push(doc, workers, w)
        if verdict == "MATCH":
            if workers_read[t].error.byte_length() > 0:
                verdict = String("REFUSED")
                why = String("worker ") + String(t) + ": " + workers_read[t].error
            elif workers_read[t].digest != alone.digest:
                verdict = String("DIFFER")
                why = (String("worker ") + String(t) + " (" + workers_read[t].vendor + ") gave " + workers_read[t].digest
                       + ", one process gave " + alone.digest)
    var refs = json_add_array(doc)
    for r in range(len(references)):  # small-loop(the references: one per machine)
        var n = _run_node(doc, String("reference"), r, _Run(references[r].digest.copy(), references[r].error.copy()))
        _where_node(doc, n, references[r])
        json_push(doc, refs, n)
        if verdict == "MATCH":
            if references[r].error.byte_length() > 0:
                verdict = String("REFUSED")
                why = String("reference ") + String(r) + ": " + references[r].error
            elif references[r].digest != alone.digest:
                verdict = String("DIFFER")
                why = (String("reference ") + String(r) + " (one process on " + references[r].vendor + ") gave "
                       + references[r].digest + ", the compare's one process gave " + alone.digest)
    if len(references) > 0:
        json_put(doc, node, String("references"), refs)
    if coordinator_error.byte_length() > 0:
        json_put(doc, node, String("coordinator_error"), json_add_string(doc, coordinator_error))
        if verdict == "MATCH":
            verdict = String("REFUSED")
            why = String("Coordinator run: ") + coordinator_error
    json_put(doc, node, String("workers"), workers)
    json_put(doc, node, String("verdict"), json_add_string(doc, verdict))
    if why.byte_length() > 0:
        json_put(doc, node, String("why"), json_add_string(doc, why))
    json_push(doc, cases, node)
    return not _failing(verdict)


# ---------------------------------------------------------------- THE ROLES


def _role_path(base: String, which: Int, role: String) -> String:
    """The document of one role of joined lane `which`, beside the unit document `base`."""
    return base + ".joined" + String(which) + "." + role + ".json"


def _mode_text(mode: String, key: String) -> String:
    """The value of the `key=value` word of `mode`; "" when absent."""
    var words = mode.split(" ")
    var prefix = key + "="
    for i in range(len(words)):  # small-loop(the mode's words: a few)
        var word = String(words[i])
        if word.startswith(prefix):
            return word.replace(prefix, "")
    return String("")


def _mode_int(mode: String, key: String, low: Int, high: Int) raises -> Int:
    """The integer `key=` of `mode`, refused in words when absent, not a number or outside low .. high."""
    var text = _mode_text(mode, key)
    var value = 0
    try:
        value = Int(atol(text))
    except:
        raise Error("ValueError: " + _WORDS + "the mode '" + mode + "' needs " + key + "=<integer>")
    if value < low or value > high:
        raise Error("ValueError: " + _WORDS + key + " is " + String(low) + " .. " + String(high) + ", got "
                    + String(value))
    return value


def _mode_int_or(mode: String, key: String, low: Int, high: Int, default: Int) raises -> Int:
    """The integer `key=` of `mode` (`_mode_int`), or `default` when the mode has no such word."""
    if _mode_text(mode, key).byte_length() == 0:
        return default
    return _mode_int(mode, key, low, high)


def _mode_host(mode: String, key: String) -> String:
    """A host word (`host=`, `address=`): 127.0.0.1 when absent, "" (every address) for `any`."""
    var text = _mode_text(mode, key)
    if text.byte_length() == 0:
        return String(_JOINED_HOST)
    if text == "any":
        return String("")
    return text^


def _mode_timeout(mode: String) raises -> Float64:
    """The join's timeout in seconds (`timeout=`), 120 when absent."""
    return Float64(_mode_int_or(mode, String("timeout"), 1, _JOINED_MAX_TIMEOUT, Int(_JOINED_TIMEOUT)))


def _put_where(mut doc: JsonDoc, root: Int, mode: String) raises:
    """Where a role runs, on its document: the library's install block (its vendor and column) and the caller's GPU
    model and driver words (`gpu=`, `driver=`)."""
    json_put(doc, root, String("install"), _install(doc))
    json_put(doc, root, String("gpu"), json_add_string(doc, _mode_text(mode, String("gpu"))))
    json_put(doc, root, String("driver"), json_add_string(doc, _mode_text(mode, String("driver"))))


def _role_doc(mut doc: JsonDoc, role: String, lane: String, workers: Int, shards: Int, rounds: Int) -> Int:
    var root = json_add_object(doc)
    json_put(doc, root, String("format"), json_add_string(doc, String(MGPU_FORMAT)))
    json_put(doc, root, String("role"), json_add_string(doc, role))
    json_put(doc, root, String("case"), json_add_string(doc, lane))
    json_put(doc, root, String("workers"), json_add_int(doc, workers))
    json_put(doc, root, String("logical_shards"), json_add_int(doc, shards))
    json_put(doc, root, String("rounds"), json_add_int(doc, rounds))
    return root


def _coordinator_role(out_path: String, mode: String) raises:
    """Role "coordinator": the joined lane's Coordinator on the port the driver chose, its run (it admits the P workers
    and folds every round); its document says the host, the port and the run's refusal, if any."""
    var names = _joined_lanes()
    var which = _mode_int(mode, String("case"), 0, len(names) - 1)
    var port = _mode_int(mode, String("port"), 1, 65535)
    var workers = _mode_int(mode, String("workers"), 2, MGPU_MAX_PROCESSES)
    var host = _mode_host(mode, String("host"))
    var timeout = _mode_timeout(mode)
    var words = _joined_words(verify_lane(verify_lane_find(names[which])))
    var doc = JsonDoc()
    var root = _role_doc(doc, String(_ROLE_COORDINATOR), names[which], workers, words[0], words[1])
    json_put(doc, root, String("port"), json_add_int(doc, port))
    json_put(doc, root, String("host"), json_add_string(doc, host))
    var failure = String("")
    if workers > words[0]:
        failure = String("workers=") + String(workers) + " for " + String(words[0])
        failure += " logical shards: every worker owns at least one shard"
    else:
        try:
            var coordinator = _joined_coordinator(host, port, workers, words[0], words[1], timeout)
            try:
                _coordinator_run(coordinator)
            except run_error:
                failure = String(run_error)
            _free_handle(coordinator)
        except error:
            failure = String("Coordinator: ") + String(error)
    if failure.byte_length() > 0:
        json_put(doc, root, String("error"), json_add_string(doc, failure))
    _write_text(_role_path(out_path, which, String(_ROLE_COORDINATOR)), _doc_text(doc, root))
    if failure.byte_length() > 0:
        raise Error("RuntimeError: " + _WORDS + "coordinator: " + failure)


def _worker_role(out_path: String, mode: String) raises:
    """Role "worker": the joined lane on device `device`, joined to the Coordinator at `address`:`port` owning worker
    `worker`'s block of the logical shards; its document holds the state() digest and where it ran (`_put_where`)."""
    var names = _joined_lanes()
    var which = _mode_int(mode, String("case"), 0, len(names) - 1)
    var port = _mode_int(mode, String("port"), 1, 65535)
    var workers = _mode_int(mode, String("workers"), 2, MGPU_MAX_PROCESSES)
    var worker = _mode_int(mode, String("worker"), 0, workers - 1)
    var device = _mode_int(mode, String("device"), 0, MGPU_MAX_DEVICES - 1)
    var address = _mode_host(mode, String("address"))
    var timeout = _mode_timeout(mode)
    var k = verify_lane_find(names[which])
    var words = _joined_words(verify_lane(k))
    var doc = JsonDoc()
    var root = _role_doc(doc, String(_ROLE_WORKER), names[which], workers, words[0], words[1])
    json_put(doc, root, String("worker"), json_add_int(doc, worker))
    json_put(doc, root, String("device"), json_add_int(doc, device))
    json_put(doc, root, String("address"), json_add_string(doc, address))
    _put_where(doc, root, mode)
    var failure = String("")
    var digest = String("")
    if workers > words[0]:
        failure = String("workers=") + String(workers) + " for " + String(words[0])
        failure += " logical shards: every worker owns at least one shard"
    elif address.byte_length() == 0:
        failure = String("address=any names no host to connect to: give the Coordinator's host")
    else:
        try:
            digest = _worker_digest(k, address, port, worker, workers, words[0], device, timeout)
        except error:
            failure = String(error)
    json_put(doc, root, String("digest"), json_add_string(doc, digest))
    if failure.byte_length() > 0:
        json_put(doc, root, String("error"), json_add_string(doc, failure))
    _write_text(_role_path(out_path, which, String(_ROLE_WORKER) + "-" + String(worker)), _doc_text(doc, root))
    if failure.byte_length() > 0:
        raise Error("RuntimeError: " + _WORDS + "worker " + String(worker) + ": " + failure)


def _reference_role(out_path: String, mode: String) raises:
    """Role "reference": the joined lane run in ONE process on this machine's device 0, its document
    `reference-<index>` beside the unit document with its digest and where it ran; the compare holds it to its own
    one-process run."""
    var names = _joined_lanes()
    var which = _mode_int(mode, String("case"), 0, len(names) - 1)
    var index = _mode_int_or(mode, String("index"), 0, _MAX_REFERENCES - 1, 0)
    var k = verify_lane_find(names[which])
    var words = _joined_words(verify_lane(k))
    var doc = JsonDoc()
    var root = _role_doc(doc, String(_ROLE_REFERENCE), names[which], 1, words[0], words[1])
    json_put(doc, root, String("index"), json_add_int(doc, index))
    json_put(doc, root, String("device"), json_add_int(doc, 0))
    _put_where(doc, root, mode)
    var alone = _alone(k)
    json_put(doc, root, String("digest"), json_add_string(doc, alone.digest))
    if alone.error.byte_length() > 0:
        json_put(doc, root, String("error"), json_add_string(doc, alone.error))
    _write_text(_role_path(out_path, which, String(_ROLE_REFERENCE) + "-" + String(index)), _doc_text(doc, root))
    if alone.error.byte_length() > 0:
        raise Error("RuntimeError: " + _WORDS + "reference " + String(index) + ": " + alone.error)


def _read_role(path: String) -> _RoleRead:
    """A role's document; a missing or unreadable one is a refusal in words (its process failed before writing it or
    was stopped: its log)."""
    try:
        var doc = JsonDoc()
        var root = json_parse(doc, _text_list(_read_text(path)))
        var device = -1
        var at = json_member(doc, root, String("device"))
        if at >= 0:
            device = json_number_int(doc, at)
        var got = _RoleRead(json_string(doc, json_member(doc, root, String("digest"))),
                            json_string(doc, json_member(doc, root, String("error"))), device)
        var install = json_member(doc, root, String("install"))
        got.vendor = json_string(doc, json_member(doc, install, String("vendor")))
        got.column = json_string(doc, json_member(doc, install, String("column")))
        got.gpu = json_string(doc, json_member(doc, root, String("gpu")))
        got.driver = json_string(doc, json_member(doc, root, String("driver")))
        return got^
    except error:
        return _RoleRead(String(""), String("no readable document ") + path + " (its process failed before writing "
                         + "it or was stopped: its log): " + String(error), -1)


def _cross_refusal(workers_read: List[_RoleRead]) -> String:
    """The cross-vendor setup rule (`cross=vendors`): every worker on a GPU column, no two of the same vendor; the words
    of the refusal, else "" (a worker whose document is missing is the worker's own refusal, not this one)."""
    for t in range(len(workers_read)):  # small-loop(the workers: two)
        if workers_read[t].error.byte_length() > 0 or workers_read[t].digest.byte_length() == 0:
            continue
        if workers_read[t].column != "gpu":
            return (String("cross=vendors: worker ") + String(t) + " ran on the " + workers_read[t].column
                    + " column (" + workers_read[t].vendor + "), not a GPU")
        for u in range(t):  # small-loop(the workers before it)
            if workers_read[u].vendor == workers_read[t].vendor:
                return (String("cross=vendors: workers ") + String(u) + " and " + String(t) + " both ran on "
                        + workers_read[t].vendor + ": the cross-vendor test needs GPUs of different vendors")
    return String("")


def _compare_case(mut doc: JsonDoc, cases: Int, out_path: String, which: Int, lane: String, workers: Int,
                  references: Int, cross: Bool) raises -> Bool:
    """Role "compare", one joined lane: the one-process lane run here, every worker's, every reference's and the
    Coordinator's documents read, THE VERDICT (`_joined_close`); with `cross` the cross-vendor setup rule."""
    var k = verify_lane_find(lane)
    var words = _joined_words(verify_lane(k))
    var node = json_add_object(doc)
    json_put(doc, node, String("case"), json_add_string(doc, lane))
    json_put(doc, node, String("processes"), json_add_int(doc, workers))
    json_put(doc, node, String("logical_shards"), json_add_int(doc, words[0]))
    json_put(doc, node, String("rounds"), json_add_int(doc, words[1]))
    var alone = _alone(k)
    json_put(doc, node, String("one_process"), _run_node(doc, String("processes"), 1, alone))
    var workers_read = List[_RoleRead](capacity=workers)
    for t in range(workers):  # small-loop(the workers' documents)
        workers_read.append(_read_role(_role_path(out_path, which, String(_ROLE_WORKER) + "-" + String(t))))
    var refs = List[_RoleRead](capacity=references)
    for r in range(references):  # small-loop(the references' documents: one per machine)
        refs.append(_read_role(_role_path(out_path, which, String(_ROLE_REFERENCE) + "-" + String(r))))
    var coordinator = _read_role(_role_path(out_path, which, String(_ROLE_COORDINATOR)))
    var setup_error = String("")
    if workers > words[0]:
        setup_error = String("processes=") + String(workers) + " workers for " + String(words[0])
        setup_error += " logical shards: every worker owns at least one shard"
    elif cross:
        setup_error = _cross_refusal(workers_read)
    return _joined_close(doc, cases, node, alone, setup_error, workers_read, refs, coordinator.error)


def _compare_role(out_path: String, mode: String) raises -> Bool:
    """Role "compare": the record at `out_path` (one case per joined lane, its root the install block, the processes,
    the references, the placement, the commit and the date, and the status); True when no case failed."""
    var workers = _mode_int(mode, String("workers"), 2, MGPU_MAX_PROCESSES)
    var references = _mode_int_or(mode, String("references"), 0, _MAX_REFERENCES, 0)
    var cross_word = _mode_text(mode, String("cross"))
    if cross_word.byte_length() > 0 and cross_word != "vendors":
        raise Error("ValueError: " + _WORDS + "cross= takes the one word vendors, got '" + cross_word + "'")
    var cross = cross_word == "vendors"
    var doc = JsonDoc()
    var root = json_add_object(doc)
    json_put(doc, root, String("format"), json_add_string(doc, String(MGPU_FORMAT)))
    json_put(doc, root, String("install"), _install(doc))
    json_put(doc, root, String("form"), json_add_string(doc, String("cross-vendor") if cross
                                                         else String("os processes")))
    json_put(doc, root, String("processes"), json_add_int(doc, workers))
    json_put(doc, root, String("references"), json_add_int(doc, references))
    json_put(doc, root, String("placement"), json_add_string(doc, _mode_text(mode, String("placement"))))
    json_put(doc, root, String("commit"), json_add_string(doc, _mode_text(mode, String("commit"))))
    json_put(doc, root, String("date"), json_add_string(doc, _mode_text(mode, String("date"))))
    var cases = json_add_array(doc)
    var names = _joined_lanes()
    var ok = True
    for w in range(len(names)):  # small-loop(the joined lanes: two)
        ok = _compare_case(doc, cases, out_path, w, names[w], workers, references, cross) and ok
    json_put(doc, root, String("cases"), cases)
    json_put(doc, root, String("status"), json_add_string(doc, String("PASS") if ok else String("FAIL")))
    _write_text(out_path, _doc_text(doc, root))
    return ok


def multi_gpu_evidence_role(out_path: String, mode: String) raises -> Bool:
    """The roles (module note): `mode`'s first word is coordinator, worker, reference or compare. True when the role's
    work did not fail (compare: no case DIFFER or REFUSED)."""
    if out_path.byte_length() == 0:
        raise Error("ValueError: " + _WORDS + "the record's path is required")
    var role = String(mode.split(" ")[0])
    if role == _ROLE_COORDINATOR:
        _coordinator_role(out_path, mode)
        return True
    if role == _ROLE_WORKER:
        _worker_role(out_path, mode)
        return True
    if role == _ROLE_REFERENCE:
        _reference_role(out_path, mode)
        return True
    if role == _ROLE_COMPARE:
        return _compare_role(out_path, mode)
    raise Error("ValueError: " + _WORDS + "the mode's first word is coordinator, worker, reference or compare, got '"
                + role + "'")
