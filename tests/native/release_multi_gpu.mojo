# SPDX-License-Identifier: Apache-2.0
"""TRAINING ON TWO GPUS AT ONCE, THROUGH THE C FUNCTIONS (2026-12-15; suite module, no `main`: the release check
tests/native/release_multi_gpu_check.mojo runs it). It replaces the multi-GPU evidence tool (tools/ops/
multi_gpu_evidence.py, deleted with this change) and asserts what it asserted: every verdict is the core's
(src/core/multi_gpu_evidence.mojo, reached through the library's one internal C function `mojolearn_verify_multi_gpu`,
which has no header row, no adapter and no public verify entry); this module only starts the parts and reads the
core's documents, as the tool did.

THE PARTS (the tool's `units_of`), each one process of this check's own program (THE CHILD PROCESS below), its document
in a scratch directory:
  devices        part 1 on device counts N .. 1: every composed-model lane of the distributed and partitioned profiles
                 gives the digest of one device at every N, a checkpoint saved on N restores on 1 and on 1 restores on N
  profiles       part 8: DistributedProgram and PartitionedProgram as their verify profiles check them
  optimizer_<k>  part 4 once per optimizer device count k = 1 .. N (MOJOLEARN_OPTIMIZER_DEVICE_COUNT=k, read once a
                 process: one process each): step_all_reduce on device-resident parameters equals the host step
  processes_os   part 2 in its OS-process form, for each of the core's two joined lanes: one Coordinator and P = 2
                 workers as separate OS processes started together (one GPU per worker when the machine shows two,
                 else both on GPU 0, said in the compare's placement word), then one compare process, where the core
                 runs the one-process lane, reads every role's document and makes the verdict: every worker's state
                 equals the one-process run. (Part 2's only form: the core refuses it in one process.)
Each document's status must be PASS (no case DIFFER or REFUSED; a SKIPPED case is the core's statement, not a failure).
A failing part's log line names its failing cases with the core's words (the first five, `_case_lines`), and the parts'
documents and logs are kept (`_keep`: NC_CHECK_KEEP, which tools/ops/native_testsuite.sh `run` sets to
<results>/logs/<check>.kept, in the job's results). The cases this library's column cannot run (the core's SKIPPED
cases and a profile's NOT_ON_COLUMN cases: the gpu_only lanes on the CPU column) are printed on a `NOT ASSERTED on this
build` line, decided by what the library is, never by name.
The dist faults (tools/ops/native_fault_runner.py --rows dist_, the tool's --faults) are not run here: they rebuild the
library per patch and are the fault runner's own job.

N, THE DEVICES: MOJOLEARN_MGPU_DEVICES when set, else 1 on the CPU and Apple columns and the GPUs the machine shows on
NVIDIA (nvidia-smi -L) and AMD (rocm-smi --showid), as the tool probed them. On a machine with fewer than two GPUs the
check runs every part at N = 1 and prints the line `NOT ASSERTED on this build: ...` (tools/ops/native_checks_report.py
NOT_ASSERTED: the result and SUMMARY.md name it on the check's row): the two-GPU claim is not on this machine. The release
runs it wherever it already runs its checks and accepts that pass; it rents no two-GPU machine (lane w507, Andrew
2026-12-19: the multi-GPU test is two vendors' GPUs at the same time, a one-time test, not something for every
release).

THE CROSS-VENDOR FORM (once, on request): tools/ops/cross_vendor_once.sh starts this check's program in the core's
roles on an NVIDIA and an AMD machine (MOJOLEARN_MGPU_OUT and MOJOLEARN_MGPU_MODE, as below, with the core's host,
address, reference and compare words: src/core/multi_gpu_evidence.mojo THE CROSS-VENDOR FORM); `mgpu_child` passes
any mode through unchanged, so this file needs nothing more for it.

THE CHILD PROCESS: the check's program started again (its argv[0], through libc `system`, with the job's environment
and working directory) with MOJOLEARN_MGPU_OUT (the document's path) and either MOJOLEARN_MGPU_ARGS ("<devices>
<parts>") or MOJOLEARN_MGPU_MODE (one role's words: "coordinator case=C port=N workers=P", "worker case=C
port=N worker=I workers=P device=D", "compare workers=P placement=<word>"); its main() calls `mgpu_child` first, which
calls the C function once and ends the process (a refusal: the core's words and a non-zero exit). The Coordinator's port
is a loopback port free at that moment (`_free_port`: bound to port 0 and read back), once per joined lane; a worker retries its connect for the core's join timeout.

PARALLEL PLAN (the tool's): the parts that use one device (devices at N = 1, profiles, optimizer_1) start side by side
as processes in one `system` call; each part that uses more than one GPU (devices at N > 1, optimizer_k for k > 1) runs
alone after them, one at a time; then processes_os, whose P + 1 processes of one joined lane run together (they wait on
each other's sockets) and need every worker GPU, the two lanes one after another, then the compare. Inside a part the
core runs its lanes on the calling thread (its own rule for lanes that make other states).
"""
from std.os import getenv
from std.sys import argv
from std.ffi import external_call, c_int, c_uint
from std.sys.info import CompilationTarget
from checks.native_tests.testsuite_base import require
from native.parity_a_files import scratch_dir, drop_dir
from native.release_common import read_text, text_lines, column_is_cpu
from mojo_api.capi_extern import VENDOR_CPU, VENDOR_METAL, VENDOR_CUDA, VENDOR_HIP
from mojo_api.capi_pack import c_text, capi_check, core_column

comptime MGPU_PART_DEVICES = 1
comptime MGPU_PART_OPTIMIZER = 4
comptime MGPU_PART_PROFILES = 8
comptime MGPU_PROCESSES = 2
#: the core's joined lanes (src/core/multi_gpu_evidence.mojo `_joined_lanes()`: two); the compare reads both, so a
#: lane not started here is REFUSED there in words, never silently missing
comptime MGPU_JOINED_CASES = 2
comptime MGPU_OUT_ENV = "MOJOLEARN_MGPU_OUT"
comptime MGPU_ARGS_ENV = "MOJOLEARN_MGPU_ARGS"
comptime MGPU_MODE_ENV = "MOJOLEARN_MGPU_MODE"
comptime MGPU_DEVICES_ENV = "MOJOLEARN_MGPU_DEVICES"


# ---- THE CHILD PROCESS


def mgpu_child() raises -> Bool:
    """When this process is a part (MOJOLEARN_MGPU_OUT set): the one C call, True; else False (the check runs)."""
    var out_path = String(getenv(MGPU_OUT_ENV))
    if out_path.byte_length() == 0:
        return False
    var mode = String(getenv(MGPU_MODE_ENV))
    var devices = 1
    var parts = 0
    if mode.byte_length() == 0:
        var given = String(getenv(MGPU_ARGS_ENV))
        var words = given.split(" ")
        require(len(words) == 2, String(MGPU_ARGS_ENV) + " is not '<devices> <parts>'")
        devices = Int(atol(String(words[0])))
        parts = Int(atol(String(words[1])))
    var out_c = c_text(out_path)
    var mode_c = c_text(mode)
    var mode_at = Int(mode_c.unsafe_ptr()) if mode.byte_length() > 0 else 0
    var rc = external_call["mojolearn_verify_multi_gpu", Int](Int(out_c.unsafe_ptr()), devices, parts, mode_at)
    _ = len(out_c)  # read through its address by the call
    _ = len(mode_c)
    capi_check(rc)
    return True


# ---- the parent


def _quoted(text: String) -> String:
    """`text` as one single-quoted shell word (a quote inside closed, escaped and reopened)."""
    return "'" + text.replace("'", "'\\''") + "'"


def _shell(command: String) raises -> Int:
    """libc system(command): the shell's exit status word."""
    var c = c_text(command)
    var status = Int(external_call["system", Int32](Int(c.unsafe_ptr())))
    _ = len(c)
    return status


def _free_port() raises -> Int:
    """A loopback port free now (the deleted tool's `free_port`): a TCP socket bound to 127.0.0.1 port 0, the port the
    system gave read back (getsockname), the socket closed. Chosen once per joined lane and passed to its Coordinator,
    which binds it with SO_REUSEADDR; never a port derived from the process id, which a busy port would make fail. The
    sockaddr_in is written by hand: on macOS its first byte is the length and the second the family, on Linux the first
    two bytes are the family; the port is bytes 2 and 3 (network order), the address bytes 4 to 7."""
    var fd = Int(external_call["socket", c_int](c_int(2), c_int(1), c_int(0)))  # AF_INET, SOCK_STREAM
    require(fd >= 0, "release multi-gpu: socket() failed for the Coordinator's port")
    var address = Array[UInt8, 16](fill=UInt8(0))
    comptime if CompilationTarget.is_macos():
        address[0] = UInt8(16)
        address[1] = UInt8(2)
    else:
        address[0] = UInt8(2)
    address[4] = UInt8(127)
    address[7] = UInt8(1)
    var bound = Int(external_call["bind", c_int](c_int(fd), Int(address.unsafe_ptr()), c_uint(16)))
    _ = address^  # read through its address by the call
    var port = -1
    if bound == 0:
        var storage = Array[UInt8, 16](fill=UInt8(0))
        var length = Array[c_uint, 1](fill=c_uint(16))
        var named = Int(external_call["getsockname", c_int](c_int(fd), Int(storage.unsafe_ptr()),
                                                             Int(length.unsafe_ptr())))
        if named == 0:
            port = (Int(storage[2]) << 8) | Int(storage[3])
        _ = storage^
        _ = length^
    _ = external_call["close", c_int](c_int(fd))
    require(port > 0, "release multi-gpu: no free loopback port (bind " + String(bound) + ")")
    return port


def _self() -> String:
    """This check's program, as it was started (argv[0])."""
    return String(argv()[0])


def _child(doc: String, log: String, args: String, mode: String, optimizer_devices: Int) -> String:
    """The shell command of one part (THE CHILD PROCESS), its output into `log`."""
    var cmd = String(MGPU_OUT_ENV) + "=" + _quoted(doc) + " "
    if mode.byte_length() > 0:
        cmd += String(MGPU_MODE_ENV) + "=" + _quoted(mode) + " "
    else:
        cmd += String(MGPU_ARGS_ENV) + "=" + _quoted(args) + " "
    if optimizer_devices > 0:
        cmd += "MOJOLEARN_OPTIMIZER_DEVICE_COUNT=" + String(optimizer_devices) + " "
    return cmd + _quoted(_self()) + " > " + _quoted(log) + " 2>&1"


def _together(commands: List[String]) raises:
    """Every command started at once, then waited for (`a & b & ... & wait`); each judged by its document."""
    if len(commands) == 0:
        return
    var line = String("")
    for i in range(len(commands)):  # small-loop(a few parts)
        line += commands[i] + " & "
    _ = _shell(line + "wait")


def _probe_gpus(directory: String) raises -> Int:
    """N (module note THE DEVICES)."""
    var given = String(getenv(MGPU_DEVICES_ENV))
    if given.byte_length() > 0:
        return Int(atol(given))
    var vendor = core_column()[1]
    if vendor == VENDOR_CPU or vendor == VENDOR_METAL:
        return 1
    var listing = directory + "/gpus.txt"
    if vendor == VENDOR_CUDA:
        _ = _shell("nvidia-smi -L > " + _quoted(listing) + " 2>/dev/null")
    elif vendor == VENDOR_HIP:
        _ = _shell("rocm-smi --showid > " + _quoted(listing) + " 2>/dev/null")
    else:
        return 1
    var lines = text_lines(read_text(listing)) if _shell("test -s " + _quoted(listing)) == 0 else List[String]()
    var seen = List[String]()
    for i in range(len(lines)):  # small-loop(a few lines per GPU)
        var line = lines[i].copy()
        var id = String("")
        if vendor == VENDOR_CUDA and line.startswith("GPU "):
            id = String(line[byte=0:line.find(":")]) if line.find(":") > 0 else line.copy()
        elif vendor == VENDOR_HIP and line.startswith("GPU[") and line.find("]") > 0:
            id = String(line[byte=0:line.find("]") + 1])
        if id.byte_length() == 0:
            continue
        var known = False
        for j in range(len(seen)):  # small-loop(the GPUs seen)
            if seen[j] == id:
                known = True
        if not known:
            seen.append(id^)
    return max(1, len(seen))


def _quoted_value(text: String, key: String, start: Int, stop: Int) -> String:
    """The text of the first `"key": "..."` member at or after byte `start` and before byte `stop` of a document the
    core wrote (its JSON escapes kept as written); "" when there is none."""
    var marker = "\"" + key + "\": \""
    var at = text.find(marker, start)
    if at < 0 or at >= stop:
        return String("")
    var first = at + marker.byte_length()
    var bytes = text.as_bytes()
    var end = first
    while end < len(bytes):  # small-loop(one value's bytes)
        if bytes[end] == UInt8(ord("\\")):
            end += 2  # an escaped character, the quote included
            continue
        if bytes[end] == UInt8(ord("\"")):
            break
        end += 1
    return String(text[byte=first:min(end, len(bytes))])


def _case_lines(text: String, wanted: List[String], limit: Int, listed_too: Bool) -> List[String]:
    """THE CASES OF A PART'S DOCUMENT whose verdict is one of `wanted` (and, with `listed_too`, every case that names
    profile cases this library's column cannot run, `not_on_column`), in document order, at most `limit`, each as
    `<case>: <verdict>: <why>`. A case's members lie between its `"case"` member and the next case's (the core writes
    part, case, then its runs or workers, verdict and why: src/core/multi_gpu_evidence.mojo `_case`, `_devices_part`,
    `_joined_close`, `_optimizer_part`, `_profiles_part`)."""
    var acc = List[String]()
    var marker = String("\"case\": \"")
    var at = text.find(marker)
    while at >= 0 and len(acc) < limit:  # small-loop(the document's cases: a few dozen)
        var following = text.find(marker, at + 1)
        var stop = following if following >= 0 else text.byte_length()
        var verdict = _quoted_value(text, String("verdict"), at, stop)
        var listed = _quoted_value(text, String("not_on_column"), at, stop)
        var hit = False
        for v in range(len(wanted)):  # small-loop(two or three verdict words)
            if verdict == wanted[v]:
                hit = True
        if hit or (listed_too and listed.byte_length() > 0):
            var line = _quoted_value(text, String("case"), at, stop) + ": " + verdict
            var why = _quoted_value(text, String("why"), at, stop)
            if why.byte_length() > 0:
                line += ": " + why
            if listed.byte_length() > 0:
                line += " (its cases not on this library's column: " + listed + ")"
            acc.append(line^)
        at = following
    return acc^


def _keep(directory: String) raises -> String:
    """A failing check keeps its parts' documents and logs: copied into NC_CHECK_KEEP (the directory
    tools/ops/native_testsuite.sh `run` names beside the check's log, so the job's results carry it), the scratch
    directory then removed; without NC_CHECK_KEEP (a run outside that runner) the scratch directory itself stays. The
    words say where."""
    var keep = String(getenv("NC_CHECK_KEEP"))
    if keep.byte_length() > 0:
        if _shell("mkdir -p " + _quoted(keep) + " && cp -R " + _quoted(directory) + "/. " + _quoted(keep)) == 0:
            drop_dir(directory)
            return "the parts' documents and logs are kept in " + keep
        return "copying the parts' documents to " + keep + " failed: they stay in " + directory
    return "the parts' documents and logs stay in " + directory + " (NC_CHECK_KEEP is not set)"


def _status(doc: String, unit: String, log: String) raises -> String:
    """"" when the part's document says PASS, else what failed (the core's case lines that are DIFFER or REFUSED,
    or the missing document and the part's log)."""
    var have = _shell("test -s " + _quoted(doc)) == 0
    if not have:
        var tail = String("")
        if _shell("test -s " + _quoted(log)) == 0:
            var lines = text_lines(read_text(log))
            for i in range(max(0, len(lines) - 6), len(lines)):  # small-loop(the log's last lines)
                tail += " | " + lines[i]
        return unit + ": no document written (its process failed or was stopped; " + log + ")" + tail
    var text = read_text(doc)
    var at = text.rfind("\"status\"")  # the root's, written after its cases
    require(at >= 0, unit + ": the document " + doc + " holds no status")
    var verdict = String(text[byte=at:min(at + 24, text.byte_length())])
    if verdict.find("PASS") >= 0:
        return String("")
    var why = unit + ": FAIL (" + doc + ")"
    var words: List[String] = ["\"DIFFER\"", "\"REFUSED\""]
    for w in range(2):  # small-loop(two failing verdicts)
        var n = 0
        var from_at = 0
        while True:  # small-loop(the document's cases)
            var hit = text.find(words[w], from_at)
            if hit < 0:
                break
            n += 1
            from_at = hit + 1
        if n > 0:
            why += "; " + String(n) + " cases " + words[w]
    # the failing cases by name with the core's words (the first five), so the check's log says which and why
    var failing: List[String] = ["DIFFER", "REFUSED"]
    var named = _case_lines(text, failing, 5, False)
    for i in range(len(named)):  # small-loop(five at most)
        why += "\n        " + named[i]
    return why^


struct Parts(Movable):
    """The in-process parts to start (module note THE PARTS): each one's name, document, log and command, dealt into
    the ones that run side by side and the ones that run alone (PARALLEL PLAN)."""
    var directory: String
    var units: List[String]
    var docs: List[String]
    var logs: List[String]
    var shared: List[String]
    var alone: List[String]

    def __init__(out self, directory: String):
        self.directory = directory.copy()
        self.units = List[String]()
        self.docs = List[String]()
        self.logs = List[String]()
        self.shared = List[String]()
        self.alone = List[String]()

    def add(mut self, name: String, devices: String, part: Int, optimizer_devices: Int, side_by_side: Bool):
        var doc = self.directory + "/" + name + ".json"
        var log = self.directory + "/" + name + ".log"
        var cmd = _child(doc, log, devices + " " + String(part), String(""), optimizer_devices)
        self.units.append(name.copy())
        self.docs.append(doc^)
        self.logs.append(log^)
        if side_by_side:
            self.shared.append(cmd^)
        else:
            self.alone.append(cmd^)


def check_multi_gpu() raises:
    """Every part (module note THE PARTS) on this machine's N; each document PASS; the NOT ASSERTED line when N < 2."""
    var directory = scratch_dir(String("release-multi-gpu"))
    var passed = False  # the scratch directory is removed only when every part passed (`_keep` otherwise)
    try:
        var n = _probe_gpus(directory)
        var gpu_column = not column_is_cpu()
        print("release multi-gpu: " + String(n) + " device(s) on this machine, processes " + String(MGPU_PROCESSES))
        if n < 2:
            print("NOT ASSERTED on this build: the device counts above 1 and one GPU per worker (this machine shows "
                  + String(n) + " device(s)); the release accepts this, the cross-vendor test is "
                  + "tools/ops/cross_vendor_once.sh, once")
        var parts = Parts(directory)
        parts.add(String("devices"), String(n), MGPU_PART_DEVICES, 0, n == 1)
        parts.add(String("profiles"), String(n), MGPU_PART_PROFILES, 0, True)
        for k in range(1, n + 1):  # small-loop(the optimizer's device counts: N)
            parts.add(String("optimizer_") + String(k), String(k), MGPU_PART_OPTIMIZER, k, k == 1)
        _together(parts.shared)
        for i in range(len(parts.alone)):  # small-loop(the parts that use every GPU: one at a time)
            _ = _shell(parts.alone[i])
        var units = parts.units.copy()
        var docs = parts.docs.copy()
        var logs = parts.logs.copy()
        # processes_os: per joined lane the Coordinator and the workers together, then the compare
        var doc = directory + "/processes_os.json"
        var placement = String("cpu")
        var worker_device = List[Int](length=MGPU_PROCESSES, fill=0)
        if gpu_column:
            if n >= MGPU_PROCESSES:
                placement = String("one-gpu-per-worker")
                for t in range(MGPU_PROCESSES):  # small-loop(the workers)
                    worker_device[t] = t
            else:
                placement = String("shared-gpu-0-of-") + String(n)
        for which in range(MGPU_JOINED_CASES):  # small-loop(the joined lanes: two, one after another)
            var port = _free_port()
            var group = List[String]()
            var role_log = directory + "/processes_os." + String(which)
            group.append(_child(doc, role_log + ".coordinator.log", String(""), String("coordinator case=") + String(which)
                                + " port=" + String(port) + " workers=" + String(MGPU_PROCESSES), 0))
            for t in range(MGPU_PROCESSES):  # small-loop(the workers)
                group.append(_child(doc, role_log + ".worker-" + String(t) + ".log", String(""),
                                    String("worker case=") + String(which) + " port=" + String(port) + " worker="
                                    + String(t) + " workers=" + String(MGPU_PROCESSES) + " device="
                                    + String(worker_device[t]), 0))
            _together(group)
        _ = _shell(_child(doc, directory + "/processes_os.log", String(""), String("compare workers=")
                          + String(MGPU_PROCESSES) + " placement=" + placement, 0))
        units.append(String("processes_os"))
        docs.append(doc.copy())
        logs.append(directory + "/processes_os.log")
        var problems = String("")
        var absent = String("")
        var skipped: List[String] = ["SKIPPED"]
        for i in range(len(units)):  # small-loop(the parts)
            var why = _status(docs[i], units[i], logs[i])
            if why.byte_length() > 0:
                problems += "\n      " + why
            else:
                print("release multi-gpu: " + units[i] + " PASS")
            if _shell("test -s " + _quoted(docs[i])) == 0:
                # THE CASES THIS LIBRARY'S COLUMN CANNOT RUN (the core's SKIPPED cases: a gpu_only lane on the CPU
                # column; a profile's NOT_ON_COLUMN cases), by what the library is, never by name: said as NOT ASSERTED
                var found = _case_lines(read_text(docs[i]), skipped, 20, True)
                for k in range(len(found)):  # small-loop(a few cases)
                    if absent.byte_length() > 0:
                        absent += "; "
                    absent += units[i] + " " + found[k]
        if absent.byte_length() > 0:
            print("NOT ASSERTED on this build: the cases this library's column cannot run (" + absent + ")")
        if problems.byte_length() > 0:
            problems += "\n      " + _keep(directory)
        else:
            passed = True
        require(problems.byte_length() == 0, "multi-GPU parts failed:" + problems)
    finally:
        if passed:
            drop_dir(directory)


def run_checks() raises:
    check_multi_gpu()
