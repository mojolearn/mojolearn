# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE OLD VERIFY COMMANDS IN CORE, ONE C FUNCTION TABLE (lane core-verify-commands, 2026-12-07; Andrew: "everything
behind the C interface"): table mojolearn.verify_commands.v1, routed by core/function_rows_verify_commands.mojo, one
public function per old `python -m mojolearn` verify subcommand that was not yet in core
(docs/plans/NOT_IN_CORE_2026-12-07.md rows 40-52), each reached by every adapter through the generic C function call
(core/function_call.mojo) and its schema core/schema/functions/verify_commands.json:

  op  function                    old command                                         body
  0   verify_lanes                verify --lanes --units --quick --repeats --smoke     core/verify_documents.mojo
                                  --slowest (lane w644: i12)
  1   verify_tamper_test          verify --tamper-test                                core/verify_documents.mojo
  2   verify_cross_check          verify --cross-check                                core/verify_documents.mojo
  3   verify_compare              verify --compare (+ commitments)                    core/verify_documents.mojo
  4   verify_commitment           verify --commitment                                 core/verify_documents.mojo
  5   verify_challenge            verify --challenge --challenge-from                 core/verify_documents.mojo
  6   verify_report               verify --report (the ledger)                        core/verify_documents.mojo
  7   verify_env                  env                                                 core/verify_documents.mojo
  8   verify_check_fixture        check-fixture                                       core/verify_documents.mojo
  9   verify_install_reference    install-reference                                   core/verify_documents.mojo
  10  verify_identity             identity                                            core/verify_documents.mojo
  11  verify_generation           verify-generation                                   core/verify_lm_capture.mojo
  12  verify_causal_lm            verify-causal-lm                                    core/verify_lm_capture.mojo
  13  verify_graph                verify-graph                                        core/verify_profiles.mojo
  14  verify_distributed_program  verify-distributed-program                          core/verify_profiles.mojo
  15  verify_partitioned_program  verify-partitioned-program                          core/verify_profiles.mojo
  16  conformance_export          conformance export                                  core/verify_conformance.mojo
  17  conformance_validate        conformance validate                                core/verify_conformance.mojo
  18  conformance_diff            conformance diff                                    core/verify_conformance.mojo
  19  verify_show_paths           verify --show-paths [LANE] / --from DOC             core/verify_documents.mojo

Each answers ONE JSON text (the form of verify_recipe's): {"lines": the old command's printed lines, "exit": its exit
code, "report": its report or null}; an adapter's CLI prints the lines and exits with the code (the WIRING's template
form). Every body is the core verify's (core/core_verify.mojo) or the transformer core's (CausalLM): one mechanism.

THE REQUEST (VERIFY_COMMANDS_ADDRESSES 7, VERIFY_COMMANDS_INTS 13, VERIFY_COMMANDS_FLOATS 0; every word borrowed until
return), the same layout for every operation:
  addresses 0 the output bytes, 1 .. 6 the texts t1 .. t6 (lent, not NUL-ended; 0: None)
  ints      0 the output capacity, 1 .. 6 the texts' lengths, 7 .. 12 the integer words i7 .. i12
Which parameter is which word is each function's schema entry ("texts" and "pack"); the table above's bodies read them
in `_run` below.

CARE: verification tools, once per call; nothing here is in a loop of the product. No state is kept.
"""
from std.memory import unsafe_memcpy
from core.device_work_lock import DeviceWorkHold, device_work_at
from core.member_route_rule import MEMBER_ROUTE_VENDOR
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.native_string import unsafe_string_from_utf8_cstr
from core.verify_documents import (
    verify_lanes, verify_tamper_test, verify_cross_check, verify_compare, verify_commitment, verify_challenge,
    verify_report, verify_env, verify_check_fixture, verify_install_reference, verify_identity, verify_show_paths,
)
# lane split-build round 2: through core/seam_lm_verify.mojo (inlined direct calls in the single library; the language
# unit's entry in a split build)
from core.seam_lm_verify import seam_verify_generation, seam_verify_causal_lm
from core.verify_profiles import verify_graph, verify_program_profile
from core.verify_conformance import conformance_export, conformance_validate, conformance_diff

comptime VERIFY_COMMANDS_ABI = "mojolearn.verify_commands.v1"
comptime VERIFY_COMMANDS_OPERATION_COUNT = 20
comptime VERIFY_COMMANDS_ADDRESSES = 7
comptime VERIFY_COMMANDS_INTS = 13
comptime VERIFY_COMMANDS_FLOATS = 0
#: The operation list (code, public name, the float word's parameter) in the machine-read form every function entry
#: uses (`<STEM>_OPERATIONS = "code name param;..."`, one line; hand-numbers 2026-12-08: it was a multi-line
#: `VERIFY_COMMANDS_OPERATIONS_TEXT` no reader parsed, so the table's codes were read from the word counts beside the
#: count; no code changed, the count 19 was right).
comptime VERIFY_COMMANDS_OPERATIONS = "0 verification.lanes -;1 verification.tamper_test -;2 verification.cross_check -;3 verification.compare -;4 verification.commitment -;5 verification.challenge -;6 verification.report -;7 verification.env -;8 verification.check_fixture -;9 verification.install_reference -;10 verification.identity -;11 verification.generation -;12 verification.causal_lm -;13 verification.graph -;14 verification.distributed_program -;15 verification.partitioned_program -;16 conformance_export -;17 conformance_validate -;18 conformance_diff -;19 verification.show_paths -"

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]


def _text_at(address: Int, length: Int) -> String:
    """A lent TEXT's bytes as a String (copied once; the caller's bytes are not NUL-ended); "" for none."""
    if address == 0 or length <= 0:
        return String("")
    var bytes = List[UInt8](length=length + 1, fill=0)
    var src = _U8P(unsafe_from_address=address)
    for i in range(length):  # small-loop(the bytes of one text value, once per call)
        bytes[i] = src[unsafe_offset=i]
    var text = unsafe_string_from_utf8_cstr(bytes.unsafe_ptr())
    _ = bytes
    return text^


def _run(operation: Int, a: _IntP, q: _IntP) raises -> String:
    """Operation `operation` with its texts t1 .. t6 and integer words i7 .. i12 (module note)."""
    var t1 = _text_at(a[unsafe_offset=1], q[unsafe_offset=1])
    var t2 = _text_at(a[unsafe_offset=2], q[unsafe_offset=2])
    var t3 = _text_at(a[unsafe_offset=3], q[unsafe_offset=3])
    var t4 = _text_at(a[unsafe_offset=4], q[unsafe_offset=4])
    var t5 = _text_at(a[unsafe_offset=5], q[unsafe_offset=5])
    var t6 = _text_at(a[unsafe_offset=6], q[unsafe_offset=6])
    var i7 = q[unsafe_offset=7]
    var i8 = q[unsafe_offset=8]
    var i9 = q[unsafe_offset=9]
    var i10 = q[unsafe_offset=10]
    var i11 = q[unsafe_offset=11]
    var as_json = i11 != 0
    if operation == 0:
        # lane w644: i12 is `slowest` (verify --slowest K: the K slowest tests listed; schema "pack" int 12)
        return verify_lanes(t1, t2, i7 != 0, i8 if i8 > 0 else 1, i9 != 0, i10 != 0, t3, as_json, t4, q[unsafe_offset=12])
    if operation == 1:
        return verify_tamper_test(t1, as_json)
    if operation == 2:
        return verify_cross_check(t1, t2, t3, as_json)
    if operation == 3:
        return verify_compare(t1, t2, t3, t4, t5, t6, as_json)
    if operation == 4:
        return verify_commitment(t1)
    if operation == 5:
        return verify_challenge(t1, t2, t3)
    if operation == 6:
        return verify_report(as_json)
    if operation == 7:
        return verify_env(as_json)
    if operation == 8:
        return verify_check_fixture(t1, as_json)
    if operation == 9:
        return verify_install_reference(t1, t2, t3)
    if operation == 10:
        return verify_identity(t1, t2, i8 if i8 > 0 else 1, i9 != 0, as_json)
    if operation == 11 or operation == 12:
        # these two generate tokens through the model's own body, not through a public call, so they take the device-work
        # lock here (core/function_rows_verify_commands.mojo `runs_calls`: this table's functions hold none)
        var hold = DeviceWorkHold(device_work_at(MEMBER_ROUTE_VENDOR))
        var answer = (seam_verify_generation(t1, t2, t3) if operation == 11
                      else seam_verify_causal_lm(t1, t2, t3, t4, t5))
        hold.give()
        return answer^
    if operation == 13:
        return verify_graph(t1, t2, t3, as_json)
    if operation == 14:
        return verify_program_profile(String("distributed"), t1, t2)
    if operation == 15:
        return verify_program_profile(String("partitioned"), t1, t2)
    if operation == 16:
        return conformance_export(t1, t2, i7 != 0)
    if operation == 17:
        return conformance_validate(t1, t2)
    if operation == 18:
        return conformance_diff(t1, t2, i7 != 0, i8 != 0)
    if operation == 19:
        return verify_show_paths(t1, t2, t3, as_json)
    raise Error("RuntimeError: unknown verify_commands operation " + String(operation))


def verify_commands_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != VERIFY_COMMANDS_ADDRESSES or np != VERIFY_COMMANDS_INTS or nf != VERIFY_COMMANDS_FLOATS or not aa
                or not pp or not result):
            raise Error("RuntimeError: verify_commands entry: the request layout differs")
        var a = _IntP(unsafe_from_address=aa)
        var q = _IntP(unsafe_from_address=pp)
        var text = _run(operation, a, q)
        var bytes = text.as_bytes()
        var length = len(bytes)
        if not a[unsafe_offset=0] or q[unsafe_offset=0] < length:
            raise Error("RuntimeError: verify_commands entry: the answer has " + String(length)
                + " bytes, the buffer holds " + String(q[unsafe_offset=0]))
        var dst = _U8P(unsafe_from_address=a[unsafe_offset=0])
        var src = _U8P(unsafe_from_address=Int(bytes.unsafe_ptr()))
        unsafe_memcpy(dest=dst, src=src, count=length)
        _ = bytes
        _ = text
        _IntP(unsafe_from_address=result)[] = length
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
