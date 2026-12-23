# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native checks of lane dev-cpu (2026-12-09; decided item 8: device='cpu' asked of a GPU library is served): the words
and the decisions the C root forwards by (core/column_forward.mojo, core/member_route_rule.mojo).

  - THE ROUTE'S WORDS: on the CPU column device='cpu' is served ("") and device='gpu' is refused in
    DEVICE_GPU_ABSENT_TEXT (unchanged); on a GPU column device='cpu' answers MEMBER_ROUTE_CPU_FORWARD_TEXT, which holds
    MEMBER_ROUTE_CPU_FORWARD_MARK (the words the C root catches to forward: the two constants must agree, or a GPU
    library would refuse device='cpu' again).
  - THE OWNER: a library never forwards its own states (`column_forward_owned(MEMBER_STATE_LIBRARY)` is False on
    every column); a GPU library forwards exactly the CPU column's states; the CPU library forwards nothing.
  - THE NAMED DEVICE: a call's named values asking device='cpu' are seen by a GPU library only
    (`column_forward_named_cpu`); 'gpu', another key and positional values are not.
  - A forwarded entry number out of range is refused in words, before any library is opened.
  - THE IDENTICAL TARGET (lane dev-cpu-audit): a fast GPU library forwards its column's identical library's states
    there, and its route's numeric_mode='identical' words carry MEMBER_ROUTE_IDENTICAL_FORWARD_MARK.

The forward itself (two libraries in one process, the state made by the CPU library and called through the GPU one)
is the C smoke's to show on a box with both libraries installed side by side (RUN OWED, the orchestrator's): a native
check binary has no CPU library beside it. Light: a few single calls; nothing to split.
"""
from std.testing import TestSuite
from core.device_route import DEVICE_CPU, DEVICE_GPU, DEVICE_INSTALL, DEVICE_GPU_ABSENT_TEXT
from core.member_route_rule import (
    MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_CPU_FORWARD_TEXT, MEMBER_ROUTE_CPU_FORWARD_MARK,
    member_route_device_refusal,
)
from core.member_route_rule import (
    MEMBER_ROUTE_MODE, MEMBER_ROUTE_IDENTICAL_ELSEWHERE_TEXT, MEMBER_ROUTE_IDENTICAL_FORWARD_MARK,
    member_route_mode_refusal,
)
from core.member_state_table import MEMBER_STATE_LIBRARY
from core.column_forward import (
    COLUMN_FORWARD_CPU_LIBRARY, COLUMN_FORWARD_SLOTS, column_forward_owned, column_forward_named_cpu,
    column_forward_entry, column_metal_device_refusal, column_metal_cpu_only,
)
from core.column_forward import (
    COLUMN_FORWARD_IDENTICAL_LIBRARY, COLUMN_FORWARD_CPU, COLUMN_FORWARD_IDENTICAL, column_forward_target,
)
from checks.native_tests.testsuite_cases import require as _require


def _c(text: String) -> List[UInt8]:
    """`text` as NUL-ended bytes (a C string the scan reads)."""
    var bytes = List[UInt8]()
    var raw = text.as_bytes()
    for i in range(len(raw)):  # small-loop(the bytes of one short key)
        bytes.append(raw[i])
    bytes.append(UInt8(0))
    return bytes^


def test_marker_inside_text() raises:
    _require(String(MEMBER_ROUTE_CPU_FORWARD_TEXT).find(String(MEMBER_ROUTE_CPU_FORWARD_MARK)) >= 0,
             "the C root's forward marker is part of the route's words")
    _require(String(MEMBER_ROUTE_CPU_FORWARD_TEXT).startswith("ValueError: "), "a ValueError, as every device word")


def test_route_device_words() raises:
    var cpu = member_route_device_refusal(DEVICE_CPU)
    var gpu = member_route_device_refusal(DEVICE_GPU)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _require(cpu.byte_length() == 0, "the CPU column serves device='cpu': " + cpu)
        _require(gpu == String(DEVICE_GPU_ABSENT_TEXT), "the CPU column refuses device='gpu': " + gpu)
    else:
        _require(cpu.find(String(MEMBER_ROUTE_CPU_FORWARD_MARK)) >= 0,
                 "a GPU column's route answers device='cpu' with the forward words: " + cpu)
        _require(gpu.byte_length() == 0, "a GPU column serves device='gpu': " + gpu)


def test_owner() raises:
    _require(not column_forward_owned(MEMBER_STATE_LIBRARY), "a library never forwards its own states")
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _require(MEMBER_STATE_LIBRARY == COLUMN_FORWARD_CPU_LIBRARY, "the CPU library's word is the forward word")
        _require(not column_forward_owned(COLUMN_FORWARD_CPU_LIBRARY), "the CPU library forwards nothing")
    else:
        _require(column_forward_owned(COLUMN_FORWARD_CPU_LIBRARY), "a GPU library forwards a CPU state")
        _require(not column_forward_owned(-1), "an unknown word is not forwarded")


def test_identical_target() raises:
    """Lane dev-cpu-audit (MODE forwarding): a fast GPU library forwards a state of its column's identical library
    there, and its route answers numeric_mode='identical' in words that carry the C root's mark; every other library
    never forwards to an identical library."""
    _require(String(MEMBER_ROUTE_IDENTICAL_ELSEWHERE_TEXT).find(String(MEMBER_ROUTE_IDENTICAL_FORWARD_MARK)) >= 0,
             "the C root's identical marker is part of the route's words")
    _require(column_forward_target(COLUMN_FORWARD_CPU_LIBRARY) == COLUMN_FORWARD_CPU, "a CPU state goes to the CPU")
    comptime if not MEMBER_ROUTE_COLUMN_HOST and MEMBER_ROUTE_MODE == 0:
        _require(column_forward_owned(COLUMN_FORWARD_IDENTICAL_LIBRARY), "a fast library forwards an identical state")
        _require(column_forward_target(COLUMN_FORWARD_IDENTICAL_LIBRARY) == COLUMN_FORWARD_IDENTICAL,
                 "an identical state goes to the identical library")
        _require(member_route_mode_refusal(1).find(String(MEMBER_ROUTE_IDENTICAL_FORWARD_MARK)) >= 0,
                 "a fast library's route answers 'identical' with the forward words")
    else:
        _require(member_route_mode_refusal(1).byte_length() == 0, "an identical library serves 'identical'")


def test_named_device() raises:
    var k_n = _c(String("n_estimators"))
    var k_device = _c(String("device"))
    var t_cpu = _c(String("cpu"))
    var t_gpu = _c(String("gpu"))
    var keys: List[Int] = [Int(k_n.unsafe_ptr()), Int(k_device.unsafe_ptr())]
    var kinds: List[Int64] = [Int64(0), Int64(3)]  # INT, TEXT
    var cpu_texts: List[Int] = [0, Int(t_cpu.unsafe_ptr())]
    var gpu_texts: List[Int] = [0, Int(t_gpu.unsafe_ptr())]
    var asks_cpu = column_forward_named_cpu(2, Int(keys.unsafe_ptr()), Int(kinds.unsafe_ptr()),
                                            Int(cpu_texts.unsafe_ptr()))
    var asks_gpu = column_forward_named_cpu(2, Int(keys.unsafe_ptr()), Int(kinds.unsafe_ptr()),
                                            Int(gpu_texts.unsafe_ptr()))
    var positional = column_forward_named_cpu(2, 0, Int(kinds.unsafe_ptr()), Int(cpu_texts.unsafe_ptr()))
    _ = k_n
    _ = k_device
    _ = t_cpu
    _ = t_gpu
    _ = keys
    _ = kinds
    _ = cpu_texts
    _ = gpu_texts
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        _require(not asks_cpu, "the CPU library never forwards a named device")
    else:
        _require(asks_cpu, "a GPU library sees device='cpu' among the named values")
    _require(not asks_gpu, "device='gpu' is not forwarded")
    _require(not positional, "positional values (keys NULL) are not scanned")


def test_metal_question() raises:
    """Audit w704a: every library but a Metal one answers the Metal question with no refusal; so does a Metal check
    program, which has no library choice beside it to ask. device='cpu' is never refused by it: the route's own words
    forward it. (A Metal library that cannot run: tools/ops/install_checks.sh `unit_cpp`, the linked C++ program over
    libraries whose start check says no.)"""
    var devices: List[Int] = [DEVICE_INSTALL, DEVICE_CPU, DEVICE_GPU]
    for k in range(len(devices)):  # small-loop(the three device requests)
        var words = column_metal_device_refusal(devices[k], MEMBER_ROUTE_MODE)
        _require(words.byte_length() == 0, "no refusal where Metal is not refused: " + words)
    _require(not column_metal_cpu_only(), "the library serves its own column")


def test_entry_number_refused() raises:
    var refused = String("")
    try:
        _ = column_forward_entry(COLUMN_FORWARD_SLOTS, "mojolearn_member_new", 0)
    except problem:
        refused = String(problem)
    _require(refused.find("no forwarded entry") >= 0, "an entry number out of range is refused: " + refused)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
