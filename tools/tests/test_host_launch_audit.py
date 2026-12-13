"""Tooling tests for tools/host_launch_audit.py (HOSTGUARD): the 2026-12-03/04 host column cases fail, their fixes
pass; the 2026-12-13 case (capi/split/unit_nnrt.mojo at 1b16fb26e7 named the byte-LM schedule entries on every
column, reaching device launches through struct methods; box job cpc1-0002) fails, its fix (59c578b6e8) passes.
Pure Python; nothing is compiled."""
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import host_launch_audit as hg  # noqa: E402
import mojo_lastuse_audit as lu  # noqa: E402

GUARD = '''
comptime CPU_COLUMN_BUILD = is_defined["MOJOLEARN_COLUMN_CPU"]()
comptime DEVICE_ARM = SOME_SWITCH and not is_defined["MOJOLEARN_COLUMN_CPU"]()
'''
DEVICE = '''
def run_device(addr: Int, n: Int) raises:
    var ctx = DeviceContext()
    ctx.enqueue_function[k_init](addr, grid_dim=1, block_dim=1)
'''


def failing(check, extra=None):
    files = [("g.mojo", GUARD), ("fam/device.mojo", DEVICE), ("fam/checks/c.mojo", check)] + (extra or [])
    return sorted((f["path"], f["function"]) for f in hg.audit_files(files, workers=1))


# The 2026-12-13 case, trimmed to the statements on the chain (the real files: src/capi/split/unit_nnrt.mojo,
# src/training/byte_lm_door_run.mojo, byte_lm_parallel.mojo, byte_lm.mojo, src/core/device_scan.mojo). The launch is
# reached only through a named value (`return byte_lm_schedule_v1`), a field of a typed parameter
# (`session.replica.open`), a type alias (`ByteParallelTrainer`), a constructor (`ByteTrainer(...)`), `self.` and a
# typed parameter's method (`scan.first_nonfinite`).
NNRT_DEPS = [
    ("core/member_route_rule.mojo", '''
comptime MEMBER_ROUTE_COLUMN_HOST = is_defined["MOJOLEARN_COLUMN_CPU"]()
'''),
    ("core/device_scan.mojo", '''
struct DeviceScanScratch(Movable):
    var part: DeviceBuffer[DType.int32]

    def __init__(out self, ctx: DeviceContext) raises:
        self.part = ctx.enqueue_create_buffer[DType.int32](SCAN_BLOCKS)
        ctx.synchronize()

    def first_nonfinite(
        mut self,
        ctx: DeviceContext,
        mut buf: DeviceBuffer[DType.float32],
        n: Int,
    ) raises -> Int:
        """`device_first_nonfinite` through this scratch."""
        if n <= 0:
            return -1
        var blocks = _scan_blocks(n)
        ctx.enqueue_function[nonfinite_partial_kernel](
            self.part.unsafe_ptr(),
            buf.unsafe_ptr(),
            Int32(n),
            grid_dim=(blocks, 1, 1),
            block_dim=(SCAN_TPB, 1, 1),
        )
        return self._finish(ctx, blocks)
'''),
    ("training/byte_lm.mojo", '''
from core.device_scan import DeviceScanScratch, device_first_token_oob


def _require_device_finite(ctx: DeviceContext, mut scan: DeviceScanScratch,
                           mut buf: DeviceBuffer[DType.float32], n: Int, name: String) raises:
    var bad = scan.first_nonfinite(ctx, buf, n)
    if bad >= 0:
        raise Error("byte LM: nonfinite " + name + " at " + String(bad))


struct ByteTrainer(Movable):
    """Owned device state."""
    var config: ByteConfig
    var scan: DeviceScanScratch
    var param: DeviceBuffer[DType.float32]

    def __init__(out self, ctx: DeviceContext, initial_params: List[Float32],
                 config: ByteConfig = ByteConfig()) raises:
        self.config = config.copy()
        self.scan = DeviceScanScratch(ctx)
        self.param = ctx.enqueue_create_buffer[DType.float32](config.n_total())
        ctx.synchronize()
        self.validate_device_state(ctx, 0)

    def validate_device_state(mut self, ctx: DeviceContext, completed: Int) raises:
        _require_device_finite(ctx, self.scan, self.param, self.config.n_total(), "parameters")
'''),
    ("training/byte_lm_parallel.mojo", '''
from training.byte_lm import (
    ByteTrainer, byte_gradient_device, _require_device_finite,
)

comptime ByteParallelTrainer = ByteParallelTrainerTier[GLOBAL_NUMERIC_MODE]


struct ByteParallelTrainerTier[MODE: Int](Movable, Writable):
    var contexts: List[DeviceContext]
    var trainers: List[ByteTrainer]

    def __init__(out self):
        self.contexts = List[DeviceContext]()
        self.trainers = List[ByteTrainer]()

    def open(mut self, devices: List[Int], shards: Int, p: List[Float32], shape: ByteConfig) raises:
        try:
            var caller = driver_caller_device()
            for i in range(len(devices)):  # small-loop(devices)
                self.contexts.append(driver_keyed_ctx[_BYTE_VALIDATE_CTX](caller, devices[i]))
                self.trainers.append(ByteTrainer(self.contexts[i], p,
                    shape))
        except error:
            self.close()
            raise error
'''),
    ("training/byte_lm_door_run.mojo", '''
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from training.byte_lm_parallel import ByteParallelTrainer

comptime ByteScheduleSession = ByteScheduleSessionTier[GLOBAL_NUMERIC_MODE]


struct ByteScheduleSessionTier[MODE: Int](Movable, Writable):
    var magic: Int
    var kind: Int
    var replica: ByteParallelTrainer

    def __init__(out self, kind: Int):
        self.magic = BYTE_SCHEDULE_MAGIC
        self.kind = kind
        self.replica = ByteParallelTrainer()


def _byte_schedule_open(mut session: ByteScheduleSession, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    var shape = ByteConfig(p[5], p[6])
    var params = _read_f32(a[1], shape.n_total())
    if session.kind == BYTE_SCHEDULE_REPLICA:
        session.replica.open(device_ids, shards, params, shape)
    return p[0]


def byte_lm_schedule_operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    var session = _byte_schedule_session(a[0])
    if op == BYTE_SCHEDULE_OPEN:
        return _byte_schedule_open(session[], a, p, f)
    raise Error("byte LM schedule: unknown operation")


def byte_lm_schedule_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                        result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        var f = List[Float64]()
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[0] = byte_lm_schedule_operation(op, a, p, f)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def byte_lm_schedule_cell_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                             result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        var made = alloc[ByteScheduleSession](1)
        made.unsafe_write(ByteScheduleSession(MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)[0]))
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[0] = Int(made)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def byte_lm_schedule_session_release_v1(address: Int) abi("C") -> NoneType:
    if address == 0:
        return
    var session = MutPointer[ByteScheduleSession, MutUntrackedOrigin](unsafe_from_address=address)
    session.destroy_pointee()
    session.free()
'''),
    ("sequence/model_host_dispatch.mojo", '''
def model_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    return host_model_run(op, aa, na)
'''),
    ("sequence/model_device_dispatch.mojo", '''
from fam.device import run_device


def model_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                    result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    run_device(aa, na)
    return 0
'''),
]

NNRT_1B16 = '''
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.seam_ids_nnrt import NNRT_ENTRY_BYTE_LM_SCHEDULE, NNRT_ENTRY_BYTE_LM_SCHEDULE_CELL
from training.byte_lm_door_run import byte_lm_schedule_v1, byte_lm_schedule_cell_v1
# the session's release (one C function, not a descriptor entry: its
# own seam: core/byte_lm_schedule_cell_words.mojo); asked once per trainer construction, called once per trainer free
from core.seam_ids_nnrt import SEAM_NNRT_BYTE_SCHEDULE_RELEASE
from core.byte_lm_schedule_cell_words import ByteScheduleRelease
from training.byte_lm_door_run import byte_lm_schedule_session_release_v1
from sequence.model_host_dispatch import model_native_v1 as _seq_model_host_v1
from sequence.model_device_dispatch import model_native_v1 as _seq_model_device_v1


def _address_of(entry: NativeDescriptorCall) -> Int:
    """The code address of a thin C entry (core/split_unit.mojo `_split_locate`'s form)."""
    var held = entry
    var address = UnsafePointer(to=held).bitcast[Int]()[]
    _ = held
    return address


def _release_address_of(entry: ByteScheduleRelease) -> Int:
    var held = entry
    var address = UnsafePointer(to=held).bitcast[Int]()[]
    _ = held
    return address


def _entry(which: Int) raises -> NativeDescriptorCall:
    """Entry `which` (core/seam_ids_nnrt.mojo NNRT_ENTRY_*) on this unit's column."""
    if which == NNRT_ENTRY_SEQ_MODEL:
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            return _seq_model_host_v1
        else:
            return _seq_model_device_v1
    if which == NNRT_ENTRY_BYTE_LM_SCHEDULE:
        return byte_lm_schedule_v1
    if which == NNRT_ENTRY_BYTE_LM_SCHEDULE_CELL:
        return byte_lm_schedule_cell_v1
    raise split_not_here("nnrt", "entry " + String(which))


def _seam(aa: Int, na: Int, pp: Int, np: Int) raises:
    var seam = split_int(pp, np, 0)
    if seam == SEAM_NNRT_ENTRY:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = _address_of(
            _entry(split_int(pp, np, 1)))
    elif seam == SEAM_NNRT_BYTE_SCHEDULE_RELEASE:
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = _release_address_of(
            byte_lm_schedule_session_release_v1)
    else:
        raise split_not_here("nnrt", "seam " + String(seam))
'''

NNRT_59C5 = NNRT_1B16.replace('''    if which == NNRT_ENTRY_BYTE_LM_SCHEDULE:
        return byte_lm_schedule_v1
    if which == NNRT_ENTRY_BYTE_LM_SCHEDULE_CELL:
        return byte_lm_schedule_cell_v1
''', '''    # The cooperative schedule's sessions are GPU byte-LM code: they are named on a GPU column only.
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if which == NNRT_ENTRY_BYTE_LM_SCHEDULE:
            return byte_lm_schedule_v1
        if which == NNRT_ENTRY_BYTE_LM_SCHEDULE_CELL:
            return byte_lm_schedule_cell_v1
''').replace('''        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = _release_address_of(
            byte_lm_schedule_session_release_v1)
''', '''        # a GPU column only (the schedule entries in `_entry` above say why)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            raise split_not_here("nnrt", "seam " + String(seam))
        else:
            MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=split_int(aa, na, 0))[] = _release_address_of(
                byte_lm_schedule_session_release_v1)
''')

NNRT_CHAIN = ("names byte_lm_schedule_v1 -> byte_lm_schedule_operation -> _byte_schedule_open -> "
              "ByteParallelTrainerTier.open -> ByteTrainer.__init__ -> ByteTrainer.validate_device_state -> "
              "_require_device_finite -> DeviceScanScratch.first_nonfinite -> line ")


def nnrt_findings(unit):
    files = [("g.mojo", GUARD), ("fam/device.mojo", DEVICE)] + NNRT_DEPS + [("capi/split/unit_nnrt.mojo", unit)]
    return hg.audit_files(files, workers=1)


def _have(commit):
    return subprocess.run(["git", "cat-file", "-e", commit + "^{commit}"], cwd=str(ROOT),
                          capture_output=True).returncode == 0


class HostGuardTest(unittest.TestCase):

    def test_runtime_if_does_not_guard(self):
        # bayes/checks/sampler_checks.mojo before f90f57dd63: run_case's `if device:` instantiated run_device
        check = '''
from g import CPU_COLUMN_BUILD
from fam.device import run_device

def run_case(device: Bool) raises:
    if device:
        run_device(1, 2)

def check_samplers() raises:
    run_case(False)
    comptime if not CPU_COLUMN_BUILD:
        run_case(True)
'''
        self.assertEqual(failing(check), [("fam/checks/c.mojo", "check_samplers")])
        fixed = check.replace('''    if device:
        run_device(1, 2)''', '''    if device:
        comptime if CPU_COLUMN_BUILD:
            raise Error("no device column on the host column")
        else:
            run_device(1, 2)''')
        self.assertEqual(failing(fixed), [])

    def test_early_return_does_not_guard(self):
        # gemm/neural_dispatch.mojo before 4afe12bc6c: `return` inside `comptime if HOST_COLUMN` leaves the launch
        # after it compiled
        check = '''
from g import CPU_COLUMN_BUILD

def gemm(ctx: DeviceContext) raises:
    comptime if CPU_COLUMN_BUILD:
        host_gemm()
        return
    comptime kern = gemm_kernel[16]
    ctx.enqueue_function[kern](grid_dim=1, block_dim=1)
'''
        self.assertEqual(failing(check), [("fam/checks/c.mojo", "gemm"), ("fam/checks/c.mojo", "gemm")])
        fixed = check.replace('''        return
    comptime kern = gemm_kernel[16]
    ctx.enqueue_function[kern](grid_dim=1, block_dim=1)''', '''    else:
        comptime kern = gemm_kernel[16]
        ctx.enqueue_function[kern](grid_dim=1, block_dim=1)''')
        self.assertEqual(failing(fixed), [])

    def test_device_only_switch_and_parametric_branch_guard(self):
        check = '''
from g import CPU_COLUMN_BUILD, DEVICE_ARM

def scan[E: Exec](ctx: DeviceContext) raises:
    comptime if CPU_COLUMN_BUILD:
        host_scan()
    comptime if DEVICE_ARM:
        ctx.enqueue_function[k](grid_dim=1, block_dim=1)
    comptime if E.IS_DEVICE:
        ctx.enqueue_function[k2](grid_dim=1, block_dim=1)
'''
        self.assertEqual(failing(check), [])

    def test_host_branch_launch_fails(self):
        check = '''
from g import CPU_COLUMN_BUILD

def f(ctx: DeviceContext) raises:
    comptime if CPU_COLUMN_BUILD:
        ctx.enqueue_function[k](grid_dim=1, block_dim=1)
'''
        self.assertEqual(failing(check), [("fam/checks/c.mojo", "f")])

    def test_functions_without_a_guard_are_not_roots(self):
        check = '''
from fam.device import run_device

def device_only() raises:
    run_device(1, 2)
'''
        self.assertEqual(failing(check), [])

    def test_nnrt_schedule_entries_named_on_every_column_fail(self):
        # capi/split/unit_nnrt.mojo at 1b16fb26e7: `_entry` (it names MEMBER_ROUTE_COLUMN_HOST, so the host column
        # compiles it) returned byte_lm_schedule_v1 on every column; the box's Linux CPU build stopped at the device
        # launch the trainer's methods reach (box job cpc1-0002), and the audit had printed HOSTGUARD PASS
        found = nnrt_findings(NNRT_1B16)
        self.assertEqual([(f["path"], f["function"]) for f in found], [("capi/split/unit_nnrt.mojo", "_entry")])
        self.assertTrue(found[0]["statement"].startswith(NNRT_CHAIN), found[0]["statement"])
        self.assertIn("enqueue_function[nonfinite_partial_kernel]", found[0]["statement"])

    def test_nnrt_schedule_entries_on_a_gpu_column_only_pass(self):
        # 59c578b6e8: the schedule entries under `comptime if not MEMBER_ROUTE_COLUMN_HOST`, the release seam in the
        # else of `comptime if MEMBER_ROUTE_COLUMN_HOST`; the host entry imported `as` another name stays host code
        self.assertIn("comptime if not MEMBER_ROUTE_COLUMN_HOST:", NNRT_59C5)
        self.assertEqual(NNRT_59C5.count("comptime if MEMBER_ROUTE_COLUMN_HOST:"), 2)
        self.assertEqual(nnrt_findings(NNRT_59C5), [])

    def test_named_value_counts_like_a_call(self):
        check = '''
from g import CPU_COLUMN_BUILD
from fam.device import run_device

def table(which: Int) raises -> Int:
    comptime if CPU_COLUMN_BUILD:
        pass
    var held = run_device
    return _address_of(held)
'''
        self.assertEqual(failing(check), [("fam/checks/c.mojo", "table")])
        self.assertEqual(failing(check.replace("    var held = run_device\n", "")), [])
        # a compile-time parameter is not a value; a local of the same name is not the def
        self.assertEqual(failing(check.replace("var held = run_device", "var held = pick[run_device]()")), [])
        self.assertEqual(failing(check.replace("which: Int", "which: Int, run_device: Int")), [])

    def test_method_receivers(self):
        lib = ('fam/lib.mojo', '''
from fam.device import run_device

comptime Scan = ScanTier[0]


struct ScanTier[MODE: Int](Movable):
    var n: Int

    def __init__(out self, n: Int):
        self.n = n

    def launch(mut self) raises:
        run_device(self.n, 1)

    def host(self) -> Int:
        return self.n

    def twice(mut self) raises:
        self.launch()


struct Holder(Movable):
    var scan: Scan
    var many: List[Scan]

    def __init__(out self):
        self.scan = Scan(1)
        self.many = List[Scan]()


struct Two(Movable):
    var n: Int

    def go(self) raises:
        run_device(1, 2)

    def go(self, n: Int) raises:
        pass
''')
        base = '''
from g import CPU_COLUMN_BUILD
from fam.lib import Scan, ScanTier, Holder, Two

def f(h: Holder, t: Two) raises:
    comptime if CPU_COLUMN_BUILD:
        pass
    BODY
'''
        cases = {
            "h.scan.launch()": True,  # typed parameter, declared field, alias
            "var s = Scan(3)\n    s.twice()": True,  # constructed local, `self.` method
            "var s: Scan = make()\n    s.launch()": True,  # declared local
            "ScanTier[0].launch(Scan(1))": True,  # a parameterized type's method
            "h.scan.host()": False,
            "h.many[0].launch()": False,  # a subscript: the element type is not read
            "ref r = h.scan\n    r.launch()": False,  # `ref` receiver: not read
            "t.go()": False,  # overloaded: not followed
            "var s = Scan(3)": False,  # the constructor has no launch
        }
        for body, fails in cases.items():
            got = failing(base.replace("BODY", body), [lib])
            self.assertEqual(got, [("fam/checks/c.mojo", "f")] if fails else [], body)

    def test_method_findings_are_named_struct_dot_method(self):
        check = '''
from g import CPU_COLUMN_BUILD
from fam.device import run_device

struct Box(Movable):
    var n: Int

    def run(self) raises:
        comptime if CPU_COLUMN_BUILD:
            pass
        run_device(self.n, 1)

def run(n: Int) raises:
    pass

def caller() raises:
    comptime if CPU_COLUMN_BUILD:
        pass
    run(1)
'''
        # a free call `run(...)` is the free function, never the method of the same name
        self.assertEqual(failing(check), [("fam/checks/c.mojo", "Box.run")])

    def test_nnrt_at_its_commits(self):
        # the real files: the audit over 1b16fb26e7's tree fails unit_nnrt.mojo's `_entry` with the chain to a
        # device launch; over 59c578b6e8's tree unit_nnrt.mojo has no finding
        bad, good = "1b16fb26e7", "59c578b6e8"
        if not (_have(bad) and _have(good)):
            self.skipTest("commits not in this clone")
        unit = "capi/split/unit_nnrt.mojo"
        found = [f for f in hg.audit_files(lu.read_files(ROOT, bad)) if f["path"] == unit]
        self.assertEqual({f["function"] for f in found}, {"_entry"}, found)
        named = [f for f in found if f["statement"].startswith("names byte_lm_schedule_v1 -> ")]
        self.assertTrue(named and "enqueue_function" in named[0]["statement"], found)
        self.assertEqual([f for f in hg.audit_files(lu.read_files(ROOT, good)) if f["path"] == unit], [])

    def test_tree_passes(self):
        lines = []
        self.assertEqual(hg.audit(ROOT, None, out=lines.append), 0, lines[-5:])


if __name__ == "__main__":
    unittest.main()
