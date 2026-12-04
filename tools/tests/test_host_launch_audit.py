"""Tooling tests for tools/host_launch_audit.py (HOSTGUARD): the 2026-12-03/04 host column cases fail, their fixes
pass. Pure Python; nothing is compiled."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import host_launch_audit as hg  # noqa: E402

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

    def test_tree_passes(self):
        lines = []
        self.assertEqual(hg.audit(ROOT, None, out=lines.append), 0, lines[-5:])


if __name__ == "__main__":
    unittest.main()
