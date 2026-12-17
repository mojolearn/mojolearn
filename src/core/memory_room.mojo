# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Whether this machine can hold an allocation whose size a file names and its bytes do not bound.

A format may mean any size (an HDF5 dataset filled from its dataspace, an ONNX integer Range), so there is no quota; but a failed
List allocation aborts the process, and a system that hands memory out lazily gives an impossible size and kills the process
when it is written. So: no more than the machine's physical memory, and the allocator must grant it now (one malloc and
free). Asked once per such allocation, right before it. Serial: three system calls."""
from std.ffi import c_int, c_size_t, external_call
from std.sys.info import CompilationTarget


def memory_room(nbytes: Int) -> Bool:
    """True when `nbytes` fit the machine's physical memory and the allocator grants them. A negative size is False."""
    if nbytes < 0:
        return False
    # sysconf's names: _SC_PHYS_PAGES, _SC_PAGESIZE (macOS 200, 29; Linux 85, 30)
    var pages = 0
    var page = 0
    comptime if CompilationTarget.is_macos():
        pages = external_call["sysconf", Int](c_int(200))
        page = external_call["sysconf", Int](c_int(29))
    else:
        pages = external_call["sysconf", Int](c_int(85))
        page = external_call["sysconf", Int](c_int(30))
    if pages > 0 and page > 0 and nbytes // page >= pages:
        return False
    var raw = external_call["malloc", Optional[MutPointer[UInt8, MutUntrackedOrigin]]](c_size_t(max(nbytes, 1)))
    if not raw:
        return False
    external_call["free", NoneType](raw.value())
    return True
