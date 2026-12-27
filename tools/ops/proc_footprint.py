# SPDX-License-Identifier: Apache-2.0
"""proc_footprint.py: `ps -axo pid=,ppid=,rss=,comm=` on stdin, the same lines on stdout with the size column made the
larger of the resident size and the PHYSICAL FOOTPRINT (KiB). macOS compresses and swaps a growing process's pages, so
its resident size falls while it keeps growing: on 2026-12-26 Apple's air-lld showed 3 GiB resident with 20 GiB of
swap in use. The footprint (libproc proc_pid_rusage, ri_phys_footprint) counts compressed and swapped pages. A process
that cannot be read keeps its resident size. Used by tools/ops/compile_memory_guard.sh; serial by nature (one read a
second of one process table)."""
import ctypes
import sys

_lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
_buf = (ctypes.c_uint64 * 64)()


def footprint_kib(pid):
    """Physical footprint of `pid` in KiB, or 0 when it cannot be read."""
    if _lib.proc_pid_rusage(ctypes.c_int(pid), ctypes.c_int(2), ctypes.byref(_buf)) != 0:
        return 0
    return _buf[9] // 1024  # rusage_info_v2: uuid (2 words), 6 counters, resident_size, phys_footprint


def main():
    for line in sys.stdin:
        parts = line.split(None, 3)
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        size = max(int(parts[2]), footprint_kib(int(parts[0])))
        sys.stdout.write("%s %s %d %s" % (parts[0], parts[1], size, parts[3]))


if __name__ == "__main__":
    main()
