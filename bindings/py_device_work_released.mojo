# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DOOR FORM OF THE DEVICE-WORK LOCK (audit-device-lock, 2026-12-06).

`with DeviceWorkReleased():` replaces `with GILReleased(Python()):` around a
door's device work when the door drives device runs with no core entry of
its own (core/device_work_lock.mojo WHERE; each such door moves to core with
the Python pass). On entry it releases the GIL, THEN takes the calling
thread's device-work lock; on exit, normal or raising, it gives the lock back,
THEN takes the GIL again. So the holder never changes its GIL state while it
holds the lock (core/device_work_lock.mojo THE GIL): a waiter that holds the
GIL never blocks it, and a holder never waits for the GIL.

Cost per public call: the CPython table read (one named-slot lookup, where
`GILReleased(Python())` resolved the interpreter handle) and the device-work
table read (one named-slot lookup; 0, nothing, in a binary compiled for no
accelerator), one uncontended compare-exchange, one store. Never inside a loop
over rows, batches or kernels: each site is one public call's device work.
"""
from bindings.py_cpython_table import CPythonTable, cpython_table
from core.device_work_lock import device_work_entry, device_work_take, device_work_give


struct DeviceWorkReleased(Movable):
    #: the CPython table's address (read at entry, reused at exit), 0 before entry and after exit
    var table: Int
    #: the thread state `PyEval_SaveThread` answered
    var state: Int
    #: what `device_work_take` answered (0: nothing taken)
    var token: Int

    def __init__(out self):
        self.table = 0
        self.state = 0
        self.token = 0

    def __enter__(mut self) raises:
        var table = cpython_table()
        self.state = table[].PyEval_SaveThread()
        self.table = Int(table)
        self.token = device_work_take(device_work_entry())

    @always_inline
    def _leave(mut self):
        if self.table == 0:
            return
        device_work_give(self.token)
        self.token = 0
        var table = UnsafePointer[CPythonTable, MutAnyOrigin](unsafe_from_address=self.table)
        self.table = 0
        table[].PyEval_RestoreThread(self.state)

    def __exit__(mut self):
        self._leave()

    def __exit__(mut self, error: Error) raises -> Bool:
        self._leave()
        return False

    def __del__(deinit self):
        # a path that left without `__exit__` (never expected): the lock and
        # then the GIL, in the same order
        if self.table == 0:
            return
        device_work_give(self.token)
        var table = UnsafePointer[CPythonTable, MutAnyOrigin](unsafe_from_address=self.table)
        table[].PyEval_RestoreThread(self.state)
