# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Resident model and optimizer operations in the shared primitive table. The
# existing public bindings and this table use identical native numerical owners.
# Reservation/validation operations run under the provider admission GIL; no
# Python object or callback enters this execution module.
from core.hostptr import f32_ptr, i32_ptr
from max.gpu.host import DeviceContext
# TOMBSTONE: SAMBA (removed by Andrew's direction, 2026-12-01: its blocks are public layer kinds of Sequential; not maintained as a model) deleted 2026-12-01 by bfa2349717; code recoverable at bfa2349717^.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/SAMBA.patch
# (operations 12 to 18 and 24: the SambaResidentSession open, close, busy, forward,
# train step and accumulated step of training/samba_resident.mojo, and its enabled flag)
from training.optimizer_public import opt_pool_handle, resident_open, resident_close, resident_download, resident_upload, per_call_step, resident_step, resident_step_io


def native_resident_arity(op: Int, na: Int, np: Int, nf: Int) raises:
    var valid = False
    if op == 19:
        valid = na == 0 and np == 2 and nf == 0
    elif op == 20:
        valid = na == 0 and np == 1 and nf == 0
    elif op == 21:
        valid = na == 0 and np == 1 and nf == 0
    elif op == 22 or op == 23:
        valid = na == 2 and np == 2 and nf == 0
    elif op == 25:
        valid = na == 7 and np == 5 and nf == 8
    elif op == 26:
        valid = na == 5 and np == 6 and nf == 8
    elif op == 27:
        valid = na == 5 and np == 7 and nf == 8
    elif op == 28:
        valid = na == 0 and np == 0 and nf == 0
    if not valid:
        raise Error("resident primitive ABI: invalid operation or descriptor arity")


def native_resident_operation(ctx: DeviceContext, op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    # Optimizer registry validation intentionally precedes model reservation.
    if op == 19:
        return opt_pool_handle(p[0], p[1])
    if op == 20:
        return resident_open(ctx, p[0])
    if op == 21:
        return resident_close(ctx, p[0])
    if op == 22:
        return resident_download(ctx, p[0], a[0], a[1], p[1])
    if op == 23:
        return resident_upload(ctx, p[0], a[0], a[1], p[1])
    if op == 25:
        return per_call_step(ctx, f32_ptr(a[0]), f32_ptr(a[1]), f32_ptr(a[2]), f32_ptr(a[3]),
            i32_ptr(a[4]), i32_ptr(a[5]), f32_ptr(a[6]), p[0], p[1], p[2], p[3],
            Float32(f[0]), Float32(f[1]), Float32(f[2]), Float32(f[3]), Float32(f[4]), Float32(f[5]), Float32(f[6]), Float32(f[7]), p[4] != 0)
    if op == 26:
        return resident_step(ctx, p[0], f32_ptr(a[0]), f32_ptr(a[1]), i32_ptr(a[2]), i32_ptr(a[3]), f32_ptr(a[4]),
            p[1], p[2], p[3], p[4], Float32(f[0]), Float32(f[1]), Float32(f[2]), Float32(f[3]), Float32(f[4]), Float32(f[5]), Float32(f[6]), Float32(f[7]), p[5] != 0)
    if op == 27:
        return resident_step_io(ctx, p[0], p[1], f32_ptr(a[0]), f32_ptr(a[1]), i32_ptr(a[2]), i32_ptr(a[3]), f32_ptr(a[4]),
            p[2], p[3], p[4], p[5], Float32(f[0]), Float32(f[1]), Float32(f[2]), Float32(f[3]), Float32(f[4]), Float32(f[5]), Float32(f[6]), Float32(f[7]), p[6] != 0)
    raise Error("resident primitive ABI: unknown operation")
