# SPDX-License-Identifier: Apache-2.0
"""The base helper table calls of `core.base_helpers_calls` with the GIL released
(lane perf-audit-20261111). The former Python exports these calls replaced
released the GIL around their data-sized work; the table calls in `core/`
cannot (core is Python-free), so the doors import these same-named wrappers
instead and CV unit threads and other Python threads keep running during the
work. Every argument is a plain word: nothing here reads a Python object
while the GIL is released. The caller holds the GIL on entry.

THE DEVICE WORK WORD (lane TFIX4, 2026-12-06; core/device_work_lock.mojo THE
RULE). An entry of a GPU base binding (`entry_ref_vendor` not 0) runs its
helper on that binding's ONE process DeviceContext; with the GIL released,
calls of several Python threads reached it at once. Four threads of
GridSearchCV(Ridge()).fit on the Apple GPU segfaulted in AGX `useResource`
under `check_indices_i64_device_run` (bindings/msel_cv_door.mojo's fold
check; test_msel_search_repeat_threads exit 139, build 77389f4a07; the member
fit already held the word since f1cb613b11). So a GPU entry's call holds the
process's device-work word: its address read once per call with the GIL held,
taken after the release, given back before the GIL is taken again, on the
raising exit too. A host entry (vendor 0) takes nothing."""
from std.python import Python
from std.python._cpython import GILReleased
from core.hotpath_impl import HpStat
from core.entry_table import EntryRef, entry_ref_vendor
from core.device_work_lock import device_work_address_for, device_work_take, device_work_give
from core.base_helpers_calls import (
    base_check_indices_i64 as _base_check_indices_i64,
    base_bincount_i64 as _base_bincount_i64,
    base_reduce_stat as _base_reduce_stat,
    base_reduce_stat_int as _base_reduce_stat_int,
    base_equal_elements as _base_equal_elements,
    base_row_means_f64 as _base_row_means_f64,
    base_assign_fold_i64 as _base_assign_fold_i64,
    base_count_fold_hits_i64 as _base_count_fold_hits_i64,
    base_mark_split_roles_f32 as _base_mark_split_roles_f32,
)


def base_check_indices_i64(entry: EntryRef, idx: Int, n: Int, bound: Int) raises -> Int:
    var result = 0
    var work = device_work_address_for(entry_ref_vendor(entry))
    with GILReleased(Python()):
        device_work_take(work)
        try:
            result = _base_check_indices_i64(entry, idx, n, bound)
        finally:
            device_work_give(work)
    return result


def base_bincount_i64(entry: EntryRef, src: Int, code: Int, n: Int, k: Int, counts: Int, accumulate: Bool) raises -> Int:
    var result = 0
    var work = device_work_address_for(entry_ref_vendor(entry))
    with GILReleased(Python()):
        device_work_take(work)
        try:
            result = _base_bincount_i64(entry, src, code, n, k, counts, accumulate)
        finally:
            device_work_give(work)
    return result


def base_reduce_stat(entry: EntryRef, src: Int, code: Int, n: Int, what: Int) raises -> HpStat:
    var result = HpStat(0, 0, 0.0, 0, 0, 0)
    var work = device_work_address_for(entry_ref_vendor(entry))
    with GILReleased(Python()):
        device_work_take(work)
        try:
            result = _base_reduce_stat(entry, src, code, n, what)
        finally:
            device_work_give(work)
    return result^


def base_reduce_stat_int(entry: EntryRef, src: Int, code: Int, n: Int, what: Int) raises -> Int:
    var result = 0
    var work = device_work_address_for(entry_ref_vendor(entry))
    with GILReleased(Python()):
        device_work_take(work)
        try:
            result = _base_reduce_stat_int(entry, src, code, n, what)
        finally:
            device_work_give(work)
    return result


def base_equal_elements(entry: EntryRef, a: Int, b: Int, code: Int, n: Int, dst: Int) raises -> Int:
    var result = 0
    var work = device_work_address_for(entry_ref_vendor(entry))
    with GILReleased(Python()):
        device_work_take(work)
        try:
            result = _base_equal_elements(entry, a, b, code, n, dst)
        finally:
            device_work_give(work)
    return result


def base_row_means_f64(entry: EntryRef, src: Int, rows: Int, cols: Int, dst: Int) raises -> Int:
    var result = 0
    var work = device_work_address_for(entry_ref_vendor(entry))
    with GILReleased(Python()):
        device_work_take(work)
        try:
            result = _base_row_means_f64(entry, src, rows, cols, dst)
        finally:
            device_work_give(work)
    return result


def base_assign_fold_i64(entry: EntryRef, idx: Int, m: Int, n: Int, fold: Int, folds: Int) raises -> Int:
    var result = 0
    var work = device_work_address_for(entry_ref_vendor(entry))
    with GILReleased(Python()):
        device_work_take(work)
        try:
            result = _base_assign_fold_i64(entry, idx, m, n, fold, folds)
        finally:
            device_work_give(work)
    return result


def base_count_fold_hits_i64(entry: EntryRef, idx: Int, m: Int, folds: Int, n: Int, fold: Int) raises -> Int:
    var result = 0
    var work = device_work_address_for(entry_ref_vendor(entry))
    with GILReleased(Python()):
        device_work_take(work)
        try:
            result = _base_count_fold_hits_i64(entry, idx, m, folds, n, fold)
        finally:
            device_work_give(work)
    return result


def base_mark_split_roles_f32(entry: EntryRef, idx: Int, m: Int, n: Int, split: Int, role: Int, roles: Int) raises -> Int:
    var result = 0
    var work = device_work_address_for(entry_ref_vendor(entry))
    with GILReleased(Python()):
        device_work_take(work)
        try:
            result = _base_mark_split_roles_f32(entry, idx, m, n, split, role, roles)
        finally:
            device_work_give(work)
    return result
