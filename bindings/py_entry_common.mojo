# SPDX-License-Identifier: Apache-2.0
"""The trivia every entry binding registers, defined once (lane typed-core-pilot, 2026-12-04; GPU entries and the
flag probes lane typed-core-L8, 2026-12-04; docs/plans/TYPED_CORE.md "The shared blocks", B5).

166 entry bindings each defined and registered their own `<prefix>_numeric_mode`, `_vendor`, `_column` and
`_sabotage` functions (735 definitions, 20 distinct bodies; boundary-measure-RESULT.md section 2). An entry imports
the bodies below and registers each under its own name with one literal
`module.def_function[entry_host_vendor]("<prefix>_vendor")` line (literal, so tools/mojo_registrations.py and the
coverage tools read the registration as before): the same answers, one body each.

    entry_numeric_mode()       GLOBAL_NUMERIC_MODE (any image; the GPU entries' form, and host entries that never
                               asserted the mode)
    entry_host_numeric_mode()  GLOBAL_NUMERIC_MODE, compile-time asserted identical (a host image is identical only)
    entry_vendor()             COMPILED_VENDOR (`metal`, `cuda`, `hip` or `none`)
    entry_host_vendor()        "cpu"
    entry_host_column()        the column word of TARGET_COLUMN (compile-time asserted the CPU column)
    entry_host_sabotage()      whether this image was built with -D MOJOLEARN_HOST_SABOTAGE=1 (the negative control)
    entry_flag[FLAG]()         a compile-time flag of the entry's family (its `<FAMILY>_HOST_SABOTAGE` define, or
                               the `or` of several): `def_function[entry_flag[X_FFT_HOST_SABOTAGE]]("<prefix>_sabotage")`

Every body is one `return PythonObject(<constant>)` line (plus the compile-time assert where the old body had it), so
tools/verify_coverage_audit.py `constant_probe` reads each registration as before.
"""
from std.python import PythonObject
from std.sys.compile import is_defined
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN, column_name
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from checks.vendor import COMPILED_VENDOR

comptime ENTRY_HOST_SABOTAGE = is_defined["MOJOLEARN_HOST_SABOTAGE"]()


def entry_numeric_mode() raises -> PythonObject:
    return PythonObject(GLOBAL_NUMERIC_MODE)


def entry_host_numeric_mode() raises -> PythonObject:
    comptime assert GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL, "a host entry requires MOJOLEARN_NUMERIC_IDENTICAL=1"
    return PythonObject(GLOBAL_NUMERIC_MODE)


def entry_vendor() raises -> PythonObject:
    return PythonObject(String(COMPILED_VENDOR))


def entry_host_vendor() raises -> PythonObject:
    return PythonObject("cpu")


def entry_host_column() raises -> PythonObject:
    comptime assert TARGET_COLUMN == COLUMN_CPU, "a host entry requires MOJOLEARN_COLUMN_CPU"
    return PythonObject(column_name(TARGET_COLUMN))


def entry_host_sabotage() raises -> PythonObject:
    return PythonObject(ENTRY_HOST_SABOTAGE)


def entry_flag[FLAG: Bool]() raises -> PythonObject:
    return PythonObject(FLAG)
