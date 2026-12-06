#!/usr/bin/env python3
"""THE C HEADER MIRRORS THE MOJO CONSTANTS (lane CAPI, 2026-12-05).

Read-only, source text only (imports nothing of the package, runs no compiler). rc 0 clean, rc 1 with one
line per problem, rc 2 when a file it reads is missing. Run from anywhere inside the worktree.

capi/mojolearn_core.h restates, as `#define`s, numbers the core defines in Mojo. This check fails when one
differs or is missing, so the header cannot drift:

    MOJOLEARN_FAMILY_<N>   == MEMBER_FAMILY_<N>   core/member_families.mojo   (complete both ways)
    MOJOLEARN_OP_<N>       == MEMBER_OP_<N>       core/member_abi.mojo        (complete both ways)
    MOJOLEARN_DTYPE_<N>    == MEMBER_<N>          core/member_abi.mojo        (F32 F64 I32 I64 U8)
    MOJOLEARN_BLOCK_<N>    == MEMBER_BLOCK_<N>    core/member_abi.mojo
    MOJOLEARN_CAN_<N>      == MEMBER_CAN_<N>      core/member_abi.mojo
    MOJOLEARN_BORROWS_FIT / _GIL_FREE / _IMPORT_DONE == MEMBER_BORROWS_FIT / _GIL_FREE / _IMPORT_DONE
    MOJOLEARN_DEVICE_<N>   == DEVICE_<N>          core/device_route.mojo (MOJOLEARN_DEVICE_DEFAULT == DEVICE_INSTALL)
    MOJOLEARN_VENDOR_<N>   == VENDOR_<N>          core/device_route.mojo (ABI 7)
    MOJOLEARN_MODE_FAST / _IDENTICAL == NUMERIC_FAST / NUMERIC_IDENTICAL checks/numerics.mojo; MOJOLEARN_MODE_DEFAULT
                           == MEMBER_ROUTE_MODE_DEFAULT core/member_route_rule.mojo (ABI 7)
    MOJOLEARN_VALUE_<N>    == SCHEMA_VALUE_<N>    core/member_schema_types.mojo (ABI 8: every kind has its define)
    MOJOLEARN_INPUT_<N> / _OUTPUT_<N> / _ROLE_<N> == SCHEMA_INPUT_<N> / ... core/member_schema_types.mojo
    MOJOLEARN_LAYOUT_<N>   == MEMBER_LAYOUT_<N>   core/member_host_door.mojo (the cast's layout flag)
    MOJOLEARN_CLASSES_<N>  == MEMBER_CLASSES_<N>  core/member_labels.mojo (numeric labels the core encodes)
    MOJOLEARN_CORE_ABI_VERSION == CAPI_ABI_VERSION capi/capi_abi.mojo
    MOJOLEARN_QUERY_MASK / _X_STEPS_SHIFT == CAPI_QUERY_MASK / CAPI_X_STEPS_SHIFT capi/capi_abi.mojo (ABI 8: the
                           caller's fields of a fit's / call's flags)
    MOJOLEARN_SCHEMA_HASH (capi/mojolearn_estimators.h) == SCHEMA_HASH core/member_schema_table.mojo
    ABI 9 (lane P3-W1): MOJOLEARN_HANDLE_<N> == SCHEMA_HANDLE_<N>; MOJOLEARN_DTYPE_TEXT == SCHEMA_DTYPE_TEXT
                           core/member_schema_types.mojo; MOJOLEARN_FUNCTION_<N> == FUNCTION_<N> and
                           MOJOLEARN_OUTPUT_KIND_<N> == FUNCTION_OUTPUT_<N> core/function_call.mojo;
                           MOJOLEARN_VALUE_TENSORS, _DTYPE_F16 / _BF16, _ARRAY_INOUT, _FUNCTION_SIZE_WORDS ==
                           CAPI_* capi/capi_abi.mojo (words the core has no constant for yet)

and the functions: every `int64_t mojolearn_*(...)` the header declares is an `@export` function of
capi/mojolearn_core_capi.mojo with the same name and the same argument count, and the library exports no
`mojolearn_*` function the header does not declare.

Serial by nature: five small files, read once; there are no independent units worth a process pool.

  python3 tools/ops/check_capi_header.py [--root DIR]
"""
import argparse
import os
import re
import subprocess
import sys

HEADER = "capi/mojolearn_core.h"
LIBRARY = "capi/mojolearn_core_capi.mojo"
SOURCES = {
    "families": "core/member_families.mojo",
    "abi": "core/member_abi.mojo",
    "device": "core/device_route.mojo",
    "capi": "capi/capi_abi.mojo",
    "schema": "core/member_schema_types.mojo",
    "door": "core/member_host_door.mojo",
    "labels": "core/member_labels.mojo",
    "rule": "core/member_route_rule.mojo",
    "numerics": "checks/numerics.mojo",
    "function": "core/function_call.mojo",
}

DEFINE_RE = re.compile(r"^#define[ \t]+(MOJOLEARN_\w+)[ \t]+(-?\d+)[ \t]*$", re.M)
COMPTIME_RE = re.compile(r"^comptime[ \t]+(\w+)[ \t]*=[ \t]*(-?\d+)\b", re.M)
PROTO_RE = re.compile(r"^int64_t[ \t]+(mojolearn_\w+)[ \t]*\(([^;]*)\)[ \t]*;", re.M)
EXPORT_RE = re.compile(r"^@export[ \t]*\n(?:@\w+[^\n]*\n)*def[ \t]+(mojolearn_\w+)[ \t]*\(([^)]*)\)", re.M)


def comptimes(text):
    return {m.group(1): int(m.group(2)) for m in COMPTIME_RE.finditer(text)}


def arg_count(args):
    args = re.sub(r"/\*.*?\*/", "", args, flags=re.S).strip()
    if args in ("", "void"):
        return 0
    return len([a for a in args.split(",") if a.strip()])


def mojo_name(define):
    """The Mojo constant a header define mirrors, and the source key it lives in (None: not a mirror)."""
    # ABI 7 (lane CAPI-DEVICES): the library's column words
    named = {"MOJOLEARN_DEVICE_DEFAULT": ("device", "DEVICE_INSTALL"),
             "MOJOLEARN_MODE_FAST": ("numerics", "NUMERIC_FAST"),
             "MOJOLEARN_MODE_IDENTICAL": ("numerics", "NUMERIC_IDENTICAL"),
             "MOJOLEARN_MODE_DEFAULT": ("rule", "MEMBER_ROUTE_MODE_DEFAULT"),
             # ABI 8 (lane PASS2-WIRE): the caller's fields of a fit's / call's `flags`
             "MOJOLEARN_QUERY_MASK": ("capi", "CAPI_QUERY_MASK"),
             "MOJOLEARN_X_STEPS_SHIFT": ("capi", "CAPI_X_STEPS_SHIFT"),
             # ABI 9 (lane P3-W1): the words the core has no constant for are capi/capi_abi.mojo's (the neural
             # surface's, wave 2; the function outputs' words per output, asserted equal to FUNCTION_SIZE_WORDS in the
             # library); the text dtype is the schema's; an output's kind is the function call's
             "MOJOLEARN_VALUE_TENSORS": ("capi", "CAPI_VALUE_TENSORS"),
             "MOJOLEARN_DTYPE_TEXT": ("schema", "SCHEMA_DTYPE_TEXT"),
             "MOJOLEARN_DTYPE_F16": ("capi", "CAPI_DTYPE_F16"),
             "MOJOLEARN_DTYPE_BF16": ("capi", "CAPI_DTYPE_BF16"),
             "MOJOLEARN_ARRAY_INOUT": ("capi", "CAPI_ARRAY_INOUT"),
             "MOJOLEARN_FUNCTION_SIZE_WORDS": ("capi", "CAPI_FUNCTION_SIZE_WORDS"),
             "MOJOLEARN_OUTPUT_KIND_SCALAR": ("function", "FUNCTION_OUTPUT_SCALAR"),
             "MOJOLEARN_OUTPUT_KIND_ARRAY": ("function", "FUNCTION_OUTPUT_ARRAY"),
             "MOJOLEARN_OUTPUT_KIND_DATA": ("function", "FUNCTION_OUTPUT_DATA")}
    if define in named:
        return named[define]
    for prefix, key, target in (("MOJOLEARN_VENDOR_", "device", "VENDOR_"),("MOJOLEARN_FAMILY_", "families", "MEMBER_FAMILY_"),
                                ("MOJOLEARN_OP_", "abi", "MEMBER_OP_"),
                                ("MOJOLEARN_DTYPE_", "abi", "MEMBER_"),
                                ("MOJOLEARN_BLOCK_", "abi", "MEMBER_BLOCK_"),
                                ("MOJOLEARN_CAN_", "abi", "MEMBER_CAN_"),
                                ("MOJOLEARN_DEVICE_", "device", "DEVICE_"),
                                ("MOJOLEARN_VALUE_", "schema", "SCHEMA_VALUE_"),
                                ("MOJOLEARN_HANDLE_", "schema", "SCHEMA_HANDLE_"),
                                ("MOJOLEARN_FUNCTION_", "function", "FUNCTION_"),
                                ("MOJOLEARN_INPUT_", "schema", "SCHEMA_INPUT_"),
                                ("MOJOLEARN_OUTPUT_", "schema", "SCHEMA_OUTPUT_"),
                                ("MOJOLEARN_ROLE_", "schema", "SCHEMA_ROLE_"),
                                ("MOJOLEARN_LAYOUT_", "door", "MEMBER_LAYOUT_"),
                                ("MOJOLEARN_CLASSES_", "labels", "MEMBER_CLASSES_")):
        if define.startswith(prefix):
            return key, target + define[len(prefix):]
    if define in ("MOJOLEARN_BORROWS_FIT", "MOJOLEARN_GIL_FREE", "MOJOLEARN_IMPORT_DONE"):
        return "abi", "MEMBER_" + define[len("MOJOLEARN_"):]
    if define == "MOJOLEARN_CORE_ABI_VERSION":
        return "capi", "CAPI_ABI_VERSION"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    root = args.root or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    try:
        root = subprocess.run(["git", "-C", root, "rev-parse", "--show-toplevel"], check=True,
                              capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        print("check_capi_header: git failed: %s" % e, file=sys.stderr)
        return 2
    texts = {}
    for key, rel in list(SOURCES.items()) + [("header", HEADER), ("library", LIBRARY)]:
        if key == "library" and not os.path.exists(os.path.join(root, rel)):
            texts[key] = None  # before the library root exists (lane CAPI step 1): the defines only
            continue
        try:
            with open(os.path.join(root, rel), encoding="utf-8") as f:
                texts[key] = f.read()
        except OSError as e:
            print("check_capi_header: cannot read %s: %s" % (rel, e), file=sys.stderr)
            return 2
    values = {key: comptimes(texts[key]) for key in SOURCES}
    defines = {m.group(1): int(m.group(2)) for m in DEFINE_RE.finditer(texts["header"])}
    problems = []
    for define, value in sorted(defines.items()):
        target = mojo_name(define)
        if target is None:
            continue
        key, name = target
        if name not in values[key]:
            problems.append("%s: %s mirrors %s, which %s does not define" % (HEADER, define, name, SOURCES[key]))
        elif values[key][name] != value:
            problems.append("%s: %s = %d but %s %s = %d" % (HEADER, define, value, SOURCES[key], name,
                                                            values[key][name]))
    # the schema hash: the generated header and the generated table carry the same number
    try:
        with open(os.path.join(root, "capi/mojolearn_estimators.h"), encoding="utf-8") as f:
            est_header = f.read()
        with open(os.path.join(root, "core/member_schema_table.mojo"), encoding="utf-8") as f:
            table = f.read()
        h = re.search(r"^#define MOJOLEARN_SCHEMA_HASH (\d+)LL$", est_header, re.M)
        t = re.search(r"^comptime SCHEMA_HASH = (\d+)$", table, re.M)
        if not h or not t or h.group(1) != t.group(1):
            problems.append("capi/mojolearn_estimators.h MOJOLEARN_SCHEMA_HASH and core/member_schema_table.mojo "
                            "SCHEMA_HASH differ or are missing: run python3 tools/ops/gen_member_schema.py")
    except OSError as e:
        problems.append("cannot read a generated schema file: %s" % e)
    # completeness: every family and every operation of the core has its define; ABI 8 (lane SCHEMA-READER): every
    # value kind (SCHEMA_VALUE_ARRAY / _DICT included; SCHEMA_VALUE_KINDS is a count, not a kind) and every input bit
    for key, prefix, mirror in (("families", "MEMBER_FAMILY_", "MOJOLEARN_FAMILY_"),
                                ("abi", "MEMBER_OP_", "MOJOLEARN_OP_"),
                                ("schema", "SCHEMA_VALUE_", "MOJOLEARN_VALUE_"),
                                ("schema", "SCHEMA_INPUT_", "MOJOLEARN_INPUT_")):
        for name in sorted(values[key]):
            if name == "SCHEMA_VALUE_KINDS":
                continue
            if name.startswith(prefix) and mirror + name[len(prefix):] not in defines:
                problems.append("%s: %s (%s) has no %s%s" % (HEADER, name, SOURCES[key], mirror, name[len(prefix):]))
    # the functions
    protos = {m.group(1): arg_count(m.group(2)) for m in PROTO_RE.finditer(texts["header"])}
    if texts["library"] is None:
        print("check_capi_header: %s absent: the functions are not checked" % LIBRARY)
        protos_checked = {}
    else:
        protos_checked = protos
    exports = {m.group(1): arg_count(m.group(2)) for m in EXPORT_RE.finditer(texts["library"] or "")}
    for name, count in sorted(protos_checked.items()):
        if name not in exports:
            problems.append("%s declares %s, which %s does not @export" % (HEADER, name, LIBRARY))
        elif exports[name] != count:
            problems.append("%s: %s takes %d arguments, %s's export %d" % (HEADER, name, count, LIBRARY,
                                                                          exports[name]))
    for name in sorted(set(exports) - set(protos)) if texts["library"] is not None else ():
        problems.append("%s exports %s, which %s does not declare" % (LIBRARY, name, HEADER))
    for p in problems:
        print(p)
    print("check_capi_header: %d defines, %d functions, %d problems" % (len(defines), len(protos), len(problems)))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
