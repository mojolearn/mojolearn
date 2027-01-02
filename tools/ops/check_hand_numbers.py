#!/usr/bin/env python3
"""Check the numbers Mojolearn hands out by hand: operation codes, flag bits, slot versions.

Read-only, source text only: it reads `.mojo` files and imports nothing of the package (no git
either). Run from the worktree root (or pass the root); rc 0 clean, rc 1 with the offending lines
printed on any of:

  1. TABLES. Every operation table, found by its count constant (`<STEM>_OP_COUNT`,
     `<STEM>_OPERATION_COUNT`, `<STEM>_OPERATIONS`, `<STEM>_PROGRAMS`, `<STEM>_OPERATION_END`, or a
     table named in TABLES below, whose codes may be names in several files and the integer arms of a
     dispatch): two codes with one value, or a count that is not the highest code plus one (a
     reader's subset: a code at or above the count). A table that lists its operations as text
     (`<STEM>_OPERATIONS = "0 name ...;1 name ..."` beside `<STEM>_OPERATION_COUNT`, every function
     entry) is checked on that list, not on the integer constants beside its count. MIRRORS: a count restated for a reader must hold
     the source's value. ABI: one schema constant passed beside two different operation counts (a
     publish of one size and a resolve of another). DISPATCH: one if/elif chain that compares one
     variable with the same code twice (the second arm never runs).
  2. FLAG WORDS. The shared flag word `call.flags` of the member ABI (core/member_abi.mojo: the
     `MEMBER_*` constants its `call.flags` comments document): two shared flags of one value unless
     their operations are disjoint (SHARED_FLAG_OPS); then per file, every name it reads from or
     writes to a member call's `flags` (`call.flags`, `call[].flags`, `inner.flags`, ...): two names
     of one value (unless one is defined as the other, or the pair is in ALLOWED_SAME_VALUE with its
     reason), and every family-local flag on a value a shared flag uses or that RESERVED_SHARED hands
     to a lane. A meta member forwards its caller's flags to nested members of other families
     (ensemble/ensemble_member.mojo `inner.flags = call[].flags`), so a family-local bit must never be a
     shared value.
  3. KINDS AND BLOCKS. `<P>_KIND_*` of one prefix in one file, and the block ids one file defines
     from MEMBER_BLOCK_FAMILY (grouped by the first word of the name), hold distinct values.
  4. SHARED SLOTS. Every `SharedSlot[T, "Name...", n]` is keyed by its file and `T`; the layout of
     `T` (its fields, and the fields of every struct of ours they hold, as text) is hashed and
     compared with tools/ops/hand_numbers_slots.tsv. A changed layout needs every name of the
     declaration AND the version to have moved (core/shared_slot.mojo THE RULE); a slot missing
     from the record fails until it is recorded. After a deliberate bump, record the new layouts with
     `--record-slots <commit>` (it refuses while any slot check fails, so a changed layout whose name
     or version did not move is never recorded).

`--inventory DIR` also writes what it found (tables.tsv, dispatch.tsv, abi.tsv, flags.tsv,
kinds_blocks.tsv, slots.tsv) for people; dispatch.tsv lists, per dispatcher, the codes it has no arm
for (a report, not a failure: images serve subsets). `--next-free` prints the next free value of every
table, the free shared flag values, and each flag-reading file's next free family-local bit.

Adding a table whose layout the count rule cannot read: give it a TABLES entry. Moving a value on
purpose (an alias per kind, a per-kind block): define it as the other name, or add the pair to
ALLOWED_SAME_VALUE with the reason.

The scan is split per file over every core (the work units are independent files); the merge
of the per-file results is serial and small.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

SKIP_DIRS = {".git", ".pixi", "build", "dist", "__pycache__", "node_modules", ".mypy_cache"}

# --- shared flag word -------------------------------------------------------------------------
# The shared flags of `call.flags` (core/member_abi.mojo), each with the operations it is defined
# for. A value may be used twice only by flags whose operations are disjoint (both listed here
# with no operation in common); "*" means every operation that is not EXPORT / IMPORT.
SHARED_FLAG_OPS = {
    "MEMBER_NEW_LOADED": {"NEW"},
    "MEMBER_BLOCK_BY_INDEX": {"EXPORT"},
    "MEMBER_IMPORT_DONE": {"IMPORT"},
    "MEMBER_IMPORT_SET": {"IMPORT"},
    "MEMBER_EXPORT_OWN": {"EXPORT"},
    "MEMBER_EXPORT_BYTES": {"EXPORT"},
    "MEMBER_X_UNTESTED": {"*"},
}
# Shared values handed to lanes by the orchestrator and not yet (all) defined as MEMBER_*: no
# family-local flag may sit on them (HANDOFF 2026-12-04: L2 2^57, L4 2^58, L5 2^59, L6 2^60,
# L7 2^61, L8 2^62).
RESERVED_SHARED = {1 << 57: "lane 2", 1 << 58: "lane 4", 1 << 59: "lane 5", 1 << 60: "lane 6",
                   1 << 61: "lane 7", 1 << 62: "lane 8"}
# Names that share a value on purpose, with the reason (checked by hand, w6-audit-codes-RESULT.md).
# key: frozenset of the two names.
ALLOWED_SAME_VALUE: dict[frozenset, str] = {
    frozenset(("XDECOMP_BLOCK_SINGULAR", "XDECOMP_BLOCK_RP_INVERSE")):
        "block 65 per kind: IncrementalPCA's singular_values_, the random projections' inverse_components_ "
        "(decomposition/xdecomp_member.mojo:114 and :189 document each kind's blocks; older than wave 5)",
}
# Words that are not `call.flags` although a line names them with "flags".
OTHER_FLAG_WORDS = re.compile(r"route\.flags|route_flags|entry\.flags|plan\.flags|packed\.flags|result\.flags|"
                              r"_flags\b|slot\[\]\.\w+_flags|\bflags\s*\[|self\.flags|\.flags\s*=\s*List")

# --- tables -----------------------------------------------------------------------------------
COUNT_RE = re.compile(r"^(?P<stem>\w+?)_(?:OP_COUNT|OPERATION_COUNT|OPERATIONS|OPS_COUNT|N_OPS|OPERATION_END|PROGRAMS|"
                      r"NATIVE_COUNT|FAMILY_COUNT)$")
# Count-shaped names that are not the count of a code table (reason beside each). A count whose
# value is another constant's name (an alias: `METRICS_CLUSTER_OPERATION_COUNT = CLU_PROGRAMS`) is
# checked through the constant it names and skipped itself.
NOT_A_TABLE = {
    "METRICS_CLS_OPERATIONS": "a text table of names, not a count",
    "METRICS_CURVE_OPERATIONS": "a text table of names, not a count",
    "METRICS_RANK_OPERATIONS": "a text table of names, not a count",
    "METRICS_CLUSTER_OPERATIONS": "a text table of names, not a count",
    "METRICS_REG_OPERATIONS": "a text table of names, not a count",
}
# Tables whose codes the stem rule cannot find. count name -> spec:
#   names:    regex of the code names (full match), read in `files` (None: the count's own file);
#   literals: regex of the variable a dispatch compares with integer literals (`op == 7`) in
#             `files`; those literals are codes too (tables whose dispatch numbers its arms);
#   partial:  the names are a subset of the table (the rest are literal arms or other files):
#             only uniqueness and "every code below the count" are checked;
#   base:     the first code (1 for a table numbered from 1, whose count is the number of codes).
TABLES: dict[str, dict] = {
    # MEMBER_OP_NAMES (64, get_feature_names_out) is a method op the CORE answers (core/member_names.mojo), never
    # sent to a member entry: it is not a code of the member table and must stay at or above its count ("above"),
    # so a member operation added later can never take its value (core/member_schema_types.mojo SCHEMA_OP_NAMES)
    "MEMBER_OPERATION_COUNT": {"names": r"MEMBER_OP_(?!NAMES$)\w+", "files": ["core/abi/abi_core.mojo"],
                               "above": r"MEMBER_OP_NAMES"},
    # the function generator's literal restatement of PF_OPERATIONS (portfolio/words.mojo): MIRRORS
    "PORTFOLIO_NATIVE_OPERATION_COUNT": {"skip": "mirror of PF_OPERATIONS (MIRRORS)"},
    # the verify-commands row's restatement of core/verify_commands_entry.mojo VERIFY_COMMANDS_OPERATION_COUNT (the row
    # cannot import the entry: core/function_rows_verify_commands.mojo LATE-BOUND, a module cycle): MIRRORS
    "_VERIFY_COMMANDS_OPERATION_COUNT": {"skip": "mirror of VERIFY_COMMANDS_OPERATION_COUNT (MIRRORS)"},
    "CAUSAL_SESSIONS_OPERATIONS": {"names": r"CAUSAL_SESSION_\w+"},
    "NEURAL_BLOCK_OPERATIONS": {"names": r"NEURAL_BLOCK_(?!OPERATIONS)\w+", "partial": True,
                                "literals": r"op|operation", "lit_files": ["transformer/native_block_dispatch.mojo"]},
    "NEURAL_MAMBA_OPERATIONS": {"names": r"NEURAL_MAMBA3?_(?!OPERATIONS)\w+", "partial": True},
    "MAMBA_BLOCK_OPERATIONS": {"skip": "alias of NEURAL_MAMBA_OPERATIONS"},
    # (XD_PART_*: the values of XD_DEV_PART's part argument, no operations, as XD_CELL_* and XD_MV_* are of theirs;
    # XD_WIDE alone, 1 << 12: a bit added to an operation's code for binary64 matrices, above every code)
    "XD_MANI_OPERATION_END": {"names": r"XD_(?!CAP_|CELL_|MV_|PART_|ABI|OPERATION|MANI_|WIDE$)\w+", "files": [
        "x_decomp/descriptor_schema.mojo", "x_decomp/descriptor_mani_schema.mojo"]},
    "NLME_UNIT_OPERATIONS": {"names": r"NLME_UNIT_(FIT|PREDICT|SIMULATE|FIT_SAEM)", "base": 1},
    "HIERARCHY_CLUSTER_OPERATIONS": {"names": r"HIERARCHY_CLUSTER_(FIT|MODE|CAPABILITIES|NEAREST|DISTANCES)"},
    "HIERARCHY_SOLVER_OPERATIONS": {"names": r"HIERARCHY_SOLVER_(LINKAGE|MODE|CAPABILITIES)"},
    "KERNEL_METHOD_OPERATIONS": {"literals": r"op|operation", "lit_files": [
        "kernel_methods/native_descriptor_dispatch.mojo"]},
    "XN_OPERATION_COUNT": {"names": r"XN_\w+_OPERATION", "partial_names": True, "literals": r"op|operation",
                           "lit_files": ["x_neighbors/native_descriptor_ops.mojo"]},
    "LINALG_NATIVE_OPERATION_COUNT": {"literals": r"op|operation", "lit_files": [
        "gemm/linalg_dispatch.mojo", "gemm/host/linalg_dispatch.mojo"]},
    "RESAMPLE_NATIVE_OPERATION_COUNT": {"names": r"RS_OP_LENT_ROWS", "partial_names": True, "files": [
        "resample/lent_words.mojo"], "literals": r"op|operation", "lit_files": [
        "resample/resample_native.mojo", "resample/host/resample_native.mojo"]},
    "BYTE_LM_NATIVE_OPERATION_COUNT": {"names": r"BYTE_LM_OPERATION_\w+|BYTE_LM_OP_INFER_\w+", "files": [
        "training/byte_lm_native_dispatch.mojo", "training/byte_lm_glue_abi.mojo"], "literals": r"op|operation",
                                       "lit_files": ["training/byte_lm_native_dispatch.mojo"]},
    "BYTE_HOST_NATIVE_OPERATION_COUNT": {"literals": r"op|operation", "lit_files": [
        "training/byte_lm_host_dispatch.mojo"]},
    "BYTE_LM_SCHEDULE_OPERATION_COUNT": {"names": r"BYTE_SCHEDULE_(?!REPLICA|MODEL_POOL|OFFLOAD|MAGIC)\w+"},
    "METRICS_CLS_OPERATION_COUNT": {
        "names": r"CLS_(PRFS|JACCARD|BALANCED|MCC|MLCM|COUNT|KAPPA|CLR|REPORT)|METRICS_CLS_ACCURACY(_COPY)?",
        "files": ["metrics/mcls_classify_run.mojo", "metrics/metrics_cls_entry.mojo"]},
    "METRICS_REG_OPERATION_COUNT": {
        "names": r"REG_(?!MO_)[A-Z0-9_]+|METRICS_REG_GP_R2",
        "files": ["metrics/metrics_reg_run.mojo", "metrics/metrics_reg_entry.mojo"]},
    "MODEL_OPERATION_COUNT": {"all_before": True},
    # lane w622-untangle-hubs: the count is core/member_family_count.mojo's; the codes are the record's and its leaves'
    # (the leaves' `MEMBER_FAMILY_<NAME>_NAME` texts have no integer value and are not codes)
    "MEMBER_FAMILY_COUNT": {"names": r"MEMBER_FAMILY_(?!COUNT)\w+", "files": ["core/member_families.mojo"],
                            "leaf_prefix": "core/member_family_"},
    # lane w1371: the resident store's operations. Their numbers are core/transport_abi.mojo's (the transport's own,
    # frozen) and the leaves core/xp_dev_<topic>.mojo; the count is the leaf core/xp_dev_count.mojo's. XP_OP_COUNT is the
    # frozen word a store and its callers agree on, no count any more (that file's note); XP_DEV_OPERATION_END's own
    # leaf and the words of a request (BLOCK_PART_*, CSR_JOIN_*, SLOT_VOTE_*, STEPS_OF_*) are no operations
    "XP_OP_COUNT": {"skip": "frozen at 47 since lane w1371: the operations' count is XP_DEV_OPERATION_END"},
    "XP_DEV_OPERATION_END": {"names": r"XP_(RUN|RUN_[A-Z]+|MAXABS_FIT_DIRECT|DEV_(?!OPERATION_END$)\w+)",
                             "files": ["core/transport_abi.mojo"], "leaf_prefix": "core/xp_dev_"},
    "TSVD_NATIVE_COUNT": {"names": r"TSVD_(MODE|VENDOR|CAPABILITIES|QFIX|FIT|QUERY|OPEN|CLOSE)"},
    # (KPCA_SOLVER_* are eigen_solver's codes, a word of KPCA_EIGEN_SOLVER's request, not operations)
    "KPCA_NATIVE_COUNT": {"names": r"KPCA_(MODE|VENDOR|CAPABILITIES|EIGEN|EIGEN_SOLVER)"},
    "GP_NATIVE_COUNT": {"names": r"GP_(MODE|VENDOR|CAPABILITIES|GPR_\w+|GPC_\w+|THETA|LEASE_\w+|CHOL_\w+|KERNEL)"},
    "BGMM_NATIVE_COUNT": {"names": r"BGMM_NATIVE_(MODE|FIT|SCORE)"},
    # word layouts several callers fill by index (a count named `*_WORDS`)
    "MSEL_TARGETS_WORDS": {"names": r"MSEL_TARGETS_(?!WORDS)\w+"},
    # readers' subsets of another table (the full table is checked where it is defined; MIRRORS
    # checks the counts agree)
    "PARALLEL_SCHEDULE_OPERATIONS": {"names": r"PARALLEL_OP_\w+", "partial": True},
    "SAMBA_PRIMITIVE_OPERATIONS": {"names": r"SAMBA_PRIM_\w+", "partial": True},
    # (lane w1434: the count is the room of the laws' codes, core/law_codes.mojo ST_DIST_ROOM, that an added law does not move:
    # every listed code stands below it)
    "SF_FN_OPERATION_COUNT": {"listed": True, "partial": True},
}
# Constants that restate another table's count (or codes) where a reader needs it: each group must
# hold one value. (name, file or None for "every definition of the name")
MIRRORS: list[list[tuple[str, str | None]]] = [
    [("LINALG_NATIVE_OPERATION_COUNT", None), ("LIN_OPERATION_COUNT", None)],
    # the resample doors' RS_OPERATIONS / _RS_OPERATIONS went with the old package (2026-12-08); the two native
    # tables (device and host) still restate one count
    [("RESAMPLE_NATIVE_OPERATION_COUNT", None)],
    [("PARALLEL_SCHEDULE_OPERATIONS", None), ("BYTE_LM_SCHEDULE_OPERATION_COUNT", None)],
    [("PF_OPERATIONS", "portfolio/words.mojo"), ("PORTFOLIO_NATIVE_OPERATION_COUNT", "portfolio/words.mojo")],
    [("VERIFY_COMMANDS_OPERATION_COUNT", "core/verify_commands_entry.mojo"),
     ("_VERIFY_COMMANDS_OPERATION_COUNT", "core/function_rows_verify_commands.mojo")],
]
# Two prefixes naming the same table's codes in two places: a suffix present in both must hold one
# value in both.
MIRROR_CODES: list[tuple[str, str]] = [
    ("PARALLEL_OP_", "BYTE_SCHEDULE_"),
    ("_RS_OP_", "RS_OP_"),
]


@dataclass
class Const:
    name: str
    expr: str
    path: str
    line: int
    value: int | None = None
    text: str | None = None


@dataclass
class FileScan:
    path: str
    consts: list = field(default_factory=list)          # Const
    flag_uses: list = field(default_factory=list)       # (name, line, text)
    chains: list = field(default_factory=list)          # (line, var, name) duplicates inside one chain
    slots: list = field(default_factory=list)           # (line, type, name expr, version expr, owner)
    structs: dict = field(default_factory=dict)         # name -> (line, [field lines])
    strings: dict = field(default_factory=dict)         # const name -> string value(s)
    literal_arms: list = field(default_factory=list)    # (value, line, variable) of `var == <int>`
    arms: list = field(default_factory=list)            # (function, variable, name, line) of pure if/elif arms
    abi_pairs: list = field(default_factory=list)       # (schema constant, count constant, line) at publish / resolve


CONST_RE = re.compile(r"^\s*comptime\s+(?P<name>[A-Za-z_]\w*)\s*(?::\s*[\w\[\], ]+)?\s*=\s*(?P<expr>.+?)\s*$")
FLAG_NAME_RE = re.compile(r"\b([A-Z][A-Z0-9_]{2,})\b")
CHAIN_RE = re.compile(r"^(?P<indent>\s*)(?P<kw>if|elif)\s+(?P<cond>.*?):\s*(#.*)?$")
EQ_RE = re.compile(r"\b(?P<var>[a-z_][\w\.\[\]]*)\s*==\s*(?P<name>[A-Z][A-Z0-9_]+|\d+)\b")
PURE_ARM_RE = re.compile(r"\(?\s*[a-z_][\w\.\[\]]*\s*==\s*(?:[A-Z][A-Z0-9_]+|\d+)\s*\)?"
                         r"(?:\s+or\s+\(?\s*[a-z_][\w\.\[\]]*\s*==\s*(?:[A-Z][A-Z0-9_]+|\d+)\s*\)?)*")
LIT_RE = re.compile(r"\b(?P<var>op|operation|code|which)\s*==\s*(?P<value>\d+)\b")
SLOT_RE = re.compile(r"SharedSlot\[\s*(?P<type>[\w\.\[\], ]+?)\s*,\s*(?P<name>\"[^\"]*\"|[A-Za-z_]\w*)\s*"
                     r"(?:,\s*(?P<version>[\w]+)\s*)?\]")
GENERIC_HEAD_RE = re.compile(r"^(?P<indent>\s*)(?:@\S+\s+)*(?P<kw>def|struct|fn)\s+(?P<name>\w+)\[")


def bracket_args(text: str, start: int) -> tuple[list[str], int] | None:
    """The top-level comma-separated arguments of the `[...]` whose `[` is at `start`, and the index after its `]`;
    None when the bracket does not close in `text`."""
    depth, args, cur = 0, [], []
    for i in range(start, len(text)):
        c = text[i]
        if c in "[(":
            depth += 1
            if depth == 1:
                continue
        elif c in "])":
            depth -= 1
            if depth == 0:
                args.append("".join(cur).strip())
                return [a for a in args if a], i + 1
        elif c == "," and depth == 1:
            args.append("".join(cur).strip())
            cur = []
            continue
        cur.append(c)
    return None


def param_names(args: list[str]) -> list[str]:
    """`name: StaticString`, `T: Movable & Deinitable`, `*Ts: X` -> the parameter names, in order."""
    out = []
    for a in args:
        head = a.split(":", 1)[0].split("=", 1)[0].strip().lstrip("*").strip()
        out.append(head if re.fullmatch(r"\w+", head) else "")
    return out


# A table's schema string and operation count side by side, as every publish (`[String(ABI)], [COUNT]`)
# and every resolve (`String(ABI), COUNT)`) passes them.
ABI_PAIR_RE = re.compile(r"String\(\s*(?P<abi>[A-Z][A-Z0-9_]*)\s*\)\s*,\s*(?P<count>[A-Z][A-Z0-9_]*)\s*[,)]")
ABI_LIST_RE = re.compile(r"\[\s*((?:String\(\s*[A-Z][A-Z0-9_]*\s*\)\s*,?\s*)+)\]\s*,\s*\[\s*((?:[A-Z][A-Z0-9_]*\s*,?\s*)+)\]")
# A member call's flag word: `call.flags` (adapters), `call[].flags` (members), and the names the
# ensemble and the doors give a second MemberCall (`inner`, `run_call`, `fit`).
CALL_FLAGS_RE = re.compile(r"\b(?:call(?:\[\])?|run_call|inner|fit|member_call|mcall|mc|release|last|query|sparse|"
                           r"st|fresh)\.flags\b")
DEF_RE = re.compile(r"^\s*def\s+(?P<name>\w+)")
STRUCT_RE = re.compile(r"^struct\s+(?P<name>\w+)")
FIELD_RE = re.compile(r"^\s{4}var\s+(?P<field>\w+)\s*:\s*(?P<type>[^=#]+)")
STRING_RE = re.compile(r"\"([^\"]*)\"")


def _strip_comment(line: str) -> str:
    out = []
    quote = False
    for ch in line:
        if ch == '"':
            quote = not quote
        if ch == "#" and not quote:
            break
        out.append(ch)
    return "".join(out).rstrip()


def scan_file(path: str) -> FileScan:
    scan = FileScan(path)
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            lines = handle.read().split("\n")
    except OSError:
        return scan
    in_doc = False
    chain_stack: list[tuple[int, dict]] = []   # (indent, {(var, name): first line})
    struct_name = None
    struct_fields: list[str] = []
    struct_line = 0
    func = "<module>"
    generic_struct = None   # (name, [params]) of the top-level struct being read
    generic_def = None      # (indent, name, [params]) of the last def header with parameters
    for number, raw in enumerate(lines, 1):
        stripped = raw.strip()
        # docstrings: skip their text (codes are named in them as prose)
        if stripped.count('"""') == 1:
            in_doc = not in_doc
            continue
        if in_doc or stripped.startswith('"""'):
            continue
        code = _strip_comment(raw)
        if not code.strip():
            continue
        indent = len(code) - len(code.lstrip())
        dm = DEF_RE.match(code)
        if dm and indent <= 4:
            func = dm.group("name")
        gm = GENERIC_HEAD_RE.match(code)
        if gm:
            text = code
            got = bracket_args(text, gm.end() - 1)
            k = number
            while got is None and k < len(lines) and k < number + 8:   # a header whose parameters span lines
                text += " " + _strip_comment(lines[k])
                k += 1
                got = bracket_args(text, gm.end() - 1)
            params = param_names(got[0]) if got else []
            if gm.group("kw") == "struct":
                if not gm.group("indent"):
                    generic_struct, generic_def = (gm.group("name"), params), None
            else:
                generic_def = (indent, gm.group("name"), params)
                if indent == 0:
                    generic_struct = None
        else:
            if dm and generic_def is not None and indent <= generic_def[0]:
                generic_def = None
            if dm and indent == 0:
                generic_struct = None
            if STRUCT_RE.match(code):
                generic_struct, generic_def = None, None
        # structs (top-level) and their fields
        top = STRUCT_RE.match(code)
        if top:
            if struct_name:
                scan.structs.setdefault(struct_name, (struct_line, struct_fields))
            struct_name, struct_fields, struct_line = top.group("name"), [], number
        elif struct_name and indent == 0:
            scan.structs.setdefault(struct_name, (struct_line, struct_fields))
            struct_name = None
        elif struct_name:
            fm = FIELD_RE.match(code)
            if fm:
                struct_fields.append(fm.group("field") + ":" + re.sub(r"\s+", "", fm.group("type")))
        # constants
        cm = CONST_RE.match(code)
        if cm:
            scan.consts.append(Const(cm.group("name"), cm.group("expr"), path, number))
            strings = STRING_RE.findall(cm.group("expr"))
            if strings:
                scan.strings[cm.group("name")] = strings
        # shared slots
        # (balanced brackets: a type argument may itself be generic, `SharedSlot[Table[Self.T], Self.name, V]`;
        # the owner is the generic struct or def whose parameter a name or version argument may be, resolved at its
        # instantiations by collect_slots)
        for sm in re.finditer(r"\bSharedSlot\[", code):
            if re.search(r"\bstruct\s+$", code[:sm.start()]):
                continue  # the declaration of SharedSlot itself (core/shared_slot.mojo)
            got = bracket_args(code, sm.end() - 1)
            if not got or not got[0]:
                continue
            args = got[0]
            owner = {}
            if generic_def is not None:
                owner.update({p: ("def", generic_def[1], i) for i, p in enumerate(generic_def[2]) if p})
            if generic_struct is not None:
                owner.update({"Self." + p: ("struct", generic_struct[0], i)
                              for i, p in enumerate(generic_struct[1]) if p})
            scan.slots.append((number, args[0], args[1] if len(args) > 1 else '""',
                               args[2] if len(args) > 2 else "1", owner))
        # flags of a member call
        fm2 = CALL_FLAGS_RE.search(code)
        if fm2:
            # the names on the line after `call.flags` (a read `call.flags & A`, a write
            # `call.flags = A | B`, a test `(call.flags & (A | B)) != 0`); an OUTPUTS query compares
            # call.flags with an operation code (`== MEMBER_OP_*`), which is not a flag
            tail = code[fm2.start():]
            for name in FLAG_NAME_RE.findall(tail):
                scan.flag_uses.append((name, number, raw.strip()))
        # if / elif chains comparing one variable with names
        while chain_stack and (indent < chain_stack[-1][0] or
                               (indent == chain_stack[-1][0] and not re.match(r"\s*(elif|else)\b", code))):
            chain_stack.pop()
        for am in ABI_PAIR_RE.finditer(code):
            scan.abi_pairs.append((am.group("abi"), am.group("count"), number))
        for am in ABI_LIST_RE.finditer(code):
            abis = re.findall(r"String\(\s*([A-Z][A-Z0-9_]*)", am.group(1))
            counts = re.findall(r"[A-Z][A-Z0-9_]*", am.group(2))
            if len(abis) == len(counts):
                scan.abi_pairs.extend((a, c, number) for a, c in zip(abis, counts))
        for lm in LIT_RE.finditer(code):
            scan.literal_arms.append((int(lm.group("value")), number, lm.group("var")))
        km = CHAIN_RE.match(code)
        if km:
            if km.group("kw") == "if" or not chain_stack or chain_stack[-1][0] != indent:
                chain_stack.append((indent, {}))
            seen = chain_stack[-1][1]
            cond = km.group("cond").strip()
            # only an arm that is one variable compared with codes (`op == A or op == B`) selects by
            # that variable alone; a compound test may repeat a code on purpose
            if not PURE_ARM_RE.fullmatch(cond):
                continue
            for em in EQ_RE.finditer(cond):
                key = (em.group("var"), em.group("name"))
                scan.arms.append((func, key[0], key[1], number))
                if key in seen:
                    scan.chains.append((number, seen[key], key[0], key[1]))
                else:
                    seen[key] = number
    if struct_name:
        scan.structs.setdefault(struct_name, (struct_line, struct_fields))
    return scan


def list_files(root: str) -> list[str]:
    found = []
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
        for name in files:
            if name.endswith(".mojo") or name.endswith(".🔥"):
                found.append(os.path.join(base, name))
    return sorted(found)


# --- evaluation of constant expressions ---------------------------------------------------------
_TOKEN = re.compile(r"\s*(0x[0-9A-Fa-f_]+|0b[01_]+|\d[\d_]*|[A-Za-z_]\w*|<<|>>|\*\*|[-+*|&()~^])")


def evaluate(expr: str, lookup) -> int | None:
    expr = _strip_comment(expr)
    if '"' in expr or " if " in expr or "[" in expr:
        return None
    tokens = []
    pos = 0
    while pos < len(expr):
        m = _TOKEN.match(expr, pos)
        if not m:
            return None
        tokens.append(m.group(1))
        pos = m.end()
    out = []
    for tok in tokens:
        if tok[0].isdigit():
            out.append(str(int(tok.replace("_", ""), 0)))
        elif tok[0].isalpha() or tok[0] == "_":
            if tok in ("Int", "UInt", "Int64", "UInt64", "Int32"):
                continue
            value = lookup(tok)
            if value is None:
                return None
            out.append(str(value))
        else:
            out.append(tok)
    try:
        value = eval(" ".join(out), {"__builtins__": {}}, {})  # digits and operators only
    except Exception:
        return None
    return value if isinstance(value, int) else None


def resolve_values(scans: list[FileScan]) -> dict[str, list[Const]]:
    by_name: dict[str, list[Const]] = {}
    per_file: dict[str, dict[str, Const]] = {}
    for scan in scans:
        table = per_file.setdefault(scan.path, {})
        for const in scan.consts:
            by_name.setdefault(const.name, []).append(const)
            table.setdefault(const.name, const)

    def value_of(const: Const, depth: int = 0) -> int | None:
        if const.value is not None or depth > 20:
            return const.value

        def lookup(name: str):
            local = per_file[const.path].get(name)
            if local is not None and local is not const:
                return value_of(local, depth + 1)
            candidates = {value_of(c, depth + 1) for c in by_name.get(name, []) if c is not const}
            candidates.discard(None)
            return candidates.pop() if len(candidates) == 1 else None

        const.value = evaluate(const.expr, lookup)
        return const.value

    for scan in scans:
        for const in scan.consts:
            value_of(const)
    return by_name


# --- checks -----------------------------------------------------------------------------------
#: The Mojo import root, under the walked root (2026-12-09, the move under src/): a file under it is named
#: import-root-relative (`core/member_abi.mojo`), as TABLES, MIRRORS and hand_numbers_slots.tsv name it.
SRC = "src"


def rel(root: str, path: str) -> str:
    r = os.path.relpath(path, root)
    return r[len(SRC) + 1:] if r.startswith(SRC + os.sep) else r


def find_tables(root: str, scans: list[FileScan], literal_arms: dict[str, list]) -> list[dict]:
    by_rel = {rel(root, s.path): s for s in scans}
    tables = []
    for scan in scans:
        for count in scan.consts:
            m = COUNT_RE.match(count.name)
            if not m and count.name not in TABLES:
                continue
            if count.name in NOT_A_TABLE or count.value is None:
                continue
            spec = TABLES.get(count.name, {})
            if "skip" in spec:
                continue
            if re.fullmatch(r"[A-Za-z_]\w*", _strip_comment(count.expr).strip()) and not spec:
                continue  # an alias of another count: checked where that count is defined
            literals: list[tuple[int, str, int]] = []
            above: list[Const] = []
            if spec:
                codes = []
                if "above" in spec:
                    rx_above = re.compile(spec["above"])
                    files = spec.get("files")
                    pool = [scan] if files is None else [by_rel[f] for f in files if f in by_rel]
                    above = [c for s in pool for c in s.consts if rx_above.fullmatch(c.name) and c.value is not None]
                if spec.get("listed") and m:  # (lane w1434: the codes of its `_OPERATIONS` text, under a rule of TABLES)
                    codes = _string_codes(scan, m.group("stem")) or []
                if spec.get("all_before"):
                    codes = [c for c in scan.consts if c.line < count.line and c.value is not None]
                if "names" in spec:
                    rx = re.compile(spec["names"])
                    files = spec.get("files")
                    pool = [scan] if files is None else [by_rel[f] for f in files if f in by_rel]
                    # lane w622-untangle-hubs: a table whose codes are also LEAF modules of one prefix (the member
                    # families since core/member_families.mojo's record closed: core/member_family_<name>.mojo)
                    prefix = spec.get("leaf_prefix")
                    if prefix:
                        pool += [by_rel[r] for r in sorted(by_rel) if r.startswith(prefix) and by_rel[r] not in pool]
                    codes = [c for s in pool for c in s.consts
                             if rx.fullmatch(c.name) and c.value is not None and c is not count]
                if "literals" in spec:
                    for f in spec.get("lit_files", []):
                        for value, line, var in literal_arms.get(f, []):
                            if re.fullmatch(spec["literals"], var):
                                literals.append((value, f, line))
            derived: list[tuple[Const, Const]] = []
            if not spec:
                named = _stem_codes(scan, m.group("stem"), count)
                codes = _string_codes(scan, m.group("stem"))
                if codes is None:
                    codes = named
                else:
                    derived = _derived_names(scan, m.group("stem"), codes)
            tables.append({"count": count, "codes": codes, "literals": literals, "spec": spec, "path": scan.path,
                           "above": above, "named": codes if spec else named, "derived": derived})
    return tables


OP_ENTRY_RE = re.compile(r"^\s*(?P<code>\d+)\s+(?P<name>\S+)")


def _string_codes(scan: FileScan, stem: str) -> list[Const] | None:
    """The codes of a function table that publishes its operation list as text: `<stem>_OPERATIONS =
    "0 name params;1 name params;..."` in the count's own file (every `*_fn_entry.mojo`; the function
    generator reads that list, so it IS the table). Its entries are the codes; the file's other integer
    constants beside the count (the word counts `<stem>_ADDRESSES` / `_INTS` / `_FLOATS`, word positions,
    switch values) are not codes, and the named code constants some files keep are readers' names of
    entries of the list. None when the file has no such list (the stem rule then reads the names)."""
    name = stem + "_OPERATIONS"
    texts = scan.strings.get(name)
    if not texts:
        return None
    line = next((c.line for c in scan.consts if c.name == name), 0)
    codes = []
    for part in "".join(texts).split(";"):
        em = OP_ENTRY_RE.match(part)
        if em:
            codes.append(Const(f"{name}[{em.group('name')}]", em.group("code"), scan.path, line,
                               int(em.group("code"))))
    return codes or None


def _derived_names(scan: FileScan, stem: str, codes: list[Const]) -> list[tuple[Const, Const]]:
    """The named code constants of a text-listed table that the list names (lane GENFIX3, settling GENFIX2's doubt):
    entry `<code> <name>` of `<stem>_OPERATIONS` is the constant `<stem>_<NAME>` (LINALG_FN_EXPM_MULTIPLY for
    "18 expm_multiply") when the file defines it; each such (constant, entry) pair must carry one value
    (`check_tables`), so a reader's name can never dispatch another entry's code, and two names can never share one.
    Names the list does not derive (LINALG_FN_PROFILE_OP, the word positions beside the count) are not read."""
    by_name = {c.name: c for c in scan.consts if c.value is not None}
    out = []
    for code in codes:
        entry = code.name[code.name.index("[") + 1:-1]
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", entry):
            continue
        const = by_name.get(f"{stem}_{entry.upper()}")
        if const is not None:
            out.append((const, code))
    return out


def _stem_codes(scan: FileScan, stem: str, count: Const) -> list[Const]:
    """The codes of a table found by its count: the run of integer constants next to the count (the
    layout every table file uses: codes, then the count; or the count, then the codes), stopping at
    a text constant. Of that run: the names `<stem>_OP_*` when the file names its codes so, else the
    names `<stem>_*`, else the names that share the first word of the code next to the count."""
    consts = scan.consts
    index = consts.index(count)

    def run_of(items):
        out = []
        last_line = count.line
        for const in items:
            if abs(last_line - const.line) > 12:
                break
            last_line = const.line
            if const.value is None:
                if '"' in const.expr:
                    break
                continue
            out.append(const)
        return out

    before = list(reversed(run_of(list(reversed(consts[:index])))))
    after = run_of(consts[index + 1:])
    def whole_file(prefix: str) -> list[Const]:
        # every `<P>_OP_*` name is a code (`*_OP_RUN_WORDS` included), except the count itself
        return [c for c in consts if c.name.startswith(prefix) and c.value is not None and c is not count
                and not c.name.endswith("_OP_COUNT")]

    for run, near in ((before, before[-1:]), (after, after[:1])):
        if any(c.name.startswith(stem + "_OP_") for c in run):
            return whole_file(stem + "_OP_")
        if near and near[0].name.split("_", 1)[0] + "_OP_" == near[0].name[:len(near[0].name.split("_", 1)[0]) + 4]:
            return whole_file(near[0].name.split("_", 1)[0] + "_OP_")
        with_stem = [c for c in run if c.name.startswith(stem + "_") and not _not_code(c.name, stem)]
        if with_stem:
            return with_stem
        if near:
            first = near[0].name.split("_", 1)[0] + "_"
            if near[0].name.startswith(first + "OP_"):
                first = first + "OP_"
            group = [c for c in run if c.name.startswith(first) and not _not_code(c.name, first.rstrip("_"))]
            if group:
                return group
    return []


def _not_code(name: str, stem: str) -> bool:
    rest = name[len(stem) + 1:] if name.startswith(stem + "_") else name
    if re.match(r"(TABLE|HAS|SWITCH|FLAG|CAP|SCALAR)_", rest):
        return True
    return bool(re.search(r"(_ABI|_SCHEMA|_WORDS|_BITS?|_MASK|_SHIFT|_LAYOUT|_VERSION|_STRIDE|_SIZE|_MAGIC)$", name))


def check_tables(root: str, tables: list[dict], problems: list[str]) -> None:
    for table in tables:
        count = table["count"]
        codes = table["codes"]
        spec = table["spec"]
        where = f"{rel(root, count.path)}:{count.line}"
        for code in table.get("above", []):
            if code.value < count.value:
                problems.append(f"TABLE {count.name} ({where}) = {count.value}: {code.name} "
                                f"({rel(root, code.path)}:{code.line}) = {code.value} is answered outside the table "
                                f"and must sit at or above the count")
        if not codes and not table["literals"]:
            problems.append(f"TABLE {count.name} ({where}): no codes found; name its codes in TABLES")
            continue
        for const, code in table.get("derived", []):
            # a text-listed table's reader name must carry its list entry's code (`_derived_names`)
            if const.value != code.value:
                problems.append(f"TABLE {count.name}: {const.name} ({rel(root, const.path)}:{const.line}) = "
                                f"{const.value}, but the list's entry {code.name} is code {code.value}")
        seen: dict[int, str] = {}
        for code in codes:
            label = f"{code.name} ({rel(root, code.path)}:{code.line})"
            if code.value in seen and not seen[code.value].lstrip("_").startswith(code.name.lstrip("_") + " "):
                problems.append(f"TABLE {count.name}: value {code.value} twice: {seen[code.value]} and {label}")
            else:
                seen.setdefault(code.value, label)
        values = set(seen)
        for value, path, line in table["literals"]:
            values.add(value)
            seen.setdefault(value, f"the literal arm at {path}:{line}")
        top = max(values)
        base = spec.get("base", 0)
        bad_low = [v for v in values if v < base]
        if bad_low:
            problems.append(f"TABLE {count.name} ({where}): code(s) {sorted(bad_low)} below the first code {base}")
        partial = spec.get("partial") and not table["literals"]
        if partial:
            if top >= count.value:
                problems.append(f"TABLE {count.name} ({where}) = {count.value}, but {seen[top]} = {top} is not below it")
        elif count.value != top + 1 - base:
            want = "the number of codes" if base else "the highest code + 1"
            problems.append(f"TABLE {count.name} ({where}) = {count.value}, {want} is {top + 1 - base} "
                            f"(highest: {seen[top]})")


def check_abi_pairs(root: str, scans: list[FileScan], by_name: dict[str, list[Const]], problems: list[str],
                    report: list[str]) -> None:
    """Every publish and resolve of one schema constant passes one operation count: two counts of
    different values beside the same schema would publish one size and resolve another."""
    pairs: dict[str, dict[int | None, list[str]]] = {}
    for scan in scans:
        for abi, count, line in scan.abi_pairs:
            defs = by_name.get(count, [])
            values = {c.value for c in defs}
            if not defs or len(values) != 1 or None in values:
                continue  # not a constant count (a variable, an expression): not checked here
            pairs.setdefault(abi, {}).setdefault(values.pop(), []).append(f"{rel(root, scan.path)}:{line} {count}")
    for abi, by_value in sorted(pairs.items()):
        for value, sites in sorted(by_value.items(), key=lambda kv: str(kv[0])):
            report.append(f"{abi}\t{value}\t{len(sites)}\t{sites[0]}")
        if len(by_value) > 1:
            problems.append(f"ABI {abi} is passed with different operation counts: " + "; ".join(
                f"{v} at {', '.join(s[:3])}" for v, s in sorted(by_value.items(), key=lambda kv: str(kv[0]))))


def dispatch_report(root: str, tables: list[dict], scans: list[FileScan]) -> list[str]:
    """For people: every function that selects on most of a table's codes (a dispatcher), with the
    codes it has no arm for and the codes it compares twice. A family's images may serve subsets
    (a host image without device operations), so this is a report, not a failure."""
    rows = []
    for table in tables:
        # the named codes (a text-listed table's readers' names, which dispatch arms compare with)
        codes = {c.name: c.value for c in table["named"]}
        if len(codes) < 3:
            continue
        for scan in scans:
            groups: dict[tuple[str, str], list[tuple[str, int]]] = {}
            for func, var, name, line in scan.arms:
                if name in codes:
                    groups.setdefault((func, var), []).append((name, line))
            for (func, var), arms in groups.items():
                names = [a[0] for a in arms]
                if len(set(names)) < max(3, len(codes) // 2):
                    continue
                missing = sorted(set(codes) - set(names), key=lambda n: codes[n])
                twice = sorted({n for n in names if names.count(n) > 1}, key=lambda n: codes[n])
                rows.append(f"{table['count'].name}\t{rel(root, scan.path)}\t{func}\t{var}\t{len(set(names))}/"
                            f"{len(codes)}\tmissing: {' '.join(missing) or '-'}\ttwice: {' '.join(twice) or '-'}")
    return rows


def check_kinds_blocks(root: str, scans: list[FileScan], problems: list[str], report: list[str]) -> None:
    """Member kinds (`<P>_KIND_<X>`) and fitted-state block ids (a constant defined from
    MEMBER_BLOCK_FAMILY) are unique within their group in one file: the kinds of one prefix, the
    blocks of one first name word (`FM_BLOCK_*` and `FM_QUERY_*` share `call.block` in one member).
    A name defined as another name is that number by declaration and is not a duplicate."""
    for scan in scans:
        groups: dict[tuple[str, str], list[Const]] = {}
        for c in scan.consts:
            if c.value is None:
                continue
            expr = _strip_comment(c.expr).strip()
            if re.fullmatch(r"[A-Za-z_]\w*", expr) and not expr[0].isdigit():
                continue  # an alias
            km = re.match(r"^(_?[A-Z0-9_]*?)_KIND_[A-Z0-9_]+$", c.name)
            if km and not c.name.endswith(("_COUNT", "_WORDS")):
                groups.setdefault(("KIND", km.group(1)), []).append(c)
            elif "MEMBER_BLOCK_FAMILY" in expr:
                groups.setdefault(("BLOCK", c.name.lstrip("_").split("_", 1)[0]), []).append(c)
        for (what, prefix), consts in sorted(groups.items()):
            seen: dict[int, Const] = {}
            for c in consts:
                report.append(f"{what}\t{rel(root, scan.path)}\t{prefix}\t{c.name}\t{c.value}\t{c.line}")
                if c.value in seen and frozenset((seen[c.value].name, c.name)) not in ALLOWED_SAME_VALUE:
                    o = seen[c.value]
                    problems.append(f"{what} {rel(root, scan.path)}: {o.name} (line {o.line}) and {c.name} "
                                    f"(line {c.line}) are both {c.value}")
                else:
                    seen[c.value] = c


def check_mirrors(root: str, by_name: dict[str, list[Const]], problems: list[str]) -> None:
    for group in MIRRORS:
        found = []
        for name, path in group:
            for c in by_name.get(name, []):
                if path is None or rel(root, c.path) == path:
                    found.append(c)
        values = {c.value for c in found}
        if len(values) > 1:
            problems.append("MIRROR counts differ: " + ", ".join(
                f"{c.name}={c.value} ({rel(root, c.path)}:{c.line})" for c in found))
    for left, right in MIRROR_CODES:
        lefts = {n[len(left):]: cs for n, cs in by_name.items() if n.startswith(left)}
        for suffix, cs in lefts.items():
            for other in by_name.get(right + suffix, []):
                for c in cs:
                    if c.value != other.value:
                        problems.append(f"MIRROR code {c.name}={c.value} ({rel(root, c.path)}:{c.line}) but "
                                        f"{other.name}={other.value} ({rel(root, other.path)}:{other.line})")


def check_chains(root: str, scans: list[FileScan], problems: list[str]) -> None:
    for scan in scans:
        for line, first, var, name in scan.chains:
            problems.append(f"DISPATCH {rel(root, scan.path)}:{line}: `{var} == {name}` again in one if/elif chain "
                            f"(first at line {first}); the second arm never runs")


def _abi_files():
    """tools/ops/abi_files.py, the one reader of the member interface's files (lane w1185)."""
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.append(here)
    import abi_files
    return abi_files


def shared_flags(by_name: dict[str, list[Const]], root: str) -> dict[str, Const]:
    out = {}
    for name, consts in by_name.items():
        for c in consts:
            if _abi_files().is_abi(rel(root, c.path)) and name.startswith("MEMBER_"):
                out[name] = c
    return out


def call_flag_names(root: str, shared: dict[str, Const]) -> set[str]:
    """The shared names that are bits of `call.flags`: those defined in member_abi.mojo and its topic files
    (core/abi/) right after a comment that says `call.flags`."""
    lines = _abi_files().abi_text(os.path.join(root, SRC)).split("\n")
    names = set()
    block: list[str] = []      # the `#:` comment block being read
    owner = False              # the constants right after it are `call.flags` bits
    for raw in lines:
        if raw.startswith("#:"):
            if not block:
                owner = False
            block.append(raw)
            continue
        m = CONST_RE.match(raw)
        if m:
            if block:
                text = " ".join(block)
                owner = "`call.flags`" in text and "MEMBER_OP_OUTPUTS" not in m.group("name")
                block = []
            if owner and m.group("name") in shared:
                names.add(m.group("name"))
            continue
        block = []
        owner = False
    return names


def check_flags(root: str, scans: list[FileScan], by_name: dict[str, list[Const]], problems: list[str],
                report: list[str]) -> dict:
    shared = shared_flags(by_name, root)
    flag_names = call_flag_names(root, shared)
    shared_values: dict[int, list[str]] = {}
    for name in sorted(flag_names):
        value = shared[name].value
        if value is None:
            problems.append(f"FLAG {name}: value not readable ({rel(root, shared[name].path)}:{shared[name].line})")
            continue
        shared_values.setdefault(value, []).append(name)
    for value, names in sorted(shared_values.items()):
        if len(names) > 1:
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    a, b = names[i], names[j]
                    ops_a, ops_b = SHARED_FLAG_OPS.get(a, {"*"}), SHARED_FLAG_OPS.get(b, {"*"})
                    if ops_a & ops_b or frozenset((a, b)) in ALLOWED_SAME_VALUE:
                        if frozenset((a, b)) not in ALLOWED_SAME_VALUE:
                            problems.append(f"FLAG shared value {value} twice on one operation: {a} and {b}")
    # per file uses
    word_by_file: dict[str, dict[str, tuple[int, int, str]]] = {}
    for scan in scans:
        consts_here = {c.name: c for c in scan.consts}
        names: dict[str, tuple[int, int, str]] = {}
        for name, line, text in scan.flag_uses:
            const = consts_here.get(name)
            if const is None:
                defs = by_name.get(name, [])
                values = {c.value for c in defs}
                if len(values) != 1:
                    continue
                const = defs[0]
            value = const.value
            if value is None or value <= 0:
                continue
            if name.startswith("MEMBER_OP_") or name.startswith("MEMBER_CAN_") or name.startswith("MEMBER_HOME"):
                continue
            if name.startswith("MEMBER_") and name not in flag_names:
                continue
            names.setdefault(name, (value, line, text))
        if names:
            word_by_file[scan.path] = names
    # A flag defined as another flag's name (`PREP_SPLINE_LIMITS_GIVEN = PREP_KBINS_WIDTHS_GIVEN`) is that bit by
    # declaration: its author documents the kinds and operations each name is read on
    # (w6-audit-codes-RESULT.md lists them). It is not a collision with the bit it names.
    def canonical(name: str, depth: int = 0) -> str:
        for c in by_name.get(name, []):
            target = _strip_comment(c.expr).strip()
            if re.fullmatch(r"[A-Z][A-Z0-9_]*", target) and target in by_name and depth < 10:
                return canonical(target, depth + 1)
        return name

    for path, names in sorted(word_by_file.items()):
        by_value: dict[int, list[str]] = {}
        for name, (value, line, _text) in names.items():
            by_value.setdefault(value, []).append(name)
            if canonical(name).startswith("MEMBER_"):
                continue
            if not name.startswith("MEMBER_") and value & (value - 1) == 0:
                if value in shared_values and frozenset((name, shared_values[value][0])) not in ALLOWED_SAME_VALUE:
                    problems.append(f"FLAG {rel(root, path)}:{line}: family-local {name} = {value} is the value of "
                                    f"shared {', '.join(shared_values[value])}")
                if value in RESERVED_SHARED and not any(n.startswith("MEMBER_") for n in shared_values.get(value, [])):
                    problems.append(f"FLAG {rel(root, path)}:{line}: family-local {name} = 2^{value.bit_length() - 1} "
                                    f"is a shared value reserved for {RESERVED_SHARED[value]}")
        for value, group in sorted(by_value.items()):
            if len(group) < 2:
                continue
            for i in range(len(group)):
                for j in range(i + 1, len(group)):
                    a, b = group[i], group[j]
                    pair = frozenset((a, b))
                    if pair in ALLOWED_SAME_VALUE or canonical(a) == canonical(b):
                        continue
                    if a in flag_names and b in flag_names and not (SHARED_FLAG_OPS.get(a, {"*"}) & SHARED_FLAG_OPS.get(b, {"*"})):
                        continue
                    problems.append(f"FLAG {rel(root, path)}: {a} (line {names[a][1]}) and {b} (line {names[b][1]}) "
                                    f"are both {value} in one member's call flags")
        for name, (value, line, text) in sorted(names.items(), key=lambda kv: kv[1][0]):
            report.append(f"{rel(root, path)}\t{line}\t{name}\t{value}\t{_pow(value)}")
    return {"shared_values": shared_values, "flag_names": flag_names}


def _pow(value: int) -> str:
    if value > 0 and value & (value - 1) == 0:
        return f"2^{value.bit_length() - 1}"
    return ""


# --- shared slots -----------------------------------------------------------------------------
SLOT_TSV = os.path.join("tools", "ops", "hand_numbers_slots.tsv")
#: generic slot tables recorded per instantiation site (collect_slots, PER-SITE GENERIC STORES)
PER_SITE_SLOT_TABLES = {"MemberStoreTable", "MemberStoreFixedTable"}


def struct_layout(name: str, structs: dict[str, list[tuple[str, list[str]]]], depth: int = 0,
                  seen: set | None = None) -> str:
    seen = set() if seen is None else seen
    if name in seen or depth > 8:
        return name
    seen.add(name)
    parts = []
    for path, fields in structs.get(name, []):
        parts.append(name + "{" + ";".join(fields) + "}")
        for f in fields:
            # (whole names: `Piece` was read inside `_Piece`, so a new struct of that name elsewhere, stats.sampling's,
            # moved the optimizer store's layout, sequence/half_optim.mojo `_Piece`, which nothing had changed)
            # (nor what stands behind a dot: `Self.Model` is the struct's own parameter; odr's generated struct `Model`
            # was read for it and moved the five forest export registries' hashes)
            for inner in re.findall(r"(?<![\w.])[A-Z]\w+", f.split(":", 1)[1]):
                if inner in structs and inner != name:
                    parts.append(struct_layout(inner, structs, depth + 1, seen))
    return "|".join(sorted(set(parts)))


def _instantiation_sites(job: tuple[str, list[str]]) -> list[tuple[str, str, list[str]]]:
    """(path, owner, [arguments]) of every `Owner[...]` instantiation in one file (not its declaration)."""
    path, owners = job
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            text = handle.read()
    except OSError:
        return []
    out = []
    for owner in owners:
        if owner not in text:
            continue
        for m in re.finditer(r"(?<![\w.])" + re.escape(owner) + r"\[", text):
            line_start = text.rfind("\n", 0, m.start()) + 1
            before = text[line_start:m.start()]
            if re.search(r"\b(?:def|struct|fn)\s+$", before) or "#" in before:
                continue
            got = bracket_args(text, m.end() - 1)
            if not got:
                continue
            # the generic def or struct the site sits in: an argument that is one of ITS parameters forwards
            # (`_i32_stage_take[pool]` inside `def ..._copy[pool: StaticString]`) and is resolved at its sites
            enclosing = None
            for hm in re.finditer(r"^(?P<indent>[ \t]*)(?:def|struct|fn)\s+(?P<name>\w+)\[", text[:m.start()], re.M):
                enclosing = hm
            fwd = {}
            if enclosing is not None:
                head = bracket_args(text, enclosing.end() - 1)
                if head:
                    kind = "Self." if text[enclosing.start():enclosing.end()].lstrip().startswith("struct") else ""
                    fwd = {kind + p: (enclosing.group("name"), i) for i, p in enumerate(param_names(head[0])) if p}
            out.append((path, owner, got[0], fwd))
    return out


def collect_slots(root: str, scans: list[FileScan], by_name: dict[str, list[Const]]) -> list[dict]:
    """Every `SharedSlot[T, name, version]` declaration with a concrete struct T. A name or version that is a
    parameter of the generic struct or def holding the declaration (`SharedSlot[ForestMemberStore, name, 6]` in
    `def fm_store_address[name: StaticString]`, `SharedSlot[Table[Self.T], Self.name, Self.version]`) is
    resolved at that owner's instantiations across the tree (`fm_store_address[_STORE_NAME]`); before 2026-12-05
    such declarations were skipped and their stores had no row (lane w7-MOVE-PREP item 5)."""
    structs: dict[str, list[tuple[str, list[str]]]] = {}
    for scan in scans:
        for name, (_line, fields) in scan.structs.items():
            structs.setdefault(name, []).append((scan.path, fields))
    by_path = {scan.path: scan for scan in scans}

    def strings_of(expr: str, scan: FileScan) -> list[str]:
        """The slot names an argument can give: a literal; each literal of a conditional
        (`("...IdenticalV1" if MODE == 1 else "...FastV1")`); a concatenation as its own text
        (`"MojolearnLabelWeights" + _COLUMN + _MODE + "V1"`: a moved V<n> changes it); a constant's literals."""
        expr = expr.strip()
        if re.fullmatch(r'"[^"]*"', expr):
            return [expr.strip('"')]
        if '"' in expr:
            inner = expr.strip("() ")
            if "+" in inner:
                return [re.sub(r"\s+", "", inner)]
            return STRING_RE.findall(inner)
        got = scan.strings.get(expr) or [s for c in by_name.get(expr, []) for s in STRING_RE.findall(c.expr)]
        return got or const_strings(expr, scan, 0)

    texts: dict[str, str] = {}

    def const_strings(name: str, scan: FileScan, depth: int) -> list[str]:
        """The literals of a constant the line scan cannot read: a parenthesized conditional over several lines
        (`comptime N = (\\n "..V1" if .. else "..V1"\\n)`), or one built from other constants
        (`comptime N: StaticString = A if .. else B`), in the file that declares the slot."""
        if depth > 3 or not re.fullmatch(r"\w+", name):
            return []
        if scan.path not in texts:
            try:
                with open(scan.path, encoding="utf-8", errors="replace") as handle:
                    texts[scan.path] = handle.read()
            except OSError:
                texts[scan.path] = ""
        text = texts[scan.path]
        m = re.search(r"^comptime\s+" + re.escape(name) + r"\b[^=\n]*=\s*", text, re.M)
        if not m:
            return []
        rest = text[m.end():]
        if rest.startswith("("):
            got = bracket_args(rest, 0)
            body = rest[:got[1]] if got else rest.split("\n", 1)[0]
        else:
            body = rest.split("\n", 1)[0]
        found = STRING_RE.findall(body)
        if found:
            return found
        out = []
        for ident in re.findall(r"\b[A-Za-z_]\w*\b", body):
            if ident in ("if", "else", "and", "or", "not") or ident.isupper() and ident.startswith("NUMERIC"):
                continue
            out.extend(scan.strings.get(ident) or const_strings(ident, scan, depth + 1))
        return out

    def int_of(expr: str, scan: FileScan):
        expr = expr.strip()
        try:
            return int(expr)
        except ValueError:
            c = {k.name: k for k in scan.consts}.get(expr) or (by_name.get(expr) or [None])[0]
            return c.value if c is not None else None

    # the generic owners whose parameters name a slot, and the parameter positions they need
    wanted: dict[str, set[int]] = {}
    for scan in scans:
        for line, type_expr, name_expr, version_expr, owner in scan.slots:
            for expr in (name_expr, version_expr):
                if expr.strip() in owner:
                    wanted.setdefault(owner[expr.strip()][1], set()).add(owner[expr.strip()][2])
    sites: dict[str, list[tuple[str, list[str], dict]]] = {}
    # rounds: the owners the slots name, then the generics their sites forward a parameter to (three rounds);
    # each round is one pass over every file, split over every core
    todo = set(wanted)
    for _round in range(4):
        if not todo:
            break
        owners = sorted(todo)
        for owner in owners:
            sites[owner] = []
        jobs = [(scan.path, owners) for scan in scans]
        workers = max(1, os.cpu_count() or 1)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for part in pool.map(_instantiation_sites, jobs, chunksize=max(1, len(jobs) // (workers * 4) or 1)):
                for path, owner, args, fwd in part:
                    sites[owner].append((path, args, fwd))
        todo = {fwd[a.strip()][0] for owner in owners for _p, args, fwd in sites[owner] for a in args
                if a.strip() in fwd} - set(sites)

    def find_sites(owner: str) -> list:
        return sites.get(owner, [])

    def at_sites(owner_ref, convert, depth: int = 0):
        """The values a parameter takes at the owner's instantiations (positional, never `param = value`),
        following an argument that is a parameter of the generic the site sits in (three levels)."""
        _kind, owner, index = owner_ref
        values = []
        for path, args, fwd in find_sites(owner):
            arg = args[index].strip() if index < len(args) and "=" not in args[index].split("[", 1)[0] else None
            if arg is None:
                continue
            if arg in fwd and depth < 3:
                if fwd[arg][0] != owner:
                    values.extend(at_sites(("fwd",) + fwd[arg], convert, depth + 1))
                continue
            got = convert(arg, by_path[path]) if path in by_path else None
            if isinstance(got, list):
                values.extend(got)
            elif got is not None:
                values.append(got)
        return values

    def per_site_slots(line, type_expr, name_expr, version_expr, owner, scan):
        """PER-SITE GENERIC STORES (lane dedup-core, 2026-12-10). A slot whose table type takes a parameter of its
        generic owner (`SharedSlot[MemberStoreTable[Self.S], Self.name, Self.version]` in core/member_store.mojo)
        is one process slot per instantiation, each with its own state type, name and version. One row per site:
        keyed by the site's file and `Table[State]`, its layout the table's AND the state's (a change of either
        must move that site's name and version), its name and version the site's own. Limited to the tables in
        PER_SITE_SLOT_TABLES: the older generic registries (StateRegistryStorage, DartHandleTable,
        ForestExportRegistry, ...) keep their one merged row until they are recorded this way on purpose."""
        te = type_expr.strip()
        base = re.split(r"[\[ ,]", te)[0]
        if base not in PER_SITE_SLOT_TABLES or "[" not in te:
            return None
        got_t = bracket_args(te, te.index("["))
        params = [a.strip() for a in (got_t[0] if got_t else [])]
        generic = [p for p in params if p in owner]
        if not generic:
            return None
        _kind, oname, pidx = owner[generic[0]]

        def site_arg(expr, args):
            e = expr.strip()
            if e in owner and owner[e][1] == oname:
                i = owner[e][2]
                if i < len(args) and "=" not in args[i].split("[", 1)[0]:
                    return args[i].strip()
                return ""
            return None

        out = []
        for path, args, fwd in find_sites(oname):
            if pidx >= len(args) or path not in by_path:
                continue
            site_scan = by_path[path]
            arg_base = re.split(r"[\[ ,]", args[pidx].strip())[0]
            nexpr = site_arg(name_expr, args)
            vexpr = site_arg(version_expr, args)
            # (lane stores-rest, 2026-12-11) a site whose name or version is itself a parameter of the generic it sits
            # in (`MemberStore[ForestMemberSlot, Self.name, 11, ...]` in `struct _ForestStore[name: StaticString]`,
            # ensemble/forest_member_run.mojo: one body, three families' stores) is resolved at that generic's sites,
            # as `at_sites` resolves the older generic declarations: one row, every name it is instantiated with
            if nexpr and nexpr in fwd:
                names = sorted(set(at_sites(("fwd",) + fwd[nexpr], strings_of)))
            else:
                names = sorted(set(strings_of(nexpr, site_scan))) if nexpr else strings_of(name_expr, scan)
            if vexpr and vexpr in fwd:
                found = sorted(set(at_sites(("fwd",) + fwd[vexpr], int_of)))
                version = found[0] if len(found) == 1 else None
            else:
                version = int_of(vexpr, site_scan) if vexpr else int_of(version_expr, scan)
            layout = struct_layout(base, structs) + "||" + struct_layout(arg_base, structs)
            digest = hashlib.sha256(layout.encode()).hexdigest()[:16]
            row = {"path": rel(root, path), "line": line, "type": f"{base}[{arg_base}]", "names": names,
                   "version": version, "hash": digest, "known": base in structs and arg_base in structs}
            # (audit of lane dedup-core) a site whose name or version is not read (a keyword argument, a constant
            # the scan cannot resolve) or whose state is not one of our structs would pass THE RULE silently (an
            # empty name set and a None version never "fail to move"): it is a problem, never a silent row
            unread = [w for w, bad in (("name", not names), ("version", version is None),
                                       (f"state struct {arg_base}", arg_base not in structs)) if bad]
            if unread:
                row["problem"] = (f"SLOT {rel(root, path)}: {oname}[{', '.join(args)}]: the {', '.join(unread)} "
                                  f"of this per-site store cannot be read (pass the state, the name and the version "
                                  f"positionally, as literals or constants of the site's file)")
            out.append(row)
        return out

    slots = []
    for scan in scans:
        consts = {c.name: c for c in scan.consts}
        for line, type_expr, name_expr, version_expr, owner in scan.slots:
            if type_expr.strip() in ("T", "Self.T"):
                continue  # the generic SharedSlot itself (core/shared_slot.mojo)
            per_site = per_site_slots(line, type_expr, name_expr, version_expr, owner, scan)
            if per_site is not None:
                slots.extend(per_site)
                continue
            if name_expr.strip() in owner:
                names = sorted(set(at_sites(owner[name_expr.strip()], strings_of)))
            else:
                names = strings_of(name_expr, scan)
            if version_expr.strip() in owner:
                found = sorted(set(at_sites(owner[version_expr.strip()], int_of)))
                version = found[0] if len(found) == 1 else None
            else:
                version = int_of(version_expr, scan)
            base_type = re.split(r"[\[ ,]", type_expr.strip())[0]
            layout = struct_layout(base_type, structs)
            digest = hashlib.sha256(layout.encode()).hexdigest()[:16]
            slots.append({"path": rel(root, scan.path), "line": line, "type": base_type, "names": names,
                          "version": version, "hash": digest, "known": base_type in structs})
    return slots


def check_slots(root: str, slots: list[dict], problems: list[str], record: bool) -> list[str]:
    """A slot is keyed by its declaring file and its struct. THE RULE (core/shared_slot.mojo): when the
    struct's layout changes, the name's `V<n>` and the version argument both move. So against the
    record: a changed layout needs a changed name (every one of the declaration's names) AND a
    changed version; an unchanged layout may move either freely. The name's V<n> need not equal the
    version argument (many slots were renamed with the version left at 1 before the rule: both
    moving is what is checked)."""
    recorded: dict[tuple[str, str], tuple[set, int | None, str, str]] = {}
    tsv = os.path.join(root, SLOT_TSV)
    if os.path.exists(tsv):
        with open(tsv, encoding="utf-8") as handle:
            for raw in handle:
                if raw.startswith("#") or not raw.strip():
                    continue
                parts = raw.rstrip("\n").split("\t")
                if len(parts) >= 6:
                    version = None if parts[3] == "None" else int(parts[3])
                    recorded[(parts[0], parts[1])] = (set(parts[2].split(",")), version, parts[4], parts[5])
    rows = []
    seen_keys: set = set()
    for slot in slots:
        path = slot["path"]
        key = (path, slot["type"])
        if key in seen_keys:
            continue  # one struct declared in several slots of one file: one row (the names are joined)
        seen_keys.add(key)
        problems.extend(s["problem"] for s in slots if (s["path"], s["type"]) == key and s.get("problem"))
        names = sorted({n for s in slots if (s["path"], s["type"]) == key for n in s["names"]})
        versions = {s["version"] for s in slots if (s["path"], s["type"]) == key}
        version = versions.pop() if len(versions) == 1 else None
        old = recorded.get(key)
        where = f"{path}:{slot['line']}"
        if old is not None:
            old_names, old_version, old_hash, old_commit = old
            if old_hash != slot["hash"]:
                if set(names) & old_names:
                    problems.append(f"SLOT {where}: {slot['type']}'s layout changed since {old_commit} and the name "
                                    f"{', '.join(sorted(set(names) & old_names))} did not move (THE RULE: bump the "
                                    f"name's V<n> and the version together)")
                if version == old_version:
                    problems.append(f"SLOT {where}: {slot['type']}'s layout changed since {old_commit} and the "
                                    f"version ({version}) did not move (THE RULE: bump the name's V<n> and the "
                                    f"version together)")
        elif not record:
            problems.append(f"SLOT {where}: {', '.join(names)} ({slot['type']}) is not recorded in {SLOT_TSV}; "
                            f"record it with --record-slots <commit>")
        commit = old[3] if old is not None and old[2] == slot["hash"] else "HEAD"
        rows.append(f"{path}\t{slot['type']}\t{','.join(names)}\t{version}\t{slot['hash']}\t{commit}")
    return rows


# --- main -------------------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", nargs="?", default=".")
    parser.add_argument("--inventory", metavar="DIR")
    parser.add_argument("--next-free", action="store_true")
    parser.add_argument("--record-slots", metavar="COMMIT",
                        help="write tools/ops/hand_numbers_slots.tsv from the tree (COMMIT is written beside "
                             "every changed row); refuses when a check fails")
    args = parser.parse_args()
    root = os.path.abspath(args.root)
    files = list_files(root)
    workers = max(1, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        scans = list(pool.map(scan_file, files, chunksize=max(1, len(files) // (workers * 4) or 1)))
    by_name = resolve_values(scans)
    problems: list[str] = []
    literal_arms = {rel(root, s.path): s.literal_arms for s in scans if s.literal_arms}
    tables = find_tables(root, scans, literal_arms)
    check_tables(root, tables, problems)
    check_mirrors(root, by_name, problems)
    abi_report: list[str] = []
    check_abi_pairs(root, scans, by_name, problems, abi_report)
    kind_report: list[str] = []
    check_kinds_blocks(root, scans, problems, kind_report)
    check_chains(root, scans, problems)
    flag_report: list[str] = []
    flag_info = check_flags(root, scans, by_name, problems, flag_report)
    slots = collect_slots(root, scans, by_name)
    slot_rows = check_slots(root, slots, problems, bool(args.record_slots))
    if args.inventory:
        os.makedirs(args.inventory, exist_ok=True)
        with open(os.path.join(args.inventory, "tables.tsv"), "w", encoding="utf-8") as out:
            out.write("table\tcount_file\tcount\tcode\tvalue\tcode_file\n")
            for t in sorted(tables, key=lambda t: (rel(root, t["path"]), t["count"].name)):
                for c in sorted(t["codes"], key=lambda c: c.value):
                    out.write(f"{t['count'].name}\t{rel(root, t['path'])}:{t['count'].line}\t{t['count'].value}\t"
                              f"{c.name}\t{c.value}\t{rel(root, c.path)}:{c.line}\n")
        with open(os.path.join(args.inventory, "dispatch.tsv"), "w", encoding="utf-8") as out:
            out.write("table\tfile\tfunction\tvariable\tarms\tmissing\ttwice\n")
            out.write("\n".join(sorted(dispatch_report(root, tables, scans))) + "\n")
        with open(os.path.join(args.inventory, "kinds_blocks.tsv"), "w", encoding="utf-8") as out:
            out.write("what\tfile\tgroup\tname\tvalue\tline\n")
            out.write("\n".join(kind_report) + "\n")
        with open(os.path.join(args.inventory, "abi.tsv"), "w", encoding="utf-8") as out:
            out.write("schema_constant\tcount\tsites\tfirst_site\n")
            out.write("\n".join(abi_report) + "\n")
        with open(os.path.join(args.inventory, "flags.tsv"), "w", encoding="utf-8") as out:
            out.write("file\tline\tname\tvalue\tpower\n")
            out.write("\n".join(flag_report) + "\n")
        with open(os.path.join(args.inventory, "slots.tsv"), "w", encoding="utf-8") as out:
            out.write("file\tstruct\tnames\tversion\tlayout_hash\tcommit\n")
            out.write("\n".join(sorted(slot_rows)) + "\n")
    if args.next_free:
        for t in sorted(tables, key=lambda t: t["count"].name):
            print(f"NEXT FREE table {t['count'].name} ({rel(root, t['path'])}): {t['count'].value}")
        shared = set(flag_info["shared_values"])
        local_by_file: dict[str, set] = {}
        for line in flag_report:
            path, _line, name, value, _p = line.split("\t")
            if not name.startswith("MEMBER_"):
                local_by_file.setdefault(path, set()).add(int(value))
        all_local = set().union(*local_by_file.values()) if local_by_file else set()
        bits = [1 << b for b in range(63)]  # 2^63 is the sign bit of the Int word: never handed out
        clear = [v for v in bits if v not in shared and v not in RESERVED_SHARED and v not in all_local]
        print("NEXT FREE shared call.flags bit (no shared, reserved or family-local use): "
              + (", ".join(_pow(v) for v in clear) or "none"))
        print("Reserved shared values not yet defined as MEMBER_*: " + ", ".join(
            f"{_pow(v)} ({who})" for v, who in sorted(RESERVED_SHARED.items()) if v not in shared))
        for path, own in sorted(local_by_file.items()):
            free = next((v for v in bits if v not in shared and v not in RESERVED_SHARED and v not in own
                         and v >= (1 << 47)), None)
            print(f"NEXT FREE family-local call.flags bit of {path}: {_pow(free) if free else 'none'}")
    if args.record_slots:
        if any(p.startswith("SLOT") for p in problems):
            print("\n".join(p for p in problems if p.startswith("SLOT")))
            print("refusing to record slots while a slot check fails")
            return 1
        with open(os.path.join(root, SLOT_TSV), "w", encoding="utf-8") as out:
            out.write("# file\tstruct\tnames\tversion\tlayout_hash\tcommit (written by tools/ops/check_hand_numbers.py "
                      "--record-slots <commit>; the hash is of the struct's fields, and of the fields of every struct "
                      "of ours they hold, as text; commit: where that layout was recorded)\n")
            for row in sorted(slot_rows):
                if row.endswith("\tHEAD"):
                    row = row[:-len("HEAD")] + args.record_slots
                out.write(row + "\n")
        problems = [p for p in problems if not p.startswith("SLOT")]
    for p in problems:
        print(p)
    print(f"check_hand_numbers: {len(files)} files, {len(tables)} tables, {len(slots)} slot declarations, "
          f"{len(problems)} problems", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
