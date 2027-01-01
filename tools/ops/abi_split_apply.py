#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE SWITCH: the shared core files stop rebuilding every library (lane w1185, 2026-12-30; AGENTS.md "Where a body lives: a
change rebuilds and reverifies only what it reaches"). Run by the orchestrator, once, when no lane writes these files.

    abi_split_apply.py --check            what it would change; exit 1 when a name would be lost, an edit finds no place, a
                                          fault patch must be cut again by hand, or a new name has no topic
    abi_split_apply.py --apply            the same, written. Refused when --check has a problem
    abi_split_apply.py --matrix FILE      which libraries use each name of the shared files (reads the build's own closures;
                                          before the switch or after it; writes FILE, changes nothing else)
    --root DIR                            the checkout (default: this one)

WHAT IT DOES
1. THE FACADES BECOME THE FILES. core/abi/abi_*.mojo and core/io/io_*.mojo hand on names of core/member_abi.mojo and
   core/member_device_io.mojo. Each name's definition, with the comments above it, is cut from the old file AS IT NOW STANDS
   and put into the topic file that names it, so whatever the lanes added since is carried; the old file then hands the names
   on. The import list of a facade IS the placement: a name of the old file that no facade lists is a problem (UNPLACED):
   add it to the list of the topic its users import, never to abi_core.
2. EVERY IMPORTER takes each name from the file that defines it (a name the old file itself imported, from there), and so do
   the importers of core/member_host_door.mojo for the names the door only hands on (core/member_host_make.mojo's).
3. THE EDITS (EDITS, READS): the table's door (x_prep/device_door.mojo), the words a family says of what it reads from slots
   (core/abi/abi_reads.mojo) in the place of the door's and the C library's lists of families, the layering rows, the
   health examples. Each finds its place exactly once, or is there already.
4. THE GUARDS (abi_split_guards.txt): a refusal of one family moves to that family's core/experiment_guards_<family>.mojo,
   under the comments that headed it, where the pre-split file had it (the permanent record's own check judges the
   result: tools/experiment_guards.py `record_problems`); and the C root asserts the families' constants as one
   (core/guards_gathered.mojo), which a split front does not import: a family's new refusal rebuilds its units alone.
5. THE FAULT PATCHES that no longer find their place are made again: the patch is applied to the old file in memory, both
   files go through the same steps, and their difference is the new patch. FAULTS states the few whose line is gone.
6. THE HOST DOOR'S PARTS (PARTS; audit w1185a): the input cast, the held-out labels and two small rules are cut out of
   core/member_host_door.mojo into the files that name them (their facades), and the door imports back what it still
   uses: a library that only casts an array compiles no door.
7. THE HOST DOOR'S CALLERS (audit w1185a): every importer of a door body that core/host_door_api.mojo or
   core/host_door_make_api.mojo hands on takes it from there, but the front's own files (DOOR_DIRECT). In a split build
   those two files are calls through the entry the state's record keeps (core/host_door_words.mojo), so the door is
   compiled by the front alone. One import line a file; no call site changes.
Running it again changes nothing.

WHAT IT NEVER WRITES: a file under experiments/removed/, docs/TOMBSTONES.md, docs/apple-fast/EXPERIMENTS.md (the
permanent record; `protected`). A refusal moved to its family's guard file moves with its TOMBSTONE and Restore lines,
byte for byte.

PARALLEL PLAN: rewriting is seconds of text for the whole tree and is not split; --matrix walks the closures across the
cores (capi_split.closures)."""
from __future__ import annotations

import argparse
import difflib
import re
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
ABI, IO, DOOR = "src/core/member_abi.mojo", "src/core/member_device_io.mojo", "src/core/member_host_door.mojo"
MAKE, CAPI = "src/core/member_host_make.mojo", "src/capi/mojolearn_core_capi.mojo"
#: {old file: (its facades' directory, their prefix, the frozen one)}
HUBS = {ABI: ("src/core/abi", "abi_", "abi_core"), IO: ("src/core/io", "io_", "io_core")}
#: names the new functions of abi_split_forms.txt use that the old file does not import
MORE_ORIGINS = {"XP_DEV_DOOR": "core.xp_dev_door", **{n: "core.io.door_numbers" for n in (
    "DOOR_LABEL_CODES", "DOOR_RECODED", "DOOR_LABELLED", "DOOR_WIDENED", "DOOR_SHUFFLES", "DOOR_ENTRIES")}}
FORMS, GUARDS = HERE / "abi_split_forms.txt", HERE / "abi_split_guards.txt"
WIDTH = 120
#: {file: its parts' files}: definitions cut out of a file that keeps the rest and imports back what it uses. The import
#: list of each part's facade says which (module note 6)
PARTS = {DOOR: ("src/core/member_host_cast.mojo", "src/core/member_held_out.mojo", "src/core/member_host_rules.mojo")}
#: the files that hand the door's bodies on in the single library and call through the front's entry in a split one
#: (module note 7): the names each lists are taken from it by every importer that is not DOOR_DIRECT
API_FILES = ("src/core/host_door_api.mojo", "src/core/host_door_make_api.mojo")
#: who keeps importing the door itself: the front's own (the C root, its sizing entries, the entry that answers the
#: table), the files above, the door's parts until they are cut, and the check programs (single libraries of their own)
DOOR_DIRECT = (CAPI, "src/core/member_present_entry.mojo", "src/core/host_door_entry.mojo", *API_FILES, *PARTS[DOOR])
DOOR_DIRECT_UNDER = ("src/checks/", "src/mojo_api/", "src/core/tests/")
#: the family guard modules the C root asserts one by one today, in its order (module note 4: it asserts them as one)
GUARDED = ("base", "cluster", "decomposition", "kernel", "linear", "neural", "series", "trees")
#: the permanent record (AGENTS.md "Deleting an experiment"): never written, whatever a rule above would change
PROTECTED = ("experiments/removed/", "docs/TOMBSTONES.md", "docs/apple-fast/EXPERIMENTS.md")


def protected(rel: str) -> bool:
    return any(rel == p or (p.endswith("/") and rel.startswith(p)) for p in PROTECTED)


def door_direct(rel: str) -> bool:
    return rel in DOOR_DIRECT or rel.startswith(DOOR_DIRECT_UNDER) or "/tests/" in rel


class Refused(Exception):
    """A text this tool cannot read or change, in words."""


def module_of(rel: str) -> str:
    return rel[len("src/"):-len(".mojo")].replace("/", ".")


# ---------------------------------------------------------------- reading Mojo text

def code_part(line: str) -> str:
    """LINE without its comment (a # outside a string)."""
    quote = ""
    for i, ch in enumerate(line):
        if quote:
            if ch == quote and line[i - 1] != "\\":
                quote = ""
        elif ch in "\"'":
            quote = ch
        elif ch == "#":
            return line[:i]
    return line


def in_text(lines: list[str]) -> list[bool]:
    """For each line, whether it STARTS inside a triple-quoted string."""
    out, inside = [], False
    for line in lines:
        out.append(inside)
        # (audit w1185a: outside a text, a line's comment is not read: `x = 1  # see """` opened a text that never closed,
        # and every import after it was left as it was, in silence)
        if (line if inside else code_part(line)).count('"""') % 2:
            inside = not inside
    return out


def unreadable(text: str) -> str:
    """Why this tool cannot read a Mojo TEXT as it stands ("" when it can): a text in triple quotes that never closes, so
    that every line after its opening would be taken for text and its imports left as they are."""
    lines = text.split("\n")
    return "a text in triple quotes is never closed" if in_text(lines + [""])[-1] else ""


class Import(NamedTuple):
    first: int
    last: int                # (inclusive)
    indent: str
    module: str
    names: tuple             # ((name, alias or ""), ...)
    comments: tuple


IMPORT_RE = re.compile(r"^([ \t]*)from ([\w.]+) import\s*(.*)$")


def imports(text: str) -> list[Import]:
    """Every `from M import ...` statement of a Mojo text, those inside functions too."""
    lines = text.split("\n")
    inside, out, i = in_text(lines), [], 0
    while i < len(lines):
        m = None if inside[i] else IMPORT_RE.match(lines[i])
        if not m:
            i += 1
            continue
        first, rest, words, comments = i, m.group(3), [], []

        def take(part):
            code = code_part(part)
            if len(code) < len(part):
                comments.append(part[len(code):].strip())
            return code.strip()
        code = take(rest)
        if code.startswith("("):
            code = code[1:]
            while ")" not in code:
                words.append(code)
                i += 1
                if i >= len(lines):
                    raise Refused("an import of %s is never closed" % m.group(2))
                code = take(lines[i])
            words.append(code[:code.index(")")])
        else:
            while code.endswith("\\"):
                words.append(code[:-1])
                i += 1
                if i >= len(lines):
                    raise Refused("an import of %s is never closed" % m.group(2))
                code = take(lines[i])
            words.append(code)
        names = []
        for word in ",".join(words).split(","):
            word = word.split()
            if len(word) == 1:
                names.append((word[0], ""))
            elif len(word) == 3 and word[1] == "as":
                names.append((word[0], word[2]))
            elif word:
                raise Refused("line %d: an import this tool cannot read: %s" % (first + 1, lines[first]))
        out.append(Import(first, i, m.group(1), m.group(2), tuple(names), tuple(comments)))
        i += 1
    return out


def import_text(indent: str, module: str, names) -> list[str]:
    """The lines of one import statement."""
    words = [n if not alias else "%s as %s" % (n, alias) for n, alias in names]
    line = "%sfrom %s import %s" % (indent, module, ", ".join(words))
    if len(line) <= WIDTH:
        return [line]
    out, row = ["%sfrom %s import (" % (indent, module)], ""
    for word in words:
        if row and len(indent) + 4 + len(row) + 1 + len(word) + 1 > WIDTH:
            out.append(indent + "    " + row)
            row = ""
        row += (" " if row else "") + word + ","
    return out + [indent + "    " + row, indent + ")"]


NAMED_RE = re.compile(r"^(?:comptime|def|struct)\s+(\w+)")


class Block(NamedTuple):
    name: str
    gap: int                 # blank lines before it
    lines: tuple             # its comments, decorators and text


def spans(lines: list[str]) -> list[tuple[str, int, int, int]]:
    """[(name, the first line of its comments and decorators, blank lines before that, one past its last line)] of a
    module's definitions, in order. A definition runs to the comments of the next one, less the blank lines between."""
    inside = in_text(lines)
    starts = [i for i, line in enumerate(lines) if not inside[i] and NAMED_RE.match(line)]
    leads = []
    for i in starts:
        k = i
        while k > 0 and not inside[k - 1] and lines[k - 1][:1] in ("#", "@"):
            k -= 1
        leads.append(k)
    out = []
    for n, (lead, start) in enumerate(zip(leads, starts)):
        end = leads[n + 1] if n + 1 < len(leads) else len(lines)
        while end > start + 1 and not lines[end - 1].strip():
            end -= 1
        gap = 0
        while lead - gap > 0 and not lines[lead - gap - 1].strip():
            gap += 1
        out.append((NAMED_RE.match(lines[start]).group(1), lead, gap, end))
    return out


def blocks(text: str) -> tuple[list[str], list[Block]]:
    """(the lines before the first definition, the definitions in order) of a module. A definition carries the comment and
    decorator lines that touch it."""
    lines = text.rstrip("\n").split("\n")
    found = spans(lines)
    if not found:
        return lines, []
    head = lines[:found[0][1]]
    while head and not head[-1].strip():
        head.pop()
    return head, [Block(name, gap, tuple(lines[lead:end])) for name, lead, gap, end in found]


def own_count(lines) -> int:
    """How many of a definition's LINES (as `blocks` cuts them) are its own: its comments, its decorators and its
    statement with its body, without what follows the body at the margin (a section's comment, an import, which belong
    to the file and not to the definition before them)."""
    lines = list(lines)
    inside = in_text(lines)
    start = next(i for i, line in enumerate(lines) if not inside[i] and NAMED_RE.match(line))
    # the statement's own lines: until its brackets close (a signature or a value over several lines)
    depth, last = 0, start
    while True:
        code = re.sub(r'"(?:[^"\\]|\\.)*"', '""', code_part(lines[last]))
        depth += sum(code.count(c) for c in "([{") - sum(code.count(c) for c in ")]}")
        if depth <= 0 or last + 1 >= len(lines):
            break
        last += 1
    # its body: the indented lines, and the lines of a text that began in it; a comment at the margin between two of
    # them is inside the body; the first code at the margin ends it
    for k in range(last + 1, len(lines)):
        if inside[k] or lines[k][:1] in (" ", "\t"):
            if lines[k].strip():
                last = k
        elif lines[k].strip() and not lines[k].startswith("#"):
            break
    return last + 1


def signature(block: Block) -> str:
    """A function's name, parameters and answer on one line, without comments: what its callers depend on."""
    inside = in_text(list(block.lines))
    start = next(i for i, line in enumerate(block.lines) if not inside[i] and NAMED_RE.match(line))
    said, depth = [], 0
    for line in block.lines[start:]:
        code = code_part(line)
        said.append(code)
        depth += sum(code.count(c) for c in "([{") - sum(code.count(c) for c in ")]}")
        if depth <= 0:
            break
    return " ".join(" ".join(said).split())


def words_of(block: Block) -> set[str]:
    """The identifiers of a definition's code (no comment, no docstring, no string)."""
    text = "\n".join(line for line in block.lines if not line.lstrip().startswith("#"))
    text = re.sub(r'"""[\s\S]*?"""', " ", text)
    text = "\n".join(code_part(line) for line in text.split("\n"))
    return set(re.findall(r"[A-Za-z_]\w*", re.sub(r'"(?:[^"\\]|\\.)*"', " ", text)))


# ---------------------------------------------------------------- the checkout

class Tree:
    """The files under ROOT, some given in the place of what the disk holds."""

    def __init__(self, root: Path, given: dict | None = None):
        self.root, self.given = Path(root), dict(given or {})

    def has(self, rel: str) -> bool:
        return rel in self.given or (self.root / rel).is_file()

    def text(self, rel: str) -> str:
        return self.given[rel] if rel in self.given else (self.root / rel).read_text(encoding="utf-8")

    def with_(self, given: dict) -> "Tree":
        return Tree(self.root, {**self.given, **given})

    def files(self, suffix: str) -> list[str]:
        try:
            listed = subprocess.run(["git", "-C", str(self.root), "ls-files", "-co", "--exclude-standard", "-z", "--",
                                     "*" + suffix], check=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            names = [n for n in listed.stdout.decode().split("\0") if n]
        except (OSError, subprocess.CalledProcessError):
            names = [p.relative_to(self.root).as_posix() for p in self.root.rglob("*" + suffix)]
        return sorted({n for n in names if self.has(n)} | {n for n in self.given if n.endswith(suffix)})


# ---------------------------------------------------------------- 3. the edits

#: what each family says (core/abi/abi_reads.mojo): the rows that were the host door's `_fit_steps` (by
#: core/member_y_columns.mojo's two lists), `member_answers_there` and `member_host_call_result`, the C library's
#: `_member_reads_inside` and `_fit_answer_there` (by core/device_array_rule.mojo `member_fit_labels_there`), and
#: core/held_state_fit.mojo's `state_fit_reads_y`. A family answered by several member files has a row a file: ForecastX's
#: kinds, of which Prophet alone reads its X, the times
READS = {
    # (lane w1431: MEMBERS is kind-exact, said on a line of its own of a live Ridge state: `_linear_member`)
    # (lane w1443: and SCORE_MEMBERS, on that line; lane w1445: of a generalized linear regressor's state too)
    "src/glm/linear_member.mojo": "Y_COLUMNS MEMBERS SCORE_MEMBERS",
    "src/x_linear/linext_member.mojo": "Y_COLUMNS",
    # (lane w1431: MEMBERS is kind-exact, said on a line of its own of a live generalized linear regressor's state)
    "src/x_linear/xlinear_member.mojo": "Y_COLUMNS Y_SPLIT MEMBERS SCORE_MEMBERS",
    "src/decomposition/pls_member.mojo": "Y_COLUMNS INVERSE PAIR",
    "src/gbdt/gbdt_member.mojo": "Y_COLUMNS",
    "src/ensemble/forest_member_run.mojo": "Y_COLUMNS LABEL_COLUMNS",
    "src/x_prep/dummy_member.mojo": "Y_COLUMNS LABEL_COLUMNS",
    "src/kernel_methods/kernel_ridge_member.mojo": "Y_COLUMNS SQUARE",
    "src/svm/kernel_svm_member.mojo": "SQUARE",
    "src/tsa/forecast_member.mojo": "Y_COLUMNS RESULT_THERE SERIES",
    "src/sequence/forecast_seq_member.mojo": "Y_COLUMNS RESULT_THERE SERIES",
    "src/training/mlp_member.mojo": "Y_COLUMNS",
    "src/tsa/forecast_x_member.mojo": "Y_COLUMNS RESULT_THERE SERIES",
    "src/tsa/prophet_member_form.mojo": "Y_COLUMNS RESULT_THERE TIMES",
    "src/tsa/autoarima_member.mojo": "Y_COLUMNS RESULT_THERE",
    "src/gaussian_process/gp_member.mojo": "Y_COLUMNS STD UNFITTED",
    "src/sequence/sequential_member.mojo": "Y_COLUMNS",
    "src/sequence/sequence_member.mojo": "RESULT_THERE",
    "src/preprocessing/scaler_member.mojo": "INVERSE",
    "src/decomposition/decomposition_member.mojo": "INVERSE",
    "src/decomposition/xdecomp_member.mojo": "INVERSE",
    "src/signal/csp_member.mojo": "INVERSE",
    "src/x_prep/prep_member.mojo": "Y_COLUMNS Y_SPLIT INVERSE PAIR UNFITTED",
    "src/statespace/statespace_member.mojo": "RESULT_THERE UNFITTED",
    "src/model_selection/split_member.mojo": "PAIR UNFITTED",
    "src/mcrisk/copula_member.mojo": "UNFITTED RESULT_THERE",   # (lane w1332: a copula's draws stay where `rvs` made them)
    "src/x_fft/sht_member.mojo": "UNFITTED",
    "src/survival/survival_member.mojo": "RESULT_THERE WIDE QUERY:8",   # (SURV_Q_COX_RESIDUALS)
    "src/survx/survx_member.mojo": "Y_COLUMNS RESULT_THERE WIDE Y_ALONE",
    "src/causal/causal_member.mojo": "RESULT_THERE Y_WIDE Y_ALONE",
    "src/signal/signal_member.mojo": "RESULT_THERE WIDE X_ROUNDED",
    "src/geostat/geostat_member.mojo": "RESULT_THERE",
    "src/cluster/neighbors_member.mojo": "RESULT_THERE",
    "src/spectral/spectral_member.mojo": "SQUARE FIT_LABELS",
    "src/cluster/xneighbors_member.mojo": "SQUARE RESULT_THERE FIT_MARKS",
    "src/hierarchy/hierarchy_member.mojo": "SQUARE_FIT FIT_LABELS",
    "src/dbscan/density_member.mojo": "SQUARE_FIT FIT_LABELS",
    "src/x_cluster/xcluster_member.mojo": "SQUARE_FIT FIT_LABELS",
    "src/hdbscan/hdbscan_member.mojo": "SQUARE_FIT FIT_LABELS",
    "src/cluster/graph_member.mojo": "FIT_LABELS",
    "src/cluster/kmeans_member.mojo": "FIT_LABELS",
    "src/mixture/mixture_member.mojo": "FIT_LABELS",
    "src/isolation_forest/isolation_forest_member.mojo": "FIT_LABELS SCORES_EXACT",
}
READS_PLACE = "    if operation == MEMBER_OP_CAPABILITIES:\n"


def reads_value(words: str) -> tuple[str, list[str]]:
    """(the Mojo expression, the names it uses) of a READS row."""
    parts, names = [], []
    for word in words.split():
        if word.startswith("QUERY:"):
            parts.append("(%d << MEMBER_READS_QUERY_SHIFT)" % (int(word[6:]) + 1))
            names.append("MEMBER_READS_QUERY_SHIFT")
        else:
            parts.append("MEMBER_READS_" + word)
            names.append(parts[-1])
    return " | ".join(parts), names


def reads_line(words: str) -> str:
    return "        call[].reads = %s\n" % reads_value(words)[0]


#: (lane w1371) core/transport_abi.mojo has no edit: it is frozen, XP_DEV_DOOR's number is the leaf core/xp_dev_door.mojo
#: and its shape a row of the store's own schema (x_prep/store_transport_schema.mojo), both in the tree before the switch;
#: XP_OP_COUNT is not raised for an operation (that file's note). The switch adds the dispatch row and the wrappers.

#: {file: [(old, new), ...]}: OLD is there exactly once, or NEW is there already
EDITS: dict[str, list[tuple[str, str]]] = {
    ABI: [
        ("    var group_ids: MemberMatrix\n",
         "    var group_ids: MemberMatrix\n"
         "    # APPENDED (lane w1185; additive, the layout word does not move). MEMBER_OP_CAPABILITIES: what the kind reads from\n"
         "    # slots beyond its capability bits (core/abi/abi_reads.mojo), written by the member; 0 from one that says nothing.\n"
         "    var reads: Int\n"),
        ("        self.group_ids = MemberMatrix()\n",
         "        self.group_ids = MemberMatrix()\n        self.reads = 0\n"),
    ],
    "src/x_prep/store_transport_device.mojo": [
        ("from x_prep.wide_slot_device import below_device, wide_finite_device",
         "from core.xp_dev_door import XP_DEV_DOOR\n"
         "from x_prep.device_door import device_door  # lane w1185: device work of several steps, in one call\n"
         "from x_prep.wide_slot_device import below_device, wide_finite_device"),
        ("        return slot_votes_device(p, a[0], a[1])  # (lane w1132c) a vote's or a bag's answer from its members' slots\n",
         "        return slot_votes_device(p, a[0], a[1])  # (lane w1132c) a vote's or a bag's answer from its members' slots\n"
         "    if op == XP_DEV_DOOR:\n        return device_door(a, p)\n"),
    ],
    MAKE: [
        ("    return member_call(plan.member, MEMBER_OP_CAPABILITIES, probe)\n",
         "    return member_call(plan.member, MEMBER_OP_CAPABILITIES, probe)\n\n\n"
         "def member_host_said(plan: MemberPlan, state: Int, mut reads: Int) raises -> Int:\n"
         '    """`member_host_mask`, and into `reads` what the kind says beside it of what it reads from slots\n'
         '    (core/abi/abi_reads.mojo): the same one call."""\n'
         "    var probe = MemberCall(plan.route, state)\n"
         "    var mask = member_call(plan.member, MEMBER_OP_CAPABILITIES, probe)\n"
         "    reads = probe.reads\n"
         "    return mask\n"),
        ("    var record = MemberSchemaRecord()\n    try:\n        # the kind-exact capability mask",
         "    var record = MemberSchemaRecord()\n    var reads = 0\n    try:\n        # the kind-exact capability mask"),
        ("        record.mask = member_host_mask(plan, call.state)\n",
         "        record.mask = member_host_said(plan, call.state, reads)\n        record.reads = reads\n"
         "        record.door = host_door_ref()  # (core/host_door_words.mojo RESOLVED ONCE; nothing in the single library)\n"),
    ],
    "src/core/member_schema_state.mojo": [
        ("    var mask: Int\n    var name: String\n",
         "    var mask: Int\n    var reads: Int  # what the kind reads from slots (core/abi/abi_reads.mojo), said beside the mask\n"
         "    # the front's host door entry (core/host_door_words.mojo), read once when the record is made: a call of the\n"
         "    # state from another library goes through it with no lookup. Word 0: none (the single library; a record of no state)\n"
         "    var door: EntryRef\n"
         "    var name: String\n"),
        ("        self.mask = 0\n", "        self.mask = 0\n        self.reads = 0\n        self.door = entry_ref_unresolved()\n"),
    ],
    DOOR: [
        ("    MemberNamed, member_host_mask, member_host_nested,", "    MemberNamed, member_host_mask, member_host_said, member_host_nested,"),
        ("    record.mask = member_host_mask(plan, state)\n",
         "    var reads = 0\n    record.mask = member_host_said(plan, state, reads)\n    record.reads = reads\n"
         "    record.door = host_door_ref()  # (core/host_door_words.mojo RESOLVED ONCE; nothing in the single library)\n"),
        # (lane w1208: a fit's own y goes by the record's word; the two lists stay for a search's candidates, which have no
        # record; with them goes the import of the one family that the inverse_transform row below alone named)
        ("from core.member_y_columns import member_codes_wide, member_targets_wide  # several columns of y in a slot (`_y_stays`)\n"
         "from core.member_families import MEMBER_FAMILY_PLS  # lane w1145: `member_answers_there`\n",
         "# (lane w1185: which families read several columns of y in a slot is each one's own word, core/abi/abi_reads.mojo)\n"),
        ("each coded on its own (`member_codes_wide`)", "each coded on its own (MEMBER_READS_LABEL_COLUMNS)"),
        ("                                member_targets_wide(plan.family) or (plan.family == MEMBER_FAMILY_ENSEMBLE\n",
         "                                (record.reads & MEMBER_READS_Y_COLUMNS) != 0 or (plan.family == MEMBER_FAMILY_ENSEMBLE\n"),
        ("                                plan.family == MEMBER_FAMILY_XLINEAR or plan.family == MEMBER_FAMILY_PREP\n"
         "                                or meta_search_renews(plan) or meta_more_renews(plan)\n",
         "                                (record.reads & MEMBER_READS_Y_SPLIT) != 0\n"
         "                                or meta_search_renews(plan) or meta_more_renews(plan)\n"),
        ("                                member_codes_wide(plan.family) or multi_partial, marks or step_codes):\n",
         "                                (record.reads & MEMBER_READS_LABEL_COLUMNS) != 0 or multi_partial,\n"
         "                                marks or step_codes):\n"),
        ("    var mask = member_host_mask(plan, state)\n    # (lane w1132c) and an isolation forest's",
         "    var reads = 0\n    var mask = member_host_said(plan, state, reads)\n    # (lane w1132c) and an isolation forest's"),
        ("    var scores = plan.family == MEMBER_FAMILY_ISOLATION_FOREST and (\n",
         "    var scores = (reads & MEMBER_READS_SCORES_EXACT) != 0 and (\n"),
        ("    if operation == MEMBER_OP_INVERSE_TRANSFORM and (plan.family == MEMBER_FAMILY_SCALER\n"
         "            or plan.family == MEMBER_FAMILY_DECOMPOSITION or plan.family == MEMBER_FAMILY_XDECOMP\n"
         "            or plan.family == MEMBER_FAMILY_PLS or plan.family == MEMBER_FAMILY_PREP  # (lane w1145)\n"
         "            or plan.family == MEMBER_FAMILY_SIGNAL_SPATIAL):  # (lane w1178)\n",
         "    if operation == MEMBER_OP_INVERSE_TRANSFORM and (reads & MEMBER_READS_INVERSE) != 0:\n"),
        ("        if answers_there and (plan.family == MEMBER_FAMILY_SURVIVAL or plan.family == MEMBER_FAMILY_SURVX\n"
         "                              or plan.family == MEMBER_FAMILY_FORECAST_X  # (lane w1180: Croston's intervals)\n"
         "                              or plan.family == MEMBER_FAMILY_STATESPACE  # (lane w1180: a filter's means and covariances)\n"
         "                              or plan.family == MEMBER_FAMILY_FORECAST or plan.family == MEMBER_FAMILY_FORECAST_SEQ\n"
         "                              or plan.family == MEMBER_FAMILY_SEQUENCE  # (audit w1152a: hidden_sequence, step)\n"
         "                              # (lane w1178: a learner's scores and effects; a packet tree's level, node and signal; a kriging's\n"
         "                              # estimates and variances)\n"
         "                              or plan.family == MEMBER_FAMILY_CAUSAL or plan.family == MEMBER_FAMILY_SIGNAL\n"
         "                              or plan.family == MEMBER_FAMILY_GEOSTAT\n"
         "                              # (lane w1179: kneighbors_graph, cluster/knn_graph_there.mojo)\n"
         # (lane w1371: lane w1332 added the copulas; their member says RESULT_THERE now, READS above)
         "                              or plan.family == MEMBER_FAMILY_NEIGHBORS or plan.family == MEMBER_FAMILY_XNEIGHBORS\n"
         "                              # (lane w1332: a copula's draws, `rvs`)\n"
         "                              or plan.family == MEMBER_FAMILY_COPULA):\n",
         "        if answers_there and (record.reads & MEMBER_READS_RESULT_THERE) != 0:  # (the kind's own word)\n"),
    ],
    CAPI: [
        ("from core.device_array_rule import DEVICE_ARRAY_OWN, member_fit_labels_there\n",
         "from core.device_array_rule import DEVICE_ARRAY_OWN  # (whose list of fit_predict's families a Pipeline asks)\n"),
        ("            and not member_fit_labels_there(family, dtype)):\n",
         "            and not (dtype == MEMBER_I32 and (entry[].record.reads & MEMBER_READS_FIT_LABELS) != 0)\n"
         "            and not (dtype == MEMBER_I64 and (entry[].record.reads & MEMBER_READS_FIT_MARKS) != 0)):\n"),
        ("            var fits = op == MEMBER_OP_FIT or op == MEMBER_OP_PARTIAL_FIT\n"
         "            if (member_array_lent_method(family, query)",
         "            var fits = op == MEMBER_OP_FIT or op == MEMBER_OP_PARTIAL_FIT\n"
         "            var said = entry[].record.reads  # (core/abi/abi_reads.mojo: the kind's own words, kept at its construction)\n"
         "            if (member_array_lent_method(family, query)"),
        ("(not fits and not entry[].record.fitted and family != MEMBER_FAMILY_GP\n"
         "                                                          and family != MEMBER_FAMILY_PREP and family != MEMBER_FAMILY_STATESPACE\n"
         "                                                          and family != MEMBER_FAMILY_SPLIT  # (lane w1177: a splitter has none)\n"
         "                                                          # (lane w1178: nor have a copula or a spherical transform)\n"
         "                                                          and family != MEMBER_FAMILY_COPULA and family != MEMBER_FAMILY_FFT)\n",
         "(not fits and not entry[].record.fitted\n"
         "                                                          and (said & MEMBER_READS_UNFITTED) == 0)\n"),
        ("            if (entry[].record.precomputed and family != MEMBER_FAMILY_SPECTRAL and family != MEMBER_FAMILY_XNEIGHBORS\n"
         "                    and family != MEMBER_FAMILY_KERNEL_RIDGE and family != MEMBER_FAMILY_KERNEL_SVM\n"
         "                    and not (op == MEMBER_OP_FIT and (family == MEMBER_FAMILY_HIERARCHY or family == MEMBER_FAMILY_DENSITY\n"
         "                                                      or family == MEMBER_FAMILY_XCLUSTER or family == MEMBER_FAMILY_HDBSCAN))):\n",
         "            if (entry[].record.precomputed and (said & MEMBER_READS_SQUARE) == 0\n"
         "                    and not (op == MEMBER_OP_FIT and (said & MEMBER_READS_SQUARE_FIT) != 0)):\n"),
        ("            var alone = (family == MEMBER_FAMILY_SCALER or family == MEMBER_FAMILY_DECOMPOSITION\n"
         "                         or family == MEMBER_FAMILY_XDECOMP  # (whose inverse_transform reads a slot as the transform does)\n"
         "                         or family == MEMBER_FAMILY_PLS or family == MEMBER_FAMILY_PREP  # (lane w1145)\n"
         "                         or family == MEMBER_FAMILY_SIGNAL_SPATIAL)  # (lane w1178: CSP's)\n",
         "            var alone = (said & MEMBER_READS_INVERSE) != 0  # (whose inverse_transform reads a slot as the transform does)\n"),
        ("                MEMBER_OP_PREDICT if op == MEMBER_OP_PREDICT_STD and family == MEMBER_FAMILY_GP else op)\n",
         "                MEMBER_OP_PREDICT if op == MEMBER_OP_PREDICT_STD and (said & MEMBER_READS_STD) != 0 else op)\n"),
        # (lane w1208: a fit's y under splits is core/held_state_fit.mojo's rule since lane w1196: its edit is below)
        ("                if family == MEMBER_FAMILY_FORECAST or family == MEMBER_FAMILY_FORECAST_SEQ:\n"
         "                    # (lane w1132d) bit 32 alone",
         "                if (said & MEMBER_READS_SERIES) != 0:\n                    # (lane w1132d) bit 32 alone"),
        # (lane w1208: Croston's and GARCH's series is the row above now, their member's SERIES; Prophet's member alone says TIMES)
        ("                if family == MEMBER_FAMILY_FORECAST_X:\n"
         "                    # (lane w1180) the same of Croston's and GARCH's; the family's other kinds do not say that their fit reads one\n"
         "                    _put(reads, 32 if y_too and op == MEMBER_OP_FIT else 0)\n"
         "                    if not entry[].record.fit_no_x:\n"
         "                        # Prophet's, whose X is its times: a vector (512) of float32, int32 or float64 numbers (16), at a fit\n"
         "                        # and at a predict, and a fit's series beside them\n"
         "                        _put(reads, 1 | 16 | 512 | (2 if y_too else 0))\n"
         "                    return CAPI_OK\n",
         "                if (said & MEMBER_READS_TIMES) != 0:\n"
         "                    # (lane w1180) Prophet's, whose X is its times: a vector (512) of float32, int32 or float64 numbers (16), at a\n"
         "                    # fit and at a predict, and a fit's series beside them\n"
         "                    _put(reads, 1 | 16 | 512 | (2 if y_too else 0))\n"
         "                    return CAPI_OK\n"),
        ("                var wide_too = ((family == MEMBER_FAMILY_SURVIVAL or family == MEMBER_FAMILY_SURVX or family == MEMBER_FAMILY_SIGNAL)\n"
         "                                and (mask & MEMBER_X_AS_GIVEN) != 0) or family == MEMBER_FAMILY_CAUSAL\n",
         "                var wide_too = ((said & MEMBER_READS_WIDE) != 0 and (mask & MEMBER_X_AS_GIVEN) != 0) or (\n"
         "                    said & MEMBER_READS_Y_WIDE) != 0\n"),
        ("and (entry[].record.fit_no_x or family == MEMBER_FAMILY_SURVX\n"
         "                                                                   or family == MEMBER_FAMILY_CAUSAL)\n",
         "and (\n                    entry[].record.fit_no_x or (said & MEMBER_READS_Y_ALONE) != 0)\n"),
        # (RegressOut's covariates at a transform; no preparation class that reads a y in a slot has an inverse_transform, for
        # which `asked` is TRANSFORM too)
        ("                    # (lane w1177: and the labels a splitter's `split` reads)\n"
         "                    ((family == MEMBER_FAMILY_PLS or family == MEMBER_FAMILY_SPLIT) and asked == MEMBER_OP_TRANSFORM)\n"
         "                    # (lane w1179) RegressOut's covariates at a transform; TargetEncoder's takes no y\n"
         "                    or (family == MEMBER_FAMILY_PREP and op == MEMBER_OP_TRANSFORM)\n"
         "                    or (family == MEMBER_FAMILY_SURVIVAL and query == 8))\n",
         "                    # (lanes w1177, w1179: the labels a splitter's `split` reads and RegressOut's covariates too)\n"
         "                    ((said & MEMBER_READS_PAIR) != 0 and asked == MEMBER_OP_TRANSFORM)\n"
         "                    or (query >= 0 and said >> MEMBER_READS_QUERY_SHIFT == query + 1))\n"),
        ("                if (mask & (MEMBER_X_AS_GIVEN | MEMBER_X_FP_WORDS)) == 0 or family == MEMBER_FAMILY_SIGNAL:\n",
         "                if (mask & (MEMBER_X_AS_GIVEN | MEMBER_X_FP_WORDS)) == 0 or (said & MEMBER_READS_X_ROUNDED) != 0:\n"),
        # (audit w1185a) the front's host door entry, published where the root publishes its own entries (once per
        # process) and after each construction at the front (core/host_door_publish.mojo: nothing in the single library)
        ("    member_late_publish(NESTED_COVARIANCE_LATE_KEY, nested_covariance_v1)\n",
         "    member_late_publish(NESTED_COVARIANCE_LATE_KEY, nested_covariance_v1)\n"
         "    host_door_publish()  # the entry a unit runs the host door's bodies through (core/host_door_words.mojo)\n"),
        ("    try:\n        if len(member_state_find(handle)[].record.devices) > 0:\n            _devices_publish()\n",
         "    host_door_publish()  # (a caller that made no handshake: a repeat is one lock and a scan of a few entries)\n"
         "    try:\n        if len(member_state_find(handle)[].record.devices) > 0:\n            _devices_publish()\n"),
        # (and before each of the three loads: a loaded class may call a door body while it is being loaded)
        ("            member_state_publish_loads()\n",
         "            host_door_publish()  # before a load: the classes it makes call the host door's bodies through it\n"
         "            member_state_publish_loads()\n", 3),
        # (audit w1185aa) and where a caller that made no handshake may begin otherwise: a construction from raw words (no
        # publication followed it, so its fit, which worked before, was refused), and a function call by number (its rows
        # may make and fit an estimator of their own). The function call asks its plan, one acquire load, and publishes at
        # the function's first call alone (lane w1410: it asked the C entries' table, a named-slot fetch a call)
        ("            _put(state, member_state_new(family, params, n_params, device))\n",
         "            host_door_publish()  # before the state: its record keeps the entry (a repeat is one lock and a short scan)\n"
         "            _put(state, member_state_new(family, params, n_params, device))\n"),
        # (lane w1371: the call is `function_run_planned` over the plan read once since lane w1351)
        ("        handle = function_run_planned(planned, named.keys, named.values, given.keys, given.views, outs.views, values,\n",
         "        if not function_plan_door_seen(planned):\n"
         "            _function_door_first(planned)  # a caller that made no handshake: a function may fit an estimator it makes itself\n"
         "        handle = function_run_planned(planned, named.keys, named.values, given.keys, given.views, outs.views, values,\n"),
        # (audit w1185a) the families' refusals as one constant (core/guards_gathered.mojo): every family's in the single
        # library, none in a split front, whose units assert their own, so a family's new refusal rebuilds no front
        ("".join("from core.experiment_guards_%s import %s_GUARDS_OK\n" % (f, f.upper()) for f in GUARDED),
         "from core.guards_gathered import FAMILY_GUARDS_OK  # every family's experiment-define refusals (its note says "
         "why one constant)\n"),
        ("".join('    comptime assert %s_GUARDS_OK, "invalid integrated experiment configuration (%s guards)"\n'
                 % (f.upper(), f) for f in GUARDED),
         "    comptime assert FAMILY_GUARDS_OK, \"invalid integrated experiment configuration (a family's guards)\"\n"),
    ],
    # (lane w1208) one rule for a fit's y in a slot (lane w1196), asked by the C door and by the holders of a nested fit: its
    # row of families is the kind's word too
    "src/core/held_state_fit.mojo": [
        ("from core.member_families import MEMBER_FAMILY_PREP, MEMBER_FAMILY_XLINEAR\n",
         "from core.abi.abi_reads import MEMBER_READS_Y_SPLIT\n"),
        ("    return (entry[].plan.family == MEMBER_FAMILY_XLINEAR or entry[].plan.family == MEMBER_FAMILY_PREP\n",
         "    return ((record.reads & MEMBER_READS_Y_SPLIT) != 0\n"),
    ],
    # (lane w1208) the two lists that stay, for a composition that asks of a member by its family's number
    "src/core/member_y_columns.mojo": [
        ("a leaf of its own since lane\nw1177, when a search asked it of its candidates as the host door asks it of a fit): the capability",
         "a leaf of its own since lane\nw1177): a search asks it of its candidates, which have no record; a fit's own y goes by the words its family says,\n"
         "MEMBER_READS_Y_COLUMNS and MEMBER_READS_LABEL_COLUMNS (core/abi/abi_reads.mojo), and\n"
         "tools/tests/test_abi_split_apply.py holds these lists and those words equal. The capability"),
    ],
    "src/core/device_array_rule.mojo": [
        ("    a caller may hand such a slot: THE LIST, asked by a session's fit_predict (capi/mojolearn_core_capi.mojo\n"
         "    `_fit_answer_there`) and by a Pipeline that ends in such a kind (ensemble/ensemble_member.mojo `_pipe_slot_bits`). `dtype`:\n",
         "    a caller may hand such a slot: THE LIST, asked by a Pipeline that ends in such a kind (ensemble/ensemble_member.mojo\n"
         "    `_pipe_slot_bits`); a session's fit_predict reads the kind's own words, MEMBER_READS_FIT_LABELS and\n"
         "    MEMBER_READS_FIT_MARKS (core/abi/abi_reads.mojo; tools/tests/test_abi_split_apply.py holds both equal). `dtype`:\n"),
    ],
    # (lane w1208) what the two arms whose fault moves (FAULTS below) say of themselves
    "tools/identity_lanes/coverage_sabotage.tsv": [
        ("Lane w1090i: core/member_y_columns.mojo member_codes_wide answers that no family reads several label columns in a slot:",
         "Lane w1090i: core/member_host_door.mojo _fit_steps takes it that no family reads several label columns in a slot:"),
        ("Lane w1132c: core/member_y_columns.mojo member_targets_wide leaves the dummies out:",
         "Lane w1132c: x_prep/dummy_member.mojo does not say that its fit reads several columns of targets in a slot:"),
    ],
    "src/core/guards_gathered.mojo": [
        ("from core.experiment_guards_neural import NEURAL_GUARDS_OK\n",
         "from core.experiment_guards_metrics import METRICS_GUARDS_OK\nfrom core.experiment_guards_neural import NEURAL_GUARDS_OK\n"
         "from core.experiment_guards_prep import PREP_GUARDS_OK\n"),
        ("and SERIES_GUARDS_OK and TREES_GUARDS_OK)\n",
         "and SERIES_GUARDS_OK and TREES_GUARDS_OK\n                             and METRICS_GUARDS_OK and PREP_GUARDS_OK)\n"),
    ],
    **{"src/capi/split/unit_%s.mojo" % unit: [
        ("from core.experiment_guards_base import BASE_GUARDS_OK\n",
         "from core.experiment_guards_base import BASE_GUARDS_OK\nfrom core.experiment_guards_%s import %s_GUARDS_OK\n"
         % (family, family.upper())),
        ('    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"\n',
         '    comptime assert BASE_GUARDS_OK, "invalid integrated experiment configuration (base guards)"\n'
         '    comptime assert %s_GUARDS_OK, "invalid integrated experiment configuration (%s guards)"\n'
         % (family.upper(), family))]
       for unit, family in (("prep", "prep"), ("prepfn", "prep"), ("prepsel", "prep"), ("metricsfn", "metrics"))},
    "tools/ops/layering.json": [
        ('   {"module": "core/member_abi.mojo", "reason": "',
         '   {"module": "core/abi/__init__.mojo", "reason": "the package initializer of core/abi/: compiled with '
         'core/abi/abi_core.mojo; it imports nothing"},\n'
         '   {"module": "core/abi/abi_core.mojo", "reason": "FROZEN (a new name goes to a topic file beside it): '),
    ],
    "docs/ARCHITECTURE.md": [
        ("| Add a language package | No numerical library rebuilt |\n",
         "| Add a language package | No numerical library rebuilt |\n"
         "| Add a word to one topic of the member interface | Only the libraries that import the topic rebuilt |\n"
         "| Change a device I/O body | Only the library that owns the device store rebuilt |\n"
         "| Say that one family reads one more thing from a slot | Only that family's library rebuilt |\n"
         "| Refuse one family's removed experiment | Only that family's libraries rebuilt, and no front |\n"
         "| Change a body of the host door | Only the front rebuilt |\n"),
    ],
    "tools/ops/untangle_demo.py": [
        ("def _of_the_laws(unit: str) -> bool:\n",
         "#: lane w1185, after tools/ops/abi_split_apply.py: a word of a topic, a body behind the store's table, a family's own word\n"
         "#: of what it reads from slots, a family's own refusal\n"
         'ABI_TOPIC, ABI_WORD = "src/core/abi/abi_series.mojo", "\\ncomptime MEMBER_UNTANGLE_DEMO = 1\\n"\n'
         'BODY_FILE, BODY_OLD, BODY_NEW = "src/x_prep/device_door.mojo", "max(words, 1)", "max(1, words)"\n'
         'READS_FILE = "src/kernel_methods/kernel_ridge_member.mojo"\n'
         'READS_OLD = "call[].reads = MEMBER_READS_Y_COLUMNS | MEMBER_READS_SQUARE"\n'
         'READS_NEW = "call[].reads = MEMBER_READS_SQUARE | MEMBER_READS_Y_COLUMNS"\n'
         'GUARD_FILE, GUARD_OLD = "src/core/experiment_guards_prep.mojo", "    return True\\n"\n'
         "GUARD_NEW = '    comptime assert not is_defined[\"MOJOLEARN_UNTANGLE_DEMO\"](), \"removed\"\\n' + GUARD_OLD\n"
         "#: (audit w1185a) a statement of a body of the host door, which the front alone compiles (core/host_door_words.mojo)\n"
         'HOST_DOOR_FILE = "src/core/member_host_door.mojo"\n'
         'HOST_DOOR_OLD, HOST_DOOR_NEW = "return 1 if cols == 1 else 2", "return 2 if cols != 1 else 1"\n\n\n'
         "def edit_door_body(tree: Path) -> None:\n"
         '    """A statement of a body of the host door: a rank read with its test turned round."""\n'
         "    _replace_once(tree, HOST_DOOR_FILE, HOST_DOOR_OLD, HOST_DOOR_NEW)\n\n\n"
         "def edit_abi_word(tree: Path) -> None:\n"
         '    """One word added to one topic of the member interface."""\n'
         '    with open(tree / ABI_TOPIC, "a") as fh:\n        fh.write(ABI_WORD)\n\n\n'
         "def edit_device_body(tree: Path) -> None:\n"
         '    """A statement of a body behind the store\'s table."""\n'
         "    _replace_once(tree, BODY_FILE, BODY_OLD, BODY_NEW)\n\n\n"
         "def edit_reads_row(tree: Path) -> None:\n"
         '    """What one family says of its reads from slots."""\n'
         "    _replace_once(tree, READS_FILE, READS_OLD, READS_NEW)\n\n\n"
         "def edit_guard(tree: Path) -> None:\n"
         '    """One refusal of one family."""\n'
         "    _replace_once(tree, GUARD_FILE, GUARD_OLD, GUARD_NEW)\n\n\n"
         "def _of_the_laws(unit: str) -> bool:\n"),
        ('    "language": Example("Add a language package", edit_language, False, lambda u: False),\n',
         '    "language": Example("Add a language package", edit_language, False, lambda u: False),\n'
         "    # (lane w1185: the libraries that import the topic, a forecaster's flags, are what it reaches. Audit w1185a: the\n"
         "    # forecasters' members are the nnmodels unit's, tools/ops/capi_units.json families 37 and 43, which must move;\n"
         "    # series holds the ForecastX, sequential Monte Carlo and state-space families, which read the same flags)\n"
         '    "abi_word": Example("Add a word to one topic of the member interface", edit_abi_word, False,\n'
         '                        lambda u: u in ("front", "nnmodels", "series"), ("nnmodels",)),\n'
         '    "device_body": Example("Change a device I/O body", edit_device_body, False, lambda u: u == "prep", ("prep",)),\n'
         '    "reads_row": Example("Say that one family reads one more thing from a slot", edit_reads_row, False,\n'
         '                         lambda u: u == "kernel", ("kernel",)),\n'
         "    # (audit w1185a: a split front asserts no family's refusals, core/guards_gathered.mojo; the family's units do)\n"
         '    "guard": Example("Refuse one family\'s removed experiment", edit_guard, False,\n'
         '                     lambda u: u.startswith("prep"), ("prep", "prepfn", "prepsel")),\n'
         "    # (audit w1185a: every other library calls the door's bodies through the entry its states' records keep; a\n"
         "    # library counted here beside the front still imports the door: tools/ops/abi_split_apply.py --matrix names\n"
         "    # the file)\n"
         '    "door_body": Example("Change a body of the host door", edit_door_body, False, lambda u: u == "front",\n'
         '                         ("front",)),\n'),
    ],
    "tools/tests/test_untangle_demo.py": [
        ("DEMO.LAW_BODY, DEMO.LAW_RULES, DEMO.TEST_FILE, DEMO.TEMPLATES_FILE, DEMO.SCHEMA_FILE,\n",
         "DEMO.LAW_BODY, DEMO.LAW_RULES, DEMO.TEST_FILE, DEMO.TEMPLATES_FILE, DEMO.SCHEMA_FILE,\n"
         "                DEMO.ABI_TOPIC, DEMO.BODY_FILE, DEMO.READS_FILE, DEMO.GUARD_FILE, DEMO.HOST_DOOR_FILE,\n"),
        ('    ("fast_kernel", [DEMO.FAST_FILE]),\n',
         '    ("fast_kernel", [DEMO.FAST_FILE]),\n    ("abi_word", [DEMO.ABI_TOPIC]),\n    ("device_body", [DEMO.BODY_FILE]),\n'
         '    ("reads_row", [DEMO.READS_FILE]),\n    ("guard", [DEMO.GUARD_FILE]),\n'
         '    ("door_body", [DEMO.HOST_DOOR_FILE]),\n'),
    ],
}
#: {file: [(module, names), ...]}: imports the edits above need
ADDED_IMPORTS = {
    DOOR: [("core.abi.abi_reads", ("MEMBER_READS_INVERSE", "MEMBER_READS_LABEL_COLUMNS", "MEMBER_READS_RESULT_THERE",
                                   "MEMBER_READS_SCORES_EXACT", "MEMBER_READS_Y_COLUMNS", "MEMBER_READS_Y_SPLIT")),
           ("core.host_door_ref", ("host_door_ref",))],
    CAPI: [("core.abi.abi_reads", ("MEMBER_READS_FIT_LABELS", "MEMBER_READS_FIT_MARKS", "MEMBER_READS_INVERSE",
                                   "MEMBER_READS_PAIR", "MEMBER_READS_QUERY_SHIFT", "MEMBER_READS_SERIES",
                                   "MEMBER_READS_SQUARE", "MEMBER_READS_SQUARE_FIT", "MEMBER_READS_STD", "MEMBER_READS_TIMES",
                                   "MEMBER_READS_UNFITTED", "MEMBER_READS_WIDE", "MEMBER_READS_X_ROUNDED",
                                   "MEMBER_READS_Y_ALONE", "MEMBER_READS_Y_WIDE")),
           ("core.host_door_publish", ("host_door_publish",))],
    MAKE: [("core.host_door_ref", ("host_door_ref",))],
    "src/core/member_schema_state.mojo": [("core.entry_table", ("EntryRef", "entry_ref_unresolved"))],
}
#: the state table holds the record, which gains two words: its slot's name and version move together, and so does every
#: mention of the name (SLOT_NAMED: the files that say it in a note)
SLOT_FILE = "src/core/member_state_entry.mojo"
SLOT_RE = re.compile(r'^(comptime _TABLE = SharedSlot\[MemberStateTable, "MojolearnMemberStateTableV)(\d+)(", )(\d+)(\]  # )', re.M)
SLOT_SAID = "MemberSchemaRecord gained `reads` and `door`"
SLOT_NAME = "MojolearnMemberStateTableV"
SLOT_NAMED = (SLOT_FILE, "src/core/member_state_table.mojo", "src/ensemble/ensemble_member.mojo", "src/capi/README.md")

#: the fault patches whose changed line an edit takes away: {patch: (file, [(line of the switched file, the faulty line)])}
FAULTS = {
    "src/core/sabotage/w1132c_dummy_outputs_at_home.patch": ("src/x_prep/dummy_member.mojo", [
        (reads_line("Y_COLUMNS LABEL_COLUMNS"),
         "        call[].reads = MEMBER_READS_LABEL_COLUMNS  # SABOTAGE w1132c-dummy-outputs-at-home: a DummyRegressor's "
         "targets of several columns come home\n")]),
    "src/core/sabotage/w1090i_label_columns_at_home.patch": (DOOR, [
        ("                                (record.reads & MEMBER_READS_LABEL_COLUMNS) != 0 or multi_partial,\n",
         "                                False or multi_partial,  # SABOTAGE w1090i-label-columns-at-home (lane w1090i): "
         "several label columns are coded on the host\n")]),
    # (audit w1185aa: its changed line is the first line of an edit's OLD text, so it could not be cut again by itself)
    "src/core/sabotage/w1132_answers_at_home.patch": (DOOR, [
        ("    var mask = member_host_said(plan, state, reads)\n",
         "    var mask = 0 * member_host_said(plan, state, reads)  # SABOTAGE w1132-answers-at-home: every estimator's answer "
         "comes to host words\n")]),
    "src/core/sabotage/w1152a_query_answers_at_home.patch": ("src/sequence/sequence_member.mojo", [
        (reads_line("RESULT_THERE"),
         "        call[].reads = 0  # SABOTAGE w1152a-query-answers-at-home: a recurrent query's answers are brought home\n")]),
    "src/capi/sabotage/w1132c_float64_at_home.patch": (CAPI, [
        ("                var wide_too = ((said & MEMBER_READS_WIDE) != 0 and (mask & MEMBER_X_AS_GIVEN) != 0) or (\n",
         "                var wide_too = (  # SABOTAGE w1132c-float64-at-home: no state is lent float64 words, but a causal learner's y\n")]),
    # (lane w1208: these three change a line inside an edit's OLD text)
    "src/capi/sabotage/w1180_series_at_home.patch": (CAPI, [
        ("                    _put(reads, 32 if y_too and op == MEMBER_OP_FIT else 0)\n",
         "                    _put(reads, 32 if y_too and op == MEMBER_OP_FIT and family != MEMBER_FAMILY_FORECAST_X else 0)  # SABOTAGE "
         "w1180-series-at-home: neither Croston's fit nor GARCH's is lent its series\n")]),
    "src/capi/sabotage/w1180_prophet_times_at_home.patch": (CAPI, [
        ("                    _put(reads, 1 | 16 | 512 | (2 if y_too else 0))\n",
         "                    _put(reads, 0)  # SABOTAGE w1180-prophet-times-at-home: a Prophet model is lent neither\n")]),
    "src/core/sabotage/w1179_graph_at_home.patch": (DOOR, [
        ("        if answers_there and (record.reads & MEMBER_READS_RESULT_THERE) != 0:  # (the kind's own word)\n",
         "        if (answers_there and (record.reads & MEMBER_READS_RESULT_THERE) != 0 and plan.family != MEMBER_FAMILY_NEIGHBORS\n"
         "                and plan.family != MEMBER_FAMILY_XNEIGHBORS):  # SABOTAGE w1179-graph-at-home: kneighbors_graph's arrays are asked "
         "as host words\n")]),
    "src/capi/sabotage/w1132c_predict_std_rows_at_home.patch": (CAPI, [
        ("                MEMBER_OP_PREDICT if op == MEMBER_OP_PREDICT_STD and (said & MEMBER_READS_STD) != 0 else op)\n",
         "                op)  # SABOTAGE w1132c-predict-std-rows-at-home: predict_std is asked a bit no operation of its name "
         "has\n")]),
    "src/capi/sabotage/w1025_matrix_home.patch": (CAPI, [
        ("            if (entry[].record.precomputed and (said & MEMBER_READS_SQUARE) == 0\n"
         "                    and not (op == MEMBER_OP_FIT and (said & MEMBER_READS_SQUARE_FIT) != 0)):\n",
         "            if entry[].record.precomputed:  # SABOTAGE w1025-matrix-home: no square matrix is read where it lies\n")]),
    "src/capi/sabotage/w1151a_fit_answers_at_home.patch": (CAPI, [
        ("            member_host_mask(entry[].plan, entry[].state) & MEMBER_FIT_OUTPUT_SLOT) == 0:\n",
         "            member_host_mask(entry[].plan, entry[].state) & MEMBER_FIT_OUTPUT_SLOT) >= 0:  # SABOTAGE "
         "w1151a-fit-answers-at-home: no fit makes a slot of its answer\n"),
        ("    var projects_there = (keeps and entry[].plan.family == MEMBER_FAMILY_DECOMPOSITION and query == "
         "MEMBER_OP_TRANSFORM\n",
         "    var projects_there = (keeps and entry[].plan.family < 0 and query == MEMBER_OP_TRANSFORM  # SABOTAGE "
         "w1151a-fit-answers-at-home: nor is a PCA's projection of unknown width left there\n"),
        ("                    and family != MEMBER_FAMILY_DECOMPOSITION)\n",
         "                    )  # SABOTAGE w1151a-fit-answers-at-home: nor one of a known width\n"),
        # (lane w1208: the C root names neither family: of every fit_predict, a KMeans's and a GaussianMixture's among them)
        ("            and not (dtype == MEMBER_I32 and (entry[].record.reads & MEMBER_READS_FIT_LABELS) != 0)\n",
         "            and not (dtype == MEMBER_I32 and entry[].record.reads < 0)  # SABOTAGE w1151a-fit-answers-at-home: nor the "
         "int32 labels of a fit_predict\n"),
        ("        if (keeps and m.second_in_weights and len(m.out_names) > 1 and call.y.given() and dtype == MEMBER_F32\n",
         "        if (keeps and m.second_in_weights and len(m.out_names) > 2 and call.y.given() and dtype == MEMBER_F32  # "
         "SABOTAGE w1151a-fit-answers-at-home: nor a pair\n")]),
}


def edited(rel: str, text: str, problems: list[str], elsewhere: str = "") -> str:
    """TEXT, the file REL, after step 3. ELSEWHERE: the text of the files REL's parts were cut into, where an edit made
    before the cut stands on a second run."""
    for old, new, *more in EDITS.get(rel, ()):
        want = more[0] if more else 1   # (a third word: the edit is made at that many places, all of them)
        # (ELSEWHERE: the files a part of REL was cut into; an edit made before the cut is there after it)
        if text.count(new) + elsewhere.count(new) >= want:
            continue
        n = text.count(old)
        if n != want:
            problems.append("EDIT %s: %d places%s for: %s" % (rel, n, "" if want == 1 else ", not %d" % want,
                                                              old.strip().split("\n")[0][:100]))
            continue
        text = text.replace(old, new)
    if rel in READS:
        line = reads_line(READS[rel])
        if READS_PLACE not in text:
            problems.append("EDIT %s: no MEMBER_OP_CAPABILITIES answer to say its reads in" % rel)
        elif "        call[].reads = " not in text:
            text = text.replace(READS_PLACE, READS_PLACE + line)
        text = with_import(text, "core.abi.abi_reads", reads_value(READS[rel])[1])
    for module, names in ADDED_IMPORTS.get(rel, ()):
        text = with_import(text, module, names)
    if rel == SLOT_FILE and SLOT_SAID not in text:
        text, n = SLOT_RE.subn(lambda m: "%s%d%s%d%sV%d (lane w1185: %s); " % (
            m.group(1), int(m.group(2)) + 1, m.group(3), int(m.group(4)) + 1, m.group(5), int(m.group(2)) + 1, SLOT_SAID), text)
        if n != 1:
            problems.append("EDIT %s: the state table's slot is not where it was" % rel)
    return text


def slot_move(text: str) -> tuple[str, str] | None:
    """(the state table's slot name as SLOT_FILE's TEXT has it, the name the switch gives it); None once it has moved."""
    m = SLOT_RE.search(text)
    if not m or SLOT_SAID in text:
        return None
    return SLOT_NAME + m.group(2), SLOT_NAME + str(int(m.group(2)) + 1)


def with_import(text: str, module: str, names) -> str:
    """TEXT importing NAMES of MODULE at module level, before its first import."""
    have = {n for s in imports(text) if s.module == module and not s.indent for n, _a in s.names}
    need = [(n, "") for n in dict.fromkeys(names) if n not in have]
    if not need:
        return text
    lines = text.split("\n")
    at = next((s.first for s in imports(text) if not s.indent), None)
    if at is None:  # (audit w1185aa) a file with no import: above its first definition, or at its end
        found = spans(lines)
        at = found[0][1] if found else len(text.rstrip("\n").split("\n"))
        return "\n".join(lines[:at] + import_text("", module, need) + ["", ""] + lines[at:])
    return "\n".join(lines[:at] + import_text("", module, need) + lines[at:])


# ---------------------------------------------------------------- 1. the facades become the files

def topic_files(tree: Tree, hub: str) -> list[str]:
    folder, prefix, core = HUBS[hub]
    found = [r for r in tree.files(".mojo") if r.startswith("%s/%s" % (folder, prefix))]
    return sorted(found, key=lambda r: (not r.endswith("/%s.mojo" % core), r))


def is_split(tree: Tree, hub: str) -> bool:
    """The old file defines nothing any more, or (lane w1434, 2027-01-01: no file imported either facade) is gone."""
    return not tree.has(hub) or not blocks(tree.text(hub))[1]


def with_note(lines: list[str], head: list[str]) -> list[str]:
    """LINES, a frozen file's first ones, whose docstring goes on with the module note of the old file (HEAD: its lines
    before its first definition): the lifetime rule, the hand-off's rule, which comments all over the tree name."""
    note = re.search(r'^"""([\s\S]*?)"""', "\n".join(head), re.M)
    text = "\n".join(lines)
    if not note or not text.endswith('"""'):
        raise Refused("the module note of a shared file cannot be carried")
    return (text[:-3].rstrip("\n") + "\n\n" + note.group(1).strip("\n") + '\n"""').split("\n")


def split_hub(tree: Tree, hub: str, text: str, problems: list[str]) -> dict[str, str]:
    """{file: its text after the switch}: the old file HUB (as TEXT) and its topic files."""
    folder, _prefix, core = HUBS[hub]
    core_rel = "%s/%s.mojo" % (folder, core)
    head, defs = blocks(text)
    forms = {}
    if hub == IO:
        forms = {b.name: b for b in blocks(FORMS.read_text(encoding="utf-8"))[1]}
        for b in defs:  # (lane w1208: a parameter a lane gave the old function since its form was written)
            if b.name in forms and signature(b) != signature(forms[b.name]):
                problems.append("FORM %s: %s now takes or answers something else: write its form in %s again from the function "
                                "as it stands" % (b.name, hub, FORMS.name))
        defs = [b._replace(lines=forms[b.name].lines) if b.name in forms else b for b in defs]
        for name in set(forms) - {b.name for b in defs}:
            problems.append("FORM %s: %s no longer defines it" % (name, hub))
    origin = {alias or n: (s.module, n) for s in imports("\n".join(head)) for n, alias in s.names}
    origin.update({n: (m, n) for n, m in MORE_ORIGINS.items()})
    place, kept = {}, {}
    for rel in topic_files(tree, hub):
        facade = tree.text(rel)
        lists = [s for s in imports(facade) if s.module == module_of(hub)]
        if not lists:
            continue   # (a file of its own words: abi_reads)
        kept[rel] = [line for line in facade.split("\n")[:lists[0].first] if not line.startswith("#") or "SPDX" in line]
        for name, alias in (x for s in lists for x in s.names):
            if alias:
                problems.append("%s takes %s under another name" % (rel, name))
            if name in place:
                problems.append("%s is placed twice: %s and %s" % (name, place[name], rel))
            place[name] = rel
    names = {b.name for b in defs}
    for name in sorted(names - set(place)):
        problems.append("UNPLACED %s: a new name of %s: add it to the import list of the topic file whose users need it" % (name, hub))
    for name in sorted(set(place) - names):
        problems.append("%s hands on %s, which %s does not define" % (place[name], name, hub))
    out, needs = {}, {}
    for rel, first in kept.items():
        mine = [b for b in defs if place.get(b.name) == rel]
        by_module: dict[str, list] = {}
        for word in sorted(set().union(*(words_of(b) for b in mine)) if mine else ()):
            if place.get(word, rel) != rel:
                by_module.setdefault(module_of(place[word]), []).append((word, ""))
            elif word not in place and word in origin:
                module, name = origin[word]
                by_module.setdefault(module, []).append((name, "" if name == word else word))
        needs[rel] = {m for m in by_module if m.startswith(module_of(folder + "/x.mojo")[:-1])}
        lines = list(first)
        while lines and not lines[-1].strip():
            lines.pop()
        if rel == core_rel:
            lines = with_note(lines, head)
        for module in sorted(by_module):
            lines += import_text("", module, by_module[module])
        # (audit w1185a: the comments between the old file's imports stay with the old file, below: they speak of what it
        # hands on, "imported back so every importer of this module finds them here", which the frozen file does not do)
        for k, block in enumerate(mine):
            lines += [""] * (max(block.gap, 1) if k == 0 else block.gap) + list(block.lines)
        out[rel] = "\n".join(lines) + "\n"
    for rel, modules in needs.items():
        inside = sorted(m for m in modules if m != module_of(core_rel) and m != "core.io.door_numbers")
        if inside and (rel == core_rel or hub == ABI):
            problems.append("%s would import the topic %s" % (rel, ", ".join(inside)))
        for m in inside:
            if module_of(rel) in needs.get("src/" + m.replace(".", "/") + ".mojo", ()):
                problems.append("%s and %s would import each other" % (rel, m))
    lines = ["# SPDX-License-Identifier: Apache-2.0", "# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors",
             '"""The names of %s and the files beside it, handed on under their old module\'s name. No file of ours imports this one:'
             % core_rel[len("src/"):], "take a name from the file that defines it. A new name never goes here.\"\"\""]
    for rel in kept:
        lines += import_text("", module_of(rel), [(b.name, "") for b in defs if place.get(b.name) == rel])
    # (what the old file imported and its importers took from it, under the notes it carried between those imports)
    quoted = in_text(head)
    lines += [line for line, q in zip(head, quoted) if not q and line.startswith("#") and "SPDX" not in line]
    taken: dict[str, list] = {}
    for word, (module, name) in origin.items():
        if word not in MORE_ORIGINS:
            taken.setdefault(module, []).append((name, "" if name == word else word))
    for module in sorted(taken):
        lines += import_text("", module, sorted(taken[module]))
    out[hub] = "\n".join(lines) + "\n"
    return out


# ---------------------------------------------------------------- 6. a file's parts

def part_places(tree: Tree, hub: str, problems: list[str]) -> dict[str, str]:
    """{name: the part's file that takes it} of HUB, read from the facades that still hand its names on (one that holds
    its definitions already is cut and names none)."""
    place: dict[str, str] = {}
    for rel in PARTS.get(hub, ()):
        if not tree.has(rel):
            problems.append("PART %s: no such file" % rel)
            continue
        for s in imports(tree.text(rel)):
            if s.module != module_of(hub) or s.indent:
                continue
            for name, alias in s.names:
                if alias:
                    problems.append("PART %s takes %s under another name" % (rel, name))
                if name in place:
                    problems.append("%s is placed twice: %s and %s" % (name, place[name], rel))
                place[name] = rel
    return place


def split_part(tree: Tree, hub: str, text: str, place: dict[str, str], problems: list[str]) -> dict[str, str]:
    """{file: its text after the switch}: HUB (as TEXT) without the definitions PLACE names, importing back those it still
    uses, and each part's file holding its own. A part imports what its definitions use from where HUB imported it, or
    from another part; one that would need a definition HUB keeps is a problem (the two would import each other)."""
    if not place:
        return {}
    lines = text.rstrip("\n").split("\n")
    found = spans(lines)
    names = {name for name, _lead, _gap, _end in found}
    for name in sorted(set(place) - names):
        problems.append("%s hands on %s, which %s does not define" % (place[name], name, hub))
    origin = {alias or n: (s.module, n) for s in imports(text) if not s.indent for n, alias in s.names}
    cut, drop = {}, set()
    for name, lead, gap, end in found:
        if name in place:
            if name in cut:
                problems.append("PART %s: %s defines %s twice" % (place[name], hub, name))
                continue
            own = own_count(lines[lead:end])
            cut[name] = Block(name, gap, tuple(lines[lead:lead + own]))
            drop.update(range(lead - gap, lead + own))
    rest = [line for i, line in enumerate(lines) if i not in drop]
    out, needs = {}, {}
    parts = [rel for rel in PARTS[hub] if rel in set(place.values())]
    for rel in parts:
        facade = tree.text(rel).split("\n")
        first = next(s.first for s in imports(tree.text(rel)) if s.module == module_of(hub) and not s.indent)
        kept = [line for line in facade[:first] if not line.startswith("#") or "SPDX" in line]
        while kept and not kept[-1].strip():
            kept.pop()
        mine = [cut[name] for name, _lead, _gap, _end in found if place.get(name) == rel and name in cut]
        by_module: dict[str, list] = {}
        for block in mine:
            for word in sorted(words_of(block)):
                where = place.get(word)
                if where is not None and where != rel:
                    entry = (module_of(where), (word, ""))
                elif where is None and word in origin:
                    module, name = origin[word]
                    entry = (module, (name, "" if name == word else word))
                elif where is None and word in names:
                    problems.append("PART %s: %s uses %s, which stays in %s: take it too, or leave both"
                                    % (rel, block.name, word, hub))
                    continue
                else:
                    continue
                if entry[1] not in by_module.setdefault(entry[0], []):
                    by_module[entry[0]].append(entry[1])
        needs[rel] = {m for m in by_module if m in {module_of(r) for r in parts}}
        new = list(kept)
        for module in sorted(by_module):
            new += import_text("", module, sorted(by_module[module]))
        for k, block in enumerate(mine):
            gap = max(block.gap, 1) if k == 0 else block.gap
            if any(line.startswith(("def ", "struct ")) for line in block.lines):
                gap = max(gap, 2)
            new += [""] * gap + list(block.lines)
        out[rel] = "\n".join(new) + "\n"
    for rel, modules in needs.items():
        for m in sorted(modules):
            if module_of(rel) in needs.get("src/" + m.replace(".", "/") + ".mojo", ()):
                problems.append("%s and %s would import each other" % (rel, m))
    kept_text = "\n".join(rest) + "\n"
    used = words_of(Block("", 0, tuple(rest)))
    for rel in parts:
        back = [name for name, _lead, _gap, _end in found if place.get(name) == rel and name in used]
        if back:
            kept_text = with_import(kept_text, module_of(rel), back)
    out[hub] = kept_text
    return out


# ---------------------------------------------------------------- 2. the importers

def handed_on(tree: Tree, parted: dict | None = None) -> dict[str, dict[str, tuple[str, str]]]:
    """{module: {name: (the module that defines it, its name there)}} of the names the shared files hand on, read from
    their imports as TREE has them. PARTED {file: {name: its part's file}}: the names cut out of a file into its parts,
    which that file imports back only where it still uses them."""
    out = {}
    for hub in (*HUBS, DOOR):
        if tree.has(hub):
            text = tree.text(hub)
            own = {b.name for b in blocks(text)[1]}
            out[module_of(hub)] = {alias or n: (s.module, n) for s in imports(text) if not s.indent for n, alias in s.names
                                   if (alias or n) not in own}
    for hub, place in (parted or {}).items():
        out.setdefault(module_of(hub), {}).update({name: (module_of(rel), name) for name, rel in place.items()})
    # (a hub's name may itself be handed on by another: follow it to its file)
    for names in out.values():
        for word, (module, name) in list(names.items()):
            seen = set()
            while module in out and name in out[module] and (module, name) not in seen:
                seen.add((module, name))
                module, name = out[module][name]
            names[word] = (module, name)
    return out


def rewritten(rel: str, text: str, maps: dict) -> str:
    """TEXT, the file REL, taking each name from the file that defines it."""
    if not any(m in text for m in maps):
        return text
    lines = text.split("\n")
    for s in reversed(imports(text)):
        names = maps.get(s.module)
        if names is None:
            continue
        groups: dict[str, list] = {}
        for name, alias in s.names:
            module, there = names.get(name, (s.module, name))
            bound = alias or name
            groups.setdefault(module, []).append((there, "" if there == bound else bound))
        if set(groups) == {s.module}:
            continue
        if len(groups) == 1 and all(names.get(n, ("", n))[1] == n for n, _a in s.names):
            lines[s.first] = lines[s.first].replace("from %s import" % s.module, "from %s import" % next(iter(groups)), 1)
            continue
        new = [s.indent + c for c in s.comments]
        for module, some in groups.items():
            new += import_text(s.indent, module, some)
        lines[s.first:s.last + 1] = new
    return "\n".join(lines)


def api_names(tree: Tree) -> dict[str, tuple[str, str]]:
    """{name: (the module that hands it on, the name)} of the door's bodies API_FILES hand on (module note 7), read from
    their import lists as the single library has them."""
    out = {}
    for rel in API_FILES:
        if tree.has(rel):
            for s in imports(tree.text(rel)):
                if s.module == module_of(DOOR) and not s.indent:
                    out.update({n: (module_of(rel), n) for n, alias in s.names if not alias})
    return out


def bound(text: str) -> set[tuple[str, str]]:
    """What a text's imports bind, by indentation."""
    return {(s.indent, alias or n) for s in imports(text) for n, alias in s.names}


# ---------------------------------------------------------------- 4. the guards

BASE_GUARDS = "src/core/experiment_guards_base.mojo"
GUARD_RE = re.compile(r'^    comptime assert not \(?is_defined\["MOJOLEARN_(\w+)"\]')
NEW_GUARDS = {"prep": "the preprocessing, selection and naive Bayes code", "metrics": "the metrics"}


def guard_file(family: str) -> str:
    return "src/core/experiment_guards_%s.mojo" % family


def guard_text(family: str) -> str:
    return ('# SPDX-License-Identifier: Apache-2.0\n# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors\n'
            '"""Opt-in strategy admission for %s.\n\n'
            "Each unit of this family imports %s_GUARDS_OK and asserts it in its entry; the single library asserts every family's\n"
            "(core/guards_gathered.mojo). A guard whose define is read in code of more than one family belongs in\n"
            "core/six_lane_experiment_guards.mojo. The entries below moved verbatim, in their order, from\n"
            "core/experiment_guards_base.mojo (lane w1185, 2026-12-30), each under the comments that headed it there.\n"
            '"""\nfrom std.sys.compile import is_defined, get_defined_int\n\n\n'
            "def _check_configuration() -> Bool:\n    return True\n\n\n"
            "comptime %s_GUARDS_OK = _check_configuration()\n" % (NEW_GUARDS[family], family.upper(), family.upper()))


def guard_families() -> dict[str, str]:
    """{define, without MOJOLEARN_: its family} of abi_split_guards.txt."""
    out = {}
    for line in GUARDS.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            family, defines = line.split(":", 1)
            out.update({d: family.strip() for d in defines.split()})
    return out


GUARD_NOTE = "    # moved from core/experiment_guards_base.mojo (lane w1185)"


def _is_code(line: str) -> bool:
    return bool(line.strip()) and not line.strip().startswith("#")


def guard_body(text: str) -> tuple[int, int] | None:
    """(the first line of `_check_configuration`'s body, its `return True`) of a guard module's lines; None without one."""
    lines = text.split("\n")
    start = next((i for i, line in enumerate(lines) if line.startswith("def _check_configuration")), None)
    if start is None:
        return None
    end = next((i for i in range(start + 1, len(lines)) if lines[i].strip() == "return True"), None)
    return None if end is None else (start + 1, end)


def guard_record(root: Path):
    """(tools/experiment_guards.py, {a line of the guard file before it was split by family: its place there}); the
    second None where that file is not in this clone (its own record check is skipped there too)."""
    tools = str(HERE.parent)
    if tools not in sys.path:
        sys.path.append(tools)
    import experiment_guards
    before = experiment_guards.base_text(root)
    if before is None:
        return experiment_guards, None, None
    order: dict[str, int] = {}
    for i, line in enumerate(experiment_guards.body_lines(before)):
        order.setdefault(line, i)
    return experiment_guards, before, order


def guard_placed(body: list[str], chunk: list[str], order: dict | None, note: bool) -> list[str]:
    """BODY with CHUNK (a run of refusals under the comments that headed it) where the guard file they were split from
    had them: before the first refusal of BODY that stood later there, above that refusal's own comments. At the end
    when that file is not known, or when the chunk's refusals were added after the split (they are not judged)."""
    key = next((order[line] for line in chunk if _is_code(line) and line in order), None) if order else None
    at = len(body)
    if key is not None:
        for i, line in enumerate(body):
            if _is_code(line) and line in order and order[line] > key:
                at = i
                while at > 0 and body[at - 1].strip() and not _is_code(body[at - 1]):
                    at -= 1
                break
    return body[:at] + ([GUARD_NOTE] if note else []) + chunk + body[at:]


def split_guards(tree: Tree, problems: list[str]) -> dict[str, str]:
    """{guard file: its text} after step 4; nothing for a base that holds none of the listed refusals. A refusal moves
    with the comments that headed it (its TOMBSTONE and Restore lines, its lane's note), byte for byte; comments that
    headed refusals of several families are carried with each (the rule of the 2026-11-04 split,
    tools/experiment_guards.py `record_problems`), and stay in the base while a refusal under them stays. The result is
    judged by that record check where the pre-split file is in the clone: a line dropped, doubled or out of its order
    is a problem, and nothing is written."""
    family_of = guard_families()
    lines = tree.text(BASE_GUARDS).split("\n")
    span = guard_body(tree.text(BASE_GUARDS))
    if span is None:
        problems.append("GUARDS %s: no _check_configuration body" % BASE_GUARDS)
        return {}
    # the body as runs: the comment lines above a run of refusals, and that run
    groups, comments, code = [], [], []
    for line in lines[span[0]:span[1]]:
        if not _is_code(line) and code:
            groups.append((comments, code))
            comments, code = [], []
        (code if _is_code(line) else comments).append(line)
    groups.append((comments, code))
    keep: list[str] = []
    moved: dict[str, list] = {}
    for comments, code in groups:
        stay, by_family = [], {}
        for line in code:
            m = GUARD_RE.match(line)
            family = family_of.get(m.group(1)) if m else None
            if family is None:
                stay.append(line)
            else:
                by_family.setdefault(family, []).append(line)
        if stay or not by_family:
            keep += comments + stay
        for family, some in by_family.items():
            moved.setdefault(family, []).append(comments + some)
    if not moved:
        return {}
    checker, before, order = guard_record(tree.root)
    out = {BASE_GUARDS: "\n".join(lines[:span[0]] + keep + lines[span[1]:])}
    for family, chunks in moved.items():
        rel = guard_file(family)
        new = not tree.has(rel)
        text = tree.text(rel) if not new else guard_text(family) if family in NEW_GUARDS else ""
        at = guard_body(text)
        if at is None:
            problems.append("GUARDS %s: no one place for a refusal" % rel)
            continue
        flines = text.split("\n")
        body = flines[at[0]:at[1]]
        for chunk in chunks:
            body = guard_placed(body, chunk, order, note=not new)
        out[rel] = "\n".join(flines[:at[0]] + body + flines[at[1]:])
    if before is not None:
        after = {}
        for rel in checker.guard_files(tree.root):
            full = "src/" + rel
            if full in out or tree.has(full):
                after[rel] = out.get(full) or tree.text(full)
        after.update({rel[len("src/"):]: text for rel, text in out.items()})
        for problem in checker.record_problems(before, after):
            problems.append("GUARDS the permanent record: " + problem)
    return out


# ---------------------------------------------------------------- 5. the fault patches

HUNK_RE = re.compile(r"^@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@")


class Section(NamedTuple):
    path: str                # as the patch writes it, without a/ and b/
    hunks: list              # [(first old line, [body lines])]


def sections(text: str) -> tuple[list[str], list[Section]]:
    """(the words before the first file, the files) of a patch."""
    head, out, body = [], [], None
    lines = text.rstrip("\n").split("\n")
    for i, line in enumerate(lines):
        if line.startswith("--- ") and i + 1 < len(lines) and lines[i + 1].startswith("+++ "):
            old = line[4:].split("\t")[0]
            out.append(Section(old[2:] if old.startswith("a/") else old, []))
            body = None
        elif line.startswith("+++ ") and i and lines[i - 1].startswith("--- "):
            continue
        elif HUNK_RE.match(line) and out:
            body = []
            out[-1].hunks.append((int(HUNK_RE.match(line).group(1)), body))
        elif line.startswith("diff --git "):
            body = None
        elif body is not None and line[:1] in (" ", "-", "+", ""):
            body.append(line or " ")
        elif not out and not line.startswith("index "):
            head.append(line)
    return head, out


def hunk_place(lines: list[str], first: int, body: list[str]) -> int:
    """The index in LINES where a hunk's old lines stand, the nearest to where it says; -1: nowhere."""
    old = [b[1:] for b in body if b[0] in " -"]
    found = [i for i in range(len(lines) - len(old) + 1) if lines[i] == old[0] and lines[i:i + len(old)] == old] if old else []
    return min(found, key=lambda i: abs(i - (first - 1))) if found else -1


def patched(text: str, hunks: list) -> str | None:
    """TEXT with HUNKS applied; None when one finds no place."""
    lines = text.split("\n")
    for first, body in reversed(hunks):
        at = hunk_place(lines, first, body)
        if at < 0:
            return None
        old = sum(1 for b in body if b[0] in " -")
        lines[at:at + old] = [b[1:] for b in body if b[0] in " +"]
    return "\n".join(lines)


def difference(name: str, old: str, new: str) -> str:
    return "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True), "a/" + name, "b/" + name, n=3))


class Switch:
    """All of it, in memory: `changed` {file: its new text}, `problems` in words."""

    def __init__(self, tree: Tree):
        self.tree, self.problems, self.changed = tree, [], {}
        self.split = {hub: is_split(tree, hub) for hub in HUBS}
        given = {}
        for hub in HUBS:
            if not self.split[hub]:
                given.update(split_hub(tree, hub, edited(hub, tree.text(hub), self.problems), self.problems))
        # the files cut into parts (module note 6): each as it is after its edits, with or without a part still to cut
        self.places: dict[str, dict[str, str]] = {}
        for hub in PARTS:
            if tree.has(hub):
                self.places[hub] = part_places(tree, hub, self.problems)
                given.update(self._parted(hub, tree.text(hub), self.problems))
        self.maps = handed_on(tree.with_(given), self.places)
        # (module note 7) for an importer that is not the front's own, the door's bodies come from the files that hand
        # them on: the same maps with those names added
        door, bodies = module_of(DOOR), api_names(tree)
        self.api_maps = {**self.maps, door: {**self.maps.get(door, {}), **bodies}} if bodies else self.maps
        self.slot = slot_move(tree.text(SLOT_FILE)) if tree.has(SLOT_FILE) else None
        guards = split_guards(tree, self.problems) if tree.has(BASE_GUARDS) else {}
        for family in (NEW_GUARDS if tree.has(BASE_GUARDS) else ()):
            if guard_file(family) not in guards and not tree.has(guard_file(family)):
                self.problems.append("GUARDS %s: no listed refusal moves there, and the roots' edits import it"
                                     % guard_file(family))
        self._given = {**given, **guards}
        for rel in sorted(set(tree.files(".mojo")) | set(EDITS) | set(given) | set(guards) | set(SLOT_NAMED)):
            if not tree.has(rel) and rel not in self._given:
                if rel in EDITS and rel not in HUBS:  # (a hub that is gone was split: `is_split`)
                    self.problems.append("EDIT %s: no such file" % rel)
                continue
            self._one(rel)
        self._patches()

    def _parted(self, hub: str, text: str, problems: list[str]) -> dict[str, str]:
        """{file: text}: HUB, read as TEXT, after its edits and without its parts, and the parts' files; HUB alone, after
        its edits, when every part is cut already."""
        cut = "".join(self.tree.text(rel) for rel in PARTS[hub] if self.tree.has(rel))
        text = edited(hub, text, problems, elsewhere=cut)
        return split_part(self.tree, hub, text, self.places.get(hub, {}), problems) or {hub: text}

    def maps_of(self, rel: str) -> dict:
        """Where REL takes each handed-on name from."""
        return self.maps if door_direct(rel) else self.api_maps

    def after(self, rel: str, text: str, problems: list[str]) -> str:
        """The file REL, read as TEXT, after the edits and the rewriting (a shared file or a guard: as it was split)."""
        if rel in self._given:
            text = self._given[rel]
        elif rel not in HUBS:
            text = edited(rel, text, problems)
        return self.finished(rel, text)

    def finished(self, rel: str, text: str) -> str:
        """TEXT, the file REL after its edits: every mention of the state table's slot moved with its name, and each
        handed-on name taken from the file that defines it."""
        if self.slot and rel in SLOT_NAMED:
            text = text.replace(*self.slot)
        return rewritten(rel, text, self.maps_of(rel)) if rel.endswith(".mojo") else text

    def _one(self, rel: str) -> None:
        if protected(rel):
            return  # (the permanent record: never written)
        old = self.tree.text(rel) if self.tree.has(rel) else ""
        try:
            if rel.endswith(".mojo") and any(m in old for m in self.api_maps):
                why = unreadable(old)
                if why:
                    raise Refused(why)
            new = self.after(rel, old, self.problems)
            if rel.endswith(".mojo") and rel not in self._given and not (
                    rel in EDITS or rel in READS) and bound(new) != bound(old):
                self.problems.append("LOST %s: its imports would bind %s" % (rel, sorted(bound(new) ^ bound(old))))
            elif rel.endswith(".mojo") and (rel in EDITS or rel in READS or rel in PARTS) and rel not in HUBS:
                # (audit w1185aa) an edited file may gain names; it may lose only those an edit's own text takes away
                taken = set().union(*(bound(was) - bound(now) for was, now, *_more in EDITS.get(rel, ()))) if (
                    rel in EDITS) else set()
                gone = bound(old) - bound(new) - taken
                if gone:
                    self.problems.append("LOST %s: its imports would no longer bind %s" % (rel, sorted(gone)))
        except Refused as problem:
            self.problems.append("%s: %s" % (rel, problem))
            return
        if new != old:
            self.changed[rel] = new

    def new_text(self, rel: str) -> str:
        return self.changed.get(rel) or self.tree.text(rel)

    def _patches(self) -> None:
        for rel in (r for r in self.tree.files(".patch") if "/sabotage/" in r):
            if rel in FAULTS:
                self._stated(rel)
                continue
            head, files = sections(self.tree.text(rel))
            real = [s.path if self.tree.has(s.path) else "src/" + s.path for s in files]
            if not any(r in self.changed for r in real):
                continue
            stands = all(hunk_place(self.new_text(r).split("\n"), first, body) >= 0
                         for r, s in zip(real, files) if r in self.changed for first, body in s.hunks)
            if not stands:
                self._again(rel, head, files, real)

    def _stated(self, rel: str) -> None:
        target, lines = FAULTS[rel]
        if not self.tree.has(target):
            return
        old = new = self.new_text(target)
        for line, faulty in lines:
            if new.count(line) != 1:
                self.problems.append("FAULT %s: %d places in %s for: %s" % (rel, new.count(line), target, line.strip()[:90]))
                return
            new = new.replace(line, faulty)
        text = difference(target[len("src/"):], old, new)
        if text != self.tree.text(rel):
            self.changed[rel] = text

    def _again(self, rel: str, head: list[str], files: list[Section], real: list[str]) -> None:
        """The patch REL made again (module note 5)."""
        out = []
        for section, target in zip(files, real):
            faulty = patched(self.tree.text(target), section.hunks) if self.tree.has(target) else None
            if faulty is None:
                self.problems.append("FAULT %s: it does not apply to %s as it stands" % (rel, target))
                return
            unread: list[str] = []
            try:
                if target in HUBS and not self.split[target]:
                    now = split_hub(self.tree, target, edited(target, faulty, unread), unread)
                    pairs = [(r, self._given[r], self.finished(r, now[r])) for r in now]
                elif target in PARTS:
                    # (audit w1185a) a fault in a definition that moves into a part follows it there
                    now = self._parted(target, faulty, unread)
                    pairs = [(r, self._given[r], self.finished(r, now[r])) for r in now]
                elif target in self._given:
                    unread.append("a file of the guards")
                    pairs = []
                else:
                    pairs = [(target, self.new_text(target), self.finished(target, edited(target, faulty, unread)))]
            except Refused as problem:
                unread.append(str(problem))
                pairs = []
            text = "".join(difference(r[len("src/"):] if r.startswith("src/") else r, self.new_text(r), new)
                           for r, _old, new in pairs)
            if unread or not text:
                self.problems.append("FAULT %s: cut it again by hand: %s" % (rel, "; ".join(unread) or "the switch undoes it"))
                return
            out.append(text)
        self.changed[rel] = "".join(line + "\n" for line in head) + "".join(out)


# ---------------------------------------------------------------- which libraries use each name

def matrix(root: Path) -> list[str]:
    """The rows of --matrix: the shared file, the name, core or topic, its topic file, how many libraries use it, which."""
    import shutil
    import tempfile
    sys.path.insert(0, str(root / "tools" / "ops"))
    import capi_split
    m = capi_split.load_map()
    stage = Path(tempfile.mkdtemp(prefix="abi_split_")).resolve()
    users: dict[str, dict[str, set]] = {}
    try:
        roots = capi_split.stage(m, stage)
        reads: dict[str, list] = {}
        door_in, door_by = set(), {}   # the libraries that compile the host door, and the files of each that import it
        folders = {module_of(hub): hub for hub in (*HUBS, DOOR)}
        for unit, (order, _missing) in capi_split.closures(stage, roots, capi_split.fanout.cores_allowed()).items():
            for path in order:
                rel = "src/" + path.relative_to(stage).as_posix()
                if rel == DOOR:
                    door_in.add(unit)
                if rel in HUBS or any(rel.startswith(folder + "/") for folder, _p, _c in HUBS.values()):
                    continue   # (what the shared files take of one another is no library's use)
                if rel not in reads:
                    reads[rel] = [s for s in imports(path.read_text(encoding="utf-8")) if s.module in folders or
                                  s.module.startswith(("core.abi.", "core.io."))]
                for s in reads[rel]:
                    hub = folders.get(s.module) or (ABI if s.module.startswith("core.abi.") else IO)
                    for name, _alias in s.names:
                        users.setdefault(hub, {}).setdefault(name, set()).add(unit)
                    if s.module == module_of(DOOR):
                        door_by.setdefault(unit, set()).add(rel)
        everyone = {name for name, _root in roots}
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    tree, place = Tree(root), {}
    for hub in HUBS:
        for rel in topic_files(tree, hub):
            text = tree.text(rel)
            place.update({n: rel for s in imports(text) if s.module == module_of(hub) for n, _a in s.names})
            place.update({b.name: rel for b in blocks(text)[1]})
    out = ["file\tname\tplaced\tlibraries\tshare\twhich"]
    for hub, names in users.items():
        for name, units in sorted(names.items(), key=lambda x: (-len(x[1]), x[0])):
            out.append("\t".join([hub, name, place.get(name, "-"), str(len(units)),
                                  "all" if units == everyone else "%d of %d" % (len(units), len(everyone)),
                                  ",".join(sorted(units))]))
    # (audit w1185a) THE HOST DOOR: the libraries whose closure holds the file itself, and for each the files of its
    # closure that import it. After the switch the front alone should be listed; another library's files name the import
    # to turn to core/host_door_api.mojo (apply_plan.md, "the host door")
    out.append("\t".join([DOOR, "(the file itself)", "-", str(len(door_in)),
                          "all" if door_in == everyone else "%d of %d" % (len(door_in), len(everyone)),
                          ",".join(sorted(door_in))]))
    for unit in sorted(door_in):
        out.append("\t".join([DOOR, "(imported in %s by)" % unit, "-", str(len(door_by.get(unit, ()))), "",
                              ",".join(sorted(door_by.get(unit, ())))]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--check", action="store_true", help="say what would change; write nothing")
    what.add_argument("--apply", action="store_true", help="write it")
    what.add_argument("--matrix", default="", help="write which libraries use each name to this file")
    ap.add_argument("--root", default=str(HERE.parents[1]))
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    if args.matrix:
        rows = matrix(root)
        Path(args.matrix).write_text("\n".join(rows) + "\n")
        print("abi_split_apply: %d names written to %s" % (len(rows) - 1, args.matrix))
        return 0
    try:
        switch = Switch(Tree(root))
    except Refused as problem:  # (a shared file itself cannot be read: nothing was planned)
        print("PROBLEM %s\nabi_split_apply: 1 problem; nothing written" % problem)
        return 1
    kinds = [("importers and sources", [r for r in switch.changed if r.endswith(".mojo")]),
             ("fault patches", [r for r in switch.changed if r.endswith(".patch")]),
             ("tools and documents", [r for r in switch.changed if not r.endswith((".mojo", ".patch"))])]
    for word, files in kinds:
        print("abi_split_apply: %d %s%s" % (len(files), word, ": " + ", ".join(files[:8]) + (
            " and %d more" % (len(files) - 8) if len(files) > 8 else "") if files else ""))
    for problem in switch.problems:
        print("PROBLEM " + problem)
    if switch.problems:
        print("abi_split_apply: %d problems; nothing written" % len(switch.problems))
        return 1
    kept = sorted(rel for rel in switch.changed if protected(rel))
    if kept:
        print("abi_split_apply: the permanent record would be written (%s); nothing written" % ", ".join(kept))
        return 1
    if args.apply:
        for rel, text in switch.changed.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text, encoding="utf-8")
    print("abi_split_apply: %s" % ("written" if args.apply else "it can be applied" if switch.changed else "nothing to change"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
