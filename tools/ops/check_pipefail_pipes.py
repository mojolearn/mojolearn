#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""NO DECISION THROUGH AN EARLY-EXIT READER IN A PIPEFAIL SCRIPT (lane pipefail-scripts, 2026-12-09).

Under `set -o pipefail` a pipeline's status is the last non-zero status of any of its commands. `grep -q`, `grep -m`,
`head`, `sed ... q`, `awk ... exit` and a lone `read` stop reading as soon as they have their answer; a writer before
them that is still writing then gets SIGPIPE (status 141) and the pipeline fails although the reader matched: a FOUND
reads as NOT FOUND. tools/ops/capi_build.sh's export check (`printf ... | grep -qx ...`) failed a good library build
after 114 minutes that way; the scripts that rent, extend, archive and delete boxes had the same pattern.

What is checked: every *.sh under tools/ (tools/ops/ and tools/tests/ included) that sets pipefail (a `set ... -o
pipefail` line, `set -euo pipefail` and the like). In it, outside comments, single-quoted strings, the literal text
of double-quoted strings and here-document bodies (text another shell runs: a remote script, a generated file), each
command after a single `|` that is

  * grep / egrep / fgrep with -q, --quiet or --silent: always a finding (its status is its only output);
  * head, grep with -m / --max-count, sed with a q command, awk with exit, or read (not `while read`): a finding when
    the pipeline's status is used: it is not the last element of its && / || list (other than before `|| true` or
    `|| :`); its list is a condition (if, elif, while, until, !, or followed by `then` / `do`); or, in a script that
    also sets errexit (set -e), its list is a whole statement or the whole of a `NAME=$(...)` assignment (not
    `local NAME=$(...)`, whose status is local's) not followed by `|| true`.

The fix keeps the decision and drops the race: a here-string (`grep -q pat <<< "$var"`), capture then test
(`out=$(cmd) && grep -q pat <<< "$out"`), or a reader that reads all of its input (`sed -n 1p` for `head -n 1`). A
deliberate exception carries a `# pipefail-ok: <reason>` comment on the line of the reader or the line above.

    check_pipefail_pipes.py [--root DIR] [FILE ...]
        one `PIPEFAIL <path>:<line>: <reader>: <why>` line per finding, then
        `check_pipefail_pipes: <n> scripts with pipefail, <m> findings`; exit 1 on any finding

Runs in the light checks (.github/workflows/light-checks.yml) and tools/ops/merge_checks.sh `pipes`; its test is
tools/tests/test_check_pipefail_pipes.py. Pure Python, no dependency. Serial by nature: a few dozen small scripts
read in milliseconds, no unit worth a core or a worker's start-up.
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

PIPEFAIL_RE = re.compile(r"^[ \t]*set[ \t]+(?:\S+[ \t]+)*?-[A-Za-z]*o[ \t]+pipefail\b", re.M)
ERREXIT_RE = re.compile(r"^[ \t]*set[ \t]+(?:\S+[ \t]+)*?(?:-[A-Za-z]*e[A-Za-z]*\b|-o[ \t]+errexit\b)", re.M)
HEREDOC_RE = re.compile(r"<<(-?)[ \t]*\\?(['\"]?)([A-Za-z_][A-Za-z0-9_.-]*)\2")
WS = r"(?:[ \t]|\\\n)*"
# a pipe: one `|` (or `|&`), never `||` or the clobber redirection `>|`
PIPE_RE = re.compile(r"(?<![|>])\|(?!\|)&?")
CMD_RE = re.compile(WS + r"((?:[A-Za-z_][A-Za-z0-9_]*=\S*" + WS + r")*)([A-Za-z_][A-Za-z0-9_.-]*)(?=[ \t\n;|&)]|\\\n|$)")
TRUE_AFTER_RE = re.compile(r"\|\|" + WS + r"(?:true|:)(?=[ \t\n;|&)]|$)")
THEN_DO_RE = re.compile(r"[;\n]" + r"(?:[ \t\n]|\\\n)*" + r"(?:then|do)\b")
LEAD_RE = re.compile(r"^(?:[ \t\n]|\\\n)*(?:(?:then|do|else|\{)(?:[ \t]|\\\n)+)*")
COND_RE = re.compile(r"(?:if|elif|while|until)\b|!(?:[ \t]|$)")
ASSIGN_RE = re.compile(r"(?:^|[ \t;&|(])((?:local|declare|typeset|readonly|export)[ \t]+(?:-\w+[ \t]+)*)?"
                       r"[A-Za-z_][A-Za-z0-9_]*(?:\[[^\]]*\])?=\"?$")
SED_Q_RE = re.compile(r"(?:^|[;{ \t'\"])(?:[0-9]+|\$)?q(?:[ \t]*[0-9]*)?(?=[;} \t'\"]|$)")
AWK_EXIT_RE = re.compile(r"\bexit\b")
GREP_ARG_SHORT = set("efmABCD")
GREP_ARG_LONG = {"regexp", "file", "max-count", "after-context", "before-context", "context", "label", "binary-files",
                 "devices", "directories", "exclude", "include", "exclude-dir", "color", "colour"}
MARK = "pipefail-ok"


def code_view(text):
    """The script with what this shell does not run as commands blanked to spaces (same length): comments,
    single-quoted strings, the literal text of double-quoted strings (a `$(...)` inside one stays: it is code) and
    here-document bodies. A line break inside a quoted string becomes a space too, so a multi-line string is one
    line to the scans below (line numbers are counted in the original text)."""
    out = list(text)
    n = len(text)

    def wipe(a, b, keep_lines=True):
        for k in range(max(a, 0), min(b, n)):
            if not (keep_lines and out[k] == "\n"):
                out[k] = " "

    stack = ["code"]  # "code", "sub" ($( or ( ), "dq"
    pending = []      # here-documents opened on the current line: (word, strip leading tabs)
    i = 0
    while i < n:
        c = text[i]
        if stack[-1] == "dq":
            if c == "\\":
                wipe(i, i + 2, keep_lines=False)
                i += 2
            elif c == '"':
                stack.pop()
                i += 1
            elif text.startswith("$(", i):
                stack.append("sub")
                i += 2
            else:
                out[i] = " "
                i += 1
            continue
        if c == "\\":
            i += 2
            continue
        if c == '"':
            stack.append("dq")
            i += 1
            continue
        if c == "'":
            ansi = i > 0 and text[i - 1] == "$"
            j = i + 1
            while j < n and text[j] != "'":
                j += 2 if (ansi and text[j] == "\\") else 1
            wipe(i + 1, j, keep_lines=False)
            i = j + 1
            continue
        if c == "#" and (i == 0 or text[i - 1] in " \t\n;&|()"):
            j = text.find("\n", i)
            j = n if j < 0 else j
            wipe(i, j)
            i = j
            continue
        if c == "(":
            stack.append("sub")
            i += 1
            continue
        if c == ")":
            if len(stack) > 1:
                stack.pop()
            i += 1
            continue
        if c == "<" and text.startswith("<<", i):
            if text.startswith("<<<", i):
                i += 3
                continue
            m = HEREDOC_RE.match(text, i)
            if m:
                pending.append((m.group(3), m.group(1) == "-"))
                i = m.end()
                continue
        if c == "\n" and pending:
            j = i + 1
            for word, strip in pending:
                while j < n:
                    e = text.find("\n", j)
                    e = n if e < 0 else e
                    line = text[j:e]
                    if (line.lstrip("\t") if strip else line) == word:
                        j = e + 1
                        break
                    wipe(j, e)
                    j = e + 1
            pending = []
            i = j
            continue
        i += 1
    return "".join(out)


def _redirect_amp(v, j):
    """Whether the `&` at j belongs to a redirection (`>&2`, `2>&1`, `&>`, `<&`) or a `|&` pipe."""
    return (j > 0 and v[j - 1] in "<>|") or v[j + 1:j + 2] == ">"


def scan_back(v, pos, through_andor):
    """From just before `pos`, back to the start of the pipeline (or of its && / || list): returns (index, kind) of
    the boundary: "open" (an unmatched `(`), "nl", "semi", "bg", "and", "or" (when not through_andor) or "start"."""
    depth = 0
    j = pos - 1
    while j >= 0:
        ch = v[j]
        if ch == "\n" and not (j > 0 and v[j - 1] == "\\"):
            # a line end is a boundary at any depth: an unmatched `)` on the line is a case pattern's
            return j, "nl"
        if ch == ")":
            depth += 1
        elif ch == "(":
            if depth == 0:
                return j, "open"
            depth -= 1
        elif depth == 0:
            if ch == ";":
                return j, "semi"
            if ch == "&" and j > 0 and v[j - 1] == "&":
                if not through_andor:
                    return j - 1, "and"
                j -= 1
            elif ch == "&" and not _redirect_amp(v, j):
                return j, "bg"
            elif ch == "|" and j > 0 and v[j - 1] == "|":
                if not through_andor:
                    return j - 1, "or"
                j -= 1
        j -= 1
    return -1, "start"


def scan_fwd(v, pos, through_andor, stop_at_pipe=False):
    """From `pos` forward to the end of the command (stop_at_pipe), the pipeline or its && / || list: returns
    (index, kind): "close" (an unmatched `)`), "nl", "semi", "bg", "and", "or", "pipe" or "end"."""
    depth = 0
    j = pos
    n = len(v)
    while j < n:
        ch = v[j]
        if ch == "\n" and not (j > 0 and v[j - 1] == "\\"):
            return j, "nl"
        if ch == "(":
            depth += 1
        elif ch == ")":
            if depth == 0:
                return j, "close"
            depth -= 1
        elif depth == 0:
            if ch == ";":
                return j, "semi"
            if ch == "&" and v[j + 1:j + 2] == "&":
                if not through_andor:
                    return j, "and"
                j += 1
            elif ch == "&" and not _redirect_amp(v, j):
                return j, "bg"
            elif ch == "|" and v[j + 1:j + 2] == "|":
                if not through_andor:
                    return j, "or"
                j += 1
            elif ch == "|" and stop_at_pipe and not (j > 0 and v[j - 1] == ">"):
                return j, "pipe"
        j += 1
    return n, "end"


def reader_kind(text, v, start, word):
    """("quiet" | "early" | None, label) for the command `word` at `start` (index of the word in text/v)."""
    if word in ("head", "read"):
        return "early", word
    seg_end, _ = scan_fwd(v, start, through_andor=False, stop_at_pipe=True)
    if word in ("grep", "egrep", "fgrep"):
        toks = v[start + len(word):seg_end].replace("\\\n", " ").split()
        kind = None
        skip = False
        for tok in toks:
            if skip:
                skip = False
                continue
            if tok == "--" or not tok.startswith("-") or tok == "-":
                break
            if tok.startswith("--"):
                name = tok[2:].split("=", 1)[0]
                if name in ("quiet", "silent"):
                    return "quiet", word + " " + tok
                if name == "max-count":
                    kind = kind or ("early", word + " " + tok)
                if name in GREP_ARG_LONG and "=" not in tok:
                    skip = True
                continue
            letters = tok[1:]
            for k, ch in enumerate(letters):
                if ch == "q":
                    return "quiet", word + " " + tok
                if ch == "m":
                    kind = kind or ("early", word + " " + tok)
                if ch in GREP_ARG_SHORT:
                    skip = k == len(letters) - 1
                    break
        return kind or (None, word)
    if word == "sed" and SED_Q_RE.search(text[start + 3:seg_end]):
        return "early", "sed q"
    if word == "awk" and AWK_EXIT_RE.search(text[start + 3:seg_end]):
        return "early", "awk exit"
    return None, word


def findings_for_text(text):
    """[(line, reader, why)] for one script's text; [] when it does not set pipefail."""
    v = code_view(text)
    if not PIPEFAIL_RE.search(v):
        return []
    errexit = bool(ERREXIT_RE.search(v))
    lines = text.split("\n")
    found = []
    for pm in PIPE_RE.finditer(v):
        cm = CMD_RE.match(v, pm.end())
        if not cm:
            continue
        word = cm.group(2)
        start = cm.start(2)
        kind, label = reader_kind(text, v, start, word)
        if kind is None:
            continue
        line = text.count("\n", 0, start) + 1
        if MARK in lines[line - 1] or (line >= 2 and MARK in lines[line - 2]):
            continue
        if kind == "quiet":
            found.append((line, label, "its status is the decision, and an early exit can SIGPIPE the writer"))
            continue
        # the pipeline's own end, then its && / || list's two ends
        p_end, p_kind = scan_fwd(v, start, through_andor=False)
        l_start, l_kind = scan_back(v, pm.start(), through_andor=True)
        l_end, le_kind = scan_fwd(v, start, through_andor=True)
        why = None
        if p_kind == "and":
            why = "followed by &&"
        elif p_kind == "or" and not TRUE_AFTER_RE.match(v, p_end):
            why = "followed by ||"
        else:
            lead_from = l_start + 1
            lead = v[lead_from:pm.start()]
            lead = lead[LEAD_RE.match(lead).end():]
            if COND_RE.match(lead):
                why = "a condition"
            elif le_kind in ("semi", "nl") and THEN_DO_RE.match(v, l_end):
                why = "a condition"
            elif errexit and not (le_kind == "or" and TRUE_AFTER_RE.match(v, l_end)) and \
                    not (p_kind == "or" and TRUE_AFTER_RE.match(v, p_end)):
                if l_kind in ("nl", "semi", "start") and le_kind in ("nl", "semi", "end"):
                    why = "a whole statement under set -e"
                elif l_kind == "open" and le_kind == "close" and l_start > 0 and v[l_start - 1] == "$":
                    ls = v.rfind("\n", 0, l_start - 1) + 1
                    am = ASSIGN_RE.search(v[ls:l_start - 1])
                    after_close = v[l_end + 1:]
                    after_close = after_close[1:] if after_close.startswith('"') else after_close
                    tm = re.match(WS, after_close)
                    true_after = TRUE_AFTER_RE.match(after_close, tm.end()) if tm else None
                    if am and not am.group(1) and not true_after:
                        why = "the whole of an assignment under set -e"
        if why:
            found.append((line, label, why))
    return found


def pipefail_scripts(root):
    """Every *.sh under tools/ that sets pipefail, repository-relative, sorted."""
    out = []
    for path in sorted((root / "tools").rglob("*.sh")):
        try:
            text = path.read_text(errors="replace")
        except OSError:
            continue
        if PIPEFAIL_RE.search(code_view(text)):
            out.append(path)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("files", nargs="*")
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    paths = [Path(f) if Path(f).is_absolute() else root / f for f in args.files] if args.files \
        else pipefail_scripts(root)
    scripts = 0
    total = 0
    for path in paths:
        text = path.read_text(errors="replace")
        if not PIPEFAIL_RE.search(code_view(text)):
            continue
        scripts += 1
        try:
            rel = path.resolve().relative_to(root)
        except ValueError:
            rel = path
        for line, label, why in findings_for_text(text):
            total += 1
            print("PIPEFAIL %s:%d: %s: %s" % (rel, line, label, why))
    print("check_pipefail_pipes: %d scripts with pipefail, %d findings" % (scripts, total))
    return 1 if total else 0


if __name__ == "__main__":
    sys.exit(main())
