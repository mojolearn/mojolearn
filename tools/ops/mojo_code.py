#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE CODE OF A MOJO FILE: its text without what no compile reads (lane w968, 2026-12-27; AGENTS.md part 5
"Compilation and verification are untangled": "one change, the smallest compile"). tools/ops/core_reach.py keys a
library by `code_digest` of every file of its closure, so that an edit of a comment or of a docstring moves no key.

Why it is its own module: tools/ops/capi_split.py dropped such a reader on 2026-12-10 (the note above `_pin_bytes`)
because it followed quotes by counting triple quotes per line and so could sit outside a real data literal and drop
that literal's `#` lines: a data change that moved no key. This one reads every string literal from its opening quote
to its closing quote and never looks for a comment inside one.

WHAT IS LEFT OUT (nothing else):
  1. a comment: `#` outside a string literal, to the end of its line;
  2. the white space at the end of a line of code, and a line that holds nothing else (a comment's line included);
  3. a docstring: a string literal that is alone on its line as the FIRST statement of a module or of the body of a
     `def`, `struct`, `trait` or `class` (deeper indented than that header, which ends with `:`), unless KEEP_DOCS.
     The compiler makes no code and no data of it. A string literal anywhere else is code and is kept, the statement
     that is only a string in the middle of a body included.
WHAT IS KEPT BYTE FOR BYTE: every string literal with its prefix and quotes (so every `#`, blank line and trailing
space inside one: a fixture text, a table, a message), the indentation of every line, every other character of a line.

NO CODE CHANGE CAN HIDE. Two valid files with the same `code_text` differ only in 1 to 3, and none of the three is
compiled: 1 and 2 are not tokens; a docstring (3) is a statement without effect in a place where removing it leaves
the body's other statements as they were. The cases where a removal could join or separate tokens are kept out of it:
  * a line that ends with a backslash is followed by its next line as written, blank or not, and a backslash with
    white space or a comment after it (not a continuation) keeps that white space;
  * white space inside a line is never touched (`a+b` and `a + b` are different texts here).
ANY DOUBT IS THE WHOLE FILE (`code_text` returns None and `code_digest` hashes the raw bytes under another form word,
so a doubtful file is keyed as before: wide, never wrong):
  * bytes that are not UTF-8, a NUL character, a carriage return without a line feed, a form feed or another
    character a lexer may read as the end of a line (a comment is cut at a line feed only);
  * a string prefix other than none, r, b, br, rb, u (a template or format string holds code between its quotes, and a
    quote inside it would be read as the string's end), or letters or digits directly before a quote that are no prefix;
  * a string that does not end (a one-line string that meets its line's end; a triple-quoted one that meets the
    file's);
  * a raw string with a backslash directly before a quote character (where the string ends there depends on the rule
    for raw strings, which this reader does not decide);
  * a backtick in the code (an escaped identifier may hold a `#` or a quote);
  * brackets that do not balance, or a file that ends inside a continued line;
  * a word of LOCATION_WORDS in the code: the file asks for its caller's file and line itself.
WHAT A COMMENT EDIT CAN STILL CHANGE IN A LIBRARY: A LINE NUMBER IN A CRASH'S TEXT, AND NOTHING ELSE. The standard
library's bounds check, on by default, compiles the caller's file, line and column into its abort message ("At:
<file>:<line>:<col>: Assert Error: ..."), so a comment that adds a line moves that number for the code below it. A
library taken on an equal code key prints the line of the source it was compiled from. No answer, refusal or bit reads
it. Every store and every build takes libraries on this key (tools/ops/core_reach.py BY THEIR CODE, which says why that
is right for a release too). When a flag asks for a debug level or sets the assertions, every file is keyed raw
(core_reach.raw_flags).
A COMMENT A TOOL READS (`# driver-loop:`, `# small-loop(...)`, `# TOMBSTONE:`, a lint's allow mark) is a comment here:
the compiler does not read it, and the tools that do read the source themselves, never this key. The mark of a fast-only
file is read from the raw file by capi_split.identical_key_skip, which decides which files a key holds.

DOCSTRINGS THAT SHIP. No source reads a docstring at run time or builds a table from one, and no library holds a
docstring of a .mojo file: the documentation of the public names is written by the adapter generators from the schema rows, which are string literals of generated tables (code, kept). The one
place where a .mojo docstring is the shipped text is the Mojo package itself (DOCS_SHIPPED: its files keep their
docstrings in the key, public and private alike).

    python3 -m pytest -q tools/tests/test_mojo_code.py
"""
from __future__ import annotations

import hashlib
import re

#: the form words: first in every digest, so a file read as code and the same file read raw never give one digest
CODE_FORM = b"mojolearn.mojo-code.v1\0"
RAW_FORM = b"mojolearn.mojo-raw.v1\0"
#: the string prefixes read (lower case); any other is a doubt
STRING_PREFIXES = frozenset(("", "r", "b", "br", "rb", "u"))
#: a header whose body may open with a docstring
DEF_WORDS = frozenset(("def", "fn", "struct", "trait", "class"))
#: words by which a file itself compiles a file and a line into the library
LOCATION_WORDS = re.compile(r"(?<![A-Za-z0-9_])(?:(?:__)?(?:call|source|current)_location|debug_assert)(?![A-Za-z0-9_])")
#: tree-relative prefixes of the files whose docstrings are shipped text (module note DOCSTRINGS THAT SHIP)
DOCS_SHIPPED = ("mojo_api/",)

_OPEN = re.compile(r"#|`|\"\"\"|'''|\"|'")
_STOP = {'"""': re.compile(r'\\|"""'), "'''": re.compile(r"\\|'''"),
         '"': re.compile(r'\\|"|\n'), "'": re.compile(r"\\|'|\n")}
_LONE = re.compile(r"\0(\d+)\0")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_PREFIX = re.compile(r"[A-Za-z]*")
#: a NUL (this reader's own mark), a carriage return that is not before a line feed, and the other characters a
#: lexer may read as a line's end: a comment is cut at "\n" only, so a file that holds one is not read
_ODD = re.compile("\0|\r(?!\n)|[\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]")
_LINE_SPACE = " \t\r"


def _string_end(text: str, pos: int, quote: str, raw: bool) -> int:
    """The index after the closing quote of the string whose body starts at POS, -1 when it does not end or its end is
    in doubt (module note ANY DOUBT)."""
    stop, n = _STOP[quote], len(text)
    while True:
        m = stop.search(text, pos)
        if m is None:
            return -1
        found = m.group()
        if found == "\\":
            if m.end() >= n or (raw and text[m.end()] in "\"'"):
                return -1
            pos = m.end() + 1
            continue
        return -1 if found == "\n" else m.end()


def code_text(text: str, keep_docs: bool = False) -> str | None:
    """TEXT without what no compile reads (module note WHAT IS LEFT OUT), None on any doubt."""
    if _ODD.search(text):
        return None
    masked, literals, pos, n = [], [], 0, len(text)
    while True:
        m = _OPEN.search(text, pos)
        if m is None:
            masked.append(text[pos:])
            break
        start = m.start()
        if m.group() == "`":
            return None  # an escaped identifier: a `#` or a quote inside it opens nothing
        if m.group() == "#":
            masked.append(text[pos:start])
            end = text.find("\n", start)
            pos = n if end < 0 else end
            continue
        first = start
        while first > pos and (text[first - 1].isalnum() or text[first - 1] == "_"):
            first -= 1
        prefix = text[first:start].lower()
        if prefix not in STRING_PREFIXES:
            return None
        end = _string_end(text, m.end(), m.group(), "r" in prefix)
        if end < 0:
            return None
        masked.append(text[pos:first])
        masked.append("\0%d\0" % len(literals))
        literals.append(text[first:end])
        pos = end
    code = "".join(masked)
    if LOCATION_WORDS.search(code):
        return None
    kept, depth, continued, opening = [], 0, False, True
    head_word, head_indent, doc_under = "", "", None
    for whole in code.split("\n"):
        line = whole.rstrip(_LINE_SPACE)
        if not line and not continued:
            continue
        if line.endswith("\\") and line != whole:
            line = whole  # a backslash with white space after it continues nothing: the difference stays in the text
        body = line.lstrip(" \t")
        indent = line[:len(line) - len(body)]
        starts = depth == 0 and not continued
        if starts:
            lone = _LONE.fullmatch(body)
            if lone is not None and "b" not in _PREFIX.match(literals[int(lone.group(1))]).group().lower():
                under = doc_under is not None and indent != doc_under and indent.startswith(doc_under)
                if (opening and not indent) or under:
                    opening, doc_under = False, None
                    if not keep_docs:
                        continue
                    kept.append(line)
                    continue
            word = _WORD.match(body)
            head_word, head_indent = (word.group() if word else ""), indent
        opening = False
        depth += sum(line.count(c) for c in "([{") - sum(line.count(c) for c in ")]}")
        if depth < 0:
            return None
        continued = line.endswith("\\")
        doc_under = head_indent if (depth == 0 and not continued and head_word in DEF_WORDS
                                    and line.endswith(":")) else None
        kept.append(line)
    if depth != 0 or continued:
        return None
    return _LONE.sub(lambda found: literals[int(found.group(1))], "\n".join(kept))


def code_digest(rel: str, data: bytes) -> str:
    """The sha256 a key holds for the closure file REL with the bytes DATA: of its `code_text` when it is a .mojo file
    read without doubt, else of its raw bytes; the form word says which."""
    if rel.endswith(".mojo"):
        try:
            text = code_text(data.decode("utf-8"), keep_docs=rel.startswith(DOCS_SHIPPED))
        except UnicodeDecodeError:
            text = None
        if text is not None:
            return hashlib.sha256(CODE_FORM + text.encode("utf-8")).hexdigest()
    return hashlib.sha256(RAW_FORM + data).hexdigest()


def digest_file(item: tuple[str, str]) -> tuple[str, str]:
    """(REL, `code_digest` of the file at PATH) for (REL, PATH): one unit of a worker pool."""
    rel, path = item
    with open(path, "rb") as f:
        return rel, code_digest(rel, f.read())
