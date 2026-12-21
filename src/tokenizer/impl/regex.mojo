# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Regular expressions as a tokenizer.json writes them: the syntax and the
meaning of Oniguruma's default syntax over UTF-8 (what Hugging Face's library
runs), compiled once per load and matched without exponential time.

SERVED. Literals and escapes (`\\t \\n \\r \\f \\v \\a \\e \\xHH \\x{H..} \\uHHHH`,
octal, `\\cX`); `.`; `\\d \\D \\w \\W \\s \\S \\h \\H \\R \\N \\O \\X`; `\\p{..}`, `\\P{..}`,
`\\p{^..}` with every general category (short and long names), every script and
its short name, Alphabetic, Lowercase, Uppercase, the Emoji properties, the
POSIX names, Any, Assigned, ASCII; classes with ranges, negation, nesting,
`&&` and `[:name:]`; groups `(..) (?:..) (?<name>..) (?>..)`, options
`(?imx-imx)` and `(?imx-imx:..)`, comments; alternation, leftmost-first;
quantifiers `? * + {n} {n,} {,m} {n,m}`, lazy (`?` after) and possessive (`+`
after `? * +`; after an interval `+` repeats the group, as Oniguruma reads
it); `^ $` (line edges), `\\A \\z \\Z \\b \\B \\G`; lookahead, negative lookahead,
lookbehind whose alternatives each have a fixed length. `(?i)` folds case by
Unicode's case folding, foldings to several characters included.

THE CLASSES as Oniguruma 6.9.9 has them (its tables are Unicode 16.0.0):
`\\d` Decimal_Number, `\\s` White_Space, `\\h` the hex digits; `\\w` (and the
word edges `\\b \\B`) Alphabetic, Mark, Decimal_Number and
Connector_Punctuation, and outside a class a character below U+0100 is read
from its Latin-1 table (regenc unicode.c `EncUNICODE_ISO_8859_1_CtypeTable`,
which `onigenc_unicode_is_code_ctype` reads below 256), so ² ³ ¹ ¼ ½ ¾ are word
characters for `\\w` but not for `[\\w]` or `\\p{Word}`; `[[:punct:]]`
Punctuation and Symbol (its CR_PosixPunct), `\\p{Punct}` Punctuation only (its
CR_P). `\\X` is one extended grapheme cluster as Oniguruma breaks them (rules
GB3 .. GB13 without GB9c, which its unicode.c does not have). `\\G` is where the
search began (the iterator's place after the previous match).

REFUSED BY ITS NAME: back references and subexpression calls (`\\1`, `\\k`,
`\\g`), conditionals, the absent operator, `\\K`, `\\y`, `\\Y`, `\\G` inside a
lookaround, raw bytes above `\\x7F`, lookbehind of no fixed length, options
other than i, m and x, a property name that is none of the above (blocks,
ages), a pattern whose counted repeats expand past MAX_PROGRAM instructions,
and one whose classes hold more than MAX_RANGES range ends (the compiled form
is then at most MAX_PROGRAM x 4 + MAX_RANGES words).

THE BOUND. The compiled program is matched by backtracking that records every
(record, position) it has reached, a record being each branch (SPLIT) and each
place where two paths of the program join (JOIN, written at the end of an
alternation, of a counted repeat, at the head of a `+` loop and where a
case-folded run's long foldings land; `regex_compile` checks that no other
instruction has two ways in). Whether the program reaches its end from a record
at a position does not depend on how it got there (there are no back
references; `\\G` is the one thing that does, and its records at the new
search's start are cleared before each search), so each (record, position) is
explored once over the whole text and every starting point, and between two
records a path is straight: each instruction runs at most once per position.
The time is at most proportional to (program length) x (text length), for any
accepted pattern and any text, lookarounds, lazy and possessive quantifiers
and counted repeats included (a count is written out, so `{1,1000}` is 1000
copies: the program's length, refused past MAX_PROGRAM). The record is one bit
a record and position, and for the records inside a lookaround or an atomic
group one Int32, which keeps where they ended: (records + 1) x (text bytes + 1)
bits and 4 bytes per inner record and position, for the one text a step
matches at a time.

A byte that starts no well-formed UTF-8 sequence is a character that no class
and no literal matches, a negated class included.

THE PYTHON DIALECT (lane w550-a17, 2026-12-20: scikit-learn's text vectorizers'
`token_pattern`, compiled by Python's `re` there). `regex_compile_python` reads
the same compiler with Python's meaning, over the SUBSET a vectorizer pattern
uses, and refuses everything else by name, so a pattern is matched exactly as
Python matches it or not at all:
  served   literals and the escapes `\\a \\f \\n \\r \\t \\v \\xHH \\uHHHH
           \\UHHHHHHHH \\0oo` and a non-letter character escaped; `.` (not a
           newline); classes `[..]` with ranges, negation and the escapes
           `\\w \\W \\d \\D \\s \\S` (and `\\b`, a backspace, inside one);
           `\\w \\W \\d \\D \\s \\S \\b \\B \\A \\Z \\z` outside; `^` the text's
           start and `$` its end or before a final newline (no MULTILINE);
           groups `(..)` and `(?P<name>..)` (captures), `(?:..)`, `(?#..)`;
           the flag `(?u)` (str patterns are Unicode already); alternation,
           leftmost-first; the quantifiers `? * + {n} {n,} {,m} {n,m}`, greedy
           or lazy (`?` after, `{n}?` included).
  refused  every other flag (`(?i)`, `(?m)`, `(?s)`, `(?x)`, `(?a)`, `(?L)`),
           back references, lookaround, atomic groups and possessive
           quantifiers, a second quantifier on one item ("multiple repeat"),
           `\\p`, `\\N{..}`, `\\G`, `\\X` and Oniguruma's other escapes, an
           unknown letter escape ("bad escape"), and `[`, `&&`, `||`, `--`,
           `~~` inside a class (Python reads them as characters with a
           FutureWarning, kept out rather than guessed), and a quantifier
           with a varying count (`* + ? {n,m}`, greedy or lazy) on an item
           that can match nothing (`(a?)*`, `(?:b?|a)*`): sre ends such a
           repeat on an empty iteration and goes on, where this matcher
           fails the iteration at its record and backtracks into the body,
           so the two may choose different matches. Python's own errors
           are kept: an anchor or a leading interval repeated ("nothing to
           repeat"), a class escape in a range ("bad character range"), an
           octal escape above 0o377, a bad or repeated group name, a `]`
           right after `[` is a character.
  classes  Python's str classes: `\\w` the characters str.isalnum() accepts
           (General_Category L* and N*) and `_`; `\\d` Decimal_Number; `\\s`
           White_Space and U+001C..U+001F (str.isspace); `\\b \\B` on that `\\w`.
           The categories are the tokenizer's Unicode 16.0.0 tables
           (tokenizer/impl/unicode_class.mojo UNICODE_VERSION_PINNED), the
           version CPython 3.14's unicodedata carries; an older CPython
           (3.12: Unicode 15.0) differs only on characters assigned since.
  find-all `regex_find_all_python` is `re.findall`'s walk (CPython 3.7+): a
           match may be empty right after a non-empty one; after an empty match
           the next one must not be empty at the same place. With exactly one
           capturing group each match answers that group's span (the text it
           last captured on the matching path; an unset group an empty span).
The captures are SAVE instructions on a straight path; the matcher keeps the
first successful path's captures by an undo log that backtracking unwinds.
Every record a pruned path meets has failed (a record still open would be a
cycle, an empty iteration, which the refusal of a varying count over a
nullable item rules out), so the first match found is Python's leftmost-first
match and its captures are the ones that path set. The tokenizer's dialect never writes a SAVE and its matcher
is compiled without the undo log (`_run[False]`): its calls cost what they did.
"""
from std.builtin.sort import sort
from tokenizer.impl.grapheme import GraphemeTables, grapheme_end
from tokenizer.impl.unicode_steps import (
    StepTables, char_at, char_before, space_ranges, UC_LETTER, UC_MARK, UC_NUMBER, UC_PUNCTUATION, UC_SYMBOL,
    UC_SEPARATOR, UC_OTHER, UC_NAMES, UC_LU, UC_LL, UC_LT, UC_ND, UC_NL, UC_PC, UC_CN, UC_CC, UC_CS, UC_ZS,
)

comptime MAX_PROGRAM = 400000
comptime MAX_NESTING = 250
comptime MAX_RANGES = 1 << 22
"""The range ends all of one pattern's classes may hold (4M Ints, 32 MB)."""
comptime _TOP = 0x10FFFF

# the program's instructions (op, x, y, z)
comptime OP_CHAR = 0      # x: the code point
comptime OP_SET = 1       # x: the set
comptime OP_SPLIT = 2     # x: tried first, y: tried next, z: the branch's record
comptime OP_JUMP = 3      # x
comptime OP_ACCEPT = 4
comptime OP_LINE_START = 5
comptime OP_LINE_END = 6
comptime OP_TEXT_START = 7
comptime OP_TEXT_END = 8
comptime OP_TEXT_END_LINE = 9
comptime OP_WORD_EDGE = 10
comptime OP_NOT_WORD_EDGE = 11
comptime OP_LOOK = 12     # x: where to go on, y: 1 negative; the body follows, to its ACCEPT
comptime OP_BEHIND = 13   # x, y as LOOK, z: how many characters back the body starts
comptime OP_ATOMIC = 14   # x: where to go on; the body follows
comptime OP_JOIN = 15     # z: the record of the place two paths join; then on
comptime OP_SEARCH_START = 16  # \G
comptime OP_CLUSTER = 17  # \X: one extended grapheme cluster
comptime OP_SAVE = 18     # x: a capture slot (THE PYTHON DIALECT only: 2 (g - 1) opens group g, 2 (g - 1) + 1 shuts it)

# syntax tree nodes
comptime _N_EMPTY = 0
comptime _N_CHAR = 1      # a
comptime _N_SET = 2       # a
comptime _N_RUN = 3       # kids: case-folded code points, matched case-insensitively
comptime _N_CAT = 4
comptime _N_ALT = 5
comptime _N_REPEAT = 6    # a: child, b: _GREEDY / _LAZY / _POSSESSIVE, lo, hi (-1: no bound)
comptime _N_LOOK = 7      # a: child, b: 1 negative
comptime _N_BEHIND = 8    # a: child, b: 1 negative
comptime _N_ATOMIC = 9    # a: child
comptime _N_ASSERT = 10   # a: the OP_*
comptime _N_CLUSTER = 11  # \X
comptime _N_CAPTURE = 12  # a: child, b: the group's number (THE PYTHON DIALECT only)
comptime _GREEDY = 0
comptime _LAZY = 1
comptime _POSSESSIVE = 2


# ---------------------------------------------------------------- sets: ascending disjoint [first, last] pairs


def set_union(a: List[Int], b: List[Int]) raises -> List[Int]:
    """The pairs of both, sorted and joined."""
    var keys = List[Int](capacity=(len(a) + len(b)) // 2)
    for k in range(0, len(a), 2):  # small-loop(one class's ranges)
        keys.append((a[k] << 24) | a[k + 1])
    for k in range(0, len(b), 2):  # small-loop(one class's ranges)
        keys.append((b[k] << 24) | b[k + 1])
    sort(keys)
    var pairs = List[Int](capacity=2 * len(keys))
    for k in range(len(keys)):  # small-loop(one class's ranges)
        var first = keys[k] >> 24
        var last = keys[k] & 0xFFFFFF
        var n = len(pairs)
        if n > 0 and first <= pairs[n - 1] + 1:
            pairs[n - 1] = max(pairs[n - 1], last)
        else:
            pairs.append(first)
            pairs.append(last)
    return pairs^


def set_not(a: List[Int]) -> List[Int]:
    var pairs = List[Int](capacity=len(a) + 2)
    var at = 0
    for k in range(0, len(a), 2):  # small-loop(one class's ranges)
        if a[k] > at:
            pairs.append(at)
            pairs.append(a[k] - 1)
        at = a[k + 1] + 1
    if at <= _TOP:
        pairs.append(at)
        pairs.append(_TOP)
    return pairs^


def set_and(a: List[Int], b: List[Int]) -> List[Int]:
    var pairs = List[Int]()
    var i = 0
    var j = 0
    while i < len(a) and j < len(b):  # small-loop(two classes' ranges)
        var first = max(a[i], b[j])
        var last = min(a[i + 1], b[j + 1])
        if first <= last:
            pairs.append(first)
            pairs.append(last)
        if a[i + 1] < b[j + 1]:
            i += 2
        else:
            j += 2
    return pairs^


def set_has(a: List[Int], cp: Int) -> Bool:
    var lo = 0
    var hi = len(a) // 2 - 1
    while lo <= hi:  # small-loop(one binary search)
        var mid = (lo + hi) // 2
        if cp < a[2 * mid]:
            hi = mid - 1
        elif cp > a[2 * mid + 1]:
            lo = mid + 1
        else:
            return True
    return False


# ---------------------------------------------------------------- the compiled form


struct Regex(Copyable, Movable):
    """A compiled pattern (module note). Set `s` is the pairs
    `ranges[set_start[s] : set_start[s + 1]]`, its ASCII members also as 128
    bits."""

    var op: List[Int]
    var x: List[Int]
    var y: List[Int]
    var z: List[Int]
    var set_start: List[Int]
    var ranges: List[Int]
    var ascii: List[UInt64]
    var word_set: Int
    var n_branches: Int
    """The records: the branches (SPLIT) and the joins (JOIN)."""
    var n_inner: Int
    """The records inside a lookaround or atomic group are 0 .. n_inner - 1."""
    var uses_start: Bool
    """The program holds `\\G`."""
    var clusters: Optional[GraphemeTables]
    """The program holds `\\X`: the cluster tables."""
    var set_of: Dict[Int, Int]
    """A set's hash to its index (an equal set is kept once)."""
    var n_groups: Int
    """THE PYTHON DIALECT: the capturing groups (0 in the tokenizer's dialect)."""

    def __init__(out self):
        self.op = List[Int]()
        self.x = List[Int]()
        self.y = List[Int]()
        self.z = List[Int]()
        self.set_start = [0]
        self.ranges = List[Int]()
        self.ascii = List[UInt64]()
        self.word_set = -1
        self.n_branches = 0
        self.n_inner = 0
        self.uses_start = False
        self.clusters = Optional[GraphemeTables]()
        self.set_of = Dict[Int, Int]()
        self.n_groups = 0

    def add_set(mut self, pairs: List[Int]) raises -> Int:
        """The index of the set (an equal one is kept once: one hash lookup, so the load stays linear in the
        pattern); refused past MAX_RANGES range ends in all."""
        var n = len(self.set_start) - 1
        var h = UInt64(14695981039346656037)
        for k in range(len(pairs)):  # small-loop(one class's ranges)
            h = (h ^ UInt64(pairs[k])) * UInt64(1099511628211)
        var key = Int(h >> 1)
        var seen = self.set_of.get(key)
        if seen:
            var s = seen.value()
            var at = self.set_start[s]
            var same = self.set_start[s + 1] - at == len(pairs)
            if same:
                for k in range(len(pairs)):  # small-loop(one class's ranges)
                    if self.ranges[at + k] != pairs[k]:
                        same = False
                        break
            if same:
                return s
        if len(self.ranges) + len(pairs) > MAX_RANGES:
            raise Error("tokenizer: the pattern's classes hold more than " + String(MAX_RANGES)
                        + " range ends, which is not supported")
        if not seen:
            self.set_of[key] = n
        self.ranges.extend(pairs.copy())
        self.set_start.append(len(self.ranges))
        var low = UInt64(0)
        var high = UInt64(0)
        for c in range(128):  # small-loop(the ASCII characters)
            if set_has(pairs, c):
                if c < 64:
                    low |= UInt64(1) << UInt64(c)
                else:
                    high |= UInt64(1) << UInt64(c - 64)
        self.ascii.append(low)
        self.ascii.append(high)
        return n

    @always_inline
    def in_set(self, s: Int, cp: Int) -> Bool:
        if cp < 0:
            return False
        if cp < 128:
            return (self.ascii[2 * s + (cp >> 6)] >> UInt64(cp & 63)) & 1 == 1
        var lo = self.set_start[s] // 2
        var hi = self.set_start[s + 1] // 2 - 1
        while lo <= hi:  # small-loop(one binary search)
            var mid = (lo + hi) // 2
            if cp < self.ranges[2 * mid]:
                hi = mid - 1
            elif cp > self.ranges[2 * mid + 1]:
                lo = mid + 1
            else:
                return True
        return False

    def same_program(self, other: Regex) -> Bool:
        """The two patterns compile to the same program: they match the same,
        however they are spelled. (Two programs that differ may still match
        the same; this answers only what it can see.)"""
        if (
            len(self.op) != len(other.op) or len(self.ranges) != len(other.ranges)
            or len(self.set_start) != len(other.set_start)
        ):
            return False
        for i in range(len(self.op)):  # small-loop(the program, at load)
            if (
                self.op[i] != other.op[i] or self.x[i] != other.x[i] or self.y[i] != other.y[i]
                or self.z[i] != other.z[i]
            ):
                return False
        for i in range(len(self.ranges)):  # small-loop(the classes' ranges, at load)
            if self.ranges[i] != other.ranges[i]:
                return False
        for i in range(len(self.set_start)):  # small-loop(the classes, at load)
            if self.set_start[i] != other.set_start[i]:
                return False
        return True


# ---------------------------------------------------------------- the parser and the compiler


struct _Node(Copyable, Movable):
    var kind: Int
    var a: Int
    var b: Int
    var lo: Int
    var hi: Int
    var kids: List[Int]

    def __init__(out self, kind: Int, a: Int = 0, b: Int = 0):
        self.kind = kind
        self.a = a
        self.b = b
        self.lo = 0
        self.hi = 0
        self.kids = List[Int]()


struct _Compiler(Movable):
    """One pattern being read (its code points, the place, the options in
    force) and the program being written."""

    var cps: List[Int]
    var at: Int
    var ignore: Bool
    var dotall: Bool
    var extended: Bool
    var depth: Int
    var nodes: List[_Node]
    var r: Regex
    var inner: Int
    """Above 0 while the body of a lookaround or atomic group is written."""
    var pending: List[Int]
    """Branches outside every such body: their records follow the inner ones."""
    var looking: Int
    """Above 0 while a lookaround's body is read (`\\G` is refused there)."""
    var python: Bool
    """THE PYTHON DIALECT (module note): Python's `re` meaning over its subset, the rest refused."""
    var group_names: List[String]
    """THE PYTHON DIALECT: the `(?P<name>..)` names read so far (a second use is Python's error)."""

    def __init__(out self, pattern: String):
        self.cps = List[Int]()
        for c in pattern.codepoints():  # small-loop(one pattern's characters)
            self.cps.append(Int(c))
        self.at = 0
        self.ignore = False
        self.dotall = False
        self.extended = False
        self.depth = 0
        self.nodes = List[_Node]()
        self.r = Regex()
        self.inner = 0
        self.pending = List[Int]()
        self.looking = 0
        self.python = False
        self.group_names = List[String]()

    # ------------------------------------------------ reading

    def _refuse(self, what: String) raises:
        if self.python:
            raise Error("ValueError: token_pattern: the pattern's " + what + " is outside the regular expressions "
                + "the vectorizers match exactly (classes, \\w \\d \\s \\b, the quantifiers ? * + {m,n} greedy or "
                + "lazy, alternation and groups; at character " + String(self.at) + ")")
        raise Error("tokenizer: the pattern's " + what + " is not supported (at character " + String(self.at) + ")")

    def _wrong(self, what: String) raises:
        if self.python:
            raise Error("ValueError: token_pattern is not a regular expression: " + what + " (at character "
                + String(self.at) + ")")
        raise Error("tokenizer: the pattern is not a regular expression: " + what + " (at character "
                    + String(self.at) + ")")

    @always_inline
    def _more(self) -> Bool:
        return self.at < len(self.cps)

    @always_inline
    def _peek(self, ahead: Int = 0) -> Int:
        var i = self.at + ahead
        return self.cps[i] if i < len(self.cps) else -1

    def _looking(self, text: String) -> Bool:
        """Whether the ASCII `text` stands here."""
        var b = text.as_bytes()
        for k in range(len(b)):  # small-loop(a few characters)
            if self._peek(k) != Int(b[k]):
                return False
        return True

    def _node(mut self, var node: _Node) -> Int:
        self.nodes.append(node^)
        return len(self.nodes) - 1

    def _set_node(mut self, pairs: List[Int]) raises -> Int:
        var s = self.r.add_set(pairs)
        return self._node(_Node(_N_SET, s))

    def _alternatives(mut self, mut tables: StepTables) raises -> Int:
        """`a|b|..` up to `)` or the end (not consumed)."""
        self.depth += 1
        if self.depth > MAX_NESTING:
            self._refuse(String("nesting deeper than ") + String(MAX_NESTING))
        var alt = _Node(_N_ALT)
        alt.kids.append(self._sequence(tables))
        while self._peek() == ord("|"):  # small-loop(one group's alternatives)
            self.at += 1
            alt.kids.append(self._sequence(tables))
        self.depth -= 1
        if len(alt.kids) == 1:
            return alt.kids[0]
        return self._node(alt^)

    def _sequence(mut self, mut tables: StepTables) raises -> Int:
        """One alternative."""
        var cat = _Node(_N_CAT)
        var run = List[Int]()  # case-insensitive literals not yet closed into a node
        while self._more():  # small-loop(one alternative's items)
            var c = self._peek()
            if c == ord("|") or c == ord(")"):
                break
            if self.extended and (set_has(space_ranges(), c) or c == ord("#")):
                if c == ord("#"):
                    while self._more() and self._peek() != 10:  # small-loop(one comment)
                        self.at += 1
                else:
                    self.at += 1
                continue
            if self._looking("(?#"):
                while self._more() and self._peek() != ord(")"):  # small-loop(one comment)
                    self.at += 1
                if not self._more():
                    self._wrong("a comment without its end")
                self.at += 1
                continue
            if c == ord("(") and self._peek(1) == ord("?") and self._options_ahead():
                var saved_i = self.ignore
                var saved_m = self.dotall
                var saved_x = self.extended
                var scoped = self._options()
                if scoped:
                    var body = self._alternatives(tables)
                    self._close()
                    self.ignore = saved_i
                    self.dotall = saved_m
                    self.extended = saved_x
                    self._close_run(run, cat)
                    cat.kids.append(self._quantified(body))
                else:
                    # the options hold to the end of the group, its later alternatives included
                    var rest = self._alternatives(tables)
                    self.ignore = saved_i
                    self.dotall = saved_m
                    self.extended = saved_x
                    self._close_run(run, cat)
                    cat.kids.append(rest)
                continue
            var literal = -1
            var node = -1
            self._atom(tables, literal, node)
            if literal >= 0:
                var counted = self._quantifier_ahead()
                if not self.ignore:
                    node = self._node(_Node(_N_CHAR, literal))
                else:
                    tables.need_characters()
                    if counted:
                        self._close_run(run, cat)
                    self._folded(literal, tables, run)
                    if not counted:
                        continue
                    var alone = _Node(_N_RUN)
                    alone.kids = run.copy()
                    run.clear()
                    node = self._node(alone^)
            self._close_run(run, cat)
            cat.kids.append(self._quantified(node))
        self._close_run(run, cat)
        if len(cat.kids) == 1:
            return cat.kids[0]
        return self._node(cat^)

    def _close_run(mut self, mut run: List[Int], mut cat: _Node):
        if len(run) == 0:
            return
        var node = _Node(_N_RUN)
        node.kids = run.copy()
        run.clear()
        cat.kids.append(self._node(node^))

    def _folded(self, cp: Int, tables: StepTables, mut run: List[Int]):
        """The character's full case folding appended to `run`."""
        for k in range(len(tables.fold_long)):  # small-loop(the hundred long foldings, per literal of a pattern)
            ref row = tables.fold_long[k]
            if row[0] == cp:
                for i in range(1, len(row)):  # small-loop(two or three characters)
                    run.append(row[i])
                return
        run.append(tables.simple_fold(cp))

    def _options_ahead(self) -> Bool:
        """`(?` followed by option letters, then `)` or `:`."""
        var k = 2
        while True:  # small-loop(a few option letters)
            var c = self._peek(k)
            if c == ord(")") or c == ord(":"):
                return k > 2
            if not ((c >= ord("a") and c <= ord("z")) or (c >= ord("A") and c <= ord("Z")) or c == ord("-")):
                return False
            k += 1

    def _options(mut self) raises -> Bool:
        """`(?imx-imx:` or `(?imx-imx)`: the options set; True for the first."""
        self.at += 2
        var on = True
        while True:  # small-loop(a few option letters)
            var c = self._peek()
            self.at += 1
            if c == ord(":"):
                return True
            if c == ord(")"):
                return False
            if self.python:
                # THE PYTHON DIALECT: `(?u)` only (a str pattern is Unicode already); every other flag refused
                if c != ord("u") or not on:
                    self.at -= 1
                    self._refuse("flag (?" + (String(chr(c)) if c >= 0 else String("")) + ")")
                continue
            if c == ord("-"):
                on = False
            elif c == ord("i"):
                self.ignore = on
            elif c == ord("m"):
                self.dotall = on
            elif c == ord("x"):
                self.extended = on
            else:
                self.at -= 1
                self._refuse("option (?" + String(chr(c)) + ")")

    def _close(mut self) raises:
        if self._peek() != ord(")"):
            self._wrong("a group without its )")
        self.at += 1

    def _group(mut self, mut tables: StepTables) raises -> Int:
        """`(..)` in every form but the options; a capture is only a group,
        since nothing reads it."""
        self.at += 1
        if self.python:
            return self._python_group(tables)
        var kind = _N_EMPTY
        var negative = 0
        if self._peek() == ord("?"):
            var c = self._peek(1)
            if c == ord(":"):
                self.at += 2
            elif c == ord("="):
                self.at += 2
                kind = _N_LOOK
            elif c == ord("!"):
                self.at += 2
                kind = _N_LOOK
                negative = 1
            elif c == ord(">"):
                self.at += 2
                kind = _N_ATOMIC
            elif c == ord("<") and (self._peek(2) == ord("=") or self._peek(2) == ord("!")):
                negative = 1 if self._peek(2) == ord("!") else 0
                self.at += 3
                kind = _N_BEHIND
            elif c == ord("<") or c == ord("'"):
                var stop = ord(">") if c == ord("<") else ord("'")
                self.at += 2
                while self._more() and self._peek() != stop:  # small-loop(one group's name)
                    self.at += 1
                if not self._more():
                    self._wrong("a group name without its end")
                self.at += 1
            elif c == ord("~"):
                self._refuse("absent operator (?~")
            elif c == ord("("):
                self._refuse("conditional (?(")
            else:
                self._refuse("group (?" + (String(chr(c)) if c >= 0 else String("")))
        elif self._peek() == ord("*"):
            self._refuse("callout (*")
        var saved_i = self.ignore
        var saved_m = self.dotall
        var saved_x = self.extended
        var around = 1 if kind == _N_LOOK or kind == _N_BEHIND else 0
        self.looking += around
        var body = self._alternatives(tables)
        self.looking -= around
        self._close()
        self.ignore = saved_i
        self.dotall = saved_m
        self.extended = saved_x
        if kind == _N_EMPTY:
            return body
        return self._node(_Node(kind, body, negative))

    def _python_group(mut self, mut tables: StepTables) raises -> Int:
        """THE PYTHON DIALECT's groups, the `(` just read: a capture `(..)` or `(?P<name>..)` (numbered in the order
        their `(` stand, as Python numbers them), `(?:..)`; every other group form refused by its name."""
        var capture = True
        if self._peek() == ord("?"):
            var c = self._peek(1)
            if c == ord(":"):
                self.at += 2
                capture = False
            elif c == ord("P") and self._peek(2) == ord("<"):
                self.at += 3
                var name = String("")
                while self._more() and self._peek() != ord(">"):  # small-loop(one group's name)
                    var g = self._peek()
                    # Python: the name is an identifier ("bad character in group name"); a character past ASCII is
                    # taken as Python's identifier rule takes letters of every script
                    var ok = g == 0x5F or (g >= 0x61 and g <= 0x7A) or (g >= 0x41 and g <= 0x5A) or g >= 0x80 or (
                        g >= 0x30 and g <= 0x39 and name.byte_length() > 0)
                    if not ok:
                        self._wrong("bad character in group name")
                    name += String(chr(g))
                    self.at += 1
                if not self._more() or name.byte_length() == 0:
                    self._wrong("missing group name" if self._more() else "missing >, unterminated name")
                for k in range(len(self.group_names)):  # small-loop(the pattern's group names)
                    if self.group_names[k] == name:
                        self._wrong("redefinition of group name " + name)
                self.group_names.append(name^)
                self.at += 1
            elif c == ord("P") and self._peek(2) == ord("="):
                self._refuse("back reference (?P=")
            elif c == ord("=") or c == ord("!"):
                self._refuse("lookahead (?" + String(chr(c)))
            elif c == ord("<"):
                self._refuse("lookbehind (?<")
            elif c == ord(">"):
                self._refuse("atomic group (?>")
            elif c == ord("("):
                self._refuse("conditional (?(")
            else:
                self._refuse("group (?" + (String(chr(c)) if c >= 0 else String("")))
        var number = 0
        if capture:
            self.r.n_groups += 1
            number = self.r.n_groups
        var body = self._alternatives(tables)
        self._close()
        if not capture:
            return body
        return self._node(_Node(_N_CAPTURE, body, number))

    def _interval(self, mut lo: Int, mut hi: Int) -> Int:
        """`{n}`, `{n,}`, `{,m}` or `{n,m}` here: its length in characters, 0
        when the brace is a literal."""
        if self._peek() != ord("{"):
            return 0
        var k = 1
        var first = -1
        var second = -1
        while self._peek(k) >= 48 and self._peek(k) <= 57:  # small-loop(a few digits)
            first = max(first, 0) * 10 + self._peek(k) - 48
            first = min(first, MAX_PROGRAM + 1)
            k += 1
        if self._peek(k) == ord("}") and first >= 0:
            lo = first
            hi = first
            return k + 1
        if self._peek(k) != ord(","):
            return 0
        k += 1
        while self._peek(k) >= 48 and self._peek(k) <= 57:  # small-loop(a few digits)
            second = max(second, 0) * 10 + self._peek(k) - 48
            second = min(second, MAX_PROGRAM + 1)
            k += 1
        if self._peek(k) != ord("}") or (first < 0 and second < 0):
            return 0
        lo = max(first, 0)
        hi = second
        return k + 1

    def _quantifier_ahead(self) -> Bool:
        var c = self._peek()
        if c == ord("?") or c == ord("*") or c == ord("+"):
            return True
        var lo = 0
        var hi = 0
        return self._interval(lo, hi) > 0

    def _quantified(mut self, var node: Int) raises -> Int:
        """The quantifiers after an item, each around what is before it."""
        while self._more():  # small-loop(one item's quantifiers)
            var c = self._peek()
            var lo = 0
            var hi = -1
            var mode = _GREEDY
            if c == ord("?") or c == ord("*") or c == ord("+"):
                self.at += 1
                lo = 1 if c == ord("+") else 0
                hi = 1 if c == ord("?") else -1
                if self._peek() == ord("?"):
                    self.at += 1
                    mode = _LAZY
                elif self._peek() == ord("+"):
                    if self.python:
                        self._refuse("possessive quantifier")
                    self.at += 1
                    mode = _POSSESSIVE
            else:
                var width = self._interval(lo, hi)
                if width == 0:
                    break
                if hi >= 0 and lo > hi:
                    self._refuse("interval {n,m} with n above m")
                self.at += width
                # {n}? is (..{n})?, as Oniguruma reads it; the loop then takes the ? as the next quantifier.
                # THE PYTHON DIALECT: a ? after any interval makes it lazy ({n}? matches as {n} does)
                if self._peek() == ord("?") and (lo != hi or self.python):
                    self.at += 1
                    mode = _LAZY
                elif self.python and self._peek() == ord("+"):
                    self._refuse("possessive quantifier")
            if self.python:
                if self.nodes[node].kind == _N_ASSERT:
                    # Python's re repeats no anchor (`^*`, `\b{2}`): "nothing to repeat"
                    self._wrong("nothing to repeat")
                if hi != lo and self._nullable(node):
                    # Python's sre ends a repeat on an iteration that matched nothing and goes on with what follows
                    # (MAX_UNTIL / MIN_UNTIL's last_ptr test); this matcher fails such an iteration at its record
                    # (THE BOUND) and backtracks into the body: the two choose differently on `(?:b?|a)*` over "a".
                    # A varying count over an item that can match nothing is therefore outside the exact subset
                    self._refuse("quantifier with a varying count on an item that can match nothing")
            var repeat = _Node(_N_REPEAT, node, mode)
            repeat.lo = lo
            repeat.hi = hi
            node = self._node(repeat^)
            if self.python and self._quantifier_ahead():
                # Python's re refuses a quantifier on a quantified item ("multiple repeat")
                self._wrong("multiple repeat")
        return node

    def _hex_digits(mut self, most: Int) -> Int:
        """Up to `most` hex digits' value, -1 for none."""
        var v = -1
        for _ in range(most):  # small-loop(a few digits)
            var c = self._peek()
            var d: Int
            if c >= 48 and c <= 57:
                d = c - 48
            elif c >= 65 and c <= 70:
                d = c - 55
            elif c >= 97 and c <= 102:
                d = c - 87
            else:
                break
            v = max(v, 0) * 16 + d
            self.at += 1
        return v

    def _escape(mut self, mut tables: StepTables, mut literal: Int, mut pairs: List[Int], inside: Bool) raises -> Bool:
        """An escape that is the same in and out of a class, `\\` just read: a
        character (`literal`) or a class (`pairs`); False when it is neither
        (the place is then at the letter)."""
        var c = self._peek()
        if c < 0:
            self._wrong("a \\ at the end")
        self.at += 1
        if self.python:
            return self._python_escape(tables, c, literal, pairs)
        if c == ord("t"):
            literal = 9
        elif c == ord("n"):
            literal = 10
        elif c == ord("r"):
            literal = 13
        elif c == ord("f"):
            literal = 12
        elif c == ord("v"):
            literal = 11
        elif c == ord("a"):
            literal = 7
        elif c == ord("e"):
            literal = 27
        elif c == ord("c"):
            literal = self._peek() & 0x1F
            self.at += 1
        elif c == ord("x"):
            if self._peek() == ord("{"):
                self.at += 1
                literal = self._hex_digits(8)
                if literal < 0 or literal > _TOP or self._peek() != ord("}"):
                    self._wrong("\\x{ without a code point and }")
                self.at += 1
            else:
                literal = self._hex_digits(2)
                if literal < 0:
                    literal = 0
                if literal > 0x7F:
                    self._refuse("raw byte \\xHH above 7F (write the character or \\x{..})")
        elif c == ord("u"):
            var began = self.at
            literal = self._hex_digits(4)
            if self.at - began != 4:
                self._wrong("\\u without four hex digits")
        elif c == ord("0"):
            literal = 0
            for _ in range(2):  # small-loop(two octal digits)
                if self._peek() >= 48 and self._peek() <= 55:
                    literal = literal * 8 + self._peek() - 48
                    self.at += 1
        elif c == ord("d") or c == ord("D"):
            tables.need_characters()
            pairs = tables.category_ranges(1 << UC_ND)
            if c == ord("D"):
                pairs = set_not(pairs)
        elif c == ord("s") or c == ord("S"):
            pairs = space_ranges()
            if c == ord("S"):
                pairs = set_not(pairs)
        elif c == ord("w") or c == ord("W"):
            pairs = word_ranges(tables, not inside)
            if c == ord("W"):
                pairs = set_not(pairs)
        elif c == ord("h") or c == ord("H"):
            pairs = [48, 57, 65, 70, 97, 102]
            if c == ord("H"):
                pairs = set_not(pairs)
        elif c == ord("p") or c == ord("P"):
            if self._peek() != ord("{"):
                self._refuse("\\p without {")
            self.at += 1
            var negative = c == ord("P")
            if self._peek() == ord("^"):
                negative = not negative
                self.at += 1
            var name = String("")
            while self._more() and self._peek() != ord("}"):  # small-loop(one property's name)
                name += String(chr(self._peek()))
                self.at += 1
            if not self._more():
                self._wrong("\\p{ without }")
            self.at += 1
            pairs = property_set(name, tables, False)
            if negative:
                pairs = set_not(pairs)
        else:
            self.at -= 1
            return False
        return True

    def _python_escape(mut self, mut tables: StepTables, c: Int, mut literal: Int, mut pairs: List[Int]) raises -> Bool:
        """THE PYTHON DIALECT's escapes that are the same in and out of a class, the letter `c` just read (module
        note); False when it is none of them (the place is then put back at the letter)."""
        if c == ord("t"):
            literal = 9
        elif c == ord("n"):
            literal = 10
        elif c == ord("r"):
            literal = 13
        elif c == ord("f"):
            literal = 12
        elif c == ord("v"):
            literal = 11
        elif c == ord("a"):
            literal = 7
        elif c == ord("x") or c == ord("u") or c == ord("U"):
            # Python reads exactly 2, 4 or 8 hex digits, a code point (\xE9 is U+00E9, not a byte)
            var want = 2 if c == ord("x") else (4 if c == ord("u") else 8)
            var began = self.at
            literal = self._hex_digits(want)
            if self.at - began != want:
                self._wrong("incomplete escape \\" + String(chr(c)))
            if literal > _TOP:
                self._wrong("bad escape \\U (above U+10FFFF)")
        elif c == ord("0"):
            literal = 0
            for _ in range(2):  # small-loop(two octal digits)
                if self._peek() >= 48 and self._peek() <= 55:
                    literal = literal * 8 + self._peek() - 48
                    self.at += 1
        elif c == ord("d") or c == ord("D"):
            tables.need_characters()
            pairs = tables.category_ranges(1 << UC_ND)
            if c == ord("D"):
                pairs = set_not(pairs)
        elif c == ord("s") or c == ord("S"):
            pairs = python_space_ranges()
            if c == ord("S"):
                pairs = set_not(pairs)
        elif c == ord("w") or c == ord("W"):
            pairs = python_word_ranges(tables)
            if c == ord("W"):
                pairs = set_not(pairs)
        else:
            self.at -= 1
            return False
        return True

    def _python_letter_escape(mut self, c: Int) raises:
        """THE PYTHON DIALECT: a letter escape this dialect does not serve, refused: Python's back references by
        name, the escapes only Oniguruma has (outside the subset), an unknown one (Python's "bad escape")."""
        if c >= ord("1") and c <= ord("9"):
            self._refuse("back reference \\" + String(chr(c)))
        if c == ord("p") or c == ord("P") or c == ord("N") or c == ord("G") or c == ord("X") or c == ord("h") or (
            c == ord("H") or c == ord("R") or c == ord("O") or c == ord("K") or c == ord("k") or c == ord("g")
        ) or c == ord("e") or c == ord("c") or c == ord("y") or c == ord("Y"):
            self._refuse("escape \\" + String(chr(c)))
        if (c >= ord("a") and c <= ord("z")) or (c >= ord("A") and c <= ord("Z")):
            self._wrong("bad escape \\" + String(chr(c)))

    def _atom(mut self, mut tables: StepTables, mut literal: Int, mut node: Int) raises:
        """One item: a plain character in `literal`, anything else in `node`."""
        var c = self._peek()
        if c == ord("("):
            node = self._group(tables)
            return
        if c == ord("["):
            self.at += 1
            node = self._set_node(self._class(tables))
            return
        if c == ord("?") or c == ord("*") or c == ord("+"):
            self._wrong("a quantifier with nothing before it")
        if self.python and c == ord("{"):
            var lo = 0
            var hi = 0
            if self._interval(lo, hi) > 0:
                # Python's re: an interval with no item before it ("nothing to repeat"); a brace that is no interval
                # is a character, as there
                self._wrong("nothing to repeat")
        self.at += 1
        if c == ord("."):
            if self.dotall:
                node = self._set_node([0, _TOP])
            else:
                node = self._set_node(set_not([10, 10]))
        elif c == ord("^"):
            # THE PYTHON DIALECT (no MULTILINE): the text's start
            node = self._node(_Node(_N_ASSERT, OP_TEXT_START if self.python else OP_LINE_START))
        elif c == ord("$"):
            # THE PYTHON DIALECT (no MULTILINE): the text's end or right before a final newline
            node = self._node(_Node(_N_ASSERT, OP_TEXT_END_LINE if self.python else OP_LINE_END))
        elif c != ord("\\"):
            literal = c
        else:
            var pairs = List[Int]()
            if self._escape(tables, literal, pairs, False):
                if literal < 0:
                    node = self._set_node(pairs)
                return
            c = self._peek()
            self.at += 1
            if self.python:
                if c == ord("A"):
                    node = self._node(_Node(_N_ASSERT, OP_TEXT_START))
                elif c == ord("Z") or c == ord("z"):
                    node = self._node(_Node(_N_ASSERT, OP_TEXT_END))  # Python's \Z is the text's end only
                elif c == ord("b") or c == ord("B"):
                    self.r.word_set = self.r.add_set(python_word_ranges(tables))
                    node = self._node(_Node(_N_ASSERT, OP_WORD_EDGE if c == ord("b") else OP_NOT_WORD_EDGE))
                else:
                    self._python_letter_escape(c)
                    literal = c
                return
            if c == ord("A"):
                node = self._node(_Node(_N_ASSERT, OP_TEXT_START))
            elif c == ord("z"):
                node = self._node(_Node(_N_ASSERT, OP_TEXT_END))
            elif c == ord("Z"):
                node = self._node(_Node(_N_ASSERT, OP_TEXT_END_LINE))
            elif c == ord("b") or c == ord("B"):
                self.r.word_set = self.r.add_set(word_ranges(tables, True))
                node = self._node(_Node(_N_ASSERT, OP_WORD_EDGE if c == ord("b") else OP_NOT_WORD_EDGE))
            elif c == ord("G"):
                if self.looking > 0:
                    self._refuse("\\G inside a lookaround")
                self.r.uses_start = True
                node = self._node(_Node(_N_ASSERT, OP_SEARCH_START))
            elif c == ord("X"):
                if not self.r.clusters:
                    self.r.clusters = GraphemeTables()
                node = self._node(_Node(_N_CLUSTER))
            elif c == ord("N"):
                node = self._set_node(set_not([10, 10]))
            elif c == ord("O"):
                node = self._set_node([0, _TOP])
            elif c == ord("R"):
                # (?>\r\n|[\n-\r\x85  ])
                var pair = _Node(_N_CAT)
                pair.kids.append(self._node(_Node(_N_CHAR, 13)))
                pair.kids.append(self._node(_Node(_N_CHAR, 10)))
                var either = _Node(_N_ALT)
                either.kids.append(self._node(pair^))
                either.kids.append(self._set_node([10, 13, 0x85, 0x85, 0x2028, 0x2029]))
                var body = self._node(either^)
                node = self._node(_Node(_N_ATOMIC, body))
            elif (
                (c >= ord("1") and c <= ord("9")) or c == ord("k") or c == ord("g") or c == ord("K")
                or c == ord("y") or c == ord("Y") or c == ord("C") or c == ord("M")
            ):
                self._refuse("\\" + String(chr(c)))
            else:
                literal = c

    def _class(mut self, mut tables: StepTables) raises -> List[Int]:
        """`[..]`, the `[` just read: its characters as pairs."""
        self.depth += 1
        if self.depth > MAX_NESTING:
            self._refuse(String("nesting deeper than ") + String(MAX_NESTING))
        var negative = False
        if self._peek() == ord("^"):
            negative = True
            self.at += 1
        var have = List[Int]()      # the operand being read
        var left = List[Int]()      # what stands left of the last &&
        var joined = False
        var first = True
        while True:  # small-loop(one class's items)
            if not self._more():
                self._wrong("a class without its ]")
            var c = self._peek()
            # THE PYTHON DIALECT: a `]` right after `[` or `[^` is always a character (sre_parse); with no later `]`
            # the class is then unterminated, as Python reports it
            if c == ord("]") and not (first and (self.python or self._closes_later())):
                self.at += 1
                break
            first = False
            if self.python and (c == ord("[") or (
                (c == ord("&") or c == ord("|") or c == ord("-") or c == ord("~")) and self._peek(1) == c
            )):
                # Python reads these as characters with a FutureWarning (a later version may read nested sets):
                # outside the subset, refused rather than guessed
                self._refuse("'" + String(chr(c)) + ("" if c == ord("[") else String(chr(c))) + "' inside a class")
            if c == ord("&") and self._peek(1) == ord("&"):
                self.at += 2
                left = set_and(left, have) if joined else have.copy()
                have = List[Int]()
                joined = True
                continue
            if c == ord("["):
                var name = self._posix()
                if name.byte_length() > 0:
                    var inverted = name.startswith("^")
                    var pairs = property_set(String(name[byte=1:]) if inverted else name, tables, True)
                    have = set_union(have, set_not(pairs) if inverted else pairs.copy())
                    continue
                self.at += 1
                var nested = self._class(tables)
                have = set_union(have, nested)
                continue
            var cp = -1
            var pairs = List[Int]()
            self._class_char(tables, cp, pairs)
            if cp < 0:
                if self.python and self._peek() == ord("-") and self._peek(1) != ord("]") and self._peek(1) >= 0:
                    # Python: a class escape (\w, \d, \s ...) cannot start a range ("bad character range")
                    self._wrong("bad character range")
                have = set_union(have, pairs)
                continue
            var last = cp
            if self._peek() == ord("-") and self._peek(1) != ord("]") and self._peek(1) != ord("[") and not (
                self._peek(1) == ord("&") and self._peek(2) == ord("&")
            ):
                var mark = self.at
                self.at += 1
                var other = List[Int]()
                var stop = -1
                self._class_char(tables, stop, other)
                if stop < 0:
                    if self.python:
                        # Python: a class escape cannot end a range either ("bad character range")
                        self._wrong("bad character range")
                    self.at = mark  # a class after the -: the - is a character
                else:
                    last = stop
                    if last < cp:
                        self._wrong("a class range that goes down")
            have = set_union(have, [cp, last])
        self.depth -= 1
        if joined:
            have = set_and(left, have)
        if self.ignore:
            tables.need_characters()
            have = _case_closed(have, tables)
        if negative:
            return set_not(have)
        return have^

    def _closes_later(self) -> Bool:
        """A `]` first in a class is a character when another one follows."""
        for k in range(self.at + 1, len(self.cps)):  # small-loop(the rest of one pattern)
            if self.cps[k] == ord("]"):
                return True
        return False

    def _class_char(mut self, mut tables: StepTables, mut cp: Int, mut pairs: List[Int]) raises:
        """One character of a class in `cp`, or a class escape in `pairs`."""
        var c = self._peek()
        self.at += 1
        if c != ord("\\"):
            cp = c
            return
        if self._escape(tables, cp, pairs, True):
            return
        c = self._peek()
        self.at += 1
        if self.python and c != ord("b") and not (c >= ord("1") and c <= ord("7")):
            # THE PYTHON DIALECT in a class: \b a backspace, \1..\7 octal (below); any other letter refused
            if (c >= ord("a") and c <= ord("z")) or (c >= ord("A") and c <= ord("Z")) or c == ord("8") or c == ord("9"):
                self._wrong("bad escape \\" + String(chr(c)) + " in a class")
            cp = c
            return
        if c >= ord("1") and c <= ord("7"):
            cp = c - 48
            for _ in range(2):  # small-loop(two octal digits)
                if self._peek() >= 48 and self._peek() <= 55:
                    cp = cp * 8 + self._peek() - 48
                    self.at += 1
            if cp > 0xFF and self.python:
                self._wrong("octal escape value outside of range 0-0o377")
            if cp > 0x7F and not self.python:  # Python reads \377 as U+00FF, a code point
                self._refuse("raw byte above 7F in octal")
        elif c == ord("b"):
            cp = 8
        elif c == ord("R") or c == ord("X") or c == ord("N") or c == ord("O"):
            self._refuse("\\" + String(chr(c)) + " in a class")
        else:
            cp = c

    def _posix(mut self) raises -> String:
        """`[:name:]` or `[:^name:]` here: its name, consumed; "" for none."""
        if self._peek(1) != ord(":"):
            return String("")
        var name = String("")
        var k = 2
        if self._peek(k) == ord("^"):
            name = String("^")
            k += 1
        while self._peek(k) >= ord("a") and self._peek(k) <= ord("z"):  # small-loop(one name)
            name += String(chr(self._peek(k)))
            k += 1
        if self._peek(k) != ord(":") or self._peek(k + 1) != ord("]"):
            return String("")
        self.at += k + 2
        return name^

    # ------------------------------------------------ writing the program

    def _emit(mut self, op: Int, x: Int = 0, y: Int = 0, z: Int = 0) raises -> Int:
        if len(self.r.op) >= MAX_PROGRAM:
            raise Error("tokenizer: the pattern's counted repeats expand past " + String(MAX_PROGRAM)
                        + " instructions, which is not supported")
        self.r.op.append(op)
        self.r.x.append(x)
        self.r.y.append(y)
        self.r.z.append(z)
        return len(self.r.op) - 1

    def _branch(mut self) raises -> Int:
        """A SPLIT whose targets are filled in later."""
        return self._recorded(OP_SPLIT)

    def _join(mut self) raises -> Int:
        """A JOIN here: the place two paths of the program meet gets its record (module note, THE BOUND)."""
        return self._recorded(OP_JOIN)

    def _recorded(mut self, op: Int) raises -> Int:
        """An instruction with a record of its own (a SPLIT or a JOIN)."""
        var at = self._emit(op)
        if self.inner > 0:
            self.r.z[at] = self.r.n_inner
            self.r.n_inner += 1
        else:
            self.pending.append(at)
        return at

    def _nullable(self, n: Int) -> Bool:
        """Whether the node can match nothing."""
        ref node = self.nodes[n]
        var k = node.kind
        if k == _N_CHAR or k == _N_SET or k == _N_RUN or k == _N_CLUSTER:
            return False
        if k == _N_CAT:
            for i in range(len(node.kids)):  # small-loop(a node's children)
                if not self._nullable(node.kids[i]):
                    return False
            return True
        if k == _N_ALT:
            for i in range(len(node.kids)):  # small-loop(a node's children)
                if self._nullable(node.kids[i]):
                    return True
            return False
        if k == _N_REPEAT:
            return node.lo == 0 or self._nullable(node.a)
        if k == _N_ATOMIC or k == _N_CAPTURE:
            return self._nullable(node.a)
        return True

    def _length(self, n: Int, tables: StepTables) raises -> Int:
        """How many characters the node matches, -1 when that varies."""
        ref node = self.nodes[n]
        var k = node.kind
        if k == _N_CHAR or k == _N_SET:
            return 1
        if k == _N_CLUSTER:
            return -1
        if k == _N_RUN:
            for i in range(len(node.kids)):  # small-loop(a run's characters)
                if len(_long_folds_at(node.kids, i, 2, tables)) + len(_long_folds_at(node.kids, i, 3, tables)) > 0:
                    return -1
            return len(node.kids)
        if k == _N_CAT or k == _N_ALT:
            var total = 0
            for i in range(len(node.kids)):  # small-loop(a node's children)
                var one = self._length(node.kids[i], tables)
                if one < 0 or (k == _N_ALT and i > 0 and one != total):
                    return -1
                total = one if k == _N_ALT else total + one
            return total
        if k == _N_REPEAT:
            var one = self._length(node.a, tables)
            return one * node.lo if one >= 0 and node.lo == node.hi else -1
        if k == _N_ATOMIC or k == _N_CAPTURE:
            return self._length(node.a, tables)
        return 0

    def _write(mut self, n: Int, tables: StepTables) raises:
        """The node's instructions appended to the program."""
        var node = self.nodes[n].copy()
        var k = node.kind
        if k == _N_EMPTY:
            return
        if k == _N_CHAR:
            _ = self._emit(OP_CHAR, node.a)
        elif k == _N_SET:
            _ = self._emit(OP_SET, node.a)
        elif k == _N_ASSERT:
            _ = self._emit(node.a)
        elif k == _N_RUN:
            self._write_run(node.kids, tables)
        elif k == _N_CAT:
            for i in range(len(node.kids)):  # small-loop(a node's children)
                self._write(node.kids[i], tables)
        elif k == _N_ALT:
            var ends = List[Int]()
            for i in range(len(node.kids)):  # small-loop(a node's children)
                if i + 1 == len(node.kids):
                    self._write(node.kids[i], tables)
                    break
                var split = self._branch()
                self.r.x[split] = len(self.r.op)
                self._write(node.kids[i], tables)
                ends.append(self._emit(OP_JUMP))
                self.r.y[split] = len(self.r.op)
            # the alternatives meet after the last one: a JOIN there
            var meet = self._join() if len(ends) > 0 else len(self.r.op)
            for i in range(len(ends)):  # small-loop(a node's children)
                self.r.x[ends[i]] = meet
        elif k == _N_CLUSTER:
            _ = self._emit(OP_CLUSTER)
        elif k == _N_REPEAT:
            if node.b == _POSSESSIVE:
                var head = self._open(OP_ATOMIC, 0, 0)
                self._write_repeat(node, False, tables)
                self._shut(head)
            else:
                self._write_repeat(node, node.b == _LAZY, tables)
        elif k == _N_ATOMIC:
            var head = self._open(OP_ATOMIC, 0, 0)
            self._write(node.a, tables)
            self._shut(head)
        elif k == _N_LOOK:
            var head = self._open(OP_LOOK, node.b, 0)
            self._write(node.a, tables)
            self._shut(head)
        elif k == _N_CAPTURE:
            # THE PYTHON DIALECT: group b's span recorded on the path (module note)
            _ = self._emit(OP_SAVE, 2 * (node.b - 1))
            self._write(node.a, tables)
            _ = self._emit(OP_SAVE, 2 * (node.b - 1) + 1)
        else:
            self._write_behind(node.a, node.b, tables)

    def _open(mut self, op: Int, y: Int, z: Int) raises -> Int:
        self.inner += 1
        return self._emit(op, 0, y, z)

    def _shut(mut self, head: Int) raises:
        _ = self._emit(OP_ACCEPT)
        self.r.x[head] = len(self.r.op)
        self.inner -= 1

    def _write_behind(mut self, body: Int, negative: Int, tables: StepTables) raises:
        """A lookbehind: each alternative starts its own length back. Negative:
        none may match, one after another; else the first that matches."""
        var kids = List[Int]()
        if self.nodes[body].kind == _N_ALT:
            kids = self.nodes[body].kids.copy()
        else:
            kids.append(body)
        var ends = List[Int]()
        for i in range(len(kids)):  # small-loop(a lookbehind's alternatives)
            var width = self._length(kids[i], tables)
            if width < 0:
                raise Error("tokenizer: the pattern's lookbehind of no fixed length is not supported")
            var split = -1
            if negative == 0 and i + 1 < len(kids):
                split = self._branch()
                self.r.x[split] = len(self.r.op)
            var head = self._open(OP_BEHIND, negative, width)
            self._write(kids[i], tables)
            self._shut(head)
            if split >= 0:
                ends.append(self._emit(OP_JUMP))
                self.r.y[split] = len(self.r.op)
        var meet = self._join() if len(ends) > 0 else len(self.r.op)
        for i in range(len(ends)):  # small-loop(a lookbehind's alternatives)
            self.r.x[ends[i]] = meet

    def _aim(mut self, split: Int, lazy: Bool, body: Int, after: Int):
        """The SPLIT of a repeat: the body first, or what follows when lazy."""
        self.r.x[split] = after if lazy else body
        self.r.y[split] = body if lazy else after

    def _write_repeat(mut self, node: _Node, lazy: Bool, tables: StepTables) raises:
        """`lo` copies, then a loop or `hi - lo` optional copies. A body that
        can match nothing is entered only through its loop's SPLIT, so a pass
        that matched nothing comes back to a recorded branch and ends there."""
        var loops = node.hi < 0
        var plus = loops and node.lo > 0 and not self._nullable(node.a)
        for _ in range(node.lo - 1 if plus else node.lo):  # small-loop(one repeat's copies)
            self._write(node.a, tables)
        if plus:
            # the body's head is reached from before the loop and from the loop's SPLIT: a JOIN
            var body = self._join()
            self._write(node.a, tables)
            var split = self._branch()
            self._aim(split, lazy, body, split + 1)
        elif loops:
            var split = self._branch()
            self._write(node.a, tables)
            _ = self._emit(OP_JUMP, split)
            self._aim(split, lazy, split + 1, len(self.r.op))
        else:
            var splits = List[Int]()
            for _ in range(node.hi - node.lo):  # small-loop(one repeat's copies)
                splits.append(self._branch())
                self._write(node.a, tables)
            # every optional copy may end the repeat here: a JOIN where they meet
            var meet = self._join() if len(splits) > 0 else len(self.r.op)
            for i in range(len(splits)):  # small-loop(one repeat's copies)
                self._aim(splits[i], lazy, splits[i] + 1, meet)

    def _write_run(mut self, run: List[Int], tables: StepTables) raises:
        """Case-insensitive literals: at each folded character, the characters
        that fold to it, or one character whose folding is it and the next
        one or two (the program is linear in the run)."""
        var label = List[Int](length=len(run) + 1, fill=0)
        var jump_at = List[Int]()
        var jump_to = List[Int]()
        # where a long folding lands is reached by its jump and from the character before: a JOIN there
        var lands = List[Bool](length=len(run) + 1, fill=False)
        for i in range(len(run)):  # small-loop(one run's characters)
            for width in range(3, 1, -1):  # small-loop(the long foldings' lengths)
                if len(_long_folds_at(run, i, width, tables)) > 0:
                    lands[i + width] = True
        for i in range(len(run)):  # small-loop(one run's characters)
            label[i] = len(self.r.op)
            if lands[i]:
                _ = self._join()
            for width in range(3, 1, -1):  # small-loop(the long foldings' lengths)
                var whole = _long_folds_at(run, i, width, tables)
                if len(whole) == 0:
                    continue
                var split = self._branch()
                self.r.x[split] = len(self.r.op)
                var s = self.r.add_set(whole)
                _ = self._emit(OP_SET, s)
                jump_at.append(self._emit(OP_JUMP))
                jump_to.append(i + width)
                self.r.y[split] = len(self.r.op)
            var same = _case_closed([run[i], run[i]], tables)
            if len(same) == 2 and same[0] == same[1]:
                _ = self._emit(OP_CHAR, same[0])
            else:
                var s = self.r.add_set(same)
                _ = self._emit(OP_SET, s)
        label[len(run)] = len(self.r.op)
        if lands[len(run)]:
            _ = self._join()
        for i in range(len(jump_at)):  # small-loop(one run's long foldings)
            self.r.x[jump_at[i]] = label[jump_to[i]]


def _long_folds_at(run: List[Int], i: Int, width: Int, tables: StepTables) raises -> List[Int]:
    """The characters whose full folding is `run[i : i + width]`, as pairs."""
    var found = List[Int]()
    if i + width > len(run):
        return found^
    for k in range(len(tables.fold_long)):  # small-loop(the hundred long foldings, at load)
        ref row = tables.fold_long[k]
        if len(row) != width + 1:
            continue
        var same = True
        for j in range(width):  # small-loop(two or three characters)
            if row[j + 1] != run[i + j]:
                same = False
        if same:
            found = set_union(found, [row[0], row[0]])
    return found^


def _case_closed(pairs: List[Int], tables: StepTables) raises -> List[Int]:
    """The pairs with every character that has the same simple case folding as
    one of them."""
    # the foldings that a member of the set has
    var folds = Dict[Int, Bool]()
    var keys = List[Int]()
    for item in tables.fold.items():  # small-loop(the 1,500 case foldings, per class at load)
        if set_has(pairs, item.key) or set_has(pairs, item.value):
            folds[item.value] = True
    for item in tables.fold.items():  # small-loop(the 1,500 case foldings, per class at load)
        if item.value in folds:
            keys.append(item.key)
            keys.append(item.value)
    if len(keys) == 0:
        return pairs.copy()
    sort(keys)
    var more = List[Int](capacity=2 * len(keys))
    for k in range(len(keys)):  # small-loop(the characters added)
        more.append(keys[k])
        more.append(keys[k])
    return set_union(pairs, more)


def _binary_property(plain: String, mut tables: StepTables) raises -> List[Int]:
    """A binary property of the properties table by its plain name ("alphabetic", ..), empty for none."""
    tables.need_properties()
    for k in range(len(tables.property_names)):  # small-loop(a few properties)
        if _plain_name(tables.property_names[k]) == plain:
            return tables.property_ranges[k].copy()
    return List[Int]()


def word_ranges(mut tables: StepTables, outside: Bool) raises -> List[Int]:
    """`\\w` as Oniguruma has it (module note, THE CLASSES): Alphabetic, Mark, Decimal_Number and
    Connector_Punctuation (its CR_Word: make_unicode_property_data.py `add_posix_props`); `outside` a class, also the
    six characters below U+0100 its Latin-1 table counts as word characters and CR_Word does not (² ³ ¹ ¼ ½ ¾:
    unicode.c EncUNICODE_ISO_8859_1_CtypeTable, bit 12, at 0xB2 0xB3 0xB9 0xBC 0xBD 0xBE)."""
    tables.need_characters()
    var alphabetic = _binary_property(String("alphabetic"), tables)
    if len(alphabetic) == 0:
        raise Error("tokenizer: the properties table has no Alphabetic")
    var pairs = set_union(alphabetic, tables.category_ranges(UC_MARK | (1 << UC_ND) | (1 << UC_PC)))
    if outside:
        pairs = set_union(pairs, [0xB2, 0xB3, 0xB9, 0xB9, 0xBC, 0xBE])
    return pairs^


def _plain_name(name: String) -> String:
    """A property name as it is compared: lower case, without space, - and _."""
    var kept = String("")
    var lowered = name.lower()
    for c in lowered.codepoint_slices():  # small-loop(one name)
        var one = String(c)
        if one != " " and one != "-" and one != "_":
            kept += one
    return kept^


def _category_bits(name: String) -> Int:
    """The general categories a plain name means, 0 for none."""
    var names = String(UC_NAMES).lower()
    if name.byte_length() == 2:
        for k in range(30):  # small-loop(the thirty categories)
            if String(names[byte = 2 * k : 2 * k + 2]) == name:
                return 1 << k
    var long_names: List[String] = [
        "uppercaseletter", "lowercaseletter", "titlecaseletter", "modifierletter", "otherletter", "nonspacingmark",
        "spacingmark", "enclosingmark", "decimalnumber", "letternumber", "othernumber", "connectorpunctuation",
        "dashpunctuation", "openpunctuation", "closepunctuation", "initialpunctuation", "finalpunctuation",
        "otherpunctuation", "mathsymbol", "currencysymbol", "modifiersymbol", "othersymbol", "spaceseparator",
        "lineseparator", "paragraphseparator", "control", "format", "surrogate", "privateuse", "unassigned",
    ]
    for k in range(30):  # small-loop(the thirty categories)
        if long_names[k] == name:
            return 1 << k
    if name == "l" or name == "letter":
        return UC_LETTER
    if name == "lc" or name == "casedletter":
        return (1 << UC_LU) | (1 << UC_LL) | (1 << UC_LT)
    if name == "m" or name == "mark" or name == "combiningmark":
        return UC_MARK
    if name == "n" or name == "number":
        return UC_NUMBER
    if name == "p" or name == "punctuation":
        return UC_PUNCTUATION
    if name == "s" or name == "symbol":
        return UC_SYMBOL
    if name == "z" or name == "separator":
        return UC_SEPARATOR
    if name == "c" or name == "other":
        return UC_OTHER
    return 0


def property_set(name: String, mut tables: StepTables, posix: Bool) raises -> List[Int]:
    """The characters of `\\p{name}`, or of `[:name:]` when `posix` (the two differ only for punct: module note,
    THE CLASSES)."""
    tables.need_characters()
    var plain = _plain_name(name)
    if plain == "any":
        return [0, _TOP]
    if plain == "ascii":
        return [0, 127]
    if plain == "assigned":
        return set_not(tables.category_ranges(1 << UC_CN))
    if plain == "space" or plain == "whitespace":
        return space_ranges()
    if plain == "digit":
        return tables.category_ranges(1 << UC_ND)
    if plain == "cntrl":
        return tables.category_ranges(1 << UC_CC)
    if plain == "xdigit":
        return [48, 57, 65, 70, 97, 102]
    if plain == "word":
        return word_ranges(tables, False)
    if plain == "blank":
        return set_union(tables.category_ranges(1 << UC_ZS), [9, 9])
    if plain == "punct":
        # [[:punct:]] is Oniguruma's CR_PosixPunct (P and S, every symbol); \p{Punct} its CR_P (P alone)
        return tables.category_ranges(UC_PUNCTUATION | (UC_SYMBOL if posix else 0))
    if plain == "graph" or plain == "print":
        var none = set_union(space_ranges(), tables.category_ranges((1 << UC_CC) | (1 << UC_CS) | (1 << UC_CN)))
        var graph = set_not(none)
        if plain == "graph":
            return graph^
        return set_union(graph, tables.category_ranges(1 << UC_ZS))
    var bits = _category_bits(plain)
    if bits != 0:
        return tables.category_ranges(bits)
    tables.need_properties()
    var wanted = plain.copy()
    if plain == "alpha" or plain == "alnum":
        wanted = String("alphabetic")
    elif plain == "lower":
        wanted = String("lowercase")
    elif plain == "upper":
        wanted = String("uppercase")
    for k in range(len(tables.property_names)):  # small-loop(a few properties)
        if _plain_name(tables.property_names[k]) == wanted:
            if plain == "alnum":
                return set_union(tables.property_ranges[k], tables.category_ranges(1 << UC_ND))
            return tables.property_ranges[k].copy()
    for k in range(len(tables.alias_names)):  # small-loop(the scripts' short names)
        if _plain_name(tables.alias_names[k]) == plain:
            wanted = _plain_name(tables.alias_of[k])
    for k in range(len(tables.script_names)):  # small-loop(the scripts)
        if _plain_name(tables.script_names[k]) == wanted:
            var pairs = List[Int]()
            for i in range(len(tables.script_of)):  # small-loop(the script runs)
                if tables.script_of[i] == k:
                    pairs.append(tables.script_first[i])
                    pairs.append(tables.script_last[i])
            return pairs^
    raise Error("tokenizer: the pattern's property \\p{" + name + "} is not supported")


def regex_compile(pattern: String, mut tables: StepTables) raises -> Regex:
    """The pattern's program (module note); once per load."""
    var c = _Compiler(pattern)
    return _compiled(c, tables)


def regex_compile_python(pattern: String, mut tables: StepTables) raises -> Regex:
    """The pattern's program read as Python's `re` reads it, over THE PYTHON DIALECT's subset (module note; anything
    outside it refused by name); once per fit or construction of a vectorizer."""
    var c = _Compiler(pattern)
    c.python = True
    return _compiled(c, tables)


def python_word_ranges(mut tables: StepTables) raises -> List[Int]:
    """THE PYTHON DIALECT's `\\w` (CPython's `_PyUnicode_IsAlpha` / `IsDecimal` / `IsDigit` / `IsNumeric` behind
    str.isalnum, and `_`): General_Category L* and N*, and U+005F."""
    tables.need_characters()
    return set_union(tables.category_ranges(UC_LETTER | UC_NUMBER), [0x5F, 0x5F])


def python_space_ranges() raises -> List[Int]:
    """THE PYTHON DIALECT's `\\s` (str.isspace: bidirectional class WS, B or S, or Zs): White_Space and the four
    separators U+001C..U+001F, which have bidirectional class B / S and no White_Space."""
    return set_union(space_ranges(), [0x1C, 0x1F])


def _compiled(mut c: _Compiler, mut tables: StepTables) raises -> Regex:
    """The program of the pattern `c` holds (its dialect set): read, written, checked (module note)."""
    var root = c._alternatives(tables)
    if c._more():
        c._wrong("a ) without its (")
    c._write(root, tables)
    _ = c._emit(OP_ACCEPT)
    for i in range(len(c.pending)):  # small-loop(the program's branches)
        c.r.z[c.pending[i]] = c.r.n_inner + i
    c.r.n_branches = c.r.n_inner + len(c.pending)
    _check_joins(c.r)
    return c.r.copy()


def _check_joins(r: Regex) raises:
    """THE BOUND's premise, checked once per load: every instruction with two ways in (fallthrough, jump, branch)
    is a SPLIT or a JOIN, so a straight path between two records runs each instruction once per position."""
    var n = len(r.op)
    var ways = List[Int](length=n + 1, fill=0)
    ways[0] = 1
    for pc in range(n):  # small-loop(the program, at load)
        var op = r.op[pc]
        if op == OP_SPLIT:
            ways[r.x[pc]] += 1
            ways[r.y[pc]] += 1
        elif op == OP_JUMP:
            ways[r.x[pc]] += 1
        elif op == OP_ATOMIC or op == OP_LOOK or op == OP_BEHIND:
            ways[pc + 1] += 1
            ways[r.x[pc]] += 1
        elif op != OP_ACCEPT:
            ways[pc + 1] += 1
    for pc in range(n):  # small-loop(the program, at load)
        var op = r.op[pc]
        if ways[pc] > 1 and op != OP_SPLIT and op != OP_JOIN and op != OP_ACCEPT:
            raise Error("tokenizer: the regex compiler left instruction " + String(pc)
                        + " with two ways in and no record (a defect of the compiler)")


# ---------------------------------------------------------------- matching


struct RegexScratch(Movable):
    """One text's record of the branches taken (module note, THE BOUND)."""

    var taken: List[UInt64]
    """A bit per (branch, position)."""
    var ended: List[Int32]
    """Per (inner branch, position) that succeeded: where it ended + 1."""
    var trail: List[Int]
    """The (branch, position) records whose outcome is still open, oldest
    first."""
    var next_pc: List[Int]
    """The alternatives not yet tried: where, and the trail's length then."""
    var next_pos: List[Int]
    var next_trail: List[Int]
    var cluster_end: List[Int]
    """With `\\X`: per position q, the first cluster boundary at or after q (one pass over the text, Oniguruma's
    breaks)."""
    var saves: List[Int]
    """THE PYTHON DIALECT: the capture slots of the path being tried (-1 unset); the matched path's when it ends."""
    var undo: List[Int]
    """(slot, value it held) pairs, in the order the path set them: backtracking unwinds them."""
    var next_undo: List[Int]
    """Per alternative set aside: the undo log's length then."""
    var forbid: Int
    """THE PYTHON DIALECT: the start where an empty match is refused (re.findall after an empty match), -1 none."""

    def __init__(out self):
        self.taken = List[UInt64]()
        self.ended = List[Int32]()
        self.trail = List[Int]()
        self.next_pc = List[Int]()
        self.next_pos = List[Int]()
        self.next_trail = List[Int]()
        self.cluster_end = List[Int]()
        self.saves = List[Int]()
        self.undo = List[Int]()
        self.next_undo = List[Int]()
        self.forbid = -1

    def start(mut self, r: Regex, text: Span[UInt8, _]):
        """A new text."""
        var n = len(text)
        self.taken.clear()
        self.taken.resize((r.n_branches * (n + 1) + 63) // 64, UInt64(0))
        self.ended.clear()
        self.ended.resize(r.n_inner * (n + 1), Int32(0))
        self.cluster_end.clear()
        if r.clusters:
            self.cluster_end.resize(n + 1, n)
            var bound = List[Bool](length=n + 1, fill=False)
            bound[n] = True
            var p = 0
            while p < n:  # small-loop(the clusters of one text: one pass)
                bound[p] = True
                p = grapheme_end(r.clusters.value(), text, p, False)
            var q = n
            while q >= 0:  # small-loop(the positions of one text, backwards)
                self.cluster_end[q] = q if bound[q] else self.cluster_end[q + 1]
                q -= 1

    def forget_at(mut self, r: Regex, n: Int, pos: Int):
        """Every record at `pos` taken back (a search starting there may read `\\G` there)."""
        for b in range(r.n_branches):  # small-loop(the program's records)
            var at = b * (n + 1) + pos
            self.taken[at >> 6] &= ~(UInt64(1) << UInt64(at & 63))
            if b < r.n_inner:
                self.ended[at] = Int32(0)


def _run[saves: Bool = False](r: Regex, text: Span[UInt8, _], mut w: RegexScratch, start_pc: Int, start: Int,
         inner: Bool, origin: Int) -> Int:
    """The end of the match of the program at `start_pc` (to its ACCEPT) from
    `start`, or -1; `origin` is where the search began (`\\G`). With `saves`
    (THE PYTHON DIALECT) the captures of the path are kept in `w.saves` (an
    undo log unwound on backtracking) and an empty match is refused when
    `start` is `w.forbid` (re.findall's walk after an empty match); without it
    the function compiles to what it was before the dialect (the same
    arguments: the dialect's state is in the scratch, read only under
    `comptime if saves`)."""
    var n = len(text)
    var floor = len(w.next_pc)
    var trail_floor = len(w.trail)
    var pc = start_pc
    var pos = start
    while True:  # small-loop(one match: bounded by the record)
        var op = r.op[pc]
        var on = False
        if op == OP_CHAR or op == OP_SET:
            if pos < n:
                var s = char_at(text, pos)
                if (s[0] == r.x[pc]) if op == OP_CHAR else r.in_set(r.x[pc], s[0]):
                    pos += s[1]
                    pc += 1
                    on = True
        elif op == OP_SPLIT:
            var at = r.z[pc] * (n + 1) + pos
            var bit = UInt64(1) << UInt64(at & 63)
            if w.taken[at >> 6] & bit == 0:
                w.taken[at >> 6] |= bit
                w.trail.append(at)
                w.next_pc.append(r.y[pc])
                w.next_pos.append(pos)
                w.next_trail.append(len(w.trail))
                comptime if saves:
                    w.next_undo.append(len(w.undo))
                pc = r.x[pc]
                on = True
            elif inner and w.ended[at] > 0:
                return _succeed[saves](w, Int(w.ended[at]) - 1, floor, trail_floor, inner)
        elif op == OP_JOIN:
            # a place two paths meet: reached here before, its outcome is known (or still open: then this is a
            # cycle that matched nothing, and it fails)
            var at = r.z[pc] * (n + 1) + pos
            var bit = UInt64(1) << UInt64(at & 63)
            if w.taken[at >> 6] & bit == 0:
                w.taken[at >> 6] |= bit
                w.trail.append(at)
                pc += 1
                on = True
            elif inner and w.ended[at] > 0:
                return _succeed[saves](w, Int(w.ended[at]) - 1, floor, trail_floor, inner)
        elif op == OP_JUMP:
            pc = r.x[pc]
            on = True
        elif op == OP_CLUSTER:
            if pos < n:
                pos = w.cluster_end[pos + char_at(text, pos)[1]]
                pc += 1
                on = True
        elif op == OP_ACCEPT:
            comptime if saves:
                # re.findall after an empty match: an empty match at the same place is refused, the path backtracks
                if inner or pos != start or start != w.forbid:
                    return _succeed[saves](w, pos, floor, trail_floor, inner)
            else:
                return _succeed(w, pos, floor, trail_floor, inner)
        elif op == OP_ATOMIC:
            var end = _run[saves](r, text, w, pc + 1, pos, True, origin)
            if end >= 0:
                pos = end
                pc = r.x[pc]
                on = True
        elif op == OP_LOOK:
            if (_run[saves](r, text, w, pc + 1, pos, True, origin) >= 0) == (r.y[pc] == 0):
                pc = r.x[pc]
                on = True
        elif op == OP_BEHIND:
            var back = pos
            var left = r.z[pc]
            while left > 0 and back > 0:  # small-loop(a lookbehind's fixed length)
                back -= char_before(text, back)[1]
                left -= 1
            var found = left == 0 and _run[saves](r, text, w, pc + 1, back, True, origin) == pos
            if found == (r.y[pc] == 0):
                pc = r.x[pc]
                on = True
        else:
            comptime if saves:
                if op == OP_SAVE:
                    # a capture's edge on this path; the old value logged so backtracking puts it back
                    if not inner:
                        var slot = r.x[pc]
                        w.undo.append(slot)
                        w.undo.append(w.saves[slot])
                        w.saves[slot] = pos
                    pc += 1
                    on = True
                elif _holds(r, text, op, pos, origin):
                    pc += 1
                    on = True
            else:
                if _holds(r, text, op, pos, origin):
                    pc += 1
                    on = True
        if on:
            continue
        # this path failed: every record made since the alternative was set aside has failed for good
        var last = len(w.next_pc) - 1
        if last < floor:
            w.trail.resize(trail_floor, 0)
            return -1
        pc = w.next_pc.pop()
        pos = w.next_pos.pop()
        var kept = w.next_trail.pop()
        w.trail.resize(kept, 0)
        comptime if saves:
            var logged = w.next_undo.pop()
            while len(w.undo) > logged:  # small-loop(the captures set since this alternative was set aside)
                var old = w.undo.pop()
                var slot = w.undo.pop()
                w.saves[slot] = old


def _succeed[saves: Bool = False](mut w: RegexScratch, end: Int, floor: Int, trail_floor: Int, inner: Bool) -> Int:
    """The records still open are the path that matched. Inside a group they
    keep where it ended; in the whole pattern they are taken back, because the
    next search may start on one of them."""
    for k in range(trail_floor, len(w.trail)):  # small-loop(one match's path)
        var at = w.trail[k]
        if inner:
            w.ended[at] = Int32(end + 1)
        else:
            w.taken[at >> 6] &= ~(UInt64(1) << UInt64(at & 63))
    w.trail.resize(trail_floor, 0)
    w.next_pc.resize(floor, 0)
    w.next_pos.resize(floor, 0)
    w.next_trail.resize(floor, 0)
    comptime if saves:
        w.next_undo.resize(floor, 0)
    return end


def _holds(r: Regex, text: Span[UInt8, _], op: Int, pos: Int, origin: Int) -> Bool:
    """A zero-width test."""
    var n = len(text)
    if op == OP_SEARCH_START:
        return pos == origin
    if op == OP_LINE_START:
        return pos == 0 or (text[pos - 1] == 10 and pos < n)
    if op == OP_LINE_END:
        return pos == n or text[pos] == 10
    if op == OP_TEXT_START:
        return pos == 0
    if op == OP_TEXT_END:
        return pos == n
    if op == OP_TEXT_END_LINE:
        return pos == n or (pos == n - 1 and text[pos] == 10)
    var before = pos > 0 and r.in_set(r.word_set, char_before(text, pos)[0])
    var after = pos < n and r.in_set(r.word_set, char_at(text, pos)[0])
    return (before != after) == (op == OP_WORD_EDGE)


def regex_find_all(r: Regex, text: Span[UInt8, _], mut w: RegexScratch, mut found: List[Int]):
    """Every match, left to right, as [start, end] pairs appended to `found`.
    An empty match right after the previous match is passed over, as the
    library's iterator does."""
    var n = len(text)
    w.start(r, text)
    var at = 0
    var last_end = -1
    while at <= n:  # small-loop(the matches of one text)
        if r.uses_start:
            w.forget_at(r, n, at)  # module note, THE BOUND: `\\G` holds at `at` from now on
        var start = at
        var end = -1
        while start <= n:  # small-loop(the starting points: each branch of each is explored once)
            end = _run(r, text, w, 0, start, False, at)
            if end >= 0 or start == n:
                break
            start += char_at(text, start)[1]
        if end < 0:
            return
        if end == start and last_end == end:
            at += char_at(text, at)[1] if at < n else 1
            continue
        found.append(start)
        found.append(end)
        at = end
        last_end = end


def regex_find_all_python(r: Regex, text: Span[UInt8, _], mut w: RegexScratch, mut found: List[Int]):
    """THE PYTHON DIALECT's `re.findall` (CPython 3.7+ `pattern_findall`): every match left to right as [start, end]
    pairs appended to `found`; with exactly one capturing group the pair is that group's span (an unset group the
    empty span at the match's start), else the whole match. After a non-empty match the next may be empty at its end;
    after an empty match the next search starts at the same place and refuses an empty match there (sre's
    must_advance). `r` holds no `\\G` and no lookbehind (the dialect refuses them), so positions only grow and every
    record pruned is a failure under the rule its search had."""
    var n = len(text)
    w.start(r, text)
    var slots = 2 * r.n_groups
    w.saves.resize(slots, -1)
    var at = 0
    var must_advance = False
    while at <= n:  # small-loop(the matches of one text)
        var start = at
        var end = -1
        w.forbid = at if must_advance else -1
        while start <= n:  # small-loop(the starting points: each branch of each is explored once)
            for k in range(slots):  # small-loop(the capture slots: two per group)
                w.saves[k] = -1
            w.undo.clear()
            w.next_undo.clear()
            end = _run[True](r, text, w, 0, start, False, at)
            if end >= 0 or start == n:
                break
            start += char_at(text, start)[1]
        if end < 0:
            return
        if r.n_groups == 1:
            if w.saves[0] >= 0 and w.saves[1] >= w.saves[0]:
                found.append(w.saves[0])
                found.append(w.saves[1])
            else:
                found.append(start)
                found.append(start)
        else:
            found.append(start)
            found.append(end)
        must_advance = end == start
        at = end


def text_find_all(pattern: Span[UInt8, _], text: Span[UInt8, _], mut found: List[Int]):
    """Every occurrence of the non-empty `pattern`, left to right, none
    overlapping, as [start, end] pairs appended to `found`."""
    var m = len(pattern)
    var p = 0
    while p + m <= len(text):  # small-loop(the bytes of one text: one pass)
        var same = True
        for k in range(m):  # small-loop(the bytes of one pattern)
            if text[p + k] != pattern[k]:
                same = False
                break
        if same:
            found.append(p)
            found.append(p + m)
            p += m
        else:
            p += 1
