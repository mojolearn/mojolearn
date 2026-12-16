# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ORACLE FIXTURE READER AND COMPARER (lane oracle-framework, 2026-12-04): the one Mojo side of the format that
tools/oracle/oracle_fixture.py writes (version 1; its docstring is the grammar). The two change together.

A family's oracle check (checks/native_tests/oracle_<family>.mojo) reads its files with `oracle_index` and
`oracle_read`, turns each case's named operation, words and slots into the call of the public endpoint's native
entry (the RUN its door hands the admitted words to), runs it, and hands every output slot to `oracle_check_out`
(or the raised error to `oracle_refused`). Nothing here knows a family: the names of operations and words are
resolved by the family's check, through its own constants.

Values are exact: an input word is the float32 the door would hand over (its uint32 pattern), an expectation is a
float64 (its int64 pattern), a tolerance is a float64 pair; no decimal float is parsed. A cell passes when
|got - want| <= atol + rtol |want|; NaN passes only against NaN and an infinity only against itself. `quat` compares
each width-4 item up to its sign; `angle_rad` / `angle_deg` compare modulo 2 pi / 360.

No `main()` here: a shared module that is not a test file (testsuite_cases.mojo's form).
"""
from std.math import floor
from std.memory import bitcast

comptime ORACLE_ROOT = "src/checks/oracle_fixtures"
comptime ORACLE_VERSION = 1

comptime ORACLE_PLAIN = 0
comptime ORACLE_QUAT = 1
comptime ORACLE_ANGLE_RAD = 2
comptime ORACLE_ANGLE_DEG = 3

# How many failing cells one message lists (the count is always exact).
comptime _LISTED = 6
comptime _TWO_PI = 6.283185307179586
comptime _F64_MAX = 1.7976931348623157e308


@fieldwise_init
struct OracleIn(Copyable, Movable):
    """An input slot: `count` float32 words (`words`), or for an `in64` record `count` float64 values (`wide`, and
    `words` empty); item i at i * stride (0: one value for every item)."""
    var count: Int
    var stride: Int
    var words: List[Float32]
    var wide: List[Float64]


@fieldwise_init
struct OracleOut(Copyable, Movable):
    """An output slot: `count` values, item i at i * stride; `compared` False for an `outslot` (a refusal case's
    slot); `mode` ORACLE_*; the expected float64 values."""
    var count: Int
    var stride: Int
    var compared: Bool
    var mode: Int
    var rtol: Float64
    var atol: Float64
    var want: List[Float64]


struct OracleCase(Copyable, Movable):
    """One case: the native call's named operation, words, floats and slots, and what it must give."""
    var name: String
    var items: Int
    var op: String
    var word_names: List[String]
    var word_values: List[Int]
    var float_names: List[String]
    var float_values: List[Float64]
    var ins: List[OracleIn]
    var outs: List[OracleOut]
    var why: String
    var refuse: String

    def __init__(out self, var name: String):
        self.name = name^
        self.items = 0
        self.op = String("")
        self.word_names = List[String]()
        self.word_values = List[Int]()
        self.float_names = List[String]()
        self.float_values = List[Float64]()
        self.ins = List[OracleIn]()
        self.outs = List[OracleOut]()
        self.why = String("")
        self.refuse = String("")

    def has_word(self, name: String) -> Bool:
        for k in range(len(self.word_names)):  # small-loop(a case's named words)
            if self.word_names[k] == name:
                return True
        return False

    def word(self, name: String, fallback: Int) -> Int:
        """The named integer word, or `fallback` when the case does not give it."""
        for k in range(len(self.word_names)):  # small-loop(a case's named words)
            if self.word_names[k] == name:
                return self.word_values[k]
        return fallback

    def real(self, name: String, fallback: Float64) -> Float64:
        """The named float word, or `fallback` when the case does not give it."""
        for k in range(len(self.float_names)):  # small-loop(a case's named floats)
            if self.float_names[k] == name:
                return self.float_values[k]
        return fallback

    def label(self) -> String:
        return "case " + self.name


struct OracleFile(Movable):
    """One endpoint's fixture: its provenance lines and its cases."""
    var path: String
    var family: String
    var endpoint: String
    var reference: String
    var call: String
    var cases: List[OracleCase]

    def __init__(out self, var path: String):
        self.path = path^
        self.family = String("")
        self.endpoint = String("")
        self.reference = String("")
        self.call = String("")
        self.cases = List[OracleCase]()


def _tokens(line: String) -> List[String]:
    var out = List[String]()
    for t in line.split(" "):
        var s = String(t)
        if s.byte_length() > 0:
            out.append(s^)
    return out^


def _rest(tokens: List[String], start: Int) -> String:
    """The free text of a record: its tokens from `start`, joined by single spaces."""
    var s = String("")
    for k in range(start, len(tokens)):  # small-loop(one line's tokens)
        if k > start:
            s += " "
        s += tokens[k]
    return s^


def _int(tok: String, where: String) raises -> Int:
    try:
        return Int(tok)
    except e:
        raise Error(where + ": not an integer: " + tok + " (" + String(e) + ")")


def _f64(tok: String, where: String) raises -> Float64:
    """A float64 from its int64 bit pattern."""
    return bitcast[DType.float64](Int64(_int(tok, where)))


def _f32(tok: String, where: String) raises -> Float32:
    """A float32 from its uint32 bit pattern."""
    return bitcast[DType.float32](UInt32(_int(tok, where)))


def _mode(tok: String, where: String) raises -> Int:
    if tok == "plain":
        return ORACLE_PLAIN
    if tok == "quat":
        return ORACLE_QUAT
    if tok == "angle_rad":
        return ORACLE_ANGLE_RAD
    if tok == "angle_deg":
        return ORACLE_ANGLE_DEG
    raise Error(where + ": unknown comparison mode " + tok)


def _need(tokens: List[String], n: Int, where: String) raises:
    if len(tokens) < n:
        raise Error(where + ": the record needs " + String(n) + " tokens, has " + String(len(tokens)))


def oracle_read(path: String, family: String) raises -> OracleFile:
    """Parse one fixture file (paths relative to the repository root). Refuses another format version, another
    family, an unknown record, a slot whose word count disagrees with its header, and a case with outputs and no
    `why` or with neither outputs nor a refusal."""
    var f = open(path, "r")
    var text = f.read()
    f.close()
    var fx = OracleFile(path.copy())
    var version = -1
    var in_case = False
    var cur = OracleCase(String(""))
    var line_no = 0
    for raw in text.splitlines():
        line_no += 1
        var line = String(String(raw).strip())
        if line.byte_length() == 0 or line.startswith("#"):
            continue
        var where = path + ":" + String(line_no)
        var t = _tokens(line)
        var kind = t[0].copy()
        if kind == "oracle":
            _need(t, 2, where)
            version = _int(t[1], where)
            if version != ORACLE_VERSION:
                raise Error(where + ": oracle format " + String(version) + ", this reader reads "
                            + String(ORACLE_VERSION))
        elif version != ORACLE_VERSION:
            raise Error(where + ": the file must start with `oracle " + String(ORACLE_VERSION) + "`")
        elif kind == "family":
            _need(t, 2, where)
            fx.family = t[1].copy()
            if fx.family != family:
                raise Error(where + ": family " + fx.family + ", expected " + family)
        elif kind == "endpoint":
            _need(t, 2, where)
            fx.endpoint = t[1].copy()
        elif kind == "reference":
            fx.reference = _rest(t, 1)
        elif kind == "call":
            fx.call = _rest(t, 1)
        elif kind == "regenerate":
            pass
        elif kind == "case":
            _need(t, 2, where)
            if in_case:
                raise Error(where + ": case " + t[1] + " opened inside case " + cur.name)
            cur = OracleCase(t[1].copy())
            in_case = True
        elif not in_case:
            raise Error(where + ": record `" + kind + "` outside a case")
        elif kind == "items":
            _need(t, 2, where)
            cur.items = _int(t[1], where)
        elif kind == "op":
            _need(t, 2, where)
            cur.op = t[1].copy()
        elif kind == "word":
            _need(t, 3, where)
            cur.word_names.append(t[1].copy())
            cur.word_values.append(_int(t[2], where))
        elif kind == "float":
            _need(t, 3, where)
            cur.float_names.append(t[1].copy())
            cur.float_values.append(_f64(t[2], where))
        elif kind == "in":
            _need(t, 3, where)
            var count = _int(t[1], where)
            if len(t) != 3 + count:
                raise Error(where + ": an input of " + String(count) + " words lists " + String(len(t) - 3))
            var words = List[Float32](length=count, fill=Float32(0))
            for k in range(count):  # driver-loop: over one slot's stored words (parsing, not data computation)
                words[k] = _f32(t[3 + k], where)
            cur.ins.append(OracleIn(count, _int(t[2], where), words^, List[Float64]()))
        elif kind == "in64":
            _need(t, 3, where)
            var count = _int(t[1], where)
            if len(t) != 3 + count:
                raise Error(where + ": an input of " + String(count) + " values lists " + String(len(t) - 3))
            var wide = List[Float64](length=count, fill=0.0)
            for k in range(count):  # driver-loop: over one slot's stored values (parsing, not data computation)
                wide[k] = _f64(t[3 + k], where)
            cur.ins.append(OracleIn(count, _int(t[2], where), List[Float32](), wide^))
        elif kind == "out":
            _need(t, 6, where)
            var count = _int(t[1], where)
            if len(t) != 6 + count:
                raise Error(where + ": an output of " + String(count) + " values lists " + String(len(t) - 6))
            var want = List[Float64](length=count, fill=0.0)
            for k in range(count):  # driver-loop: over one slot's stored values (parsing, not data computation)
                want[k] = _f64(t[6 + k], where)
            cur.outs.append(OracleOut(count, _int(t[2], where), True, _mode(t[3], where), _f64(t[4], where),
                                      _f64(t[5], where), want^))
        elif kind == "outslot":
            _need(t, 3, where)
            cur.outs.append(OracleOut(_int(t[1], where), _int(t[2], where), False, ORACLE_PLAIN, 0.0, 0.0,
                                      List[Float64]()))
        elif kind == "why":
            cur.why = _rest(t, 1)
        elif kind == "refuse":
            cur.refuse = _rest(t, 1)
        elif kind == "end":
            var compared = 0
            for o in range(len(cur.outs)):  # small-loop(a case's output slots)
                if cur.outs[o].compared:
                    compared += 1
            var refuses = cur.refuse.byte_length() > 0
            if (compared > 0) == refuses:
                raise Error(where + ": case " + cur.name + " needs compared outputs or a refusal, not both or neither")
            if compared > 0 and cur.why.byte_length() == 0:
                raise Error(where + ": case " + cur.name + " has outputs and no `why`")
            fx.cases.append(cur.copy())
            in_case = False
        else:
            raise Error(where + ": unknown record `" + kind + "`")
    if in_case:
        raise Error(path + ": case " + cur.name + " is not closed")
    if fx.endpoint.byte_length() == 0 or len(fx.cases) == 0:
        raise Error(path + ": no endpoint or no case")
    return fx^


def oracle_index(family: String) raises -> List[String]:
    """The family's fixture paths, in the order of checks/oracle_fixtures/<family>/INDEX (one file name a line)."""
    var dir = String(ORACLE_ROOT) + "/" + family
    var f = open(dir + "/INDEX", "r")
    var text = f.read()
    f.close()
    var paths = List[String]()
    for raw in text.splitlines():
        var name = String(String(raw).strip())
        if name.byte_length() > 0:
            paths.append(dir + "/" + name)
    if len(paths) == 0:
        raise Error(dir + "/INDEX lists no fixture")
    return paths^


def widen(values: List[Float32]) -> List[Float64]:
    """float32 results as float64 cells for the comparison (exact)."""
    var out = List[Float64](length=len(values), fill=0.0)
    for i in range(len(values)):  # driver-loop: over one output slot's cells (a widening copy)
        out[i] = Float64(values[i])
    return out^


@always_inline
def _is_inf(v: Float64) -> Bool:
    return v > _F64_MAX or v < -_F64_MAX


def _cell_ok(g: Float64, w: Float64, mode: Int, rtol: Float64, atol: Float64) -> Bool:
    if w != w:
        return g != g
    if g != g:
        return False
    if _is_inf(w) or _is_inf(g):
        return g == w
    var d = g - w
    if mode == ORACLE_ANGLE_RAD or mode == ORACLE_ANGLE_DEG:
        var period: Float64 = 360.0
        if mode == ORACLE_ANGLE_RAD:
            period = _TWO_PI
        d = d - period * floor(d / period + 0.5)
    return abs(d) <= atol + rtol * abs(w)


def oracle_check_out(c: OracleCase, slot: Int, got: List[Float64]) raises:
    """Output slot `slot` of case `c` against its expectation; raises with the count of failing cells and the first
    few (index, got, want), the tolerance and the case's reason."""
    var o = c.outs[slot].copy()
    if not o.compared:
        return
    if len(got) < o.count:
        raise Error(c.label() + " out " + String(slot) + ": " + String(len(got)) + " cells, expected "
                    + String(o.count))
    var bad = 0
    var text = String("")
    if o.mode == ORACLE_QUAT:
        # each width-4 item equal to the expectation or to its negation (q and -q are one rotation)
        var n = o.count // 4
        for it in range(n):  # driver-loop: over one slot's quaternion items (a comparison pass)
            var plus = True
            var minus = True
            for k in range(4):  # small-loop(four components)
                var i = it * 4 + k
                if not _cell_ok(got[i], o.want[i], ORACLE_PLAIN, o.rtol, o.atol):
                    plus = False
                if not _cell_ok(-got[i], o.want[i], ORACLE_PLAIN, o.rtol, o.atol):
                    minus = False
            if not plus and not minus:
                bad += 1
                if bad <= _LISTED:
                    text += "\n        item " + String(it) + ": got (" + String(got[it * 4]) + ", "
                    text += String(got[it * 4 + 1]) + ", " + String(got[it * 4 + 2]) + ", " + String(got[it * 4 + 3])
                    text += "), want +-(" + String(o.want[it * 4]) + ", " + String(o.want[it * 4 + 1]) + ", "
                    text += String(o.want[it * 4 + 2]) + ", " + String(o.want[it * 4 + 3]) + ")"
    else:
        for i in range(o.count):  # driver-loop: over one slot's cells (a comparison pass)
            if not _cell_ok(got[i], o.want[i], o.mode, o.rtol, o.atol):
                bad += 1
                if bad <= _LISTED:
                    text += "\n        cell " + String(i) + ": got " + String(got[i]) + ", want " + String(o.want[i])
    if bad > 0:
        raise Error(c.label() + " out " + String(slot) + ": " + String(bad) + " outside rtol " + String(o.rtol)
                    + " atol " + String(o.atol) + " (" + c.why + ")" + text)


def oracle_refused(c: OracleCase, message: String) raises:
    """The native entry raised `message`: the case must expect a refusal containing its `refuse` text."""
    if c.refuse.byte_length() == 0:
        raise Error(c.label() + ": raised where an answer was expected: " + message)
    if message.find(c.refuse) < 0:
        raise Error(c.label() + ": refused with `" + message + "`, expected a refusal containing `" + c.refuse + "`")


def oracle_answered(c: OracleCase) raises:
    """The native entry returned: the case must not expect a refusal."""
    if c.refuse.byte_length() > 0:
        raise Error(c.label() + ": answered where a refusal containing `" + c.refuse + "` was expected")
