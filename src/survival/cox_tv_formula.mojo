# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE `formula` OF CoxTimeVaryingFitter.fit (lane w988, 2026-12-28): a Wilkinson formula over the table's columns,
which a table given by position names x0, x1, ... It becomes a list of covariates, each a product of factors of
columns, evaluated by the table's own parallel pass (survival/cox_tv.mojo `cox_tv_table`) and again on a prediction's
rows.

THE GRAMMAR, by falling precedence: `( )`; `**` (a whole power of a sum: every product up to that degree); `:` (the
product of two terms); `*` (a * b is a + b + a:b) and `/` (a / b is a + a:b); `+` and `-`. A factor is a column (x3),
C(x3) (its distinct values as indicators), log(x3), exp(x3), sqrt(x3) (also np.log, np.exp, np.sqrt) or I( ) around a
product of whole powers of columns, I(x0 ** 2 * x1). `.` is every column without a role. 0, 1 and -1 (the intercept)
are read and change nothing: a Cox model has none, its baseline hazard takes that place. A Python function other than
these cannot be run by the core and is refused in words.

THE TERMS stand by degree, then as written, as formulaic and patsy order them (their public documentation).

THE CODING OF C( ): each indicator column drops the lowest value where the term without the factor is already in the
model (the intercept, that is the baseline hazard, included), else keeps every value: patsy's published rule ("Coding
categorical data" in its documentation). A term is written as the sum over the subsets of its categorical factors, each
in its reduced coding; subsets an earlier term already spans are dropped; a subset and the same subset with one more
reduced factor join into that factor's full coding.

THE COVARIATES as rows of four float64 words (covariate index, kind, column, value), the factors of a covariate
together and the covariates ascending: TV_FACTOR_* below. The product runs over the factors in that order.

Serial by nature: the text and its terms (a handful of words, once per fit). The columns are evaluated on the column
that runs: over row tasks on the host (`tv_formula_columns`), one launch a factor on the device from the table's own
float32 words (survival/survival_device.mojo `_formula_columns_on`), through the one body below.
"""
from survival.common import F64P, tasks_for
from survival.w64 import WP64, W_ZERO, W_ONE, W_INF, wmul, wlog, wexp, wsqrt, weq, wp, f2w
from core.soft_f64 import sf64_from_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk
from core.native_string import unsafe_string_from_utf8_cstr

#: the float32 table, on either column
comptime TvTableP = MutPointer[Float32, MutAnyOrigin]

comptime TV_FACTOR_COLUMN = 0  # the column
comptime TV_FACTOR_POWER = 1  # the column to the whole power `value`
comptime TV_FACTOR_LEVEL = 2  # 1 where the column is `value`, else 0
comptime TV_FACTOR_LOG = 3
comptime TV_FACTOR_EXP = 4
comptime TV_FACTOR_SQRT = 5
comptime TV_FACTOR_WORDS = 4

# a factor of the parsed formula that is not yet a covariate's: C( ), whose values the table gives
comptime _CATEGORY = 6

comptime _WHO = "ValueError: CoxTimeVaryingFitter: formula "
comptime _TAKES = " (it names the table's columns x0, x1, ... and takes + - * / : ** ( ) . C() I() log() exp() sqrt(); no other function is available)"

# the operators, and their precedence
comptime _OPEN = 0
comptime _PLUS = 1
comptime _MINUS = 2
comptime _STAR = 3
comptime _SLASH = 4
comptime _COLON = 5
comptime _POWER = 6


def _precedence(op: Int) -> Int:
    if op == _OPEN:
        return 0
    if op == _PLUS or op == _MINUS:
        return 1
    if op == _STAR or op == _SLASH:
        return 2
    return 3 if op == _COLON else 4


struct _Factor(Copyable, Movable):
    """One factor: a kind and its columns, each with a power (one column but for I( ))."""
    var kind: Int
    var cols: List[Int]
    var powers: List[Int]

    def __init__(out self, kind: Int):
        self.kind = kind
        self.cols = List[Int]()
        self.powers = List[Int]()

    def same(self, other: Self) -> Bool:
        if self.kind != other.kind or len(self.cols) != len(other.cols):
            return False
        for k in range(len(self.cols)):  # small-loop(the columns of one factor)
            if self.cols[k] != other.cols[k] or self.powers[k] != other.powers[k]:
                return False
        return True

    def times(mut self, col: Int, power: Int):
        """The column times `power` more of it, the columns kept ascending (one factor's identity)."""
        for k in range(len(self.cols)):  # small-loop(the columns of one factor)
            if self.cols[k] == col:
                self.powers[k] += power
                return
        self.cols.append(col)
        self.powers.append(power)
        var k = len(self.cols) - 1
        while k > 0 and self.cols[k - 1] > col:  # small-loop(the columns of one factor)
            self.cols[k] = self.cols[k - 1]
            self.powers[k] = self.powers[k - 1]
            self.cols[k - 1] = col
            self.powers[k - 1] = power
            k -= 1


struct _Terms(Copyable, Movable):
    """A sum of terms, each the list of its factors' indices in the order written; the empty term is the intercept."""
    var terms: List[List[Int]]

    def __init__(out self):
        self.terms = List[List[Int]]()

    def find(self, term: List[Int]) -> Int:
        for t in range(len(self.terms)):  # small-loop(the formula's terms)
            if len(self.terms[t]) == len(term) and _holds(self.terms[t], term):
                return t
        return -1

    def add(mut self, term: List[Int]):
        if self.find(term) < 0:
            self.terms.append(term.copy())

    def drop(mut self, term: List[Int]):
        var at = self.find(term)
        if at >= 0:
            _ = self.terms.pop(at)


def _holds(a: List[Int], b: List[Int]) -> Bool:
    """Whether every factor of `b` is in `a`."""
    for k in range(len(b)):  # small-loop(the factors of one term)
        var found = False
        for q in range(len(a)):  # small-loop(the factors of one term)
            if a[q] == b[k]:
                found = True
        if not found:
            return False
    return True


def _product(a: List[Int], b: List[Int]) -> List[Int]:
    """a's factors, then b's that a does not hold (a:a is a)."""
    var joined = a.copy()
    for k in range(len(b)):  # small-loop(the factors of one term)
        var one: List[Int] = [b[k]]
        if not _holds(joined, one):
            joined.append(b[k])
    return joined^


def _crossed(a: _Terms, b: _Terms) -> _Terms:
    var made = _Terms()
    for i in range(len(a.terms)):  # small-loop(the formula's terms)
        for j in range(len(b.terms)):  # small-loop(the formula's terms)
            made.add(_product(a.terms[i], b.terms[j]))
    return made^


def _applied(op: Int, a: _Terms, b: _Terms) -> _Terms:
    """a op b of two sums of terms (module note, THE GRAMMAR)."""
    if op == _COLON:
        return _crossed(a, b)
    var made = a.copy()
    if op == _MINUS:
        for j in range(len(b.terms)):  # small-loop(the formula's terms)
            made.drop(b.terms[j])
        return made^
    if op == _SLASH:
        # every factor of the left side, times each term of the right
        var whole = List[Int]()
        for i in range(len(a.terms)):  # small-loop(the formula's terms)
            whole = _product(whole, a.terms[i])
        for j in range(len(b.terms)):  # small-loop(the formula's terms)
            made.add(_product(whole, b.terms[j]))
        return made^
    for j in range(len(b.terms)):  # small-loop(the formula's terms)
        made.add(b.terms[j])
    if op == _STAR:
        var both = _crossed(a, b)
        for j in range(len(both.terms)):  # small-loop(the formula's terms)
            made.add(both.terms[j])
    return made^


struct _Reader(Movable):
    """The formula's bytes and the read position."""
    var text: List[UInt8]
    var at: Int

    def __init__(out self, var text: List[UInt8]):
        self.text = text^
        self.at = 0

    def refuse(self, what: String) raises:
        raise Error(String(_WHO) + what + " at character " + String(self.at + 1) + String(_TAKES))

    def peek(mut self) -> Int:
        """The next byte that is not a space, 0 at the end."""
        while self.at < len(self.text) and (self.text[self.at] == 32 or self.text[self.at] == 9
                                            or self.text[self.at] == 10):
            self.at += 1  # small-loop(the spaces of one formula)
        return Int(self.text[self.at]) if self.at < len(self.text) else 0

    def takes(mut self, byte: Int) -> Bool:
        if self.peek() != byte:
            return False
        self.at += 1
        return True

    def powers(mut self) -> Bool:
        """`**` (or `^`, formulaic's other spelling)."""
        if self.peek() == 94:
            self.at += 1
            return True
        if self.peek() == 42 and self.at + 1 < len(self.text) and self.text[self.at + 1] == 42:
            self.at += 2
            return True
        return False

    def whole(mut self) raises -> Int:
        """A whole number without a sign, at most six digits."""
        var first = self.peek()
        if first < 48 or first > 57:
            self.refuse("needs a whole number")
        var value = 0
        var digits = 0
        while self.at < len(self.text) and self.text[self.at] >= 48 and self.text[self.at] <= 57:
            value = 10 * value + Int(self.text[self.at]) - 48  # small-loop(the digits of one number)
            self.at += 1
            digits += 1
            if digits > 6:
                self.refuse("has a number of more than six digits")
        return value

    def name(mut self) -> String:
        """A name: letters, digits, `_` and `.` from a letter ("" when none stands here)."""
        var first = self.peek()
        if not ((first >= 65 and first <= 90) or (first >= 97 and first <= 122) or first == 95):
            return String("")
        var made = List[UInt8]()
        while self.at < len(self.text):  # small-loop(the letters of one name)
            var b = Int(self.text[self.at])
            if not ((b >= 65 and b <= 90) or (b >= 97 and b <= 122) or (b >= 48 and b <= 57) or b == 95 or b == 46):
                break
            made.append(self.text[self.at])
            self.at += 1
        made.append(UInt8(0))
        var name = unsafe_string_from_utf8_cstr(made.unsafe_ptr())  # NUL-ended ASCII letters, copied
        _ = len(made)
        return name^

    def column(mut self, role: List[Int]) raises -> Int:
        """A column's name x<k>, a column of the table without a role."""
        var start = self.peek()
        if start != 120:
            self.refuse("needs a column")
        self.at += 1
        if self.at >= len(self.text) or self.text[self.at] < 48 or self.text[self.at] > 57:
            self.refuse("needs a column")
        var col = self.whole()
        if self.at < len(self.text):
            var b = Int(self.text[self.at])
            if (b >= 65 and b <= 90) or (b >= 97 and b <= 122) or b == 95 or b == 46:
                self.refuse("needs a column")
        if col >= len(role):
            raise Error("KeyError: CoxTimeVaryingFitter: formula names x" + String(col) + "; the table has "
                        + String(len(role)) + " columns, numbered from 0")
        if role[col] != 0:
            raise Error("KeyError: CoxTimeVaryingFitter: formula names x" + String(col) + ", which has another role "
                        + "(start_col, stop_col, event_col, id_col, weights_col or strata)")
        return col


def _factor_of(mut text: _Reader, role: List[Int]) raises -> _Factor:
    """The factor that starts here: a column, or a function around columns."""
    _ = text.peek()  # past the spaces
    var at = text.at
    var name = text.name()
    if text.peek() != 40:  # no "(": a column's name
        if name.byte_length() == 0:
            text.refuse("needs a term")
        text.at = at
        var made = _Factor(TV_FACTOR_COLUMN)
        made.times(text.column(role), 1)
        return made^
    text.at += 1
    var kind = -1
    if name == "C":
        kind = _CATEGORY
    elif name == "I":
        kind = TV_FACTOR_POWER
    elif name == "log" or name == "np.log":
        kind = TV_FACTOR_LOG
    elif name == "exp" or name == "np.exp":
        kind = TV_FACTOR_EXP
    elif name == "sqrt" or name == "np.sqrt":
        kind = TV_FACTOR_SQRT
    if kind < 0:
        text.at = at
        text.refuse("calls " + name + "()")
    var made = _Factor(kind)
    made.times(text.column(role), 1)
    if kind == TV_FACTOR_POWER:
        # I( ): a product of whole powers of columns; the column just read is its first
        var last = made.cols[0]
        while text.peek() != 41:  # small-loop(the factors of one I( ))
            if text.powers():
                var power = text.whole()
                if power < 1:
                    text.refuse("has a power below 1")
                made.times(last, power - 1)
            elif text.takes(42):
                last = text.column(role)
                made.times(last, 1)
            else:
                text.refuse("has an I() that is not a product of whole powers of columns")
    if not text.takes(41):
        text.refuse("needs a )")
    return made^


struct _Parsed(Movable):
    """The formula's factors and its terms by degree."""
    var factors: List[_Factor]
    var terms: List[List[Int]]

    def __init__(out self):
        self.factors = List[_Factor]()
        self.terms = List[List[Int]]()


def _reduce(mut values: List[_Terms], mut ops: List[Int]):
    """The last operator on the last two sums."""
    var op = ops.pop()
    var b = values.pop()
    var a = values.pop()
    values.append(_applied(op, a, b))


def _parse(var text: _Reader, role: List[Int]) raises -> _Parsed:
    """The formula's terms: operator precedence over two stacks (no recursion)."""
    var made = _Parsed()
    var values = List[_Terms]()
    var ops = List[Int]()
    var operand = True  # an operand, not an operator, stands next
    while text.peek() != 0:  # small-loop(the formula's tokens)
        var b = text.peek()
        if operand:
            var one = _Terms()
            if b == 40:
                text.at += 1
                ops.append(_OPEN)
                continue
            if b == 43 or b == 45:  # a sign: the sum before it is empty
                values.append(one^)
                operand = False
                continue
            if b == 48 or b == 49:  # 0 and 1: the intercept, which the model has not (module note)
                if text.whole() > 1:
                    text.refuse("has a number that is not 0 or 1")
                one.add(List[Int]())
            elif b == 46:
                text.at += 1
                for col in range(len(role)):  # small-loop(the table's columns)
                    if role[col] == 0:
                        var plain = _Factor(TV_FACTOR_COLUMN)
                        plain.times(col, 1)
                        var term: List[Int] = [_index_of(made.factors, plain)]
                        one.add(term)
            else:
                var factor = _factor_of(text, role)
                var term: List[Int] = [_index_of(made.factors, factor)]
                one.add(term)
            values.append(one^)
            operand = False
            continue
        if b == 41:
            text.at += 1
            while len(ops) > 0 and ops[len(ops) - 1] != _OPEN:  # small-loop(the open operators)
                _reduce(values, ops)
            if len(ops) == 0:
                text.refuse("has a ) without its (")
            _ = ops.pop()
            continue
        if text.powers():
            # a whole power of the sum before it: every product up to that degree
            var power = text.whole()
            if power < 1 or power > 16:
                text.refuse("has a power that is not 1 to 16")
            var base = values.pop()
            var raised = base.copy()
            for _ in range(power - 1):  # small-loop(the power)
                var wider = _crossed(raised, base)
                for t in range(len(wider.terms)):  # small-loop(the formula's terms)
                    raised.add(wider.terms[t])
            values.append(raised^)
            continue
        var op = -1
        if b == 43:
            op = _PLUS
        elif b == 45:
            op = _MINUS
        elif b == 42:
            op = _STAR
        elif b == 47:
            op = _SLASH
        elif b == 58:
            op = _COLON
        if op < 0:
            text.refuse("cannot be read")
        text.at += 1
        while len(ops) > 0 and _precedence(ops[len(ops) - 1]) >= _precedence(op):  # small-loop(the open operators)
            _reduce(values, ops)
        ops.append(op)
        operand = True
    if operand:
        text.refuse("ends where a term is due")
    while len(ops) > 0:  # small-loop(the open operators)
        if ops[len(ops) - 1] == _OPEN:
            text.refuse("has a ( without its )")
        _reduce(values, ops)
    var whole = values.pop()
    var degree = 0
    for t in range(len(whole.terms)):  # small-loop(the formula's terms)
        degree = max(degree, len(whole.terms[t]))
    for d in range(1, degree + 1):  # small-loop(the degrees), the intercept left out
        for t in range(len(whole.terms)):  # small-loop(the formula's terms)
            if len(whole.terms[t]) == d:
                made.terms.append(whole.terms[t].copy())
    if len(made.terms) == 0:
        raise Error(String(_WHO) + "has no covariate" + String(_TAKES))
    return made^


def _index_of(mut factors: List[_Factor], factor: _Factor) -> Int:
    """The factor's index, appended the first time it is written."""
    for k in range(len(factors)):  # small-loop(the formula's factors)
        if factors[k].same(factor):
            return k
    factors.append(factor.copy())
    return len(factors) - 1


struct _Coding(Copyable, Movable):
    """One product of a term's categorical factors: which are in their reduced coding and which in their full one, as
    bits over the term's categorical factors."""
    var reduced: Int
    var full: Int

    def __init__(out self, reduced: Int, full: Int):
        self.reduced = reduced
        self.full = full


def _one_bit(bits: Int) -> Bool:
    return bits != 0 and (bits & (bits - 1)) == 0


def _joined(var codings: List[_Coding]) -> List[_Coding]:
    """A product and the same product with one more reduced factor are the product with that factor in full; the first
    pair from the left joins, until none does (module note, THE CODING)."""
    var again = True
    while again:  # small-loop(the products of one term)
        again = False
        for i in range(len(codings)):  # small-loop(the products of one term)
            for j in range(i + 1, len(codings)):  # small-loop(the products of one term)
                if again or codings[i].full != codings[j].full:
                    continue
                var more = codings[j].reduced & ~codings[i].reduced
                if (codings[i].reduced & ~codings[j].reduced) == 0 and _one_bit(more):
                    codings[j] = _Coding(codings[i].reduced, codings[i].full | more)
                    _ = codings.pop(i)
                    again = True
                    break
            if again:
                break
    return codings^


def _bits(value: Int) -> Int:
    var left = value
    var count = 0
    while left != 0:  # small-loop(the categorical factors of one term)
        left &= left - 1
        count += 1
    return count


def tv_formula_covariates(var text: List[UInt8], role: List[Int], levels: List[List[Float64]]) raises -> List[Float64]:
    """The covariates of the formula (UTF-8 bytes) as rows of factors (module note, THE COVARIATES). `role`: per column
    of the table, 0 where it has none. `levels`: per column its distinct values, ascending, for the columns
    `tv_formula_categories` names. Once per fit."""
    var parsed = _parse(_Reader(text^), role)
    # the products the model already spans: the numeric factors of a term and a subset of its categorical ones, each a
    # sorted list of factor indices; the intercept is the baseline hazard's
    var spanned = _Terms()
    spanned.add(List[Int]())
    var rows = List[Float64]()
    var made = 0
    for t in range(len(parsed.terms)):  # small-loop(the formula's terms)
        ref term = parsed.terms[t]
        var numeric = List[Int]()
        var groups = List[Int]()
        for k in range(len(term)):  # small-loop(the factors of one term)
            if parsed.factors[term[k]].kind == _CATEGORY:
                groups.append(term[k])
            else:
                numeric.append(term[k])
        if len(groups) > 16:
            raise Error(String(_WHO) + "has a term of more than 16 C() factors")
        var codings = List[_Coding]()
        for size in range(len(groups) + 1):  # small-loop(the categorical factors of one term)
            for bits in range(1 << len(groups)):  # small-loop(their subsets, at most 2^16)
                if _bits(bits) != size:
                    continue
                var key = numeric.copy()
                for g in range(len(groups)):  # small-loop(the categorical factors of one term)
                    if (bits >> g) & 1 != 0:
                        key.append(groups[g])
                if spanned.find(key) < 0:
                    spanned.add(key)
                    codings.append(_Coding(bits, 0))
        codings = _joined(codings^)
        for c in range(len(codings)):  # small-loop(the products of one term)
            # each factor's columns, the first factor's fastest
            var counts = List[Int]()
            var columns = 1
            for k in range(len(term)):  # small-loop(the factors of one term)
                var count = 1
                for g in range(len(groups)):  # small-loop(the categorical factors of one term)
                    if groups[g] == term[k]:
                        var values = len(levels[parsed.factors[term[k]].cols[0]])
                        if (codings[c].full >> g) & 1 != 0:
                            count = values
                        elif (codings[c].reduced >> g) & 1 != 0:
                            count = values - 1
                        else:
                            count = -1  # not in this product
                counts.append(count)
                columns *= count if count >= 0 else 1
            for q in range(columns):  # small-loop(the covariates of one product)
                var left = q
                for k in range(len(term)):  # small-loop(the factors of one term)
                    if counts[k] < 0:
                        continue
                    ref factor = parsed.factors[term[k]]
                    var pick = left % counts[k]
                    left = left // counts[k]
                    if factor.kind == _CATEGORY:
                        ref values = levels[factor.cols[0]]
                        _row(rows, made, TV_FACTOR_LEVEL, factor.cols[0], values[len(values) - counts[k] + pick])
                    elif factor.kind == TV_FACTOR_POWER:
                        for w in range(len(factor.cols)):  # small-loop(the columns of one factor)
                            _row(rows, made, TV_FACTOR_POWER, factor.cols[w], Float64(factor.powers[w]))
                    else:
                        _row(rows, made, factor.kind, factor.cols[0], 0.0)
                made += 1
    if made == 0:
        raise Error(String(_WHO) + "has no covariate: every C() column holds one value")
    return rows^


def _row(mut rows: List[Float64], covariate: Int, kind: Int, col: Int, value: Float64):
    rows.append(Float64(covariate))
    rows.append(Float64(kind))
    rows.append(Float64(col))
    rows.append(value)


def tv_formula_categories(text: List[UInt8], role: List[Int]) raises -> List[Int]:
    """The columns the formula reads as categories, C( ), each once: their distinct values are what
    `tv_formula_covariates` needs."""
    var parsed = _parse(_Reader(text.copy()), role)
    var cols = List[Int]()
    for k in range(len(parsed.factors)):  # small-loop(the formula's factors)
        if parsed.factors[k].kind == _CATEGORY:
            cols.append(parsed.factors[k].cols[0])
    return cols^


def tv_formula_width(rows: List[Float64]) -> Int:
    """The covariates of `rows`."""
    return Int(rows[len(rows) - TV_FACTOR_WORDS]) + 1


# ================================================================ the columns (one body, host and device)


@always_inline
def tv_factor_body[KIND: Int](v: Float32, value: UInt64, power: Int) -> UInt64:
    """One factor of a covariate (kind KIND, TV_FACTOR_*) at the column's value v."""
    var w = sf64_from_f32(v)
    comptime if KIND == TV_FACTOR_COLUMN:
        return w
    elif KIND == TV_FACTOR_LEVEL:
        return W_ONE if weq(w, value) else W_ZERO
    elif KIND == TV_FACTOR_POWER:
        var made = W_ONE
        var square = w
        var left = power
        while left > 0:  # small-loop(the bits of one whole power, at most twenty)
            if left & 1 != 0:
                made = wmul(made, square)
            left >>= 1
            if left > 0:
                square = wmul(square, square)
        return made
    elif KIND == TV_FACTOR_LOG:
        return wlog(w)
    elif KIND == TV_FACTOR_EXP:
        return wexp(w)
    else:
        return wsqrt(w)


@always_inline
def tv_factor_cell_body[KIND: Int](i: Int, table: TvTableP, c: Int, col: Int, power: Int, value: UInt64, x: WP64, p: Int,
                                   j: Int):
    """Row i's covariate j times one more of its factors."""
    var at = i * p + j
    x[unsafe_offset=at] = wmul(x[unsafe_offset=at], tv_factor_body[KIND](table[unsafe_offset=i * c + col], value, power))


@always_inline
def tv_differs(i: Int, j: Int, x: WP64, p: Int) -> Bool:
    """Whether covariate j of row i is not the first row's."""
    return not weq(x[unsafe_offset=i * p + j], x[unsafe_offset=j])


@always_inline
def tv_not_finite(i: Int, j: Int, x: WP64, p: Int) -> Bool:
    return (x[unsafe_offset=i * p + j] & W_INF) == W_INF


@always_inline
def tv_check_body(i: Int, x: WP64, p: Int, dst: WP64):
    """Row i's 2 p words: 1 where a covariate differs from the first row's, then 1 where it is not finite."""
    for j in range(p):  # the row's covariates
        dst[unsafe_offset=i * 2 * p + j] = W_ONE if tv_differs(i, j, x, p) else W_ZERO
        dst[unsafe_offset=i * 2 * p + p + j] = W_ONE if tv_not_finite(i, j, x, p) else W_ZERO


def tv_formula_refuse(not_finite: Int, constant: Int) raises:
    """The refusal of the lowest covariate that is not finite in some row, or that is constant (-1: none)."""
    if not_finite >= 0:
        raise Error(String(_WHO) + "makes a covariate that is not finite (number " + String(not_finite)
                    + " in the fit's order)")
    if constant >= 0:
        raise Error("ValueError: CoxTimeVaryingFitter: covariate " + String(constant) + " of the formula is constant; "
            + "remove it (a constant covariate has no effect on the partial likelihood)")


def _factor_rows[KIND: Int](lo: Int, hi: Int, table: TvTableP, c: Int, col: Int, power: Int, value: UInt64, x: WP64,
                            p: Int, j: Int):
    for i in range(lo, hi):  # one task's rows
        tv_factor_cell_body[KIND](i, table, c, col, power, value, x, p, j)


def tv_formula_columns(table: Int, n: Int, c: Int, rows: List[Float64], fitted: Bool) raises -> List[Float64]:
    """The host column: the covariates of the n rows of the row-major float32 table (n x c at `table`) as n x p
    float64, over row tasks; refused in words where one is not finite (the logarithm of 0, say) and, for a fit
    (`fitted`) of more than one row, where one is constant. The device's: survival/survival_device.mojo
    `_formula_columns_on`."""
    var p = tv_formula_width(rows)
    var x = List[Float64](length=max(n * p, 1), fill=1.0)
    var units = tasks_for(n, n * len(rows))
    var chunk = host_predict_chunk(n, units)
    # per task and covariate: 1 where a row differs from the first, 1 where one is not finite
    var seen = List[Int](length=units * 2 * p, fill=0)
    var count = len(rows) // TV_FACTOR_WORDS
    var tp = TvTableP(unsafe_from_address=table)
    var rp = F64P(unsafe_from_address=Int(rows.unsafe_ptr()))
    var xp = wp(Int(x.unsafe_ptr()))
    var bp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(seen.unsafe_ptr()))

    def fill(unit: Int) {imm n, imm c, imm p, imm chunk, imm count, imm tp, imm rp, imm xp}:
        var lo = unit * chunk
        var hi = min(lo + chunk, n)
        for f in range(count):  # small-loop(the factors, covariate by covariate)
            var j = Int(rp[unsafe_offset=4 * f])
            var kind = Int(rp[unsafe_offset=4 * f + 1])
            var col = Int(rp[unsafe_offset=4 * f + 2])
            var power = Int(rp[unsafe_offset=4 * f + 3]) if kind == TV_FACTOR_POWER else 0
            var value = f2w(rp[unsafe_offset=4 * f + 3])
            if kind == TV_FACTOR_COLUMN:
                _factor_rows[TV_FACTOR_COLUMN](lo, hi, tp, c, col, power, value, xp, p, j)
            elif kind == TV_FACTOR_LEVEL:
                _factor_rows[TV_FACTOR_LEVEL](lo, hi, tp, c, col, power, value, xp, p, j)
            elif kind == TV_FACTOR_POWER:
                _factor_rows[TV_FACTOR_POWER](lo, hi, tp, c, col, power, value, xp, p, j)
            elif kind == TV_FACTOR_LOG:
                _factor_rows[TV_FACTOR_LOG](lo, hi, tp, c, col, power, value, xp, p, j)
            elif kind == TV_FACTOR_EXP:
                _factor_rows[TV_FACTOR_EXP](lo, hi, tp, c, col, power, value, xp, p, j)
            else:
                _factor_rows[TV_FACTOR_SQRT](lo, hi, tp, c, col, power, value, xp, p, j)

    host_parallelize(fill, units)
    _ = len(rows)

    def check(unit: Int) {imm n, imm p, imm chunk, imm xp, imm bp}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            for j in range(p):  # the row's covariates
                if tv_differs(i, j, xp, p):
                    bp[unsafe_offset=unit * 2 * p + j] = 1
                if tv_not_finite(i, j, xp, p):
                    bp[unsafe_offset=unit * 2 * p + p + j] = 1

    host_parallelize(check, units)
    var not_finite = -1
    var constant = -1
    for j in reversed(range(p)):  # small-loop(p x tasks: the lowest covariate, whatever the task count)
        var differs = False
        for u in range(units):
            differs = differs or seen[(2 * u) * p + j] != 0
            if seen[(2 * u + 1) * p + j] != 0:
                not_finite = j
        if not differs and fitted and n > 1:
            constant = j
    tv_formula_refuse(not_finite, constant)
    return x^
