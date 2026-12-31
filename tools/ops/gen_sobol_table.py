#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE SOBOL' DIRECTION NUMBERS PAST DIMENSION 37 (lane w788, 2026-12-23).

stats.qmc.Sobol serves 21,201 dimensions. The primitive polynomials and initial direction numbers of dimensions 2 to 37 are
written in src/randstreams/qmc.mojo; the rest are data, 1.6 MB.

THE ONE SOURCE is src/randstreams/data/new-joe-kuo-6.21201.txt: S. Joe and F. Y. Kuo's own file (its README.md says where it
is from). This tool parses that text and nothing else, and writes

    python_capi/mojolearn_capi/models/sobol_directions.bin   21,200 rows of 19 little-endian uint32 words, dimension 2 first:
                                                             the polynomial (bit s its leading term, bit 0 its constant one),
                                                             then m_1 .. m_18, zeros past the degree s
    src/randstreams/sobol_file.mojo                          the file's name, layout, size and sha256, compiled into the
                                                             library, which refuses any other file

    python3 tools/ops/gen_sobol_table.py                     write both
    python3 tools/ops/gen_sobol_table.py --check             rc 1 when either differs from what it would write

It needs NumPy.

THE TEXT: a line of headings, `d s a m_i`, then a line a dimension from 2 on: the dimension, the degree s, the inner
coefficients of the polynomial as the number a (its first bit of s - 1 the coefficient of x^(s-1)), and m_1 .. m_s. So the
polynomial's word is 2^s + 2 a + 1.

WHAT IS PROVED before anything is written, for every dimension from 2 on (`prove`; the tool's test proves the committed
table again): the polynomial has a degree s of 1 to 18, a constant term and no twin, and is primitive (with 21,200 of them,
they are then all the primitive polynomials there are to degree 18); m_1 .. m_s are odd and m_k is below 2^k; and there is no
number past the s-th. And dimensions 2 to 37 are, number for number, the rows of qmc.mojo. A disagreement stops the tool (rc
2).

Licence: the numbers are Joe and Kuo's (BSD 3-clause); the text ships beside the file in models/SOBOL-NOTICE.txt. One table
of 21,200 short rows, a few seconds at most, on one core. A development tool, never product execution."""
import argparse
import hashlib
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE = "src/randstreams/data/new-joe-kuo-6.21201.txt"
DATA = "python_capi/mojolearn_capi/models/sobol_directions.bin"
MODULE = "src/randstreams/sobol_file.mojo"
KEPT = "src/randstreams/qmc.mojo"
DIMS = 21201
DEGREE = 18


class Disagree(Exception):
    pass


def read_table(text):
    """Dimensions 2, 3, .. of Joe and Kuo's text as (polynomial, [m_1 .. m_s])."""
    lines = [line.split() for line in text.splitlines() if line.strip()]
    if not lines or lines[0] != ["d", "s", "a", "m_i"]:
        raise Disagree("%s: the first line is not the headings d s a m_i" % SOURCE)
    rows = []
    for dim, line in enumerate(lines[1:], 2):
        try:
            numbers = [int(word) for word in line]
        except ValueError:
            raise Disagree("%s: dimension %d's line holds a word that is no number" % (SOURCE, dim))
        if len(numbers) < 3 or numbers[0] != dim:
            raise Disagree("%s: a line begins %s where dimension %d's is due" % (SOURCE, " ".join(line[:3]), dim))
        _, s, a, *initial = numbers
        if not 1 <= s <= DEGREE or not 0 <= a < 1 << (s - 1):
            raise Disagree("%s: dimension %d: a = %d is not the inner coefficients of a degree of %d" % (SOURCE, dim, a, s))
        if len(initial) != s:
            raise Disagree("%s: dimension %d has %d initial numbers, not its degree's %d" % (SOURCE, dim, len(initial), s))
        rows.append(((1 << s) + 2 * a + 1, initial))
    return rows


def kept_rows(text):
    """Dimensions 2, 3, .. of qmc.mojo's `_sobol_rows` as (polynomial, [m_1 .. m_s])."""
    body = re.search(r"def _sobol_rows\(\).*?= \[\n(.*?)\n    \]", text, re.S)
    if not body:
        raise Disagree("%s: no _sobol_rows" % KEPT)
    rows = []
    for line in body.group(1).splitlines():
        numbers = [int(x) for x in line.split(",") if x.strip()]
        if len(numbers) != numbers[0] + 2:
            raise Disagree("%s: a row of _sobol_rows does not hold its degree's count: %s" % (KEPT, line.strip()))
        rows.append(((1 << numbers[0]) + 2 * numbers[1] + 1, numbers[2:]))
    return rows


def _x_to_the(e, p, s):
    """x^e modulo each polynomial of the array p, all of degree s, over the integers mod 2 (bit i the coefficient of x^i)."""
    r = np.ones_like(p)
    for bit in bin(e)[2:]:
        square = np.zeros_like(p)
        for i in range(s - 1, -1, -1):
            square = square << 1
            square ^= p * ((square >> s) & 1)
            square ^= r * ((r >> i) & 1)
        r = square
        if bit == "1":
            r = r << 1
            r ^= p * ((r >> s) & 1)
    return r


def not_primitive(polynomials):
    """Those of the polynomials (of degree 1 or more, with a constant term) that are not primitive. One of degree s is when
    the order of x modulo it is 2^s - 1, which no product of smaller ones reaches: x^(2^s - 1) = 1, and no x^((2^s - 1) / q)
    is, q a prime factor of 2^s - 1."""
    by_degree = {}
    for p in polynomials:
        by_degree.setdefault(int(p).bit_length() - 1, []).append(int(p))
    bad = []
    for s, members in sorted(by_degree.items()):
        p = np.array(members, dtype=np.int64)
        order = (1 << s) - 1
        good = _x_to_the(order, p, s) == 1
        rest, q = order, 2
        while rest > 1:
            if rest % q == 0:
                good &= _x_to_the(order // q, p, s) != 1
                while rest % q == 0:
                    rest //= q
            q += 1
        bad += p[~good].tolist()
    return bad


def prove(table):
    """The table's own invariants, for every dimension (the module note's list), whatever it was made from."""
    seen = {}
    for dim, (p, *numbers) in enumerate(table.tolist(), 2):
        s = p.bit_length() - 1
        if not 1 <= s <= DEGREE or p % 2 != 1 or p in seen:
            raise Disagree("dimension %d: %d is not a polynomial of degree 1 to %d with a constant term, or is there twice"
                           % (dim, p, DEGREE))
        seen[p] = dim
        for k, m in enumerate(numbers, 1):
            if k > s and m != 0:
                raise Disagree("dimension %d: m_%d = %d is past the degree %d of its polynomial" % (dim, k, m, s))
            if k <= s and (m % 2 != 1 or not 0 < m < 1 << k):
                raise Disagree("dimension %d: m_%d = %d is not odd and below 2^%d" % (dim, k, m, k))
    for p in not_primitive(seen):
        raise Disagree("dimension %d: %d is not a primitive polynomial" % (seen[p], p))


def rows_of(rows, kept):
    """The table's words, a row a dimension from 2 on, from (polynomial, [m_1 .. m_s]) of each, proved as the module note
    says."""
    table = np.array([[p] + numbers + [0] * (DEGREE - len(numbers)) for p, numbers in rows], dtype=np.int64)
    prove(table)
    for dim, (row, held) in enumerate(zip(rows, kept), 2):
        if row != held:
            raise Disagree("dimension %d: %d %s here, %d %s in %s" % ((dim,) + row + held + (KEPT,)))
    return table.astype("<u4")


def module_text(data, source):
    """src/randstreams/sobol_file.mojo for the file's bytes, made from the bytes `source` of Joe and Kuo's text."""
    return "\n".join([
        "# SPDX-License-Identifier: Apache-2.0",
        "# GENERATED by tools/ops/gen_sobol_table.py; do not edit.",
        '"""THE PACKAGED SOBOL\' DIRECTION NUMBERS (%s; read by' % DATA,
        "randstreams/sobol_numbers.mojo): S. Joe and F. Y. Kuo's new-joe-kuo-6.21201, made from their own text,",
        "%s, sha256" % SOURCE,
        "%s." % hashlib.sha256(source).hexdigest(),
        "Copyright (c) 2008, Frances Y. Kuo and Stephen Joe (BSD 3-clause): models/SOBOL-NOTICE.txt, beside the file.",
        '"""',
        "",
        'comptime SOBOL_FILE_NAME: StaticString = "%s"' % Path(DATA).name,
        "#: the dimensions served: the first has no row",
        "comptime SOBOL_FILE_DIMS = %d" % (len(data) // (4 * (1 + DEGREE)) + 1),
        "#: the words of a row: the polynomial, then the initial numbers",
        "comptime SOBOL_FILE_ROW = %d" % (1 + DEGREE),
        "comptime SOBOL_FILE_BYTES = %d" % len(data),
        'comptime SOBOL_FILE_SHA256: StaticString = "%s"' % hashlib.sha256(data).hexdigest(),
        ""])


def files(root):
    """{path below root: bytes} of what the tool writes."""
    if not (root / SOURCE).is_file():
        raise Disagree("%s is not there: the README.md beside it says where it is from" % SOURCE)
    source = (root / SOURCE).read_bytes()
    try:
        rows = read_table(source.decode("ascii"))
    except UnicodeDecodeError:
        raise Disagree("%s is not plain text" % SOURCE)
    if len(rows) != DIMS - 1:
        raise Disagree("%s ends at dimension %d, not %d" % (SOURCE, len(rows) + 1, DIMS))
    data = rows_of(rows, kept_rows((root / KEPT).read_text())).tobytes()
    return {DATA: data, MODULE: module_text(data, source).encode()}


def stated(root):
    """What is wrong between the committed table and the module that names it, or in the table itself, or "" (the source is
    not read)."""
    data, text = (root / DATA).read_bytes(), (root / MODULE).read_text()
    for name, want in (("SOBOL_FILE_BYTES", str(len(data))), ("SOBOL_FILE_DIMS", str(DIMS)),
                       ("SOBOL_FILE_ROW", str(1 + DEGREE)), ("SOBOL_FILE_NAME", '"%s"' % Path(DATA).name),
                       ("SOBOL_FILE_SHA256", '"%s"' % hashlib.sha256(data).hexdigest())):
        found = re.search(r"^comptime %s(?:: StaticString)? = (.+)$" % name, text, re.M)
        if not found or found.group(1) != want:
            return "%s: %s is %s, the file's is %s" % (MODULE, name, found.group(1) if found else "missing", want)
    if len(data) != 4 * (DIMS - 1) * (1 + DEGREE):
        return "%s: %d bytes" % (DATA, len(data))
    try:
        prove(np.frombuffer(data, dtype="<u4").reshape(-1, 1 + DEGREE))
    except Disagree as e:
        return "%s: %s" % (DATA, e)
    return ""


def main(argv=None):
    ap = argparse.ArgumentParser(description="the Sobol' direction numbers past dimension 37")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--root", type=Path, default=ROOT)
    a = ap.parse_args(argv)
    try:
        made = files(a.root)
    except Disagree as e:
        print("gen_sobol_table: DISAGREE: %s" % e, file=sys.stderr)
        return 2
    stale = [rel for rel, data in made.items() if not (a.root / rel).is_file() or (a.root / rel).read_bytes() != data]
    for rel in stale:
        if a.check:
            print("gen_sobol_table: stale %s" % rel)
        else:
            (a.root / rel).write_bytes(made[rel])
            print("gen_sobol_table: wrote %s (%d bytes)" % (rel, len(made[rel])))
    if not stale:
        print("gen_sobol_table: %d dimensions, both files current" % DIMS)
    return 1 if a.check and stale else 0


if __name__ == "__main__":
    sys.exit(main())
