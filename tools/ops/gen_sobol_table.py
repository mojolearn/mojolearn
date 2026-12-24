#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE SOBOL' DIRECTION NUMBERS PAST DIMENSION 37 (lane w788, 2026-12-23).

stats.qmc.Sobol serves SciPy's 21,201 dimensions. The primitive polynomials and initial direction numbers of dimensions 2
to 37 are written in src/randstreams/qmc.mojo; the rest are data, 1.6 MB, which this tool takes from the file the installed
SciPy reads its own from (scipy/stats/_sobol_direction_numbers.npz: S. Joe and F. Y. Kuo's new-joe-kuo-6.21201) and writes as

    python_capi/mojolearn_capi/models/sobol_directions.bin   21,200 rows of 19 little-endian uint32 words, dimension 2 first:
                                                             the polynomial (bit s its leading term, bit 0 its constant one),
                                                             then m_1 .. m_18, zeros past the degree s
    src/randstreams/sobol_file.mojo                          the file's name, layout, size and sha256, compiled into the
                                                             library, which refuses any other file

    python3 tools/ops/gen_sobol_table.py                     write both
    python3 tools/ops/gen_sobol_table.py --check             rc 1 when either differs from what it would write
    python3 tools/ops/gen_sobol_table.py --points D N [--first I] [--dims J,J,..]
                                                             points I .. I + N - 1 of SciPy's own
                                                             Sobol(D, scramble=False), by rows, as a JSON list (of
                                                             dimensions J, the first being 1): the independent answer of
                                                             the tests past dimension 37
    python3 tools/ops/gen_sobol_table.py --fill              put those numbers into the test files (FILLED), wherever one
                                                             holds "FILL --points .." in place of a list

It needs an interpreter with NumPy and SciPy (the pixi `test` environment). --npz PATH reads another copy of SciPy's file.

SCIPY'S TWO ARRAYS, as scipy/stats/_sobol's own docstring says they were made (`_initialize_direction_numbers`; it is in the
compiled module, SciPy 1.18.1), a row a dimension with a degenerate first row for dimension 1: `poly` is 2 a + 2^s + 1 of the
file's columns s and a, so bit s is the leading term and bit 0 the constant one; `vinit` is the file's m_1 .. m_s, then
zeros to 18 columns.

WHAT IS PROVED before anything is written, for every dimension from 2 on (`prove`; the tool's test proves the committed
table again, without SciPy): the polynomial has a degree s of 1 to 18, a constant term and no twin, and is primitive (with
21,200 of them, they are then all the primitive polynomials there are to degree 18); m_1 .. m_s are odd and m_k is below
2^k; and there is no number past the s-th. And dimensions 2 to 37 are, number for number, the rows of qmc.mojo, which were
transcribed from Joe and Kuo's own file: the meaning of the two arrays is checked by them. A disagreement stops the tool
(rc 2).

Licences: the numbers are Joe and Kuo's (BSD 3-clause) and reach us through SciPy (BSD 3-clause); both texts ship beside the
file in models/SOBOL-NOTICE.txt. One table of 21,200 short rows, a few seconds at most, on one core. A development tool,
never product execution."""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = "python_capi/mojolearn_capi/models/sobol_directions.bin"
MODULE = "src/randstreams/sobol_file.mojo"
KEPT = "src/randstreams/qmc.mojo"
#: the test files whose answers past dimension 37 are SciPy's
FILLED = ("src/core/schema/verify_lanes.d/qmc_sobol_w788.json", "src/capi/tests/member_cases_w788.json")
DIMS = 21201
DEGREE = 18
FILL_RE = re.compile(r'"FILL (--points [^"]*)"')


class Disagree(Exception):
    pass


def npz_path():
    """The file the installed SciPy reads."""
    import scipy.stats
    return Path(scipy.stats.__file__).resolve().parent / "_sobol_direction_numbers.npz"


def source(path):
    """(polynomials, initial numbers) of SciPy's file: a row a dimension, dimension 1's unread by everyone."""
    with np.load(path, allow_pickle=False) as doc:
        if set(doc.files) != {"poly", "vinit"}:
            raise Disagree("%s holds the arrays %s, not poly and vinit" % (path, sorted(doc.files)))
        poly, vinit = doc["poly"], doc["vinit"]
    if poly.shape != (DIMS,) or vinit.shape != (DIMS, DEGREE):
        raise Disagree("%s: poly %s and vinit %s, not (%d,) and (%d, %d)" % (path, poly.shape, vinit.shape, DIMS, DIMS,
                                                                            DEGREE))
    return poly, vinit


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


def rows_of(poly, vinit, kept):
    """The table's words, a row a dimension from 2 on, proved as the module note says."""
    table = np.zeros((len(poly) - 1, 1 + DEGREE), dtype="<u4")
    table[:, 0] = poly[1:]
    table[:, 1:] = vinit[1:]
    prove(table)
    for dim, ((p, *numbers), row) in enumerate(zip(table.tolist(), kept), 2):
        if (p, numbers[:p.bit_length() - 1]) != row:
            raise Disagree("dimension %d: %d %s here, %d %s in %s"
                           % ((dim, p, numbers[:p.bit_length() - 1]) + row + (KEPT,)))
    return table


def module_text(data, npz):
    """src/randstreams/sobol_file.mojo for the file's bytes, taken from SciPy's file `npz`."""
    import scipy
    return "\n".join([
        "# SPDX-License-Identifier: Apache-2.0",
        "# GENERATED by tools/ops/gen_sobol_table.py; do not edit.",
        '"""THE PACKAGED SOBOL\' DIRECTION NUMBERS (%s; read by' % DATA,
        "randstreams/sobol_numbers.mojo): S. Joe and F. Y. Kuo's new-joe-kuo-6.21201, taken from SciPy %s's" % scipy.__version__,
        "scipy/stats/_sobol_direction_numbers.npz, sha256",
        "%s." % hashlib.sha256(npz).hexdigest(),
        "Copyright (c) 2008, Frances Y. Kuo and Stephen Joe (BSD 3-clause); Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy",
        'Developers (BSD 3-clause). Both licences: models/SOBOL-NOTICE.txt, beside the file."""',
        "",
        'comptime SOBOL_FILE_NAME: StaticString = "%s"' % Path(DATA).name,
        "#: the dimensions served: the first has no row",
        "comptime SOBOL_FILE_DIMS = %d" % (len(data) // (4 * (1 + DEGREE)) + 1),
        "#: the words of a row: the polynomial, then the initial numbers",
        "comptime SOBOL_FILE_ROW = %d" % (1 + DEGREE),
        "comptime SOBOL_FILE_BYTES = %d" % len(data),
        'comptime SOBOL_FILE_SHA256: StaticString = "%s"' % hashlib.sha256(data).hexdigest(),
        ""])


def files(root, npz):
    """{path below root: bytes} of what the tool writes."""
    poly, vinit = source(npz)
    data = rows_of(poly, vinit, kept_rows((root / KEPT).read_text())).tobytes()
    return {DATA: data, MODULE: module_text(data, Path(npz).read_bytes()).encode()}


def stated(root):
    """What is wrong between the committed table and the module that names it, or in the table itself, or "" (no SciPy
    needed)."""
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


def points(d, n, first=0, dims=None):
    """SciPy's own points first .. first + n - 1, each cut to the 24 bits a float32 keeps, by rows."""
    import warnings
    from scipy.stats import qmc
    engine = qmc.Sobol(d, scramble=False)
    if first:
        engine.fast_forward(first)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # (a count that is no power of 2)
        sample = np.floor(engine.random(n) * 2.0 ** 24) / 2.0 ** 24
    if dims is not None:
        sample = sample[:, [j - 1 for j in dims]]
    return [float(x) for x in sample.ravel()]


def parser():
    ap = argparse.ArgumentParser(description="the Sobol' direction numbers past dimension 37")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--points", nargs=2, type=int, metavar=("D", "N"))
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--dims", type=lambda text: [int(j) for j in text.split(",")])
    ap.add_argument("--fill", action="store_true")
    ap.add_argument("--npz", type=Path)
    ap.add_argument("--root", type=Path, default=ROOT)
    return ap


def filled(text, answer=points):
    """A test file's text with every "FILL --points .." replaced by its numbers."""
    def numbers(found):
        a = parser().parse_args(found.group(1).split())
        return json.dumps(answer(a.points[0], a.points[1], a.first, a.dims))
    return FILL_RE.sub(numbers, text)


def main(argv=None):
    a = parser().parse_args(argv)
    if a.points:
        print(json.dumps(points(a.points[0], a.points[1], a.first, a.dims)))
        return 0
    if a.fill:
        for rel in FILLED:
            text = (a.root / rel).read_text()
            count = len(FILL_RE.findall(text))
            if count:
                (a.root / rel).write_text(filled(text))
            print("gen_sobol_table: %d answers filled in %s" % (count, rel))
        return 0
    try:
        made = files(a.root, a.npz or npz_path())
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
