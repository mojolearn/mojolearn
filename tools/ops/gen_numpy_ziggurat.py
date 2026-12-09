# SPDX-License-Identifier: Apache-2.0
"""NUMPY'S ZIGGURAT TABLES AND THE RECIPE DATA ORACLE FOR THE CORE (lane recipe-core, 2026-12-07).

The core makes a recipe's built-in data (recipe/recipe_data.mojo) with NumPy's own `default_rng(seed)` stream
(randstreams/numpy_pcg64.mojo: SeedSequence, PCG64, the 256-level ziggurat, Lemire's bounded integers). The ziggurat's
three tables (ki_double, wi_double, fi_double: NumPy's numpy/random/src/distributions/ziggurat_constants.h, 768 words)
are NOT typed by hand: this tool reads them out of the installed NumPy's compiled random module, PROVES them by drawing
(its own ziggurat over the tables and PCG64's raw words must give `Generator.standard_normal` bit for bit), and writes
them as words:

    python3 tools/ops/gen_numpy_ziggurat.py            writes randstreams/numpy_ziggurat_tables.mojo and
                                                       checks/native_tests/recipe_data_expected.mojo
    python3 tools/ops/gen_numpy_ziggurat.py --check    rc 1 when either file differs from what it would write

It also proves the other pieces of randstreams/numpy_pcg64.mojo against NumPy, with the constants READ FROM THAT FILE
(so the Mojo file's words are the ones checked): SeedSequence's mixing and PCG64's step and output against
`PCG64(seed).random_raw`, the 32-bit stash and Lemire's bounded draws against `Generator.integers` interleaved with
`standard_normal`. Any disagreement stops the tool (rc 2) with the first differing value; nothing is written.

checks/native_tests/recipe_data_expected.mojo holds NumPy's answers for the core's native check
(checks/native_tests/recipe_data_numpy.mojo): the first raw words of a few seeds, the first normals' bits, and the
`data_sha256` of every built-in generator recipe. Those hashes were computed once from the old package's recipe
generators (bindings/mojolearn/_verify_recipe.py); they are a stored fixture now, read back from the file and written
unchanged, never recomputed from the old package (old-python-tools, 2026-12-08). The tool checks that each names a
shipped generator recipe of core/recipe_examples.mojo.

PARALLEL PLAN: the proving draws are independent per seed: one process per seed, workers = the cores this process may
use (MOJOLEARN_TEST_WORKERS caps it; the laptop sets 4). The table read and the file writes are serial by nature (one
binary read, two small files).

A verification tool, never product execution: NumPy is the independent oracle here.
"""
import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"  # the Mojo import root (2026-12-09): the files this writes and checks are under it
PCG_FILE = SRC / "randstreams/numpy_pcg64.mojo"
TABLES_FILE = SRC / "randstreams/numpy_ziggurat_tables.mojo"
EXPECTED_FILE = SRC / "checks/native_tests/recipe_data_expected.mojo"
EXAMPLES_FILE = SRC / "core/recipe_examples.mojo"
TWO52 = float(2 ** 52)
SEEDS = list(range(24))
DRAWS = 40000
MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1


class Disagree(Exception):
    pass


# ---------------------------------------------------------------- the constants of the Mojo file

def mojo_constants():
    """The comptime words of randstreams/numpy_pcg64.mojo, read from the file (so the file is what is proved)."""
    text = PCG_FILE.read_text()
    found = {}
    for name in ("_INIT_A", "_MULT_A", "_INIT_B", "_MULT_B", "_MIX_MULT_L", "_MIX_MULT_R", "_XSHIFT", "_MULT_HI",
                 "_MULT_LO"):
        m = re.search(r"comptime %s: UInt\d+ = (0x[0-9A-Fa-f]+|\d+)" % name, text)
        if not m:
            raise Disagree("%s: no constant %s" % (PCG_FILE, name))
        found[name] = int(m.group(1), 0)
    for name in ("NUMPY_ZIG_R", "NUMPY_ZIG_INV_R"):
        m = re.search(r"comptime %s: Float64 = ([0-9.eE+-]+)" % name, text)
        if not m:
            raise Disagree("%s: no constant %s" % (PCG_FILE, name))
        found[name] = float(m.group(1))
    return found


# ---------------------------------------------------------------- the stream, as the Mojo file computes it

def seed_state(seed, c):
    words = [0] if seed == 0 else []
    n = seed
    while n > 0:
        words.append(n & MASK32)
        n >>= 32
    hc = [c["_INIT_A"]]
    xs = c["_XSHIFT"]

    def hashmix(v):
        v = (v ^ hc[0]) & MASK32
        hc[0] = (hc[0] * c["_MULT_A"]) & MASK32
        v = (v * hc[0]) & MASK32
        return v ^ (v >> xs)

    def mix(x, y):
        r = (c["_MIX_MULT_L"] * x - c["_MIX_MULT_R"] * y) & MASK32
        return r ^ (r >> xs)

    pool = [hashmix(words[i] if i < len(words) else 0) for i in range(4)]
    for s in range(4):
        for d in range(4):
            if s != d:
                pool[d] = mix(pool[d], hashmix(pool[s]))
    for s in range(4, len(words)):
        for d in range(4):
            pool[d] = mix(pool[d], hashmix(words[s]))
    out, hb = [], c["_INIT_B"]
    for i in range(8):
        v = pool[i % 4] ^ hb
        hb = (hb * c["_MULT_B"]) & MASK32
        v = (v * hb) & MASK32
        out.append(v ^ (v >> xs))
    return [out[2 * k] | (out[2 * k + 1] << 32) for k in range(4)]


class Stream:
    def __init__(self, seed, c):
        val = seed_state(seed, c)
        self.mult = (c["_MULT_HI"] << 64) | c["_MULT_LO"]
        self.inc = ((((val[2] << 64) | val[3]) << 1) | 1) & ((1 << 128) - 1)
        self.state = 0
        self._step()
        self.state = (self.state + ((val[0] << 64) | val[1])) & ((1 << 128) - 1)
        self._step()
        self.has32 = False
        self.u32 = 0

    def _step(self):
        self.state = (self.state * self.mult + self.inc) & ((1 << 128) - 1)

    def next64(self):
        self._step()
        hi, lo = self.state >> 64, self.state & MASK64
        v, rot = hi ^ lo, hi >> 58
        return ((v >> rot) | (v << ((64 - rot) & 63))) & MASK64

    def next32(self):
        if self.has32:
            self.has32 = False
            return self.u32
        n = self.next64()
        self.has32, self.u32 = True, n >> 32
        return n & MASK32

    def next_double(self):
        return (self.next64() >> 11) * (1.0 / 9007199254740992.0)

    def normal(self, t, c):
        ki, wi, fi = t
        while True:
            r = self.next64()
            idx = r & 0xFF
            r >>= 8
            sign = r & 1
            rabs = (r >> 1) & 0x000FFFFFFFFFFFFF
            x = rabs * wi[idx]
            if sign:
                x = -x
            if rabs < ki[idx]:
                return x
            if idx == 0:
                while True:
                    xx = -c["NUMPY_ZIG_INV_R"] * math.log1p(-self.next_double())
                    yy = -math.log1p(-self.next_double())
                    if yy + yy > xx * xx:
                        return -(c["NUMPY_ZIG_R"] + xx) if (rabs >> 8) & 1 else c["NUMPY_ZIG_R"] + xx
            elif (fi[idx - 1] - fi[idx]) * self.next_double() + fi[idx] < math.exp(-0.5 * x * x):
                return x

    def bounded(self, rng):
        if rng == 0:
            return 0
        if rng <= MASK32:
            if rng == MASK32:
                return self.next32()
            excl = rng + 1
            m = self.next32() * excl
            left = m & MASK32
            if left < excl:
                th = (MASK32 - rng) % excl
                while left < th:
                    m = self.next32() * excl
                    left = m & MASK32
            return m >> 32
        if rng == MASK64:
            return self.next64()
        excl = rng + 1
        m = self.next64() * excl
        if m & MASK64 < excl:
            th = (MASK64 - rng) % excl
            while m & MASK64 < th:
                m = self.next64() * excl
        return m >> 64


# ---------------------------------------------------------------- the tables, read out of NumPy's binary

def _binaries():
    import numpy.random._generator as gen
    here = Path(gen.__file__).parent
    # every binary of numpy.random: which one holds the tables depends on the build (the static npyrandom library is
    # linked into several extension modules)
    files = [Path(gen.__file__)] + sorted(here.glob("lib/*npyrandom*")) + sorted(here.glob("_common*"))
    files += [f for f in sorted(here.glob("*.so")) + sorted(here.glob("*.pyd")) + sorted(here.glob("*.dylib"))
              if f not in files]
    return [f for f in files if f.is_file()]


def read_tables(c):
    r = c["NUMPY_ZIG_R"]
    tail = math.exp(-0.5 * r * r)
    for path in _binaries():
        data = path.read_bytes()
        for align in range(8):
            n = (len(data) - align) // 8
            f = np.frombuffer(data, dtype="<f8", count=n, offset=align)
            u = np.frombuffer(data, dtype="<u8", count=n, offset=align)
            wi = fi = ki = None
            with np.errstate(all="ignore"):
                for k in np.flatnonzero(np.abs(f * TWO52 - r) <= 1e-12 * r):  # the last weight is r / 2**52 to the last bit or one off
                    if k >= 255:
                        cand = f[k - 255:k + 1]
                        body = cand[1:]
                        if np.all(body > 0) and np.all(np.diff(body) > 0) and cand[0] > cand[255]:
                            wi = [float(v) for v in cand]
                            break
                for k in np.flatnonzero(f == 1.0):
                    if k + 255 < n:
                        cand = f[k:k + 256]
                        if np.all(np.diff(cand) < 0) and abs(cand[255] - tail) <= 1e-12 * tail:
                            fi = [float(v) for v in cand]
                            break
            if wi is not None:
                want0 = wi[255] / wi[0] * TWO52
                for k in np.flatnonzero(u == 0):
                    if 1 <= k < n - 254:
                        cand = u[k - 1:k + 255]
                        # (the acceptance thresholds: 52-bit words, the second is 0; they are NOT monotone over the whole table)
                        if abs(float(cand[0]) - want0) <= 1e-6 * want0 and int(cand[1]) == 0 and int(cand.max()) < 2 ** 52:
                            ki = [int(v) for v in cand]
                            break
            if wi and fi and ki:
                return (ki, wi, fi), str(path)
    raise Disagree("the ziggurat tables were not found in %s" % ", ".join(str(p) for p in _binaries()))


# ---------------------------------------------------------------- the proofs (one process per seed)

def prove_seed(job):
    seed, tables, c = job
    raw = np.random.PCG64(seed).random_raw(64)
    s = Stream(seed, c)
    for i, want in enumerate(raw.tolist()):
        got = s.next64()
        if got != want:
            return "seed %d: raw word %d is %#x, NumPy's %#x (SeedSequence / PCG64)" % (seed, i, got, want)
    want = np.random.default_rng(seed).standard_normal(DRAWS)
    s = Stream(seed, c)
    got = np.array([s.normal(tables, c) for _ in range(DRAWS)])
    if got.tobytes() != want.tobytes():
        k = int(np.flatnonzero(got.view(np.uint64) != want.view(np.uint64))[0])
        return "seed %d: normal %d is %r, NumPy's %r (the ziggurat)" % (seed, k, got[k], want[k])
    # interleaved: normals, integers of several ranges, normals again (the 32-bit stash shared by integers)
    g = np.random.default_rng(seed)
    s = Stream(seed, c)
    plan = [("n", 7), ("i", 3, 11), ("i", 7, 5), ("n", 3), ("i", 1000, 9), ("i", 2 ** 33, 4), ("i", 2, 13),
            ("n", 5)]
    for step in plan:
        if step[0] == "n":
            w = g.standard_normal(step[1])
            h = np.array([s.normal(tables, c) for _ in range(step[1])])
            if w.tobytes() != h.tobytes():
                return "seed %d: interleaved normals differ at %r" % (seed, step)
        else:
            w = g.integers(0, step[1], step[2]).tolist()
            h = [s.bounded(step[1] - 1) for _ in range(step[2])]
            if w != h:
                return "seed %d: integers(0, %d) gave %r, NumPy's %r" % (seed, step[1], h, w)
    return None


def workers():
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    cap = os.environ.get("MOJOLEARN_TEST_WORKERS", "").strip()
    return max(1, min(n, int(cap) if cap.isdigit() and int(cap) > 0 else n, len(SEEDS)))


def prove(tables, c):
    jobs = [(seed, tables, c) for seed in SEEDS]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers()) as pool:
        for why in pool.map(prove_seed, jobs):
            if why:
                raise Disagree(why)


# ---------------------------------------------------------------- the shipped recipes (core/recipe_examples.mojo)

def mojo_examples():
    """The shipped recipes of core/recipe_examples.mojo: name -> the parsed JSON text."""
    text = EXAMPLES_FILE.read_text()
    found = {}
    for m in re.finditer(r'if name == "([^"]+)":\n\s*return String\("(.*)"\)\n', text):
        raw = m.group(2).encode().decode("unicode_escape")
        found[m.group(1)] = json.loads(raw)
    return found


# ---------------------------------------------------------------- the files

def tables_text(tables, source):
    ki, wi, fi = tables

    def words(values):
        rows = []
        for i in range(0, len(values), 4):
            rows.append("        " + ", ".join("UInt64(0x%016X)" % v for v in values[i:i + 4]) + ",")
        return "\n".join(rows)

    bits = lambda xs: [struct.unpack("<Q", struct.pack("<d", x))[0] for x in xs]  # noqa: E731
    return ('# SPDX-License-Identifier: Apache-2.0\n'
            '# GENERATED by tools/ops/gen_numpy_ziggurat.py from NumPy %s (%s); do not edit.\n'
            '"""NumPy\'s ziggurat tables (ziggurat_constants.h ki_double, wi_double, fi_double) as words, read out of the\n'
            'installed NumPy and proved by drawing against Generator.standard_normal (the tool\'s module note). Read once\n'
            'per stream by randstreams/numpy_pcg64.mojo NumpyRng."""\n\n\n'
            'def numpy_zig_ki() -> List[UInt64]:\n    var t: List[UInt64] = [\n%s\n    ]\n    return t^\n\n\n'
            'def numpy_zig_wi_bits() -> List[UInt64]:\n    var t: List[UInt64] = [\n%s\n    ]\n    return t^\n\n\n'
            'def numpy_zig_fi_bits() -> List[UInt64]:\n    var t: List[UInt64] = [\n%s\n    ]\n    return t^\n'
            % (np.__version__, Path(source).name, words(ki), words(bits(wi)), words(bits(fi))))


def stored_datas():
    """[(recipe name, data_sha256)] as stored in EXPECTED_FILE (old-python-tools, 2026-12-08: they were computed from
    the old package's bindings/mojolearn/_verify_recipe.py, which no tool runs any more; the stored values are the
    fixture, carried over unchanged, and each must name a shipped recipe of core/recipe_examples.mojo)."""
    if not EXPECTED_FILE.exists():
        raise Disagree("%s is missing: its recipe data_sha256 values are a stored fixture, never regenerated from the "
                       "old package" % EXPECTED_FILE.relative_to(SRC))
    text = EXPECTED_FILE.read_text()
    lists = {}
    for fn in ("expected_data_names", "expected_data_sha256"):
        m = re.search(r"def %s\(\) -> List\[String\]:\n\s*var t: List\[String\] = \[(.*)\]\n" % fn, text)
        if not m:
            raise Disagree("%s has no %s list" % (EXPECTED_FILE.relative_to(SRC), fn))
        lists[fn] = re.findall(r'String\("([^"]*)"\)', m.group(1))
    names, shas = lists["expected_data_names"], lists["expected_data_sha256"]
    if len(names) != len(shas):
        raise Disagree("%s: %d recipe names, %d data_sha256" % (EXPECTED_FILE.relative_to(SRC), len(names), len(shas)))
    return list(zip(names, shas))


def expected_text(c, tables):
    raws = []
    for seed in (0, 1, 12345, 2 ** 40 + 7):
        raws.append((seed, np.random.PCG64(seed).random_raw(4).tolist()))
    normals = np.random.default_rng(0).standard_normal(8).view(np.uint64).tolist()
    ints = np.random.default_rng(3).integers(0, 5, 12).tolist()
    datas = stored_datas()
    lines = ['# SPDX-License-Identifier: Apache-2.0',
             '# GENERATED by tools/ops/gen_numpy_ziggurat.py from NumPy %s; do not edit.' % np.__version__,
             '"""NumPy\'s answers for checks/native_tests/recipe_data_numpy.mojo: PCG64(seed).random_raw(4), the bits of',
             'default_rng(0).standard_normal(8), default_rng(3).integers(0, 5, 12), and the data_sha256 of every built-in',
             'generator recipe of bindings/mojolearn/_verify_recipe.py EXAMPLES (its own generate and data_sha256)."""',
             '', '']
    lines.append('def expected_raw_seeds() -> List[UInt64]:')
    lines.append('    var t: List[UInt64] = [%s]' % ", ".join("UInt64(%d)" % s for s, _ in raws))
    lines.append('    return t^')
    lines += ['', '']
    lines.append('def expected_raw_words() -> List[UInt64]:')
    lines.append('    var t: List[UInt64] = [%s]' % ", ".join("UInt64(0x%016X)" % w for _, ws in raws for w in ws))
    lines.append('    return t^')
    lines += ['', '']
    lines.append('def expected_normal_bits() -> List[UInt64]:')
    lines.append('    var t: List[UInt64] = [%s]' % ", ".join("UInt64(0x%016X)" % w for w in normals))
    lines.append('    return t^')
    lines += ['', '']
    lines.append('def expected_integers() -> List[Int]:')
    lines.append('    var t: List[Int] = [%s]' % ", ".join(str(v) for v in ints))
    lines.append('    return t^')
    lines += ['', '']
    lines.append('def expected_data_names() -> List[String]:')
    lines.append('    var t: List[String] = [%s]' % ", ".join('String("%s")' % n for n, _ in datas))
    lines.append('    return t^')
    lines += ['', '']
    lines.append('def expected_data_sha256() -> List[String]:')
    lines.append('    var t: List[String] = [%s]' % ", ".join('String("%s")' % h for _, h in datas))
    lines.append('    return t^')
    lines.append('')
    # every stored data hash names a shipped generator recipe of the core (core/recipe_examples.mojo is the reference
    # now; the old package's EXAMPLES comparison went with it)
    have = mojo_examples()
    for name, _ in datas:
        if name not in have:
            raise Disagree("core/recipe_examples.mojo has no shipped recipe %r (a stored data_sha256 names it)" % name)
        if "generator" not in (have[name].get("data") or {}):
            raise Disagree("core/recipe_examples.mojo's %r is not a generator recipe" % name)
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="rc 1 when a written file differs")
    args = ap.parse_args(argv)
    try:
        c = mojo_constants()
        tables, source = read_tables(c)
        prove(tables, c)
        texts = {TABLES_FILE: tables_text(tables, source), EXPECTED_FILE: expected_text(c, tables)}
    except Disagree as e:
        print("gen_numpy_ziggurat: DISAGREE: %s" % e, file=sys.stderr)
        return 2
    stale = [p for p, t in texts.items() if not p.exists() or p.read_text() != t]
    if args.check:
        for p in stale:
            print("gen_numpy_ziggurat: stale %s" % p.relative_to(SRC))
        return 1 if stale else 0
    for p, t in texts.items():
        p.write_text(t)
    print("gen_numpy_ziggurat: proved on %d seeds x %d normals (NumPy %s, %s); wrote %s" % (
        len(SEEDS), DRAWS, np.__version__, Path(source).name, ", ".join(str(p.relative_to(SRC)) for p in texts)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
