#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE ORACLE FIXTURE FORMAT, version 1 (lane oracle-framework, 2026-12-04): the writer every generator under
tools/oracle/ uses. The one reader is checks/native_tests/oracle_fixture.mojo; the two must change together.

What a fixture is. A reference library (SciPy, scikit-learn, ...) is called ONCE, offline, by a generator under
tools/oracle/ (a testing tool: it never runs inside a test or the product, and nothing of it is imported by either).
The generator writes the inputs, the expected outputs, the tolerance with its reason, the library's name and exact
version and the call it made into a text file under checks/oracle_fixtures/<family>/<endpoint>.oracle. The Mojo
native check of the family reads the file, calls the public endpoint's native entry (the RUN its door hands the
admitted words to) and compares. Regeneration is a deliberate command (`--write`); a generator run without it only
reports whether the files on disk differ from what it would write, so the pinned expectations never move by accident.

Why text, and why bit patterns. The file is reviewed in a diff, so it is lines of words; the values are exact, so
they are bit patterns written as decimal integers (a float32 input as its uint32 word, a float64 expectation as its
int64 word), which the Mojo reader turns back with one `Int(...)` and one `bitcast`, no decimal float parsing.

Grammar (one record per line, tokens separated by single spaces; blank lines and lines starting with '#' are
skipped):

    oracle 1                                   the format version (the reader refuses any other)
    family <family>                            e.g. astro
    endpoint <public name>                     e.g. mojolearn.astro.geodetic2ecef
    reference <free text>                      the library, its exact version and the function called
    call <free text>                           the public call the fixture stands for
    regenerate <free text>                     the command that rewrites the file
    case <name>                                starts a case
      items <n>                                the item (or feature) count of the native call
      op <NAME>                                the native operation, by the family's constant name
      word <NAME> <int>                        one integer word of the call, by the family's constant name
      float <NAME> <int64 bits>                one float64 word of the call
      in <count> <stride> <u32 word> ...       one input slot: count float32 words, the per-item stride (0 =
                                               broadcast), then the words
      in64 <count> <stride> <int64 bits> ...   one float64 input slot (an operand the door admits as float64)
      out <count> <stride> <mode> <rtol bits> <atol bits> <int64 bits> ...
                                               one output slot: count values, its stride, the comparison mode
                                               (plain, quat, angle_rad, angle_deg), the tolerances as float64
                                               bits, then the expected float64 values (bits)
      outslot <count> <stride>                 an output slot whose values are not compared (a refusal case still
                                               names every slot of the operation)
      why <free text>                          the reason for the case's tolerances (required when it has outputs)
      refuse <free text>                       the native entry must raise an error containing this text
    end                                        closes the case

A cell passes when |got - want| <= atol + rtol * |want|; NaN passes only against NaN, an infinity only against the
same infinity. `quat` compares a width-4 item up to its sign (q and -q are one rotation); `angle_rad` / `angle_deg`
compare modulo 2 pi / 360.
"""
import hashlib
import math
import pathlib
import struct
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
# src/ is the Mojo import root (2026-12-09): the fixtures sit under it; printed paths are import-root-relative.
SRC = ROOT / "src"
FIXTURES = SRC / "checks" / "oracle_fixtures"
VERSION = 1
MODES = ("plain", "quat", "angle_rad", "angle_deg")


def f32_word(v):
    """The uint32 word of v rounded to float32."""
    return struct.unpack("<I", struct.pack("<f", float(np.float32(v))))[0]


def f64_bits(v):
    """The int64 word of the float64 v (NaN canonical)."""
    v = float(v)
    if math.isnan(v):
        v = float("nan")
    return struct.unpack("<q", struct.pack("<d", v))[0]


def f32(values):
    """values rounded to float32 (the words the door hands the native entry), as a float64 array of them."""
    return np.asarray(values, dtype=np.float32).astype(np.float64)


class Case:
    def __init__(self, name):
        self.name = name
        self.lines = []
        self.has_out = False
        self.has_why = False
        self.has_refuse = False

    def items(self, n):
        self.lines.append(f"items {int(n)}")
        return self

    def op(self, name):
        self.lines.append(f"op {name}")
        return self

    def word(self, name, value):
        self.lines.append(f"word {name} {int(value)}")
        return self

    def float(self, name, value):
        self.lines.append(f"float {name} {f64_bits(value)}")
        return self

    def input(self, values, stride):
        flat = np.asarray(values, dtype=np.float32).ravel()
        if flat.size == 0:
            raise ValueError(f"{self.name}: an input slot holds at least one word")
        words = " ".join(str(f32_word(v)) for v in flat)
        self.lines.append(f"in {flat.size} {int(stride)} {words}")
        return self

    def input64(self, values, stride):
        flat = np.asarray(values, dtype=np.float64).ravel()
        if flat.size == 0:
            raise ValueError(f"{self.name}: an input slot holds at least one word")
        self.lines.append(f"in64 {flat.size} {int(stride)} " + " ".join(str(f64_bits(v)) for v in flat))
        return self

    def output(self, want, stride, rtol, atol, mode="plain"):
        if mode not in MODES:
            raise ValueError(mode)
        flat = np.asarray(want, dtype=np.float64).ravel()
        bits = " ".join(str(f64_bits(v)) for v in flat)
        self.lines.append(f"out {flat.size} {int(stride)} {mode} {f64_bits(rtol)} {f64_bits(atol)} {bits}")
        self.has_out = True
        return self

    def outslot(self, count, stride):
        self.lines.append(f"outslot {int(count)} {int(stride)}")
        return self

    def why(self, text):
        self.lines.append("why " + " ".join(str(text).split()))
        self.has_why = True
        return self

    def refuse(self, text):
        self.lines.append("refuse " + " ".join(str(text).split()))
        self.has_refuse = True
        return self

    def text(self):
        if self.has_out and not self.has_why:
            raise ValueError(f"case {self.name}: outputs need a `why` (the tolerance's reason)")
        if self.has_out == self.has_refuse:
            raise ValueError(f"case {self.name}: a case has outputs or a refusal, not both or neither")
        return "\n".join([f"case {self.name}"] + self.lines + ["end"])


class Fixture:
    """One endpoint's file: header lines and cases."""

    def __init__(self, family, endpoint, reference, call, regenerate):
        self.family = family
        self.endpoint = endpoint
        self.head = [f"oracle {VERSION}", f"family {family}", f"endpoint {endpoint}",
                     "reference " + " ".join(reference.split()), "call " + " ".join(call.split()),
                     "regenerate " + " ".join(regenerate.split())]
        self.cases = []

    def case(self, name):
        if any(c.name == name for c in self.cases):
            raise ValueError(f"{self.endpoint}: duplicate case {name}")
        c = Case(name)
        self.cases.append(c)
        return c

    def path(self):
        return FIXTURES / self.family / (self.endpoint.rsplit(".", 1)[-1] + ".oracle")

    def text(self):
        body = ["# GENERATED by tools/oracle (" + self.family + "). Do not edit: rerun the `regenerate` command."]
        body += self.head
        for c in self.cases:
            body.append(c.text())
        return "\n".join(body) + "\n"


def write_family(family, fixtures, write):
    """Compare (or with `write`, rewrite) the family's files and its INDEX (one file name per line, the order the
    Mojo check runs them). Returns the number of files that differ; files of the family that no generator wrote
    are listed and, with `write`, removed."""
    root = FIXTURES / family
    texts = {f.path(): f.text() for f in fixtures}
    index = "".join(p.name + "\n" for p in sorted(texts))
    texts[root / "INDEX"] = index
    differ = 0
    for path, text in sorted(texts.items()):
        old = path.read_text() if path.exists() else None
        if old != text:
            differ += 1
            print(f"{'WROTE' if write else 'DIFFERS'} {path.relative_to(SRC)}")
            if write:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text)
    if root.exists():
        for stale in sorted(set(root.iterdir()) - set(texts)):
            differ += 1
            print(f"{'REMOVED' if write else 'STALE'} {stale.relative_to(SRC)}")
            if write:
                stale.unlink()
    total = sum(len(f.cases) for f in fixtures)
    digest = hashlib.sha256("".join(t for _, t in sorted(texts.items())).encode()).hexdigest()[:16]
    print(f"ORACLE family={family} files={len(fixtures)} cases={total} differ={differ} sha={digest}"
          f" mode={'write' if write else 'check'}")
    return differ


def main_args(argv):
    write = "--write" in argv
    unknown = [a for a in argv if a != "--write"]
    if unknown:
        sys.exit(f"usage: {sys.argv[0]} [--write]   (unknown {unknown})")
    return write
