#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""AN INDEPENDENT ORACLE FOR THE `bpe-trainer` LANE (2026-09-16; held against the C library 2026-12-08).

    pixi run check-bpe-trainer-oracle
    python3 tools/bpe_trainer_oracle_check.py [--only ARM[,ARM]]

WHY THIS FILE EXISTS. The oracle/applicability audit found four lanes a
release record runs whose passing cell is compared against
nothing but a previous hash of the same code. `bpe-trainer` is one of them:
every column of a release record computes the same vocabulary, so a
cross-column diff cannot see a defect that was present when the reference
hash was recorded.

WHAT THIS IS. A byte-level BPE trainer and a GPT-2 pre-tokenizer written HERE
from the algorithm's definition, by a different route from the product's at
every step where a route was available, and held against the PRODUCT through
the shipped adapter over the C library (`mojolearn_capi`):
`mojolearn_capi.tokenizer.BpeVocabularyTrainer(...).train(documents)` (its
TrainedBpeVocabulary: tokens, merges, n_ties_broken, render_ranks,
render_tokenizer_json) and `mojolearn_capi.models.tokenizer.pretokenize(doc,
"gpt2")`. It runs on whichever library the adapter loads (MOJOLEARN_LIB_NAME,
python_capi/README.md), so the same file holds the CPU column and each GPU
column to the same reference. Nothing here imports the old Python package.

THE PLACES THE REFERENCE TAKES ITS OWN ROUTE

  * pre-tokens are kept ONE ENTRY PER OCCURRENCE, ungrouped and unsorted, so
    nothing depends on grouping pre-tokens by count;
  * selection materializes every qualifying pair, takes the top count with
    `max`, sorts the pairs AT that count and takes the first: the tie-break
    is an explicit sort of the tied set, not a scan order;
  * UTF-8 is decoded by CPython's own strict decoder over each 1..4 byte
    candidate, and White_Space is derived from `unicodedata` (Zs, Zl, Zp,
    U+0009..U+000D, U+0085) rather than a range list;
  * the emitted artifacts are PARSED (`json.loads`, the ranks file split by
    line) and read back against the reference, so a well-formed artifact
    with a wrong merge list is seen.

WHAT THIS ORACLE CAN CATCH

  * a tie-break that is not the stated total order (highest count, then the
    smallest `(left_id, right_id)`), in either direction, and a tie-break
    that is never reached (arm TIES refuses when the lane's corpus produces
    zero ties, because an oracle for a rule that is never reached is inert);
  * a merge applied overlapping instead of left to right non-overlapping;
  * a pair counted non-overlapping instead of overlapping;
  * a `min_frequency` that is off by one, or applied to the wrong quantity;
  * a vocabulary that stops one merge early or late;
  * a pre-token boundary that differs from the GPT-2 pattern, including the
    `\\s+(?!\\S)` backtrack and the ` ?\\p{L}++` leading space;
  * a `tokenizer.json` whose vocab or merges disagree with the ranks file
    beside it, that is not parseable JSON, or whose Split pattern is not the
    GPT-2 spelling the product names.

WHAT IT CANNOT CATCH

  * a defect in the GPT-2 PATTERN ITSELF: the reference is written from the
    same pattern text (`PAT_STR` below);
  * a corpus this file never trains on;
  * the byte-to-unicode spelling table, which this file states once
    (`byte_to_char`) and the format fixes.

NO SABOTAGE ARM (2026-12-08). The tie-break negative control is the
patch tokenizer/sabotage/coverage_bpe_merge_ties_cpu.patch, listed in coverage_sabotage.tsv;
its run-time environment arm is gone, and the adapter's library selection
(MOJOLEARN_LIB_NAME: `mojolearn_core` or `mojolearn_core_<target>_<mode>`)
cannot name a sabotage build. The old `--sabotage-expected` arm ran the old
package's host binding and switched the old Python reference file; both are
gone, so the arm is dropped rather than left unable to fail. Arm TIES below is
what still shows the tie-break is reached on the lane's corpus.

PARALLEL PLAN. The reference trainings (one per corpus and tie direction) are
independent pure-Python units and run across a process pool sized from the
host's cores. The product calls run in this process through the one library
the adapter loaded; each corpus is trained once and every arm reads that one
result.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import json
import os
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python_capi"))


def _fixture_x(kind):
    """X of the lane's fixture `kind` ("base" or "ties"), 20000 x 16 float32 of seed 0: the rule of the old
    tools/identity_break.py `fixture` (deleted with the old Python verify; at 838ad63a2e), written here so the
    oracle reads no deleted tool. Test data only."""
    import numpy as np
    rng = np.random.default_rng(0)
    if kind == "base":
        return rng.standard_normal((20000, 16)).astype(np.float32)
    if kind == "ties":
        return rng.integers(0, 6, size=(20000, 16)).astype(np.float32)
    raise ValueError(kind)


# --------------------------------------------------------------------------
# the format facts and the test corpora (test data, stated here)
# --------------------------------------------------------------------------

ENDOFTEXT = "<|endoftext|>"
PAT_STR = "'(?:[sdmt]|ll|ve|re)| ?\\p{L}++| ?\\p{N}++| ?[^\\s\\p{L}\\p{N}]++|\\s++$|\\s+(?!\\S)|\\s"
PATTERN_NAME = "gpt2"
TIE_BREAK = "highest count, then smallest (left_id, right_id)"


def byte_to_char():
    """Byte -> the codepoint the GPT-2 format spells it with. The printable
    Latin-1 runs are fixed points; the other 68 bytes take U+0100 upward in
    byte order."""
    fixed = set(range(0x21, 0x7F)) | set(range(0xA1, 0xAD)) | set(range(0xAE, 0x100))
    out, extra = {}, 256
    for b in range(256):
        if b in fixed:
            out[b] = chr(b)
        else:
            out[b] = chr(extra)
            extra += 1
    return out


_B2C = byte_to_char()


def spell(token):
    """A token's bytes in the format's printable spelling."""
    return "".join(_B2C[b] for b in token)


_SYLLABLES = ("ka", "lo", "mi", "ne", "ru", "sa", "to", "vi", "ze", "qu",
              "an", "el", "in", "on", "ul", "st", "tr", "ch", "sh", "or")


def _lcg(seed):
    state = seed
    while True:
        state = (state * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        yield state >> 33


def synthetic_corpus(n_words=600, seed=20260916):
    """A deterministic synthetic corpus from an integer recurrence: reproducible
    anywhere, and no third-party text ships in this tree."""
    rng = _lcg(seed)
    out = []
    for _ in range(n_words):
        n_syllables = 1 + next(rng) % 3
        word = "".join(_SYLLABLES[next(rng) % len(_SYLLABLES)] for _ in range(n_syllables))
        if next(rng) % 7 == 0:
            word = word.capitalize()
        if next(rng) % 11 == 0:
            word += "'s"
        if next(rng) % 5 == 0:
            word += str(next(rng) % 100)
        out.append((" " if next(rng) % 2 else "") + word)
    fixed = ("\n", " café", " zürn", " 中文", " ١٢٣",
             " €", "...", "!!", " (x)", "\n\n", "   ")
    for k, text in enumerate(fixed):
        out += [text] * (3 + k % 4)
    return "".join(out).encode("utf-8")


def ties_corpus():
    """A corpus ENGINEERED TO PRODUCE TIES: every two-letter word occurs the
    same number of times, so their pairs reach the top count together and only
    the stated total order can settle the winner."""
    words = ("ab", "cd", "ef", "gh", "ij", "kl", "mn", "op", "qr", "st",
             "uv", "wx", "yz", "ba", "dc", "fe", "hg", "ji")
    out = []
    for _ in range(4):
        for w in words:
            out.append(" " + w)
    return "".join(out).encode("utf-8")


# --------------------------------------------------------------------------
# the reference pre-tokenizer, written from the pattern
# --------------------------------------------------------------------------
# The alternation is ordered and every quantifier is possessive, so a match at
# a position is the FIRST alternative that matches anything there, taken as
# long as it will go, with one exception: `\s+(?!\S)` is not possessive and
# backtracks, which is the rule that leaves the last space of a run to the
# word that follows it.

def _decode(data, i):
    """`(codepoint, width)` for well-formed UTF-8 at `i`, else `(-1, 1)`.

    The route is CPython's own strict decoder, which rejects overlongs,
    surrogates and everything above U+10FFFF without a table here.
    """
    n = len(data)
    for width in (1, 2, 3, 4):
        if i + width > n:
            break
        try:
            text = bytes(data[i:i + width]).decode("utf-8")
        except UnicodeDecodeError:
            continue
        if len(text) == 1:
            return ord(text), width
    return -1, 1


def _white_space(cp):
    """The Unicode White_Space property, from its definition rather than a
    range list: the separator categories plus the five C0 controls and NEL."""
    if 0x09 <= cp <= 0x0D or cp == 0x85:
        return True
    return unicodedata.category(chr(cp)) in ("Zs", "Zl", "Zp")


def _cls(cp):
    """`L`, `N`, `S` or `O`, the four classes the pattern distinguishes."""
    category = unicodedata.category(chr(cp))
    if category[0] == "L":
        return "L"
    if category[0] == "N":
        return "N"
    return "S" if _white_space(cp) else "O"


def _run(data, start, want):
    """The end of the maximal run of class `want` beginning at `start`."""
    at = start
    while at < len(data):
        cp, width = _decode(data, at)
        if cp < 0 or _cls(cp) != want:
            break
        at += width
    return at


def ref_pretoken_end(data, i):
    """Where the pre-token beginning at byte `i` ends."""
    tail = bytes(data[i + 1:i + 3])
    if data[i] == 0x27:                                  # "'"
        if tail[:1] in (b"s", b"d", b"m", b"t"):
            return i + 2
        if len(tail) == 2 and tail in (b"ll", b"ve", b"re"):
            return i + 3
    for want in ("L", "N", "O"):
        # ` ?` before the class run: one leading space, never two.
        start = i + 1 if (data[i] == 0x20 and i + 1 < len(data)) else i
        end = _run(data, start, want)
        if end > start:
            return end
    space_end = _run(data, i, "S")
    if space_end > i:
        if space_end == len(data):
            return space_end                             # `\s++$`
        # `\s+(?!\S)`: the greedy run backtracks until the next character is
        # itself a space, which is the run minus its LAST space. When the run
        # is one character long there is nothing left to match and the final
        # bare `\s` takes exactly one.
        last, at = i, i
        while at < space_end:
            last = at
            at += _decode(data, at)[1]
        return last if last > i else i + _decode(data, i)[1]
    return i + 1                                         # an undecodable byte


def ref_pretokens(doc):
    """`doc` as a list of pre-token byte strings, in arrival order."""
    out, at = [], 0
    while at < len(doc):
        end = ref_pretoken_end(doc, at)
        assert end > at, f"reference pre-tokenizer stalled at byte {at}"
        out.append(bytes(doc[at:end]))
        at = end
    return out


# --------------------------------------------------------------------------
# the reference trainer, written from the algorithm
# --------------------------------------------------------------------------

def ref_apply(word, left, right, new):
    """One sequence rewritten LEFT TO RIGHT, NON-OVERLAPPING."""
    out, at, n = [], 0, len(word)
    while at < n:
        if at + 1 < n and word[at] == left and word[at + 1] == right:
            out.append(new)
            at += 2
        else:
            out.append(word[at])
            at += 1
    return tuple(out)


def ref_train(documents, vocab_size=512, min_frequency=2, tie="low"):
    """Byte-level BPE from the definition. Returns `(tokens, merges, n_ties)`.

    `words` holds ONE ENTRY PER PRE-TOKEN OCCURRENCE and is never grouped or
    sorted, so nothing here depends on a grouping the product may use.
    """
    words = [tuple(piece) for doc in documents for piece in ref_pretokens(doc)]
    tokens = [bytes([b]) for b in range(256)]
    merges, n_ties = [], 0
    while len(tokens) < vocab_size:
        counts = collections.Counter()
        for word in words:
            counts.update(zip(word, word[1:]))
        qualifying = [(count, pair) for pair, count in counts.items()
                      if count >= min_frequency]
        if not qualifying:
            break
        top = max(count for count, _ in qualifying)
        at_top = sorted(pair for count, pair in qualifying if count == top)
        if len(at_top) > 1:
            n_ties += 1
        left, right = at_top[-1] if tie == "high" else at_top[0]
        new = len(tokens)
        tokens.append(tokens[left] + tokens[right])
        merges.append((left, right, new))
        words = [ref_apply(word, left, right, new) for word in words]
    return tokens, merges, n_ties


def _ref_unit(args):
    """One reference training (a process-pool unit)."""
    documents, vocab_size, min_frequency, tie = args
    return ref_train(documents, vocab_size, min_frequency, tie)


def reference_trainings(cases):
    """`{(name, tie): (tokens, merges, n_ties)}` for every corpus and both tie
    directions, across the host's cores."""
    units = [(name, tie, (documents, vocab_size, min_frequency, tie))
             for name, documents, vocab_size, min_frequency in cases
             for tie in ("low", "high")]
    workers = max(1, min(len(units), os.cpu_count() or 1))
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_ref_unit, [u[2] for u in units]))
    return {(name, tie): result for (name, tie, _), result in zip(units, results)}


# --------------------------------------------------------------------------
# the product, read once per corpus
# --------------------------------------------------------------------------

class Trained:
    """The product's vocabulary for one corpus, normalized to plain values."""

    def __init__(self, vocabulary):
        self.vocabulary = vocabulary
        self.tokens = [bytes(t) for t in vocabulary.tokens]
        self.merges = [tuple(int(v) for v in m) for m in vocabulary.merges]
        self.n_ties_broken = int(vocabulary.n_ties_broken)


def product_trainings(ml, cases):
    trainer = ml.tokenizer.BpeVocabularyTrainer
    return {name: Trained(trainer(vocab_size=vocab_size, min_frequency=min_frequency).train(documents))
            for name, documents, vocab_size, min_frequency in cases}


# --------------------------------------------------------------------------
# the report
# --------------------------------------------------------------------------

class Report:
    def __init__(self, out):
        self.out = out
        self.failures = []

    def ok(self, arm, message, detail=""):
        print(f"  ok    {arm}: {message}{detail}", file=self.out)

    def fail(self, arm, message, detail=""):
        print(f"  FAIL  {arm}: {message}{detail}", file=self.out)
        self.failures.append(f"{arm}: {message}")

    def same(self, arm, message, ours, theirs, show=None):
        """Hold two values together, PRINTING BOTH when they differ."""
        if ours == theirs:
            return self.ok(arm, message)
        shown = show(ours, theirs) if show else f"\n          ours = {ours!r}\n          ref  = {theirs!r}"
        self.fail(arm, message, shown)


def _first_difference(ours, theirs):
    """The first index at which two sequences differ, and both values."""
    for k in range(min(len(ours), len(theirs))):
        if ours[k] != theirs[k]:
            return k, ours[k], theirs[k]
    return min(len(ours), len(theirs)), None, None


def _show_tokens(ours, theirs):
    at, a, b = _first_difference(ours, theirs)
    lines = [f"\n          len ours={len(ours)} ref={len(theirs)}",
             f"\n          first difference at rank {at}"]
    if a is not None:
        lines.append(f"\n            ours = {a.hex()}  ({a!r})")
        lines.append(f"\n            ref  = {b.hex()}  ({b!r})")
    lo = max(0, at - 2)
    lines.append(f"\n          ranks {lo}..{at + 2}")
    for k in range(lo, min(at + 3, max(len(ours), len(theirs)))):
        o = ours[k].hex() if k < len(ours) else "-"
        r = theirs[k].hex() if k < len(theirs) else "-"
        lines.append(f"\n            [{k}] ours={o} ref={r}")
    return "".join(lines)


def _show_merges(ours, theirs):
    at, a, b = _first_difference(ours, theirs)
    return (f"\n          len ours={len(ours)} ref={len(theirs)}"
            f"\n          first difference at merge {at}"
            f"\n            ours = {a}"
            f"\n            ref  = {b}")


def _show_pieces(ours, theirs):
    at, a, b = _first_difference(ours, theirs)
    return (f"\n          count ours={len(ours)} ref={len(theirs)}"
            f"\n          first difference at pre-token {at}"
            f"\n            ours = {a!r}"
            f"\n            ref  = {b!r}")


# --------------------------------------------------------------------------
# the arms
# --------------------------------------------------------------------------

def corpora():
    """The corpora, the lane's own first.

    `lane` is the EXACT bytes the `bpe-trainer` lane trains on: the first
    4,096 bytes of the `base` fixture viewed as bytes. An oracle that ran on
    a different corpus would say nothing about the recorded cell.
    """
    X = _fixture_x("base")
    lane = memoryview(X.tobytes())[:4096].tobytes()
    ties = _fixture_x("ties")
    return [
        ("lane", [lane], 320, 2),
        ("ties-corpus", [ties_corpus()], 300, 2),
        ("synthetic", [synthetic_corpus()], 400, 2),
        ("synthetic-minfreq5", [synthetic_corpus()], 320, 5),
        ("ties-fixture-bytes", [memoryview(ties.tobytes())[:4096].tobytes()], 300, 2),
        ("multi-document", [ties_corpus(), synthetic_corpus(n_words=120)], 300, 2),
    ]


def _our_pieces(ml, doc):
    """The product's pre-tokens for ONE document, in arrival order."""
    bounds = [int(b) for b in ml.models.tokenizer.pretokenize(doc, PATTERN_NAME)]
    return [bytes(doc[a:b]) for a, b in zip(bounds, bounds[1:])]


def arm_pretokens(rep, ml, cases):
    """The product's pre-token cut against the reference's, per corpus."""
    for name, documents, _vocab, _freq in cases:
        ours = [piece for doc in documents for piece in _our_pieces(ml, doc)]
        theirs = [piece for doc in documents for piece in ref_pretokens(doc)]
        rep.same("PRETOKEN", f"{name}: the pre-token sequence agrees "
                             f"({len(theirs)} pre-tokens)", ours, theirs, _show_pieces)


def arm_train(rep, trained, refs, cases):
    """The vocabulary, the merge list and the tie counter, per corpus."""
    for name, _documents, _vocab_size, _min_frequency in cases:
        got = trained[name]
        tokens, merges, n_ties = refs[(name, "low")]
        rep.same("TRAIN", f"{name}: the {len(tokens)}-token vocabulary agrees",
                 got.tokens, tokens, _show_tokens)
        rep.same("TRAIN", f"{name}: the {len(merges)} merges agree in order",
                 got.merges, merges, _show_merges)
        rep.same("TRAIN", f"{name}: n_ties_broken agrees ({n_ties})",
                 got.n_ties_broken, n_ties)


def arm_ties(rep, trained, refs, cases):
    """EXPRESSIBILITY. The tie-break arm of this oracle is inert on a corpus
    that never produces a tie, so the lane's own corpus has to reach one."""
    for name, _documents, _vocab_size, _min_frequency in cases:
        n = trained[name].n_ties_broken
        if name in ("lane", "ties-corpus"):
            if n > 0:
                rep.ok("TIES", f"{name}: the tie-break is REACHED", f" ({n} selections were ties)")
            else:
                rep.fail("TIES", f"{name}: the tie-break is NEVER REACHED on this corpus, so "
                                 "every tie-break check here is inert", f" (n_ties_broken={n})")
        else:
            rep.ok("TIES", f"{name}: n_ties_broken={n}")
        # The OTHER end of the same total order must give a different
        # vocabulary wherever a tie was broken, and the same one where none
        # was. That is what makes "the tie-break is reached" a measurement
        # rather than a counter we trust.
        low, high = refs[(name, "low")][0], refs[(name, "high")][0]
        if n > 0:
            rep.same("TIES", f"{name}: reversing the tie-break moves the vocabulary",
                     high != low, True)
        else:
            rep.same("TIES", f"{name}: with no tie, reversing the tie-break moves nothing",
                     high, low, _show_tokens)


def arm_artifacts(rep, ml, trained, refs, cases):
    """The two emitted files, read back by a PARSER rather than regenerated."""
    for name, _documents, _vocab_size, _min_frequency in cases[:3]:
        vocabulary = trained[name].vocabulary
        tokens, merges, _ = refs[(name, "low")]

        ranks = {}
        for line in vocabulary.render_ranks().splitlines():
            rank, hexed = line.split("\t")
            ranks[int(rank)] = bytes.fromhex(hexed)
        rep.same("ARTIFACT", f"{name}: the ranks file parses back to the reference vocabulary",
                 [ranks[k] for k in sorted(ranks)], tokens, _show_tokens)
        rep.same("ARTIFACT", f"{name}: the ranks file numbers 0..n-1 with no gap",
                 sorted(ranks), list(range(len(tokens))))

        blob = json.loads(vocabulary.render_tokenizer_json())
        vocab = blob["model"]["vocab"]
        rep.same("ARTIFACT", f"{name}: tokenizer.json vocab agrees with the reference",
                 [t for t, _ in sorted(vocab.items(), key=lambda kv: kv[1])],
                 [spell(t) for t in tokens], _show_pieces)
        rep.same("ARTIFACT", f"{name}: tokenizer.json ids are 0..n-1",
                 sorted(vocab.values()), list(range(len(tokens))))
        rep.same("ARTIFACT", f"{name}: tokenizer.json merges agree with the reference",
                 [tuple(pair) for pair in blob["model"]["merges"]],
                 [(spell(tokens[a]), spell(tokens[b])) for a, b, _ in merges],
                 _show_merges)
        rep.same("ARTIFACT", f"{name}: <|endoftext|> is added at id len(vocab)",
                 (blob["added_tokens"][0]["id"], blob["added_tokens"][0]["content"]),
                 (len(tokens), ENDOFTEXT))
        regex = blob["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
        rep.same("ARTIFACT", f"{name}: the Split pre-tokenizer carries the GPT-2 pattern",
                 regex, PAT_STR)
        rep.same("ARTIFACT", f"{name}: the product names that pattern {PATTERN_NAME!r}",
                 ml.models.tokenizer.pattern_name(regex), PATTERN_NAME)


def arm_invariants(rep, trained, cases):
    """Facts the product must satisfy on its own, so a defect shared with the
    reference has one more thing to get past."""
    for name, _documents, vocab_size, _min_frequency in cases:
        tokens, merges = trained[name].tokens, trained[name].merges
        rep.same("INVARIANT", f"{name}: the first 256 tokens are the single bytes",
                 tokens[:256], [bytes([b]) for b in range(256)])
        rep.same("INVARIANT", f"{name}: no token occurs twice",
                 len(set(tokens)), len(tokens))
        rep.same("INVARIANT", f"{name}: the vocabulary never exceeds vocab_size",
                 len(tokens) <= vocab_size, True)
        bad = [(k, tokens[new], tokens[a] + tokens[b])
               for k, (a, b, new) in enumerate(merges)
               if tokens[new] != tokens[a] + tokens[b]]
        rep.same("INVARIANT", f"{name}: every merged token is its two parts joined",
                 bad, [])
        late = [(a, b, new) for a, b, new in merges if a >= new or b >= new]
        rep.same("INVARIANT", f"{name}: every merge names parts that already existed",
                 late, [])


def main(argv=None, out=sys.stdout):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", default="", help="comma separated arm names")
    args = parser.parse_args(argv)

    import mojolearn_capi as ml

    cases = corpora()
    rep = Report(out)
    wanted = set(filter(None, args.only.split(",")))
    need_train = not wanted or bool(wanted & {"TRAIN", "TIES", "ARTIFACT", "INVARIANT"})
    need_refs = not wanted or bool(wanted & {"TRAIN", "TIES", "ARTIFACT"})

    # THE REFERENCE ALWAYS FOLLOWS THE STATED RULE (tie "low" is the stated
    # order; "high" is computed only to show the tie-break moves something).
    print(f"bpe_trainer_oracle_check: tie-break {TIE_BREAK!r}, reference arm 'low' "
          f"(always the stated rule), library {ml.column()}", file=out)
    refs = reference_trainings(cases) if need_refs else {}
    trained = product_trainings(ml, cases) if need_train else {}

    arms = [("PRETOKEN", lambda: arm_pretokens(rep, ml, cases)),
            ("TRAIN", lambda: arm_train(rep, trained, refs, cases)),
            ("TIES", lambda: arm_ties(rep, trained, refs, cases)),
            ("ARTIFACT", lambda: arm_artifacts(rep, ml, trained, refs, cases)),
            ("INVARIANT", lambda: arm_invariants(rep, trained, cases))]
    for name, run in arms:
        if wanted and name not in wanted:
            continue
        print(f"[{name}]", file=out)
        run()

    if rep.failures:
        print(f"\nFAILED: {len(rep.failures)} check(s)", file=out)
        for line in rep.failures:
            print(f"  {line}", file=out)
        return 1
    print("\nOK: the independent reference agrees with the product trainer on every corpus", file=out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
