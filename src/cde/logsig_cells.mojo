# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LOG-SIGNATURES OF A PATH OVER WINDOWS, and their transposes: the coordinates by which a long series becomes a short path that a
controlled equation follows with long steps (the log-ODE method).

A TENSOR here is an element of the truncated tensor algebra over c letters: one number for each word of at most `depth` letters, the empty
word first, then the words by length and, in a length, in the order of their letters (`_level` says where a length begins).
    the signature of a straight piece of increment v   E = exp(v): E_() = 1, E_(w a) = E_w v_a / |w a|
    of one piece after another                         S = S E
    its logarithm, x = S - 1                           L = x r_1, r_depth = 1 / depth, r_m = 1 / m - x r_(m+1)
The answer holds L's numbers at the LYNDON words (those before each of their own rotations), which determine L.

A window's path is the filled series between two times: the points are the window's start, the knots inside and its end; a point off a knot is on
the line between two. A SEGMENT is one straight piece of one window; a window's segments are numbered on from the last window's.

THE INTS (p): PS_*, then PS_SEG ints a segment (its two points' knots), then the windows' first segments (one more than the windows), then
the words' places in a tensor. The floats (b): how far each point is past its knot, as a part of the way to the next: two a segment.

THE WORD W (audit w1464a; pkpd/width_steps.mojo): float32, or with dtype='float64' a binary64 in 64 bits, forward and backward. One thread an item;
the caller's words only; the pinned operations; no allocation, no state."""
from std.sys import is_defined
from cde.column import WordCell
from core.width_words import ueq, uneg
from pkpd.bodies import IPtr
from pkpd.width_steps import WPtr, oa, ofma, oint, om, onum, oq, os

comptime PS_L = 0         # the knots
comptime PS_C = 1         # the channels
comptime PS_DEPTH = 2
comptime PS_WINDOWS = 3
comptime PS_SEGMENTS = 4
comptime PS_WORDS = 5     # the words answered
comptime PS_TENSOR = 6    # a tensor's numbers
comptime PS_LONGEST = 7   # the most segments a window has
comptime PS_LEN = 8
comptime PS_SEG = 2
#: OWED A/B (lane w1442; w1357 11): -D MOJOLEARN_CDE_FAST_FUSED_LOGSIG, default off. A signature is carried over a piece by Horner's rule in
#: the piece's increment (`_piece_on`): about c^depth products where the exponential and then the product take depth c^depth. The backward of a
#: product stands as it is. BITS CHANGE, on every column alike; nothing was run
comptime LOGSIG_FUSED = is_defined["MOJOLEARN_CDE_FAST_FUSED_LOGSIG"]()


@always_inline
def _windows_at(p: IPtr) -> Int:
    return PS_LEN + PS_SEG * Int(p[unsafe_offset=PS_SEGMENTS])


@always_inline
def _words_at(p: IPtr) -> Int:
    return _windows_at(p) + Int(p[unsafe_offset=PS_WINDOWS]) + 1


def logsig_scratch(tensor: Int, depth: Int, longest: Int, back: Bool) -> Int:
    """The scratch words W of one window."""
    if not back:
        return 4 * tensor
    return (longest + 1 + depth + 5) * tensor


# ---------------------------------------------------------------- tensors
@always_inline
def _clear[W: DType, //](x: WPtr[W], count: Int):
    for u in range(count):
        x[unsafe_offset=u] = Scalar[W](0)


@always_inline
def _level(c: Int, n: Int) -> Int:
    """Where the words of n letters begin."""
    var at = 0
    var count = 1
    for _ in range(n):  # small-loop(the lengths)
        at += count
        count *= c
    return at


def _product[W: DType, //](c: Int, depth: Int, a: WPtr[W], b: WPtr[W], dst: WPtr[W]):
    """dst = a b: the number of a word is the sum over the places it can be cut at, the empty first part first."""
    var at = 0
    var count = 1
    for n in range(depth + 1):  # small-loop(the words' lengths)
        _clear(dst.unsafe_offset(at), count)
        var head_at = 0
        var heads = 1
        var tails = count
        for i in range(n + 1):  # small-loop(where the words are cut)
            var tail_at = _level(c, n - i)
            for head in range(heads):
                var own = a[unsafe_offset=head_at + head]
                for tail in range(tails):
                    var cell = at + head * tails + tail
                    dst[unsafe_offset=cell] = ofma(own, b[unsafe_offset=tail_at + tail], dst[unsafe_offset=cell])
            head_at += heads
            heads *= c
            tails = tails // c
        at += count
        count *= c


def _product_back[W: DType, //](c: Int, depth: Int, given: WPtr[W], a: WPtr[W], b: WPtr[W], a_bar: WPtr[W], b_bar: WPtr[W]):
    """The gradient `given` in a b added to those in a and in b."""
    var at = 0
    var count = 1
    for n in range(depth + 1):  # small-loop(the words' lengths)
        var head_at = 0
        var heads = 1
        var tails = count
        for i in range(n + 1):  # small-loop(where the words are cut)
            var tail_at = _level(c, n - i)
            for head in range(heads):
                var x = head_at + head
                var acc = a_bar[unsafe_offset=x]
                var held = a[unsafe_offset=x]
                for tail in range(tails):
                    var own = given[unsafe_offset=at + head * tails + tail]
                    var y = tail_at + tail
                    acc = ofma(own, b[unsafe_offset=y], acc)
                    b_bar[unsafe_offset=y] = ofma(own, held, b_bar[unsafe_offset=y])
                a_bar[unsafe_offset=x] = acc
            head_at += heads
            heads *= c
            tails = tails // c
        at += count
        count *= c


# ---------------------------------------------------------------- a straight piece
@always_inline
def _point[W: DType, //](a: WPtr[W], b: WPtr[W], p: IPtr, series: Int, segment: Int, side: Int, j: Int) -> Scalar[W]:
    """Channel j of the segment's start (side 0) or end, from the filled series."""
    var l = Int(p[unsafe_offset=PS_L])
    var c = Int(p[unsafe_offset=PS_C])
    var knot = Int(p[unsafe_offset=PS_LEN + PS_SEG * segment + side])
    var part = b[unsafe_offset=PS_SEG * segment + side]
    var low = a[unsafe_offset=(series * l + knot) * c + j]
    if ueq(part, Scalar[W](0)):
        return low
    return ofma(os(a[unsafe_offset=(series * l + knot + 1) * c + j], low), part, low)


@always_inline
def _increment[W: DType, //](a: WPtr[W], b: WPtr[W], p: IPtr, series: Int, segment: Int, dst: WPtr[W]):
    for j in range(Int(p[unsafe_offset=PS_C])):
        dst[unsafe_offset=j] = os(_point(a, b, p, series, segment, 1, j), _point(a, b, p, series, segment, 0, j))


def _piece_on[W: DType, //](c: Int, depth: Int, s: WPtr[W], v: WPtr[W], t: WPtr[W]):
    """LOGSIG_FUSED. s = s exp(v) in its place, v a piece's increment: the words of n letters, the longest first, by Horner's rule in the
    increment, (.. (s_0 v / n + s_1) v / (n - 1) + .. + s_(n-1)) v + s_n. t: a tensor's room."""
    for back in range(depth):  # small-loop(the words' lengths, the longest first)
        var n = depth - back
        t[unsafe_offset=0] = s[unsafe_offset=0]
        var at = 1  # where s's words of i + 1 letters begin
        var count = 1
        for i in range(n):  # small-loop(the letters taken so far)
            var part = oint[W](n - i)
            for up in range(count):  # (the last word first: its c longer ones stand where no shorter one is still read)
                var w = count - 1 - up
                var own = oq(t[unsafe_offset=w], part)
                if i == n - 1:
                    for j in range(c):
                        s[unsafe_offset=at + w * c + j] = ofma(own, v[unsafe_offset=j], s[unsafe_offset=at + w * c + j])
                else:
                    for j in range(c):
                        t[unsafe_offset=w * c + j] = ofma(own, v[unsafe_offset=j], s[unsafe_offset=at + w * c + j])
            count *= c
            at += count


def _exponential[W: DType, //](a: WPtr[W], b: WPtr[W], p: IPtr, series: Int, segment: Int, dst: WPtr[W]):
    var c = Int(p[unsafe_offset=PS_C])
    dst[unsafe_offset=0] = onum[W, 1.0]()
    _increment(a, b, p, series, segment, dst.unsafe_offset(1))
    var before = 1
    var count = c
    for n in range(2, Int(p[unsafe_offset=PS_DEPTH]) + 1):  # small-loop(the words' lengths)
        var at = before + count
        for w in range(count):
            var own = dst[unsafe_offset=before + w]
            for j in range(c):
                dst[unsafe_offset=at + w * c + j] = oq(om(own, dst[unsafe_offset=1 + j]), oint[W](n))
        before = at
        count *= c


def _exponential_back[W: DType, //](c: Int, depth: Int, x: WPtr[W], given: WPtr[W]):
    """The gradient `given` in E as that in its increment, which `given`'s one-letter words hold on return."""
    for back in range(depth - 1):  # small-loop(the words' lengths, the longest first)
        var n = depth - back
        var at = _level(c, n)
        var before = _level(c, n - 1)
        for w in range(at - before):
            for j in range(c):
                var own = oq(given[unsafe_offset=at + w * c + j], oint[W](n))
                # (of two letters the word before is itself an increment: both parts are its own)
                given[unsafe_offset=before + w] = ofma(own, x[unsafe_offset=1 + j], given[unsafe_offset=before + w])
                given[unsafe_offset=1 + j] = ofma(own, x[unsafe_offset=before + w], given[unsafe_offset=1 + j])


# ---------------------------------------------------------------- a window
@always_inline
def _remainder[W: DType, //](m: Int, tensor: Int, dst: WPtr[W]):
    """dst, which holds x r_(m+1), becomes r_m."""
    for u in range(tensor):
        dst[unsafe_offset=u] = uneg(dst[unsafe_offset=u])
    var part = oq(onum[W, 1.0](), oint[W](m))
    dst[unsafe_offset=0] = oa(dst[unsafe_offset=0], part)


struct WindowLogs[WORD: DType](WordCell):
    """Window item % windows of series item // windows: its log-signature's numbers, a row of h. a the filled series; g scratch."""

    comptime W = Self.WORD

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: WPtr[Self.W], b: WPtr[Self.W], c: WPtr[Self.W], d: WPtr[Self.W], e: WPtr[Self.W], f: WPtr[Self.W],
            g: WPtr[Self.W], h: WPtr[Self.W], p: IPtr, q: IPtr):
        var letters = Int(p[unsafe_offset=PS_C])
        var depth = Int(p[unsafe_offset=PS_DEPTH])
        var windows = Int(p[unsafe_offset=PS_WINDOWS])
        var tensor = Int(p[unsafe_offset=PS_TENSOR])
        var words = Int(p[unsafe_offset=PS_WORDS])
        var series = item // windows
        var window = item - series * windows
        var own = g.unsafe_offset(slot * logsig_scratch(tensor, depth, 0, False))
        var one = own.unsafe_offset(2 * tensor)
        var first = Int(p[unsafe_offset=_windows_at(p) + window])
        var last = Int(p[unsafe_offset=_windows_at(p) + window + 1])
        _exponential(a, b, p, series, first, own)
        var now = 0  # which of the two turns holds the signature
        for segment in range(first + 1, last):  # the window's pieces, in their order (each product needs the one before)
            comptime if LOGSIG_FUSED:
                _increment(a, b, p, series, segment, one)
                _piece_on(letters, depth, own, one, own.unsafe_offset(tensor))
            else:
                _exponential(a, b, p, series, segment, one)
                _product(letters, depth, own.unsafe_offset(now * tensor), one, own.unsafe_offset((1 - now) * tensor))
                now = 1 - now
        var x = own.unsafe_offset(now * tensor)
        x[unsafe_offset=0] = Scalar[Self.W](0)
        # (which tensor is which: by its place, never a choice between two pointers)
        var held = (1 - now) * tensor
        var spare = 2 * tensor
        _clear(own.unsafe_offset(held), tensor)
        _remainder(depth, tensor, own.unsafe_offset(held))
        for back in range(1, depth):  # small-loop(the logarithm's terms)
            _product(letters, depth, x, own.unsafe_offset(held), own.unsafe_offset(spare))
            _remainder(depth - back, tensor, own.unsafe_offset(spare))
            var before = held
            held = spare
            spare = before
        var log = own.unsafe_offset(3 * tensor)
        _product(letters, depth, x, own.unsafe_offset(held), log)
        for w in range(words):
            h[unsafe_offset=item * words + w] = log[unsafe_offset=Int(p[unsafe_offset=_words_at(p) + w])]


struct WindowSums[WORD: DType](WordCell):
    """Number item % words of series item // words along the answer's rows: the series' first point (its channels, then 0), and with each window
    one more log-signature. c the log-signatures."""

    comptime W = Self.WORD

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: WPtr[Self.W], b: WPtr[Self.W], c: WPtr[Self.W], d: WPtr[Self.W], e: WPtr[Self.W], f: WPtr[Self.W],
            g: WPtr[Self.W], h: WPtr[Self.W], p: IPtr, q: IPtr):
        var words = Int(p[unsafe_offset=PS_WORDS])
        var windows = Int(p[unsafe_offset=PS_WINDOWS])
        var channels = Int(p[unsafe_offset=PS_C])
        var series = item // words
        var w = item - series * words
        var acc = Scalar[Self.W](0)
        if w < channels:
            acc = a[unsafe_offset=series * Int(p[unsafe_offset=PS_L]) * channels + w]
        var dst = h.unsafe_offset(series * (windows + 1) * words + w)
        dst[unsafe_offset=0] = acc
        for r in range(windows):
            acc = oa(acc, c[unsafe_offset=(series * windows + r) * words + w])
            dst[unsafe_offset=(r + 1) * words] = acc


# ---------------------------------------------------------------- backward
struct WindowSumsBack[WORD: DType](WordCell):
    """`WindowSums` transposed: c the gradient in the answer; h that in the log-signatures, f that in the first point, words of it a series."""

    comptime W = Self.WORD

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: WPtr[Self.W], b: WPtr[Self.W], c: WPtr[Self.W], d: WPtr[Self.W], e: WPtr[Self.W], f: WPtr[Self.W],
            g: WPtr[Self.W], h: WPtr[Self.W], p: IPtr, q: IPtr):
        var words = Int(p[unsafe_offset=PS_WORDS])
        var windows = Int(p[unsafe_offset=PS_WINDOWS])
        var series = item // words
        var w = item - series * words
        var given = c.unsafe_offset(series * (windows + 1) * words + w)
        var acc = Scalar[Self.W](0)
        for back in range(windows):
            var r = windows - 1 - back
            acc = oa(acc, given[unsafe_offset=(r + 1) * words])
            h[unsafe_offset=(series * windows + r) * words + w] = acc
        f[unsafe_offset=item] = oa(acc, given[unsafe_offset=0])


struct WindowLogsBack[WORD: DType](WordCell):
    """`WindowLogs` transposed: c the gradient in the log-signatures; h that in each segment's increment, (series, segments, channels)."""

    comptime W = Self.WORD

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: WPtr[Self.W], b: WPtr[Self.W], c: WPtr[Self.W], d: WPtr[Self.W], e: WPtr[Self.W], f: WPtr[Self.W],
            g: WPtr[Self.W], h: WPtr[Self.W], p: IPtr, q: IPtr):
        var letters = Int(p[unsafe_offset=PS_C])
        var depth = Int(p[unsafe_offset=PS_DEPTH])
        var windows = Int(p[unsafe_offset=PS_WINDOWS])
        var tensor = Int(p[unsafe_offset=PS_TENSOR])
        var words = Int(p[unsafe_offset=PS_WORDS])
        var longest = Int(p[unsafe_offset=PS_LONGEST])
        var series = item // windows
        var window = item - series * windows
        var own = g.unsafe_offset(slot * logsig_scratch(tensor, depth, longest, True))
        var terms = own.unsafe_offset((longest + 1) * tensor)       # r_1 .. r_depth
        var one = terms.unsafe_offset(depth * tensor)               # an exponential
        var s_bar = one.unsafe_offset(tensor)
        var r_bar = s_bar.unsafe_offset(tensor)
        var turn = r_bar.unsafe_offset(tensor)
        var e_bar = turn.unsafe_offset(tensor)
        var first = Int(p[unsafe_offset=_windows_at(p) + window])
        var last = Int(p[unsafe_offset=_windows_at(p) + window + 1])
        # forward, every signature kept: own[m] that of the first m pieces
        _clear(own, tensor)
        own[unsafe_offset=0] = onum[Self.W, 1.0]()
        for segment in range(first, last):
            var m = segment - first
            comptime if LOGSIG_FUSED:
                var made = own.unsafe_offset((m + 1) * tensor)
                for u in range(tensor):
                    made[unsafe_offset=u] = own[unsafe_offset=m * tensor + u]
                _increment(a, b, p, series, segment, one)
                _piece_on(letters, depth, made, one, turn)
            else:
                _exponential(a, b, p, series, segment, one)
                _product(letters, depth, own.unsafe_offset(m * tensor), one, own.unsafe_offset((m + 1) * tensor))
        var x = own.unsafe_offset((last - first) * tensor)
        x[unsafe_offset=0] = Scalar[Self.W](0)  # (S - 1; the 1 is put back below)
        _clear(terms.unsafe_offset((depth - 1) * tensor), tensor)
        _remainder(depth, tensor, terms.unsafe_offset((depth - 1) * tensor))
        for back in range(1, depth):  # small-loop(the logarithm's terms)
            var m = depth - back
            _product(letters, depth, x, terms.unsafe_offset(m * tensor), terms.unsafe_offset((m - 1) * tensor))
            _remainder(m, tensor, terms.unsafe_offset((m - 1) * tensor))
        # the logarithm backward
        _clear(turn, tensor)
        for w in range(words):
            turn[unsafe_offset=Int(p[unsafe_offset=_words_at(p) + w])] = c[unsafe_offset=item * words + w]
        _clear(s_bar, tensor)
        for m in range(depth):  # small-loop(L = x r_1, then r_m = 1 / m - x r_(m+1))
            _clear(r_bar, tensor)
            _product_back(letters, depth, turn, x, terms.unsafe_offset(m * tensor), s_bar, r_bar)
            for u in range(tensor):
                turn[unsafe_offset=u] = uneg(r_bar[unsafe_offset=u])
        s_bar[unsafe_offset=0] = Scalar[Self.W](0)
        x[unsafe_offset=0] = onum[Self.W, 1.0]()
        # the products backward
        for back in range(last - first):  # the window's pieces, the last first
            var m = last - first - 1 - back
            var segment = first + m
            _exponential(a, b, p, series, segment, one)
            _clear(e_bar, tensor)
            _clear(turn, tensor)
            _product_back(letters, depth, s_bar, own.unsafe_offset(m * tensor), one, turn, e_bar)
            for u in range(tensor):
                s_bar[unsafe_offset=u] = turn[unsafe_offset=u]
            _exponential_back(letters, depth, one, e_bar)
            var dst = h.unsafe_offset((series * Int(p[unsafe_offset=PS_SEGMENTS]) + segment) * letters)
            for j in range(letters):
                dst[unsafe_offset=j] = e_bar[unsafe_offset=1 + j]


struct PointsBack[WORD: DType](WordCell):
    """Channel item % c of series item // c: the gradient in the filled series, h, from those in the segments' increments, c, and in the first
    point, f."""

    comptime W = Self.WORD

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: WPtr[Self.W], b: WPtr[Self.W], c: WPtr[Self.W], d: WPtr[Self.W], e: WPtr[Self.W], f: WPtr[Self.W],
            g: WPtr[Self.W], h: WPtr[Self.W], p: IPtr, q: IPtr):
        var l = Int(p[unsafe_offset=PS_L])
        var channels = Int(p[unsafe_offset=PS_C])
        var segments = Int(p[unsafe_offset=PS_SEGMENTS])
        var series = item // channels
        var j = item - series * channels
        var dst = h.unsafe_offset(series * l * channels + j)
        for i in range(l):
            dst[unsafe_offset=i * channels] = Scalar[Self.W](0)
        dst[unsafe_offset=0] = f[unsafe_offset=series * Int(p[unsafe_offset=PS_WORDS]) + j]
        for segment in range(segments):
            var own = c[unsafe_offset=(series * segments + segment) * channels + j]
            for side in range(2):  # small-loop(the start, then the end)
                var given = uneg(own) if side == 0 else own
                var at = Int(p[unsafe_offset=PS_LEN + PS_SEG * segment + side]) * channels
                var part = b[unsafe_offset=PS_SEG * segment + side]
                if ueq(part, Scalar[Self.W](0)):
                    dst[unsafe_offset=at] = oa(dst[unsafe_offset=at], given)
                    continue
                dst[unsafe_offset=at] = ofma(os(onum[Self.W, 1.0](), part), given, dst[unsafe_offset=at])
                dst[unsafe_offset=at + channels] = ofma(part, given, dst[unsafe_offset=at + channels])


# ---------------------------------------------------------------- the words (admission, once a call)
def logsig_words(c: Int, depth: Int) -> List[Int]:
    """The places in a tensor of the Lyndon words of at most `depth` letters out of c: by length, in a length by their letters."""
    var places = List[Int]()
    var at = 1
    var count = c
    for n in range(1, depth + 1):  # small-loop(the lengths)
        for w in range(count):  # admission: the words of a length
            var turned = w
            var lyndon = True
            for _ in range(n - 1):  # small-loop(the word's rotations)
                turned = (turned * c) % count + (turned * c) // count
                lyndon = lyndon and w < turned
            if lyndon:
                places.append(at + w)
        at += count
        count *= c
    return places^


def logsig_tensor(c: Int, depth: Int, most: Int) -> Int:
    """A tensor's numbers, or most + 1 where they are more than `most`."""
    var total = 1
    var count = 1
    for _ in range(depth):  # small-loop(the lengths)
        count *= c
        total += count
        if total > most:
            return most + 1
    return total
