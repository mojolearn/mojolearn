# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""JPEG-LS, LOSSLESS AND NEAR-LOSSLESS (lane dicom-jpeg, 2026-12-07): the decoder of DICOM's JPEG-LS Lossless
(1.2.840.10008.1.2.4.80) and Near-Lossless (.81) frames, ITU-T T.87 (LOCO-I) to the standard's decoding procedure
(annex A and its code segments), on the shared base medimg/jpeg_base.mojo (the marker parser, the LSE preset
parameters, T.87's bit stuffing and the restart step):

  parameters: P from the SOF55 frame header (2 .. 16); MAXVAL, T1, T2, T3 and RESET from an LSE segment of type 1
    when present (a zero entry: its default), else the defaults of C.2.4.1.1 (BASIC_T1 3, BASIC_T2 7, BASIC_T3 21,
    RESET 64); NEAR the scan's Ss, the interleave mode its Se; RANGE = (MAXVAL + 2 NEAR) / (2 NEAR + 1) + 1,
    qbpp = ceil(log2 RANGE), bpp = max(2, ceil(log2(MAXVAL + 1))), LIMIT = 2 (bpp + max(8, bpp));
  the context modelling (A.3 - A.6): the gradients D1 = Rd - Rb, D2 = Rb - Rc, D3 = Rc - Ra quantized by T1 .. T3
    into nine regions each, the sign folded so the first non-zero region is positive (365 contexts), the median edge
    detector prediction corrected by the context's C and clamped, the Golomb parameter k the least with N 2^k >= A,
    the error unmapped (the k = 0 inversion when NEAR is 0 and 2 B <= -N), A / B / N updated with the halving at RESET
    and the bias step of C (A.6.2, C in -128 .. 127); the reconstruction modulo RANGE (2 NEAR + 1), clamped;
  the run mode (A.7): entered when every gradient is within NEAR; the run length from the J table's run segments
    (RUNindex up on each full segment, a partial segment's J[RUNindex] bits), the line's end ending a run; the run
    interruption sample with its two contexts (RItype from |Ra - Rb| <= NEAR; TEMP; the map bit; Nn), coded with
    LIMIT - J[RUNindex] - 1, then RUNindex down;
  the Golomb code (A.5.3): the unary prefix, k bits, or after LIMIT - qbpp - 1 zeros the escape of qbpp bits + 1;
  the edges (A.2.1): the line above the first is zeros; Ra of a line's first sample is Rb, Rc there is the first
    sample of the line two above, Rd of a line's last sample is Rb;
  interleaving: none (one component per scan) and line interleaving (the components' lines in turn, the contexts
    shared, RUNindex per component); the restart interval counts lines (MCUs), and a restart resets the contexts,
    RUNindex and the line above (zeros, as the scan's first line).
Refused by name: sample interleaving (ILV 2), mapping tables, a non-zero point transform.

CARE: once per frame; each sample decoded once, two line buffers per component, each line's words written
to the output as it is decoded."""
from formats.jpeg_base import JpegState, JpegBits, jpeg_next_scan, jpeg_put

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _RUN = 405  # the run interruption contexts: 405 (RItype 0) and 406 (RItype 1)


def _j_table() -> List[Int]:
    """T.87 A.7.1.1: the run segment orders J[0 .. 31]."""
    var j: List[Int] = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13,
                        14, 15]
    return j^


def _bits_for(n: Int) -> Int:
    """ceil(log2 n) for n >= 1."""
    var b = 0
    while (1 << b) < n:  # small-loop(at most 17 bits)
        b += 1
    return b


@always_inline
def _clamp_t(i: Int, j: Int, maxval: Int) -> Int:
    """C.2.4.1.1 CLAMP(i, j, MAXVAL)."""
    if i > maxval or i < j:
        return j
    return i


struct LsParams(Copyable, Movable):
    var maxval: Int
    var near: Int
    var t1: Int
    var t2: Int
    var t3: Int
    var reset: Int
    var range_: Int
    var qbpp: Int
    var limit: Int

    def __init__(out self, st: JpegState, near: Int):
        """The scan's parameters (module note); `near` checked by the caller."""
        var maxval = st.ls_maxval if st.ls_maxval > 0 else (1 << st.precision) - 1
        self.maxval = maxval
        self.near = near
        var t1: Int
        var t2: Int
        var t3: Int
        if maxval >= 128:
            var factor = (min(maxval, 4095) + 128) >> 8
            t1 = _clamp_t(factor * (3 - 2) + 2 + 3 * near, near + 1, maxval)
            t2 = _clamp_t(factor * (7 - 3) + 3 + 5 * near, t1, maxval)
            t3 = _clamp_t(factor * (21 - 4) + 4 + 7 * near, t2, maxval)
        else:
            var factor = 256 // (maxval + 1)
            t1 = _clamp_t(max(2, 3 // factor + 3 * near), near + 1, maxval)
            t2 = _clamp_t(max(3, 7 // factor + 5 * near), t1, maxval)
            t3 = _clamp_t(max(4, 21 // factor + 7 * near), t2, maxval)
        self.t1 = st.ls_t1 if st.ls_t1 > 0 else t1
        self.t2 = st.ls_t2 if st.ls_t2 > 0 else t2
        self.t3 = st.ls_t3 if st.ls_t3 > 0 else t3
        self.reset = st.ls_reset if st.ls_reset > 0 else 64
        self.range_ = (maxval + 2 * near) // (2 * near + 1) + 1
        self.qbpp = _bits_for(self.range_)
        var bpp = max(2, _bits_for(maxval + 1))
        self.limit = 2 * (bpp + max(8, bpp))


struct LsContexts(Movable):
    """A, B, C, N of the 365 regular contexts (indexed (Q1 9 + Q2 + 4) 9 + Q3 + 4) and the two run interruption
    contexts (405, 406), Nn of the latter."""
    var a: List[Int]
    var b: List[Int]
    var c: List[Int]
    var n: List[Int]
    var nn: List[Int]

    def __init__(out self, range_: Int):
        var a0 = max(2, (range_ + 32) >> 6)
        self.a = List[Int](length=407, fill=a0)
        self.b = List[Int](length=407, fill=0)
        self.c = List[Int](length=407, fill=0)
        self.n = List[Int](length=407, fill=1)
        self.nn = List[Int](length=2, fill=0)

    def reset(mut self, range_: Int):
        """A.2.1's initial values again, in place (a restart; no new lists per restart interval)."""
        var a0 = max(2, (range_ + 32) >> 6)
        for q in range(407):  # small-loop(the 407 context slots)
            self.a[q] = a0
            self.b[q] = 0
            self.c[q] = 0
            self.n[q] = 1
        self.nn[0] = 0
        self.nn[1] = 0


@always_inline
def _quantize(d: Int, p: LsParams) -> Int:
    """A.3.3: one gradient's region (-4 .. 4)."""
    if d <= -p.t3:
        return -4
    if d <= -p.t2:
        return -3
    if d <= -p.t1:
        return -2
    if d < -p.near:
        return -1
    if d <= p.near:
        return 0
    if d < p.t1:
        return 1
    if d < p.t2:
        return 2
    if d < p.t3:
        return 3
    return 4


def _golomb(mut bits: JpegBits, k: Int, limit: Int, qbpp: Int) raises -> Int:
    """A.5.3 decoding: the mapped error of Golomb parameter `k` under `limit`."""
    var escape = limit - qbpp - 1
    var q = 0
    while bits.get(1) == 0:  # small-loop(one unary prefix: at most LIMIT - qbpp - 1 zeros)
        q += 1
        if q > escape:
            raise Error("ValueError: " + bits.what + ": the JPEG-LS data holds a Golomb code longer than LIMIT")
    if q < escape:
        return (q << k) | bits.get(k)
    return bits.get(qbpp) + 1


@always_inline
def _reconstruct(value: Int, p: LsParams) -> Int:
    """A.4.4 / A.7.2: the reconstruction brought back into range modulo RANGE (2 NEAR + 1), clamped."""
    var rx = value
    var step = p.range_ * (2 * p.near + 1)
    if rx < -p.near:
        rx += step
    elif rx > p.maxval + p.near:
        rx -= step
    if rx < 0:
        return 0
    if rx > p.maxval:
        return p.maxval
    return rx


def _ls_line(mut bits: JpegBits, mut ctx: LsContexts, prev: Int, cur: Int, width: Int, mut run_index: Int,
             p: LsParams, j: List[Int]) raises:
    """One line of one component: `prev` and `cur` the line buffers (Int32, sample x at x + 1; the edges set by the
    caller)."""
    var pv = _I32P(unsafe_from_address=prev)
    var cv = _I32P(unsafe_from_address=cur)
    var near = p.near
    var x = 0
    while x < width:
        var ra = Int(cv[unsafe_offset=x])
        var rb = Int(pv[unsafe_offset=x + 1])
        var rc = Int(pv[unsafe_offset=x])
        var rd = Int(pv[unsafe_offset=x + 2])
        var d1 = rd - rb
        var d2 = rb - rc
        var d3 = rc - ra
        if abs(d1) <= near and abs(d2) <= near and abs(d3) <= near:
            # A.7: the run mode
            var remaining = width - x
            var index = 0
            while bits.get(1) == 1:  # driver-loop: over the run's full segments
                var seg = 1 << j[run_index]
                var count = min(seg, remaining - index)
                index += count
                if count == seg and run_index < 31:
                    run_index += 1
                if index == remaining:
                    break
            if index != remaining:
                index += bits.get(j[run_index])
            if index > remaining:
                raise Error("ValueError: " + bits.what + ": the JPEG-LS run passes the end of the line")
            for i in range(index):
                cv[unsafe_offset=x + 1 + i] = Int32(ra)
            x += index
            if x == width:
                return
            # A.7.2: the run interruption sample
            rb = Int(pv[unsafe_offset=x + 1])
            var ritype = 1 if abs(ra - rb) <= near else 0
            var px = ra if ritype == 1 else rb
            var q = _RUN + ritype
            var temp = ctx.a[q] + (ctx.n[q] >> 1) if ritype == 1 else ctx.a[q]
            var k = 0
            while (ctx.n[q] << k) < temp:  # small-loop(the Golomb parameter)
                k += 1
            var m = _golomb(bits, k, p.limit - j[run_index] - 1, p.qbpp)
            var tmp = m + ritype
            var map_bit = tmp & 1
            var eabs = (tmp + map_bit) >> 1
            var cond = k != 0 or 2 * ctx.nn[ritype] >= ctx.n[q]
            var err = -eabs if cond == (map_bit == 1) else eabs
            if err < 0:
                ctx.nn[ritype] += 1
            ctx.a[q] += (m + 1 - ritype) >> 1
            if ctx.n[q] == p.reset:
                ctx.a[q] >>= 1
                ctx.n[q] >>= 1
                ctx.nn[ritype] >>= 1
            ctx.n[q] += 1
            if ritype == 0 and ra > rb:
                err = -err
            cv[unsafe_offset=x + 1] = Int32(_reconstruct(px + err * (2 * near + 1), p))
            if run_index > 0:
                run_index -= 1
            x += 1
            continue
        # A.3 - A.6: the regular mode
        var q1 = _quantize(d1, p)
        var q2 = _quantize(d2, p)
        var q3 = _quantize(d3, p)
        var sign = 1
        if q1 < 0 or (q1 == 0 and (q2 < 0 or (q2 == 0 and q3 < 0))):
            sign = -1
            q1 = -q1
            q2 = -q2
            q3 = -q3
        var q = (q1 * 9 + q2 + 4) * 9 + q3 + 4
        var px: Int
        if rc >= max(ra, rb):
            px = min(ra, rb)
        elif rc <= min(ra, rb):
            px = max(ra, rb)
        else:
            px = ra + rb - rc
        px += sign * ctx.c[q]
        if px > p.maxval:
            px = p.maxval
        elif px < 0:
            px = 0
        var k = 0
        while (ctx.n[q] << k) < ctx.a[q]:  # small-loop(the Golomb parameter)
            k += 1
        var m = _golomb(bits, k, p.limit, p.qbpp)
        var err: Int
        if near == 0 and k == 0 and 2 * ctx.b[q] <= -ctx.n[q]:
            err = (m - 1) >> 1 if (m & 1) == 1 else -(m >> 1) - 1
        else:
            err = -((m + 1) >> 1) if (m & 1) == 1 else m >> 1
        # A.6: the context's variables, then its bias
        ctx.b[q] += err * (2 * near + 1)
        ctx.a[q] += abs(err)
        if ctx.n[q] == p.reset:
            ctx.a[q] >>= 1
            ctx.b[q] >>= 1
            ctx.n[q] >>= 1
        ctx.n[q] += 1
        if ctx.b[q] <= -ctx.n[q]:
            ctx.b[q] += ctx.n[q]
            if ctx.c[q] > -128:
                ctx.c[q] -= 1
            if ctx.b[q] <= -ctx.n[q]:
                ctx.b[q] = -ctx.n[q] + 1
        elif ctx.b[q] > 0:
            ctx.b[q] -= ctx.n[q]
            if ctx.c[q] < 127:
                ctx.c[q] += 1
            if ctx.b[q] > 0:
                ctx.b[q] = 0
        cv[unsafe_offset=x + 1] = Int32(_reconstruct(px + sign * err * (2 * near + 1), p))
        x += 1


def jpeg_ls_decode(mut st: JpegState, dst: Int, item: Int) raises:
    """The frame whose first scan `st` stands at, into `dst` (module note): row by row, the samples of a pixel
    together, little-endian words of `item` bytes."""
    var nf = len(st.comps)
    var width = st.width
    var height = st.height
    var seen = List[Bool](length=nf, fill=False)
    if nf > 1:
        for c in range(nf):  # small-loop(the frame's components)
            if st.comps[c].h != 1 or st.comps[c].v != 1:
                raise Error("NotImplementedError: " + st.what + ": a JPEG-LS frame of subsampled components is not "
                    + "decoded")
    var j = _j_table()
    var stride = width + 2
    while True:  # driver-loop: over the frame's scans
        var near = st.ss
        var ilv = st.se
        if st.al != 0:
            raise Error("NotImplementedError: " + st.what + ": the JPEG-LS scan has a point transform of "
                + String(st.al) + ", which is not decoded")
        if ilv == 2:
            raise Error("NotImplementedError: " + st.what + ": the JPEG-LS scan is sample-interleaved (ILV 2), which "
                + "is not decoded; Mojolearn decodes JPEG-LS with no interleave or line interleave")
        if ilv > 2 or (ilv == 0 and len(st.scan) != 1):
            raise st.fail("the JPEG-LS scan's interleave mode " + String(ilv) + " does not fit its components")
        var ns = len(st.scan)
        for i in range(ns):  # small-loop(the scan's components)
            if st.comps[st.scan[i]].ls_table != 0:
                raise Error("NotImplementedError: " + st.what + ": the JPEG-LS scan uses a mapping table, which is "
                    + "not decoded")
            # SAFE INPUT (w462, 2026-12-17): each component is coded in exactly one scan (T.87 C.2.3); a repeated
            # one would decode the whole plane again, once per SOS a file repeats
            if seen[st.scan[i]]:
                raise st.fail("the JPEG-LS frame's component " + String(st.comps[st.scan[i]].id)
                    + " is in more than one scan")
            seen[st.scan[i]] = True
        var maxval = st.ls_maxval if st.ls_maxval > 0 else (1 << st.precision) - 1
        if near < 0 or near > min(255, maxval // 2):
            raise st.fail("the JPEG-LS scan's NEAR " + String(near) + " is out of range")
        if maxval >= (1 << (8 * item)):
            raise st.fail("the JPEG-LS MAXVAL " + String(maxval) + " does not fit the image's words")
        var p = LsParams(st, near)
        var ctx = LsContexts(p.range_)
        var lines = List[Int32](length=2 * ns * stride, fill=Int32(0))
        var lines_at = Int(lines.unsafe_ptr())
        var run_index = List[Int](length=ns, fill=0)
        var bits = JpegBits(st.addr, st.size, st.data_at, True, st.what)
        for y in range(height):  # driver-loop: over the lines (entropy decoding is sequential)
            if st.restart > 0 and y > 0 and y % st.restart == 0:
                # a restart interval is coded as a new scan (T.87 annex D restart; CharLS resets its line buffers
                # too): the contexts and RUNindex to their initial values and the line above to zeros
                bits.restart()
                ctx.reset(p.range_)
                for i in range(ns):  # small-loop(the scan's components)
                    run_index[i] = 0
                var lz = _I32P(unsafe_from_address=lines_at)
                for k in range(2 * ns * stride):  # small-loop(the two line buffers of each component)
                    lz[unsafe_offset=k] = 0
            for i in range(ns):  # small-loop(the scan's components: their lines in turn)
                # the two buffers of component i alternate by line: the previous line and the current one
                var prev = lines_at + 4 * ((2 * i + (y + 1) % 2) * stride)
                var cur = lines_at + 4 * ((2 * i + y % 2) * stride)
                var pv = _I32P(unsafe_from_address=prev)
                var cv = _I32P(unsafe_from_address=cur)
                pv[unsafe_offset=width + 1] = pv[unsafe_offset=width]
                cv[unsafe_offset=0] = pv[unsafe_offset=1]
                var ri = run_index[i]
                _ls_line(bits, ctx, prev, cur, width, ri, p, j)
                run_index[i] = ri
                # the line's words written straight to the output (no plane and no second pass)
                var ci = st.scan[i]
                var row_at = y * width
                for x in range(width):
                    jpeg_put(dst, (row_at + x) * nf + ci, item, Int(cv[unsafe_offset=x + 1]))
        _ = lines.unsafe_ptr()
        st.pos = bits.end_of_scan()
        if not jpeg_next_scan(st):
            break
    for c in range(nf):  # small-loop(the frame's components)
        if not seen[c]:
            raise st.fail("the JPEG-LS frame's component " + String(st.comps[c].id) + " is in no scan")
