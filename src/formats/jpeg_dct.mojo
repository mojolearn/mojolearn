# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""JPEG BASELINE AND EXTENDED SEQUENTIAL DCT, 8 AND 12 BIT (lane dicom-jpeg, 2026-12-07): the decoder of DICOM's
JPEG Baseline (Process 1, 1.2.840.10008.1.2.4.50) and JPEG Extended (Process 2 and 4, .51) frames, Huffman coded,
on the shared base medimg/jpeg_base.mojo.

THE PIXELS ARE libjpeg's (libjpeg 6b and libjpeg-turbo, the library Pillow and most DICOM toolkits decode with, at
its defaults), so the same file decodes to the same pixels on every column:
  entropy decoding: T.81 F.2.2 (DC differences predicted per component, reset at each restart; AC run / size
    symbols, EOB and ZRL), each coefficient dequantized by its table entry (DEQUANTIZE: coefficient * entry);
  THE INVERSE DCT IS libjpeg's ACCURATE INTEGER IDCT, jidctint.c `jpeg_idct_islow` (the Loeffler-Ligtenberg-Moschytz
    algorithm with CONST_BITS 13; PASS1_BITS 2 for 8-bit samples, 1 for 12-bit; the column pass first, descaled by
    CONST_BITS - PASS1_BITS with rounding; the row pass descaled by CONST_BITS + PASS1_BITS + 3; the column and row
    shortcuts for all-zero AC terms, which give the same words), then libjpeg's IDCT range limit: the result taken
    modulo 4 * 2^precision as a signed number (RANGE_MASK), plus the centre 2^(precision - 1), clamped to
    0 .. 2^precision - 1;
  component subsampling: libjpeg-turbo's default fancy upsampling (jdsample.c: h2v1 and h2v2 triangle filters for a
    component more than two samples wide, h1v2, with the first and last rows as their own neighbours), plain
    replication for every other integral factor;
  colour: a three-component frame is YCbCr, converted to RGB with libjpeg's jdcolor.c tables (FIX(1.40200),
    FIX(0.34414), FIX(0.71414), FIX(1.77200) at 16 fraction bits, rounded), unless libjpeg reads it as RGB (an
    Adobe APP14 marker with transform 0, or components named 'R', 'G', 'B' without JFIF); DICOM's YBR_FULL and
    YBR_FULL_422 always convert (the photometric interpretation of the decoded pixels is then RGB, as pydicom's).

Only Huffman-coded sequential scans (Ss 0, Se 63, Ah 0, Al 0); a frame may be split over several scans
(each a subset of the components). Output: the pixels row by row, the samples of a pixel together (DICOM's planar
configuration 0), each a little-endian word of `item` bytes.

CARE: once per frame; the coefficients of one block at a time, the samples once into component planes, the
upsampling and colour pass once per output sample. A frame is one task of the caller's parallel split."""
from formats.jpeg_base import (
    JpegState, JpegBits, JpegHuff, jpeg_next_scan, jpeg_huff_decode, jpeg_extend, jpeg_put, jpeg_ceil_div,
    jpeg_natural_order, M_SOF0, M_SOF1,
)

comptime _IP = MutPointer[Int, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]

# jidctint.c's FIX(x) at CONST_BITS 13
comptime FIX_0_298631336 = 2446
comptime FIX_0_390180644 = 3196
comptime FIX_0_541196100 = 4433
comptime FIX_0_765366865 = 6270
comptime FIX_0_899976223 = 7373
comptime FIX_1_175875602 = 9633
comptime FIX_1_501321110 = 12299
comptime FIX_1_847759065 = 15137
comptime FIX_1_961570560 = 16069
comptime FIX_2_053119869 = 16819
comptime FIX_2_562915447 = 20995
comptime FIX_3_072711026 = 25172
comptime CONST_BITS = 13


@always_inline
def _descale(x: Int, n: Int) -> Int:
    """libjpeg's DESCALE: x / 2^n rounded (an arithmetic shift of x + 2^(n - 1))."""
    return (x + (1 << (n - 1))) >> n


@always_inline
def _range_limit(x: Int, center: Int, maxval: Int) -> Int:
    """libjpeg's IDCT range limit (module note): x modulo 4 (maxval + 1) as a signed number, plus the centre,
    clamped to 0 .. maxval."""
    var span = 4 * (maxval + 1)
    var t = x & (span - 1)
    if t >= span // 2:
        t -= span
    var v = t + center
    if v < 0:
        return 0
    if v > maxval:
        return maxval
    return v


def jpeg_idct_islow(coef: Int, ws: Int, dst: Int, stride: Int, pass1_bits: Int, center: Int, maxval: Int):
    """jidctint.c jpeg_idct_islow of the 64 dequantized coefficients at `coef` (natural order; Int words) into an 8 x
    8 block of samples at `dst` (Int32 words, `stride` per row); `ws` 64 Int words of workspace (module note)."""
    var cin = _IP(unsafe_from_address=coef)
    var w = _IP(unsafe_from_address=ws)
    var o = _I32P(unsafe_from_address=dst)
    # pass 1: the columns, into the workspace
    for col in range(8):  # small-loop(the eight columns of one block)
        if (cin[unsafe_offset=8 + col] == 0 and cin[unsafe_offset=16 + col] == 0 and cin[unsafe_offset=24 + col] == 0 and cin[unsafe_offset=32 + col] == 0
                and cin[unsafe_offset=40 + col] == 0 and cin[unsafe_offset=48 + col] == 0 and cin[unsafe_offset=56 + col] == 0):
            var dcval = cin[unsafe_offset=col] << pass1_bits
            for r in range(8):  # small-loop(one column of the workspace)
                w[unsafe_offset=8 * r + col] = dcval
            continue
        var z2 = cin[unsafe_offset=16 + col]
        var z3 = cin[unsafe_offset=48 + col]
        var z1 = (z2 + z3) * FIX_0_541196100
        var tmp2 = z1 + z3 * (-FIX_1_847759065)
        var tmp3 = z1 + z2 * FIX_0_765366865
        z2 = cin[unsafe_offset=col]
        z3 = cin[unsafe_offset=32 + col]
        var tmp0 = (z2 + z3) << CONST_BITS
        var tmp1 = (z2 - z3) << CONST_BITS
        var tmp10 = tmp0 + tmp3
        var tmp13 = tmp0 - tmp3
        var tmp11 = tmp1 + tmp2
        var tmp12 = tmp1 - tmp2
        tmp0 = cin[unsafe_offset=56 + col]
        tmp1 = cin[unsafe_offset=40 + col]
        tmp2 = cin[unsafe_offset=24 + col]
        tmp3 = cin[unsafe_offset=8 + col]
        z1 = tmp0 + tmp3
        z2 = tmp1 + tmp2
        z3 = tmp0 + tmp2
        var z4 = tmp1 + tmp3
        var z5 = (z3 + z4) * FIX_1_175875602
        tmp0 = tmp0 * FIX_0_298631336
        tmp1 = tmp1 * FIX_2_053119869
        tmp2 = tmp2 * FIX_3_072711026
        tmp3 = tmp3 * FIX_1_501321110
        z1 = z1 * (-FIX_0_899976223)
        z2 = z2 * (-FIX_2_562915447)
        z3 = z3 * (-FIX_1_961570560)
        z4 = z4 * (-FIX_0_390180644)
        z3 += z5
        z4 += z5
        tmp0 += z1 + z3
        tmp1 += z2 + z4
        tmp2 += z2 + z3
        tmp3 += z1 + z4
        var n = CONST_BITS - pass1_bits
        w[unsafe_offset=col] = _descale(tmp10 + tmp3, n)
        w[unsafe_offset=56 + col] = _descale(tmp10 - tmp3, n)
        w[unsafe_offset=8 + col] = _descale(tmp11 + tmp2, n)
        w[unsafe_offset=48 + col] = _descale(tmp11 - tmp2, n)
        w[unsafe_offset=16 + col] = _descale(tmp12 + tmp1, n)
        w[unsafe_offset=40 + col] = _descale(tmp12 - tmp1, n)
        w[unsafe_offset=24 + col] = _descale(tmp13 + tmp0, n)
        w[unsafe_offset=32 + col] = _descale(tmp13 - tmp0, n)
    # pass 2: the rows, into the samples
    var n2 = CONST_BITS + pass1_bits + 3
    for row in range(8):  # small-loop(the eight rows of one block)
        var r = 8 * row
        var out_at = row * stride
        if (w[unsafe_offset=r + 1] == 0 and w[unsafe_offset=r + 2] == 0 and w[unsafe_offset=r + 3] == 0 and w[unsafe_offset=r + 4] == 0 and w[unsafe_offset=r + 5] == 0 and w[unsafe_offset=r + 6] == 0
                and w[unsafe_offset=r + 7] == 0):
            var outval = Int32(_range_limit(_descale(w[unsafe_offset=r], pass1_bits + 3), center, maxval))
            for c in range(8):  # small-loop(one row of the block)
                o[unsafe_offset=out_at + c] = outval
            continue
        var z2 = w[unsafe_offset=r + 2]
        var z3 = w[unsafe_offset=r + 6]
        var z1 = (z2 + z3) * FIX_0_541196100
        var tmp2 = z1 + z3 * (-FIX_1_847759065)
        var tmp3 = z1 + z2 * FIX_0_765366865
        var tmp0 = (w[unsafe_offset=r] + w[unsafe_offset=r + 4]) << CONST_BITS
        var tmp1 = (w[unsafe_offset=r] - w[unsafe_offset=r + 4]) << CONST_BITS
        var tmp10 = tmp0 + tmp3
        var tmp13 = tmp0 - tmp3
        var tmp11 = tmp1 + tmp2
        var tmp12 = tmp1 - tmp2
        tmp0 = w[unsafe_offset=r + 7]
        tmp1 = w[unsafe_offset=r + 5]
        tmp2 = w[unsafe_offset=r + 3]
        tmp3 = w[unsafe_offset=r + 1]
        z1 = tmp0 + tmp3
        z2 = tmp1 + tmp2
        z3 = tmp0 + tmp2
        var z4 = tmp1 + tmp3
        var z5 = (z3 + z4) * FIX_1_175875602
        tmp0 = tmp0 * FIX_0_298631336
        tmp1 = tmp1 * FIX_2_053119869
        tmp2 = tmp2 * FIX_3_072711026
        tmp3 = tmp3 * FIX_1_501321110
        z1 = z1 * (-FIX_0_899976223)
        z2 = z2 * (-FIX_2_562915447)
        z3 = z3 * (-FIX_1_961570560)
        z4 = z4 * (-FIX_0_390180644)
        z3 += z5
        z4 += z5
        tmp0 += z1 + z3
        tmp1 += z2 + z4
        tmp2 += z2 + z3
        tmp3 += z1 + z4
        o[unsafe_offset=out_at + 0] = Int32(_range_limit(_descale(tmp10 + tmp3, n2), center, maxval))
        o[unsafe_offset=out_at + 7] = Int32(_range_limit(_descale(tmp10 - tmp3, n2), center, maxval))
        o[unsafe_offset=out_at + 1] = Int32(_range_limit(_descale(tmp11 + tmp2, n2), center, maxval))
        o[unsafe_offset=out_at + 6] = Int32(_range_limit(_descale(tmp11 - tmp2, n2), center, maxval))
        o[unsafe_offset=out_at + 2] = Int32(_range_limit(_descale(tmp12 + tmp1, n2), center, maxval))
        o[unsafe_offset=out_at + 5] = Int32(_range_limit(_descale(tmp12 - tmp1, n2), center, maxval))
        o[unsafe_offset=out_at + 3] = Int32(_range_limit(_descale(tmp13 + tmp0, n2), center, maxval))
        o[unsafe_offset=out_at + 4] = Int32(_range_limit(_descale(tmp13 - tmp0, n2), center, maxval))


def _decode_block(mut bits: JpegBits, dc: JpegHuff, ac: JpegHuff, mut pred: Int, q: Int, order: List[Int],
                  coef: Int, what: String) raises:
    """One block's coefficients (T.81 F.2.2), dequantized, into `coef` (64 Int words, natural order; zeroed here).
    `q` the address of the component's table (64 Int words, zig-zag order)."""
    var c = _IP(unsafe_from_address=coef)
    var qt = _IP(unsafe_from_address=q)
    for k in range(64):  # small-loop(one block's coefficients)
        c[unsafe_offset=k] = 0
    var s = jpeg_huff_decode(bits, dc)
    if s > 16:
        raise Error("ValueError: " + what + ": the JPEG data holds a DC difference of " + String(s) + " bits")
    pred += jpeg_extend(bits.get(s), s)
    c[unsafe_offset=0] = pred * qt[unsafe_offset=0]
    var k = 1
    while k < 64:  # small-loop(one block's AC coefficients)
        var rs = jpeg_huff_decode(bits, ac)
        var r = rs >> 4
        s = rs & 15
        if s != 0:
            k += r
            if k > 63:
                raise Error("ValueError: " + what + ": the JPEG data's AC run passes the end of a block")
            c[unsafe_offset=order[k]] = jpeg_extend(bits.get(s), s) * qt[unsafe_offset=k]
            k += 1
        else:
            if r != 15:
                break
            k += 16


def _fancy_h2(src: Int, dst: Int, n: Int):
    """jdsample.c h2v1_fancy_upsample of one row of `n` samples (Int32 words; n > 2) into 2 n."""
    var i = _I32P(unsafe_from_address=src)
    var o = _I32P(unsafe_from_address=dst)
    o[unsafe_offset=0] = i[unsafe_offset=0]
    o[unsafe_offset=1] = Int32((Int(i[unsafe_offset=0]) * 3 + Int(i[unsafe_offset=1]) + 2) >> 2)
    for x in range(1, n - 1):
        var v = Int(i[unsafe_offset=x]) * 3
        o[unsafe_offset=2 * x] = Int32((v + Int(i[unsafe_offset=x - 1]) + 1) >> 2)
        o[unsafe_offset=2 * x + 1] = Int32((v + Int(i[unsafe_offset=x + 1]) + 2) >> 2)
    o[unsafe_offset=2 * n - 2] = Int32((Int(i[unsafe_offset=n - 1]) * 3 + Int(i[unsafe_offset=n - 2]) + 1) >> 2)
    o[unsafe_offset=2 * n - 1] = i[unsafe_offset=n - 1]


def _upsample(plane: Int, pw: Int, dw: Int, dh: Int, fh: Int, fv: Int, full: Int, width: Int, height: Int) raises:
    """One component's downsampled samples (dw x dh valid at `plane`, row stride pw) upsampled by (fh, fv) into
    `full` (width x height Int32 words): libjpeg-turbo's defaults (module note)."""
    var p = _I32P(unsafe_from_address=plane)
    var o = _I32P(unsafe_from_address=full)
    if fh == 1 and fv == 1:
        for y in range(height):
            for x in range(width):
                o[unsafe_offset=y * width + x] = p[unsafe_offset=y * pw + x]
        return
    var fancy_h2v1 = fh == 2 and fv == 1 and dw > 2
    var fancy_h2v2 = fh == 2 and fv == 2 and dw > 2
    var fancy_h1v2 = fh == 1 and fv == 2
    if fancy_h2v1:
        var row = List[Int32](length=2 * dw, fill=Int32(0))
        var row_at = Int(row.unsafe_ptr())
        for y in range(height):
            _fancy_h2(plane + 4 * (y * pw), row_at, dw)
            for x in range(width):
                o[unsafe_offset=y * width + x] = row[x]
        _ = row.unsafe_ptr()
        return
    if fancy_h1v2 or fancy_h2v2:
        # the input row y // 2 and its neighbour above (even output rows) or below (odd), the image's first and last
        # rows standing in for the missing ones; then (h2v2) the horizontal triangle on the column sums
        for y in range(height):
            var iy = y // fv
            var ny = iy - 1 if y % 2 == 0 else iy + 1
            if ny < 0:
                ny = 0
            if ny > dh - 1:
                ny = dh - 1
            if iy > dh - 1:
                iy = dh - 1
            var r0 = iy * pw
            var r1 = ny * pw
            if fancy_h1v2:
                var bias = 1 if y % 2 == 0 else 2
                for x in range(width):
                    var s = Int(p[unsafe_offset=r0 + x]) * 3 + Int(p[unsafe_offset=r1 + x])
                    o[unsafe_offset=y * width + x] = Int32((s + bias) >> 2)
                continue
            for x in range(width):
                var ix = x // 2
                if ix > dw - 1:
                    ix = dw - 1
                var this_sum = Int(p[unsafe_offset=r0 + ix]) * 3 + Int(p[unsafe_offset=r1 + ix])
                var v: Int
                if x % 2 == 0:
                    if ix == 0:
                        v = (this_sum * 4 + 8) >> 4
                    else:
                        var last_sum = Int(p[unsafe_offset=r0 + ix - 1]) * 3 + Int(p[unsafe_offset=r1 + ix - 1])
                        v = (this_sum * 3 + last_sum + 8) >> 4
                else:
                    if ix == dw - 1:
                        v = (this_sum * 4 + 7) >> 4
                    else:
                        var next_sum = Int(p[unsafe_offset=r0 + ix + 1]) * 3 + Int(p[unsafe_offset=r1 + ix + 1])
                        v = (this_sum * 3 + next_sum + 7) >> 4
                o[unsafe_offset=y * width + x] = Int32(v)
        return
    for y in range(height):
        var iy = min(y // fv, dh - 1)
        for x in range(width):
            var ix = min(x // fh, dw - 1)
            o[unsafe_offset=y * width + x] = p[unsafe_offset=iy * pw + ix]


def jpeg_dct_decode(mut st: JpegState, dst: Int, item: Int, photometric: String) raises:
    """The frame whose first scan `st` stands at, into `dst` (module note)."""
    if st.precision != 8 and not (st.precision == 12 and st.sof == M_SOF1):
        raise st.fail("a DCT JPEG frame has sample precision " + String(st.precision) + "; baseline frames have 8, "
            + "extended frames 8 or 12")
    var nf = len(st.comps)
    var hmax = 1
    var vmax = 1
    for c in range(nf):  # small-loop(the frame's components)
        hmax = max(hmax, st.comps[c].h)
        vmax = max(vmax, st.comps[c].v)
    for c in range(nf):  # small-loop(the frame's components)
        if hmax % st.comps[c].h != 0 or vmax % st.comps[c].v != 0:
            raise st.fail("a JPEG component's sampling factors do not divide the frame's largest")
    var width = st.width
    var height = st.height
    var mcux = jpeg_ceil_div(width, 8 * hmax)
    var mcuy = jpeg_ceil_div(height, 8 * vmax)
    var plane_at = List[Int]()
    var plane_w = List[Int]()
    var total = 0
    for c in range(nf):  # small-loop(the frame's components)
        plane_at.append(total)
        var pw = mcux * st.comps[c].h * 8
        plane_w.append(pw)
        total += pw * mcuy * st.comps[c].v * 8
    # unfilled: every block a scan decodes is written whole by the IDCT, and the upsampling reads only the decoded
    # dw x dh samples of each plane (a component in no scan is refused before any read)
    var samples = List[Int32](unsafe_uninit_length=total)
    var seen = List[Bool](length=nf, fill=False)
    var order = jpeg_natural_order()
    var coef = List[Int](length=64, fill=0)
    var ws = List[Int](length=64, fill=0)
    var coef_at = Int(coef.unsafe_ptr())
    var ws_at = Int(ws.unsafe_ptr())
    var base = Int(samples.unsafe_ptr())
    var maxval = (1 << st.precision) - 1
    var center = 1 << (st.precision - 1)
    var pass1 = 2 if st.precision == 8 else 1
    while True:  # driver-loop: over the frame's scans
        if st.ss != 0 or st.se != 63 or st.ah != 0 or st.al != 0:
            raise st.fail("the JPEG scan is not sequential (Ss " + String(st.ss) + ", Se " + String(st.se) + ")")
        var ns = len(st.scan)
        for j in range(ns):  # small-loop(the scan's components)
            ref comp = st.comps[st.scan[j]]
            # T.81 B.2.3: Td, Ta name slots 0 .. 3 (the scan header's byte holds up to 15: checked before indexing)
            if comp.td > 3 or comp.ta > 3:
                raise st.fail("the JPEG scan names Huffman table slot " + String(max(comp.td, comp.ta)) + " (0 .. 3)")
            if not st.dc[comp.td].defined or not st.ac[comp.ta].defined or not st.qt_defined[comp.tq]:
                raise st.fail("the JPEG scan names a Huffman or quantization table the frame does not define")
            # SAFE INPUT (w462, 2026-12-17): a sequential frame codes each component in exactly one scan (T.81
            # B.2.3); a second scan of it would decode the whole plane again, once per SOS a file repeats
            if seen[st.scan[j]]:
                raise st.fail("the JPEG frame's component " + String(comp.id) + " is in more than one scan")
            seen[st.scan[j]] = True
        var preds = List[Int](length=ns, fill=0)
        var bits = JpegBits(st.addr, st.size, st.data_at, False, st.what)
        if ns == 1:
            # a non-interleaved scan: the component's blocks in raster order, one per MCU
            var ci = st.scan[0]
            ref comp = st.comps[ci]
            var bw = jpeg_ceil_div(jpeg_ceil_div(width * comp.h, hmax), 8)
            var bh = jpeg_ceil_div(jpeg_ceil_div(height * comp.v, vmax), 8)
            var q = Int(st.qt.unsafe_ptr()) + 8 * 64 * comp.tq
            for m in range(bw * bh):  # driver-loop: over the scan's blocks (entropy decoding is sequential)
                if st.restart > 0 and m > 0 and m % st.restart == 0:
                    bits.restart()
                    preds[0] = 0
                _decode_block(bits, st.dc[comp.td], st.ac[comp.ta], preds[0], q, order, coef_at, st.what)
                var bx = m % bw
                var by = m // bw
                jpeg_idct_islow(coef_at, ws_at, base + 4 * (plane_at[ci] + by * 8 * plane_w[ci] + bx * 8),
                                plane_w[ci], pass1, center, maxval)
        else:
            for m in range(mcux * mcuy):  # driver-loop: over the scan's MCUs (entropy decoding is sequential)
                if st.restart > 0 and m > 0 and m % st.restart == 0:
                    bits.restart()
                    for j in range(ns):  # small-loop(the scan's components)
                        preds[j] = 0
                var mx = m % mcux
                var my = m // mcux
                for j in range(ns):  # small-loop(the scan's components)
                    var ci = st.scan[j]
                    ref comp = st.comps[ci]
                    var q = Int(st.qt.unsafe_ptr()) + 8 * 64 * comp.tq
                    for yy in range(comp.v):  # small-loop(the component's block rows in one MCU)
                        for xx in range(comp.h):  # small-loop(the component's blocks in one MCU row)
                            _decode_block(bits, st.dc[comp.td], st.ac[comp.ta], preds[j], q, order, coef_at, st.what)
                            var bx = mx * comp.h + xx
                            var by = my * comp.v + yy
                            jpeg_idct_islow(coef_at, ws_at,
                                            base + 4 * (plane_at[ci] + by * 8 * plane_w[ci] + bx * 8),
                                            plane_w[ci], pass1, center, maxval)
        st.pos = bits.end_of_scan()
        if not jpeg_next_scan(st):
            break
    for c in range(nf):  # small-loop(the frame's components)
        if not seen[c]:
            raise st.fail("the JPEG frame's component " + String(st.comps[c].id) + " is in no scan")
    # upsampling (each subsampled component to the full size), colour, and the words. A full-size component is read
    # where the IDCT wrote it (row stride plane_w): no copy of its plane (the common grey frame pays none).
    var src_at = List[Int](length=nf, fill=0)
    var src_w = List[Int](length=nf, fill=0)
    var n_up = 0
    for c in range(nf):  # small-loop(the frame's components)
        if st.comps[c].h != hmax or st.comps[c].v != vmax:
            n_up += 1
    var full = List[Int32](unsafe_uninit_length=max(n_up, 1) * width * height)  # unfilled: _upsample writes all
    var full_at = Int(full.unsafe_ptr())
    var k_up = 0
    for c in range(nf):  # small-loop(the frame's components)
        if st.comps[c].h == hmax and st.comps[c].v == vmax:
            src_at[c] = base + 4 * plane_at[c]
            src_w[c] = plane_w[c]
            continue
        var dw = jpeg_ceil_div(width * st.comps[c].h, hmax)
        var dh = jpeg_ceil_div(height * st.comps[c].v, vmax)
        src_at[c] = full_at + 4 * k_up * width * height
        src_w[c] = width
        _upsample(base + 4 * plane_at[c], plane_w[c], dw, dh, hmax // st.comps[c].h, vmax // st.comps[c].v,
                  src_at[c], width, height)
        k_up += 1
    var plane = width * height
    var convert = False
    if nf == 3:
        # libjpeg's jpeg_color_space guess (jdapimin.c default_decompress_parms), DICOM's YBR forcing it
        var ycc = True
        if st.jfif:
            ycc = True
        elif st.adobe >= 0:
            ycc = st.adobe != 0
        elif st.comps[0].id == 82 and st.comps[1].id == 71 and st.comps[2].id == 66:
            ycc = False
        convert = ycc or photometric.startswith("YBR_FULL")
    if not convert:
        for c in range(nf):  # small-loop(the frame's components)
            var s = _I32P(unsafe_from_address=src_at[c])
            var sw = src_w[c]
            for y in range(height):
                for x in range(width):
                    jpeg_put(dst, (y * width + x) * nf + c, item, Int(s[unsafe_offset=y * sw + x]))
    else:
        # jdcolor.c ycc_rgb_convert: R = y + Cr_r, G = y + ((Cb_g + Cr_g) >> 16), B = y + Cb_b, range-limited
        var s0 = _I32P(unsafe_from_address=src_at[0])
        var s1 = _I32P(unsafe_from_address=src_at[1])
        var s2 = _I32P(unsafe_from_address=src_at[2])
        var w0 = src_w[0]
        var w1 = src_w[1]
        var w2 = src_w[2]
        for i in range(plane):
            var yy = i // width
            var xx = i - yy * width
            var yv = Int(s0[unsafe_offset=yy * w0 + xx])
            var cb = Int(s1[unsafe_offset=yy * w1 + xx]) - center
            var cr = Int(s2[unsafe_offset=yy * w2 + xx]) - center
            var r = yv + ((91881 * cr + 32768) >> 16)
            var g = yv + ((-22554 * cb + 32768 - 46802 * cr) >> 16)
            var b = yv + ((116130 * cb + 32768) >> 16)
            jpeg_put(dst, 3 * i, item, min(max(r, 0), maxval))
            jpeg_put(dst, 3 * i + 1, item, min(max(g, 0), maxval))
            jpeg_put(dst, 3 * i + 2, item, min(max(b, 0), maxval))
    _ = samples.unsafe_ptr()
    _ = full.unsafe_ptr()
    _ = coef.unsafe_ptr()
    _ = ws.unsafe_ptr()
