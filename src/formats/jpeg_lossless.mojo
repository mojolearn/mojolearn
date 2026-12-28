# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""JPEG LOSSLESS, PROCESS 14 (lane dicom-jpeg, 2026-12-07): the decoder of DICOM's JPEG Lossless Non-Hierarchical
(Process 14, 1.2.840.10008.1.2.4.57) and its first-order prediction subset (Selection Value 1, .70) frames, Huffman
coded, on the shared base medimg/jpeg_base.mojo. T.81 annex H, as libjpeg-turbo 3's lossless decoder (jdlhuff.c,
jdlossls.c, jddiffct.c) computes it:

  the difference of each sample: a DC-class Huffman symbol SSSS (0 .. 16), then SSSS bits, EXTEND; SSSS 16 is the
    difference 32768 with no bits;
  the prediction (H.1.2.1), Ra the reconstructed sample to the left, Rb above, Rc above-left: the first sample of
    the scan (and of every restart interval) 2^(P - Pt - 1); the rest of that first row Ra; the first sample of every
    other row Rb; else the scan's selection value Ss: 1 Ra, 2 Rb, 3 Rc, 4 Ra + Rb - Rc, 5 Ra + ((Rb - Rc) >> 1),
    6 Rb + ((Ra - Rc) >> 1), 7 (Ra + Rb) >> 1 (arithmetic shifts);
  the reconstruction (prediction + difference) modulo 2^16, then the point transform: the sample shifted left by Pt;
  precision P from 2 to 16 bits.

A scan with several components is interleaved sample by sample (each component's sampling factors 1 x 1); a restart
interval must hold whole rows (the restart resets the prediction to the first-row rule).

CARE: once per frame; each sample decoded once into its component plane, the planes written once."""
from formats.jpeg_base import JpegState, JpegBits, JpegHuff, jpeg_next_scan, jpeg_huff_decode, jpeg_extend, jpeg_put

comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


@always_inline
def jpeg_lossless_predict(psv: Int, ra: Int, rb: Int, rc: Int) -> Int:
    """T.81 table H.1: the prediction of selection value `psv` (1 .. 7)."""
    if psv == 1:
        return ra
    if psv == 2:
        return rb
    if psv == 3:
        return rc
    if psv == 4:
        return ra + rb - rc
    if psv == 5:
        return ra + ((rb - rc) >> 1)
    if psv == 6:
        return rb + ((ra - rc) >> 1)
    return (ra + rb) >> 1


@always_inline
def _difference(mut bits: JpegBits, t: JpegHuff) raises -> Int:
    var s = jpeg_huff_decode(bits, t)
    if s == 16:
        return 32768
    # T.81 H.1.2.2 table H.2: SSSS is 0 .. 16; a larger HUFFVAL is corrupt data (and would shift past the word)
    if s > 16:
        raise Error("ValueError: " + bits.what + ": the lossless JPEG data holds a difference category of "
            + String(s) + " (0 .. 16)")
    return jpeg_extend(bits.get(s), s)


def jpeg_lossless_decode(mut st: JpegState, dst: Int, item: Int) raises:
    """The frame whose first scan `st` stands at, into `dst` (module note): row by row, the samples of a pixel
    together, little-endian words of `item` bytes."""
    var p = st.precision
    var nf = len(st.comps)
    var width = st.width
    var height = st.height
    var plane = width * height
    # unfilled: each sample is written before it is read as Ra / Rb / Rc (raster order), a component in no scan refused
    var values = List[Int32](unsafe_uninit_length=nf * plane)
    var seen = List[Bool](length=nf, fill=False)
    var v = _I32P(unsafe_from_address=Int(values.unsafe_ptr()))
    var mask = (1 << (8 * item)) - 1 if item < 8 else -1
    var tables = List[Int](length=4, fill=0)
    while True:  # driver-loop: over the frame's scans
        var psv = st.ss
        var pt = st.al
        if psv < 1 or psv > 7:
            raise st.fail("the lossless JPEG scan's predictor selection is " + String(psv) + " (1 .. 7)")
        if pt >= p:
            raise st.fail("the lossless JPEG scan's point transform " + String(pt) + " is not below the precision")
        var ns = len(st.scan)
        for j in range(ns):  # small-loop(the scan's components)
            ref comp = st.comps[st.scan[j]]
            if nf > 1 and (comp.h != 1 or comp.v != 1):
                raise Error("NotImplementedError: " + st.what + ": a lossless JPEG frame of subsampled components "
                    + "is not decoded")
            # T.81 B.2.3: Td names slots 0 .. 3 (checked before indexing)
            if comp.td > 3 or not st.dc[comp.td].defined:
                raise st.fail("the lossless JPEG scan names a Huffman table the frame does not define")
            # SAFE INPUT (w462, 2026-12-17): each component is coded in exactly one scan (T.81 B.2.3); a repeated
            # one would decode the whole plane again, once per SOS a file repeats
            if seen[st.scan[j]]:
                raise st.fail("the JPEG frame's component " + String(comp.id) + " is in more than one scan")
            seen[st.scan[j]] = True
            tables[j] = comp.td
        if st.restart > 0 and st.restart % width != 0:
            raise Error("NotImplementedError: " + st.what + ": the lossless JPEG restart interval ("
                + String(st.restart) + " samples) does not hold whole rows")
        var bits = JpegBits(st.addr, st.size, st.data_at, False, st.what)
        var initial = 1 << (p - pt - 1)
        var first_row = 0
        for y in range(height):  # driver-loop: over the rows (entropy decoding is sequential)
            if st.restart > 0 and y > 0 and (y * width) % st.restart == 0:
                bits.restart()
                first_row = y
            for x in range(width):
                for j in range(ns):  # small-loop(the scan's components)
                    var ci = st.scan[j]
                    var base = ci * plane
                    var diff = _difference(bits, st.dc[tables[j]])
                    var px: Int
                    if y == first_row:
                        px = initial if x == 0 else Int(v[unsafe_offset=base + y * width + x - 1])
                    elif x == 0:
                        px = Int(v[unsafe_offset=base + (y - 1) * width])
                    else:
                        var ra = Int(v[unsafe_offset=base + y * width + x - 1])
                        var rb = Int(v[unsafe_offset=base + (y - 1) * width + x])
                        var rc = Int(v[unsafe_offset=base + (y - 1) * width + x - 1])
                        px = jpeg_lossless_predict(psv, ra, rb, rc)
                    var rx = (px + diff) & 0xFFFF
                    v[unsafe_offset=base + y * width + x] = Int32(rx)
                    # the output word written here, the point transform applied (no second pass over the planes)
                    jpeg_put(dst, (y * width + x) * nf + ci, item, (rx << pt) & mask)
        st.pos = bits.end_of_scan()
        if not jpeg_next_scan(st):
            break
    for c in range(nf):  # small-loop(the frame's components)
        if not seen[c]:
            raise st.fail("the JPEG frame's component " + String(st.comps[c].id) + " is in no scan")
    _ = values.unsafe_ptr()
