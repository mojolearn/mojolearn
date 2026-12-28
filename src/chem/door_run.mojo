# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of the chem family's public operations: every value decision the doors (bindings/chem_door.mojo) took inline
between UNPACK and the request (lane typed-core-L5, 2026-12-04; docs/plans/TYPED_CORE.md). Typed words in, typed
words out; Python-free (chem/ is a kernel directory, tools/python_free_dirs.sh).

    chem_check_radius / chem_check_fp_size / chem_check_paths         the fingerprint parameters' ranges
    chem_check_unsupported(flag, who, words)                          a True flag the family does not implement
    chem_check_thresh / chem_check_pick_size / chem_check_first_pick
    chem_check_first_count / chem_check_seed                          Butina and MaxMin's ranges
    (the starting picks are chem/select.mojo `maxmin_seed_picks`, beside the MaxMin stream they draw from)
    chem_maxmin_check_found(picks, pick_size, who)                    every pick found
    chem_descriptor_column(name, who)                                 a descriptor name's column
    chem_descriptor_select(src, dst, m, cols)                         the requested columns, in the caller's order
    chem_picks_widen(picks, dst, count)                               the picks as int64 words

Each body is the door's own expression and words, moved (no value changes; the old/new table is in
~/mojolearn-evidence/briefs-20261204/typed-core-L5-RESULT.md). The native checks call these, never a copy.
"""
from chem.paths import PATH_MAX
from chem.descriptors import DESC_COUNT, desc_name


def chem_check_radius(radius: Int, who: String) raises:
    if radius < 0 or radius > 16:
        raise Error("ValueError: " + who + ": radius must be between 0 and 16, got " + String(radius))


def chem_check_fp_size(f: Int, who: String) raises:
    if f < 8 or f % 8 != 0 or f > (1 << 24):
        raise Error("ValueError: " + who + ": fp_size must be a positive multiple of 8 up to 2^24, got " + String(f))


def chem_check_paths(min_path: Int, max_path: Int, who: String) raises:
    if min_path < 1 or max_path < min_path or max_path > PATH_MAX:
        raise Error("ValueError: " + who + ": need 1 <= min_path <= max_path <= " + String(PATH_MAX) + ", got "
                    + "min_path=" + String(min_path) + ", max_path=" + String(max_path))


def chem_check_unsupported(flag: Bool, who: String, words: StaticString) raises:
    """A True option the family does not implement, refused in its own words (`words` follows "<who>: ")."""
    if flag:
        raise Error("ValueError: " + who + ": " + words)


def chem_check_thresh(thresh: Float64, who: String) raises:
    if not (thresh >= 0.0 and thresh <= 1.0):
        raise Error("ValueError: " + who + ": dist_thresh must be between 0 and 1, got " + String(thresh))


def chem_check_pick_size(pick_size: Int, n: Int, who: String) raises:
    if pick_size < 0 or pick_size > n:
        raise Error("ValueError: " + who + ": pick_size must be between 0 and the number of fingerprints ("
                    + String(n) + "), got " + String(pick_size))


def chem_check_first_pick(p: Int, n: Int, first: List[Int], who: String) raises:
    """One caller first pick: inside 0 .. n-1 and not given twice."""
    if p < 0 or p >= n:
        raise Error("ValueError: " + who + ": first_picks holds " + String(p) + ", outside 0 .. " + String(n - 1))
    for q in first:  # small-loop(the caller's earlier first picks)
        if q == p:
            raise Error("ValueError: " + who + ": first_picks holds " + String(p) + " twice")


def chem_check_first_count(count: Int, pick_size: Int, who: String) raises:
    if count > pick_size:
        raise Error("ValueError: " + who + ": first_picks has more entries than pick_size")


def chem_check_seed(s: Int, who: String) raises -> UInt64:
    if s < 0:
        raise Error("ValueError: " + who + ": seed must be a non-negative integer or None, got " + String(s))
    return UInt64(s)


def chem_maxmin_check_found(picks: List[Int32], pick_size: Int, who: String) raises:
    for q in range(pick_size):  # every pick found (a point is always left while picks < n)
        if picks[q] < 0:
            raise Error("RuntimeError: " + who + ": pick " + String(q) + " found no point")


def chem_descriptor_column(name: String, who: String) raises -> Int:
    """The column of a descriptor name (the last match, as the door's scan took)."""
    var found = -1
    for k in range(DESC_COUNT):  # small-loop(the fixed descriptor columns)
        if desc_name(k) == name:
            found = k
    if found < 0:
        raise Error("ValueError: " + who + ": unknown descriptor '" + name + "'; the names are those of "
                    + "DESCRIPTOR_NAMES")
    return found


def chem_descriptor_select(src_addr: Int, dst_addr: Int, m: Int, cols: List[Int]):
    """The requested descriptor columns of the full m x DESC_COUNT float32 block, in the caller's order."""
    var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=src_addr)
    var dst = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst_addr)
    var k = len(cols)
    for i in range(m):  # a column selection copy (the door's loop, moved)
        for j in range(k):
            dst[unsafe_offset=i * k + j] = src[unsafe_offset=i * DESC_COUNT + cols[j]]


def chem_picks_widen(picks: List[Int32], dst_addr: Int, count: Int):
    """The picks as int64 words."""
    var dst = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst_addr)
    for i in range(count):  # widen the picks to int64 (the door's loop, moved)
        dst[unsafe_offset=i] = Int64(picks[i])
