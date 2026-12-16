# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The reference physiology of `mojolearn.pharmadev.pbpk_simulate` when the caller gives none (lane nf-pharmadev,
2026-12-01): a 70 kg adult, volumes in L and flows in L/h, in the order of pharmadev/codes.mojo (PB_V0 .. PB_Q0 + 10).
A leaf: the door reads these words when `volumes` or `flows` is None; the public docstring lists the same numbers.
Cardiac output 336 L/h (5.6 L/min), the sum of the eleven flows."""


@always_inline
def pb_default_volume(i: Int) -> Float32:
    """Volume i: venous, arterial, lung, adipose, bone, brain, heart, kidney, muscle, skin, liver, gut, spleen,
    rest."""
    if i == 0:
        return Float32(3.396)
    if i == 1:
        return Float32(1.698)
    if i == 2:
        return Float32(0.5)
    if i == 3:
        return Float32(10.0)
    if i == 4:
        return Float32(4.579)
    if i == 5:
        return Float32(1.45)
    if i == 6:
        return Float32(0.33)
    if i == 7:
        return Float32(0.31)
    if i == 8:
        return Float32(35.0)
    if i == 9:
        return Float32(7.8)
    if i == 10:
        return Float32(1.8)
    if i == 11:
        return Float32(1.65)
    if i == 12:
        return Float32(0.15)
    return Float32(1.337)


@always_inline
def pb_default_flow(i: Int) -> Float32:
    """Flow i: adipose, bone, brain, heart, kidney, muscle, skin, gut, spleen, hepatic artery, rest."""
    if i == 0:
        return Float32(15.6)
    if i == 1:
        return Float32(15.0)
    if i == 2:
        return Float32(42.0)
    if i == 3:
        return Float32(14.4)
    if i == 4:
        return Float32(74.4)
    if i == 5:
        return Float32(45.0)
    if i == 6:
        return Float32(18.0)
    if i == 7:
        return Float32(66.0)
    if i == 8:
        return Float32(4.62)
    if i == 9:
        return Float32(18.0)
    return Float32(22.98)
