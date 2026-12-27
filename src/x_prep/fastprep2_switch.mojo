# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The switches of the `fast` device paths of x_prep/fastprep2.mojo, moved unchanged out of that fast-only module (audit w956a,
2026-12-27; x_prep/select_fast_switch.mojo's form) so that x_prep/device.mojo, which every build reads, tests them without
importing it. x_prep/fastprep2.mojo reads them from here too; the switches' history and tombstones stay there."""
from core.classical_fast_nvamd import CF_PREP2_FAST
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST
from core.env_switches import x_prep_fast_ii_conv_on, x_prep_fast_ii_gram_tile_on

#: FAST on Apple only
# lane fast-2-classical (2026-12-02): `or CF_PREP2_FAST` opens this Apple-measured route on the NVIDIA and AMD fast set
# (fast default by reasoning, Andrew 2026-12-02, no A/B; core/classical_fast_nvamd.mojo).
comptime PREP2_FAST = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_PREP2_FAST


struct Prep2Switches(Copyable, Movable):
    """The lane's switches, read once per program on the host (every field
    False outside FAST + Apple): the env switches. te_global, te_enc and
    eigh always take their threadgroup forms under PREP2_FAST."""
    var ii_conv: Bool
    var ii_gram_tile: Bool

    def __init__(out self):
        self.ii_conv = False
        self.ii_gram_tile = False
        comptime if PREP2_FAST:
            self.ii_conv = x_prep_fast_ii_conv_on()
            self.ii_gram_tile = x_prep_fast_ii_gram_tile_on()
