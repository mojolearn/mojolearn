# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ROUTE SWITCHES THE PUBLIC CALLS CONSULT, EACH READ ONCE PER PROCESS
(lane loop-calls, 2026-12-02).

Before, every UNPACK door and runner read these with
`String(getenv(name, default).strip())` at every public call (an environ scan
and a heap string or two per call, several per transform). One function per
switch, one slot per switch (core/env_int_once.mojo), the same meaning the old
reads had. A test or an A/B tool sets a switch in the environment of the
process it starts (python/mojolearn/tests/_fresh_env.py).
"""
from core.env_int_once import env_int_once, env_is_once, env_text_once




def xprep_profile_on() -> Bool:
    """MOJOLEARN_XPREP_PROFILE == "1": the XPPROG / XPPHASE timing lines."""
    return env_is_once["MojolearnEnvXprepProfileOnV1"]("MOJOLEARN_XPREP_PROFILE", "1", False)



def xprep_r3_off_text() -> String:
    """MOJOLEARN_XPREP_R3_OFF's raw text ("" when unset): the R3 transport names turned off."""
    return env_text_once["MojolearnEnvXprepR3OffTextV1"]("MOJOLEARN_XPREP_R3_OFF")


# audit layer-ens (2026-12-10): moved word for word from x_prep/x_prep_native_owner_run.mojo, beside the text it reads,
# so the admissions and route rows of other groups (model_selection/meta_admit_select.mojo, metricsfn/) name the switch
# without importing the x_prep transport run; every importer now names it here
def xprep_r3(name: String) -> Bool:
    # These three existing R3 choices default on; OFF wins over ON.
    # Read once per process (core/env_switches.mojo, lane loop-calls; the
    # transport tests and A/B jobs set it in the process they start); the
    # usual unset case returns before any parsing.
    var raw = xprep_r3_off_text()
    if raw.byte_length() == 0:
        return True
    var names = raw.replace("+",",").split(",")
    for i in range(len(names)):  # driver-loop: configured transport-switch names
        if String(names[i]).strip() == name or String(names[i]).strip() == "all":
            return False
    return True


def xprep_sort_radix_on() -> Bool:
    """MOJOLEARN_XPREP_SORT_RADIX: unset or anything but "0": the radix sort (FAST)."""
    return not env_is_once["MojolearnEnvXprepSortRadixOffV1"]("MOJOLEARN_XPREP_SORT_RADIX", "0", False)


def xprep_sort_chunk(default: Int) -> Int:
    """MOJOLEARN_XPREP_SORT_CHUNK as an integer, `default` when unset or not one."""
    return env_int_once["MojolearnEnvXprepSortChunkV1"]("MOJOLEARN_XPREP_SORT_CHUNK", default)


def xprep_fast_folds_on() -> Bool:
    """MOJOLEARN_XPREP_FAST_FOLDS: unset or anything but "0": threadgroup folds (FAST)."""
    return not env_is_once["MojolearnEnvXprepFastFoldsOffV1"]("MOJOLEARN_XPREP_FAST_FOLDS", "0", False)




def x_prep_fast_ii_conv_on() -> Bool:
    """MOJOLEARN_X_PREP_FAST_II_CONV == "1" (FAST + Apple)."""
    return env_is_once["MojolearnEnvXPrepFastIiConvOnV1"]("MOJOLEARN_X_PREP_FAST_II_CONV", "1", False)


def x_prep_fast_ii_gram_tile_on() -> Bool:
    """MOJOLEARN_X_PREP_FAST_II_GRAM_TILE == "1" (FAST + Apple)."""
    return env_is_once["MojolearnEnvXPrepFastIiGramTileOnV1"]("MOJOLEARN_X_PREP_FAST_II_GRAM_TILE", "1", False)
