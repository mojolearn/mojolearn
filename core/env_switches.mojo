# SPDX-License-Identifier: Apache-2.0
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


def arena_ranges_on() -> Bool:
    """MOJOLEARN_ARENA_RANGES: unset or anything but "0" (stripped): the ranges runner."""
    return not env_is_once["MojolearnEnvArenaRangesOffV1"]("MOJOLEARN_ARENA_RANGES", "0", True)


def xprep_blocked_on() -> Bool:
    """MOJOLEARN_XPREP_BLOCKED: unset or anything but "0" (stripped): the blocked folds."""
    return not env_is_once["MojolearnEnvXprepBlockedOffV1"]("MOJOLEARN_XPREP_BLOCKED", "0", True)


def scaler_direct_on() -> Bool:
    """MOJOLEARN_SCALER_DIRECT: unset or anything but "0" (stripped): the direct scaler entries."""
    return not env_is_once["MojolearnEnvScalerDirectOffV1"]("MOJOLEARN_SCALER_DIRECT", "0", True)


def xprep_profile_on() -> Bool:
    """MOJOLEARN_XPREP_PROFILE == "1": the XPPROG / XPPHASE timing lines."""
    return env_is_once["MojolearnEnvXprepProfileOnV1"]("MOJOLEARN_XPREP_PROFILE", "1", False)


def xn_old_items_on() -> Bool:
    """MOJOLEARN_XN_OLD_ITEMS == "1": the x_neighbors old item lists."""
    return env_is_once["MojolearnEnvXnOldItemsOnV1"]("MOJOLEARN_XN_OLD_ITEMS", "1", False)


def xprep_r3_off_text() -> String:
    """MOJOLEARN_XPREP_R3_OFF's raw text ("" when unset): the R3 transport names turned off."""
    return env_text_once["MojolearnEnvXprepR3OffTextV1"]("MOJOLEARN_XPREP_R3_OFF")


def xprep_sort_radix_on() -> Bool:
    """MOJOLEARN_XPREP_SORT_RADIX: unset or anything but "0": the radix sort (FAST)."""
    return not env_is_once["MojolearnEnvXprepSortRadixOffV1"]("MOJOLEARN_XPREP_SORT_RADIX", "0", False)


def xprep_sort_chunk(default: Int) -> Int:
    """MOJOLEARN_XPREP_SORT_CHUNK as an integer, `default` when unset or not one."""
    return env_int_once["MojolearnEnvXprepSortChunkV1"]("MOJOLEARN_XPREP_SORT_CHUNK", default)


def xprep_fast_folds_on() -> Bool:
    """MOJOLEARN_XPREP_FAST_FOLDS: unset or anything but "0": threadgroup folds (FAST)."""
    return not env_is_once["MojolearnEnvXprepFastFoldsOffV1"]("MOJOLEARN_XPREP_FAST_FOLDS", "0", False)


def x_linear_gram_sse_on() -> Bool:
    """MOJOLEARN_X_LINEAR_GRAM_SSE: anything but "0": the Gram SSE route."""
    return not env_is_once["MojolearnEnvXLinearGramSseOffV1"]("MOJOLEARN_X_LINEAR_GRAM_SSE", "0", False)


def x_linear_enetcv_fast_on() -> Bool:
    """MOJOLEARN_X_LINEAR_ENETCV_FAST: anything but "0": the ElasticNetCV fast route."""
    return not env_is_once["MojolearnEnvXLinearEnetcvFastOffV1"]("MOJOLEARN_X_LINEAR_ENETCV_FAST", "0", False)


def x_linear_sgd_chunk(default: Int) -> Int:
    """MOJOLEARN_X_LINEAR_SGD_CHUNK as an integer, `default` when unset or not one."""
    return env_int_once["MojolearnEnvXLinearSgdChunkV1"]("MOJOLEARN_X_LINEAR_SGD_CHUNK", default)


def x_prep_fast_ii_conv_on() -> Bool:
    """MOJOLEARN_X_PREP_FAST_II_CONV == "1" (FAST + Apple)."""
    return env_is_once["MojolearnEnvXPrepFastIiConvOnV1"]("MOJOLEARN_X_PREP_FAST_II_CONV", "1", False)


def x_prep_fast_ii_gram_tile_on() -> Bool:
    """MOJOLEARN_X_PREP_FAST_II_GRAM_TILE == "1" (FAST + Apple)."""
    return env_is_once["MojolearnEnvXPrepFastIiGramTileOnV1"]("MOJOLEARN_X_PREP_FAST_II_GRAM_TILE", "1", False)
