# SPDX-License-Identifier: Apache-2.0
"""The random-streams images' typed-table words (lane typed-core-L9, wave 6), apart from the entries so the door
(bindings/randstreams_door.mojo, in the host image) reads them without importing the device column's bodies."""

comptime RANDSTREAMS_NATIVE_ABI = "mojolearn.randstreams.v1"
comptime RANDSTREAMS_NATIVE_COUNT = 1
#: RUN of one request: a [words address], p [word count]; the entry answers 0.
comptime RANDSTREAMS_OP_RUN_WORDS = 0
