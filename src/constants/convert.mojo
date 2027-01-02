# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CONVERSIONS: temperatures between scales, wavelengths and frequencies, each a STORED PROGRAM that the library's one evaluator runs over the
values (core/composed_ask.mojo; composed/text.mojo THE TEXT), in float64 words. No kernel and no loop over the values is written here: what a
function is, is the text below (lane w1474, 2027-01-02: the first functions whose bodies are programs; until then a kernel and a host loop of this
file's own, of the same operations in the same order, so the answers are the same words).

A TEMPERATURE goes through kelvins, in SciPy's order of operations: k = (x - a) b / c + d of the old scale, then
y = (k - a) b / c + d of the new one. A scale is four numbers each way (`scale_to_kelvin`, `scale_from_kelvin`), which are numbers of the call; where
SciPy has no such step the number is 0 or 1, which changes no value.

A WAVELENGTH OR A FREQUENCY becomes the speed of light over it.

STATE: each program's slot of the process (`MojolearnConstants*V1`), made at its function's first call and kept."""
from core.composed_ask import ComposedHome, ComposedText, HeldPointer, composed_held
from core.shared_slot import SharedSlot
from core.transfer import TRANSFER_TIER_IDENTICAL

comptime SCALE_CELSIUS = 0
comptime SCALE_KELVIN = 1
comptime SCALE_FAHRENHEIT = 2
comptime SCALE_RANKINE = 3

comptime TEMPERATURE: StaticString = """
arrays x
numbers a0 b0 c0 d0 a1 b1 c1 d1
k = sub x a0
k = mul k b0
k = div k c0
k = add k d0
y = sub k a1
y = mul y b1
y = div y c1
y = add y d1
answer y
"""

#: 299792458: the speed of light in vacuum (m / s), exact by the definition of the metre
comptime LIGHT: StaticString = """
arrays x
y = div 299792458 x
answer y
"""


struct Temperature(ComposedText):
    @staticmethod
    def text() -> String:
        return String(TEMPERATURE)


struct Light(ComposedText):
    @staticmethod
    def text() -> String:
        return String(LIGHT)


comptime _TEMPERATURE_NAME: StaticString = ("MojolearnConstantsTemperatureIdenticalV1" if TRANSFER_TIER_IDENTICAL
                                            else "MojolearnConstantsTemperatureFastV1")
comptime _LIGHT_NAME: StaticString = "MojolearnConstantsLightIdenticalV1" if TRANSFER_TIER_IDENTICAL else "MojolearnConstantsLightFastV1"
comptime _TEMPERATURE = SharedSlot[ComposedHome[Temperature], _TEMPERATURE_NAME, 1]
comptime _LIGHT = SharedSlot[ComposedHome[Light], _LIGHT_NAME, 1]


def temperature_program() raises -> HeldPointer:
    return composed_held(_TEMPERATURE.get_or_create_ptr())


def light_program() raises -> HeldPointer:
    return composed_held(_LIGHT.get_or_create_ptr())


def scale_to_kelvin(scale: Int) -> List[Float64]:
    if scale == SCALE_CELSIUS:
        return [0.0, 1.0, 1.0, 273.15]
    if scale == SCALE_FAHRENHEIT:
        return [32.0, 5.0, 9.0, 273.15]
    if scale == SCALE_RANKINE:
        return [0.0, 5.0, 9.0, 0.0]
    return [0.0, 1.0, 1.0, 0.0]


def scale_from_kelvin(scale: Int) -> List[Float64]:
    if scale == SCALE_CELSIUS:
        return [273.15, 1.0, 1.0, 0.0]
    if scale == SCALE_FAHRENHEIT:
        return [273.15, 9.0, 5.0, 32.0]
    if scale == SCALE_RANKINE:
        return [0.0, 9.0, 5.0, 0.0]
    return [0.0, 1.0, 1.0, 0.0]
