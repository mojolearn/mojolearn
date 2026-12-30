# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The vendor word of the vendor string a gbdt build reports. The entries themselves are named by the family's route
rows (gbdt/member_route_rows_p3gbdt.mojo).
"""


def gbdt_vendor_word(vendor: StaticString) -> Int:
    """The key's vendor word of the vendor string a gbdt build reports as
    `gbdt_vendor`: 0 cpu, 1 metal, 2 cuda, 3 hip, else -1."""
    if vendor == "cpu":
        return 0
    if vendor == "metal":
        return 1
    if vendor == "cuda":
        return 2
    if vendor == "hip":
        return 3
    return -1
