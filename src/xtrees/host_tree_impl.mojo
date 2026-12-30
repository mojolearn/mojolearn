# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Completed host label selection. Prediction arithmetic
# remains in the existing RF/ET/GBDT inference kernels.


# Completed class-code label publication: each predicted row's class word is
# gathered from k per-class words converted once by the caller (never one
# Python object per row).
def host_label_codes_in_range(indices: List[Int], classes: Int) -> Bool:
    for i in range(len(indices)):
        if indices[i] < 0 or indices[i] >= classes:
            return False
    return True


def host_label_first_unconverted(indices: List[Int], converted: List[Bool]) -> Int:
    """The first row whose class has no native word, or -1."""
    for i in range(len(indices)):
        if not converted[indices[i]]:
            return i
    return -1
