# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The words IsotonicRegression(out_of_bounds='raise') refuses a query with, for the two places that refuse it: the member,
which reads the kernel's flag beside host predictions (x_linear/xlinear_member.mojo `_isotonic_into`), and the device
entry, whose predictions stay in a hand-off slot (x_linear/device.mojo `_iso_predict_grid`). A leaf."""

comptime ISO_OOB_REFUSAL = "A value in x_new is below/above the interpolation range."
