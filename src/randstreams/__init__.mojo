# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Counter-based random streams and quasi-random sequences (lane nf-randstreams, 2026-12-01): one layout over the
tree's Philox4x32-10 (core/philox.mojo), the draw bodies every family inlines, batched fills on the host cores and
the device, Sobol and Halton. The contract is randstreams/INTERFACE.md. No Python import, no module state."""
