# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# No import here (lane w55-layers, 2026-12-13). A package initializer is compiled into every image that imports ANY
# module of the package, so the re-export that was here (`from autograd.tape import Tensor, Tape, BackwardRules,
# NoCustomRules`) put autograd/tape.mojo and what only it reaches (253 (file, unit) pairs, 79,217 lines x units:
# tools/ops/core_reach.py hubs.tsv) into six units of the split C library that use one small autograd module and no
# tape. Import the tape's names from autograd.tape.
