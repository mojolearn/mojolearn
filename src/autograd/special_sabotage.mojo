# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# The sabotage switches of lane scvi-1's arms (2026-11-29; tools/identity_lanes/coverage_sabotage.tsv
# coverage-autograd-special_*). Off in every build; each arm's patch switches one on, so the product build is
# unchanged. The plain name faults the device executor only, _HOST the host executor only. Lane ops-special-count
# (the old tools/identity_lanes/special_ops.py, deleted; at 838ad63a2e) catches each on its side:
#   DIGAMMA: lgamma's VJP drops the -1/(12 z^2) term of digamma's series (every lgamma gradient moves).
#   ZINB_ZERO: the zero-inflated likelihood's zero case drops its "- softplus(-pi)" (every zero count moves).
#   RANDN_STREAM: randn_like ignores its counter (stream 0), so a counter other than 0 draws the counter-0 noise.
from std.sys.compile import is_defined

comptime SPF_SABOTAGE_DIGAMMA = is_defined["MOJOLEARN_SPECIAL_SABOTAGE_DIGAMMA"]()
comptime SPF_SABOTAGE_DIGAMMA_HOST = is_defined["MOJOLEARN_SPECIAL_SABOTAGE_DIGAMMA_HOST"]()
comptime SPF_SABOTAGE_ZINB_ZERO = is_defined["MOJOLEARN_SPECIAL_SABOTAGE_ZINB_ZERO"]()
comptime SPF_SABOTAGE_ZINB_ZERO_HOST = is_defined["MOJOLEARN_SPECIAL_SABOTAGE_ZINB_ZERO_HOST"]()
comptime SPF_SABOTAGE_RANDN_STREAM = is_defined["MOJOLEARN_SPECIAL_SABOTAGE_RANDN_STREAM"]()
comptime SPF_SABOTAGE_RANDN_STREAM_HOST = is_defined["MOJOLEARN_SPECIAL_SABOTAGE_RANDN_STREAM_HOST"]()
