# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The StandardScaler / MinMaxScaler member route's two flag bits. Moved unchanged out of preprocessing/scaler_member.mojo
by lane untangle-front (2026-12-09): core/member_route_rows.mojo `scaler_route_row` writes them and the member reads
them, and shared code never imports family code. scaler_member.mojo imports both back. Words only."""
from core.seq_route_words import SEQ_ROUTE_STORE  # the word's leaf (lane w55-layers: not core/seq_member_rows.mojo)

comptime SCALER_ROUTE_DIRECT = 1
#: `route.flags` bit (lane vdf-scope-neural2): `route.fifth` is the GPU
#: image's preprocessing member store (the bit core/seq_member_rows.mojo reads).
comptime SCALER_ROUTE_STORE = SEQ_ROUTE_STORE
