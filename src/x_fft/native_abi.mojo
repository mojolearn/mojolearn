# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The fft images' typed-table words (audit lane A1, wave 5), apart from the entries so the door
(bindings/x_fft_door.mojo, compiled into both images) reads them without importing either column's bodies."""

comptime FFT_NATIVE_ABI = "mojolearn.fft.v1"
#: The table's operation count: RUN (0) and the two lease operations (1, 2) the entry answers (genfix2: was 1 since
#: lane N-SIGSPEC added the leases, so a route's entry word and a connection's per-operation counters held one).
comptime FFT_NATIVE_COUNT = 3
#: RUN of one program: a [words address], p [word count]; the entry answers 0.
comptime FFT_OP_RUN_WORDS = 0
#: (lane N-SIGSPEC, pass 3: the C library's spherical transform states, x_fft/sht_member.mojo) a LEASE of the column's
#: device-resident table store for one transform state, as the GPU binding takes one per Python object
#: (bindings/_mojolearn_x_fft.mojo `x_fft_sht_lease_open`): no spans; the entry answers the lease (the host column
#: keeps no device copy and answers 0). Once per state, at its construction.
comptime FFT_OP_SHT_LEASE_OPEN = 1
#: Release a lease: p [the lease]; the entry answers 0 (the host column: nothing to release). Once per state, at FREE.
comptime FFT_OP_SHT_LEASE_CLOSE = 2
