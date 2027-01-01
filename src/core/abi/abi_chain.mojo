# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""What a chain of steps (core/member_chain.mojo) reads of a step's kind; the words stay inside the library."""

#: KIND-EXACT, on every column (lane w1131; CAPABILITY bits, never call flags: the call word's 2^59 is MEMBER_X_NONFINITE,
#: another word): what a chain of steps (core/member_chain.mojo) reads of a step's kind. WRITES_CSR: a TRANSFORM of a plan
#: that answers a sparse matrix (`MemberPlan.answers_sparse`), given no dst, writes it as a CSR. FIT_WRITES_CSR: its FIT asked
#: for that output does too, in the fit's one pass over the rows. TAKES_NO_COLUMN: it reads a block of n rows and no column,
#: which scikit-learn's check_array refuses. THEY STAY INSIDE THE LIBRARY: in the mask mojolearn_member_capabilities answers,
#: bits 59 and 61 are the C interface's own (capi/capi_abi.mojo CAPI_STATE_NO_SET_PARAMS, CAPI_CALL_NOTICES), so that entry
#: takes the three away (MEMBER_CHAIN_WORDS). A composition says none of them (it names each bit it answers).
comptime MEMBER_WRITES_CSR = 576460752303423488        # 2^59 (capability)
comptime MEMBER_FIT_WRITES_CSR = 1152921504606846976   # 2^60 (capability)
comptime MEMBER_TAKES_NO_COLUMN = 2305843009213693952  # 2^61 (capability)
comptime MEMBER_CHAIN_WORDS = MEMBER_WRITES_CSR | MEMBER_FIT_WRITES_CSR | MEMBER_TAKES_NO_COLUMN
