# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Native preprocessing program records, independent of Python admission.

One stage is a fixed 16-word ABI record. Appends preserve that record's order;
parallelism belongs to the existing executors of the program, not its 14 fields.
"""


# Inlined so the variadic pack never crosses a call (nfix, 2026-12-06). The Linux native run of 77389f4a07 found
# RobustScaler's op-73 stage (x_prep/robust_native_run.mojo robust_fit_program, `_stage(program,73,d,scale,fractions)`)
# recorded as [73, d, q, 3]: the previous stage's first two pack words, so the pack's own stores never reached the
# slot the callee read (the same class as the 2026-11-12 `tail` marker on pack calls, AGENTS.md part 6), and
# unit_variance returned the raw IQR (the macOS Python suite's RobustScaler failure too). Inlined, the parameters
# are the caller's values with no stack pack between them and the appends. Same words, no bit change; per call a
# few more instructions at each call site (program building only, once per fit or transform).
@always_inline
def prep_program_stage(mut program: List[Int32], op: Int, total: Int, *params: Int):
    program.append(Int32(op))
    program.append(Int32(total))
    for i in range(len(params)):  # small-loop(params: at most fourteen native stage arguments)
        program.append(Int32(params[i]))
    for i in range(14 - len(params)):  # small-loop(params: pad the fixed fourteen-word stage ABI)
        program.append(0)
