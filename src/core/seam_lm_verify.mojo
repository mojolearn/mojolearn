# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CORE VERIFY'S TWO LANGUAGE-MODEL COMMANDS (lane split-build round 2, 2026-12-08): verify-generation and
verify-causal-lm (core/verify_lm_capture.mojo, which builds and runs the causal LM), called by
core/verify_commands_entry.mojo. In the single library the direct calls, inlined (the same code as before). A split
build stages capi/split/front/core/seam_lm_verify.mojo over this file: each command through the language unit's entry
(core/split_unit.mojo SEAM_VERIFY_GENERATION / SEAM_VERIFY_CAUSAL_LM). Once per command."""
from transformer.verify_lm_capture import verify_generation, verify_causal_lm


@always_inline
def seam_verify_generation(device: String, out_path: String, expect_path: String) raises -> String:
    return verify_generation(device, out_path, expect_path)


@always_inline
def seam_verify_causal_lm(device: String, formats_text: String, out_path: String, left_path: String,
                          right_path: String) raises -> String:
    return verify_causal_lm(device, formats_text, out_path, left_path, right_path)
