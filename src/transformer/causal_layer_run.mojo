# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The layer kind words of a CausalLM (transformer/causal_owner.mojo's model and state words, the decode loops)."""

comptime CAUSAL_LAYER_TRANSFORMER = 0
comptime CAUSAL_LAYER_MAMBA1 = 1
comptime CAUSAL_LAYER_MAMBA2 = 2
comptime CAUSAL_LAYER_OTHER = 3
