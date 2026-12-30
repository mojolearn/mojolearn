# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The operation codes CausalLM sends to the native tables of the other units: words only.

  CAUSAL_LIN_*    the linalg table (gemm/linalg_dispatch.mojo, gemm/host/linalg_dispatch.mojo `linalg_native_v1`)
  CAUSAL_PRIM_*   the inference primitives (training/native_primitive_dispatch.mojo `native_primitive_v1`; the CPU
                  column's training/neural_host_dispatch.mojo family 0)
  CAUSAL_BLOCK_*  the CPU column's carried-state Transformer layer: op 33, an fp32_v1 block
                  (transformer/host/native_block_dispatch.mojo `transformer_host_block_v1`); op 34, a fixed15_v1 block
                  (training/neural_host_dispatch.mojo family 2)
  CAUSAL_MAMBA*   the Mamba state table (mamba/native_state_dispatch.mojo, mamba/host/native_block_dispatch.mojo)

The entries themselves are the units' own (autograd/seam_nnrt_entries.mojo), resolved once per model build. What a
separate image per family needed (a slot per tier and vendor, its publication at module init and its lookup) went with
those images: docs/TOMBSTONES.md NEURAL_ENTRY_TABLES.
"""

# Linalg operation codes (gemm/linalg_dispatch.mojo linalg_native_operation).
comptime CAUSAL_LIN_QUANTIZE_INT8 = 3
comptime CAUSAL_LIN_DEQUANTIZE_INT8 = 4
comptime CAUSAL_LIN_GEMM_INT15 = 5
comptime CAUSAL_LIN_QUANTIZE_INT15 = 6
comptime CAUSAL_LIN_TO_BF16 = 8
comptime CAUSAL_LIN_FROM_BF16 = 9
# Primitive operation codes (native_primitive_operation / neural host family 0).
comptime CAUSAL_PRIM_EMBED_FORWARD = 0
comptime CAUSAL_PRIM_NORM_FORWARD = 2
comptime CAUSAL_PRIM_LINEAR_FORWARD = 4
# Block operation codes the CPU column serves (neural_host_transformer_operation).
comptime CAUSAL_BLOCK_HOST_FORWARD = 33
comptime CAUSAL_BLOCK_HOST_FORWARD_INT15 = 34
# Mamba state operation codes: 2 * (family) + step.
comptime CAUSAL_MAMBA1_FORWARD = 0
comptime CAUSAL_MAMBA2_FORWARD = 2
comptime CAUSAL_MAMBA2_DECODE = 3
