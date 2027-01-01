# The numerical formats

What each number format of the library has, where its code is, and which shared piece each part goes through. It is
written for whoever adds a format or a capability to one: read the last table first, then the row of the format.

## The shared pieces

| Piece | File | What it holds |
|---|---|---|
| The kinds, one table | `src/core/operand_kinds.mojo` | a number and a row a kind: the bits of a code, integer or not, how a product is accumulated, what a tensor carries beside its codes, the longest exact sum |
| The perceptron's formats, one table | `src/core/operand_formats.mojo` | a row a value of `operand_format`: its spelling, word, library unit, forward kind, gradient kind, and whether a tensor has one scale or one every 32 elements of a row |
| The floating elements | `src/gemm/mx_cells.mojo` | one pack and one unpack of an element with a scale byte (`mx_pack_value`, `mx_unpack_value`), and the pack of a block of 32 (`mx_pack_block`), along a row or down a column of the matrix as it lies; integer steps on the words of a float32 |
| The operands of a product | `src/gemm/operand_cells.mojo` | the scan of a tensor's largest magnitude, its scale, the pack of a run, the two cells of a product (`operand_fold_cell`, `operand_int_cell`) |
| The two accumulations | `src/gemm/fold_cell.mojo` | `fold_cell`: float32 sums in the one fixed order of `linalg.matmul`, and `fold_cell_scaled`, the same body with a scale that changes along the sum (`FoldScale`); `int_sum`: exact integer sums |
| The rounding and the rescale of the integer codes | `src/gemm/int8_seams.mojo`, `src/checks/numerics_int15.mojo` | nearest with ties to even, clamped; the sum to float32 once, times a power of two |
| The power of two of a row of integers | `src/checks/integer_codes.mojo` | `code_quotient`, `code_sum_value`: one rule for INT15, INT8 and INT4, public and in training, exact where 2^e is no float32 too; the exponent of a row that holds a NaN |
| The launches and the host loops | `src/gemm/operand_device.mojo`, `src/gemm/host/operand_host.mojo`, `src/gemm/mx_device.mojo`, `src/gemm/host/mx_host.mojo` | the kind is a compile-time parameter, chosen once a call |
| The public entry | `src/gemm/operand_fn_entry.mojo`, schema `src/core/schema/functions/linalg_fp8.json`, unit `operands` | the functions of the reduced formats but bfloat16, int8 and int15, which are the linear algebra's (`linalg.json`, `src/gemm/linalg_fn_entry.mojo`) |
| The training step | `src/sequence/operand_mlp_step.mojo`, unit `operandsnn` | the three products of a layer for every reduced format, straight through the rounding |
| The gradient of a prediction in `X` | `src/sequence/rule_rows_perceptron.mojo` `_rounded` | the weights and the layers' inputs as the prediction multiplied them, rounded by the public products |
| The gradient of a product | `src/decomposition/rules_forms.mojo` `_product` (rule 23110) | the straight-through rule of every product of rounded operands |

`src/checks/pointwise_hist2_half_byte_check.mojo` and the boosting kernels it tests hold 4-bit feature bins eight to a
32-bit word, unsigned, in the layout of a histogram: no sign, no scale, no rounding. It is not a number format and is no
packing to reuse.

## Each format

`identical` in every row: one body on the CPU and on every GPU; no vendor's reduced-precision matrix unit rounds
anything. (int8's product may run on an integer matrix unit, whose sums are exact.)

| Format | Pack and unpack | Matrix product | Perceptron training | Rounding, ends | Accumulation |
|---|---|---|---|---|---|
| FP64 | none needed: the numbers themselves | `linalg.matmul_fp64` (`src/gemm/f64_cells.mojo`, `f64_device.mojo`, `host/f64_host.mojo`, schema `linalg_fp64.json`, unit `doubles`) | `operand_format='float64'` (unit `doublesnn`) | none | float64, one chain in the order of the contracted index, one fused multiply-add a step |
| FP32 | none needed | `linalg.matmul` (`src/gemm/IDENTICAL_FP32_CONTRACT.md`) | `operand_format='float32'`, the default | subnormals flushed at stated places | float32, runs of the contraction's leaf length, then a fixed balanced tree |
| BF16 | `linalg.to_bf16`, `from_bf16`; `lowbit.pack` with `'bfloat16'` | `linalg.matmul_bf16` (`src/gemm/bf16_kernel.mojo`; bits in `a` alone are widened once and take `matmul`'s plans): bits on either side or both, float32 on the other | `'bfloat16'` | nearest, ties to even; overflow is the infinity; no scale | float32, `matmul`'s order |
| FP16 | `linalg.to_fp16`, `from_fp16`: float16 numbers, one scale byte an array | `linalg.matmul_fp16`: takes float32, rounds each array with one scale | `'float16'` | nearest, ties to even; saturates at 65504 | float32, `matmul`'s order |
| FP8 E4M3, E5M2 | `linalg.to_fp8`, `from_fp8`: one scale byte an array | `linalg.matmul_fp8`: codes or float32 on either side | `'fp8'`: E4M3 forward, E5M2 for the gradient | nearest, ties to even; saturates, or NaN / infinity with `saturate=False` | float32, `matmul`'s order |
| FP4 E2M1 | `linalg.to_fp4`, `from_fp4`: two codes a byte, each row from a byte on, one scale byte an array | `linalg.matmul_fp4`: takes float32, one scale an array | `'fp4'` | nearest, ties to even; saturates at 6; a NaN makes the scale NaN | float32, `matmul`'s order |
| MXFP8 | `linalg.to_mxfp8`, `from_mxfp8`: a scale byte every 32 elements of a row | `linalg.matmul_mxfp8`: `a @ b.T`, codes or float32 on either side, an element format each (`operand_gemm_kernel` with the blocks' scales) | `'mxfp8'`: E4M3 forward, E5M2 for the gradient; each tensor packed by the rows and by the columns its products read (`BLOCKS`) | as FP8 | float32, `matmul`'s order; each element at its block's scale, no scale on a sum |
| MXFP4 | `linalg.to_mxfp4`, `from_mxfp4`: the same, two codes a byte | `linalg.matmul_mxfp4`: the same; an odd row with the 0 of its last byte | `'mxfp4'`: as `'mxfp8'` | as FP4; a NaN makes its block NaN | as MXFP8 |
| INT15 | `linalg.quantize_int15`, `dequantize_int15`: two int8 planes, one exponent a row | `linalg.matmul_int15`: `a @ b.T` | `'int15'`: one exponent a tensor | nearest, ties to even, clamped to -16383 .. 16383; a NaN makes its row NaN | exact int64, float32 once; at most 65,536 steps |
| INT8 | `linalg.quantize_int8`, `dequantize_int8`: one exponent a row; `lowbit.pack` with `'int8'` | `linalg.matmul_int8`: `a @ b.T` | `'int8'`: one exponent a tensor | nearest, ties to even, clamped to -127 .. 127; a NaN makes its row NaN | exact int32, float32 once; at most 131,072 steps |
| INT4 | `linalg.quantize_int4`, `dequantize_int4`: two codes a byte, one exponent a row | `linalg.matmul_int4`: `a @ b.T`, codes or float32 on either side; one exponent a tensor and any orientation inside the library (`operand_product_native` with `OPERAND_I4`) | `'int4'`: one exponent a tensor | int8's rounding, clamped to -7 .. 7; a NaN makes its row NaN | exact int32, float32 once; at most 33,554,430 steps |

Tests of each format, in `src/core/schema/verify_lanes.d/`: `linalg_w950.json` (FP8), `linalg_w946.json` (MXFP8, MXFP4),
`linalg_w970.json` (FP16, FP4, FP64), `linalg_int4_w1319.json` (INT4), `linalg_mx_w1320.json` (the MXFP8 and MXFP4 products,
the FP16 and FP4 conversions), `formats_w1331.json` (BF16's bits on the left and its gradients), `formats_w1323.json` (exact numbers, half
units and packed sizes of all of them), `formats_w1332.json` (INT15 rows at 2^-120 and 2^100), `coverage_w985_linalg.json` (the ends of all of them), `mlp_w951.json`, `mlp_w970.json`,
`mlp_w987.json`, `mlp_int4_w1321.json`, `mlp_mx_w1322.json` and `coverage_w985_mlp_*.json` (training), `linalg_forms_w1248.json` (gradients),
`formats_w1339.json` (the left operand's element format, a gradient beside a NaN), `residency_gen_linalg.json` and
`residency_w1283_linalg.json` (no array crosses between host and device). Native checks, in
`src/checks/native_tests/`: `fp8_gemm_check`, `fp8_gemm_gpu`, `fp8_mlp_check`, `mx_formats_check`, `operand_formats_check`,
`operand_formats_gpu`, `int8_linalg`, `lowbit_oracles`, `oracle_lowbit`. The fault arms: `src/gemm/sabotage/`,
`src/sequence/sabotage/` and `src/decomposition/checks/sabotage/`, listed in `tools/identity_lanes/coverage_sabotage.tsv`.

## What is there and what is missing

P: present. PART: partial, what is missing below. A: absent. n/a: the format needs none.

| Format | Pack | Unpack | Product | Training | Gradient of the product | Verify | Fault arm | No transfer | Every language |
|---|---|---|---|---|---|---|---|---|---|
| FP64 | n/a | n/a | P | P | P | P | P | P | P |
| FP32 | n/a | n/a | P | P | P | P | P | P | P |
| BF16 | P | P | P | P | P | P | P | P | P |
| FP16 | P | P | P | P | P | P | P | P | P |
| FP8 E4M3 / E5M2 | P | P | P | P | P | P | P | P | P |
| FP4 E2M1 | P | P | P | P | P | P | P | P | P |
| MXFP8 | P | P | P | P | P | P | P | P | P |
| MXFP4 | P | P | P | P | P | P | P | P | P |
| INT15 | P | P | P | P | P | P | P | P | P |
| INT8 | P | P | P | P | P | P | P | P | P |
| INT4 | P | P | P | P | P | P | P | P | P |

- BF16, gradient: in the operand given as float32 numbers, `a` or `b`; the other is bits (two float32 operands are
  `matmul`'s).
- A NaN, one rule: a format whose codes have a NaN keeps it as an element (BF16, FP16, FP8, MXFP8). One whose codes have
  none makes the smallest group that shares a scale NaN: the row of INT4, INT8 and INT15 (the exponent 2147483647, the
  codes 0; `src/checks/integer_codes.mojo`), the block of MXFP4, the array of FP4 and of every one-scale operand.
- Stored codes, one form: what a code array needs beside it is an argument of its own, by name: `scale_a`, `scales_a`,
  `exponents_a`, `lo_a`, and the same for `b`.
- MXFP8 and MXFP4 have no kind of their own in `src/core/operand_kinds.mojo`: a block's elements are the kinds of FP8 and FP4,
  and what differs is where the scale of an element is read (one byte a tensor, or one every 32 elements of a row).
- MXFP8 and MXFP4, a row of c elements, c no multiple of 32: the last block is short and has its own scale byte; stored are c
  code bytes (ceil(c / 2) in 4 bits) and ceil(c / 32) scale bytes. The specification (6.2) assumes rows padded to whole
  blocks. The numbers agree: the scale is taken from the largest magnitude, which a zero never raises, so a padded block has
  the short one's scale and elements (`mx_pack_block`).
- FP8 and MXFP8, a number past the largest element: the specification (5.3.1) asks for both of its methods. `saturate=True`, the
  default of `to_fp8` and `to_mxfp8`, is SAT; `saturate=False` is OVF, a NaN in E4M3 and an infinity in E5M2 (`mx_limit`). The
  products and training saturate. 4-bit elements only saturate, as the specification requires.
- Every language: the packages are generated from the schema, so a public function is in all of them.

## The record: accuracy, model quality, memory

`tools/ops/format_record.py` asks the public functions the same questions in every format and writes
[docs/tests/latest/format_record.md](../tests/latest/format_record.md) and, unrounded and with the SHA-256 of the answers behind each
number, `format_record.tsv`. Bitwise identity shows that a result can be reproduced; the record shows what accuracy is given up for
what memory. It has no speed in it, and in `identical` mode it does not depend on the machine: `--compare` holds two devices' records
against each other.

| Table | What its numbers are |
|---|---|
| Packing and unpacking, largest and root mean square | \|y - x\| / \|x\| of numbers packed and read back: near each other, at the top of a scale, over 24 powers of two, about float32's least normal number, and beside one large outlier, where one scale an array, a row or a block differ most |
| Matrix product | the error of `a @ b.T` against the exact sums, for short and long sums, rows and columns of unequal size, and sums that cancel |
| A model trained in the format | the final loss and the held-out score of one small network a task; only `operand_format` differs. The start, the shuffling and the steps are the same; the order of a sum is not, between float32 and the reduced formats, so their last digits can differ without any rounding of the operands |
| Weights held in the format | the held-out score of the float32 network with its weights packed and read back |
| Memory: the weights | the codes' and the scales' bytes, by the layout and as the arrays measure |
| Memory: a training step | the float32 weights, gradient and optimizer's state that every reduced format keeps, and the rounded arrays beside them: training takes more memory in a reduced format, not less |
| Hashes | one a format and table, the same on every device |

A new format is a row of the tool's `FORMATS`, its calls in `Library`, and its row in `core/operand_formats.mojo` if it trains
(`tools/tests/test_format_record.py` compares the two lists).
