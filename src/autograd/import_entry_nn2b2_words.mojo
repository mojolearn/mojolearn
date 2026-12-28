# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The import functions' table words (sub-lane split-stack-nn, round 3 untangle, 2026-12-08): moved UNCHANGED out of
autograd/import_entry_nn2b2.mojo, which imports them back, so the route row (core/function_rows_nn2b.mojo) names the
table without compiling the importer. A LEAF: constants only, no import."""

comptime NN2B2_IMPORT_ABI = "mojolearn.nn.import.v1"
comptime NN2B2_IMPORT_OPERATION_COUNT = 3  # lane onnx-port: + exporters.onnx.write (operation 2)
comptime NN2B2_IMPORT_ADDRESSES = 4
comptime NN2B2_IMPORT_INTS = 6  # lane w965: + import_model's source form (int 4); lane w1030: + its session (int 5)
#: int 4 of import_model when its source is the model file's bytes, lent at address 0, not a path there (the count word
#: core/function_call.mojo FUNCTION_TEXT_BYTES writes for a byte string)
comptime NN2B2_IMPORT_SOURCE_BYTES = -1
# the table's codes carry the table's stem (`NN2B2_IMPORT_OP_*`): the word counts above are not codes (hand-numbers,
# 2026-12-08: the count 2 was right; the codes were named so a reader of the table found them)
comptime NN2B2_IMPORT_OP_IMPORT = 0
comptime NN2B2_IMPORT_OP_READ = 1
comptime NN2B2_IMPORT_OP_WRITE = 2  # lane onnx-port: exporters.onnx.write(estimator, path)
