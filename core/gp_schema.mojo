# SPDX-License-Identifier: Apache-2.0
"""THE GAUSSIAN PROCESS SCHEMA'S FINISH (lane SCHEMA-READER, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C18 and the
FILE FIX row "kernel_table"): the default kernel's postfix table written after the header words, as the Python door
builds it for `kernel=None` (bindings/gp_regressor_native_door.mojo `_gpr_default_kernel`:
`ConstantKernel(1.0, "fixed") * RBF(1.0, "fixed")`; the classifier's default is the same product, its targets 0).

The C path takes no kernel object yet (gp.json `kernel`: "c_refuse_unless_default"), so the kernel is always the
default here. Its words (gaussian_process/gp_member.mojo NEW PARAMETER WORDS): 8 N = 3 postfix nodes, 9 S = 1
length-scale word, 10 F = 0 free values, 11 B = 0 bound words; then kinds [CONST, RBF, PROD], parameters [1.0, 0.0,
0.0] (the constant's value; RBF and the product carry none: bindings/mojolearn/_gp_impl.py's leaf layouts), lengths
[0, 1, 0], scales [1.0], targets [0, 0, 0]. Word 3 (optimize) is 0: optimizer='fmin_l_bfgs_b' optimises the free
hyperparameters and the default kernel has none (both "fixed"), the door's `and_kernel_free` rule.

Python-free; once per construction. Serial by nature.
"""

#: gaussian_process/checks/kernels.mojo GP_K_* (the member's node kind codes), the three the default kernel uses
comptime _GP_K_CONST = 0
comptime _GP_K_RBF = 2
comptime _GP_K_PROD = 5
#: gaussian_process/gp_member.mojo `_HEADER`
comptime GP_SCHEMA_HEADER = 12


def gp_schema_finish(kind: Int, mut words: List[Float64]) raises:
    """The default kernel's table after the header (module note). `kind` 0 regressor, 1 classifier: the same
    fixed product for both."""
    if len(words) < GP_SCHEMA_HEADER:
        raise Error("RuntimeError: mojolearn core: the Gaussian process schema packs " + String(GP_SCHEMA_HEADER)
            + " header words, got " + String(len(words)))
    if len(words) > GP_SCHEMA_HEADER:
        words.resize(GP_SCHEMA_HEADER, 0.0)
    words[3] = 0.0  # optimize: the default kernel has no free hyperparameter
    words[8] = 3.0
    words[9] = 1.0
    words[10] = 0.0
    words[11] = 0.0
    words.append(Float64(_GP_K_CONST))  # kinds
    words.append(Float64(_GP_K_RBF))
    words.append(Float64(_GP_K_PROD))
    words.append(1.0)  # parameters: the constant's value
    words.append(0.0)
    words.append(0.0)
    words.append(0.0)  # lengths: RBF's one length scale
    words.append(1.0)
    words.append(0.0)
    words.append(1.0)  # scales: RBF's length_scale
    words.append(0.0)  # targets: every node fixed
    words.append(0.0)
    words.append(0.0)
    _ = kind
