# SPDX-License-Identifier: Apache-2.0
"""RUN of `bindings/maxabs_native.mojo` (wave 8 run split): the MaxAbsScaler fit's x_prep
stage program as typed Mojo. Imports no Python. The binding keeps UNPACK (the
fields, entries and the arena layout words), runs the program through the
shared transport and keeps PACK (the fitted arrays), as before."""
from core.preprocessing_program import prep_program_stage as _stage


def _maxabs_fit_program(mut program: List[Int32], work: Bool, fused: Bool, n: Int, d: Int,
                        blocks: Int, host: Int, sc: Int, dest: Int) -> Int:
    """The column maxima of |X| in 2048-row blocks, the scale and, with
    `fused` (fit_transform), the affine stage into `dest`. Returns the
    max_abs_ offset; the scale is at `sc`."""
    # TOMBSTONE: the unblocked order (one thread per column, stages 1 + 4; kept only for the native checks after
    # MOJOLEARN_XPREP_BLOCKED went) deleted 2026-12-02 by lane/dead-ops; recoverable at 784e476c5c.
    var part = host if work else sc+d
    var ma = sc+d if work else part+5*blocks*d
    _stage(program,124,blocks*d,0,n,d,part,blocks)
    _stage(program,128,d,part,blocks,d,ma,sc)
    if fused:
        _stage(program,3,n*d,0,n*d,d,-1,sc,dest)
    return ma
