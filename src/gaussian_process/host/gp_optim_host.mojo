# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# SHIPS: compiled into the CPU host library; product, not only a check.
"""The kernel hyperparameter optimizer's state on the host: `gp_optim_items.mojo`'s stages at thread 0 of 1, over lists
where the device (gaussian_process/gp_optim.mojo, gpc_optim.mojo) keeps buffers. ONE driver for the regressor
(gp_host_fit_entries.mojo `_gpr_host_optimize`) and the classifier (gpc_optim_host.mojo); each brings its own
likelihood:

    for run in range(1 + restarts):
        o.start(run, seed_lo, seed_hi)
        while True:
            <the likelihood and its gradient at o.kernel()>
            if o.step(lml, grad, info):
                break
        o.end(run)
    o.finish()"""
from gaussian_process.gp_optim_items import (
    GP_OPT_MAX_ITER, GP_OPT_MAX_LS, GP_OPT_SI_BEST, GP_OPT_SI_LEN, GP_OPT_SI_STOP, gp_opt_final_item, gp_opt_init_item,
    gp_opt_run_end_item, gp_opt_st_len, gp_opt_step_item, gp_opt_theta_map,
)
from gaussian_process.host.gpr_oracle import GPHostKernelSpec

comptime _HP = MutPointer[Float32, MutAnyOrigin]
comptime _HI = MutPointer[Int32, MutAnyOrigin]


@always_inline
def _hp(l: List[Float32]) -> _HP:
    return _HP(unsafe_from_address=Int(l.unsafe_ptr()))


@always_inline
def _hi(l: List[Int32]) -> _HI:
    return _HI(unsafe_from_address=Int(l.unsafe_ptr()))


struct GPHostOptimizer(Movable):
    """`nt` free hyperparameters of `spec`; `bounds` (low, high) per one. The lists never grow, so the stages' pointers
    hold for the driver's life; each method names them again past its stage."""
    var nt: Int
    var evals: Int
    var spec: GPHostKernelSpec  # the kernel as given; `par` and `ls` are what the stages write
    var bounds: List[Float32]
    var tmap: List[Int32]
    var par: List[Float32]
    var ls: List[Float32]
    var st: List[Float32]
    var si: List[Int32]
    var rec: List[Float32]  # n_iter, n_eval, stop, f per run
    var res: List[Float32]  # after `finish`: the winner's theta, then its values
    var lml: List[Float32]

    def __init__(out self, spec: GPHostKernelSpec, free: List[Int32], bounds: List[Float32], nt: Int, restarts: Int):
        self.nt = nt
        self.evals = 0
        self.spec = spec.copy()
        self.bounds = bounds.copy()
        self.tmap = gp_opt_theta_map(spec.kinds, spec.ls_off, spec.ls_len, free)
        self.par = spec.params.copy()
        self.ls = spec.length_scales.copy()
        if len(self.ls) == 0:
            self.ls.append(Float32(1.0))
        self.st = List[Float32](length=gp_opt_st_len(nt), fill=Float32(0.0))
        self.si = List[Int32](length=GP_OPT_SI_LEN, fill=Int32(0))
        self.rec = List[Float32](length=(1 + restarts) * 4, fill=Float32(0.0))
        self.res = List[Float32](length=2 * nt, fill=Float32(0.0))
        self.lml = List[Float32](length=1, fill=Float32(0.0))

    def start(mut self, run: Int, seed_lo: UInt32, seed_hi: UInt32):
        self.evals = 0
        gp_opt_init_item(0, 1, self.nt, _hp(self.st), _hi(self.si), _hi(self.tmap), _hp(self.bounds), _hp(self.par),
                         _hp(self.ls), run, seed_lo, seed_hi)
        self._keep()

    def kernel(self) -> GPHostKernelSpec:
        """The kernel of the next evaluation."""
        var scales = List[Float32]()
        if len(self.spec.length_scales) > 0:
            scales = self.ls.copy()
        return GPHostKernelSpec(self.spec.kinds.copy(), self.par.copy(), self.spec.ls_off.copy(),
                                self.spec.ls_len.copy(), scales^)

    def step(mut self, lml: Float32, grad: List[Float32], info: Int) raises -> Bool:
        """After an evaluation: `grad` holds nt values (read only with `info` 0). True when the run has stopped."""
        self.evals += 1
        if self.evals > GP_OPT_MAX_ITER * (GP_OPT_MAX_LS + 1) + 2:
            raise Error("gpr_optimize: the optimizer passed its evaluation cap without a stop word")
        self.lml[0] = lml
        gp_opt_step_item(0, 1, self.nt, _hp(self.st), _hi(self.si), _hi(self.tmap), _hp(self.par), _hp(self.ls),
                         _hp(self.lml), _hp(grad), info)
        _ = len(grad)
        self._keep()
        return Int(self.si[GP_OPT_SI_STOP]) != 0

    def end(mut self, run: Int):
        gp_opt_run_end_item(0, 1, self.nt, _hp(self.st), _hi(self.si), _hp(self.rec), run)
        self._keep()

    def finish(mut self):
        gp_opt_final_item(0, 1, self.nt, _hp(self.st), _hi(self.tmap), _hp(self.par), _hp(self.ls), _hp(self.res))
        self._keep()

    def best(self) -> Int:
        """The winning run."""
        return Int(self.si[GP_OPT_SI_BEST])

    @always_inline
    def _keep(self):
        _ = len(self.st)
        _ = len(self.si)
        _ = len(self.tmap)
        _ = len(self.bounds)
        _ = len(self.par)
        _ = len(self.ls)
        _ = len(self.rec)
        _ = len(self.res)
        _ = len(self.lml)
