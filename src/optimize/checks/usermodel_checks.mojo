# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Native checks of mojolearn.optimize.UserObjective (lane nf-usermodels, 2026-12-01). Suite bodies only
(`run_checks`); the TestSuite entry is usermodel/checks/usermodel_check.mojo.

    the bowl      f = 1/2 |x - c|^2 with c = (1, -2) (a user program): L-BFGS from (0, 0) reaches c within 1e-4
                  (its gradient is the program's reverse sweep) and Nelder-Mead within 1e-3; status 0 for both
    the columns   on a GPU build the device column's x, jac and info words equal the host column's
"""
from checks.native_tests.testsuite_cases import CPU_COLUMN_BUILD, require, assert_same_words
from optimize.words import OPT_OP_MINIMIZE, MIN_LBFGS, MIN_NELDER_MEAD, MI_LEN, MI_STATUS, MIN_SUCCESS
from optimize.host.native import optimize_native_operation as host_operation
from optimize.native import optimize_native_operation as device_operation
from optimize.usermodel_objective import OBJ_USER, user_scratch
from usermodel.checks.usermodel_suite import Rec
from usermodel.lower import um_lower_record


def bowl_record() -> Rec:
    """inputs [x (2,)], parameters [c (2,)]: 1/2 sum((x - c)^2)."""
    var r = Rec()
    r.put(1)
    r.shape1(2)
    r.put(1)
    r.shape1(2)
    r.put(4)
    var none = List[Int]()
    var nf = List[Float32]()
    var a0: List[Int] = [0, -1]
    r.node(3, a0, none, nf)
    var a1: List[Int] = [1, 1]
    r.node(4, a1, none, nf)
    var a2: List[Int] = [2]
    var ax: List[Int] = [-1]
    r.node(15, a2, ax, nf)
    var a3: List[Int] = [3]
    var half: List[Float32] = [0.5]
    r.node(12, a3, none, half)
    r.put(1)
    r.put(4)
    r.shape2(1, 1)
    return r^


def _minimize_user(plan: List[Float32], x0: List[Float32], n: Int, method: Int, maxiter: Int) raises -> List[Float32]:
    """One problem over the plan; returns x then the info row. On the GPU build the device column must equal the
    host column word for word."""
    var stub: List[Float32] = [0.0]
    var m = user_scratch(Int(plan.unsafe_ptr()))
    var ints: List[Int] = [n, m, 1, method, OBJ_USER, maxiter, 200 * n * 10, 10, 20, n, 0, 0, 0, 0, 0, 0, 0]  # MW_BOUNDED 0, MW_ADAPTIVE 0, MW_EACH 0
    var floats: List[Float64] = [1e-5, 2.220446049250313e-09, 1e-4, 1e-4, 0.0]
    var x = List[Float32](length=n, fill=Float32(-7))
    var g = List[Float32](length=n, fill=Float32(-7))
    var info = List[Float32](length=MI_LEN, fill=Float32(-7))
    var a: List[Int] = [Int(x0.unsafe_ptr()), Int(plan.unsafe_ptr()), Int(stub.unsafe_ptr()), Int(x.unsafe_ptr()),
                        Int(g.unsafe_ptr()), Int(info.unsafe_ptr()), Int(x0.unsafe_ptr())]
    _ = host_operation(OPT_OP_MINIMIZE, a, ints, floats)
    comptime if not CPU_COLUMN_BUILD:
        var dx = List[Float32](length=n, fill=Float32(-9))
        var dg = List[Float32](length=n, fill=Float32(-9))
        var di = List[Float32](length=MI_LEN, fill=Float32(-9))
        var c: List[Int] = [Int(x0.unsafe_ptr()), Int(plan.unsafe_ptr()), Int(stub.unsafe_ptr()), Int(dx.unsafe_ptr()),
                            Int(dg.unsafe_ptr()), Int(di.unsafe_ptr()), Int(x0.unsafe_ptr())]
        _ = device_operation(OPT_OP_MINIMIZE, c, ints, floats)
        assert_same_words[DType.float32](dx, x, "user minimize x: device vs host column")
        if method == MIN_LBFGS:
            assert_same_words[DType.float32](dg, g, "user minimize jac: device vs host column")
        assert_same_words[DType.float32](di, info, "user minimize info: device vs host column")
    for t in range(MI_LEN):
        x.append(info[t])
    _ = len(stub)
    return x^


def check_user_bowl() raises:
    var r = bowl_record()
    var c: List[Float32] = [1.0, -2.0]
    var plan = um_lower_record(r.xi, r.xf, c, "bowl")
    var x0: List[Float32] = [0.0, 0.0]
    var lb = _minimize_user(plan, x0, 2, MIN_LBFGS, 100)
    require(Int(lb[2 + MI_STATUS]) == MIN_SUCCESS, "user lbfgs: status " + String(lb[2 + MI_STATUS]))
    require(abs(Float64(lb[0]) - 1.0) < 1e-4 and abs(Float64(lb[1]) + 2.0) < 1e-4, "user lbfgs: x reaches c")
    var nm = _minimize_user(plan, x0, 2, MIN_NELDER_MEAD, 400)
    require(Int(nm[2 + MI_STATUS]) == MIN_SUCCESS, "user nelder-mead: status " + String(nm[2 + MI_STATUS]))
    require(abs(Float64(nm[0]) - 1.0) < 1e-3 and abs(Float64(nm[1]) + 2.0) < 1e-3, "user nelder-mead: x near c")


def run_checks() raises:
    check_user_bowl()
    print("optimize user objective: all checks passed")
