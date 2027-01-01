# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE HOME OF THE EXPLICIT RUNGE-KUTTA TABLEAUS (lane w883, 2026-12-25: moved here whole from
optimize/ivp_tableau.mojo, lane w741's RK23 and DOP853 words, and from pkpd/ode_bodies.mojo, RK45's constants; no number
was retyped). scipy's explicit pairs: RK45 (Dormand and Prince, 5(4), with Shampine's quartic dense output), RK23
(Bogacki and Shampine, 3(2)) and DOP853 (Hairer, Norsett and Wanner's 8(5, 3) with its seventh-order interpolant), from
scipy/integrate/_ivp/rk.py and dop853_coefficients.py; each word the nearest the written number.

THE WORD W of a tableau is the integration's (lane S10; usermodel/arith.mojo's two): DType.float32, the default, or
DType.uint64, a binary64 number in 64 bits (core/d64_words.mojo: Apple's kernels hold no float64). One table of numbers.

WHO READS IT: the one stepper (pkpd/ode_bodies.mojo: RK45's as the inlined functions `rk45_*`, the other two as the
words below, lent after a call's tolerances), integrate.solve_ivp's request (optimize/ivp_fn_entry.mojo), the dense
output (optimize/dense_steps.mojo), astro's orbit propagator (astro/orbit.mojo) and the derivative rule of solve_ivp
as a function node (optimize/rules_solvers.mojo). It imports nothing of the library, so every unit that names it compiles
the same numbers. State: none.

THE WORDS of RK23's and DOP853's tableau, W the rows of K (4, and 16):
  A      W rows of W words; row STAGES is B (the last stage is the step itself), DOP853's rows 13 .. 15 its extra stages
  C      W words, the stage times (`rk_tab_c`)
  E      W words (`rk_tab_e`); DOP853: E5, then E3, W words each
  dense  (`rk_tab_dense`) RK23: P, 4 rows of 3 words; DOP853: D, 4 rows of W words"""
from std.memory import bitcast


@always_inline
def _word[W: DType](x: Float64) -> Scalar[W]:
    """A number of a tableau as the word W: the host's, which makes the lists below."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](bitcast[DType.uint64](x))
    else:
        return rebind[Scalar[W]](Float32(x))


@always_inline
def rk_number[W: DType, X: Float64]() -> Scalar[W]:
    """The number X as the word W, made at compile time: RK45's coefficients (and the step's own constants,
    pkpd/width_steps.mojo) stand in the kernels' code, and an Apple kernel holds no float64."""
    comptime if W == DType.uint64:
        comptime wide = bitcast[DType.uint64](X)
        return rebind[Scalar[W]](wide)
    else:
        comptime single = Float32(X)
        return rebind[Scalar[W]](single)


@always_inline
def rk_tab_c(w: Int) -> Int:
    return w * w


@always_inline
def rk_tab_e(w: Int) -> Int:
    return w * w + w


@always_inline
def rk_tab_dense(two_errors: Bool, w: Int) -> Int:
    """Where the dense output's words begin; `two_errors`: DOP853, whose E holds two rows."""
    return w * w + (3 * w if two_errors else 2 * w)


def rk23_words[W: DType = DType.float32]() -> List[Scalar[W]]:
    var t = List[Scalar[W]](length=rk_tab_dense(False, 4) + 12, fill=_word[W](0))
    t[4] = _word[W](1.0 / 2.0)
    t[9] = _word[W](3.0 / 4.0)
    t[12] = _word[W](2.0 / 9.0)  # row 3: B
    t[13] = _word[W](1.0 / 3.0)
    t[14] = _word[W](4.0 / 9.0)
    var c = rk_tab_c(4)
    t[c + 1] = _word[W](1.0 / 2.0)
    t[c + 2] = _word[W](3.0 / 4.0)
    t[c + 3] = _word[W](1.0)
    var e = rk_tab_e(4)
    t[e] = _word[W](5.0 / 72.0)
    t[e + 1] = _word[W](-1.0 / 12.0)
    t[e + 2] = _word[W](-1.0 / 9.0)
    t[e + 3] = _word[W](1.0 / 8.0)
    var p = rk_tab_dense(False, 4)
    t[p] = _word[W](1.0)
    t[p + 1] = _word[W](-4.0 / 3.0)
    t[p + 2] = _word[W](5.0 / 9.0)
    t[p + 4] = _word[W](1.0)
    t[p + 5] = _word[W](-2.0 / 3.0)
    t[p + 7] = _word[W](4.0 / 3.0)
    t[p + 8] = _word[W](-8.0 / 9.0)
    t[p + 10] = _word[W](-1.0)
    t[p + 11] = _word[W](1.0)
    return t^


def dop853_words[W: DType = DType.float32]() -> List[Scalar[W]]:
    var t = List[Scalar[W]](length=rk_tab_dense(True, 16) + 64, fill=_word[W](0))
    # A, rows of 16
    t[16] = _word[W](5.26001519587677318785587544488e-2)
    t[32] = _word[W](1.97250569845378994544595329183e-2)
    t[33] = _word[W](5.91751709536136983633785987549e-2)
    t[48] = _word[W](2.95875854768068491816892993775e-2)
    t[50] = _word[W](8.87627564304205475450678981324e-2)
    t[64] = _word[W](2.41365134159266685502369798665e-1)
    t[66] = _word[W](-8.84549479328286085344864962717e-1)
    t[67] = _word[W](9.24834003261792003115737966543e-1)
    t[80] = _word[W](3.7037037037037037037037037037e-2)
    t[83] = _word[W](1.70828608729473871279604482173e-1)
    t[84] = _word[W](1.25467687566822425016691814123e-1)
    t[96] = _word[W](3.7109375e-2)
    t[99] = _word[W](1.70252211019544039314978060272e-1)
    t[100] = _word[W](6.02165389804559606850219397283e-2)
    t[101] = _word[W](-1.7578125e-2)
    t[112] = _word[W](3.70920001185047927108779319836e-2)
    t[115] = _word[W](1.70383925712239993810214054705e-1)
    t[116] = _word[W](1.07262030446373284651809199168e-1)
    t[117] = _word[W](-1.53194377486244017527936158236e-2)
    t[118] = _word[W](8.27378916381402288758473766002e-3)
    t[128] = _word[W](6.24110958716075717114429577812e-1)
    t[131] = _word[W](-3.36089262944694129406857109825)
    t[132] = _word[W](-8.68219346841726006818189891453e-1)
    t[133] = _word[W](2.75920996994467083049415600797e1)
    t[134] = _word[W](2.01540675504778934086186788979e1)
    t[135] = _word[W](-4.34898841810699588477366255144e1)
    t[144] = _word[W](4.77662536438264365890433908527e-1)
    t[147] = _word[W](-2.48811461997166764192642586468)
    t[148] = _word[W](-5.90290826836842996371446475743e-1)
    t[149] = _word[W](2.12300514481811942347288949897e1)
    t[150] = _word[W](1.52792336328824235832596922938e1)
    t[151] = _word[W](-3.32882109689848629194453265587e1)
    t[152] = _word[W](-2.03312017085086261358222928593e-2)
    t[160] = _word[W](-9.3714243008598732571704021658e-1)
    t[163] = _word[W](5.18637242884406370830023853209)
    t[164] = _word[W](1.09143734899672957818500254654)
    t[165] = _word[W](-8.14978701074692612513997267357)
    t[166] = _word[W](-1.85200656599969598641566180701e1)
    t[167] = _word[W](2.27394870993505042818970056734e1)
    t[168] = _word[W](2.49360555267965238987089396762)
    t[169] = _word[W](-3.0467644718982195003823669022)
    t[176] = _word[W](2.27331014751653820792359768449)
    t[179] = _word[W](-1.05344954667372501984066689879e1)
    t[180] = _word[W](-2.00087205822486249909675718444)
    t[181] = _word[W](-1.79589318631187989172765950534e1)
    t[182] = _word[W](2.79488845294199600508499808837e1)
    t[183] = _word[W](-2.85899827713502369474065508674)
    t[184] = _word[W](-8.87285693353062954433549289258)
    t[185] = _word[W](1.23605671757943030647266201528e1)
    t[186] = _word[W](6.43392746015763530355970484046e-1)
    # row 12: B
    t[192] = _word[W](5.42937341165687622380535766363e-2)
    t[197] = _word[W](4.45031289275240888144113950566)
    t[198] = _word[W](1.89151789931450038304281599044)
    t[199] = _word[W](-5.8012039600105847814672114227)
    t[200] = _word[W](3.1116436695781989440891606237e-1)
    t[201] = _word[W](-1.52160949662516078556178806805e-1)
    t[202] = _word[W](2.01365400804030348374776537501e-1)
    t[203] = _word[W](4.47106157277725905176885569043e-2)
    # rows 13 to 15: the interpolant's stages
    t[208] = _word[W](5.61675022830479523392909219681e-2)
    t[214] = _word[W](2.53500210216624811088794765333e-1)
    t[215] = _word[W](-2.46239037470802489917441475441e-1)
    t[216] = _word[W](-1.24191423263816360469010140626e-1)
    t[217] = _word[W](1.5329179827876569731206322685e-1)
    t[218] = _word[W](8.20105229563468988491666602057e-3)
    t[219] = _word[W](7.56789766054569976138603589584e-3)
    t[220] = _word[W](-8.298e-3)
    t[224] = _word[W](3.18346481635021405060768473261e-2)
    t[229] = _word[W](2.83009096723667755288322961402e-2)
    t[230] = _word[W](5.35419883074385676223797384372e-2)
    t[231] = _word[W](-5.49237485713909884646569340306e-2)
    t[234] = _word[W](-1.08347328697249322858509316994e-4)
    t[235] = _word[W](3.82571090835658412954920192323e-4)
    t[236] = _word[W](-3.40465008687404560802977114492e-4)
    t[237] = _word[W](1.41312443674632500278074618366e-1)
    t[240] = _word[W](-4.28896301583791923408573538692e-1)
    t[245] = _word[W](-4.69762141536116384314449447206)
    t[246] = _word[W](7.68342119606259904184240953878)
    t[247] = _word[W](4.06898981839711007970213554331)
    t[248] = _word[W](3.56727187455281109270669543021e-1)
    t[252] = _word[W](-1.39902416515901462129418009734e-3)
    t[253] = _word[W](2.9475147891527723389556272149)
    t[254] = _word[W](-9.15095847217987001081870187138)
    var c = rk_tab_c(16)
    t[c + 1] = _word[W](0.526001519587677318785587544488e-01)
    t[c + 2] = _word[W](0.789002279381515978178381316732e-01)
    t[c + 3] = _word[W](0.118350341907227396726757197510)
    t[c + 4] = _word[W](0.281649658092772603273242802490)
    t[c + 5] = _word[W](1.0 / 3.0)
    t[c + 6] = _word[W](0.25)
    t[c + 7] = _word[W](4.0 / 13.0)
    t[c + 8] = _word[W](0.651282051282051282051282051282)
    t[c + 9] = _word[W](0.6)
    t[c + 10] = _word[W](6.0 / 7.0)
    t[c + 11] = _word[W](1.0)
    t[c + 12] = _word[W](1.0)
    t[c + 13] = _word[W](0.1)
    t[c + 14] = _word[W](0.2)
    t[c + 15] = _word[W](7.0 / 9.0)
    var e5 = rk_tab_e(16)
    t[e5] = _word[W](0.1312004499419488073250102996e-1)
    t[e5 + 5] = _word[W](-0.1225156446376204440720569753e+1)
    t[e5 + 6] = _word[W](-0.4957589496572501915214079952)
    t[e5 + 7] = _word[W](0.1664377182454986536961530415e+1)
    t[e5 + 8] = _word[W](-0.3503288487499736816886487290)
    t[e5 + 9] = _word[W](0.3341791187130174790297318841)
    t[e5 + 10] = _word[W](0.8192320648511571246570742613e-1)
    t[e5 + 11] = _word[W](-0.2235530786388629525884427845e-1)
    var e3 = e5 + 16  # B less the third-order weights
    t[e3] = _word[W](5.42937341165687622380535766363e-2 - 0.244094488188976377952755905512)
    t[e3 + 5] = _word[W](4.45031289275240888144113950566)
    t[e3 + 6] = _word[W](1.89151789931450038304281599044)
    t[e3 + 7] = _word[W](-5.8012039600105847814672114227)
    t[e3 + 8] = _word[W](3.1116436695781989440891606237e-1 - 0.733846688281611857341361741547)
    t[e3 + 9] = _word[W](-1.52160949662516078556178806805e-1)
    t[e3 + 10] = _word[W](2.01365400804030348374776537501e-1)
    t[e3 + 11] = _word[W](4.47106157277725905176885569043e-2 - 0.220588235294117647058823529412e-1)
    var d = rk_tab_dense(True, 16)
    t[d] = _word[W](-0.84289382761090128651353491142e+1)
    t[d + 5] = _word[W](0.56671495351937776962531783590)
    t[d + 6] = _word[W](-0.30689499459498916912797304727e+1)
    t[d + 7] = _word[W](0.23846676565120698287728149680e+1)
    t[d + 8] = _word[W](0.21170345824450282767155149946e+1)
    t[d + 9] = _word[W](-0.87139158377797299206789907490)
    t[d + 10] = _word[W](0.22404374302607882758541771650e+1)
    t[d + 11] = _word[W](0.63157877876946881815570249290)
    t[d + 12] = _word[W](-0.88990336451333310820698117400e-1)
    t[d + 13] = _word[W](0.18148505520854727256656404962e+2)
    t[d + 14] = _word[W](-0.91946323924783554000451984436e+1)
    t[d + 15] = _word[W](-0.44360363875948939664310572000e+1)
    d += 16
    t[d] = _word[W](0.10427508642579134603413151009e+2)
    t[d + 5] = _word[W](0.24228349177525818288430175319e+3)
    t[d + 6] = _word[W](0.16520045171727028198505394887e+3)
    t[d + 7] = _word[W](-0.37454675472269020279518312152e+3)
    t[d + 8] = _word[W](-0.22113666853125306036270938578e+2)
    t[d + 9] = _word[W](0.77334326684722638389603898808e+1)
    t[d + 10] = _word[W](-0.30674084731089398182061213626e+2)
    t[d + 11] = _word[W](-0.93321305264302278729567221706e+1)
    t[d + 12] = _word[W](0.15697238121770843886131091075e+2)
    t[d + 13] = _word[W](-0.31139403219565177677282850411e+2)
    t[d + 14] = _word[W](-0.93529243588444783865713862664e+1)
    t[d + 15] = _word[W](0.35816841486394083752465898540e+2)
    d += 16
    t[d] = _word[W](0.19985053242002433820987653617e+2)
    t[d + 5] = _word[W](-0.38703730874935176555105901742e+3)
    t[d + 6] = _word[W](-0.18917813819516756882830838328e+3)
    t[d + 7] = _word[W](0.52780815920542364900561016686e+3)
    t[d + 8] = _word[W](-0.11573902539959630126141871134e+2)
    t[d + 9] = _word[W](0.68812326946963000169666922661e+1)
    t[d + 10] = _word[W](-0.10006050966910838403183860980e+1)
    t[d + 11] = _word[W](0.77771377980534432092869265740)
    t[d + 12] = _word[W](-0.27782057523535084065932004339e+1)
    t[d + 13] = _word[W](-0.60196695231264120758267380846e+2)
    t[d + 14] = _word[W](0.84320405506677161018159903784e+2)
    t[d + 15] = _word[W](0.11992291136182789328035130030e+2)
    d += 16
    t[d] = _word[W](-0.25693933462703749003312586129e+2)
    t[d + 5] = _word[W](-0.15418974869023643374053993627e+3)
    t[d + 6] = _word[W](-0.23152937917604549567536039109e+3)
    t[d + 7] = _word[W](0.35763911791061412378285349910e+3)
    t[d + 8] = _word[W](0.93405324183624310003907691704e+2)
    t[d + 9] = _word[W](-0.37458323136451633156875139351e+2)
    t[d + 10] = _word[W](0.10409964950896230045147246184e+3)
    t[d + 11] = _word[W](0.29840293426660503123344363579e+2)
    t[d + 12] = _word[W](-0.43533456590011143754432175058e+2)
    t[d + 13] = _word[W](0.96324553959188282948394950600e+2)
    t[d + 14] = _word[W](-0.39177261675615439165231486172e+2)
    t[d + 15] = _word[W](-0.14972683625798562581422125276e+3)
    return t^


# ---------------------------------------------------------------- RK45 (Dormand and Prince): scipy RK45.C, A, B, E, P
@always_inline
def rk45_c[W: DType = DType.float32](s: Int) -> Scalar[W]:
    """c_s: stage s (from 1) is at t + c_s h."""
    if s == 1:
        return rk_number[W, 1.0 / 5.0]()
    if s == 2:
        return rk_number[W, 3.0 / 10.0]()
    if s == 3:
        return rk_number[W, 4.0 / 5.0]()
    if s == 4:
        return rk_number[W, 8.0 / 9.0]()
    return rk_number[W, 1.0]()


@always_inline
def rk45_a[W: DType = DType.float32](s: Int, j: Int) -> Scalar[W]:
    """a_sj: stage s (1 .. 5) from stage j < s."""
    if s == 1:
        return rk_number[W, 1.0 / 5.0]()
    if s == 2:
        return rk_number[W, 3.0 / 40.0]() if j == 0 else rk_number[W, 9.0 / 40.0]()
    if s == 3:
        if j == 0:
            return rk_number[W, 44.0 / 45.0]()
        if j == 1:
            return rk_number[W, -56.0 / 15.0]()
        return rk_number[W, 32.0 / 9.0]()
    if s == 4:
        if j == 0:
            return rk_number[W, 19372.0 / 6561.0]()
        if j == 1:
            return rk_number[W, -25360.0 / 2187.0]()
        if j == 2:
            return rk_number[W, 64448.0 / 6561.0]()
        return rk_number[W, -212.0 / 729.0]()
    # s == 5
    if j == 0:
        return rk_number[W, 9017.0 / 3168.0]()
    if j == 1:
        return rk_number[W, -355.0 / 33.0]()
    if j == 2:
        return rk_number[W, 46732.0 / 5247.0]()
    if j == 3:
        return rk_number[W, 49.0 / 176.0]()
    return rk_number[W, -5103.0 / 18656.0]()


@always_inline
def rk45_b[W: DType = DType.float32](j: Int) -> Scalar[W]:
    """b_j of the fifth-order state, j in 0 .. 5."""
    if j == 0:
        return rk_number[W, 35.0 / 384.0]()
    if j == 1:
        return rk_number[W, 0.0]()
    if j == 2:
        return rk_number[W, 500.0 / 1113.0]()
    if j == 3:
        return rk_number[W, 125.0 / 192.0]()
    if j == 4:
        return rk_number[W, -2187.0 / 6784.0]()
    return rk_number[W, 11.0 / 84.0]()


@always_inline
def rk45_e[W: DType = DType.float32](j: Int) -> Scalar[W]:
    """E_j of the error estimate, j in 0 .. 6."""
    if j == 0:
        return rk_number[W, -71.0 / 57600.0]()
    if j == 1:
        return rk_number[W, 0.0]()
    if j == 2:
        return rk_number[W, 71.0 / 16695.0]()
    if j == 3:
        return rk_number[W, -71.0 / 1920.0]()
    if j == 4:
        return rk_number[W, 17253.0 / 339200.0]()
    if j == 5:
        return rk_number[W, -22.0 / 525.0]()
    return rk_number[W, 1.0 / 40.0]()


@always_inline
def rk45_p[W: DType = DType.float32](s: Int, q: Int) -> Scalar[W]:
    """SciPy RK45.P[s, q] (Shampine's c6-optimal quartic dense output)."""
    if s == 0:
        if q == 0:
            return rk_number[W, 1.0]()
        if q == 1:
            return rk_number[W, -8048581381.0 / 2820520608.0]()
        if q == 2:
            return rk_number[W, 8663915743.0 / 2820520608.0]()
        return rk_number[W, -12715105075.0 / 11282082432.0]()
    if s == 1:
        return rk_number[W, 0.0]()
    if q == 0:
        return rk_number[W, 0.0]()
    if s == 2:
        if q == 1:
            return rk_number[W, 131558114200.0 / 32700410799.0]()
        if q == 2:
            return rk_number[W, -68118460800.0 / 10900136933.0]()
        return rk_number[W, 87487479700.0 / 32700410799.0]()
    if s == 3:
        if q == 1:
            return rk_number[W, -1754552775.0 / 470086768.0]()
        if q == 2:
            return rk_number[W, 14199869525.0 / 1410260304.0]()
        return rk_number[W, -10690763975.0 / 1880347072.0]()
    if s == 4:
        if q == 1:
            return rk_number[W, 127303824393.0 / 49829197408.0]()
        if q == 2:
            return rk_number[W, -318862633887.0 / 49829197408.0]()
        return rk_number[W, 701980252875.0 / 199316789632.0]()
    if s == 5:
        if q == 1:
            return rk_number[W, -282668133.0 / 205662961.0]()
        if q == 2:
            return rk_number[W, 2019193451.0 / 616988883.0]()
        return rk_number[W, -1453857185.0 / 822651844.0]()
    # s == 6
    if q == 1:
        return rk_number[W, 40617522.0 / 29380423.0]()
    if q == 2:
        return rk_number[W, -110615467.0 / 29380423.0]()
    return rk_number[W, 69997945.0 / 29380423.0]()
