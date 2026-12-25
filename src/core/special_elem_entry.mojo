# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ENTRY OF THE ELEMENTWISE SPECIAL FUNCTIONS (lane w744, 2026-12-23): `mojolearn.special.elementwise.v1`, one
Python-free `NativeDescriptorCall` for the public functions of core/schema/functions/special_elementwise.json,
scipy.special's under their names: the gamma family and combinatorics, the error-function family, information and robust
losses, elementary functions, the exponential and trigonometric integrals, and the Bessel functions of a real order.

ONE TABLE, ONE KERNEL SHAPE. The operation word names a row (core/special_elem_eval.mojo `sx_row`: a kernel, and the
constant operands of a name that is another function at a fixed argument); the kernel is chosen once per call, each a
compile-time instance of the one element step `sx_element[OP]`. `special_elem_entry_v1[DEVICE]` is named at compile time
by the route row (signal/function_rows_special_elem.mojo): DEVICE False the host column (fixed chunks of elements across
the host's cores), True a GPU column (one upload of each operand, one launch of one thread per element, one download).

THE KERNELS (lane w766a). A function of lane w744 has a device kernel of its own. The later ones, whose bodies call one
another's, are twenty-five kernels, a family each (`sx_group`, `k_special_group`): the function's word is compared once a thread
and each function has its own loop inside, as lane w745a's distributions have. On the host every function is its own loop.

WHY A TABLE BESIDE `mojolearn.special.functions.v1` (core/special_fn_entry.mojo): that one's request holds two operands
and one result, and FunctionTransformer instantiates its whole range of codes. The admission's pieces are shared: the
plan, the broadcast, the operands and the uploads are the tails table's (core/special_tails_entry.mojo,
special_tails_eval.mojo, tails_request.mojo).

THE REQUEST (borrowed until return; SPECIAL_ELEM_ADDRESSES / _INTS / _FLOATS):
  addresses  0, 1, 2 the operands in SciPy's order, 3 out (0: not given; device memory when its dtype word carries
             core/device_write.mojo DEVICE_ARRAY_BIT, on a GPU column only)
  ints       operand k: its rank at 10 k, its extents at 10 k + 1 .. 10 k + 8, its dtype at 10 k + 9; out's at 30 .. 39;
             40 the function's flag (comb's repetition, the factorials' extend: 0 'zero', 1 'complex'), 41 exact=True of
             comb, perm and the factorials; the flag of a roots_* function is its mu, of jvp .. h2vp n, of spherical_* its
             derivative, of the associated Legendre functions diff_n (and 41 assoc_legendre_p's norm)
             a fourth operand (elliprj's p, eval_jacobi's x, hyp2f1's z): address 4, its rank at 42, extents at 43 .. 50,
             dtype at 51; a fifth (the x of pro_ang1_cv and its like): address 5, its rank at 52, extents at 53 .. 60, dtype at 61
             `where` (lane w844): address 6, its rank at 62, extents at 63 .. 70, dtype at 71
             `out` of a function of several results: address 3 is the table of the caller's list, an array a result (its other
             words are not read)
  floats     none
WHERE AND SEVERAL OUT (`ufunc_land`): the call runs as without them, and its fields are landed once more, through the mask and into
the caller's arrays (core/ufunc_where.mojo). A call with neither pays two compares.
A COMPLEX ARGUMENT (complex64 or complex128, as given) of a function SciPy serves one for has a kernel of its own, chosen once at
admission (core/special_elem_eval.mojo `sx_complex_kernel`), and complex results. Those of core/special_fn_entry.mojo's table
come here by `special_elem_complex_call`, their real arguments staying where they are.
A GAUSS RULE (roots_*; core/special_elem_eval.mojo `sx_is_indexed`): its operands are numbers, read once and checked in
SciPy's words (`_admit_rule`); the result is of n elements, node i and its weight element i, each found by itself. The
zeros of the Bessel and Airy functions and the Bernoulli and Euler numbers are the same form (`_admit_sequence`).
THE ASSOCIATED LEGENDRE FUNCTIONS (`_admit_stacked`): the derivatives, and an `_all` function's degrees and orders, are the
result's leading axes; of the harmonics the derivatives are results of their own, "gradient" (.., 2) and "hessian" (.., 2, 2),
in (theta, phi), present as diff_n asks.
THE RESULT WORD: a RESULT of one field "result" (fresnel: "S", "C"; shichi and sici: "si", "ci"; ellipj: "sn", "cn", "dn",
"ph"; a Gauss rule: "x", "w" and, with mu, the number "mu") of the broadcast shape,
float32 when every operand of rank 1 or more is float32, else float64 (NumPy 2's promotion, the module's one rule:
core/special_tails_entry.mojo THE C FORM); the complex type of that precision for wofz and for a complex argument of
erfcx, erfi and dawsn; int64 with exact=True. 0 when `out` was given.

Refusals: NumPy's words for operands that do not broadcast and an `out` of another shape; SciPy's for multigammaln's d
and a, for factorialk's k and for exact=True of a fractional argument; this library's for an exact count past int64. A
value outside a function's domain is not an error: its element is NaN, as SciPy answers.

A REFUSAL AN ELEMENT DECIDES (multigammaln's a, the exact counts) is found by the elements' own pass on the call's column:
the kernel raises a word, read back with the results; no argument is read a second time on the host.

CARE: everything but the elements is once per call (at most four operands of at most eight axes, the plan's 71 words, one
allocation a result). No state: a second binary compiling this file holds nothing.
"""
from core.core_devctx_slot import CORE_DEVCTX_SLOT
from core.d64_math import D64_PI
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dadd, dcanon, ddiv, dexp, dmul, dpow, dsqrt, dsub, dv, dw,
)
from core.device_work_lock import DeviceWorkHold, device_work_entry
from core.device_write import DEVICE_ARRAY_BIT, land_words
from core.fn_entry_kit import (
    FnArray, FnIntPtr, FnResult, FN_C64, FN_C128, FN_F32, FN_F64, FN_I64, fn_array, fn_ints, fn_item_bytes,
)
from core.result_store import ResultArray, result_at, result_release
from core.ufunc_where import where_bits, where_plan, where_run
from core.host_parallel import host_parallelize
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.neural_context import process_ctx
from core.cast_in import f32_to_f64_bits, f64_to_f32_bits
from core.special_elem_eval import (
    sx_complex_kernel, sx_element, sx_exact_kernel, sx_group, sx_has_flags, sx_is_complex, sx_is_indexed, sx_is_kernel,
    sx_is_rule, sx_is_stacked, sx_results, sx_row, sx_word3, SX_AI_ZEROS, SX_AIRY, SX_AIRYE, SX_ASSOC_LEGENDRE_P,
    SX_ASSOC_LEGENDRE_P_ALL, SX_BERNOULLI, SX_BI_ZEROS, SX_C64, SX_C128, SX_COMB, SX_ELLIPJ, SX_ELLIPK, SX_END, SX_EULER,
    SX_FACTORIALK, SX_FACTORIALK_EXACT, SX_FLAG_WORDS, SX_FRESNEL, SX_GROUPS, SX_H1VP, SX_H2VP, SX_JN_ZEROS,
    SX_JNYN_ZEROS, SX_JVP, SX_KERNEL_LIMIT, SX_KVP, SX_LAMBERTW, SX_LEGENDRE_P, SX_LEGENDRE_P_ALL, SX_MULTIGAMMALN,
    SX_OPERANDS, SX_PERM,
    SX_ROOTS_CHEBYT, SX_ROOTS_CHEBYU, SX_ROOTS_GEGENBAUER, SX_ROOTS_GENLAGUERRE, SX_ROOTS_HERMITE, SX_ROOTS_HERMITENORM,
    SX_ROOTS_JACOBI, SX_ROOTS_LAGUERRE, SX_SPH_HARM_Y, SX_SPH_HARM_Y_ALL, SX_SPH_LEGENDRE_P_ALL, SX_SPHERICAL_JN,
    SX_SPHERICAL_KN, SX_Y0_ZEROS, SX_Y1_ZEROS, SX_Y1P_ZEROS, SX_IT2I0K0, SX_IT2J0Y0, SX_ITI0K0, SX_ITJ0Y0, SX_JNJNP_ZEROS,
    SX_KELVIN, SX_LQN, SX_MATHIEU_CEM, SX_OBL_RAD1, SX_PBDV, SX_PBVV, SX_PBWA, SX_PRO_ANG1, SX_STIRLING2,
    SX_STIRLING2_EXACT, SX_ZERO_AT, SX_ZEROS_MERGE,
    sx_word4, sx_word_z, SX_ASSOC_LEGENDRE_Z, SX_Y_ZEROS_Z, SX_ELLIP_HARM, SX_FACTORIALK_Z, SX_LQMN, SX_LQMN_Z, SX_PBDN_SEQ,
    SX_ASSOC_LAGUERRE,
    SX_BER_ZEROS, SX_ERF_ZEROS, SX_FRESNEL_ZEROS, SX_ITAIRY, SX_KEIP_ZEROS,
    SX_KELVIN_ZEROS, SX_LMBDA, SX_MATHIEU_EVEN_COEF, SX_MATHIEU_MODCEM1, SX_MATHIEU_ODD_COEF, SX_MODFRESNELP, SX_OBL_CV_SEQ,
    SX_OBL_RAD2_CV, SX_PBDV_SEQ, SX_PBVV_SEQ, SX_PRO_CV_SEQ, SX_PRO_RAD2, SX_RICCATI_JN, SX_RICCATI_YN, SX_ROOTS_CHEBYC,
    SX_ROOTS_CHEBYS, SX_ROOTS_SH_CHEBYT, SX_ROOTS_SH_CHEBYU, SX_ROOTS_SH_JACOBI, SX_ROOTS_SH_LEGENDRE,
)
from core.special_bessel_more_d64 import sx_zero_start
from core.special_elem_wide import sx_element_any
from core.special_gamma_d64 import sx_beta, sx_binom, sx_gamma, sx_multigammaln_lead
from core.tails_request import _bytes_up
from core.special_tails_entry import _broadcast, _np_shape, _put_operand, _same
from core.special_tails_eval import (
    TailsP, TAILS_OPERANDS, TAILS_PLAN_WORDS, TAILS_RANK_MAX, TD_F32, TD_F64, TM_ABSENT, TP_COUNT, TP_DEFAULT, TP_DTYPE,
    TP_C0, TP_C1, TP_EXT, TP_FLAG, TP_MODE, TP_N, TP_OPS, TP_OP_WORDS, TP_OUT_F32, TP_RANK, TP_SEED,
)
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

comptime SPECIAL_ELEM_ABI = "mojolearn.special.elementwise.v1"
comptime SPECIAL_ELEM_OPERATION_COUNT = SX_END
#: the operations as text (tools/ops/gen_function_schema.py `entry_facts` reads the codes; `_name` the names)
comptime SPECIAL_ELEM_OPERATIONS = "1 gamma -;2 loggamma -;3 rgamma -;4 gammasgn -;5 beta -;6 betaln -;7 poch -;8 multigammaln -;9 binom -;10 comb -;11 perm -;12 factorialk -;13 erfinv -;14 erfcinv -;15 erfcx -;16 erfi -;17 dawsn -;18 wofz -;19 voigt_profile -;20 fresnel -;21 kl_div -;22 huber -;23 pseudo_huber -;24 cbrt -;25 exp2 -;26 exp10 -;27 cosm1 -;28 powm1 -;29 sinc -;30 exprel -;31 sindg -;32 cosdg -;33 tandg -;34 cotdg -;35 radian -;36 agm -;37 expi -;38 expn -;39 shichi -;40 sici -;41 spence -;42 jv -;43 yv -;44 iv -;45 kn -;46 factorial -;47 factorial2 -;48 exp1 -;49 j0 -;50 j1 -;51 y0 -;52 y1 -;53 ive -;54 i0e -;55 i1 -;56 i1e -;57 k0e -;58 k1e -;59 kv -;60 kve -;61 k0 -;62 k1 -;63 ellipk -;64 ellipkm1 -;65 ellipkinc -;66 ellipe -;67 ellipeinc -;68 ellipj -;69 elliprc -;70 elliprd -;71 elliprf -;72 elliprg -;73 elliprj -;74 eval_legendre -;75 eval_sh_legendre -;76 eval_chebyt -;77 eval_chebyc -;78 eval_sh_chebyt -;79 eval_chebyu -;80 eval_chebys -;81 eval_sh_chebyu -;82 eval_jacobi -;83 eval_sh_jacobi -;84 eval_gegenbauer -;85 eval_laguerre -;86 eval_genlaguerre -;87 eval_hermite -;88 eval_hermitenorm -;89 hyp0f1 -;90 hyp1f1 -;91 hyp2f1 -;92 hyperu -;93 roots_jacobi -;94 roots_gegenbauer -;95 roots_genlaguerre -;96 roots_laguerre -;97 roots_hermite -;98 roots_hermitenorm -;99 roots_chebyt -;100 roots_chebyu -;101 jvp -;102 yvp -;103 ivp -;104 kvp -;105 hankel1 -;106 hankel1e -;107 hankel2 -;108 hankel2e -;109 h1vp -;110 h2vp -;111 spherical_jn -;112 spherical_yn -;113 spherical_in -;114 spherical_kn -;115 airy -;116 airye -;117 struve -;118 modstruve -;119 jn_zeros -;120 jnp_zeros -;121 yn_zeros -;122 ynp_zeros -;123 jnyn_zeros -;124 y0_zeros -;125 y1_zeros -;126 y1p_zeros -;127 ai_zeros -;128 bi_zeros -;129 bdtr -;130 bdtrc -;131 bdtri -;132 nbdtr -;133 nbdtrc -;134 nbdtri -;135 pdtr -;136 pdtrc -;137 pdtri -;138 kolmogorov -;139 kolmogi -;140 smirnov -;141 smirnovi -;142 owens_t -;143 boxcox -;144 boxcox1p -;145 inv_boxcox -;146 inv_boxcox1p -;147 zetac -;148 wrightomega -;149 lambertw -;150 bernoulli -;151 euler -;152 lpmv -;153 legendre_p -;154 legendre_p_all -;155 assoc_legendre_p -;156 assoc_legendre_p_all -;157 sph_legendre_p -;158 sph_legendre_p_all -;159 sph_harm_y -;160 sph_harm_y_all -;161 lqn -;162 ber -;163 bei -;164 ker -;165 kei -;166 berp -;167 beip -;168 kerp -;169 keip -;170 kelvin -;171 itj0y0 -;172 it2j0y0 -;173 iti0k0 -;174 it2i0k0 -;175 itstruve0 -;176 it2struve0 -;177 itmodstruve0 -;178 besselpoly -;179 jnjnp_zeros -;180 stirling2 -;181 mathieu_a -;182 mathieu_b -;183 mathieu_cem -;184 mathieu_sem -;185 pro_cv -;186 obl_cv -;187 pro_ang1 -;188 obl_ang1 -;189 pro_rad1 -;190 obl_rad1 -;191 pbdv -;192 pbvv -;193 pbwa -;194 jve -;195 yve -;196 log_ndtr -;197 mathieu_modcem1 -;198 mathieu_modsem1 -;199 mathieu_modcem2 -;200 mathieu_modsem2 -;201 pro_rad2 -;202 obl_rad2 -;203 pro_ang1_cv -;204 obl_ang1_cv -;205 pro_rad1_cv -;206 obl_rad1_cv -;207 pro_rad2_cv -;208 obl_rad2_cv -;209 pro_cv_seq -;210 obl_cv_seq -;211 mathieu_even_coef -;212 mathieu_odd_coef -;213 modfresnelp -;214 modfresnelm -;215 itairy -;216 ber_zeros -;217 bei_zeros -;218 ker_zeros -;219 kei_zeros -;220 berp_zeros -;221 beip_zeros -;222 kerp_zeros -;223 keip_zeros -;224 kelvin_zeros -;225 erf_zeros -;226 fresnelc_zeros -;227 fresnels_zeros -;228 fresnel_zeros -;229 roots_chebyc -;230 roots_chebys -;231 roots_sh_legendre -;232 roots_sh_chebyt -;233 roots_sh_chebyu -;234 roots_sh_jacobi -;235 assoc_laguerre -;236 diric -;237 tklmbda -;238 lmbda -;239 riccati_jn -;240 riccati_yn -;241 pbdv_seq -;242 pbvv_seq -;243 bdtrik -;244 bdtrin -;245 btdtria -;246 btdtrib -;247 fdtridfd -;248 nbdtrik -;249 nbdtrin -;250 stdtridf -;251 gdtrib -;252 pdtrik -;253 chdtriv -;254 chndtr -;255 chndtrix -;256 chndtridf -;257 chndtrinc -;258 nctdtr -;259 nctdtrit -;260 nctdtridf -;261 nctdtrinc -;262 ncfdtr -;263 ncfdtri -;264 ncfdtridfn -;265 ncfdtridfd -;266 ncfdtrinc -;267 nrdtrimn -;268 nrdtrisd -;269 ndtri_exp -;270 gdtria -;271 gdtrix -;272 wright_bessel -;273 log_wright_bessel -;274 pbdn_seq -;275 lqmn -;276 ellip_harm -;277 ellip_harm_2 -;278 ellip_normal -"
comptime SPECIAL_ELEM_ADDRESSES = 7
comptime SPECIAL_ELEM_INTS = 72
comptime SPECIAL_ELEM_FLOATS = 0

comptime _A_OUT = 3
comptime _I_STRIDE = 10
comptime _I_OUT = 30
comptime _I_FLAG = 40
comptime _I_EXACT = 41
#: the fourth operand, past the words the three-operand functions had
comptime _A_FOURTH = 4
comptime _I_FOURTH = 42
comptime _A_FIFTH = 5
comptime _I_FIFTH = 52
comptime _A_WHERE = 6
comptime _I_WHERE = 62
#: the words of an unnamed array list's item (core/function_call.mojo `function_list_table`)
comptime _LIST_WORDS = 4
#: a grouped kernel's places for a result: one after the other in one device buffer, an address each on the host
comptime _PLACES = 4

#: elements per host task: a FIXED split (the answer never depends on the core count)
comptime _HOST_CHUNK = 1024
#: the grain rule's scalar operations per element (a series or fraction of tens of terms)
comptime _WORK_PER_ELEMENT = 256
comptime _TPB = 128
#: the grid's block bound (the kernel strides over the rest)
comptime _MAX_BLOCKS = 65535


def _name(op: Int) -> String:
    """The public path of operation `op`, read from the table's own text (refusals only)."""
    var table = String(SPECIAL_ELEM_OPERATIONS)
    var rows = table.split(";")
    if op < 1 or op > len(rows):
        return "mojolearn.special function " + String(op)
    var row = String(rows[op - 1])
    var words = row.split(" ")
    return "mojolearn.special." + String(words[1])


def _number_text(x: Float64) -> String:
    """A whole number without its decimal point, as Python prints the int it was given."""
    if abs(x) < 1.0e15 and x == Float64(Int(x)):
        return String(Int(x))
    return String(x)


struct _Call(Movable):
    """One call after admission: the public code, the kernel, the plan's words, the operands' addresses by slot, the
    result's shape, dtype and element count, and multigammaln's (d - 1) / 2."""
    var op: Int
    var kernel: Int
    var plan: List[UInt64]
    var addresses: List[Int]
    var shape: List[Int]
    var dtype: Int
    var count: Int
    var bound: Float64
    #: the sum of a Gauss rule's weights
    var mass: D64
    #: the units a grouped kernel runs, where they are not the elements (a stacked one's: core/special_elem_wide.mojo); 0: they
    #: are
    var units: Int
    #: the entries an element has in each of a grouped kernel's four places for a result (0: none there)
    var widths: List[Int]

    def __init__(out self, op: Int, kernel: Int):
        self.op = op
        self.bound = 0.0
        self.mass = D64_ZERO
        self.units = 0
        self.widths = List[Int](length=_PLACES, fill=0)
        self.kernel = kernel
        self.plan = List[UInt64](length=TAILS_PLAN_WORDS, fill=UInt64(0))
        self.addresses = List[Int](length=SX_OPERANDS, fill=0)
        self.shape = List[Int]()
        self.dtype = FN_F64
        self.count = 1


def _constant(mut plan: List[UInt64], slot: Int, word: D64):
    """Slot `slot` holds one word for every element and reads no memory."""
    var at = TP_OPS + slot * TP_OP_WORDS
    plan[at + TP_MODE] = UInt64(TM_ABSENT)
    plan[at + TP_DTYPE] = UInt64(TD_F64)
    plan[at + TP_COUNT] = UInt64(1)
    plan[at + TP_DEFAULT] = word


def _word_of(address: Int, dtype: Int) -> D64:
    """The one word of a rank-0 operand, as binary64."""
    var halves = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=address)
    if dtype == FN_F32:
        return f32_to_f64_bits(UInt64(halves[0]))
    return UInt64(halves[0]) | (UInt64(halves[1]) << 32)


def _complex_word_of(x: FnArray) -> SIMD[DType.uint64, 2]:
    """The real and the imaginary word of a rank-0 operand, as binary64: 0 the second of a real one."""
    if x.dtype == FN_C64:
        return SIMD[DType.uint64, 2](_word_of(x.address, FN_F32), _word_of(x.address + 4, FN_F32))
    if x.dtype == FN_C128:
        return SIMD[DType.uint64, 2](_word_of(x.address, FN_F64), _word_of(x.address + 8, FN_F64))
    return SIMD[DType.uint64, 2](_word_of(x.address, x.dtype), D64_ZERO)


def _lent(a: FnIntPtr, q: FnIntPtr, k: Int) raises -> FnArray:
    """Operand k as the request lends it (module note, THE REQUEST)."""
    if k == 3:
        return fn_array(a, q, _A_FOURTH, _I_FOURTH, _I_FOURTH + 9)
    if k == 4:
        return fn_array(a, q, _A_FIFTH, _I_FIFTH, _I_FIFTH + 9)
    return fn_array(a, q, k, _I_STRIDE * k, _I_STRIDE * k + 9)


def _parameter(op: Int, a: FnIntPtr, q: FnIntPtr, k: Int, name: String) raises -> D64:
    """Operand k of a function whose operands are numbers."""
    var x = _lent(a, q, k)
    if not x.given():
        raise Error("RuntimeError: " + _name(op) + ": a required argument is not lent")
    if x.rank() != 0:
        raise Error("ValueError: " + _name(op) + ": " + name + " must be one number, got an array of shape "
                    + _np_shape(x.dims))
    return _word_of(x.address, x.dtype)


def _admit_rule(op: Int, kernel: Int, a: FnIntPtr, q: FnIntPtr) raises -> _Call:
    """A Gauss rule's parameters, checked in SciPy's words, and the words its kernel reads (core/special_orth_d64.mojo
    sx_nodes_*): n, the parameters, and the weights' sum or the factor common to them."""
    var call = _Call(op, kernel)
    var n = dv(_parameter(op, a, q, 0, "n"))
    if not (n >= 1.0) or n != Float64(Int(min(n, 1.0e15))):
        raise Error("ValueError: n must be a positive integer.")
    if n > 1.0e6:
        raise Error("ValueError: " + _name(op) + ": n above 1000000 is not served")
    var one = D64_ZERO
    var two = D64_ZERO
    var three = D64_ZERO
    if op == SX_ROOTS_JACOBI:
        one = _parameter(op, a, q, 1, "alpha")
        two = _parameter(op, a, q, 2, "beta")
        if not (dv(one) > -1.0) or not (dv(two) > -1.0) or not (dv(one) + dv(two) < 1.0e300):
            raise Error("ValueError: alpha and beta must be greater than -1.")
        var sum = dadd(dadd(one, two), D64_ONE)
        var by_logarithm = dv(sum) > 1001.0
        var shape = sx_beta(dadd(one, D64_ONE), dadd(two, D64_ONE), by_logarithm)
        if by_logarithm:
            call.mass = dexp(dadd(dmul(sum, dw(0.6931471805599453)), shape))
        else:
            call.mass = dmul(dpow(D64_TWO, sum), shape)
        three = call.mass
    elif op == SX_ROOTS_GEGENBAUER:
        var alpha = _parameter(op, a, q, 1, "alpha")
        if not (dv(alpha) > -0.5) or not (dv(alpha) < 1.0e300):
            raise Error("ValueError: alpha must be greater than -0.5.")
        if dv(alpha) == 0.0:  # the limit SciPy takes: Chebyshev's rule of the first kind
            call.kernel = SX_ROOTS_CHEBYT
            call.mass = D64_PI
        else:
            one = dsub(alpha, D64_HALF)
            two = one
            call.mass = sx_beta(dadd(alpha, D64_HALF), D64_HALF, False)
            three = call.mass
    elif op == SX_ROOTS_GENLAGUERRE or op == SX_ROOTS_LAGUERRE:
        if op == SX_ROOTS_GENLAGUERRE:
            one = _parameter(op, a, q, 1, "alpha")
            if not (dv(one) > -1.0) or not (dv(one) < 1.0e300):
                raise Error("ValueError: alpha must be greater than -1.")
        call.mass = sx_gamma(dadd(one, D64_ONE))
        var degree = dw(n)
        two = ddiv(ddiv(ddiv(call.mass, sx_binom(dadd(degree, one), degree)), degree), degree)
    elif op == SX_ROOTS_HERMITE or op == SX_ROOTS_HERMITENORM:
        one = D64_HALF if op == SX_ROOTS_HERMITE else D64_ONE
        call.mass = dsqrt(D64_PI if op == SX_ROOTS_HERMITE else dmul(D64_TWO, D64_PI))
        two = call.mass
    elif op == SX_ROOTS_SH_LEGENDRE or op == SX_ROOTS_SH_JACOBI:
        # Jacobi's rule of alpha = p - q, beta = q - 1 moved to [0, 1]: (1 - x)^(p - q) x^(q - 1), whose integral is B(p - q + 1, q)
        call.mass = D64_ONE
        if op == SX_ROOTS_SH_JACOBI:
            var p = _parameter(op, a, q, 1, "p1")
            var q1 = _parameter(op, a, q, 2, "q1")
            one = dsub(p, q1)
            two = dsub(q1, D64_ONE)
            if not (dv(one) > -1.0) or not (dv(q1) > 0.0) or not (dv(p) < 1.0e300):
                raise Error("ValueError: (p - q) must be greater than -1, and q must be greater than 0.")
            call.mass = sx_beta(dadd(one, D64_ONE), q1, False)
        three = call.mass
    elif op >= SX_ROOTS_CHEBYC:  # Chebyshev's two rules on [-2, 2], or on [0, 1]
        var second = op == SX_ROOTS_CHEBYS or op == SX_ROOTS_SH_CHEBYU
        var moved = op == SX_ROOTS_SH_CHEBYT or op == SX_ROOTS_SH_CHEBYU
        one = D64_ONE if second else D64_ZERO
        two = D64_ONE if moved else D64_ZERO
        three = D64_TWO
        if moved:  # dx = dt / 2, and sqrt(x - x^2) = sqrt(1 - t^2) / 2
            three = dmul(D64_HALF, D64_HALF) if second else D64_ONE
        call.mass = dmul(three, dmul(D64_HALF, D64_PI) if second else D64_PI)
    else:
        one = D64_ONE if op == SX_ROOTS_CHEBYU else D64_ZERO
        call.mass = dmul(D64_HALF, D64_PI) if op == SX_ROOTS_CHEBYU else D64_PI
    _constant(call.plan, 0, dw(n))
    _constant(call.plan, 1, one)
    _constant(call.plan, 2, two)
    _constant(call.plan, 3, three)
    call.count = Int(n)
    call.shape.append(call.count)
    call.plan[TP_EXT] = UInt64(call.count)
    call.plan[TP_N] = UInt64(call.count)
    call.plan[TP_RANK] = UInt64(1)
    return call^


def _whole(op: Int, a: FnIntPtr, q: FnIntPtr, k: Int, name: String, least: Int, refusal: String) raises -> Int:
    """Operand k, one whole number not below `least` (else `refusal`) and at most 10^6."""
    var x = dv(_parameter(op, a, q, k, name))
    if not (x >= Float64(least)) or x != Float64(Int(min(x, 1.0e15))):
        raise Error(refusal)
    if x > 1.0e6:
        raise Error("ValueError: " + _name(op) + ": " + name + " above 1000000 is not served")
    return Int(x)


def _admit_sequence(op: Int, kernel: Int, a: FnIntPtr, q: FnIntPtr) raises -> _Call:
    """The parameters of the zeros of the Bessel and Airy functions and of the Bernoulli and Euler numbers, checked in SciPy's
    words: the count, and the words that name the function (core/special_elem_wide.mojo `sx_eval_wide`)."""
    var call = _Call(op, kernel)
    var one = D64_ZERO
    var two = D64_ZERO
    var three = D64_ZERO
    if op == SX_PRO_CV_SEQ or op == SX_OBL_CV_SEQ:
        one = _parameter(op, a, q, 0, "m")
        var n = dv(_parameter(op, a, q, 1, "n"))
        two = _parameter(op, a, q, 2, "c")
        var m = dv(one)
        if not (abs(m) <= 1.0e6) or not (abs(n) <= 1.0e6) or m != Float64(Int(m)) or n != Float64(Int(n)):
            raise Error("ValueError: Modes must be integers.")
        call.count = max(Int(n) - Int(m) + 1, 0)
        three = D64_ONE if op == SX_OBL_CV_SEQ else D64_ZERO
    elif op == SX_MATHIEU_EVEN_COEF or op == SX_MATHIEU_ODD_COEF:
        var odd = op == SX_MATHIEU_ODD_COEF
        one = _parameter(op, a, q, 0, "m")
        two = _parameter(op, a, q, 1, "q")
        var m = dv(one)
        var size = dv(two)
        if not (size >= 0.0) or not (size < 1.0e300):
            raise Error("ValueError: q >=0")
        if not (m >= (1.0 if odd else 0.0)) or not (m <= 1.0e6) or m != Float64(Int(m)):
            if odd:
                raise Error("ValueError: m must be an integer > 0")
            raise Error("ValueError: m must be an integer >=0.")
        # as many as SciPy answers, a formula of q and m; from 251 on, its cap, 251
        var root = dv(dsqrt(two))
        var many = 17.0 + 3.1 * root - 0.126 * size + 0.0037 * root * size
        if size <= 1.0:
            many = 7.5 + 56.1 * root - 134.7 * size + 90.7 * root * size
        call.count = Int(max(min(many + 0.5 * m, 251.0), 0.0))
        three = D64_ONE if odd else D64_ZERO
    elif op >= SX_BER_ZEROS and op <= SX_KEIP_ZEROS:
        call.count = _whole(op, a, q, 0, "nt", 1, "ValueError: nt must be positive integer scalar.")
        one = dw(Float64(op - SX_BER_ZEROS))
    elif op >= SX_ERF_ZEROS and op <= SX_FRESNEL_ZEROS:
        call.count = _whole(op, a, q, 0, "nt", 1, "ValueError: Argument must be positive scalar integer.")
        one = dw(Float64(op - SX_ERF_ZEROS))
        call.dtype = FN_C128
    elif op == SX_RICCATI_JN or op == SX_RICCATI_YN:
        call.count = 1 + _whole(op, a, q, 0, "n", 0, "ValueError: n must be a non-negative integer.")
        one = _parameter(op, a, q, 1, "x")
        two = D64_ONE if op == SX_RICCATI_YN else D64_ZERO
    elif op == SX_LMBDA or op == SX_PBDV_SEQ or op == SX_PBVV_SEQ:
        # the orders v - int(v), .., v (of the cylinder functions at least two, as SciPy's)
        var v = dv(_parameter(op, a, q, 0, "v"))
        two = _parameter(op, a, q, 1, "x")
        if not (abs(v) <= 1.0e6):
            raise Error("ValueError: " + _name(op) + ": an order above 1000000 is not served")
        if op == SX_LMBDA and v < 0.0:
            raise Error("ValueError: argument must be > 0.")
        var n = Int(v)
        one = dsub(dw(v), dw(Float64(n)))
        call.count = 1 + (n if op == SX_LMBDA else max(n, 1))
        three = D64_ONE if op == SX_PBVV_SEQ else D64_ZERO
    elif op == SX_BERNOULLI or op == SX_EULER:
        call.count = 1 + _whole(op, a, q, 0, "n", 0, "ValueError: n must be a non-negative integer.")
        one = D64_ONE if op == SX_EULER else D64_ZERO
    elif op == SX_AI_ZEROS or op == SX_BI_ZEROS:
        call.count = _whole(op, a, q, 0, "nt", 1, "ValueError: nt must be a positive integer scalar.")
        one = D64_ONE if op == SX_BI_ZEROS else D64_ZERO
    elif op >= SX_Y0_ZEROS and op <= SX_Y1P_ZEROS:
        call.count = _whole(op, a, q, 0, "nt", 1, "ValueError: Arguments must be scalar positive integer.")
        one = dw(Float64(op - SX_Y0_ZEROS))
        if q[_I_FLAG] != 0:  # complex=True: the zeros off the real axis
            call.kernel = SX_Y_ZEROS_Z
        call.dtype = FN_C128
    elif op == SX_PBDN_SEQ:
        var n = dv(_parameter(op, a, q, 0, "n"))
        if not (abs(n) <= 1.0e6) or n != Float64(Int(n)):
            raise Error("ValueError: n must be an integer.")
        if n < -1.0:
            raise Error("ValueError: " + _name(op) + ": n below -1 is not served: the orders run upward from 0")
        var z = _lent(a, q, 1)
        if not z.given() or z.rank() != 0:
            raise Error("ValueError: arguments must be scalars.")
        var both = _complex_word_of(z)
        one = both[0]
        two = both[1]
        call.count = max(Int(n), 1) + 1
        call.dtype = FN_C128
    else:
        # (operand 0 is nt in every sequence of zeros, so operand 1 is n)
        var n = dv(_parameter(op, a, q, 1, "n"))
        if not (abs(n) <= 1.0e6):
            raise Error("ValueError: " + _name(op) + ": n above 1000000 is not served")
        var nt = dv(_parameter(op, a, q, 0, "nt"))
        if n != Float64(Int(n)) or not (abs(nt) <= 1.0e15) or nt != Float64(Int(nt)):
            raise Error("ValueError: Arguments must be integers.")
        call.count = _whole(op, a, q, 0, "nt", 1, "ValueError: nt > 0")
        one = dw(abs(n))
        two = dw(Float64(op - SX_JN_ZEROS))
    _constant(call.plan, 0, one)
    _constant(call.plan, 1, two)
    _constant(call.plan, 2, three)
    _constant(call.plan, 3, D64_ZERO)
    call.shape.append(call.count)
    call.plan[TP_EXT] = UInt64(call.count)
    call.plan[TP_N] = UInt64(call.count)
    call.plan[TP_RANK] = UInt64(1)
    return call^


def _admit_stacked(op: Int, kernel: Int, a: FnIntPtr, q: FnIntPtr) raises -> _Call:
    """The associated Legendre functions and spherical harmonics (core/special_elem_wide.mojo A STACKED KERNEL): operand 0
    the degree, 1 the order (legendre_p has none), 2 the argument, 3 the branch or the second angle; the flag word diff_n and
    the word beside it assoc_legendre_p's norm. The dtype follows the argument and the second angle, as SciPy's loops."""
    var call = _Call(op, kernel)
    var harmonic = kernel == SX_SPH_HARM_Y
    var orderless = op == SX_LEGENDRE_P or op == SX_LEGENDRE_P_ALL
    var every = (op == SX_LEGENDRE_P_ALL or op == SX_ASSOC_LEGENDRE_P_ALL or op == SX_SPH_LEGENDRE_P_ALL
                 or op == SX_SPH_HARM_Y_ALL)
    var order = q[_I_FLAG]
    if order < 0:
        raise Error("ValueError: diff_n must be a non-negative integer, received: " + String(order) + ".")
    if order > 2:
        raise Error("ValueError: diff_n is currently only implemented for orders 0, 1, and 2, received: " + String(order)
                    + ".")
    _constant(call.plan, 0, D64_ZERO)
    _constant(call.plan, 1, D64_ZERO)
    _constant(call.plan, 3, D64_ZERO if harmonic else D64_TWO)
    var degrees = 0
    var orders = 1
    if every:
        degrees = 1 + _whole(op, a, q, 0, "n", 0, "ValueError: n must be a non-negative integer.")
        if not orderless:
            var m = dv(_parameter(op, a, q, 1, "m"))
            if kernel == SX_ASSOC_LEGENDRE_P and not (m >= 0.0):
                raise Error("ValueError: m must be a non-negative integer.")
            if not (abs(m) <= 1.0e6) or m != Float64(Int(m)):
                raise Error("ValueError: m must be an integer of at most 1000000")
            orders = 2 * Int(abs(m)) + 1
    var shapes = List[List[Int]]()
    var slots = List[Int]()
    var dtypes = List[Int]()
    var arrays_f32 = True
    var any_array = False
    var scalars_f32 = True
    for k in range(4):  # driver-loop: over the function's operands
        if (k == 1 and orderless) or (k < 2 and every):
            continue
        var x = _lent(a, q, k)
        if not x.given():
            if k == 3 and not harmonic:
                continue  # branch_cut at its default
            raise Error("RuntimeError: " + _name(op) + ": a required argument is not lent")
        if k == 2 and kernel == SX_ASSOC_LEGENDRE_P and (x.dtype == FN_C64 or x.dtype == FN_C128):
            call.kernel = SX_ASSOC_LEGENDRE_Z
        elif x.dtype != FN_F32 and x.dtype != FN_F64:
            raise Error("TypeError: " + _name(op) + ": an argument of dtype code " + String(x.dtype)
                        + " is not supported")
        if k == 2 or (k == 3 and harmonic):
            var narrow = x.dtype == FN_F32 or x.dtype == FN_C64
            if x.rank() == 0:
                scalars_f32 = scalars_f32 and narrow
            else:
                any_array = True
                arrays_f32 = arrays_f32 and narrow
        call.addresses[k] = x.address
        shapes.append(x.dims.copy())
        slots.append(k)
        dtypes.append(x.dtype)
    var inner = _broadcast(shapes)
    var single = arrays_f32 if any_array else scalars_f32
    if harmonic or call.kernel == SX_ASSOC_LEGENDRE_Z:
        call.dtype = FN_C64 if single else FN_C128
    elif single:
        call.dtype = FN_F32
    if not harmonic:
        call.shape.append(order + 1)
    if every:
        call.shape.append(degrees)
        if not orderless:
            call.shape.append(orders)
    var axes = len(call.shape) + len(inner) + (order if harmonic else 0)
    if axes > TAILS_RANK_MAX:
        raise Error("ValueError: " + _name(op) + ": the result has " + String(axes)
                    + " axes; the C interface holds arrays of at most " + String(TAILS_RANK_MAX))
    var count = 1
    for d in range(len(inner)):  # driver-loop: over the operands' broadcast axes
        count *= inner[d]
        call.plan[TP_EXT + d] = UInt64(inner[d])
        call.shape.append(inner[d])
    for k in range(len(slots)):  # driver-loop: over the function's operands
        _put_operand(call.plan, slots[k], shapes[k], dtypes[k], inner)
        if dtypes[k] == FN_C64 or dtypes[k] == FN_C128:
            call.plan[TP_OPS + slots[k] * TP_OP_WORDS + TP_DTYPE] = UInt64(SX_C64 if dtypes[k] == FN_C64 else SX_C128)
    call.count = count * (1 if harmonic else order + 1) * (degrees * orders if every else 1)
    call.plan[TP_N] = UInt64(call.count)
    call.plan[TP_RANK] = UInt64(len(inner))
    call.plan[TP_OUT_F32] = UInt64(1 if single else 0)
    call.plan[TP_C0] = UInt64(max(count, 1))
    call.plan[TP_C1] = UInt64(degrees)
    call.plan[TP_FLAG] = UInt64(orders)
    call.plan[TP_SEED] = UInt64(2 * order + (1 if q[_I_EXACT] != 0 else 0))
    call.units = orders * count
    call.widths[0] = 1
    if harmonic and order > 0:  # the gradient, and the Hessian past the gradient's two places
        call.widths[1] = 2
        call.widths[3] = 4 if order > 1 else 0
    return call^


def _admit_second(op: Int, kernel: Int, a: FnIntPtr, q: FnIntPtr) raises -> _Call:
    """lqn: the highest degree operand 0, the argument operand 2 (as the Legendre functions'); lqmn: the highest order operand 0
    and the highest degree operand 1. Both results float64, complex128 for a complex argument, of the shape (n + 1, *the
    argument's), lqmn's with m + 1 before it, as SciPy's. A unit of lqn at a real argument is an element of it
    (core/special_elem_wide.mojo `_element_second`), of the others a degree at one (`_element_second_orders`)."""
    var call = _Call(op, kernel)
    var orders = 1
    if op == SX_LQMN:
        orders += _whole(op, a, q, 0, "m", 0, "ValueError: m must be a non-negative integer.")
    var degrees = 1 + _whole(op, a, q, 1 if op == SX_LQMN else 0, "n", 0,
                             "ValueError: n must be a non-negative integer.")
    var z = _lent(a, q, 2)
    if not z.given():
        raise Error("RuntimeError: " + _name(op) + ": a required argument is not lent")
    var wave = z.dtype == FN_C64 or z.dtype == FN_C128
    if wave:
        call.kernel = SX_LQMN_Z
        call.dtype = FN_C128
    elif z.dtype != FN_F32 and z.dtype != FN_F64:
        raise Error("TypeError: " + _name(op) + ": an argument of dtype code " + String(z.dtype) + " is not supported")
    var axes = z.rank() + (2 if op == SX_LQMN else 1)
    if axes > TAILS_RANK_MAX:
        raise Error("ValueError: " + _name(op) + ": the result has " + String(axes)
                    + " axes; the C interface holds arrays of at most " + String(TAILS_RANK_MAX))
    if op == SX_LQMN:
        call.shape.append(orders)
    _constant(call.plan, 0, D64_ZERO)
    _constant(call.plan, 1, D64_ZERO)
    _constant(call.plan, 3, D64_ZERO)
    var count = 1
    call.shape.append(degrees)
    for d in range(z.rank()):  # driver-loop: over the argument's axes
        count *= z.dims[d]
        call.plan[TP_EXT + d] = UInt64(z.dims[d])
        call.shape.append(z.dims[d])
    call.addresses[2] = z.address
    _put_operand(call.plan, 2, z.dims, z.dtype, z.dims)
    if wave:
        call.plan[TP_OPS + 2 * TP_OP_WORDS + TP_DTYPE] = UInt64(SX_C64 if z.dtype == FN_C64 else SX_C128)
    call.count = count * degrees * orders
    call.units = count if call.kernel == SX_LQN else count * degrees
    call.plan[TP_FLAG] = UInt64(orders)
    call.widths[0] = 1
    call.widths[1] = 1
    call.plan[TP_N] = UInt64(call.count)
    call.plan[TP_RANK] = UInt64(z.rank())
    call.plan[TP_C0] = UInt64(max(count, 1))
    call.plan[TP_C1] = UInt64(degrees)
    return call^


def _flag_word(op: Int, q: FnIntPtr, mut plan: List[UInt64]) raises:
    """Slot 2 of a function whose flag word is a number: the order of jvp .. h2vp's derivative, spherical_*'s derivative; of
    ellip_harm the plan's TP_SEED, the signs of its two roots (bit k: root k negative)."""
    var flag = q[_I_FLAG]
    if op == SX_ELLIP_HARM:
        for k in range(2):  # small-loop(signm and signn)
            var sign = q[_I_FLAG + k]
            if sign != 1 and sign != -1:
                var name = String("signm") if k == 0 else String("signn")
                raise Error("ValueError: " + _name(op) + ": " + name + " must be 1 or -1, got " + String(sign))
            if sign < 0:
                plan[TP_SEED] = plan[TP_SEED] | UInt64(1 + k)
        return
    if op >= SX_SPHERICAL_JN and op <= SX_SPHERICAL_KN:
        _constant(plan, 2, D64_ONE if flag != 0 else D64_ZERO)
    elif (op >= SX_JVP and op <= SX_KVP) or op == SX_H1VP or op == SX_H2VP:
        if flag < 0:
            raise Error("ValueError: n must be a non-negative integer")
        if flag > 100:
            raise Error("ValueError: " + _name(op) + ": a derivative of an order above 100 is not served")
        _constant(plan, 2, dw(Float64(flag)))


def _admit(op: Int, a: FnIntPtr, q: FnIntPtr) raises -> _Call:
    """The operands' dtypes, NumPy's broadcast of their shapes, the result's dtype and the plan (module note)."""
    var row = sx_row(op)
    if sx_is_rule(row.kernel):
        return _admit_rule(op, row.kernel, a, q)
    if sx_is_indexed(row.kernel):
        return _admit_sequence(op, row.kernel, a, q)
    if row.kernel == SX_LQN or row.kernel == SX_LQMN:
        return _admit_second(op, row.kernel, a, q)
    if sx_is_stacked(row.kernel):
        return _admit_stacked(op, row.kernel, a, q)
    var call = _Call(op, row.kernel)
    _constant(call.plan, 0, row.word0)
    _constant(call.plan, 1, row.word1)
    _constant(call.plan, 3, sx_word3(op))
    var flagged = row.kernel == SX_COMB or row.kernel == SX_FACTORIALK
    _constant(call.plan, 2, D64_ONE if flagged and q[_I_FLAG] != 0 else row.word2)
    var exact = (flagged or row.kernel == SX_PERM or row.kernel == SX_STIRLING2) and q[_I_EXACT] != 0
    if exact:
        if row.kernel == SX_FACTORIALK and q[_I_FLAG] != 0:
            raise Error("ValueError: Incompatible options: `exact=True` and `extend='complex'`")
        call.kernel = sx_exact_kernel(row.kernel)
    _constant(call.plan, 4, sx_word4(op))
    if op >= SX_JVP:
        _flag_word(op, q, call.plan)
    for slot in range(SX_OPERANDS, TAILS_OPERANDS):  # small-loop(the plan's slots this table leaves empty)
        _constant(call.plan, slot, UInt64(0))
    var shapes = List[List[Int]]()
    var dtypes = List[Int]()
    var arrays_f32 = True
    var any_array = False
    var scalars_f32 = True
    for k in range(row.given):  # driver-loop: over the function's operands
        var x = _lent(a, q, k)
        if not x.given():
            if op == SX_LAMBERTW and k > 0:  # the branch and the tolerance at SciPy's defaults
                _constant(call.plan, k, D64_ZERO if k == 1 else dw(1.0e-8))
                shapes.append(List[Int]())
                dtypes.append(-1)
                continue
            if op == SX_ASSOC_LAGUERRE and k == 1:  # its order at SciPy's 0
                shapes.append(List[Int]())
                dtypes.append(-1)
                continue
            raise Error("RuntimeError: " + _name(op) + ": a required argument is not lent")
        var dtype = x.dtype
        var single = dtype == FN_F32 or dtype == FN_C64
        if dtype == FN_C64 or dtype == FN_C128:
            call.kernel = sx_complex_kernel(op, row.kernel)
            call.plan[TP_SEED] = UInt64(sx_word_z(op, row.kernel))
            call.plan[TP_C0] = UInt64(row.first + k)
        elif dtype != FN_F32 and dtype != FN_F64:
            call.kernel = 0
        if call.kernel == 0:
            raise Error("TypeError: " + _name(op) + ": an argument of dtype code " + String(dtype)
                        + " is not supported")
        if x.rank() == 0:
            scalars_f32 = scalars_f32 and single
        else:
            any_array = True
            arrays_f32 = arrays_f32 and single
        call.addresses[row.first + k] = x.address
        shapes.append(x.dims.copy())
        dtypes.append(dtype)
    if call.kernel == SX_FACTORIALK_Z and q[_I_FLAG] == 0:
        raise Error("ValueError: In order to use non-integer arguments, you must opt into this by passing"
                    " `extend='complex'`. Note that this changes the result for all negative arguments (which by default"
                    " return 0).")
    if op == SX_FACTORIALK and _check_step(a, q):
        call.kernel = SX_FACTORIALK_Z
    call.shape = _broadcast(shapes)
    if len(call.shape) > TAILS_RANK_MAX:
        raise Error("ValueError: " + _name(op) + ": the result has " + String(len(call.shape))
                    + " axes; the C interface holds arrays of at most " + String(TAILS_RANK_MAX))
    # (an exact count is of the arguments as they were given)
    var single_loop = not exact and (arrays_f32 if any_array else scalars_f32)
    if exact:
        call.dtype = FN_I64
    elif sx_is_complex(call.kernel):
        call.dtype = FN_C64 if single_loop else FN_C128
    elif single_loop:
        call.dtype = FN_F32
    for k in range(row.given):  # driver-loop: over the function's operands
        var slot = row.first + k
        if dtypes[k] < 0:  # not given: its constant stands in the plan
            continue
        if single_loop and len(shapes[k]) == 0 and dtypes[k] == FN_F64:
            # a Python number in a float32 loop is cast to float32 first, as NumPy casts it (round to nearest even)
            _constant(call.plan, slot, f32_to_f64_bits(UInt64(f64_to_f32_bits(_word_of(call.addresses[slot], FN_F64)))))
            call.addresses[slot] = 0
            continue
        _put_operand(call.plan, slot, shapes[k], dtypes[k], call.shape)
        if dtypes[k] == FN_C64 or dtypes[k] == FN_C128:
            call.plan[TP_OPS + slot * TP_OP_WORDS + TP_DTYPE] = UInt64(SX_C64 if dtypes[k] == FN_C64 else SX_C128)
    for d in range(len(call.shape)):  # driver-loop: over the result's axes
        call.count *= call.shape[d]
        call.plan[TP_EXT + d] = UInt64(call.shape[d])
    call.plan[TP_N] = UInt64(call.count)
    call.plan[TP_RANK] = UInt64(len(call.shape))
    call.plan[TP_OUT_F32] = UInt64(1 if single_loop else 0)
    if row.kernel == SX_MULTIGAMMALN:
        call.bound = _check_dimension(a, q)
        _constant(call.plan, 2, sx_multigammaln_lead(dw(2.0 * call.bound + 1.0)))  # the elements' common term, once
    return call^


def _check_step(a: FnIntPtr, q: FnIntPtr) raises -> Bool:
    """factorialk's k, one number: a positive whole one with extend='zero', any but 0 with extend='complex'. True where the
    values are complex for it: a negative or a complex step."""
    var k = fn_array(a, q, 1, _I_STRIDE, _I_STRIDE + 9)
    if k.rank() != 0:
        raise Error("ValueError: mojolearn.special.factorialk: k must be one number, got an array of shape "
                    + _np_shape(k.dims))
    if k.dtype == FN_C64 or k.dtype == FN_C128:
        var both = _complex_word_of(k)
        if dv(both[0]) == 0.0 and dv(both[1]) == 0.0:
            raise Error("ValueError: Parameter k cannot be zero!")
        return True
    var step = dv(_word_of(k.address, k.dtype))
    if q[_I_FLAG] == 0:
        if not (step >= 1.0) or not (step < 9.0e15) or step != Float64(Int(step)):
            raise Error("ValueError: For `extend='zero'`, k must be a positive integer, received: " + _number_text(step))
        return False
    if step == 0.0:
        raise Error("ValueError: Parameter k cannot be zero!")
    return step < 0.0


def _check_dimension(a: FnIntPtr, q: FnIntPtr) raises -> Float64:
    """multigammaln's d, one positive whole number (SciPy's refusal): the bound (d - 1) / 2 every a must be above, which
    the elements check (`_refuse`)."""
    var d = fn_array(a, q, 1, _I_STRIDE, _I_STRIDE + 9)
    var dim = dv(_word_of(d.address, d.dtype)) if d.rank() == 0 else 0.0
    if not (dim >= 1.0) or not (dim <= 1.0e6) or dim != Float64(Int(dim)):
        raise Error("ValueError: d should be a positive integer (dimension)")
    return 0.5 * (dim - 1.0)


def _refuse(call: _Call, outside: Bool, too_large: Bool) raises:
    """The refusal of the words a kernel raised (module note, A REFUSAL AN ELEMENT DECIDES), in SciPy's text where it has
    one; nothing when it raised none."""
    if outside:
        if call.kernel == SX_MULTIGAMMALN:
            raise Error("ValueError: condition a > 0.5 * (d-1) (" + String(call.bound) + ") not met")
        if call.kernel == SX_FACTORIALK_EXACT:
            raise Error("ValueError: `exact=True` only supports integers, got a number that is not whole")
        if call.kernel == SX_STIRLING2_EXACT:
            raise Error("TypeError: Arguments `N` and `K` must contain only integers")
        raise Error("ValueError: Non-integer `N` and `k` with `exact=True` is not supported.")
    if too_large:
        raise Error("ValueError: " + _name(call.op) + ": exact=True answers int64: a result above 2**63 - 1, or an "
                    + "argument above 2**53, is not served; pass exact=False")


# ---------------------------------------------------------------- the host column


def _host_run_grouped[OP: Int](call: _Call, dst0: Int, rest: List[Int]) raises:
    """Kernel OP of a group (`sx_group`) over the call's units, in fixed chunks across the host's cores."""
    var plan = TailsP(unsafe_from_address=Int(call.plan.unsafe_ptr()))
    var o0 = TailsP(unsafe_from_address=call.addresses[0])
    var o1 = TailsP(unsafe_from_address=call.addresses[1])
    var o2 = TailsP(unsafe_from_address=call.addresses[2])
    var o3 = TailsP(unsafe_from_address=call.addresses[3])
    var o4 = TailsP(unsafe_from_address=call.addresses[4])
    var d0 = TailsP(unsafe_from_address=dst0)
    var d1 = TailsP(unsafe_from_address=rest[0])
    var d2 = TailsP(unsafe_from_address=rest[1])
    var d3 = TailsP(unsafe_from_address=rest[2])
    var n = call.units
    # a node of a rule walks the whole degree some sixty times: a unit of its own; a unit of an `_all` function walks its
    # degrees: fewer share a chunk; another element shares one with 1023
    comptime alone = sx_is_indexed(OP)
    var per_unit = max(call.count // max(n, 1), 1)
    var chunk = 1 if alone else max(1, _HOST_CHUNK // per_unit)
    var chunks = (n + chunk - 1) // chunk

    def one(c: Int) {imm plan, imm o0, imm o1, imm o2, imm o3, imm o4, imm d0, imm d1, imm d2, imm d3, imm n, imm chunk}:
        for i in range(c * chunk, min((c + 1) * chunk, n)):  # one chunk's units, each independent
            sx_element_any[OP](plan, i, o0, o1, o2, o3, o4, d0, d1, d2, d3)

    host_parallelize(one, chunks, n * (64 * n if alone else _WORK_PER_ELEMENT * per_unit))
    _ = len(call.plan)  # read through its address by the tasks: named again past the split


def _host_run[OP: Int](call: _Call, dst0: Int, dst1: Int) raises:
    """Kernel OP over the plan's elements, in fixed chunks across the host's cores; then the refusal they raised."""
    var plan = TailsP(unsafe_from_address=Int(call.plan.unsafe_ptr()))
    var o0 = TailsP(unsafe_from_address=call.addresses[0])
    var o1 = TailsP(unsafe_from_address=call.addresses[1])
    var o2 = TailsP(unsafe_from_address=call.addresses[2])
    var d0 = TailsP(unsafe_from_address=dst0)
    var n = call.count
    var chunks = (n + _HOST_CHUNK - 1) // _HOST_CHUNK
    # a refusing kernel's words, a pair of its own for each chunk
    comptime flag_step = SX_FLAG_WORDS if sx_has_flags(OP) else 0
    var raised = List[UInt64](length=chunks * flag_step, fill=UInt64(0))
    var d1 = TailsP(unsafe_from_address=Int(raised.unsafe_ptr()) if sx_has_flags(OP) else dst1)

    def one(c: Int) {imm plan, imm o0, imm o1, imm o2, imm d0, imm d1, imm n}:
        for i in range(c * _HOST_CHUNK, min((c + 1) * _HOST_CHUNK, n)):  # one chunk's elements, each independent
            sx_element[OP](plan, i, o0, o1, o2, d0, d1 + c * flag_step)

    host_parallelize(one, chunks, n * _WORK_PER_ELEMENT)
    _ = len(call.plan)  # read through its address by the tasks: named again past the split
    comptime if sx_has_flags(OP):
        var outside = False
        var too_large = False
        for c in range(chunks):  # small-loop(one pair of words a chunk)
            outside = outside or raised[c * SX_FLAG_WORDS] != 0
            too_large = too_large or raised[c * SX_FLAG_WORDS + 1] != 0
        _refuse(call, outside, too_large)
    _ = len(raised)


# ---------------------------------------------------------------- the device column


def k_special_elem[OP: Int](plan: TailsP, o0: TailsP, o1: TailsP, o2: TailsP, dst: TailsP, second: Int64, n: Int64):
    """One element per thread, grid-stride: `sx_element[OP]`. A second result's elements, or a refusing kernel's words,
    start `second` words into `dst`."""
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    while i < Int(n):
        sx_element[OP](plan, i, o0, o1, o2, dst, dst + Int(second))
        i += stride


def _operand_bytes(call: _Call, slot: Int) -> Int:
    """The lent bytes of the operand in `slot` (0 when it is a constant)."""
    if call.addresses[slot] == 0:
        return 0
    var at = TP_OPS + slot * TP_OP_WORDS
    var kind = Int(call.plan[at + TP_DTYPE])
    return Int(call.plan[at + TP_COUNT]) * (4 if kind == TD_F32 else (16 if kind == SX_C128 else 8))


def _device_run[OP: Int](ctx: DeviceContext, call: _Call, dst0: Int, dst1: Int, out_word: Int) raises:
    """One upload of the plan and of each operand as lent, one launch, one download of each result (or, into a caller's
    device `out`, device to device), one wait; a refusing kernel's two words go up as zeros and come back with the
    result."""
    var n = call.count
    var plan = _bytes_up(ctx, Int(call.plan.unsafe_ptr()), TAILS_PLAN_WORDS * 8)
    # driver work: the operand slots, each held in its own var for the launch (AGENTS.md part 6)
    var b0 = _bytes_up(ctx, call.addresses[0], _operand_bytes(call, 0))
    var b1 = _bytes_up(ctx, call.addresses[1], _operand_bytes(call, 1))
    var b2 = _bytes_up(ctx, call.addresses[2], _operand_bytes(call, 2))
    var out_bytes = n * fn_item_bytes(call.dtype)
    # each result in whole 64-bit words, the second (or the refusal's words) after the first
    var words = (out_bytes + 7) // 8
    comptime flag_bytes = 8 * SX_FLAG_WORDS if sx_has_flags(OP) else 0
    var raised = List[UInt64](length=SX_FLAG_WORDS, fill=UInt64(0))
    var dst = ctx.enqueue_create_buffer[DType.uint8](words * 8 * sx_results(OP) + flag_bytes)
    comptime if sx_has_flags(OP):
        var zeros = dst.create_sub_buffer[DType.uint8](words * 8, flag_bytes)
        ctx.enqueue_copy(dst_buf=zeros, src_ptr=raised.unsafe_ptr().bitcast[UInt8]())
        _ = zeros^
    var blocks = max(1, min(_MAX_BLOCKS, (n + _TPB - 1) // _TPB))
    ctx.enqueue_function[k_special_elem[OP]](
        plan.unsafe_ptr().bitcast[UInt64](), b0.unsafe_ptr().bitcast[UInt64](), b1.unsafe_ptr().bitcast[UInt64](),
        b2.unsafe_ptr().bitcast[UInt64](), dst.unsafe_ptr().bitcast[UInt64](), Int64(words), Int64(n),
        grid_dim=blocks, block_dim=_TPB,
    )
    var view0 = dst.create_sub_buffer[DType.uint8](0, out_bytes)
    land_words[DType.uint8](ctx, view0, dst0, out_bytes, out_word)
    comptime if sx_results(OP) == 2:
        var view1 = dst.create_sub_buffer[DType.uint8](words * 8, out_bytes)
        land_words[DType.uint8](ctx, view1, dst1, out_bytes, 0)
        ctx.synchronize()
        _ = view1^
    elif sx_has_flags(OP):
        var words_view = dst.create_sub_buffer[DType.uint8](words * 8, flag_bytes)
        land_words[DType.uint8](ctx, words_view, Int(raised.unsafe_ptr()), flag_bytes, 0)
        ctx.synchronize()
        _ = words_view^
    else:
        ctx.synchronize()
    # the buffers the launch and the copies read, named past the wait (AGENTS.md part 6)
    _ = view0^
    _ = dst^
    _ = plan^
    _ = b0^
    _ = b1^
    _ = b2^
    _ = len(call.plan)
    comptime if sx_has_flags(OP):
        _refuse(call, raised[0] != 0, raised[1] != 0)
    _ = len(raised)


def k_special_group[G: Int](plan: TailsP, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, o4: TailsP, dst: TailsP,
                            second: Int64, n: Int64, which: Int32):
    """Function `which` of group G (`sx_group`), one unit per thread, grid-stride. The function is compared once a thread,
    outside the loop: a unit runs one `sx_element_any`, fixed at compile time. Place r of the results starts r `second` words
    into `dst`."""
    var stride = Int(grid_dim.x) * Int(block_dim.x)
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var step = Int(second)
    comptime for k in range(SX_ELLIPK, SX_KERNEL_LIMIT):
        comptime if sx_is_kernel(k) and sx_group(k) == G:
            if Int(which) == k:
                while i < Int(n):
                    sx_element_any[k](plan, i, o0, o1, o2, o3, o4, dst, dst + step, dst + 2 * step, dst + 3 * step)
                    i += stride


def _device_run_group[G: Int](ctx: DeviceContext, call: _Call, dst0: Int, rest: List[Int], out_word: Int) raises:
    """`_device_run` of a grouped kernel: a fourth and a fifth operand, and up to four results one after the other in one
    buffer."""
    var n = call.units
    var plan = _bytes_up(ctx, Int(call.plan.unsafe_ptr()), TAILS_PLAN_WORDS * 8)
    var b0 = _bytes_up(ctx, call.addresses[0], _operand_bytes(call, 0))
    var b1 = _bytes_up(ctx, call.addresses[1], _operand_bytes(call, 1))
    var b2 = _bytes_up(ctx, call.addresses[2], _operand_bytes(call, 2))
    var b3 = _bytes_up(ctx, call.addresses[3], _operand_bytes(call, 3))
    var b4 = _bytes_up(ctx, call.addresses[4], _operand_bytes(call, 4))
    var out_bytes = call.count * fn_item_bytes(call.dtype)
    var words = (out_bytes + 7) // 8
    var places = 1
    for p in range(_PLACES):  # driver-loop: over the results' places, four
        if call.widths[p] > 0:
            places = p + call.widths[p]
    var dst = ctx.enqueue_create_buffer[DType.uint8](words * 8 * places)
    var blocks = max(1, min(_MAX_BLOCKS, (n + _TPB - 1) // _TPB))
    ctx.enqueue_function[k_special_group[G]](
        plan.unsafe_ptr().bitcast[UInt64](), b0.unsafe_ptr().bitcast[UInt64](), b1.unsafe_ptr().bitcast[UInt64](),
        b2.unsafe_ptr().bitcast[UInt64](), b3.unsafe_ptr().bitcast[UInt64](), b4.unsafe_ptr().bitcast[UInt64](),
        dst.unsafe_ptr().bitcast[UInt64](), Int64(words), Int64(n), Int32(call.kernel), grid_dim=blocks, block_dim=_TPB,
    )
    var views = List[DeviceBuffer[DType.uint8]]()
    for p in range(_PLACES):  # driver-loop: over the results' places, four
        if call.widths[p] > 0:
            var nbytes = out_bytes * call.widths[p]
            var view = dst.create_sub_buffer[DType.uint8](p * words * 8, nbytes)
            land_words[DType.uint8](ctx, view, dst0 if p == 0 else rest[p - 1], nbytes, out_word if p == 0 else 0)
            views.append(view^)
    ctx.synchronize()
    # the buffers the launch and the copies read, named past the wait (AGENTS.md part 6)
    _ = len(views)
    _ = dst^
    _ = plan^
    _ = b0^
    _ = b1^
    _ = b2^
    _ = b3^
    _ = b4^
    _ = len(call.plan)


def _run[DEVICE: Bool](call: _Call, dst0: Int, rest: List[Int], out_word: Int) raises:
    """The instance of the call's kernel on this column (one compare per kernel, or per group of a device, once per call);
    `rest` the addresses of the second, third and fourth results (0: none)."""
    comptime if DEVICE:
        var group = sx_group(call.kernel)
        comptime for g in range(1, SX_GROUPS):
            if group == g:
                _device_run_group[g](process_ctx[CORE_DEVCTX_SLOT](), call, dst0, rest, out_word)
                return
    comptime for k in range(1, SX_KERNEL_LIMIT):
        comptime if sx_is_kernel(k) and not (DEVICE and sx_group(k) > 0):  # the other codes name another kernel (`sx_row`)
            if call.kernel == k:
                comptime if sx_group(k) > 0:
                    _host_run_grouped[k](call, dst0, rest)
                else:
                    comptime if DEVICE:
                        _device_run[k](process_ctx[CORE_DEVCTX_SLOT](), call, dst0, rest[0], out_word)
                    else:
                        _host_run[k](call, dst0, rest[0])
                return
    raise Error("RuntimeError: mojolearn.special: unknown operation " + String(call.kernel))


def _fields(op: Int, kernel: Int) -> List[String]:
    """The RESULT's field names (module note, THE RESULT WORD)."""
    if op == SX_FRESNEL:
        return ["S", "C"]
    if op == SX_ITAIRY:
        return ["Apt", "Bpt", "Ant", "Bnt"]
    if kernel == SX_MODFRESNELP:
        return ["f", "k"]
    if op == SX_FRESNEL_ZEROS:
        return ["zeros_sine", "zeros_cosine"]
    if kernel == SX_MATHIEU_MODCEM1:
        return ["y", "yp"]
    if kernel >= SX_PRO_RAD2 and kernel <= SX_OBL_RAD2_CV:
        return ["s", "sp"]
    if op == SX_PBDN_SEQ:
        return ["dv", "dp"]
    if op == SX_LMBDA:
        return ["vl", "dl"]
    if op == SX_RICCATI_JN:
        return ["jn", "jnp"]
    if op == SX_RICCATI_YN:
        return ["yn", "ynp"]
    if kernel == SX_PBDV_SEQ:
        return ["dv", "dp"]
    if kernel == SX_ELLIPJ:
        return ["sn", "cn", "dn", "ph"]
    if op == SX_AIRY:
        return ["Ai", "Aip", "Bi", "Bip"]
    if op == SX_AIRYE:
        return ["eAi", "eAip", "eBi", "eBip"]
    if op == SX_JNYN_ZEROS:
        return ["Jn", "Jnp", "Yn", "Ynp"]
    if op == SX_AI_ZEROS:
        return ["a", "ap", "ai", "aip"]
    if op == SX_BI_ZEROS:
        return ["b", "bp", "bi", "bip"]
    if op == SX_Y0_ZEROS:
        return ["z0n", "y0pz0n"]
    if op == SX_Y1_ZEROS:
        return ["z1n", "y1pz1n"]
    if op == SX_Y1P_ZEROS:
        return ["z1pn", "y1z1pn"]
    if kernel == SX_SPH_HARM_Y:
        return ["result", "gradient", "hessian"]
    if op == SX_LQN:
        return ["Qn_z", "Qn_d_z"]
    if op == SX_LQMN:
        return ["Qmn_z", "Qmn_d_z"]
    if kernel == SX_KELVIN:
        return ["Be", "Ke", "Bep", "Kep"]
    if op == SX_ITJ0Y0 or op == SX_IT2J0Y0:
        return ["ij0", "iy0"]
    if op == SX_ITI0K0 or op == SX_IT2I0K0:
        return ["ii0", "ik0"]
    if kernel == SX_MATHIEU_CEM:
        return ["y", "yp"]
    if kernel >= SX_PRO_ANG1 and kernel <= SX_OBL_RAD1:
        return ["s", "sp"]
    if kernel == SX_PBDV:
        return ["d", "dp"]
    if kernel == SX_PBVV:
        return ["pv", "pvp"]
    if kernel == SX_PBWA:
        return ["w", "wp"]
    if sx_is_rule(kernel):
        return ["x", "w", "mu"]
    if sx_results(kernel) == 2:
        return ["si", "ci"]
    return ["result"]


def _over_lists(op: Int, kernel: Int, lists: List[List[UInt64]], count: Int) -> _Call:
    """A call of `count` elements whose operands are this module's own lists of words, each of `len(lists[0])` elements (they
    are named again by the caller past the run, which reads them by address)."""
    var call = _Call(op, kernel)
    var n = len(lists[0])
    var shape = List[Int](length=1, fill=n)
    for k in range(SX_OPERANDS):  # driver-loop: over the operand slots, four
        if k < len(lists):
            _put_operand(call.plan, k, shape, FN_F64, shape)
            call.addresses[k] = Int(lists[k].unsafe_ptr())
        else:
            _constant(call.plan, k, D64_ZERO)
    call.count = count
    call.units = n
    call.shape.append(count)
    call.plan[TP_EXT] = UInt64(n)
    call.plan[TP_RANK] = UInt64(1)
    call.plan[TP_N] = UInt64(n)
    call.plan[TP_C0] = UInt64(count)
    for k in range(sx_results(kernel)):  # driver-loop: over the kernel's results
        call.widths[k] = 1
    return call^


def _merged_zeros[DEVICE: Bool](op: Int, a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """jnjnp_zeros: the first nt zeros of all the J_n and J_n' together, ascending, with the order n, the serial number m and the
    kind t (0 J_n, 1 J_n') of each. The host lists the candidates, a loop over orders and serial numbers with no function of
    data: a zero lies within 1 of where the phase of its expansion puts it (core/special_bessel_more_d64.mojo
    `_phase_start`), so those put below an edge that has nt of them more than 1 below it hold the first nt. Two launches do
    the rest on the call's column: each candidate's zero, then each one's place. J_0' = -J_1, so its zeros are J_1's: of two
    equal ones the zero of J_n comes first (SciPy's order of a tie is the rounding's).
    BETWEEN THE LAUNCHES the candidates' zeros come to the host once, for the second launch's operands: some 2,600 numbers for
    the largest nt, a size of the request (nt), not of any data; the host compares and merges none of them. The lists the two
    launches read by address are held here past both (the device's copies of them are the run's own buffers)."""
    var refusal = String("ValueError: Number must be integer <= 1200.")
    var nt = _whole(op, a, q, 0, "nt", 0, refusal)
    if nt > 1200:
        raise Error(refusal)
    var names: List[String] = ["zo", "n", "m", "t"]
    var dtypes: List[Int] = [FN_F64, FN_I64, FN_I64, FN_I64]
    var r = FnResult(names^, dtypes^)
    var shape = List[Int](length=1, fill=nt)
    var first = r.alloc(0, shape)
    var rest = List[Int]()
    for k in range(1, 4):  # driver-loop: over the function's results
        rest.append(r.alloc(k, shape))
    if nt == 0:
        return r.mint()
    # the zeros put below X number about X^2 / 4
    var edge = dadd(dsqrt(dw(4.0 * Float64(nt))), dw(4.0))
    var orders = List[UInt64]()
    var kinds = List[UInt64]()
    var serials = List[UInt64]()
    var inside = 0
    while True:  # driver-loop: over the edge, until it holds enough (a few steps: the count grows like its square)
        orders.clear()
        kinds.clear()
        serials.clear()
        inside = 0
        var closer = dsub(edge, D64_TWO)
        for kind in range(2):  # driver-loop: over J_n and J_n' (every J_n first: the earlier of two equal zeros leads)
            var n = 0
            while dv(edge) > Float64(n):  # driver-loop: over the orders (a zero of order n is above n)
                var i = 0
                while True:  # driver-loop: over the serial numbers
                    var at = sx_zero_start(n, kind, i)
                    if not (dv(at) <= dv(edge)):
                        break
                    if dv(at) <= dv(closer):
                        inside += 1
                    orders.append(dw(Float64(n)))
                    kinds.append(dw(Float64(kind)))
                    serials.append(dw(Float64(i)))
                    i += 1
                n += 1
        if inside >= nt:
            break
        edge = dadd(edge, D64_TWO)
    var total = len(orders)
    var zeros = List[UInt64](length=total, fill=UInt64(0))
    var none: List[Int] = [0, 0, 0]
    var operands = List[List[UInt64]]()
    operands.append(orders^)
    operands.append(kinds^)
    operands.append(serials^)
    var find = _over_lists(op, SX_ZERO_AT, operands, total)
    _run[DEVICE](find, Int(zeros.unsafe_ptr()), none, 0)
    # the whole numbers go through the second launch as they are to stand in the result: int64 words
    var words = List[List[UInt64]]()
    words.append(zeros^)
    var count_n = List[UInt64](capacity=total)
    var count_m = List[UInt64](capacity=total)
    var count_t = List[UInt64](capacity=total)
    for c in range(total):  # driver-loop: over the candidates' numbers, at most some 2600
        count_n.append(UInt64(Int(dv(operands[0][c]))))
        count_m.append(UInt64(Int(dv(operands[2][c])) + 1))
        count_t.append(UInt64(Int(dv(operands[1][c]))))
    words.append(count_n^)
    words.append(count_m^)
    words.append(count_t^)
    var merge = _over_lists(op, SX_ZEROS_MERGE, words, nt)
    _run[DEVICE](merge, first, rest, 0)
    _ = len(operands)  # read through their addresses by the two runs
    _ = len(words)
    return r.mint()


def _kelvin_zeros[DEVICE: Bool](op: Int, a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """kelvin_zeros: the first nt zeros of the eight Kelvin functions, a result and a launch each (ber_zeros .. keip_zeros)."""
    var names: List[String] = ["ber", "bei", "ker", "kei", "berp", "beip", "kerp", "keip"]
    var dtypes = List[Int](length=8, fill=FN_F64)
    var r = FnResult(names^, dtypes^)
    var none: List[Int] = [0, 0, 0]
    for k in range(8):  # driver-loop: over the eight functions
        var call = _admit_sequence(SX_BER_ZEROS + k, SX_BER_ZEROS, a, q)
        call.units = call.count
        call.widths[0] = 1
        _run[DEVICE](call, r.alloc(k, call.shape), none, 0)
    return r.mint()


def special_elem_complex_call[DEVICE: Bool](kernel: Int, a: List[Int], q: List[Int]) raises -> Int:
    """A call of core/special_fn_entry.mojo's table whose argument is complex: `kernel` (SX_ERF_Z .. SX_ZETA_Z) on this table's
    request, which the caller has written (the module note, THE REQUEST); its answer is that function's RESULT word. A GPU column
    holds the device-work lock around it, as `special_elem_entry_v1` does (given back by the hold's end where the call raises)."""
    var handle: Int
    var words = FnIntPtr(unsafe_from_address=Int(a.unsafe_ptr()))
    var ints = FnIntPtr(unsafe_from_address=Int(q.unsafe_ptr()))
    comptime if DEVICE:
        var hold = DeviceWorkHold(device_work_entry())
        handle = _call_entry[DEVICE](kernel, words, ints)
        hold.give()
    else:
        handle = _call_entry[DEVICE](kernel, words, ints)
    _ = len(a)  # read through their addresses by the call: named again past it
    _ = len(q)
    return handle


def _call_entry[DEVICE: Bool](op: Int, a: FnIntPtr, q: FnIntPtr) raises -> Int:
    """One call: admission, the destination (the caller's `out` or the RESULT's fields), the elements, the RESULT (0 with
    `out`)."""
    if op == SX_JNJNP_ZEROS:
        return _merged_zeros[DEVICE](op, a, q)
    if op == SX_KELVIN_ZEROS:
        return _kelvin_zeros[DEVICE](op, a, q)
    var call = _admit(op, a, q)
    if call.units == 0:  # an element a unit, an entry an element in each result
        call.units = call.count
        for k in range(sx_results(call.kernel)):  # driver-loop: over the function's results, at most four
            call.widths[k] = 1
    if a[_A_OUT] != 0:
        var given = fn_array(a, q, _A_OUT, _I_OUT, _I_OUT + 9)
        if given.dtype & ~DEVICE_ARRAY_BIT != call.dtype:
            raise Error("TypeError: " + _name(op) + ": out has dtype code " + String(given.dtype & ~DEVICE_ARRAY_BIT)
                        + "; the result has dtype code " + String(call.dtype) + " and is written to an array of that dtype")
        if not _same(given.dims, call.shape):
            raise Error("ValueError: non-broadcastable output operand with shape " + _np_shape(given.dims)
                        + " doesn't match the broadcast shape " + _np_shape(call.shape))
        if call.count > 0:
            _run[DEVICE](call, a[_A_OUT], [0, 0, 0], given.dtype)
        return 0
    var names = _fields(op, call.kernel)
    var dtypes = List[Int](length=len(names), fill=call.dtype)
    var r = FnResult(names^, dtypes^)
    var first = r.alloc(0, call.shape)
    var rest: List[Int] = [0, 0, 0]
    for k in range(1, sx_results(call.kernel)):  # driver-loop: over the function's results, at most four
        rest[k - 1] = r.alloc(k, call.shape)
    if call.widths[1] == 2:  # a harmonic's gradient (.., 2) and Hessian (.., 2, 2); neither at diff_n 0
        var more = call.shape.copy()
        more.append(2)
        rest[0] = r.alloc(1, more)
        if call.widths[3] > 0:
            more.append(2)
            rest[2] = r.alloc(2, more)
    if sx_is_rule(call.kernel) and q[_I_FLAG] != 0:
        TailsP(unsafe_from_address=r.alloc(2, List[Int]()))[0] = dcanon(call.mass)
    if call.count > 0:
        _run[DEVICE](call, first, rest, 0)
    return r.mint()


def _field_dims(field: ResultArray) -> List[Int]:
    """A field's shape."""
    if field.rank > 2:
        return field.shape.copy()
    var dims = List[Int]()
    if field.rank > 0:
        dims.append(field.rows)
    if field.rank > 1:
        dims.append(field.cols)
    return dims^


def _listed(a: FnIntPtr) raises -> List[FnArray]:
    """The arrays of the list whose table is lent in `out`'s address slot."""
    var table = fn_ints(a[_A_OUT])
    var found = List[FnArray]()
    for i in range(table[0]):  # driver-loop: over the caller's arrays, one a result
        var at = 1 + i * _LIST_WORDS
        var dims = List[Int]()
        if table[at + 3] != 0:
            var block = fn_ints(table[at + 3])
            for d in range(block[0]):  # small-loop(the array's axes: at most 8)
                dims.append(block[1 + d])
        found.append(FnArray(table[at], table[at + 2], dims^))
    return found^


def ufunc_land[DEVICE: Bool](who: String, handle: Int, mask: FnArray, outs: List[FnArray]) raises -> Int:
    """The answer of a call made without `where` and `out` (the RESULT `handle`, which this call frees) landed through the mask
    (not given: every element) in the caller's arrays `outs`, one a result, or in a new RESULT (`outs` empty): that RESULT, or
    0 when the caller's arrays hold it all. NumPy's words for shapes that do not broadcast."""
    try:
        ref fields = result_at(handle)[].arrays
        if len(outs) > 0 and len(outs) != len(fields):
            raise Error("ValueError: The 'out' tuple must have exactly one entry per ufunc output")
        var one = List[UInt8]()
        var bits = where_bits(mask.address, mask.dtype, mask.rank(), one)
        var names = List[String]()
        var dtypes = List[Int]()
        for k in range(len(fields)):  # small-loop(the function's results: at most four)
            names.append(fields[k].name.copy())
            dtypes.append(fields[k].dtype)
        var r = FnResult(names^, dtypes^)
        for k in range(len(fields)):  # driver-loop: over the function's results, at most four
            var dims = _field_dims(fields[k])
            var shapes = List[List[Int]]()
            shapes.append(dims.copy())
            shapes.append(mask.dims.copy())
            var shape = _broadcast(shapes)
            var dst = 0
            var word = 0
            if len(outs) > 0:
                word = outs[k].dtype
                if word & ~DEVICE_ARRAY_BIT != fields[k].dtype:
                    raise Error("TypeError: " + who + ": out has dtype code " + String(word & ~DEVICE_ARRAY_BIT)
                                + "; the result has dtype code " + String(fields[k].dtype)
                                + " and is written to an array of that dtype")
                if not _same(outs[k].dims, shape):
                    raise Error("ValueError: non-broadcastable output operand with shape " + _np_shape(outs[k].dims)
                                + " doesn't match the broadcast shape " + _np_shape(shape))
                dst = outs[k].address
            else:
                dst = r.alloc(k, shape)
            var plan = where_plan(dims, mask.dims, shape, fn_item_bytes(fields[k].dtype), len(outs) > 0)
            where_run[DEVICE](Int(plan.unsafe_ptr()), Int(fields[k].data.unsafe_ptr()), bits, dst, word)
            _ = len(plan)  # read through its address above
        _ = len(one)
        result_release(handle)
        return r.mint()
    except problem:
        result_release(handle)
        raise problem^


def _landed[DEVICE: Bool](op: Int, a: FnIntPtr, q: FnIntPtr, several: Bool) raises -> Int:
    """A call with `where`, or with an `out` for each of several results (module note)."""
    var addresses = List[Int](capacity=SPECIAL_ELEM_ADDRESSES)
    var ints = List[Int](capacity=SPECIAL_ELEM_INTS)
    for k in range(SPECIAL_ELEM_ADDRESSES):  # small-loop(the request's addresses)
        addresses.append(0 if k == _A_OUT or k == _A_WHERE else a[k])
    for k in range(SPECIAL_ELEM_INTS):  # small-loop(the request's ints)
        ints.append(q[k])
    var mask = fn_array(a, q, _A_WHERE, _I_WHERE, _I_WHERE + 9)
    var outs = List[FnArray]()
    if several:
        outs = _listed(a)
    elif a[_A_OUT] != 0:
        outs.append(fn_array(a, q, _A_OUT, _I_OUT, _I_OUT + 9))
    var handle = _call_entry[DEVICE](op, fn_ints(Int(addresses.unsafe_ptr())), fn_ints(Int(ints.unsafe_ptr())))
    _ = len(addresses)  # read through their addresses by the call
    _ = len(ints)
    return ufunc_land[DEVICE](_name(op), handle, mask, outs)


def _entry_body[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, nf: Int, result: Int, context: Int,
                              sink: NativeDescriptorError) -> Int:
    try:
        if (na != SPECIAL_ELEM_ADDRESSES or np != SPECIAL_ELEM_INTS or nf != SPECIAL_ELEM_FLOATS or not aa or not pp
                or not result):
            raise Error("RuntimeError: mojolearn.special elementwise entry: the request layout differs")
        if operation < 1 or operation >= SX_END:
            raise Error("RuntimeError: mojolearn.special: unknown operation " + String(operation))
        var a = FnIntPtr(unsafe_from_address=aa)
        var q = FnIntPtr(unsafe_from_address=pp)
        var several = a[_A_OUT] != 0 and sx_results(sx_row(operation).kernel) > 1
        var handle: Int
        if several or a[_A_WHERE] != 0:
            handle = _landed[DEVICE](operation, a, q, several)
        else:
            handle = _call_entry[DEVICE](operation, a, q)
        FnIntPtr(unsafe_from_address=result)[] = handle
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


def special_elem_entry_v1[DEVICE: Bool](operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                                        result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The entry on the column DEVICE names (module note); a GPU column holds the device-work lock around the body
    (core/device_work_lock.mojo, re-entrant)."""
    comptime if DEVICE:
        var hold = DeviceWorkHold(device_work_entry())
        var status = _entry_body[DEVICE](operation, aa, na, pp, np, nf, result, context, sink)
        hold.give()
        return status
    else:
        return _entry_body[DEVICE](operation, aa, na, pp, np, nf, result, context, sink)
