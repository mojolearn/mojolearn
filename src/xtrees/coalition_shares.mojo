# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN ATTRIBUTION AS A LINEAR MAP OF THE MODEL'S ANSWERS (lane w1249, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md part (f)).
KernelExplainer and PermutationExplainer ask a model for its mean answer v(S) with the features of a coalition S from the explained row
and the others from the background, and each feature's value is a sum of those with numbers of its own:

  phi_f = sum_S a_f(S) v(S)

The coalitions and the numbers a depend on the count of features, the sample count and the seed alone, neither on the row nor on the
model, so they are constants of the derivative in the row. Both are made here for the drawn coalitions of the explainers themselves
(xtrees/agnostic.mojo's masks and permutations, row number and seed the same), for autograd/member_compose_explained.mojo.

  permutation   v at the 2 d + 1 steps of each of P walks (d on, then d off): a = +1 / (2 P) at the step after a feature turns on and at
                the one before it turns off, -1 / (2 P) at their neighbours
  kernel        the m coalitions of the schedule, then the whole row and the background alone. The weighted least squares with the values'
                sum held: with e_sr = z_sr - z_sd (z the mask, d the last feature), W the weights, G = (E'WE)^-1 E'W,
                phi_r = sum_s G_rs (v_s - v_none - z_sd (v_all - v_none)) for r < d, phi_d = v_all - v_none - sum_r phi_r

CARE: float64 arithmetic of one fixed order on the host, once a recorded call, the explained rows over the cores. State: none. Unsafe
memory operations: the views of the lists made here, each alive past its last read."""
from core.host_parallel import host_parallelize
from core.hostptr import f64_ptr
from std.memory import bitcast
from xtrees.agnostic import I32P, I64P, U64P, kshap_mask_unit, pshap_perm_unit
from xtrees.api_kernels import kshap_schedule

comptime _F32P = MutPointer[Float32, MutAnyOrigin]
comptime _I64H = MutPointer[Int64, MutUntrackedOrigin]


struct CoalitionShares(Movable):
    """`count` coalitions a row; `masks` (rows, count, features), 1 where the feature is the explained row's; `shares` (rows, features,
    count), the numbers a_f(S)."""
    var count: Int
    var masks: List[Float32]
    var shares: List[Float32]
    #: the least squares of some row has no one solution: too few coalitions
    var unsettled: Bool

    def __init__(out self, rows: Int, features: Int, count: Int):
        self.count = count
        self.masks = List[Float32](length=rows * features * count, fill=Float32(0))
        self.shares = List[Float32](length=rows * features * count, fill=Float32(0))
        self.unsettled = False


def permutation_count(d: Int, walks: Int) -> Int:
    return walks * (2 * d + 1)


def permutation_shares(n: Int, d: Int, walks: Int, seed: Int) raises -> CoalitionShares:
    """PermutationExplainer's, of `n` rows (module note)."""
    var span = 2 * d + 1
    var made = CoalitionShares(n, d, walks * span)
    var perm = List[Int32](length=n * walks * d, fill=Int32(0))
    var inv = List[Int32](length=n * walks * d, fill=Int32(0))
    var perm_at = Int(perm.unsafe_ptr())
    var inv_at = Int(inv.unsafe_ptr())
    var masks_at = Int(made.masks.unsafe_ptr())
    var shares_at = Int(made.shares.unsafe_ptr())

    def task(row: Int) {imm d, imm walks, imm seed, imm span, imm perm_at, imm inv_at, imm masks_at, imm shares_at}:
        var pm = I32P(unsafe_from_address=perm_at)
        var iv = I32P(unsafe_from_address=inv_at)
        var count = walks * span
        var mask = _F32P(unsafe_from_address=masks_at).unsafe_offset(row * count * d)
        var share = _F32P(unsafe_from_address=shares_at).unsafe_offset(row * d * count)
        var part = Float32(1.0 / Float64(2 * walks))
        for p in range(walks):  # native data loop (one row's walks)
            pshap_perm_unit(row * walks + p, d, walks, seed, 0, pm, iv)
            for f in range(d):  # native data loop (its features)
                var at = Int(iv[unsafe_offset=(row * walks + p) * d + f])
                for o in range(span):  # native data loop (the walk's steps)
                    var on = at < o if o <= d else at >= o - d
                    if on:
                        mask[unsafe_offset=(p * span + o) * d + f] = Float32(1)
                var line = share.unsafe_offset(f * count + p * span)
                # (added, not set: the step after the last feature turned on is the step before the first turns off)
                line[unsafe_offset=at + 1] += part
                line[unsafe_offset=at] -= part
                line[unsafe_offset=d + at] += part
                line[unsafe_offset=d + at + 1] -= part

    host_parallelize(task, n, n * walks * d * span)
    _ = len(perm)
    _ = len(inv)
    return made^


struct KernelSchedule(Movable):
    """KernelExplainer's coalitions by size (xtrees/api_kernels.mojo `kshap_schedule`) for `d` features and `asked` coalitions."""
    var size_off: List[Int64]
    var size_w: List[Float64]
    var cdf: List[Float64]
    var words: List[Int64]

    def __init__(out self, d: Int, asked: Int) raises:
        var h = max(1, d // 2)
        self.size_off = List[Int64](length=h + 1, fill=Int64(0))
        self.size_w = List[Float64](length=h, fill=0.0)
        self.cdf = List[Float64](length=h, fill=0.0)
        self.words = List[Int64](length=6, fill=Int64(0))
        if d > 1:
            var most = min(asked, (1 << d) - 2) if d <= 30 else asked
            _ = kshap_schedule(d, max(most, 0), _I64H(unsafe_from_address=Int(self.size_off.unsafe_ptr())),
                               f64_ptr(Int(self.size_w.unsafe_ptr())), f64_ptr(Int(self.cdf.unsafe_ptr())),
                               _I64H(unsafe_from_address=Int(self.words.unsafe_ptr())))

    def drawn(self) -> Int:
        """The coalitions a row."""
        return Int(self.words[0])


def kernel_shares(n: Int, d: Int, schedule: KernelSchedule, seed: Int) raises -> CoalitionShares:
    """KernelExplainer's, of `n` rows: the schedule's coalitions, then the whole row, then the background alone (module note)."""
    var m = schedule.drawn()
    var count = m + 2
    var made = CoalitionShares(n, d, count)
    var masks = List[Int32](length=max(n * m * d, 1), fill=Int32(0))
    var perm = List[Int32](length=max(n * m * d, 1), fill=Int32(0))
    var weight = List[UInt64](length=max(n * m, 1), fill=UInt64(0))
    var bad = List[Int32](length=max(n, 1), fill=Int32(0))
    var words: List[Int] = [
        Int(schedule.words[1]), Int(schedule.words[2]), Int(schedule.words[3]), Int(schedule.words[4]),
        Int(schedule.size_off.unsafe_ptr()), Int(schedule.size_w.unsafe_ptr()), Int(schedule.cdf.unsafe_ptr()),
        Int(masks.unsafe_ptr()), Int(perm.unsafe_ptr()), Int(weight.unsafe_ptr()), Int(bad.unsafe_ptr()),
        Int(made.masks.unsafe_ptr()), Int(made.shares.unsafe_ptr()),
    ]
    var sampled = bitcast[DType.uint64](schedule.words[5])

    def task(row: Int) {imm words, imm sampled, imm d, imm m, imm count, imm seed}:
        var mk = I32P(unsafe_from_address=words[7])
        var w = U64P(unsafe_from_address=words[9])
        var mask = _F32P(unsafe_from_address=words[11]).unsafe_offset(row * count * d)
        var share = _F32P(unsafe_from_address=words[12]).unsafe_offset(row * d * count)
        for s in range(m):  # native data loop (one row's coalitions)
            var t = row * m + s
            kshap_mask_unit(t, d, m, words[0], words[1], words[2], words[3], seed, 0, I64P(unsafe_from_address=words[4]),
                            U64P(unsafe_from_address=words[5]), U64P(unsafe_from_address=words[6]), sampled,
                            I32P(unsafe_from_address=words[8]), mk, w)
            for f in range(d):  # native data loop (its features)
                mask[unsafe_offset=s * d + f] = Float32(Int(mk[unsafe_offset=t * d + f]))
        for f in range(d):  # native data loop (the whole row)
            mask[unsafe_offset=m * d + f] = Float32(1)
        var q = d - 1
        # the normal matrix beside its right side: (q, q + m), then reduced to the identity beside G
        var width = q + m
        var a = List[Float64](length=max(q * width, 1), fill=0.0)
        for s in range(m):  # native data loop (as above)
            var z = mk.unsafe_offset((row * m + s) * d)
            var last = Float64(Int(z[unsafe_offset=q]))
            var one = bitcast[DType.float64](w[unsafe_offset=row * m + s])
            for r in range(q):  # native data loop (its features)
                var turned = one * (Float64(Int(z[unsafe_offset=r])) - last)
                a[r * width + q + s] = turned
                if turned != 0.0:
                    for c in range(q):  # native data loop (as above)
                        a[r * width + c] += turned * (Float64(Int(z[unsafe_offset=c])) - last)
        for col in range(q):  # native data loop (the matrix's columns)
            var pivot = col
            for r in range(col + 1, q):  # native data loop (its rows)
                if abs(a[r * width + col]) > abs(a[pivot * width + col]):
                    pivot = r
            var head = a[pivot * width + col]
            if abs(head) < 1.0e-12:
                I32P(unsafe_from_address=words[10])[unsafe_offset=row] = Int32(1)
                return
            for c in range(col, width):  # native data loop (one row of it)
                var held = a[pivot * width + c]
                a[pivot * width + c] = a[col * width + c]
                a[col * width + c] = held / head
            for r in range(q):  # native data loop (its rows)
                var by = a[r * width + col]
                if r == col or by == 0.0:
                    continue
                for c in range(col, width):  # native data loop (one row of it)
                    a[r * width + c] -= by * a[col * width + c]
        # the last feature: what the others leave of v_all - v_none
        var line = share.unsafe_offset(q * count)
        var rest = List[Float64](length=count, fill=0.0)
        rest[m] = 1.0
        rest[m + 1] = -1.0
        for r in range(q):  # native data loop (the other features)
            var with_last = 0.0
            var without = 0.0
            for s in range(m):  # native data loop (the coalitions)
                var g = a[r * width + q + s]
                share[unsafe_offset=r * count + s] = Float32(g)
                rest[s] -= g
                if mk[unsafe_offset=(row * m + s) * d + q] != 0:
                    with_last += g
                else:
                    without += g
            share[unsafe_offset=r * count + m] = Float32(-with_last)
            share[unsafe_offset=r * count + m + 1] = Float32(-without)
            rest[m] += with_last
            rest[m + 1] += without
        for s in range(count):  # native data loop (as above)
            line[unsafe_offset=s] = Float32(rest[s])

    host_parallelize(task, n, n * (m + 1) * d * d)
    for row in range(n):  # native data loop (the rows' words)
        made.unsettled = made.unsettled or bad[row] != 0
    _ = len(masks)
    _ = len(perm)
    _ = len(weight)
    _ = len(words)
    return made^
