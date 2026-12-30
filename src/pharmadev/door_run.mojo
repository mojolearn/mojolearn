# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of the drug-development door's data passes (lane FW-FN1, wave 6): the loops over rows, subjects and curves
that the door (bindings/pharmadev_native_door.mojo) ran around its typed `PdDriver` calls, MOVED UNCHANGED from it:
`pd_unit_rows`' broadcast copy, `_pd_fill_rows`' per-subject rows (with the reference volumes and flows), pbpk's unit
bioavailability rows, and the PACK passes of nca (`lambda_z_n_points`), drm (rss, sigma, status, n_iter, df,
converged) and pbpk (nfev, njev, nlu, nsteps). The same task counts, chunks, loops, stores and expressions. The
subjects from their IDs are pkpd/door_run.mojo's `pk_subject_changes`; pbpk's records are laid out by the library's
own column (pkpd/records.mojo). The door admits each column (UNPACK), allocates each list or public array, hands the data addresses here and
names each buffer again after the call. Typed values and addresses only: no Python object, no Python import."""
from core.host_parallel import host_parallelize
from pharmadev.codes import PD_NCA_INTS, PD_DRC_STATS, PD_DRC_INTS, PD_FIT_CONVERGED, PD_FIT_STATIONARY, PB_N
from pharmadev.pbpk_defaults import pb_default_volume, pb_default_flow
from pkpd.codes import PK_STAT_WORDS
# lane w1116 (`pd_pbpk_concentration_tangent`): the model's words and the pinned scalar operations, leaves both
from pharmadev.codes import PB_PHYS, PB_BP, PB_V0, PB_VEN, PB_LUMEN
from core.pinned_scalar import pk_a, pk_m, pk_q, pk_s

#: Subjects per host task of the per-subject value rows.
comptime PD_SUBJECTS_PER_TASK = 512

#: `pd_fill_rows`' kinds of default: every word the given fill, the reference volumes, the reference flows
comptime PD_FILL = 0
comptime PD_VOLUMES = 1
comptime PD_FLOWS = 2


def pd_broadcast_rows(dst_address: Int, src_address: Int, units: Int, width: Int):
    """One (width,) row copied to every unit's row of the (units x width) words at `dst_address`, across the host's
    cores (the door's `pd_unit_rows` for a shared row)."""
    var dp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=dst_address)
    var per = PD_SUBJECTS_PER_TASK
    var addr = src_address

    def copy_rows(task: Int) {imm dp, imm addr, imm units, imm per, imm width}:
        var sp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=addr)
        for i in range(task * per, min(units, (task + 1) * per)):  # the task's units
            for k in range(width):  # small-loop(the row's words: a model-sized width)
                dp[unsafe_offset=i * width + k] = sp[unsafe_offset=k]

    host_parallelize(copy_rows, (units + per - 1) // per, units * width)


def pd_fill_rows(dst_address: Int, src: Int, mode: Int, value: Float32, kind: Int, s: Int, width: Int, stride: Int,
                 at: Int):
    """Every subject's `width` words at dst[subject * stride + at ..]: mode 0 the default of `kind` (`value`, or the
    reference volumes / flows, pharmadev/pbpk_defaults.mojo), 1 `value`, 2 the one row at `src` for every subject,
    3 a row per subject at `src`; across the host's cores (the door's `_pd_fill_rows`)."""
    var dp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=dst_address)
    var per = PD_SUBJECTS_PER_TASK

    def rows(task: Int) {imm dp, imm src, imm mode, imm value, imm kind, imm s, imm per, imm width, imm stride,
                         imm at}:
        var sp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=src)
        for i in range(task * per, min(s, (task + 1) * per)):  # the task's subjects
            for k in range(width):  # small-loop(the row's words: a model-sized width)
                var v = value
                if mode == 0:
                    if kind == PD_VOLUMES:
                        v = pb_default_volume(k)
                    elif kind == PD_FLOWS:
                        v = pb_default_flow(k)
                elif mode == 2:
                    v = sp[unsafe_offset=k]
                elif mode == 3:
                    v = sp[unsafe_offset=i * width + k]
                dp[unsafe_offset=i * stride + at + k] = v

    host_parallelize(rows, (s + per - 1) // per, 8 * s * width)


def pd_unit_bioavailability(dmod_address: Int, s: Int):
    """pbpk's dose modifiers: F = 1 on every compartment of every subject (the first PB_N words of each subject's
    4 PB_N), across the host's cores."""
    var dp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=dmod_address)
    var per = PD_SUBJECTS_PER_TASK

    def unit_f(task: Int) {imm dp, imm s, imm per}:
        for i in range(task * per, min(s, (task + 1) * per)):  # the task's subjects
            for c in range(PB_N):  # small-loop(compartments: F = 1)
                dp[unsafe_offset=i * 4 * PB_N + c] = Float32(1.0)

    host_parallelize(unit_f, (s + per - 1) // per, 2 * s)


def pd_pbpk_concentration_tangent(sens_address: Int, amounts_address: Int, phys_address: Int, offsets_address: Int,
                                  s: Int, dirs: Int, first_word: Int, dst_address: Int):
    """pbpk_simulate's concentration_sensitivities (lane w1116) from its sensitivities: the derivative of every
    concentration column (pharmadev/pbpk_bodies.mojo `pb_subject`: the lumen's amount; a state's amount over its volume;
    the venous plasma, A_ven / (V_ven BP)) along direction d, word first_word + d of the subject's physiology row
    (first_word -1: an initial amount, which no volume depends on). With A the amount, sA its derivative, V the
    volume and dV = 1 where the direction IS that volume's word, else 0:
        d (A / V) = (sA - (A / V) dV) / V;   plasma: d (A / (V BP)) = (sA - (A / (V BP)) (dV BP + V dBP)) / (V BP).
    sens is (rows, PB_N, dirs), amounts (rows, PB_N), the answer (rows, PB_N + 1, dirs), row-major; subject i's rows
    are [offsets[i], offsets[i + 1]). The subjects are split over the host's cores. Reached only by a call that
    asks for sensitivities."""
    var sens = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=sens_address)        # read only
    var amounts = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=amounts_address)  # read only
    var phys = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=phys_address)        # read only
    var off = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=offsets_address)        # read only
    var dst = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=dst_address)
    var per = PD_SUBJECTS_PER_TASK

    def columns(task: Int) {imm sens, imm amounts, imm phys, imm off, imm dst, imm s, imm per, imm dirs,
                            imm first_word}:
        for i in range(task * per, min(s, (task + 1) * per)):  # the task's subjects
            var pb = i * PB_PHYS
            var bp = phys[unsafe_offset=pb + PB_BP]
            for r in range(Int(off[unsafe_offset=i]), Int(off[unsafe_offset=i + 1])):  # the subject's rows
                for d in range(dirs):  # small-loop(directions: the group's parameters)
                    var word = first_word + d if first_word >= 0 else -1
                    var sa = r * PB_N * dirs + d   # sens[r, state, d] at sa + state * dirs
                    var ca = r * (PB_N + 1) * dirs + d
                    dst[unsafe_offset=ca + PB_LUMEN * dirs] = sens[unsafe_offset=sa + PB_LUMEN * dirs]
                    for st in range(PB_VEN, PB_N):  # small-loop(states: an amount over its volume)
                        var vi = PB_V0 + st - PB_VEN
                        var v = phys[unsafe_offset=pb + vi]
                        var c = pk_q(amounts[unsafe_offset=r * PB_N + st], v)
                        var dv = Float32(1.0) if word == vi else Float32(0.0)
                        dst[unsafe_offset=ca + st * dirs] = pk_q(pk_s(sens[unsafe_offset=sa + st * dirs], pk_m(c, dv)), v)
                    var v_ven = phys[unsafe_offset=pb + PB_V0]
                    var den = pk_m(v_ven, bp)
                    var cp = pk_q(amounts[unsafe_offset=r * PB_N + PB_VEN], den)
                    var dden = pk_a(pk_m(Float32(1.0) if word == PB_V0 else Float32(0.0), bp),
                                    pk_m(v_ven, Float32(1.0) if word == PB_BP else Float32(0.0)))
                    dst[unsafe_offset=ca + PB_N * dirs] = pk_q(pk_s(sens[unsafe_offset=sa + PB_VEN * dirs], pk_m(cp, dden)), den)

    host_parallelize(columns, (s + per - 1) // per, 64 * s * dirs)


def pd_pack_points(npts_address: Int, ints_address: Int, s: Int):
    """nca's `lambda_z_n_points`: each subject's int word 1 into the int32 array at `npts_address`."""
    var npa = npts_address
    var inp = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=ints_address)
    var per = PD_SUBJECTS_PER_TASK

    def pack_points(task: Int) {imm npa, imm inp, imm s, imm per}:
        var np_ptr = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=npa)
        for i in range(task * per, min(s, (task + 1) * per)):  # the task's subjects
            np_ptr[unsafe_offset=i] = inp[unsafe_offset=i * PD_NCA_INTS + 1]

    host_parallelize(pack_points, (s + per - 1) // per, 32 * s)


def pd_pack_curves(ra: Int, sa: Int, sta: Int, ita: Int, dfa: Int, cva: Int, stats_address: Int, ints_address: Int,
                   curves: Int):
    """drm's per-curve arrays from the stats and int words: rss, sigma (float32), status, n_iter, df (int32) and
    converged (uint8: converged or stationary), across the host's cores."""
    var stp = MutPointer[Float32, MutAnyOrigin](unsafe_from_address=stats_address)
    var inp = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=ints_address)
    var per = PD_SUBJECTS_PER_TASK

    def pack_curves(task: Int) {imm ra, imm sa, imm sta, imm ita, imm dfa, imm cva, imm stp, imm inp, imm curves,
                                imm per}:
        var rp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=ra)
        var sp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=sa)
        var cp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=sta)
        var ip = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=ita)
        var dp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=dfa)
        var vp = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=cva)
        for c in range(task * per, min(curves, (task + 1) * per)):  # the task's curves
            rp[unsafe_offset=c] = stp[unsafe_offset=c * PD_DRC_STATS]
            sp[unsafe_offset=c] = stp[unsafe_offset=c * PD_DRC_STATS + 1]
            var code = inp[unsafe_offset=c * PD_DRC_INTS]
            cp[unsafe_offset=c] = code
            ip[unsafe_offset=c] = inp[unsafe_offset=c * PD_DRC_INTS + 1]
            dp[unsafe_offset=c] = inp[unsafe_offset=c * PD_DRC_INTS + 2]
            vp[unsafe_offset=c] = UInt8(1) if (Int(code) == PD_FIT_CONVERGED or Int(code) == PD_FIT_STATIONARY) else UInt8(0)

    host_parallelize(pack_curves, (curves + per - 1) // per, 64 * curves)


def pd_pack_stats(counts_address: Int, stats_address: Int, s: Int):
    """pbpk's four statistics arrays (nfev, njev, nlu, nsteps; their data addresses at `counts_address`, 4 Ints)
    from each subject's statistics words, across the host's cores."""
    var cap = MutPointer[Int, MutAnyOrigin](unsafe_from_address=counts_address)
    var stp = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=stats_address)
    var per = PD_SUBJECTS_PER_TASK

    def pack_stats(task: Int) {imm cap, imm stp, imm s, imm per}:
        for i in range(task * per, min(s, (task + 1) * per)):  # the task's subjects
            for w in range(4):  # small-loop(statistics: nfev, njev, nlu, nsteps)
                MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=cap[unsafe_offset=w])[unsafe_offset=i] = stp[unsafe_offset=i * PK_STAT_WORDS + 2 + w]

    host_parallelize(pack_stats, (s + per - 1) // per, 32 * s)
