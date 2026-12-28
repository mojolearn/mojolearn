# SPDX-License-Identifier: Apache-2.0
# fast-only: imported only inside a fast branch; no identical build reads this file
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Adafactor's step over arrays in a `fast` library on NVIDIA and AMD (lane w703c; the per-call branch was in
sequence/opt_public_device.mojo `seq_adafactor_step_device`, which every other build takes: AF_RESIDENT,
sequence/opt_resident.mojo). sequence/opt_entry_device.mojo imports it inside its fast branch.

HOST ARRAYS keep the per-call step (`adafactor_step_host`): its state is the member's host words, moved with each call.
THE CALLER'S DEVICE TENSORS (`a.dev`) step where they lie, one `adafactor_core` a tensor on its own resident handle
(row and column factors, or a vector's variance, on the device), nothing through the host: the steps of
`adafactor_resident_step_dev`. ONE STATE IN TWO HOMES, by the words every optimizer of this table keeps
(sequence/opt_public.mojo): W_FRESH 0 after a device step (the handles are the newest; a state read brings them down),
W_OWNED 1 after a host step or a load (the host words are the newest; the next device step puts them up). An optimizer
never given a device tensor opens no handle and pays one compare a step."""
from sequence.exec_device import DeviceExec
from sequence.opt_public import (
    IP64, SeqStep, W_FLAGS, W_FRESH, W_HANDLE, W_OWNED, W_PRISTINE, W_T, adafactor_step_host, set_word, word, words_ptr,
)
from sequence.opt_public_device import _free, _grad_tensors, _handles_ptr, _opened
from sequence.opt_resident import adafactor_resident_open, adafactor_resident_step_dev, opt_resident_move


def _moments_move(hp: IP64, a: SeqStep, up: Bool) raises:
    """Every tensor's factors between the member's host words (`a.rest_a`: s1 of each tensor, then s2) and its handle."""
    for j in range(a.J):  # driver-loop: over parameter tensors (one or two copies each)
        _ = opt_resident_move(Int(hp[unsafe_offset=j]), 0, a.rest_a[j], up)
        if a.rest_i[a.J + j] > 0:
            _ = opt_resident_move(Int(hp[unsafe_offset=j]), 1, a.rest_a[a.J + j], up)


def _device_step(w: IP64, hp: IP64, a: SeqStep, fp: List[Float64]) raises:
    """One step of the caller's device tensors, tensor by tensor. The handles are opened at the first, and the host words
    put into them when they are the newest."""
    var t = word(w, W_T) + 1
    var maximize = word(w, W_FLAGS) != 0
    if word(w, W_HANDLE) < 0:
        var zeroed = True
        for j in range(a.J):  # driver-loop: over parameter tensors (one handle each, once per optimizer)
            var made = adafactor_resident_open([a.rest_i[j], a.rest_i[a.J + j]])
            hp[unsafe_offset=j] = Int64(made[0])
            zeroed = zeroed and len(made) > 2 and made[2] == 1
        _opened(w, zeroed, True)
    if word(w, W_OWNED) != 0:
        _moments_move(hp, a, True)
        set_word(w, W_OWNED, 0)
    set_word(w, W_FRESH, 0)
    for j in range(a.J):  # driver-loop: over parameter tensors (Adafactor's norms are each tensor's own)
        var one: List[Int] = [j]
        var grads = _grad_tensors(a, one)  # (a gradient in host memory is uploaded into a tensor of this step)
        var pair: List[Int] = [a.ps[j], grads[0][0]]
        try:
            _ = adafactor_resident_step_dev(Int(hp[unsafe_offset=j]), pair, [a.rest_i[j], a.rest_i[a.J + j], t], fp, maximize)
        except problem:
            _free(grads[1])
            raise problem^
        _free(grads[1])
    set_word(w, W_T, t)


def seq_adafactor_step_fast(words: Int, handles: Int, addrs: List[Int], ip: List[Int], fp: List[Float64]) raises -> Int:
    """SO_ADAFACTOR_STEP (`seq_adafactor_step_device`'s words). Returns J."""
    var w = words_ptr(words)
    var a = SeqStep(addrs, ip)
    if len(a.rest_a) != 2 * a.J or len(a.rest_i) != 2 * a.J or len(fp) != 6:
        raise Error("Adafactor: a step requires two state addresses and (R, C) per tensor, and six scalars")
    if a.dev:
        _device_step(w, _handles_ptr(handles), a, fp)
        return a.J
    if word(w, W_HANDLE) >= 0:
        if word(w, W_FRESH) == 0:
            _moments_move(_handles_ptr(handles), a, False)  # device steps ran: their state first
            set_word(w, W_FRESH, 1)
        set_word(w, W_OWNED, 1)  # this step's state is in the host words
        set_word(w, W_PRISTINE, 0)
    var ex = DeviceExec()
    return adafactor_step_host(ex, w, a, fp)
