# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# LANE fft-2's IDENTITY LANE (2026-11-29): the spectral family of ops.Session (autograd/spectral_api.mojo,
# autograd/spectral_afno.mojo): fft, ifft, rfft, irfft over one and two axes, and FourCastNet's AFNO2D block,
# forward and backward, and a three-step Program.fit through the block.
#
# Verify through `device=` (docs/plans/VERIFY_THROUGH_DEVICE.md): the lane opens its sessions with no `device=`, so
# the same lane runs the host column and the device column and their digests are compared with the reference.
#
# One lane, one part per operation. The fixture is the smallest that reaches each path: an odd length (the full
# pass, Bluestein at 7), an even one (the half-size real pass), a crop, the ortho norm, two axes, and an AFNO2D of
# (1, 4, 6, 4) with two blocks, every mode kept and half of them. Well under a second.
#
# Loaded by tools/identity_break.py `_load_lane_fragments` in the harness namespace: np, _h, _fit, _hw, _batch_decl
# and `lane` are the harness's; helpers here are prefixed `_spx_`. Reference OWED (recorded once, at the release's
# one verification). Sabotage arm (tools/identity_lanes/coverage_sabotage.tsv, the fft-2 group:
# autograd/spectral_api.mojo SPX_SABOTAGE, both sides) moves the fft and afno parts.


def _spx_afno_params():
    return (_hw((2, 2, 2, 2), "spx:w1", -0.3, 0.3), _hw((2, 2, 2), "spx:b1", -0.1, 0.1),
            _hw((2, 2, 2, 2), "spx:w2", -0.3, 0.3), _hw((2, 2, 2), "spx:b2", -0.1, 0.1))


@lane("ops-spectral")
def _(ml, X, yc, yr, Xh=None):
    """ops.Session fft (lengths 7 and 12, a crop to 10, ortho), ifft, rfft and irfft (12 and 11), rfft2 / irfft2
    of a (2, 4, 6) block, fftn and ifftn (ortho) over two axes, and afno2d on (1, 4, 6, 4) with every mode kept and with half: each
    forward, the gradients of every input through a weighted sum, and a three-step Program.fit of the AFNO2D
    weights."""
    parts = {}
    z7 = _hw((3, 7, 2), "spx:z7", -1.0, 1.0)
    z12 = _hw((2, 12, 2), "spx:z12", -1.0, 1.0)
    r12 = _hw((2, 12), "spx:r12", -1.0, 1.0)
    r11 = _hw((2, 11), "spx:r11", -1.0, 1.0)
    img = _hw((2, 4, 6), "spx:img", -1.0, 1.0)
    with ml.ops.Session(record=True, numeric_mode="identical") as s:
        a7 = s.tensor(z7, requires_grad=True)
        a12 = s.tensor(z12, requires_grad=True)
        b12 = s.tensor(r12, requires_grad=True)
        b11 = s.tensor(r11, requires_grad=True)
        im = s.tensor(img, requires_grad=True)
        outs = {
            "fft7": s.fft(a7),
            "fft12_crop": s.fft(a12, n=10, norm="ortho"),
            "ifft12": s.ifft(a12),
            "rfft12": s.rfft(b12),
            "rfft11": s.rfft(b11, norm="forward"),
            "irfft12": s.irfft(s.rfft(b12)),
            "irfft11": s.irfft(s.rfft(b11), n=11),
            "rfft2": s.rfft2(im),
            "irfft2": s.irfft2(s.rfft2(im), s=(4, 6)),
            "fftn": s.fftn(a12, dim=(0, 1)),
            # lane audit-verify (2026-11-29): ifftn (and so ifft2, the same session operation), which no part reached
            "ifftn": s.ifftn(a12, dim=(0, 1), norm="ortho"),
        }
        for name, o in outs.items():  # driver-loop: over the ops' outputs
            parts[name] = _h(np.asarray(s.numpy(o)))
        # lane verify-endpoints-1: the four public names no part called (fft2 and ifft2 enter the session's fftn /
        # ifftn operation at their own default axes, rfftn / irfftn over every axis): forward only, kept out of the
        # loss so the `grad` part is the one it was
        rf = s.rfftn(im)
        extra = {"fft2": s.fft2(a7), "ifft2": s.ifft2(a12, s=(2, 10)), "rfftn": rf,
                 "irfftn": s.irfftn(rf, s=(2, 4, 6))}
        for name, o in extra.items():  # driver-loop: over the ops' outputs
            parts[name] = _h(np.asarray(s.numpy(o)))
        loss = None
        for name, o in outs.items():  # driver-loop: over the ops' outputs
            w = s.tensor(_hw(tuple(s.shape(o)), "spx:w:" + name, -1.0, 1.0))
            t = s.sum(s.mul(o, w))
            loss = t if loss is None else s.add(loss, t)
        s.backward(loss)
        parts["grad"] = _h(*[np.asarray(s.grad(t)) for t in (a7, a12, b12, b11, im)])  # glue: one array per input
    x0 = _hw((1, 4, 6, 4), "spx:afno:x", -1.0, 1.0)
    for fraction in (1.0, 0.5):  # driver-loop: every mode kept, then half
        with ml.ops.Session(record=True, numeric_mode="identical") as s:
            x = s.tensor(x0, requires_grad=True)
            ps = [s.tensor(p, requires_grad=True) for p in _spx_afno_params()]  # glue: four parameter tensors
            y = s.afno2d(x, *ps, num_blocks=2, sparsity_threshold=0.01, hard_thresholding_fraction=fraction)
            parts["afno_%s" % fraction] = _h(np.asarray(s.numpy(y)))
            w = s.tensor(_hw((1, 4, 6, 4), "spx:afno:w", -1.0, 1.0))
            s.backward(s.sum(s.mul(y, w)))
            parts["afno_grad_%s" % fraction] = _h(*[np.asarray(s.grad(t)) for t in [x] + ps])  # glue: per input
    batch = _hw((4, 4, 6, 4), "spx:afno:batch", -1.0, 1.0)
    with ml.ops.Session(numeric_mode="identical") as s:
        xin = s.tensor(np.zeros((2, 4, 6, 4), np.float32))
        ps = [s.tensor(p) for p in _spx_afno_params()]  # glue: four parameter tensors
        y = s.afno2d(xin, *ps, num_blocks=2)
        loss = s.sum(s.mul(y, y))
        prog = s.capture(inputs=[xin], outputs=[loss])
        opt = s.optimizer("adam", lr=0.01)
        fitted = prog.fit(batch, optimizer=opt, parameters=ps, loss="output", epochs=3, batch_size=2,
                          shuffle=False)
        parts["fit"] = _h(np.asarray(fitted.loss_curve_, np.float32), *[np.asarray(s.numpy(p)) for p in ps])
    return _fit(parts)


_batch_decl("n/a:training-step (the fixture hashes a backward pass or a seeded optimizer update)",
            "ops-spectral")


# LANE fft-3 (2026-11-29): FourCastNet's AFNO2D as a Sequential layer (autograd/nn_afno.mojo code 82) and as the
# AFNO2D layer object, one seeded training step through the tape (tools/identity_lanes/sequence.py `_composed`: 16
# seeded rows, mse, sgd, one full unshuffled batch); loss, parameters and predictions digested. The spectral
# family's lane like ops-spectral (the same sabotage arm, SPX_SABOTAGE, moves it: the block's transforms are the
# tape's). Two training steps' forward and backward read the transforms' tables kept in the executor.
@lane("sequence-composed-afno2d")
def _(ml, X, yc, yr, Xh=None):
    """Over (4, 6, 4) samples (height, width, hidden_size): afno2d(4, num_blocks=2, hidden_size_factor=2), then the
    AFNO2D(4, num_blocks=2, hard_thresholding_fraction=0.5) layer object, flatten, linear(1)."""
    return _composed(ml, (4, 6, 4), lambda m: m.afno2d(4, num_blocks=2, hidden_size_factor=2)
                     .add(ml.AFNO2D(4, num_blocks=2, hard_thresholding_fraction=0.5)).flatten().linear(1), 97)


_batch_decl("n/a:training-step (one seeded training step of a composed model through the tape; its forward "
            "outputs are train parts, digested whole)", "sequence-composed-afno2d")
