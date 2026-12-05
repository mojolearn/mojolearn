# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE NEW-API LANE OF SCVI'S DIGEST (lane verify-new-api, 2026-12-02; RECORD OWED: the release's one verification
# records it).
#
# Andrew, 2026-12-02: every exposed API endpoint new since 0.8.66 is verified on its CPU, GPU and digest paths, each
# with a fault-injection arm that verify catches. SCVI (lane scvi-2, 2026-11-29) had no digest_; lane verify-new-api
# gave it the shared CheckMixin properties (bindings/mojolearn/_scvi.py; the row in _digest_rows_neural.py). This lane
# reads them: a light fit, digest_ read twice and again after a read-only answer (it must not move), the state round
# trip (a model restored by set_state(get_state()) answers the same, so it must have the same digest_), and
# training_digest_.
#
# Verify through `device=`: no `device=` is passed, so the same lane runs the host column and the device column, as
# neural-scvi does (it loads the x_sequence bindings only: bindings/lane_tests/new_api_neural.json). Fixtures are
# LIGHT: `_scvi_counts` (tools/identity_lanes/scvi.py, called at run time: 48 cells of 12 genes, two batches),
# n_hidden 8, a 3-unit latent space, two epochs.
#
# tools/identity_break.py executes this file in the harness's namespace (`_load_lane_fragments`): every lane name is
# literal, nothing existing is rebound, every helper is prefixed `_new_api_neural_`.

_NEW_API_NEURAL_BATCH_NA = ("n/a:verification-endpoint (the lane reads a fitted model's digest; a row subset is "
                            "another fit, so there is no row-wise batch proposition)")


def _new_api_neural_words(text):
    """A hex digest string as its ASCII bytes (one part)."""
    return np.frombuffer(text.encode("ascii"), dtype=np.uint8)


@lane("scvi-digest")
def _(ml, X_, yc, yr, Xh=None):
    """SCVI.digest_ and SCVI.training_digest_ (lane verify-new-api, 2026-12-02; RECORD OWED): SCVI (n_hidden 8,
    n_latent 3, two epochs, batch size 16) fitted on `_scvi_counts`; digest_ read twice and after
    get_latent_representation (it must not move); SCVI().set_state(get_state()) must have the same digest_ (its
    answers are the same); the part is digest_ and training_digest_. Both sides. Arms: vna-scvi-digest-kl-gpu (gpu)
    and vna-scvi-digest-kl-cpu (cpu): the KL term of the one side moves the fitted params_ and so digest_."""
    X, batch = _scvi_counts()
    m = ml.SCVI(n_hidden=8, n_latent=3, max_epochs=2, batch_size=16, random_state=4).fit(X, batch)
    first = m.digest_
    if m.digest_ != first:
        raise AssertionError("SCVI.digest_ read twice gives two values")
    m.get_latent_representation(X, batch)
    if m.digest_ != first:
        raise AssertionError("SCVI.digest_ moves across get_latent_representation (a read-only call)")
    restored = ml.SCVI().set_state(m.get_state())
    if restored.digest_ != first:
        raise AssertionError("SCVI.digest_ of the set_state(get_state()) copy differs from the model's")
    return _fit(dict(digest=_h(_new_api_neural_words(first), _new_api_neural_words(m.training_digest_))))


_batch_decl(_NEW_API_NEURAL_BATCH_NA, "scvi-digest")
