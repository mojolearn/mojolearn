# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
# THE NEW-API LANE OF THE SEQMC FAMILY (lane verify-new-api, 2026-12-02; RECORD OWED: the release's one verification
# records it).
#
# Andrew, 2026-12-02: every exposed API endpoint new since 0.8.66 is verified on its CPU, GPU and digest paths, each
# with a fault-injection arm that verify catches. mojolearn.seqmc.UserStateSpace (lane nf-leftovers, 2026-12-02) is a
# particle filter on the user's transition and observation programs: bindings/seqmc_pf_door.mojo lowers the two
# programs once (usermodel_plan) and seqmc/pf.mojo `user_move_body` / `model_logp` evaluate them per particle with
# usermodel/eval.mojo, the one body, on both columns. No lane ran it before this one.
#
# The programs are passed as their RECORD TUPLES (int_words, float_words, parameters), written out word by word below
# in autograd/program.mojo `program_words` form (usermodel/lower.mojo's language), so the lane loads only the seqmc
# bindings (`_mojolearn_x_seqmc_host`, and `_mojolearn_x_seqmc` on a GPU; bindings/lane_tests/new_api_seqmc.json) and
# never the autograd session. Both sides are recorded: the GPU column must equal the CPU column word for word.
#
# Fixtures are light: hashed-stream observations (float32 words, IEEE on every box), 2 state and 2 observation
# dimensions, 128 particles over 20 steps, two filters at once in the batch part.
#
# tools/identity_break.py executes this file in the harness's namespace (`_load_lane_fragments`): every lane name is
# literal, nothing existing is rebound, every helper is prefixed `_new_api_seqmc_`. The lane body calls
# `_seqmc_pf_parts` (tools/identity_lanes/seqmc.py) when it runs, after every fragment is loaded.
#
# The lane is one independent unit (its own fixture and models, nothing mutable shared); its parts are a few bounded
# filters run in order, the cell being the unit the recorder spreads over the cores.

#: x' = tanh(x) * a + z * s over x, z (2,), with a, s (2,) its parameters.
#: Record: [version 1, 2 inputs: (1, [2]) x, (1, [2]) z; 2 parameters: (1, [2]) a, (1, [2]) s; 4 nodes; 1 output].
#: A ref r >= 0 is input r (r < 2) or node r - 2; r < 0 is parameter -r - 1.
_NEW_API_SEQMC_TRANSITION_INTS = [1, 2, 1, 2, 1, 2, 2, 1, 2, 1, 2, 4,
                                  8, 1, 0, 0, 0,          # node 0 (ref 2): tanh(x)
                                  4, 2, 2, -1, 0, 0,      # node 1 (ref 3): tanh(x) * a
                                  4, 2, 1, -2, 0, 0,      # node 2 (ref 4): z * s
                                  2, 2, 3, 4, 0, 0,       # node 3 (ref 5): the next state
                                  1, 5, 1, 2]             # one output, ref 5, shape (2,)
_NEW_API_SEQMC_TRANSITION_FLOATS = []
_NEW_API_SEQMC_TRANSITION_PARAMS = [0.9, 0.5, 0.3, 0.2]   # a, then s

#: log p(y | x) = -2 sum((y - x * c)^2) over x, y (2,), with c (2,) its parameter (a Gaussian of variance 1/4 per
#: coordinate, its constant left out). Record: [version 1, 2 inputs: (1, [2]) x, (1, [2]) y; 1 parameter: (1, [2])
#: c; 5 nodes; 1 output of shape (1, 1)]; floats: the scale node's factor.
_NEW_API_SEQMC_OBSERVATION_INTS = [1, 2, 1, 2, 1, 2, 1, 1, 2, 5,
                                   4, 2, 0, -1, 0, 0,     # node 0 (ref 2): x * c
                                   3, 2, 1, 2, 0, 0,      # node 1 (ref 3): y - x * c
                                   4, 2, 3, 3, 0, 0,      # node 2 (ref 4): its square
                                   15, 1, 4, 1, -1, 0,    # node 3 (ref 5): the sum of every element
                                   12, 1, 5, 0, 1,        # node 4 (ref 6): times -2
                                   1, 6, 2, 1, 1]         # one output, ref 6, shape (1, 1)
_NEW_API_SEQMC_OBSERVATION_FLOATS = [-2.0]
_NEW_API_SEQMC_OBSERVATION_PARAMS = [1.0, 0.5]           # c

_NEW_API_SEQMC_BATCH_NA = ("n/a:function (a particle filter over the whole series it is given; a row subset is "
                           "another filter, so there is no row-wise batch proposition)")


def _new_api_seqmc_record(ints, floats, params):
    """A program record tuple (int_words int64, float_words float32, parameters float32)."""
    return (np.array(ints, dtype=np.int64), np.array(floats, dtype=np.float32),
            np.ascontiguousarray(np.asarray(params, dtype=np.float32).ravel()))


def _new_api_seqmc_user_model(ml, **kw):
    """A fresh mojolearn.seqmc.UserStateSpace on the two records above (the records are rebuilt per model)."""
    return ml.seqmc.UserStateSpace(
        _new_api_seqmc_record(_NEW_API_SEQMC_TRANSITION_INTS, _NEW_API_SEQMC_TRANSITION_FLOATS,
                              _NEW_API_SEQMC_TRANSITION_PARAMS),
        _new_api_seqmc_record(_NEW_API_SEQMC_OBSERVATION_INTS, _NEW_API_SEQMC_OBSERVATION_FLOATS,
                              _NEW_API_SEQMC_OBSERVATION_PARAMS), **kw)


@lane("fn-seqmc-user")
def _(ml, X, yc, yr, Xh=None):
    """mojolearn.seqmc.UserStateSpace (lane verify-new-api, 2026-12-02; RECORD OWED): the user transition
    x' = tanh(x) a + z s and the user observation log-density -2 |y - x c|^2 (2 states, 2 observations) as program
    record tuples. Parts: boot (bootstrap, 128 particles over 20 steps, systematic, the default mu0 and cov0), aux
    (the auxiliary filter: the look-ahead point is the transition at z = 0; stratified at every step, a given mu0 and
    cov0), batch (two filters of 15 steps at once), params (the model through set_params(**get_params()), the filter
    unchanged). Each part digests the log-likelihood path, the ESS and resampling flags, the filtering moments, the
    final particles and log-weights and the filter's digest_ (read twice: `_seqmc_pf_parts`). Both sides. Arms:
    vna-seqmc-user-move and vna-seqmc-user-logp (cpu+gpu: seqmc/pf.mojo's user bodies, one body, both columns),
    vna-seqmc-user-gpu (gpu: the device trees) and vna-seqmc-user-cpu (cpu: the host trees)."""
    y = np.ascontiguousarray(_hw((20, 2), "fn-seqmc-user:y", -1.5, 1.5))
    yb = np.ascontiguousarray(_hw((2, 15, 2), "fn-seqmc-user:b", -1.5, 1.5))
    mu0 = np.array([0.25, -0.25])
    cov0 = np.array([[0.5, 0.1], [0.1, 0.4]])
    pf = ml.ParticleFilter
    # the helper is called by its own name (lane tfix3-c): tools/verify_surface_index.py follows a helper only
    # through a call of its name, so the alias `user = _new_api_seqmc_user_model` left seqmc.UserStateSpace
    # "laneless" (tools/lane_accounting.py check 6); the same calls

    def params():
        m = _new_api_seqmc_user_model(ml)
        return m.set_params(**m.get_params())

    return _functions_resident(ml, "ParticleFilter", lambda p: dict(
        boot=_seqmc_pf_parts(pf(_new_api_seqmc_user_model(ml), N=128, random_state=21).filter(y)),
        aux=_seqmc_pf_parts(pf(_new_api_seqmc_user_model(ml, mu0=mu0, cov0=cov0), N=128, resampling="stratified",
                               ESSrmin=1.0, auxiliary=True, random_state=22).filter(y)),
        batch=_seqmc_pf_parts(pf(_new_api_seqmc_user_model(ml), N=64, random_state=23).filter(yb)),
        params=_seqmc_pf_parts(pf(params(), N=128, random_state=21).filter(y))), form="scalar")


_batch_decl(_NEW_API_SEQMC_BATCH_NA, "fn-seqmc-user")
