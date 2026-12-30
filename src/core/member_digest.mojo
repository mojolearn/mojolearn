# SPDX-License-Identifier: Apache-2.0
"""THE CORE'S FITTED DIGESTS (lane M-DIGEST, 2026-12-06): `member_digest_hex` (`digest_`) and
`member_training_digest_hex` (`training_digest_`) of a member state made by name, defined ONCE here from the
estimator's schema, served through the C library (`mojolearn_member_digest`, `mojolearn_member_training_digest`)
and the Mojo API (`Member.digest`, `Member.training_digest`), and through them every generated adapter.

Andrew, 2026-12-06: the digest is the core's. It is defined from the schema's fitted attributes and need not equal
the value the existing Python package's `digest_` gives today (bindings/fitted_digest_door.mojo); the Python
`digest_` switches to this one in the Python pass. Bits of a digest may change between versions; within one
version the same fit gives the same digest on the CPU column and on every GPU (nothing of the device, the vendor,
the route or the binary is hashed).

THE RULE (one for every estimator; no per-class tables). Hashed with core/fitted_digest.mojo `fitted_digest_hex`
(the format `mojolearn.digest.v1`):

  digest_            under the class name (the schema estimator's name), these members in this order:
                     1. every fitted attribute of the schema (`SchemaEstimator.attributes`) the state HAS, in name
                        order (byte order), less the training records (`_training_names`) and the run records
                        (`_run_names`); each by the reader every adapter reads it with (core/member_schema_run.mojo
                        `schema_attribute_read`: the same dtype, shape and bytes a C caller gets), a LIST attribute
                        item by item as `name[i]` (`schema_attribute_items` / `_item`); a STATE attribute (a nested
                        state) by the words it is made from, its spec block and its fitted blocks, copied
                        (`_state_members`, rt4r2-walk 2026-12-08);
                     2. the state's settings, as the schema packs its named values (so two models whose answers
                        are decided by a setting no fitted array carries, Normalizer(norm='l1') and norm='l2', never
                        share a digest): `~settings.words` (the NEW words the schema packs, less the mode word; never
                        the words the route wrote after it: `_settings`), `~settings.fit_options`,
                        `~settings.call_options` (C21 / C22 option words), `~settings.aux` and `~settings.aux_parts`
                        (the lent array parameters and their shapes, spec 2.5), each present when not empty. Settings
                        that pack nothing (verbose, n_jobs, copy, device, a META's nested estimators) are not hashed.
                        A fit-only setting that packs a word (max_iter, tol) is hashed: two fits that differ only in
                        max_iter have two digests even when both stopped at the same iteration (the setting is part
                        of the model, as get_params is). rt4r2-rest (2026-12-08): also `~settings.grid` (a grid given
                        through mojolearn_estimator_grid) and `~settings.values` (the named "ignored" values of the
                        classes that read them by name: `_values_hashed`). Lane w876: the layers a Sequential was
                        declared with are its fitted `layers_`, not settings, so one model has one digest however it
                        was written (core/settings_path_words.mojo `settings_fitted_words`);
                     3. the states it answers from by handle (`_held_states`: an explainer's model copy, a conformal
                        class's copy, the PARALLEL holders' held estimator) as `~held.<param>[j]`; a META's nested
                        members (`_meta_nested`, the batched Bagging forest's arrays) and its outputs' labels; an
                        IterativeImputer's supplied steps (`~step[s]`); a conformal class's held models (`~held[i]`).
                     An attribute a QUERY sets (`_query_names`: a forecaster's cache of its last predict, MoEBlock's
                     last forward / backward) is hashed by neither digest: the same fit has one digest before and
                     after a query.
  training_digest_  under the class name followed by "#training" (a class name has no "#", so the two digests of one
                     model never coincide): the fitted attributes of the schema whose names are training records
                     (`_training_names`) the state has, in name order. A state with none hashes no member.

A state HAS an attribute when the schema serves it (not SCHEMA_ATTR_PENDING: an attribute served later joins the
digest, bits change) and its read does not answer AttributeError (the attribute does not exist for this fit:
a `when_word` value, classes_ of a fit on class codes, a fitted-shape entry an import forgot). Any other refusal of a
read (a failed fit, a stored dtype the schema does not say) refuses the digest in that read's words: never a digest
that silently skips a field it should hold.

THE NAMES (the meaning of `bindings/mojolearn/_digest_fields.py` TRAINING and NOT_STATE, which the existing Python
`digest_` uses; written here once for the core, plus the member schemas' own training records that list lacks:
elbo_, sweeps_, test_loss_curve_, validation_loss_, reconstruction_error_, the GRAPH family's level and iteration
counters n_levels_ (Louvain) and n_iterations_ (Leiden, PhenoGraph; audit-p3-n-graph: no other schema has either name),
and the run records numeric_mode_ / numerical_profile_ and GaussianProcessRegressor's clamped_ / n_clamped_ (the last
predict_std call's clamp flags)): a TRAINING name records how the model was trained (counters, losses, histories, convergence,
optimizer state); a RUN name records how a call ran (whether the input was copied, the fit loop's time, the route's
round count). Neither decides an answer, so `digest_` hashes neither; `training_digest_` hashes the first.

REFUSED IN WORDS, never another digest: a state of a FAST library (fast promises no identical bits); a state not
made by name (no schema estimator, `MEMBER_DIGEST_REFUSED`); an unfitted state, by its export, in the member's words.
A fit on TEXT labels has a digest now (classes_ is hashed as its UTF-8 values, dtype word "utf-8").

Replaces the per-estimator digest members (spec C45, lane CAPI-STATE: the schema's "digest" tables that copied
Python's save-schema members for 12 of the served estimators and refused the other 133). Python's digest_, its doors
and everything `python -m mojolearn verify` records are unchanged: nothing under bindings/ imports this file.

Cost: once per digest read; never on a fit or a call. One export per attribute (the views are the state's own
words, hashed in place: no copy of a fitted array; an export view is valid until the state's next fit, import or
free, core/member_abi.mojo, so views of several exports are held together; the members that rebuild a block per
export, kernel SVM coef_, the saved scalars of TSNE / NMF by index, the MLP / CNN fit_loop_, rebuild a block no
other hashed attribute reads), one small copy of a converted attribute (as / negate / labels), the schema's packing
of the named values run once (a construction's packing, a few hundred bytes). The member walk is serial by nature (tens of attributes); the
hash is split over the host's cores inside `fitted_digest_hex`.
"""
from std.memory import bitcast, unsafe_memcpy
from core.member_abi import (
    MemberCall, MemberPlan, member_block_view, member_call, MEMBER_OP_EXPORT, MEMBER_BLOCK_BY_INDEX,
)
# lane CORE-VERIFY: the digest of a RESULT (a function call's outputs): THE ONE dtype table's other codes and the store's
# field type (core/result_store.mojo imports no digest module: no cycle)
from core.member_abi import (
    MEMBER_DTYPE_MASK,
    MEMBER_ESTIMATOR, MEMBER_NONE,
)
from core.result_store import (
    ResultArray, result_item_bytes, RESULT_DTYPE_TEXT, RESULT_NOTICES, RESULT_NOTICE_CATEGORIES,
)
from core.fitted_digest import fitted_digest_hex
from core.result_array import RESULT_RAN_ON_CPU  # where a call ran: never hashed (`result_digest_hex`)
from core.member_families import MEMBER_FAMILY_LM_BYTE, MEMBER_FAMILY_NN_BLOCK  # lane wire-core (lane LM2 W4); fix-neural-2
# rt4r2-walk: a META's nested members (`_meta_nested`, modelled on core/meta_admit_result.mojo `meta_nested_result`)
from core.member_families import MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_CONFORMAL
from core.member_families import MEMBER_FAMILY_GBDT  # lane w1072: a boosting's init=<an estimator>
from core.member_handle_words import member_handle_word
from core.nested_start import nested_start_of
from core.member_abi import MEMBER_OP_FREE, MEMBER_BLOCK_FAMILY
from core.member_state_table import member_state_find
# audit verify-parts (2026-12-09; lane untangle-front OWED 2): the META words from core/meta_words.mojo, the view through
# the existing seam (core/seam_meta.mojo; once per digest of a META state, never per member): no family import
from core.meta_words import (
    META_VOTE_CLASSIFIER, META_VOTE_REGRESSOR, META_STACK_CLASSIFIER, META_STACK_REGRESSOR, META_ITERIMP,
    META_PIPE_CLASSIFIER, META_PIPE_REGRESSOR, META_UNION, META_COLUMNS, META_TTR,
)
from core.seam_meta import seam_meta_state_view
from core.member_host_door import member_host_new_named
from core.member_schema_types import (
    SchemaValue, SCHEMA_ESTIMATOR, SCHEMA_PACK_WORD_BITS, SCHEMA_VALUE_ESTIMATOR_LIST,
)
# rt4r2-rest (2026-12-08): held states, the supplied imputation steps, the batched Bagging forest, the grid and the
# named "ignored" values (`_held_states`, `_iterimp_steps`, `_meta_nested`, `_settings`)
from core.member_abi import MEMBER_BLOCK_SCALARS
from core.member_dtypes import member_dtype_npy  # lane w886: the one word table
from core.member_state_table import member_state_find_held
from core.member_schema_types import SCHEMA_IGNORED, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_CALLABLE
from core.member_lent import lent_len, lent_f64_ptr
# audit verify-parts (lane untangle-front OWED 3): through core/seam_verify.mojo, once per digest of an IterativeImputer
from core.seam_verify import seam_meta_iterimp_steps
from core.seam_language import seam_byte_lm_member_digest  # lane split-build round 2 (training/byte_lm_member.mojo)
# lane w5-verify / w6-core: the settings words that hold a file path (ParticleFilter, SCVI.load, Sequential checkpoint
# forms, ImportedTreeModel's model_file)
from core.settings_path_words import settings_fitted_words, settings_path_span, SETTINGS_IMPORT_CONTENT_BLOCK
from core.cluster_member_words import member_words_append_text, member_words_take_text
from core.native_archive_write import NativeArchiveMember, archive_owned, archive_uint
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaEstimator, SCHEMA_ATTR_PENDING, SCHEMA_ATTR_LIST, SCHEMA_ATTR_STATE, SCHEMA_ATTR_NONE,
)
from core.member_schema_cache import schema_estimator_ref
from core.state_copy_words import ATTRIBUTE_NOT_KEPT  # `_absent`
from core.member_schema import schema_words_staged_on
from core.member_schema_run import (
    schema_attribute_read, schema_attribute_items, schema_attribute_item, SchemaAttributeRead,
)

#: The words every C digest refusal of an estimator carries after its name (tools/ops/gen_member_schema.py reads
#: this one-line constant; capi/tests/capi_smoke.c DIGEST_REFUSED_WORDS).
comptime MEMBER_DIGEST_REFUSED: StaticString = " has no digest_ through the C library yet"

comptime _ANSWER = 0     # hashed by digest_
comptime _TRAINING = 1   # hashed by training_digest_
comptime _RUN = 2        # hashed by neither
# rt4r2-walk: an attribute view of at most this many bytes is copied into its member (`_member`)
comptime _SMALL_COPY_BYTES = 4096


def _training_names() -> String:
    """Training records: `training_digest_` hashes them, `digest_` never does. Each name between two "|". Built once
    per digest read (`_name_order`)."""
    return (String("|n_iter_|t_|n_steps_|n_batch_iter_|epochs_run_|best_epoch_|best_iteration_|num_batches_tracked_")
        + "|iterations_|n_evaluations_|score_|log_likelihood_|log_likelihood_null_|AIC_|BIC_|AIC_partial_"
        + "|concordance_index_|loss_|loss_curve_|losses_|validation_loss_curve_|validation_scores_|best_loss_"
        + "|best_validation_score_|training_loss_|error_|reconstruction_err_|objective_|dual_gap_|kl_divergence_"
        + "|stress_|lower_bound_|converged_|stopped_early_|retcode_|info_|sse_|criterion_"
        + "|log_marginal_likelihood_value_|validation_curve_|n_epochs_|history_|optimizer_m_|optimizer_v_"
        + "|optimizer_runs_|optimizer_w_|cv_results_|best_score_|scores_|coefs_paths_|mse_path_"
        + "|elbo_|sweeps_|test_loss_curve_|validation_loss_|reconstruction_error_|n_levels_|n_iterations_|calls_|")
        # fix-neural-2 (smoke 193a89cbe1, capi/tests/smoke_p3nncnn.h:815 "Dropout2d: digest_ hashed the mask or calls_"):
        # Dropout2d's training-forward counter calls_ is a training record again, as Python's training_digest_ listed it
        # (bindings/mojolearn/_digest_rows_neural.py) and the C contract checks: two training forwards move calls_ and the
        # mask, never digest_ (rt4r2-walk 8bc2841d73 had made digest_ hash it because the next mask is drawn at it)


def _run_names() -> String:
    """Run records: how a call ran, not what the model answers; neither digest hashes them. Built once per digest
    read (`_name_order`)."""
    return (String("|input_copied_|fortran_copied_|last_shards_|used_query_tile_|n_candidate_distances_")
        + "|grad_weight_|grad_bias_|grad_weight_r_|scorer_|fit_loop_|h_last_|k_last_|v_last_|theta_last_"
        + "|n_boruvka_rounds_|numeric_mode_|numerical_profile_"
        # lane SFIX-CORE: GaussianProcessRegressor's clamp record of its LAST predict(return_std=True) call
        # (core/schema/gp.json clamped_ / n_clamped_: set by a call, absent before one): a fit, then a predict_std,
        # then a digest gave another digest than the same fit digested at once (smoke_fam2b.h:95)
        + "|clamped_|n_clamped_|"
        # lane nn-cnn2: the CNN pools' winners and Dropout2d's mask of the LAST call (core/schema/nn_cnn_layers.json;
        # Python's digest_ skips them: bindings/mojolearn/_cnn_layers.py :20-23)
        + "|indices_|mask_|"
        # rt4r2-walk (2026-12-08): records of WHERE or HOW a state runs, never of what it answers, which differ by
        # column or host or after a call: the ANN indexes' n_candidates_ (set by the last search), a state's device
        # ('cpu' / 'gpu': CausalLM, Tokenizer) and devices, an optimizer's resident_ (host vs device), the
        # Coordinator's bound_port, the parallel trainer's has_device_fold (its read opens a session), and the file
        # paths a state was read from (Checkpoint root, SafetensorsFile path, Tokenizer source, BpeTokenizer
        # vocabulary_source: the same model read from two places is the same model)
        + "|n_candidates_|device|devices|resident_|bound_port|has_device_fold|root|path|source|vocabulary_source|"
        # rt4r2-rest (2026-12-08): the other file paths (TensorInfo file, TokenizedCorpus tokens_dir and
        # vocabulary_path); their content is hashed as `_content_sha256` / the tensor words
        + "|file|tokens_dir|vocabulary_path|"
        # 2026-12-17 (one name per feature): the summaries the deleted HostForest / HostGBDT carried, now attributes
        # of the forests and of GradientBoosting, are computed from members digest_ already hashes (the model arrays,
        # the model text): model_sha256 (their SHA-256), n_trees (their tree count), approx_dim_ (the text's width).
        # Hashing them again would add nothing and move every fitted forest's and GradientBoosting's digest_
        + "|model_sha256|n_trees|approx_dim_|"
        # audit post091a (2026-12-17): GradientBoosting's n_classes_ (moved from HostGBDT, SCALARS word 2) is the loss
        # and the model text's (approx_dim + 1 for MultiClass, approx_dim for MultiClassOneVsAll, two for a binary
        # loss), both already hashed: by class, since n_classes_ is a fitted answer of other classes (trees, GP, ...)
        + "|GradientBoosting.n_classes_|"
        # lane w520-s5a: the searches' refit_time_ (scikit-learn's: the seconds the refit took) is a clock reading, which
        # differs on every run; neither digest hashes it
        + "|refit_time_|"
        # audit w530-t17a (2026-12-22): the intermediate results made at their FIRST READ from members digest_ already
        # hashes (task T17): ARIMA's and the smoothing forecasters' in-sample fitted values and residuals (made by the
        # predict body from the fitted parameters and y_), GARCH's residuals (y_, params_, conditional_volatility_) and
        # the particle filter's genealogy B_ (from A_). Hashed, every fitted state's digest_ would force them to be
        # computed and every existing digest of those classes would move while adding nothing the digest does not
        # already judge; their values are judged by the member cases (member_cases_t17.json) and by the fit-only verify
        # tests' attribute reads. By class: resid_ / fittedvalues_ are fitted answers of other classes
        + "|ARIMA.fittedvalues_|ARIMA.resid_|GARCH.resid_|GARCH.std_resid_|ExponentialSmoothing.fittedvalues_"
        + "|ExponentialSmoothing.resid_|ETS.fittedvalues_|ETS.resid_|ParticleFilter.B_|"
        # lane w1116: ExponentialSmoothing's initial_state_ is made at its FIRST READ by one more fit of the kept endog
        # (tsa/forecast_x_member.mojo `_hw_initial_block`): hashed, every fitted state's digest_ would fit twice and
        # every existing digest of the class would move, while the components digest_ hashes are that fit's own
        + "|ExponentialSmoothing.initial_state_|"
        # lane w1116: GEE's score_jacobian, score_residual and dep_params_held are made at their FIRST READ by one more
        # pass over the model's rows (mixedmodels/mixedmodels_member.mojo `_gee_joint`), from members digest_ hashes
        # (params, dep_params, the data): hashed, every digest_ would run the pass and every GEE digest would move
        + "|GEE.score_jacobian|GEE.score_residual|GEE.dep_params_held|"
        # lane w1116: MixedLM's objective_gradient and MixedGLM's objective_gradient / objective_hessian, made at their
        # first read by more evaluations of the fit's objective (`_lmm_slope`, `_glmm_curvature`), likewise
        + "|MixedLM.objective_gradient|MixedGLM.objective_gradient|MixedGLM.objective_hessian|"
        # lane w1120b: the mixed models' design_, design_re_, group_codes_ and spec_codes_ are made at their FIRST READ
        # from the model's own data and settings (mixedmodels/mixedmodels_member.mojo `_fit_rows`), which digest_ hashes
        # already: hashed, every digest_ would copy the data once more and every digest of the three classes would move
        + "|GEE.design_|GEE.group_codes_|GEE.spec_codes_|MixedLM.design_|MixedLM.design_re_|MixedLM.group_codes_"
        + "|MixedLM.spec_codes_|MixedGLM.design_|MixedGLM.design_re_|MixedGLM.group_codes_|MixedGLM.spec_codes_|"
        # lane w1116c: NonlinearMixedEffects' ofv_hessian_inverse_ is made at its FIRST READ from what the covariance
        # step computed (nlme/nlme_member.mojo `_ofv_hinv_export`): hashed, every digest_ of a fit with a covariance
        # step would move, and a model loaded from its file (which does not hold it) would digest differently
        + "|NonlinearMixedEffects.ofv_hessian_inverse_|"
        # lane w1120c: NonlinearMixedEffects' fit_records_, spec_codes_, ofv_data_gradient_, ofv_mixed_derivative_ and
        # ofv_newton_decrement_ are made at their FIRST READ, the last three by more evaluations of the fit's objective
        # over the records it kept (nlme/nlme_member.mojo `_data_made`): hashed, every digest_ would run them, every
        # existing digest of the class would move, and a model loaded from its file (which holds no records) would
        # digest differently
        + "|NonlinearMixedEffects.fit_records_|NonlinearMixedEffects.spec_codes_"
        + "|NonlinearMixedEffects.ofv_data_gradient_|NonlinearMixedEffects.ofv_mixed_derivative_"
        + "|NonlinearMixedEffects.ofv_newton_decrement_|"
        # round r27c: execution_ (KDTree, BallTree, the neighbour estimators) says where and by which route the LAST
        # query ran; a query moved the tree's digest_, and a model file, which holds no query, answered another one
        # (identity.kd-tree-query, identity.kd-tree-walk-query, identity.ball-tree-seuclidean)
        + "|execution_|")


def _query_names() -> String:
    """rt4r2-rest (2026-12-08): QUERY-TIME records, "<class>.<attribute>" between two "|": an attribute that a predict /
    forward / backward SETS (a cache of the last query, or what the query answered), so the digest of the same fit
    changed after a query ran (the clamped_ defect class). Neither digest hashes them: the fitted state they derive
    from is hashed (the series y_ and the settings of the theta / ETS forecasters, whose fit runs at the first predict
    from those alone; Prophet's fitted params_; MoEBlock's weights). By class where the name is fitted elsewhere
    (STL.trend_, GBDT model_, GP / Cholesky info_), by name where no other schema has it. Built once per digest read
    (`_name_order`)."""
    return (String("|AutoTheta.info_|AutoTheta.model_|Theta.info_|Theta.model_|OptimizedTheta.info_")
        + "|OptimizedTheta.model_|DynamicTheta.info_|DynamicTheta.model_|DynamicOptimizedTheta.info_"
        + "|DynamicOptimizedTheta.model_|ETS.info_|ETS.model_|ProphetForecaster.trend_"
        # by name (one schema each): ETS's seasonal states of the last predict's fit, MoEBlock's last
        # forward (router logits, chosen experts, their weights) and last backward (three gradients)
        + "|seasonal_states_|router_logits_|selected_experts_|routing_weights_|router_grad_|gate_up_proj_grad_"
        + "|down_proj_grad_|")


def _refused(est: String, why: String) -> Error:
    return Error("AttributeError: " + est + String(MEMBER_DIGEST_REFUSED) + ": " + why)


def _class_of(name: String, est: String, training: String, run: String, query: String) -> Int:
    """_ANSWER, _TRAINING or _RUN for the attribute named `name` of class `est` (one search of each short name text;
    a query-time record, `_query_names`, is hashed by neither digest, as a run record; a run record named by class,
    "<class>.<name>", is one for that class only)."""
    var bounded = "|" + name + "|"
    var qualified = "|" + est + "." + name + "|"
    if run.find(bounded) >= 0 or query.find(bounded) >= 0 or query.find(qualified) >= 0 or run.find(qualified) >= 0:
        return _RUN
    if training.find(bounded) >= 0:
        return _TRAINING
    return _ANSWER


def _dtype_word(dtype: Int) raises -> String:
    """The format's dtype word of a member dtype (the archive writer's words: core/member_dtypes.mojo `member_dtype_npy`)."""
    var word = member_dtype_npy(dtype)
    if word.byte_length() == 0:
        raise Error("RuntimeError: mojolearn core: a fitted value of dtype " + String(dtype) + " has no digest word")
    return word^


def _layout(rank: Int, rows: Int, cols: Int, stride: Int, width: Int, name: String,
            est: String) raises -> List[List[Int]]:
    """[shape, byte strides] of a rows x cols read (row stride `stride` elements) as the attribute's rank says:
    0 a scalar (shape []), 1 a vector ([n]: one row, one column, or a dense block flattened), else [rows, cols]."""
    var shape = List[Int]()
    var strides = List[Int]()
    if rank == 0 and rows * cols == 1:
        pass
    elif rank == 1 or rank == 0:
        if rows <= 1:
            shape.append(cols if rows == 1 else 0)
            strides.append(width)
        elif cols == 1:
            shape.append(rows)
            strides.append(stride * width)
        elif stride == cols:
            shape.append(rows * cols)
            strides.append(width)
        else:
            raise Error("RuntimeError: mojolearn core: " + est + "." + name + " is a vector read as a strided "
                + String(rows) + " x " + String(cols) + " view")
    else:
        shape.append(rows)
        shape.append(cols)
        strides.append(stride * width)
        strides.append(width)
    var both = List[List[Int]]()
    both.append(shape^)
    both.append(strides^)
    return both^


def _member(name: String, rank: Int, attr: SchemaAttributeRead, est: String) raises -> NativeArchiveMember:
    """A digest member of an attribute read: a view of the state's words in place (no copy), or the words the read
    holds (a fitted-shape int64, a converted or label vector, a TEXT value) copied into the member."""
    if attr.held:
        var bytes = List[UInt8]()
        archive_uint(bytes, bitcast[DType.uint64](attr.value), 8)
        return NativeArchiveMember(name.copy(), String("<i8"), List[Int](), List[Int](), 0, 8, 8, bytes^)
    var width = attr.element_bytes()
    var n = attr.rows * attr.cols
    if attr.text:
        # NUL-ended UTF-8 values (classes_ of a TEXT fit, Theta's model_): their bytes, one vector
        var text = List[UInt8](length=n, fill=0)
        var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(attr.owned.unsafe_ptr()))
        for b in range(n):  # small-loop(the bytes of one text attribute, once per digest)
            text[b] = src[unsafe_offset=b]
        return archive_owned(name, String("utf-8"), List[Int](length=1, fill=n), 1, text^)
    if len(attr.owned) > 0 or attr.data == 0:
        # dense row-major words the read owns (`owned`)
        var bytes = List[UInt8](length=n * width, fill=0)
        if n > 0:
            var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(attr.owned.unsafe_ptr()))
            for b in range(n * width):  # small-loop(the bytes of one small converted attribute, once per digest)
                bytes[b] = src[unsafe_offset=b]
        var dense = _layout(rank, attr.rows, attr.cols, attr.cols, width, name, est)
        return NativeArchiveMember(name.copy(), _dtype_word(attr.dtype), dense[0].copy(), dense[1].copy(), 0,
                                   n * width, width, bytes^)
    if n * width <= _SMALL_COPY_BYTES:
        # rt4r2-walk (2026-12-08): a SMALL view (a scalar or a few words, mostly of a SCALARS block) is copied now: a
        # member that rebuilds its SCALARS list at every export (gaussian_process/gp_member.mojo `_export`) frees the
        # words an earlier attribute's view points at when a later attribute exports the block again. A few bytes
        # per attribute, once per digest; large fitted arrays stay views (no copy)
        var small = List[UInt8](length=n * width, fill=0)
        var row_bytes = (attr.cols if attr.rows > 0 else 0) * width
        for i in range(attr.rows):  # small-loop(the rows of one small attribute, once per digest)
            var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=attr.data + i * attr.stride * width)
            for b in range(row_bytes):  # small-loop(one row's bytes)
                small[i * row_bytes + b] = src[unsafe_offset=b]
        var packed = _layout(rank, attr.rows, attr.cols, attr.cols, width, name, est)
        return NativeArchiveMember(name.copy(), _dtype_word(attr.dtype), packed[0].copy(), packed[1].copy(), 0,
                                   n * width, width, small^)
    var view = _layout(rank, attr.rows, attr.cols, attr.stride, width, name, est)
    return NativeArchiveMember(name.copy(), _dtype_word(attr.dtype), view[0].copy(), view[1].copy(), attr.data,
                               n * width, width, List[UInt8]())


def _f64_member(name: String, words: List[Float64]) -> NativeArchiveMember:
    var bytes = List[UInt8]()
    for k in range(len(words)):  # small-loop(the settings words of one state, once per digest)
        archive_uint(bytes, bitcast[DType.uint64](words[k]), 8)
    return archive_owned(name, String("<f8"), List[Int](length=1, fill=len(words)), 8, bytes^)


def _handle_words(e: SchemaEstimator, record: MemberSchemaRecord, count: Int) -> List[Bool]:
    """rt4r2-walk (2026-12-08): which of the `count` packed NEW words hold a C state handle (core/member_schema.mojo
    `_nested_reading`: an estimator param packed SCHEMA_PACK_WORD_BITS holds the handle's bits at its index, a list of
    three at index .. index + 2; a "state_words" param holds [given, member word low / high, handle low / high] from
    its word). Before, those words were hashed, so the same model constructed twice had two digests. Once per
    digest: one pass over the params (tens)."""
    var flags = List[Bool](length=count, fill=False)
    for i in range(len(e.params)):  # small-loop(the estimator's params, once per digest)
        ref p = e.params[i]
        if p.reads != SCHEMA_ESTIMATOR:
            continue
        if p.pack == SCHEMA_PACK_WORD_BITS and p.index >= 0:
            var span = 1
            for k in range(len(record.keys)):  # small-loop(the state's named values)
                if record.keys[k] == p.name and record.values[k].kind == SCHEMA_VALUE_ESTIMATOR_LIST:
                    span = 3  # ConformalizedQuantileRegressor's [lower, upper, median]
            for j in range(span):  # small-loop(at most three words)
                if p.index + j < count:
                    flags[p.index + j] = True
        if p.state_word >= 0:
            for j in range(1, 5):  # small-loop(the nested state's four member / handle words)
                if p.state_word + j < count:
                    flags[p.state_word + j] = True
    return flags^


def _settings(plan: MemberPlan, state: Int, e: SchemaEstimator, record: MemberSchemaRecord,
              mut members: List[NativeArchiveMember], fitted: Bool) raises:
    """Rule 2 (module note): the state's settings as the SCHEMA packs them from its named values
    (core/member_schema.mojo `schema_words_staged_on`, the construction's own packing, run again here once per
    digest), less the mode word. Never `record.words`: those are the words NEW got AFTER the route wrote its image
    words into them (core/member_host_door.mojo `member_host_new_named` -> core/member_route_resolve.mojo
    `member_route_words`), and the route writers fill words no schema lists in "route_words" (audit-p3-m-digest:
    XNEIGHBORS NearestCentroid [4] [5] and KernelPCA [4] capability / resident bits that differ between the host
    and the device image, Imputer [9], OneClassSVM [9]-[11], Spectral [11]), and a META's words are its admitted
    plan words (a plan-store handle and a worker bound: a new value per construction and per host). The schema's
    packing reads only the named values, the schema and the library's mode, so it is the same on every column."""
    var packed = schema_words_staged_on(e, record.keys, record.values)
    var handle_word = _handle_words(e, record, len(packed.words))
    # lane w1072: a boosting's init=<an estimator> is packed by its class's hook, not by its param's own pack
    var hook_word = member_handle_word(e.family, packed.words)
    if hook_word >= 0:
        handle_word[hook_word] = True
    var words = List[Float64]()
    # lane w5-verify (2026-12-12): a UserStateSpace model's two program PATHS, which the filter's hook packs after the
    # model's words, are where the programs were saved, not settings; hashed, they gave the verify lane
    # identity.fn-seqmc-user three digests in three runs (its programs are saved in the scratch directory, named by the
    # process id) and would differ between hosts. Lane w6-core: the same for every hook that packs a file path
    # (SCVI.load, Sequential.load, ImportedTreeModel's model_file: core/settings_path_words.mojo, one
    # table for all three): the path's words are not hashed; an imported model's file is hashed by its content instead,
    # the SHA-256 its member took once at NEW (w7-audit: was the file read again here, once per digest)
    var cut_start = 0
    var cut_end = 0
    var content = String("")
    if settings_path_span(e.name, packed.words, cut_start, cut_end):
        var got = member_block_view(plan, state, SETTINGS_IMPORT_CONTENT_BLOCK)
        if got.data == 0 or got.rows * got.cols != 64:
            raise Error("RuntimeError: mojolearn core: " + e.name + " holds no content digest of its model_file")
        content = member_words_take_text(got.data, 0, 64)  # the member's 64 hex bytes (a view of its slot)
    # lane w876: a fitted Sequential's declared layers are its `layers_` attribute, not settings (`settings_fitted_words`)
    var n_hashed = settings_fitted_words(e.name, packed.words) if fitted else len(packed.words)
    for k in range(n_hashed):  # small-loop(the NEW words of one state, once per digest)
        if k >= cut_start and k < cut_end:
            continue
        if k != e.mode_word:
            # rt4r2-walk: a C state handle packed as a word (an estimator param's handle bits: the conformal
            # estimator, an explainer's model, ConformalizedQuantileRegressor's three; a nested state's member and
            # handle words) is a new number per construction and per process: hashed as 0, never as the handle
            words.append(0.0 if handle_word[k] else packed.words[k])
    if content.byte_length() > 0:
        member_words_append_text(words, content)  # the read file's SHA-256 hex in place of its path
    if len(words) > 0:
        members.append(_f64_member(String("~settings.words"), words))
    if len(packed.fit_words) > 0:
        members.append(_f64_member(String("~settings.fit_options"), packed.fit_words))
    if len(packed.call_words) > 0:
        members.append(_f64_member(String("~settings.call_options"), packed.call_words))
    if len(record.aux) > 0:
        var bytes = List[UInt8]()
        for k in range(len(record.aux)):  # small-loop(the lent array parameters' words, once per digest)
            archive_uint(bytes, bitcast[DType.uint32](record.aux[k]).cast[DType.uint64](), 4)
        members.append(archive_owned(String("~settings.aux"), String("<f4"), List[Int](length=1, fill=len(record.aux)),
                                     4, bytes^))
        # each lent array's [aux index, first word, rows, cols] (core/member_host_door.mojo `_aux_copy`): a 2 x 3 and
        # a 3 x 2 array of the same values, or one split differently between two arrays, are different settings
        var parts = List[UInt8]()
        for k in range(len(record.aux_parts)):  # small-loop(four words per lent array, once per digest)
            archive_uint(parts, UInt64(record.aux_parts[k]), 8)
        members.append(archive_owned(String("~settings.aux_parts"), String("<i8"),
                                     List[Int](length=1, fill=len(record.aux_parts)), 8, parts^))
    if len(record.grid_dicts) > 0 or len(record.grid_keys) > 0:
        # rt4r2-rest (2026-12-08): a grid given through mojolearn_estimator_grid (ParameterGrid's / ParameterSampler's
        # candidates, a search's grid) packs no word: before, two grids had one digest. Its dicts, keys, value counts
        # and values, in the record's order
        var grid = List[UInt8]()
        archive_uint(grid, UInt64(len(record.grid_dicts)), 8)
        for k in range(len(record.grid_dicts)):  # small-loop(the grid's dicts, once per digest)
            archive_uint(grid, UInt64(record.grid_dicts[k]), 8)
        archive_uint(grid, UInt64(len(record.grid_keys)), 8)
        for k in range(len(record.grid_keys)):  # small-loop(the grid's keys)
            _text_into(grid, record.grid_keys[k])
        archive_uint(grid, UInt64(len(record.grid_counts)), 8)
        for k in range(len(record.grid_counts)):  # small-loop(the keys' value counts)
            archive_uint(grid, UInt64(record.grid_counts[k]), 8)
        archive_uint(grid, UInt64(len(record.grid_values)), 8)
        for k in range(len(record.grid_values)):  # small-loop(the grid's candidate values)
            _value_bytes(record.grid_values[k], grid)
        var n = len(grid)
        members.append(archive_owned(String("~settings.grid"), String("|u1"), List[Int](length=1, fill=n), 1, grid^))
    if _values_hashed(e.name):
        # rt4r2-rest: the named values of the "ignored" params (they pack no word) of a class whose answers read them
        # by name (`_values_hashed`), less the ones that never decide an answer (`_skip_value`), in the schema's order
        var named = List[UInt8]()
        var count = 0
        for i in range(len(e.params)):  # small-loop(the estimator's params, once per digest)
            ref p = e.params[i]
            if p.reads != SCHEMA_IGNORED or _skip_value(p.name):
                continue
            for k in range(len(record.keys)):  # small-loop(the state's named values)
                if record.keys[k] == p.name:
                    _text_into(named, p.name)
                    _value_bytes(record.values[k], named)
                    count += 1
                    break
        if count > 0:
            var n = len(named)
            members.append(archive_owned(String("~settings.values"), String("|u1"), List[Int](length=1, fill=n), 1,
                                         named^))


def _values_hashed(est: String) -> Bool:
    """rt4r2-rest (2026-12-08): the classes whose "ignored" params decide answers though they pack no word: the stats
    tests' resampling methods (n_resamples and the seed, read by name: core/split_member.mojo
    `split_resample_of_state`) and make_scorer (greater_is_better, response_method and score_func's keyword
    arguments, read by name by the scorer). Before, two of them differing only there shared a digest. One search."""
    return String("|PermutationMethod|MonteCarloMethod|BootstrapMethod|make_scorer|").find("|" + est + "|") >= 0


def _skip_value(name: String) -> Bool:
    """An "ignored" param that never decides an answer (`_values_hashed`'s classes): accepted for compatibility (batch)
    or the library's mode (numeric_mode: a fast state has no digest)."""
    return name == "batch" or name == "numeric_mode" or name == "verbose" or name == "n_jobs"


def _text_into(mut dst: List[UInt8], text: String):
    """A text as its byte count (int64) then its UTF-8 bytes."""
    var raw = text.as_bytes()
    archive_uint(dst, UInt64(len(raw)), 8)
    for b in range(len(raw)):  # small-loop(one text's bytes)
        dst.append(raw[b])


def _value_bytes(v: SchemaValue, mut dst: List[UInt8]):
    """rt4r2-rest (2026-12-08): one named value in a fixed byte form for the settings members (`_settings`): its kind,
    then for an estimator, a list of estimators or a callable only its count and names (a handle or a repr is a new
    word per construction and per process), else its number and integer words, text, columns, elements (lent or
    owned), exact words, keys and texts. Once per value per digest."""
    archive_uint(dst, UInt64(v.kind), 8)
    if v.kind == SCHEMA_VALUE_ESTIMATOR or v.kind == SCHEMA_VALUE_ESTIMATOR_LIST or v.kind == SCHEMA_VALUE_CALLABLE:
        archive_uint(dst, UInt64(len(v.handles)), 8)
        archive_uint(dst, UInt64(len(v.keys)), 8)
        for k in range(len(v.keys)):  # small-loop(a list's names)
            _text_into(dst, v.keys[k])
        return
    archive_uint(dst, bitcast[DType.uint64](v.number), 8)
    archive_uint(dst, bitcast[DType.uint64](v.integer), 8)
    _text_into(dst, v.text)
    archive_uint(dst, UInt64(v.cols), 8)
    var n = lent_len(v)
    archive_uint(dst, UInt64(n), 8)
    if n > 0:
        var at = lent_f64_ptr(v)
        for k in range(n):  # small-loop(one value's elements, once per digest)
            archive_uint(dst, bitcast[DType.uint64](at[unsafe_offset=k]), 8)
    archive_uint(dst, UInt64(len(v.exact)), 8)
    for k in range(len(v.exact)):  # small-loop(one value's exact words)
        archive_uint(dst, bitcast[DType.uint64](v.exact[k]), 8)
    archive_uint(dst, UInt64(len(v.keys)), 8)
    for k in range(len(v.keys)):  # small-loop(a dict's keys)
        _text_into(dst, v.keys[k])
    archive_uint(dst, UInt64(len(v.texts)), 8)
    for k in range(len(v.texts)):  # small-loop(a texts value's items)
        _text_into(dst, v.texts[k])


def _name_order(e: SchemaEstimator, wanted: Int) -> List[Int]:
    """The indexes of `e.attributes` of class `wanted` that the schema serves, in name order (insertion sort: tens of
    names, once per digest)."""
    var order = List[Int]()
    var training = _training_names()
    var run = _run_names()
    var query = _query_names()
    for i in range(len(e.attributes)):  # small-loop(the estimator's attributes, once per digest)
        ref a = e.attributes[i]
        # a None attribute (Python's None, audit-p3-n-rand N-1) hashes nothing (lane W2-CORE). A STATE attribute (a
        # nested state: GP kernel_'s fitted kernel, GaussianProcessClassifier estimators_, survx fitters_,
        # IterativeImputer initial_imputer_, ...) is hashed by digest_ through the words it is made from
        # (`_state_members`; rt4r2-walk, 2026-12-08: it hashed nothing, so a change in the fitted kernel or a
        # one-vs-rest binary model could not move the digest); training_digest_ never hashes one
        if (a.source == SCHEMA_ATTR_PENDING or a.source == SCHEMA_ATTR_NONE
                or (a.source == SCHEMA_ATTR_STATE and wanted != _ANSWER)
                or _class_of(a.name, e.name, training, run, query) != wanted):
            continue
        var at = len(order)
        order.append(i)
        while at > 0 and e.attributes[i].name < e.attributes[order[at - 1]].name:  # small-loop(one insertion)
            order[at] = order[at - 1]
            at -= 1
        order[at] = i
    return order^


def _absent(error: Error) -> Bool:
    """The read answered AttributeError: the attribute does not exist for this fit (module note). One the schema names and
    the member keeps no array for (ATTRIBUTE_NOT_KEPT) refuses the digest: it is never left out unsaid."""
    var said = String(error)
    return said.startswith("AttributeError:") and not said.endswith(ATTRIBUTE_NOT_KEPT)


def _not_served(error: Error) -> Bool:
    """(lane w695) An ATTRIBUTE read (rule 1 only, `_attributes`) answered NotImplementedError: the class documents
    the attribute as not served for THIS fit (DecisionTree*.tree_ of a multi-output fit, "is served for a fit on one
    output", ensemble/forest_member_run.mojo `_tree_arrays`), so the state has no such attribute to hash, as for
    AttributeError. The first verify run (local-units-r9) refused identity.trees-multi.dt-proba / .dt-stump /
    .dtr-predict with that refusal out of the digest: `digest_` of every multi-output tree raised it. A read the class
    does not document so still raises (any other error)."""
    return String(error).startswith("NotImplementedError:")


def _block_member(name: String, plan: MemberPlan, state: Int, block: Int) raises -> NativeArchiveMember:
    """A digest member of one exported block of the state, whole (rows x cols of its dtype), its words COPIED (a
    nested state's spec and fitted blocks: a member may rebuild a spec block per export, so no view is held past the
    next export). Once per block per digest; never on a fit or a call. Modelled on `_member`'s owned branch and
    core/member_host_door.mojo `member_host_attribute_state` (the same exports, the same first word)."""
    var view = member_block_view(plan, state, block)
    var code = view.dtype & MEMBER_DTYPE_MASK
    var width = view.element_bytes()
    var rows = view.rows if view.rows > 0 else 0
    var cols = view.cols if view.cols > 0 else 0
    var bytes = List[UInt8](length=rows * cols * width, fill=0)
    if rows * cols > 0 and view.data != 0:
        var first = view.data + view.offset * view.stride * width
        # audit2-core (2026-12-09): one memcpy per row (core/archive_member_module.mojo `_view_bytes`' form); was an
        # indexed byte loop over every byte of a nested state's fitted blocks (a GP kernel's n x n factor, a forest)
        for i in range(rows):  # data movement: the rows of one nested state's block, once per digest
            var src = MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=first + i * view.stride * width)
            unsafe_memcpy(dest=bytes.unsafe_ptr().unsafe_offset(i * cols * width), src=src, count=cols * width)
    var shape: List[Int] = [rows, cols]
    var strides: List[Int] = [cols * width, width]
    return NativeArchiveMember(name.copy(), _dtype_word(code), shape^, strides^, 0, rows * cols * width, width,
                               bytes^)


def _state_members(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator, which: Int,
                   mut members: List[NativeArchiveMember]) raises:
    """A STATE attribute (a nested state, decision (d)) hashed by the words it is made from, as
    core/member_host_door.mojo `member_host_attribute_state` makes it: per item (a list of states item by item,
    `name[i]`), its spec block (`.spec`: word 0 the member kind, then its NEW words: a GP kernel_'s FITTED kernel) and,
    for a fitted nested state, its `state_fitted` fitted blocks after it (`.fitted[j]`). An item count the state does
    not have (AttributeError) hashes nothing. rt4r2-walk (2026-12-08): before, a STATE attribute hashed nothing."""
    ref a = e.attributes[which]
    if a.name == "init_" and nested_start_of(plan, state) != 0:
        return  # lane w1072: the fitted estimator itself, no one-leaf tree: `~held.init[0]` (`_answer_rest`)
    var items = -1
    try:
        items = schema_attribute_items(plan, record, state, e, which)
    except error:
        if _absent(error):
            return
        raise error^
    var step = a.list_step if a.list_step > 0 else 1
    var count = items if items >= 0 else 1
    for i in range(count):  # driver-loop: over one state attribute's nested states (per class / cause)
        var stem = a.name + ("[" + String(i) + "]" if items >= 0 else String(""))
        var spec_block = a.block + (i * step if items >= 0 else 0)
        members.append(_block_member(stem + ".spec", plan, state, spec_block))
        for j in range(a.state_fitted):  # small-loop(the fitted blocks of one nested state)
            members.append(_block_member(stem + ".fitted[" + String(j) + "]", plan, state, spec_block + 1 + j))


def _attributes(plan: MemberPlan, record: MemberSchemaRecord, state: Int, e: SchemaEstimator, wanted: Int,
                mut members: List[NativeArchiveMember]) raises:
    """Rule 1 (module note): the attributes of class `wanted` the state has, in name order, a list item by item."""
    var order = _name_order(e, wanted)
    for k in range(len(order)):  # driver-loop: over the estimator's fitted attributes (tens), in name order
        var which = order[k]
        ref a = e.attributes[which]
        if a.source == SCHEMA_ATTR_STATE:
            _state_members(plan, record, state, e, which, members)
            continue
        if a.source == SCHEMA_ATTR_LIST:
            var items = 0
            try:
                items = schema_attribute_items(plan, record, state, e, which)
            except error:
                if _absent(error):
                    continue
                raise error^
            # lane smoke-rest (smoke 17b5d89640: 5 UMAP lanes "'UMAP' object has no attribute 'graph_'"): a list whose
            # COUNT is fixed by the schema (`list_count`: UMAP graph_'s three CSR blocks) answers its count without
            # asking the state, so a state that does not have it (a loaded UMAP: no graph record) answers
            # AttributeError at its first ITEM; the whole attribute is then absent, as for a count the state refuses.
            # Was: the item read raised out of the digest (the model-file check's loaded side). One try per item.
            # smoke-rest audit: the items go straight into `members` (no side list and no two moves per item); an
            # absent item drops the ones this attribute appended (only on that path)
            var start = len(members)
            var absent = False
            for i in range(items):  # driver-loop: over one list attribute's items (per layer / feature)
                try:
                    var item = schema_attribute_item(plan, record, state, e, which, i)
                    members.append(_member(a.name + "[" + String(i) + "]", 2, item, e.name))
                except error:
                    if _absent(error) or _not_served(error):
                        absent = True
                        break
                    raise error^
            if absent:
                while len(members) > start:  # small-loop(this attribute's items appended before the absent one)
                    _ = members.pop()
            continue
        var attr = SchemaAttributeRead(0)
        try:
            attr = schema_attribute_read(plan, record, state, e, which)
        except error:
            if _absent(error) or _not_served(error):
                continue
            raise error^
        if attr.none:
            # Python's None for THIS fit (an empty codes block: RadiusNeighborsClassifier.outlier_label_ with no outlier
            # label; a none_unless_word / none_when_empty form), hashed as nothing, as a SCHEMA_ATTR_NONE attribute is
            # (`_name_order`); its dtype word is the schema's, -1 for "labels", which has no digest word (rt-classical:
            # the RadiusNeighborsClassifier digest was refused). One Bool per attribute
            continue
        members.append(_member(a.name, a.rank, attr, e.name))


def _admit(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises:
    """The refusals every digest read makes first (module note): fast, not made by name, unfitted."""
    if plan.route.mode == 0:
        # digest_'s own words for a fast model (bindings/fitted_digest_door.mojo; lane AUDIT-CAPIDEV)
        raise Error("AttributeError: digest_ exists in identical mode only: fast mode promises no identical bits, "
            + "so a fast model has no digest")
    if not record.named():
        raise _refused(record.name, "a state made by mojolearn_member_new has no schema estimator, whose fitted "
            + "attributes the digest hashes; make it with mojolearn_estimator_new_named")
    # a state whose record says it holds a fit (a fit, a restore ending with MEMBER_IMPORT_DONE, a loaded model file:
    # core/member_schema_state.mojo `fitted`) is not probed (lane SFIX-CORE: the probe below exports block 0 BY INDEX,
    # which a member that exports its blocks by name only, SelfOrganizingMap / Harmony / FlowSOM, or has no block 0,
    # the four ANN indexes, refuses for a FITTED state: every digest of those seven was refused). The attribute reads
    # below go by each attribute's schema block, as mojolearn_estimator_attribute does. One Bool read.
    if record.fitted:
        return
    if plan.family == MEMBER_FAMILY_NN_BLOCK:
        # fix-neural-2 (smoke 193a89cbe1: Mamba1/2/3State, TransformerState and the mamba model-file lanes refused
        # "an NN_BLOCK state's blocks are read by name"): a block takes its weights by load_state_dict and a state is
        # made by allocate_state, never by a fit, so `fitted` stays false; the member refuses every export BY INDEX
        # (mamba/nn_block_member.mojo `_export`). Not probed: the attribute reads below go by name and refuse an empty
        # block in the member's words. One compare
        return
    # an unfitted state (or one fitted at NEW, HostGBDT): refused by its export, in the member's words
    var probe = MemberCall(plan.route, state)
    probe.block = 0
    probe.flags = MEMBER_BLOCK_BY_INDEX
    if plan.family == MEMBER_FAMILY_CONFORMAL:
        # w31-pa (box run 0098, parity_a stats2 row 4: "SplitConformalRegressor has a digest before its fit"): a
        # conformal state's walk answers block 0 unfitted too (its state blob walks an unfitted holder for its settings
        # and held copies, member_meta_archive.mojo `_held_family`), so the probe read nothing. The probe is
        # conformity_scores_ by name (conformal/conformal_member.mojo CONF_BLOCK_SCORES = MEMBER_BLOCK_FAMILY), which
        # refuses a state no conformalize reached in the member's AttributeError words. One compare
        probe.block = MEMBER_BLOCK_FAMILY
        probe.flags = 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, probe)


def member_digest_hex(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> String:
    """`digest_`: 64 lowercase hex digits over the fitted attributes that decide the state's answers and its packed
    settings (module note), or refused in words."""
    if plan.family == MEMBER_FAMILY_LM_BYTE and record.kind != 2:
        # lane LM2 (W4; applied by lane wire-core): the byte LM's state lives in its session, which the attribute walk
        # cannot read (m / v); Python's digest_ is the codec's own walk, so the C digest equals Python's and the
        # inference's equals the trainer's. The config spec (kind 2) keeps the generic refusal. One compare otherwise
        return seam_byte_lm_member_digest(state, False)
    _admit(plan, record, state)
    ref e = schema_estimator_ref(record.index)[]  # read in place (lane LOOP-SPINE)
    var members = List[NativeArchiveMember]()
    _attributes(plan, record, state, e, _ANSWER, members)
    _settings(plan, state, e, record, members, True)
    _answer_rest(plan, e, record, state, members)
    var digest = fitted_digest_hex(e.name, members)
    return digest^


struct MemberFileDigest(Movable):
    """lane verify-parts (2026-12-09): what a model file must carry of a fitted state (`member_file_digest`): `whole`
    the 64 hex digits over the members below, and (asked with `parts`) each member's name and its own 64 hex digits,
    in the digest's order, for a refusal that names the attributes a file lost."""
    var whole: String
    var names: List[String]
    var parts: List[String]

    def __init__(out self, var whole: String):
        self.whole = whole^
        self.names = List[String]()
        self.parts = List[String]()


def _base_name(member: String) -> String:
    """An attribute member's attribute name: `coef_` of `coef_`, `estimators_[3]` and `kernel_.spec`."""
    var cut = member.byte_length()
    var at = member.find("[")
    if at >= 0 and at < cut:
        cut = at
    at = member.find(".")
    if at >= 0 and at < cut:
        cut = at
    return String(member[byte=0:cut])


def member_file_digest(plan: MemberPlan, record: MemberSchemaRecord, state: Int, skip: List[String],
                       parts: Bool) raises -> MemberFileDigest:
    """lane verify-parts (2026-12-09): THE MODEL FILE'S DIGEST of a fitted state: `digest_`'s rules 1 and 3 (the
    fitted attributes that decide its answers, its held and nested states), WITHOUT rule 2 (`~settings.*`) and
    without the attributes named in `skip` (a loaded state's `absent_attributes`: the public attributes its file does
    not hold, which the loaded state refuses in Python's words).

    WHY (the core verify's model file check, core/verify_run.mojo `_roundtrip_check`): a model file holds the fitted
    arrays and the hyperparameters its format names, RESOLVED (PCA's file holds n_components_ and its load makes the
    state with n_components=<that int>, never the None the fit was made with; a format that holds no `tol` loads the
    default). So the settings of a loaded state are never those of the fitted one, and `digest_` (which hashes them)
    differed for every lane of a class with a model file and a non-default or resolved setting: 258 lanes of the
    smoke at 2afcec3334 refused "the model file's save and load answer digest X, the fitted state Y". The old Python
    harness's model part compared the loaded model's ANSWERS with the fitted one's; the attributes that decide them
    are what this digest hashes. A file that loses or corrupts a fitted array, a held state or a nested member still
    moves it (the check can fail). Settings the file carries are checked by the file's own load (its reader refuses
    a value it cannot read), not here.

    `parts`: also each member's own digest (once per member, only on a check's failure path). The byte LM's state is
    hashed by its own walk (`digest_`'s, no attribute walk to filter): `whole` only. Cost: as `digest_`, less the
    settings packing; never on a fit or a call."""
    if plan.family == MEMBER_FAMILY_LM_BYTE and record.kind != 2:
        return MemberFileDigest(seam_byte_lm_member_digest(state, False))
    _admit(plan, record, state)
    ref e = schema_estimator_ref(record.index)[]  # read in place (lane LOOP-SPINE)
    var members = List[NativeArchiveMember]()
    _attributes(plan, record, state, e, _ANSWER, members)
    if len(skip) > 0:
        # the members are Movable only (an owned member's address is its own list's buffer, which a move keeps):
        # moved out from the end and back in, the skipped ones dropped, the name order kept
        var kept = List[NativeArchiveMember]()
        while len(members) > 0:  # small-loop(the state's fitted attributes, once per check)
            var m = members.pop()
            var base = _base_name(m.name)
            var dropped = False
            for s in range(len(skip)):  # small-loop(the attributes a file does not hold: a handful)
                if skip[s] == base:
                    dropped = True
                    break
            if not dropped:
                kept.append(m^)
        while len(kept) > 0:  # small-loop(the kept attributes, back in name order)
            members.append(kept.pop())
    _answer_rest(plan, e, record, state, members)
    var out = MemberFileDigest(fitted_digest_hex(e.name, members))
    if parts:
        var names = List[String]()
        var hexes = List[String]()
        while len(members) > 0:  # small-loop(one digest per member, on a check's failure path only)
            var one = List[NativeArchiveMember]()
            one.append(members.pop())
            names.append(one[0].name.copy())
            hexes.append(fitted_digest_hex(e.name, one))
        while len(names) > 0:  # small-loop(back in the digest's order)
            out.names.append(names.pop())
            out.parts.append(hexes.pop())
    return out^


def _answer_rest(plan: MemberPlan, e: SchemaEstimator, record: MemberSchemaRecord, state: Int,
                 mut members: List[NativeArchiveMember]) raises:
    """`digest_`'s rule 3 (module note): the held states, a META's nested members and labels, an IterativeImputer's
    supplied steps, a conformal class's held models; shared by `member_digest_hex` and `member_file_digest`."""
    _held_states(plan, e, record, members)  # rt4r2-rest: the states a member answers from by handle
    var iterimp = len(plan.params) > 0 and Int(plan.params[0]) == META_ITERIMP
    if plan.family == MEMBER_FAMILY_ENSEMBLE and not iterimp:
        # rt4r2-walk: one compare for every other family; IterativeImputer keeps its steps in its own owner
        # (core/meta_iterimp_owner.mojo, as core/meta_admit_result.mojo `meta_nested_result` routes it)
        _meta_nested(record, state, members)
        _meta_labels(record, members)  # rt4r2-rest: every output's labels (MultiOutputClassifier)
    elif plan.family == MEMBER_FAMILY_ENSEMBLE:
        _iterimp_steps(record, state, members)  # rt4r2-rest: a supplied estimator's fitted steps
    elif plan.family == MEMBER_FAMILY_CONFORMAL:
        _conformal_held(plan, state, members)  # rt4r2-walk: the held fitted models
    elif plan.family == MEMBER_FAMILY_GBDT:
        # lane w1072: the fitted estimator a boosting starts from (its `init_`), hashed as itself. One export view for any
        # other boosting
        var started = nested_start_of(plan, state)
        if started != 0:
            var hex = _held_hex(started)
            if hex.byte_length() > 0:
                members.append(_hex_member(String("~held.init[0]"), hex))
    elif len(record.labels) > 1:
        # lane labels-2d: a multi-output labelled fit of any other family (the k-NN classifiers): every output's
        # labels, as a META's (`classes_` reads output 0's whole); one length test for every other digest
        _meta_labels(record, members)
    # the views read the state's own words, which no call changes before the caller's hash (one call, its state)


def _meta_nested(record: MemberSchemaRecord, state: Int, mut members: List[NativeArchiveMember]) raises:
    """rt4r2-walk (2026-12-08): a META's fitted nested members (core/ensemble_member.mojo `meta_state_view`: every
    vote / stack member and the final, every OneVsRest / MultiOutput / Bagging / AdaBoost unit, every calibrated pair's
    base, RFE's and a search's refitted estimator), each hashed by the rule above (its attributes and settings: the
    nested estimator's schema, made by name from the values the META keeps for it, read on the META's own nested
    state in place: no copy) as `~nested[u]`, its 64 hex digits. Before, a META's digest hashed none of them (they are
    RESULT attributes), so a change in a nested model could not move it. Not walked: a nested META (refused by name,
    core/meta_admit_result.mojo C_PENDING) and THE BATCHED Bagging route (one forest: the tree lane's). Cost: one
    construction by name and one digest per nested member, once per digest read; never on a fit or a call. Not
    recursive (`_nested_digests` hashes no nested member of its own)."""
    var view = seam_meta_state_view(state)  # once per digest (audit verify-parts: was the family import)
    if view.batched:
        # rt4r2-rest (2026-12-08): THE BATCHED Bagging route's one forest child (core/ensemble_member.mojo: states[0],
        # a FOREST member) hashed by its model arrays, the forest member's FAMILY .. FAMILY + 4 (offsets, colid,
        # quesval, left_child, leaves: core/forest_member_run.mojo `_export`, the blocks its predict walks) and its
        # scalars, copied (`_block_member`). Before, a batched Bagging's digest hashed no tree
        for u in range(len(view.states)):  # small-loop(the batched route's one forest)
            if view.states[u] == 0:
                continue
            var stem = String("~nested[") + String(u) + "]"
            members.append(_block_member(stem + ".scalars", view.plans[u], view.states[u], MEMBER_BLOCK_SCALARS))
            for k in range(5):  # small-loop(the forest's five model arrays)
                members.append(_block_member(stem + ".forest[" + String(k) + "]", view.plans[u], view.states[u],
                                             MEMBER_BLOCK_FAMILY + k))
        _ = len(view.states)  # the nested plans and states read above
        return
    var by_entry = (view.kind == META_VOTE_CLASSIFIER or view.kind == META_VOTE_REGRESSOR
                    or view.kind == META_STACK_CLASSIFIER or view.kind == META_STACK_REGRESSOR
                    or view.kind == META_PIPE_CLASSIFIER or view.kind == META_PIPE_REGRESSOR
                    or view.kind == META_UNION or view.kind == META_COLUMNS or view.kind == META_TTR)  # lane w25-pipeline
    if not by_entry:
        # audit2-core (2026-12-09): every unit of a OneVsRest / MultiOutput / Bagging / AdaBoost / calibrated / RFE /
        # search META reads the SAME kept class and values (`_nested_of`: entry 0), so its record is made by name ONCE
        # for all of them (`_nested_digests`); was one construction by name and one FREE per nested unit (a Bagging of
        # N estimators: N of each per digest)
        if len(record.nested_index) == 0 or record.nested_index[0] < 0:
            return
        var live = List[Int]()
        for u in range(len(view.states)):  # small-loop(the META's nested members, once per digest)
            if view.states[u] != 0:
                live.append(u)
        _nested_digests(record.nested_index[0], record.nested_keys[0], record.nested_values[0], view.plans,
                        view.states, live, String("~nested"), members)
        _ = len(view.states)  # the nested plans and states read above
        return
    for u in range(len(view.states)):  # driver-loop: over a vote / stack META's nested members (one digest each)
        if view.states[u] == 0:
            continue
        if u >= len(record.nested_index) or record.nested_index[u] < 0:  # core/meta_admit_result.mojo `_nested_of`
            continue
        var one: List[Int] = [u]  # each entry its own class and values: one construction each, as before
        _nested_digests(record.nested_index[u], record.nested_keys[u], record.nested_values[u], view.plans,
                        view.states, one, String("~nested"), members)
    _ = len(view.states)  # the nested plans and states read above


def _child_hex(plan: MemberPlan, record: MemberSchemaRecord, state: Int, ce: SchemaEstimator) raises -> String:
    """A nested state's digest by the attribute and settings rule (no nested member of its own: not recursive)."""
    _admit(plan, record, state)
    var child = List[NativeArchiveMember]()
    _attributes(plan, record, state, ce, _ANSWER, child)
    _settings(plan, state, ce, record, child, True)
    var hex = fitted_digest_hex(ce.name, child)
    return hex^


def _hex_member(name: String, hex: String) -> NativeArchiveMember:
    """A nested state's 64 hex digits as one utf-8 member."""
    var bytes = List[UInt8](capacity=hex.byte_length())
    var raw = hex.as_bytes()
    for b in range(len(raw)):  # small-loop(64 hex digits)
        bytes.append(raw[b])
    var n = len(bytes)
    return archive_owned(name, String("utf-8"), List[Int](length=1, fill=n), 1, bytes^)


def _conformal_held(plan: MemberPlan, state: Int, mut members: List[NativeArchiveMember]) raises:
    """rt4r2-walk (2026-12-08): a conformal estimator's held fitted models (core/conformal_member.mojo
    CONF_BLOCK_ESTIMATOR = FAMILY + 2: [family, C handle]; CONF_BLOCK_ESTIMATORS = FAMILY + 3: m x [family, C handle],
    the state-table states its predict reads), each hashed by the attribute and settings rule on its own state-table
    entry as `~held[i]`. Absent (AttributeError: not fitted with one) hashes nothing. Before, they were RESULT
    attributes and hashed nothing. Once per digest; never on a fit or a call."""
    var at = 0
    for b in range(2):  # small-loop(estimator_, then estimators_)
        var call = MemberCall(plan.route, state)
        call.block = MEMBER_BLOCK_FAMILY + 2 + b
        try:
            _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        except error:
            if _absent(error):
                continue
            raise error^
        var view = call.dst
        var handles = List[Int]()
        for i in range(view.rows):  # small-loop(the held models)
            var row = MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=view.data + i * view.stride * 8)
            handles.append(Int(row[unsafe_offset=1]))
        for i in range(len(handles)):  # driver-loop: over the held models (one digest each)
            var entry = member_state_find(handles[i])
            if not entry[].record.named():
                continue
            ref ce = schema_estimator_ref(entry[].record.index)[]
            if ce.family == MEMBER_FAMILY_ENSEMBLE:
                continue  # a nested META: not walked (as `_meta_nested`)
            var hex = _child_hex(entry[].plan, entry[].record, entry[].state, ce)
            members.append(_hex_member(String("~held[") + String(at) + "]", hex))
            at += 1


def _held_hex(handle: Int) raises -> String:
    """rt4r2-rest (2026-12-08): the digest of a state another state answers from by its C handle (`_held_states`): a
    fitted one by the attribute and settings rule (`_child_hex`), an unfitted one by its settings alone; empty for a
    state not made by name or a META (not walked, as `_meta_nested`). Not recursive. Once per held state per digest."""
    var entry = member_state_find_held(handle)
    if not entry[].record.named():
        return String("")
    ref ce = schema_estimator_ref(entry[].record.index)[]
    if ce.family == MEMBER_FAMILY_ENSEMBLE:
        return String("")
    if entry[].record.fitted:
        return _child_hex(entry[].plan, entry[].record, entry[].state, ce)
    return member_settings_digest_hex(entry[].plan, entry[].record, entry[].state)


def member_settings_digest_hex(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> String:
    """An UNFITTED named state's 64 hex digits by its settings alone (`_settings`; the unfitted half of `_held_hex`).
    w7-audit: also the verify's digest of a handle-valued function output that is no fitted model (check_cv's cv,
    get_scorer's scorer: core/verify_run.mojo `_function_digest_with`), which `member_digest_hex` refuses unfitted.
    Once per such state per digest."""
    ref ce = schema_estimator_ref(record.index)[]
    var settings = List[NativeArchiveMember]()
    _settings(plan, state, ce, record, settings, False)
    var hex = fitted_digest_hex(ce.name, settings)
    return hex^


def _held_states(plan: MemberPlan, e: SchemaEstimator, record: MemberSchemaRecord,
                 mut members: List[NativeArchiveMember]) raises:
    """rt4r2-rest (2026-12-08): the states a member answers from by handle, each hashed by its own digest
    (`_held_hex`) as `~held.<param>[j]` (their handle words are hashed as 0 by `_settings`):
    1. an estimator param packed SCHEMA_PACK_WORD_BITS: the member's NEW word holds the handle it runs (an explainer's
       own fitted copy of its model, core/member_host_params.mojo `_nested_clones`; a conformal class's copy; three
       for ConformalizedQuantileRegressor), read from `record.words` (the NEW words: the clone's, never the caller's
       handle the record's value names). Before, an explainer's digest hashed no word of the model it explains.
    (Lane w540-p4: the second form, the PARALLEL holders that queried a HELD estimator by its `estimator` value, is gone
    with those classes, NO_DUPLICATES P4: an estimator with `devices` is digested as itself, its fit's own blocks.)
    One pass over the params (tens); one digest per held state; never on a fit or a call."""
    for i in range(len(e.params)):  # small-loop(the estimator's params, once per digest)
        ref p = e.params[i]
        if p.reads != SCHEMA_ESTIMATOR:
            continue
        var handles = List[Int]()
        if p.pack == SCHEMA_PACK_WORD_BITS and p.index >= 0:
            var span = 1
            for k in range(len(record.keys)):  # small-loop(the state's named values)
                if record.keys[k] == p.name and record.values[k].kind == SCHEMA_VALUE_ESTIMATOR_LIST:
                    span = 3  # ConformalizedQuantileRegressor's [lower, upper, median]
            for j in range(span):  # small-loop(at most three words)
                if p.index + j < len(record.words):
                    handles.append(Int(bitcast[DType.int64](record.words[p.index + j])))
        for j in range(len(handles)):  # driver-loop: over one param's held states (one, or three)
            if handles[j] <= 0:
                continue
            var hex = _held_hex(handles[j])
            if hex.byte_length() == 0:
                continue
            members.append(_hex_member(String("~held.") + p.name + "[" + String(j) + "]", hex))


def _meta_labels(record: MemberSchemaRecord, mut members: List[NativeArchiveMember]):
    """rt4r2-rest (2026-12-08): a META fitted on more than one output's labels (MultiOutputClassifier: one
    MemberLabels per output, which `_meta_nested`'s units do not carry: they are made by name with no labels) hashes
    each output's labels as `~labels[i]`: its dtype word, its words and its text bytes, what predict decodes the
    units' codes into. Before, the outputs' labels past the first were unhashed. Once per digest."""
    if len(record.labels) < 2:
        return
    for i in range(len(record.labels)):  # small-loop(the META's outputs)
        ref labels = record.labels[i]
        var bytes = List[UInt8]()
        archive_uint(bytes, UInt64(labels.dtype), 8)
        archive_uint(bytes, UInt64(len(labels.words)), 8)
        for k in range(len(labels.words)):  # small-loop(one output's label words)
            archive_uint(bytes, labels.words[k], 8)
        archive_uint(bytes, UInt64(len(labels.text)), 8)
        for k in range(len(labels.text)):  # small-loop(one output's label text bytes)
            bytes.append(labels.text[k])
        var n = len(bytes)
        members.append(archive_owned(String("~labels[") + String(i) + "]", String("|u1"), List[Int](length=1, fill=n),
                                     1, bytes^))


def _iterimp_steps(record: MemberSchemaRecord, state: Int, mut members: List[NativeArchiveMember]) raises:
    """rt4r2-rest (2026-12-08): an IterativeImputer fitted with a SUPPLIED estimator: each fitted step's state (owned by
    the imputer, core/meta_iterimp_owner.mojo `meta_iterimp_steps`) hashed by the attribute and settings rule on the
    supplied estimator's record made by name from the values the imputer keeps (`_nested_digests`, as `_meta_nested`),
    a classifier step's plan with its class count (`_held_steps`), as `~step[s]`. The built-in ridge's steps are the
    `_steps` attribute. Before, the supplied steps were a RESULT attribute and hashed nothing. Not recursive."""
    var steps = seam_meta_iterimp_steps(state)  # once per digest, never per step (audit verify-parts)
    if not steps.member:
        return
    var index = steps.index
    var keys = List[String]()
    var values = List[SchemaValue]()
    if len(record.nested_index) > 0 and record.nested_index[0] >= 0:
        index = record.nested_index[0]
        keys = record.nested_keys[0].copy()
        values = record.nested_values[0].copy()
    if index < 0:
        return
    # audit2-core (2026-12-09): every step reads the same supplied class and values: its record is made by name ONCE
    # for all steps (`_nested_digests`); was one construction by name and one FREE per imputation step
    var plans = List[MemberPlan](capacity=len(steps.states))
    var live = List[Int]()
    for s in range(len(steps.states)):  # small-loop(the fitted imputation steps' plans, once per digest)
        var plan = steps.plan.copy()
        plan.classes = len(steps.classes[s]) if s < len(steps.classes) else 0
        plans.append(plan^)
        if steps.states[s] != 0:
            live.append(s)
    _nested_digests(index, keys, values, plans, steps.states, live, String("~step"), members)


def _nested_digests(index: Int, keys: List[String], values: List[SchemaValue], plans: List[MemberPlan],
                    states: List[Int], which: List[Int], stem: String,
                    mut members: List[NativeArchiveMember]) raises:
    """The nested members `which` (indexes into `plans` / `states`) that share one class and its values
    (`_meta_nested`, `_iterimp_steps`): the schema estimator `index`'s record made by name ONCE with the values the
    META keeps (core/member_host_door.mojo `member_host_new_named`, the record `meta_fitted_clone` makes; its own new
    state freed here), marked fitted, and the attribute and settings rule run on each nested state on its plan, as
    `<stem>[u]`. A nested META hashes nothing here. audit2-core (2026-12-09): one construction for all of them (was
    `_nested_digest`, one construction and one FREE per nested member); the record is read only, so the same bytes."""
    if len(which) == 0:
        return
    ref ce = schema_estimator_ref(index)[]
    if ce.family == MEMBER_FAMILY_ENSEMBLE:
        return
    var made = member_host_new_named(index, keys, values)
    try:
        made.record.fitted = True
        for i in range(len(which)):  # driver-loop: over the nested members of one class (one digest each)
            var u = which[i]
            var hex = _child_hex(plans[u], made.record, states[u], ce)
            members.append(_hex_member(stem + "[" + String(u) + "]", hex))
    except error:
        var free = MemberCall(made.plan.route, made.state)
        try:
            _ = member_call(made.plan.member, MEMBER_OP_FREE, free)
        except:
            pass  # the digest's refusal is the one reported
        raise error^
    var done = MemberCall(made.plan.route, made.state)
    _ = member_call(made.plan.member, MEMBER_OP_FREE, done)


def member_training_digest_hex(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> String:
    """`training_digest_`: 64 lowercase hex digits over the fitted attributes that record how the state was trained
    (module note), under "<class>#training", or refused in words."""
    if plan.family == MEMBER_FAMILY_LM_BYTE and record.kind != 2:
        return seam_byte_lm_member_digest(state, True)  # lane LM2 (W4): the codec's training walk, as Python's
    _admit(plan, record, state)
    ref e = schema_estimator_ref(record.index)[]
    var members = List[NativeArchiveMember]()
    _attributes(plan, record, state, e, _TRAINING, members)
    var digest = fitted_digest_hex(e.name + "#training", members)
    return digest^


# ---- THE DIGEST OF A RESULT (lane CORE-VERIFY, 2026-12-06): a function call's outputs, hashed by the same format
#
# `result_digest_hex(name, fields)`: 64 lowercase hex digits of `fitted_digest_hex` under `name` (the function's path:
# "metrics.r2_score"; a class name has no "." and a function path no "#", so no result digest coincides with a fitted
# one) over the RESULT's fields IN NAME ORDER (byte order), each as its dtype word, its shape (rank 0 [], rank 1 [rows],
# rank 2 [rows, cols], above that every extent) and its bytes in place (no copy: the field's own row-major bytes). Not
# hashed: the reserved notice fields (core/result_store.mojo RESULT_NOTICES / RESULT_NOTICE_CATEGORIES: warnings
# decide no answer, as the run records of `digest_`) and the where-it-ran word (core/result_array.mojo
# RESULT_RAN_ON_CPU, a record of the route, which only a GPU library writes). A TEXT field is its NUL-ended UTF-8 values as stored ("utf-8");
# a handle-valued field (MEMBER_ESTIMATOR) and Python's None (MEMBER_NONE) hash their name and dtype word only (a
# handle is a new word per call). ONE definition, two callers: the core verify's function lanes
# (core/core_verify.mojo, which hands the call's visible scalars as rank-0 float64 fields beside the RESULT's) and the C
# library's `mojolearn_result_digest` (a RESULT handle's fields). Nothing of the device, vendor or route is hashed.
# Cost: once per digest read; never inside a call. The member list is built serially (a few fields); the hash is split
# over the host's cores inside `fitted_digest_hex`.


def _result_dtype_word(dtype: Int) -> String:
    """The format's dtype word of a RESULT field (THE ONE dtype table's words, core/member_dtypes.mojo `member_dtype_npy`, and
    the three field kinds that are no array)."""
    var code = dtype & MEMBER_DTYPE_MASK
    if code == RESULT_DTYPE_TEXT:
        return String("utf-8")
    if code == MEMBER_ESTIMATOR:
        return String("estimator")
    if code == MEMBER_NONE:
        return String("none")
    var word = member_dtype_npy(code)
    if word.byte_length() > 0:
        return word^
    return String("dtype") + String(code)


def _result_member(field: ResultArray) -> NativeArchiveMember:
    """A digest member of one RESULT field: a view of its bytes in place (contiguous row-major strides)."""
    var shape = List[Int]()
    if field.rank > 2:
        shape = field.shape.copy()
    elif field.rank == 2:
        shape.append(field.rows)
        shape.append(field.cols)
    elif field.rank == 1:
        shape.append(field.rows)
    var code = field.dtype & MEMBER_DTYPE_MASK
    var width = result_item_bytes(code)
    var size = 0
    if code == RESULT_DTYPE_TEXT:
        # NUL-ended values: the bytes as stored, one vector of bytes (a TEXT field's shape is its value count)
        width = 1
        size = field.byte_count()
        shape = List[Int](length=1, fill=size)
    elif width > 0:
        size = field.count() * width
        if size > len(field.data):
            size = len(field.data)  # never past the field's bytes (a data-sized field's prefix is the field)
    var strides = List[Int](length=len(shape), fill=0)
    var step = width if width > 0 else 1
    for axis in range(len(shape) - 1, -1, -1):  # small-loop(the field's rank: at most 8)
        strides[axis] = step
        step *= shape[axis]
    var source = Int(field.data.unsafe_ptr()) if size > 0 else 0
    return NativeArchiveMember(field.name.copy(), _result_dtype_word(code), shape^, strides^, source, size,
                               width if width > 0 else 1, List[UInt8]())


def result_digest_hex(name: String, fields: List[ResultArray]) -> String:
    """THE DIGEST OF A RESULT (section note above): 64 lowercase hex digits over `fields` (a function call's RESULT
    fields, and the verify's scalar fields beside them) in name order, under `name`, less the notice fields. The
    members view the fields' bytes in place: `fields` stays alive and unchanged until this returns."""
    var order = List[Int]()
    for i in range(len(fields)):  # small-loop(a result's fields: a handful, once per digest)
        # (the where-it-ran word is written by a GPU library only: hashed, a GPU digest could not equal the CPU one)
        if (fields[i].name == RESULT_NOTICES or fields[i].name == RESULT_NOTICE_CATEGORIES
                or fields[i].name == RESULT_RAN_ON_CPU):
            continue
        var at = len(order)
        order.append(i)
        while at > 0 and fields[i].name < fields[order[at - 1]].name:  # small-loop(one insertion)
            order[at] = order[at - 1]
            at -= 1
        order[at] = i
    var members = List[NativeArchiveMember]()
    for k in range(len(order)):  # small-loop(the hashed fields, in name order)
        members.append(_result_member(fields[order[k]]))
    var digest = fitted_digest_hex(name, members)
    _ = len(fields)  # the members view the fields' bytes: alive past the hash (AGENTS.md part 6)
    return digest^
