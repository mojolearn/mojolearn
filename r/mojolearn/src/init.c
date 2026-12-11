/* SPDX-License-Identifier: Apache-2.0
 * The package's native routines, registered so R finds them by symbol (NAMESPACE: useDynLib with
 * .registration = TRUE, .fixes = "C_": R calls them as C_ml_*). No dynamic lookup. The entry points are GENERIC
 * (src/mojolearn_glue.c): no routine names an estimator. */
#include <stdlib.h>
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>

SEXP ml_abi_check(SEXP);
SEXP ml_new_named(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP ml_new_block(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP ml_new_framework(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP ml_notices(SEXP);
SEXP ml_function_find(SEXP);
SEXP ml_function_call(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP ml_text_protocol(SEXP, SEXP, SEXP);
SEXP ml_method(SEXP, SEXP);
SEXP ml_method_outputs(SEXP, SEXP);
SEXP ml_fit(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP ml_call(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP ml_call_named(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP ml_call_rich(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP ml_attribute(SEXP, SEXP);
SEXP ml_present(SEXP, SEXP);
SEXP ml_get_params(SEXP, SEXP);
SEXP ml_attribute_result(SEXP, SEXP);
SEXP ml_attribute_raw(SEXP, SEXP, SEXP);
SEXP ml_adopt_state(SEXP, SEXP, SEXP);
SEXP ml_attribute_states(SEXP, SEXP);
SEXP ml_name_state(SEXP, SEXP);
SEXP ml_state_word(SEXP);
SEXP ml_clone(SEXP);
SEXP ml_set_params(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP ml_get_param(SEXP, SEXP);
SEXP ml_model_save(SEXP);
SEXP ml_model_load(SEXP, SEXP, SEXP);
SEXP ml_model_format(SEXP);
SEXP ml_shape(SEXP);
SEXP ml_save(SEXP);
SEXP ml_restore(SEXP, SEXP);
SEXP ml_is_live(SEXP);
SEXP ml_free(SEXP);
SEXP ml_column(void);
SEXP ml_digest(SEXP);
SEXP ml_training_digest(SEXP);
SEXP ml_used(SEXP);
SEXP ml_class(SEXP);
SEXP ml_verify(SEXP, SEXP);
SEXP ml_set_attribute(SEXP, SEXP, SEXP);

static const R_CallMethodDef call_methods[] = {
    {"ml_abi_check", (DL_FUNC)&ml_abi_check, 1},
    {"ml_new_named", (DL_FUNC)&ml_new_named, 9},
    {"ml_new_block", (DL_FUNC)&ml_new_block, 12},
    {"ml_new_framework", (DL_FUNC)&ml_new_framework, 10},
    {"ml_notices", (DL_FUNC)&ml_notices, 1},
    {"ml_function_find", (DL_FUNC)&ml_function_find, 1},
    {"ml_function_call", (DL_FUNC)&ml_function_call, 13},
    {"ml_text_protocol", (DL_FUNC)&ml_text_protocol, 3},
    {"ml_method", (DL_FUNC)&ml_method, 2},
    {"ml_method_outputs", (DL_FUNC)&ml_method_outputs, 2},
    {"ml_fit", (DL_FUNC)&ml_fit, 7},
    {"ml_call", (DL_FUNC)&ml_call, 8},
    {"ml_call_named", (DL_FUNC)&ml_call_named, 11},
    {"ml_call_rich", (DL_FUNC)&ml_call_rich, 13},
    {"ml_attribute", (DL_FUNC)&ml_attribute, 2},
    {"ml_present", (DL_FUNC)&ml_present, 2},
    {"ml_get_params", (DL_FUNC)&ml_get_params, 2},
    {"ml_attribute_result", (DL_FUNC)&ml_attribute_result, 2},
    {"ml_attribute_raw", (DL_FUNC)&ml_attribute_raw, 3},
    {"ml_adopt_state", (DL_FUNC)&ml_adopt_state, 3},
    {"ml_attribute_states", (DL_FUNC)&ml_attribute_states, 2},
    {"ml_name_state", (DL_FUNC)&ml_name_state, 2},
    {"ml_state_word", (DL_FUNC)&ml_state_word, 1},
    {"ml_clone", (DL_FUNC)&ml_clone, 1},
    {"ml_set_params", (DL_FUNC)&ml_set_params, 9},
    {"ml_get_param", (DL_FUNC)&ml_get_param, 2},
    {"ml_model_save", (DL_FUNC)&ml_model_save, 1},
    {"ml_model_load", (DL_FUNC)&ml_model_load, 3},
    {"ml_model_format", (DL_FUNC)&ml_model_format, 1},
    {"ml_shape", (DL_FUNC)&ml_shape, 1},
    {"ml_save", (DL_FUNC)&ml_save, 1},
    {"ml_restore", (DL_FUNC)&ml_restore, 2},
    {"ml_is_live", (DL_FUNC)&ml_is_live, 1},
    {"ml_free", (DL_FUNC)&ml_free, 1},
    {"ml_column", (DL_FUNC)&ml_column, 0},
    {"ml_digest", (DL_FUNC)&ml_digest, 1},
    {"ml_training_digest", (DL_FUNC)&ml_training_digest, 1},
    {"ml_used", (DL_FUNC)&ml_used, 1},
    {"ml_class", (DL_FUNC)&ml_class, 1},
    {"ml_verify", (DL_FUNC)&ml_verify, 2},
    {"ml_set_attribute", (DL_FUNC)&ml_set_attribute, 3},
    {NULL, NULL, 0}};

void R_init_mojolearn(DllInfo *dll) {
    R_registerRoutines(dll, NULL, call_methods, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
    R_forceSymbols(dll, TRUE);
}
