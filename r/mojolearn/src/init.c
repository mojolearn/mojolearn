/* SPDX-License-Identifier: Apache-2.0
 * The package's native routines, registered so R finds them by symbol (NAMESPACE: useDynLib with
 * .registration = TRUE, .fixes = "C_": R calls them as C_ml_*). No dynamic lookup. */
#include <stdlib.h>
#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>

SEXP ml_scaler_fit(SEXP, SEXP, SEXP);
SEXP ml_transform(SEXP, SEXP);
SEXP ml_predict(SEXP, SEXP);
SEXP ml_kmeans_fit(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP ml_kmeans_centers(SEXP);
SEXP ml_linear_fit(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP ml_linear_coef(SEXP);
SEXP ml_forest_fit(SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP, SEXP);
SEXP ml_is_live(SEXP);
SEXP ml_free(SEXP);
SEXP ml_shape(SEXP);
SEXP ml_save(SEXP);
SEXP ml_restore(SEXP, SEXP, SEXP, SEXP);
SEXP ml_abi_check(void);

static const R_CallMethodDef call_methods[] = {
    {"ml_scaler_fit", (DL_FUNC)&ml_scaler_fit, 3},
    {"ml_transform", (DL_FUNC)&ml_transform, 2},
    {"ml_predict", (DL_FUNC)&ml_predict, 2},
    {"ml_kmeans_fit", (DL_FUNC)&ml_kmeans_fit, 9},
    {"ml_kmeans_centers", (DL_FUNC)&ml_kmeans_centers, 1},
    {"ml_linear_fit", (DL_FUNC)&ml_linear_fit, 6},
    {"ml_linear_coef", (DL_FUNC)&ml_linear_coef, 1},
    {"ml_forest_fit", (DL_FUNC)&ml_forest_fit, 14},
    {"ml_is_live", (DL_FUNC)&ml_is_live, 1},
    {"ml_free", (DL_FUNC)&ml_free, 1},
    {"ml_shape", (DL_FUNC)&ml_shape, 1},
    {"ml_save", (DL_FUNC)&ml_save, 1},
    {"ml_restore", (DL_FUNC)&ml_restore, 4},
    {"ml_abi_check", (DL_FUNC)&ml_abi_check, 0},
    {NULL, NULL, 0}};

void R_init_mojolearn(DllInfo *dll) {
    R_registerRoutines(dll, NULL, call_methods, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);
    R_forceSymbols(dll, TRUE);
}
