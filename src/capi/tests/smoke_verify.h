/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/smoke_verify.h: THE CORE VERIFY through C (lane CORE-VERIFY, ABI 12), included by capi_smoke.c after its
 * helpers (OK / CHECK / REFUSED / EXPECT_TEXT / last_error / column_device / column_vendor / column_mode). Part
 * "verify". THE DECIDING TEST of the lane: this part passes on the CPU library, with the tamper run reporting DIFFERS.
 *
 *   EVERY LANE (mojolearn_verify_run(MOJOLEARN_VERIFY_ALL, 0)): one report row per lane, in lane order, its name equal to
 *     mojolearn_verify_name's; NO LANE DIFFERS and NO LANE IS REFUSED; an OWED lane reports its digest (64 hex digits) and
 *     no reference; a MATCHED lane's digest equals its reference; NOT_ON_COLUMN only for a GPU-only lane on the CPU
 *     and a float64 lane on the Apple GPU column (no float64 there).
 *     Each row is printed in the form tools/ops/gen_verify_table.py --record reads:
 *       capi_smoke: verify column device <d> vendor <v> mode <m> schema <hash>
 *       capi_smoke: verify lane <name> kind <k> outcome <word> digest <hex|-> expected <hex|->
 *   THE C PATH (lane w101-verify-c-path): every lane the run reports with a digest (the whole run's rows, or the cells
 *     of a units run's answer) whose generic conformance case this runner replays is fitted again THROUGH THE C
 *     FUNCTIONS (mojolearn_estimator_new_named, mojolearn_member_fit, mojolearn_member_digest) and must give the core's
 *     digest on this column, in every mode; printed as
 *       capi_smoke: verify C path: <N> lanes equal, <M> differ, <K> not replayable through C (...)
 *     (tools/ops/verdict_table.py fails the verify smoke row on M > 0).
 *   THE SAME BITS TWICE: one lane run alone gives the digest the whole run gave it (the parallel split decides nothing).
 *   IT CAN FAIL: MinMaxScaler with MOJOLEARN_VERIFY_FLAG_TAMPER (its fixture's X[0] one ULP away: data_min_ moves) reports
 *     DIFFERS; the same lane without the flag does not.
 *   REFUSALS: an unknown lane name (mojolearn_verify_find), a lane outside 0 .. count - 1 (mojolearn_verify_name and _run),
 *     an unknown flag, NULL results; a fast library refuses the run in its words.
 *   COVERAGE (mojolearn_verify_coverage): one row per estimator and function of the library; the four counts printed
 *     (with a lane, a fixture, a digest, a reference) and every row without a lane printed with its reason.
 *   THE DIGEST OF A RESULT (mojolearn_result_digest): 64 hex digits for the report itself, the same twice, refused for a
 *     NULL name and a freed handle.
 */
#ifndef MOJOLEARN_SMOKE_VERIFY_H
#define MOJOLEARN_SMOKE_VERIFY_H

#include <stdlib.h>
#include <string.h>

#ifndef _WIN32
/* (rt2) POSIX setenv / unsetenv, declared here: the smoke builds with -std=c11, under which glibc's <stdlib.h> does
   not declare them (no _POSIX_C_SOURCE); the same prototypes as POSIX's, so a header that does declare them agrees */
extern int setenv(const char *name, const char *value, int overwrite);
extern int unsetenv(const char *name);
#endif

/* a TEXT field of a RESULT: its NUL-ended values back to back, malloc'd (free it), *bytes its byte count, *count its
   value count; NULL when refused */
static char *verify_text(int64_t result, const char *name, int64_t *count, int64_t *bytes) {
    int64_t rows = 0, cols = 0, dtype = -1;
    *count = *bytes = 0;
    if (mojolearn_result_get(result, name, NULL, 0, -1, &rows, &cols, &dtype) != 0) return NULL;
    CHECK(dtype == MOJOLEARN_DTYPE_TEXT, "verify report field %s: dtype %lld, expected TEXT", name, (long long)dtype);
    char *buf = malloc((size_t)(cols > 0 ? cols : 1));
    if (buf == NULL) return NULL;
    if (mojolearn_result_get(result, name, buf, cols, -1, &rows, &cols, &dtype) != 0) {
        free(buf);
        return NULL;
    }
    *count = rows;
    *bytes = cols;
    return buf;
}

/* value i of a TEXT field read by verify_text (its i-th NUL-ended value), "" past the end */
static const char *verify_text_at(const char *buf, int64_t bytes, int64_t i) {
    int64_t at = 0;
    for (int64_t k = 0; k < i && at < bytes; k++) at += (int64_t)strlen(buf + at) + 1;
    return at < bytes ? buf + at : "";
}

/* an int64 field of a RESULT, malloc'd (free it); *count its element count; NULL when refused */
static int64_t *verify_ints(int64_t result, const char *name, int64_t *count) {
    int64_t rows = 0, cols = 0, dtype = -1;
    *count = 0;
    if (mojolearn_result_get(result, name, NULL, 0, -1, &rows, &cols, &dtype) != 0) return NULL;
    int64_t n = rows * (cols > 0 ? cols : 1);
    int64_t *buf = malloc(sizeof(int64_t) * (size_t)(n > 0 ? n : 1));
    if (buf == NULL) return NULL;
    if (mojolearn_result_get(result, name, buf, (int64_t)sizeof(int64_t) * n, MOJOLEARN_DTYPE_I64, &rows, &cols,
                             &dtype) != 0) {
        free(buf);
        return NULL;
    }
    *count = n;
    return buf;
}

static const char *verify_outcome_word(int64_t outcome) {
    switch (outcome) {
    case MOJOLEARN_VERIFY_OUTCOME_MATCHED: return "matched";
    case MOJOLEARN_VERIFY_OUTCOME_DIFFERS: return "differs";
    case MOJOLEARN_VERIFY_OUTCOME_OWED: return "owed";
    case MOJOLEARN_VERIFY_OUTCOME_REFUSED: return "refused";
    case MOJOLEARN_VERIFY_OUTCOME_NOT_ON_COLUMN: return "not_on_column";
    case MOJOLEARN_VERIFY_OUTCOME_UNSTABLE: return "unstable";
    default: return "unknown";
    }
}

/* a verify report read whole: one row per lane run */
typedef struct {
    int64_t n;
    char *lane, *digest, *expected, *text;
    int64_t lane_bytes, digest_bytes, expected_bytes, text_bytes;
    int64_t *kind, *outcome;
    /* lane fixtures-fast round 2: each lane's wall time in nanoseconds (field "ns"; NULL from a library without it) */
    int64_t *ns;
    int64_t n_ns;
} verify_report;

static int verify_report_read(int64_t result, verify_report *r) {
    int64_t n_lane = 0, n_kind = 0, n_outcome = 0, n_digest = 0, n_expected = 0, n_text = 0;
    memset(r, 0, sizeof *r);
    r->lane = verify_text(result, "lane", &n_lane, &r->lane_bytes);
    r->kind = verify_ints(result, "kind", &n_kind);
    r->outcome = verify_ints(result, "outcome", &n_outcome);
    r->digest = verify_text(result, "digest", &n_digest, &r->digest_bytes);
    r->expected = verify_text(result, "expected", &n_expected, &r->expected_bytes);
    r->text = verify_text(result, "text", &n_text, &r->text_bytes);
    int whole = r->lane && r->kind && r->outcome && r->digest && r->expected && r->text;
    CHECK(whole, "the verify report lacks a field (lane, kind, outcome, digest, expected, text): %s", last_error());
    CHECK(n_lane == n_kind && n_kind == n_outcome && n_outcome == n_digest && n_digest == n_expected
          && n_expected == n_text, "the verify report's fields have %lld %lld %lld %lld %lld %lld rows",
          (long long)n_lane, (long long)n_kind, (long long)n_outcome, (long long)n_digest, (long long)n_expected,
          (long long)n_text);
    r->n = n_lane;
    /* the lanes' times: optional (a report without the field prints no times); never part of a verdict */
    r->ns = verify_ints(result, "ns", &r->n_ns);
    if (r->ns != NULL && r->n_ns != n_lane) {
        free(r->ns);
        r->ns = NULL;
    }
    return whole;
}

/* lane i's wall time in milliseconds, -1 when the report has none */
static double verify_ms(const verify_report *r, int64_t i) {
    return (r->ns != NULL && i < r->n_ns) ? (double)r->ns[i] / 1.0e6 : -1.0;
}

static void verify_report_free(verify_report *r) {
    free(r->lane);
    free(r->digest);
    free(r->expected);
    free(r->text);
    free(r->kind);
    free(r->outcome);
    free(r->ns);
}

/* one lane run alone (flags 0 or TAMPER): its outcome and digest (65 bytes); 1 when the run answered one row */
static int verify_one(int64_t lane, int64_t flags, int64_t *outcome, char *digest, char *text, size_t text_cap) {
    int64_t result = 0;
    *outcome = -1;
    digest[0] = text[0] = '\0';
    OK(mojolearn_verify_run(lane, flags, &result));
    if (result == 0) return 0;
    verify_report r;
    int got = verify_report_read(result, &r) && r.n == 1;
    CHECK(r.n == 1, "a one-lane verify run answered %lld rows", (long long)r.n);
    if (got) {
        *outcome = r.outcome[0];
        strncpy(digest, verify_text_at(r.digest, r.digest_bytes, 0), 64);
        digest[64] = '\0';
        strncpy(text, verify_text_at(r.text, r.text_bytes, 0), text_cap - 1);
        text[text_cap - 1] = '\0';
    }
    verify_report_free(&r);
    OK(mojolearn_result_free(result));
    return got;
}

/* ---- lane w101-verify-c-path: THE C PATH (Andrew, 2026-12-14: "are we verifying in the FIRST MOJO or the C?").
 *
 * The verify runs INSIDE the core: an estimator lane is made by name and fitted through the core steps the C entries
 * call (core/verify_run.mojo `_fixture_fit`: a MemberCall built from the fixture, `member_state_fit`), never through the
 * C argument decoding of capi/mojolearn_core_capi.mojo (mojolearn_estimator_new_named's `_c_named`; mojolearn_member_fit
 * -> `_call_named_body`: `_bad_matrix`, `_c_named`, `_take_classes`, `_take_feature_names`, `_x_view` / `_y_view` /
 * `_w_view`, `_x_vector`, `_strided_in`, `member_call_exog`, `member_call_columns`, `_classes_word`, the column forward;
 * mojolearn_member_digest's lock and copy). So every lane the verify reports with a digest whose input the C path can
 * build is REPLAYED HERE THROUGH THE C FUNCTIONS, as any adapter calls them, and must give THE SAME DIGEST on this
 * column: one run against itself (same code, same device, same version; no reference, nothing recorded), so a
 * difference is a FAILURE in every mode, strict or not. A lane the C path cannot build is counted with its reason:
 *   function   a function lane: its cases are replayed by function_smoke.c, a separate program, not by this runner
 *   own        an estimator's own verify lane (its schema's `conformance_verify`: makes, calls, nested estimators,
 *              its own arrays; skip kinds spec, nested, own_smoke) or a lane of core/schema/verify_lanes.json: no
 *              generic case of the lane's name for the C path to replay
 * The replay is the generic case exactly as verify fits it: `case_fit_of` / `case_fit_call` (construct values, fit
 * keywords, before_fit), plus the two rules core/verify_run.mojo adds to the case (`_fixture_y_codes`: a classifier
 * whose fit's schema y is generic takes the class codes, a non-classifier ensemble whose schema says codes takes the
 * float y; and a two-column Y_PAIRS y marked MOJOLEARN_LAYOUT_Y_MATRIX, as an adapter marks a 2-D y). Cost: one
 * construction, one fit on the case's few rows, one digest and one free per replayed lane, on the calling thread
 * (this runner has no pool; the lanes' fits are tiny: about one devices_case pass, which fits each case twice). */
typedef struct {
    int64_t equal, differ, function, own;
} verify_c_count;

/* the conformance case the C path replays for verify lane `lane` of `kind`, or NULL with the reason's word in *why */
static const mojolearn_conformance_case *verify_c_case(const char *lane, int64_t kind, const char **why) {
    *why = NULL;
    if (kind != MOJOLEARN_VERIFY_KIND_ESTIMATOR) {
        *why = "function";
        return NULL;
    }
    const mojolearn_conformance_case *k = case_of_estimator(lane);
    /* (gen_verify_table.py estimator_lanes: an entry with its own "verify" lane is always one of these skip kinds,
       and a generic lane needs the case's digest; a gpu-only case on the CPU column reports no digest) */
    if (k == NULL || case_refused_by_name(k) || case_spec_only(k) || case_nested_only(k) || case_gpu_only_here(k) ||
        !k->digest) {
        *why = "own";
        return NULL;
    }
    return k;
}

/* the digest of case `k` replayed through the C functions (65 bytes into text): 1, or 0 with the C library's words in
   why (a construction, fit or digest the C path refused) */
static int verify_c_digest(const mojolearn_conformance_case *k, char *text, char *why, size_t why_cap) {
    int64_t family = -1, state = 0, mask = 0, inputs = 0, length = 0;
    text[0] = why[0] = '\0';
    case_named v;
    case_values(k, NULL, 0, 0.0, 0, NULL, &v);
    if (case_new(k, &v, &family, &state) != 0 || state == 0) {
        snprintf(why, why_cap, "mojolearn_estimator_new_named: %s", last_error());
        return 0;
    }
    case_fit fit = case_fit_of(k);
    int got = mojolearn_member_capabilities(family, state, &mask, NULL, NULL) == 0 &&
              mojolearn_estimator_method(k->estimator, "fit", 0, NULL, 0, NULL, NULL, NULL, &inputs, NULL, NULL, NULL,
                                         NULL) == 0;
    if (!got) snprintf(why, why_cap, "the capabilities or the fit's inputs: %s", last_error());
    /* core/verify_run.mojo `_fixture_fit`: the y the verify gives (its pointer, dtype and classes; the shape rules of
       case_fit_of are the verify's too); a Y_COLUMN or Y_PAIRS fit form sets its own y */
    int own_y = 1;
#ifdef MOJOLEARN_CONFORMANCE_FIT_Y_PAIRS
    own_y = k->fit_form != MOJOLEARN_CONFORMANCE_FIT_Y_COLUMN && k->fit_form != MOJOLEARN_CONFORMANCE_FIT_Y_PAIRS;
    if (k->fit_form == MOJOLEARN_CONFORMANCE_FIT_Y_PAIRS) fit.y_dtype |= MOJOLEARN_LAYOUT_Y_MATRIX;
#endif
    int classifier = (mask & MOJOLEARN_CAN_CLASSIFIER) != 0, codes = (inputs & MOJOLEARN_INPUT_Y_CODES) != 0;
    if (got && own_y && !codes && (inputs & MOJOLEARN_INPUT_Y) && classifier && fit.f->y_codes != NULL) {
        fit.y = fit.f->y_codes;
        fit.y_dtype = MOJOLEARN_DTYPE_I32;
        fit.classes = fit.f->classes;
    } else if (got && own_y && codes && family == MOJOLEARN_FAMILY_ENSEMBLE && !classifier) {
        fit.y = fit.f->y;
        fit.y_dtype = MOJOLEARN_DTYPE_F32;
        fit.classes = 0;
    }
    if (got && case_fit_call(family, state, &fit, 0, NULL, NULL, NULL) != 0) {
        got = 0;
        snprintf(why, why_cap, "mojolearn_member_fit: %s", last_error());
    }
    if (got && (mojolearn_member_digest(family, state, text, 65, &length) != 0 || !is_hex64(text, length))) {
        got = 0;
        snprintf(why, why_cap, "mojolearn_member_digest: %s", last_error());
    }
    if (!got) text[0] = '\0';
    OK(mojolearn_member_free(family, state));
    return got;
}

/* one lane the verify reported: its digest through the C functions against the core's (a lane without a 64-digit
   digest, refused or not on this column, reports nothing to compare: skipped) */
static void verify_c_lane(const char *lane, int64_t kind, const char *digest, verify_c_count *n) {
    if (!is_hex64(digest, (int64_t)strlen(digest))) return;
    const char *why = NULL;
    const mojolearn_conformance_case *k = verify_c_case(lane, kind, &why);
    if (k == NULL) {
        if (!strcmp(why, "function"))
            n->function++;
        else
            n->own++;
        return;
    }
    char c_digest[65], words[512];
    if (verify_c_digest(k, c_digest, words, sizeof words) && !strcmp(c_digest, digest)) {
        n->equal++;
        return;
    }
    n->differ++;
    CHECK(0, "verify lane %s: the C interface gives %s, the core gave %s%s%s%s", lane, c_digest[0] ? c_digest : "-",
          digest, words[0] ? " (" : "", words, words[0] ? ")" : "");
}

/* the count line tools/ops/verdict_table.py reads (_C_VERIFY_C_PATH): "M differ" fails the verify smoke row */
static void verify_c_report(const verify_c_count *n) {
    printf("capi_smoke: verify C path: %lld lanes equal, %lld differ, %lld not replayable through C (%lld function "
           "lanes: function_smoke.c replays the function cases; %lld own lanes: no generic case of the lane's name)\n",
           (long long)n->equal, (long long)n->differ, (long long)(n->function + n->own), (long long)n->function,
           (long long)n->own);
}

/* the lanes of a verify answer's report (core/verify_documents.mojo `evidence_document`: "cells", each an object with
   "lane", "kind", "outcome", "digest", ... in that order, written by core/native_json_value.mojo `json_write` as
   `"key": value`), each replayed by verify_c_lane. A quote inside a JSON string is escaped (\"), so the patterns below
   match only the keys of the cells (the printed lines and the selection's "lanes" list hold none of them) */
static void verify_c_cells(const char *text, verify_c_count *n) {
    static const char LANE[] = "\"lane\": \"", KIND[] = "\"kind\": ", DIGEST[] = "\"digest\": \"";
    const char *at = text;
    while ((at = strstr(at, LANE)) != NULL) {
        at += sizeof LANE - 1;
        const char *end = strchr(at, '"');
        if (end == NULL) break;
        char lane[512];
        size_t len = (size_t)(end - at) < sizeof lane - 1 ? (size_t)(end - at) : sizeof lane - 1;
        memcpy(lane, at, len);
        lane[len] = '\0';
        const char *next = strstr(end, LANE);
        const char *k = strstr(end, KIND), *d = strstr(end, DIGEST);
        int64_t kind = (k != NULL && (next == NULL || k < next)) ? (int64_t)strtoll(k + sizeof KIND - 1, NULL, 10) : -1;
        char digest[65] = "";
        if (d != NULL && (next == NULL || d < next)) {
            d += sizeof DIGEST - 1;
            size_t m = 0;
            while (m < 64 && d[m] != '\0' && d[m] != '"') {
                digest[m] = d[m];
                m++;
            }
            digest[m] = '\0';
            if (d[m] != '"') digest[0] = '\0';  /* longer than 64 digits, or cut: no digest to compare */
        }
        CHECK(kind == MOJOLEARN_VERIFY_KIND_ESTIMATOR || kind == MOJOLEARN_VERIFY_KIND_FUNCTION,
              "the verify answer's cell %s has no kind", lane);
        verify_c_lane(lane, kind, digest, n);
        at = end;
    }
}

/* lane w6-core: THE STRICT WORD. MOJOLEARN_VERIFY_STRICT=1 (set by the release run, tools/ops/capi_release_build_job.sh,
   and the verify smoke, tools/ops/wheel_verify_smoke.sh) makes a lane that DIFFERS from its reference a FAIL; without
   it (a development round) such a lane is RECORD OWED. Read once per call of a verify part. */
static int verify_strict(void) {
    const char *word = getenv("MOJOLEARN_VERIFY_STRICT");
    return word != NULL && word[0] == '1' && word[1] == '\0';
}

static void verify_every_lane(void) {
    int64_t count = mojolearn_verify_count();
    CHECK(count > 0, "mojolearn_verify_count answered %lld lanes", (long long)count);
    printf("capi_smoke: verify column device %lld vendor %lld mode %lld schema %lld\n", (long long)column_device,
           (long long)column_vendor, (long long)column_mode, (long long)mojolearn_core_schema_hash());
    /* (rt-classical) CAPI_SMOKE_VERIFY_EACH=1: every lane run alone first, its name printed and flushed before it
       runs, so a crash of the whole run (cfcc7709c5: a segfault right after this line, the lanes run in parallel)
       names its lane */
    const char *each = getenv("CAPI_SMOKE_VERIFY_EACH");
    if (each && each[0] == '1') {
        for (int64_t i = 0; i < count; i++) {
            char name[512];
            int64_t length = 0, kind = -1, outcome = -1;
            char digest[65], text[512];
            if (mojolearn_verify_name(i, name, (int64_t)sizeof name, &length, &kind) != 0) snprintf(name, sizeof name, "?");
            printf("capi_smoke: verify alone %lld %s\n", (long long)i, name);
            fflush(stdout);
            verify_one(i, 0, &outcome, digest, text, sizeof text);
        }
    }
    int64_t result = 0;
    /* (rt2) the core's trace of the parallel run (core/core_verify.mojo `_trace_lane`): each lane's phase (pool
       construct, pool fit and digest, serial) printed and flushed before it runs, so the segfault inside this one call
       (cfcc7709c5, ab258b816e) names its lane and phase; read once per run, off again after it */
#ifndef _WIN32
    setenv("MOJOLEARN_VERIFY_TRACE", "1", 1);
#endif
    fflush(stdout);
    OK(mojolearn_verify_run(MOJOLEARN_VERIFY_ALL, 0, &result));
#ifndef _WIN32
    unsetenv("MOJOLEARN_VERIFY_TRACE");
#endif
    if (result == 0) return;
    verify_report r;
    if (!verify_report_read(result, &r)) {
        verify_report_free(&r);
        OK(mojolearn_result_free(result));
        return;
    }
    CHECK(r.n == count, "the verify report has %lld rows for %lld lanes", (long long)r.n, (long long)count);
    int64_t tally[5] = {0, 0, 0, 0, 0};
    double total_ms = 0.0, slowest_ms = -1.0;
    int64_t slowest = -1;
    for (int64_t i = 0; i < r.n; i++) {
        const char *lane = verify_text_at(r.lane, r.lane_bytes, i);
        const char *digest = verify_text_at(r.digest, r.digest_bytes, i);
        const char *expected = verify_text_at(r.expected, r.expected_bytes, i);
        const char *text = verify_text_at(r.text, r.text_bytes, i);
        int64_t outcome = r.outcome[i];
        if (outcome >= 0 && outcome < 5) tally[outcome]++;
        /* the row's name and kind are the lane's (mojolearn_verify_name) */
        char name[512];
        int64_t length = 0, kind = -1;
        OK(mojolearn_verify_name(i, name, (int64_t)sizeof name, &length, &kind));
        CHECK(!strcmp(name, lane) && kind == r.kind[i], "report row %lld names %s (kind %lld), lane %lld is %s (kind "
              "%lld)", (long long)i, lane, (long long)r.kind[i], (long long)i, name, (long long)kind);
        /* lane fixtures-fast round 2: " ms <t>" after the fields gen_verify_table.py --record reads (its pattern is
           unanchored at the end); tools/ops/verify_fixture_cost.py --times ranks the lanes by it */
        double ms = verify_ms(&r, i);
        if (ms >= 0.0) {
            total_ms += ms;
            if (ms > slowest_ms) {
                slowest_ms = ms;
                slowest = i;
            }
            printf("capi_smoke: verify lane %s kind %lld outcome %s digest %s expected %s ms %.3f\n", lane,
                   (long long)r.kind[i], verify_outcome_word(outcome), digest[0] ? digest : "-",
                   expected[0] ? expected : "-", ms);
        } else {
            printf("capi_smoke: verify lane %s kind %lld outcome %s digest %s expected %s\n", lane, (long long)r.kind[i],
                   verify_outcome_word(outcome), digest[0] ? digest : "-", expected[0] ? expected : "-");
        }
        /* lane w6-core (AGENTS.md "RELEASE-ONLY WORK": a stale reference in a round is RECORD OWED, never a red): a lane
           that DIFFERS fails the part only under MOJOLEARN_VERIFY_STRICT=1 (the release run and the verify smoke set it;
           the Lean "verify and coverage" test reads the same word); otherwise it is counted and named as record owed
           below. The verify can still fail in every mode: verify_tamper's digest move, the twice-run and the
           alone-vs-whole checks are not relaxed. Was: every DIFFERS a FAIL, 221 stale lanes red in every round. */
        if (verify_strict())
            CHECK(outcome != MOJOLEARN_VERIFY_OUTCOME_DIFFERS, "verify lane %s DIFFERS: digest %s, reference %s", lane,
                  digest, expected);
        CHECK(outcome != MOJOLEARN_VERIFY_OUTCOME_REFUSED, "verify lane %s was refused: %s", lane, text);
        if (outcome == MOJOLEARN_VERIFY_OUTCOME_MATCHED || outcome == MOJOLEARN_VERIFY_OUTCOME_OWED)
            CHECK(is_hex64(digest, (int64_t)strlen(digest)), "verify lane %s: digest '%s' is not 64 hex digits", lane,
                  digest);
        if (outcome == MOJOLEARN_VERIFY_OUTCOME_MATCHED)
            CHECK(!strcmp(digest, expected), "verify lane %s MATCHED with digest %s and reference %s", lane, digest,
                  expected);
        if (outcome == MOJOLEARN_VERIFY_OUTCOME_OWED)
            CHECK(expected[0] == '\0', "verify lane %s OWED with a reference %s", lane, expected);
        /* genfix5: a GPU-only lane is NOT_ON_COLUMN on the CPU column; a float64 lane (VerifyLane.float64, Sequential
         * converted by to(dtype='float64')) on the Apple GPU column, which has no float64 */
        if (outcome == MOJOLEARN_VERIFY_OUTCOME_NOT_ON_COLUMN)
            CHECK(column_device == MOJOLEARN_DEVICE_CPU || column_vendor == MOJOLEARN_VENDOR_METAL,
                  "verify lane %s NOT_ON_COLUMN on a CUDA / HIP column", lane);
    }
    printf("capi_smoke: verify %lld lanes: %lld matched, %lld differ, %lld owed, %lld refused, %lld not on this column\n",
           (long long)r.n, (long long)tally[0], (long long)tally[1], (long long)tally[2], (long long)tally[3],
           (long long)tally[4]);
    if (slowest >= 0)
        printf("capi_smoke: verify time %.3f ms over %lld lanes (each lane's own clock; the parallel run's wall time is "
               "less), slowest %s %.3f ms\n", total_ms, (long long)r.n, verify_text_at(r.lane, r.lane_bytes, slowest),
               slowest_ms);
    /* lane AUDIT-VERIFY: OWED never reads as a pass. The part does not fail on it (a missing reference in a round is
       RECORD OWED, never a red: AGENTS.md "RELEASE-ONLY WORK"), and it says in words that those lanes were not verified */
    if (tally[2] > 0)
        printf("capi_smoke: verify NOT VERIFIED: %lld of %lld lanes OWED (no reference recorded; "
               "tools/ops/gen_verify_table.py --record): only matched is a pass\n", (long long)tally[2], (long long)r.n);
    if (tally[1] > 0 && !verify_strict())
        printf("capi_smoke: verify RECORD OWED: %lld of %lld lanes DIFFER from a stale reference (not a pass; "
               "MOJOLEARN_VERIFY_STRICT=1, the release run's and the verify smoke's word, fails on them)\n",
               (long long)tally[1], (long long)r.n);
    /* lane w101-verify-c-path: every lane with a digest replayed through the C functions (THE C PATH above) */
    verify_c_count c_path = {0, 0, 0, 0};
    for (int64_t i = 0; i < r.n; i++)
        verify_c_lane(verify_text_at(r.lane, r.lane_bytes, i), r.kind[i], verify_text_at(r.digest, r.digest_bytes, i),
                      &c_path);
    verify_c_report(&c_path);
    /* the same bits alone: the first estimator lane and the last lane, each run by itself */
    int64_t probes[2] = {0, r.n - 1};
    for (int p = 0; p < 2 && r.n > 0; p++) {
        int64_t i = probes[p], outcome = -1;
        char digest[65], text[512];
        if (verify_one(i, 0, &outcome, digest, text, sizeof text) && digest[0])
            CHECK(!strcmp(digest, verify_text_at(r.digest, r.digest_bytes, i)),
                  "verify lane %s alone gave %s, in the whole run %s", verify_text_at(r.lane, r.lane_bytes, i), digest,
                  verify_text_at(r.digest, r.digest_bytes, i));
    }
    /* THE DIGEST OF A RESULT, on the report itself: 64 hex digits, the same twice */
    char d1[65], d2[65];
    int64_t l1 = 0, l2 = 0;
    OK(mojolearn_result_digest(result, "verify.report", d1, 65, &l1));
    OK(mojolearn_result_digest(result, "verify.report", d2, 65, &l2));
    CHECK(l1 == 64 && is_hex64(d1, l1) && !strcmp(d1, d2), "mojolearn_result_digest of the report: '%s' then '%s'", d1,
          d2);
    REFUSED(mojolearn_result_digest(result, NULL, d1, 65, &l1), "mojolearn_result_digest with a NULL name");
    verify_report_free(&r);
    OK(mojolearn_result_free(result));
    REFUSED(mojolearn_result_digest(result, "verify.report", d1, 65, &l1), "mojolearn_result_digest of a freed RESULT");
}

static void verify_tamper(void) {
    int64_t lane = -1, outcome = -1, again = -1, plain = -1;
    char digest[65], second[65], tampered[65], text[512];
    OK(mojolearn_verify_find(MOJOLEARN_EST_MINMAXSCALER, &lane));
    if (lane < 0) return;
    /* rt4 (2026-12-08): the untampered lane is compared with a second RUN of this library, never with the stored
       reference: references move whenever bits change (AGENTS.md "Bits and verify references change freely"), and a
       stale reference is RECORD OWED, not a red. Two runs give one digest; the outcome is not REFUSED. */
    if (!verify_one(lane, 0, &plain, digest, text, sizeof text)) return;
    CHECK(plain != MOJOLEARN_VERIFY_OUTCOME_REFUSED && is_hex64(digest, (int64_t)strlen(digest)),
          "MinMaxScaler's lane without a tamper: %s digest '%s' (%s)", verify_outcome_word(plain), digest, text);
    if (verify_one(lane, 0, &again, second, text, sizeof text))
        CHECK(!strcmp(digest, second), "MinMaxScaler's lane run twice: %s then %s", digest, second);
    /* one ULP of X[0] (the column minimum -0.25 moves): the digest moves; DIFFERS wherever the untampered run MATCHED */
    if (verify_one(lane, MOJOLEARN_VERIFY_FLAG_TAMPER, &outcome, tampered, text, sizeof text)) {
        CHECK(strcmp(tampered, digest) != 0, "MinMaxScaler's lane with its X[0] one ULP away gave the untampered digest "
              "%s (%s): the verify cannot fail", tampered, text);
        /* (w6-core) under the strict word a stale reference is no excuse: the untampered run must MATCH, so the
           MATCHED -> DIFFERS half is always exercised by the release run and the verify smoke */
        if (verify_strict())
            CHECK(plain == MOJOLEARN_VERIFY_OUTCOME_MATCHED, "MinMaxScaler's lane under MOJOLEARN_VERIFY_STRICT=1: %s "
                  "(digest %s): its reference is stale or missing", verify_outcome_word(plain), digest);
        if (plain == MOJOLEARN_VERIFY_OUTCOME_MATCHED)
            CHECK(outcome == MOJOLEARN_VERIFY_OUTCOME_DIFFERS, "MinMaxScaler's lane with its X[0] one ULP away: %s (%s): "
                  "the verify cannot fail", verify_outcome_word(outcome), text);
    }
    printf("capi_smoke: verify tamper MinMaxScaler outcome %s (untampered %s)\n", verify_outcome_word(outcome),
           verify_outcome_word(plain));
}

static void verify_refusals(void) {
    int64_t lane = -1, result = 0, length = 0, kind = -1;
    char name[64];
    REFUSED(mojolearn_verify_find("NoSuchEstimatorOrFunction", &lane), "an unknown verify lane name");
    CHECK(strstr(last_error(), "no lane named 'NoSuchEstimatorOrFunction'") != NULL, "unknown lane words: %s",
          last_error());
    REFUSED(mojolearn_verify_find(NULL, &lane), "a NULL verify lane name");
    int64_t count = mojolearn_verify_count();
    REFUSED(mojolearn_verify_name(count, name, (int64_t)sizeof name, &length, &kind), "a verify lane past the end");
    REFUSED(mojolearn_verify_name(-1, name, (int64_t)sizeof name, &length, &kind), "a negative verify lane");
    REFUSED(mojolearn_verify_run(count, 0, &result), "a verify run of a lane past the end");
    /* audit verify-parts (2026-12-09): 2 is the core's activity-record flag (core/verify_types.mojo VERIFY_FLAG_ACTIVITY), a
       KNOWN flag, so it was accepted; the unknown flag is the first bit above VERIFY_FLAGS_KNOWN (3): 4, and a negative word */
    REFUSED(mojolearn_verify_run(MOJOLEARN_VERIFY_ALL, 4, &result), "a verify run with an unknown flag");
    CHECK(strstr(last_error(), "the known bits are 3") != NULL, "unknown flag words: %s", last_error());
    REFUSED(mojolearn_verify_run(MOJOLEARN_VERIFY_ALL, -1, &result), "a verify run with a negative flag word");
    REFUSED(mojolearn_verify_run(MOJOLEARN_VERIFY_ALL, 0, NULL), "a verify run with a NULL result");
    REFUSED(mojolearn_verify_coverage(NULL), "a coverage listing with a NULL result");
    /* the length protocol: buf NULL asks the length */
    length = -1;
    OK(mojolearn_verify_name(0, NULL, 0, &length, NULL));
    CHECK(length > 0, "mojolearn_verify_name(0) length %lld", (long long)length);
}

static void verify_coverage(void) {
    int64_t result = 0;
    OK(mojolearn_verify_coverage(&result));
    if (result == 0) return;
    int64_t n_name = 0, name_bytes = 0, n_why = 0, why_bytes = 0, n[5] = {0, 0, 0, 0, 0};
    char *names = verify_text(result, "name", &n_name, &name_bytes);
    char *whys = verify_text(result, "why", &n_why, &why_bytes);
    int64_t *kind = verify_ints(result, "kind", &n[0]);
    int64_t *has_lane = verify_ints(result, "lane", &n[1]);
    int64_t *has_fixture = verify_ints(result, "fixture", &n[2]);
    int64_t *has_digest = verify_ints(result, "digest", &n[3]);
    int64_t *has_reference = verify_ints(result, "reference", &n[4]);
    int whole = names && whys && kind && has_lane && has_fixture && has_digest && has_reference;
    CHECK(whole, "the coverage listing lacks a field: %s", last_error());
    CHECK(n_name == n_why && n_name == n[0] && n[0] == n[1] && n[1] == n[2] && n[2] == n[3] && n[3] == n[4],
          "the coverage listing's fields differ in length");
    CHECK(n_name == mojolearn_estimator_count() + mojolearn_function_count(), "the coverage listing has %lld rows, the "
          "library %lld estimators and %lld functions", (long long)n_name, (long long)mojolearn_estimator_count(),
          (long long)mojolearn_function_count());
    if (whole) {
        int64_t lanes = 0, fixtures = 0, digests = 0, references = 0, lanes_kind[2] = {0, 0};
        for (int64_t i = 0; i < n_name; i++) {
            lanes += has_lane[i];
            fixtures += has_fixture[i];
            digests += has_digest[i];
            references += has_reference[i];
            if (has_lane[i] && kind[i] >= 0 && kind[i] < 2) lanes_kind[kind[i]]++;
            const char *why = verify_text_at(whys, why_bytes, i);
            CHECK(has_lane[i] ? why[0] == '\0' : why[0] != '\0', "coverage row %s: lane %lld with reason '%s'",
                  verify_text_at(names, name_bytes, i), (long long)has_lane[i], why);
            if (!has_lane[i])
                printf("capi_smoke: verify coverage no lane %s %s: %s\n", kind[i] ? "function" : "estimator",
                       verify_text_at(names, name_bytes, i), why);
        }
        /* (rt-classical) the lanes BY CONSTRUCTION: each row's lane count ("lanes": its name or a dotted name under
           it) plus the lanes named after no row ("unlisted") is the verify's lane count; the 0 / 1 "lane" flags count
           rows, which an estimator with several lanes made 806 against 856 */
        int64_t n_lanes = 0, n_unlisted = 0, row_lanes = 0;
        int64_t *per_row = verify_ints(result, "lanes", &n_lanes);
        int64_t *unlisted = verify_ints(result, "unlisted", &n_unlisted);
        CHECK(per_row && unlisted && n_lanes == n_name && n_unlisted == 1, "the coverage listing's lanes / unlisted: %s",
              last_error());
        if (per_row && unlisted && n_lanes == n_name && n_unlisted == 1) {
            for (int64_t i = 0; i < n_name; i++) {
                row_lanes += per_row[i];
                CHECK((per_row[i] > 0) == (has_lane[i] != 0), "coverage row %s: %lld lanes, lane flag %lld",
                      verify_text_at(names, name_bytes, i), (long long)per_row[i], (long long)has_lane[i]);
            }
            CHECK(row_lanes + unlisted[0] == mojolearn_verify_count(), "the coverage listing gives %lld lanes to rows "
                  "and %lld to none, the verify has %lld", (long long)row_lanes, (long long)unlisted[0],
                  (long long)mojolearn_verify_count());
        }
        free(per_row);
        free(unlisted);
        /* lane verify-cover2: "covered" (how many lanes EXECUTE the row, from the lanes' own sources) and
           "covered_by" (their names joined by ", "): the count equals the names listed, a row with none is printed */
        int64_t n_covered = 0, n_by = 0, by_bytes = 0, executed = 0;
        int64_t *covered = verify_ints(result, "covered", &n_covered);
        char *covered_by = verify_text(result, "covered_by", &n_by, &by_bytes);
        CHECK(covered && covered_by && n_covered == n_name && n_by == n_name, "the coverage listing's covered / "
              "covered_by: %s", last_error());
        if (covered && covered_by && n_covered == n_name && n_by == n_name) {
            for (int64_t i = 0; i < n_name; i++) {
                const char *by = verify_text_at(covered_by, by_bytes, i);
                int64_t listed = by[0] ? 1 : 0;
                for (const char *p = by; *p; p++)
                    if (p[0] == ',' && p[1] == ' ') listed++;
                CHECK(covered[i] == listed, "coverage row %s: covered %lld, covered_by lists %lld lanes ('%s')",
                      verify_text_at(names, name_bytes, i), (long long)covered[i], (long long)listed, by);
                if (covered[i] > 0)
                    executed++;
                else
                    printf("capi_smoke: verify coverage not executed %s %s\n", kind[i] ? "function" : "estimator",
                           verify_text_at(names, name_bytes, i));
            }
            printf("capi_smoke: verify coverage %lld of %lld rows executed by a lane\n", (long long)executed,
                   (long long)n_name);
        }
        free(covered);
        free(covered_by);
        printf("capi_smoke: verify coverage %lld rows: %lld with a lane (%lld estimators, %lld functions), %lld with a "
               "fixture, %lld with a digest, %lld with a reference\n", (long long)n_name, (long long)lanes,
               (long long)lanes_kind[0], (long long)lanes_kind[1], (long long)fixtures, (long long)digests,
               (long long)references);
    }
    free(names);
    free(whys);
    free(kind);
    free(has_lane);
    free(has_fixture);
    free(has_digest);
    free(has_reference);
    OK(mojolearn_result_free(result));
}

/* lane w9-test-tiers: THE VERIFY'S SCOPE. MOJOLEARN_VERIFY_UNITS unset, empty or "all": every lane (the release, with
   MOJOLEARN_VERIFY_STRICT=1); "none": no lane; else a comma list of the library's units (tools/ops/capi_units.json):
   their lanes only (the affected tier names the units it rebuilt, tools/ops/cpu_box_checks_job.sh; AGENTS.md
   "RELEASE-ONLY WORK": every lane against its reference is the release's). The tamper check runs in every scope, so
   the verify can still fail. Returns NULL for every lane. Read once per smoke. */
static const char *verify_units(void) {
    const char *u = getenv("MOJOLEARN_VERIFY_UNITS");
    if (u == NULL || u[0] == '\0' || !strcmp(u, "all")) return NULL;
    return u;
}

/* the integer after `"<key>": ` in the verify's answer, -1 when absent (the answer is the core's JSON:
   core/verify_documents.mojo _answer {"lines", "exit", "report"} with the report's "counts") */
static int64_t verify_answer_int(const char *text, const char *key) {
    char pattern[64];
    snprintf(pattern, sizeof pattern, "\"%s\": ", key);
    const char *at = strstr(text, pattern);
    if (at == NULL) return -1;
    return (int64_t)strtoll(at + strlen(pattern), NULL, 10);
}

/* THE LANES OF SOME UNITS through the core's own selection (the function verify_lanes with `units`: core/core_verify.mojo
   verify_select from the index alone, the lanes run over the host's cores inside the core, as the whole run's are;
   never a loop of one-lane runs here). Judged as verify_every_lane judges a row: a REFUSED or UNSTABLE lane fails; a
   lane that DIFFERS fails under MOJOLEARN_VERIFY_STRICT=1, else it is RECORD OWED; OWED is said, never a pass. */
static void verify_units_lanes(const char *units) {
    int64_t function = -1;
    /* (mojolearn_functions.h's MOJOLEARN_FN_VERIFY_LANES; capi_smoke.c includes only mojolearn_core.h) */
    OK(mojolearn_function_find("verify_lanes", &function));
    if (function < 0) return;
    const char *keys[1] = {"units"};
    int64_t kinds[1] = {MOJOLEARN_VALUE_TEXT};
    double numbers[1] = {0.0};
    int64_t integers[1] = {0};
    const char *texts[1] = {units};
    double values[8];
    int64_t result = 0;
    OK(mojolearn_function_call(function, 1, keys, kinds, numbers, integers, texts, NULL, NULL, 0, NULL, NULL, NULL,
                               NULL, NULL, 0, NULL, NULL, NULL, NULL, values, 8, &result));
    if (result == 0) {
        CHECK(0, "verify_lanes(units=%s) kept no answer", units);
        return;
    }
    int64_t rows = 0, cols = 0, dtype = -1;
    OK(mojolearn_result_get(result, "value", NULL, 0, -1, &rows, &cols, &dtype));
    /* a TEXT field answers its bytes in cols (function_smoke.c reads it so); a U8 array its element count */
    int64_t n = dtype == MOJOLEARN_DTYPE_TEXT ? cols : rows * (cols > 0 ? cols : 1);
    char *text = calloc((size_t)(n > 0 ? n + 1 : 1), 1);
    if (n > 0) OK(mojolearn_result_get(result, "value", text, n, -1, &rows, &cols, &dtype));
    int64_t code = verify_answer_int(text, "exit"), differs = verify_answer_int(text, "differs");
    int64_t refused = verify_answer_int(text, "refused"), unstable = verify_answer_int(text, "unstable");
    int64_t matched = verify_answer_int(text, "matched"), owed = verify_answer_int(text, "owed");
    printf("capi_smoke: verify units %s: exit %lld, %lld matched, %lld differ, %lld owed, %lld refused, %lld unstable\n",
           units, (long long)code, (long long)matched, (long long)differs, (long long)owed, (long long)refused,
           (long long)unstable);
    /* the verdict's exit codes (core/verify_documents.mojo verdict_of): 0 verified, 1 mismatch, 4 cannot run, 5 no
       reference; anything else is a refusal of the run itself (an unknown unit: its words are in the lines) */
    CHECK(code == 0 || code == 1 || code == 4 || code == 5, "verify_lanes(units=%s) was refused: %.400s", units, text);
    CHECK(matched >= 0 && refused >= 0 && unstable >= 0 && differs >= 0, "verify_lanes(units=%s) answered no counts: "
          "%.400s", units, text);
    CHECK(refused == 0, "verify units %s: %lld lanes were refused", units, (long long)refused);
    CHECK(unstable == 0, "verify units %s: %lld lanes gave two digests", units, (long long)unstable);
    if (verify_strict())
        CHECK(differs == 0, "verify units %s: %lld lanes DIFFER from their references", units, (long long)differs);
    else if (differs > 0)
        printf("capi_smoke: verify RECORD OWED: %lld lanes of units %s DIFFER from a stale reference (not a pass)\n",
               (long long)differs, units);
    if (owed > 0)
        printf("capi_smoke: verify NOT VERIFIED: %lld lanes of units %s OWED (no reference recorded)\n",
               (long long)owed, units);
    /* audit w60a-verify-units (2026-12-13): a unit of the library with no verify table (a stack unit: nnrt, linalg,
       prep, nbr; or recipe / evidence, whose tables hold no lane) selects no lane, and the core's verdict of no lane
       is exit 0. Said here as no lane run, never read as a pass of these units */
    int64_t off_column = verify_answer_int(text, "not_on_column");
    if (matched + differs + owed + refused + unstable + (off_column > 0 ? off_column : 0) == 0)
        printf("capi_smoke: verify NOT VERIFIED: units %s hold no verify lane: no lane ran (not a pass)\n", units);
    /* lane w101-verify-c-path: the units' lanes with a digest replayed through the C functions (THE C PATH above),
       read from the answer's report cells */
    verify_c_count c_path = {0, 0, 0, 0};
    verify_c_cells(text, &c_path);
    verify_c_report(&c_path);
    free(text);
    OK(mojolearn_result_free(result));
}

static void smoke_verify(void) {
    verify_refusals();
    verify_coverage();
    if (column_mode == MOJOLEARN_MODE_FAST) {
        /* a fast library has no reference to verify against: the run is refused whole, in words */
        int64_t result = 0;
        REFUSED(mojolearn_verify_run(MOJOLEARN_VERIFY_ALL, 0, &result), "a fast library's verify");
        CHECK(strstr(last_error(), "verify exists in identical mode only") != NULL, "fast verify words: %s",
              last_error());
        return;
    }
    const char *units = verify_units();
    if (units == NULL) {
        verify_every_lane();
    } else {
        /* the strict word is the release's, and the release verifies every lane: a scope with it is refused here */
        CHECK(!verify_strict(), "MOJOLEARN_VERIFY_STRICT=1 with MOJOLEARN_VERIFY_UNITS=%s: the strict verify runs "
              "every lane", units);
        if (strcmp(units, "none") != 0)
            verify_units_lanes(units);
        else
            printf("capi_smoke: verify scope none: no lane run (the tamper check below still runs)\n");
    }
    verify_tamper();
}

#endif /* MOJOLEARN_SMOKE_VERIFY_H */
