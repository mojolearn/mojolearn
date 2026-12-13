/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/digest_expected_rows.h: the stored digests of capi/tests/smoke_p3digest.h (lane M-DIGEST), one row per
 * served estimator: {"<estimator>", "<digest_ hex>", "<training_digest_ hex>"}, the conformance fixture fitted with
 * the case's construct values on the CPU column of an `identical` library. WRITTEN ONCE BY THE ORCHESTRATOR from the
 * smoke's own lines (the RUN OWED of ~/mojolearn-evidence/briefs-20261206/p3-m-digest-RESULT.md), never by hand and
 * never from the existing Python package (Andrew, 2026-12-06: the digest is the core's). Rewritten whole when a
 * version changes the digest's bits (every column together). Empty: the smoke prints the rows and compares nothing.
 * Included inside an array initializer: rows only, each ending with a comma.
 */
