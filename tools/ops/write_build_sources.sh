#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# tools/ops/write_build_sources.sh -- THE SOURCES A BUILD WRITES BEFORE IT COMPILES (never committed, gitignored), one
# copy for everything that reads the source closure: the library build (tools/ops/capi_build.sh, where these lines
# were) and the box job's evidence keys (tools/ops/cpu_box_checks_job.sh: `verdict_table.py keys` stages the closure
# to key each unit BEFORE any build has run; on a new box, job cpc1-0001 of 2026-12-13 at 1b16fb26e7, the keys and
# then the library unit stopped at "unresolved import in core/py_str_repr.mojo: core.unicode_printable_generated",
# so no unit was built; an older box had the files left by an earlier build in the same tree).
#   - the tokenizers' Unicode class and NFC tables and repr(str)'s printable ranges (from the pinned unicodedata;
#     tools/generated_sources.py proves them)
#   - the model catalog the core embeds (transformer/model_catalog_data.mojo)
#   - the AnnData / MuData tables the core plans from (formats/framework_tables_data.mojo; lane extras-into-core)
#   - the native archive reader's Unicode names (core/archive_unicode_names_generated.mojo; first found missing at
#     the 2026-12-10 compile check)
# (no `gen_idna_tables.py --check` here: the table records the generating Python's Unicode version, so the check failed
# on the box, whose python3 carries Unicode 13 against the committed table's 16. The committed file is the source;
# the merge checks run --check on the machine that wrote it.)
# Serial by nature (four small files, seconds, each written once): no cores are rented for it. Runs from the
# repository root; `$1` names the caller in a failure line. Exit 1 at the first generator that fails.
set -u
who=${1:-write_build_sources}
cd "$(dirname -- "$0")/../.." || exit 1
sh tools/tokenizer/gen_unicode_table.sh || { echo "$who: tools/tokenizer/gen_unicode_table.sh failed"; exit 1; }
python3 tools/ops/embed_model_catalog.py || { echo "$who: tools/ops/embed_model_catalog.py failed"; exit 1; }
python3 tools/ops/embed_framework_tables.py || { echo "$who: tools/ops/embed_framework_tables.py failed"; exit 1; }
[ -f src/core/archive_unicode_names_generated.mojo ] || python3 tools/gen_archive_unicode.py \
    || { echo "$who: tools/gen_archive_unicode.py failed"; exit 1; }
exit 0
